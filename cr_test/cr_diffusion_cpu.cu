/*
 * cr_diffusion_cpu.cu — CPU-only reference version of the CR diffusion test.
 *
 * Same 2D diffusion problem as cr_diffusion.cu but assembled and solved
 * entirely on the CPU (cusp::host_memory).  No CUDA kernels, no device
 * transfers.  Used to compare CR-SA preconditioner convergence with the
 * GPU path.
 *
 * Problem: -∇²u = f  on [0,1]×[0,1] with Dirichlet u=0 on all boundaries,
 * discretised on a uniform NX×NY cell-centred FVM grid.
 */

#include <cusp/cr_matrix.h>
#include <cusp/array1d.h>
#include <cusp/monitor.h>
#include <cusp/krylov/cg.h>
#include <cusp/precond/cr_smoothed_aggregation.h>

#include <thrust/fill.h>
#include <thrust/copy.h>

#include <cstdio>
#include <cmath>
#include <cassert>
#include <vector>
#include <algorithm>
#include <chrono>
#include <numeric>
#include <string>

// ============================================================
// Shared types
// ============================================================

using HostCR = cusp::cr_matrix<int, double, cusp::host_memory>;

struct CpuTimer
{
    using Clock = std::chrono::steady_clock;
    Clock::time_point t0;
    void   tic() { t0 = Clock::now(); }
    double toc() {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }
};

struct FaceArrays
{
    std::vector<int>    c0, c1;
    std::vector<double> diffCoeff;
};

// ============================================================
// CR sparsity construction (identical to GPU version)
// ============================================================

HostCR build_2d_cr_host(int NX, int NY,
                         std::vector<int>& od01_out,
                         std::vector<int>& od10_out,
                         int& nInteriorFaces_out)
{
    const int nCells = NX * NY;

    std::vector<int> row_off(nCells + 1, 0);
    for (int j = 0; j < NY; j++)
        for (int i = 0; i < NX; i++) {
            int c = j*NX + i, nnz = 0;
            if (j > 0)    nnz++;
            if (i > 0)    nnz++;
            if (i < NX-1) nnz++;
            if (j < NY-1) nnz++;
            row_off[c + 1] = nnz;
        }
    for (int c = 0; c < nCells; c++) row_off[c+1] += row_off[c];

    const int nnz_offdiag = row_off[nCells];
    std::vector<int> col_idx(nnz_offdiag);

    std::vector<int> ptr(row_off.begin(), row_off.begin() + nCells);
    for (int j = 0; j < NY; j++)
        for (int i = 0; i < NX; i++) {
            int c = j*NX + i;
            if (j > 0)    col_idx[ptr[c]++] = (j-1)*NX + i;
            if (i > 0)    col_idx[ptr[c]++] =  j*NX + (i-1);
            if (i < NX-1) col_idx[ptr[c]++] =  j*NX + (i+1);
            if (j < NY-1) col_idx[ptr[c]++] = (j+1)*NX + i;
        }

    const int nHFaces   = NX * (NY - 1);
    const int nVFaces   = (NX - 1) * NY;
    const int nInterior = nHFaces + nVFaces;

    std::vector<int> od01(nInterior), od10(nInterior);

    auto find_col = [&](int r, int c_target) -> int {
        for (int k = row_off[r]; k < row_off[r+1]; k++)
            if (col_idx[k] == c_target) return k;
        assert(false && "column not found");
        return -1;
    };

    for (int j = 0; j < NY - 1; j++)
        for (int i = 0; i < NX; i++) {
            int f = j*NX + i;
            od01[f] = find_col(j*NX + i,   (j+1)*NX + i);
            od10[f] = find_col((j+1)*NX+i,  j*NX + i);
        }
    for (int j = 0; j < NY; j++)
        for (int i = 0; i < NX - 1; i++) {
            int f = nHFaces + j*(NX-1) + i;
            od01[f] = find_col(j*NX + i,   j*NX + (i+1));
            od10[f] = find_col(j*NX+(i+1), j*NX + i);
        }

    // Build a host connectivity (face maps not needed here — od01/od10 are
    // returned as plain vectors and used directly by assemble_cpu).
    auto conn = std::make_shared<cusp::CRConnectivity<int, cusp::host_memory>>(
        nCells, nCells, nnz_offdiag, /*num_faces=*/0);
    thrust::copy(row_off.begin(), row_off.end(), conn->row_offsets.begin());
    thrust::copy(col_idx.begin(), col_idx.end(), conn->column_indices.begin());

    od01_out           = std::move(od01);
    od10_out           = std::move(od10);
    nInteriorFaces_out = nInterior;
    return HostCR(conn);
}

// ============================================================
// Face geometry (identical to GPU version)
// ============================================================

FaceArrays build_interior_faces(int NX, int NY, double mu)
{
    const double hx = 1.0 / NX, hy = 1.0 / NY;
    const int nHF = NX*(NY-1), nVF = (NX-1)*NY;
    FaceArrays fa;
    fa.c0.resize(nHF+nVF); fa.c1.resize(nHF+nVF); fa.diffCoeff.resize(nHF+nVF);

    const double dc_h = mu * hx / hy;
    for (int j = 0; j < NY-1; j++)
        for (int i = 0; i < NX; i++) {
            int f = j*NX + i;
            fa.c0[f] = j*NX+i; fa.c1[f] = (j+1)*NX+i; fa.diffCoeff[f] = dc_h;
        }
    const double dc_v = mu * hy / hx;
    for (int j = 0; j < NY; j++)
        for (int i = 0; i < NX-1; i++) {
            int f = nHF + j*(NX-1) + i;
            fa.c0[f] = j*NX+i; fa.c1[f] = j*NX+(i+1); fa.diffCoeff[f] = dc_v;
        }
    return fa;
}

FaceArrays build_boundary_faces(int NX, int NY, double mu)
{
    const double hx = 1.0/NX, hy = 1.0/NY;
    FaceArrays fa;
    fa.c0.resize(2*NX+2*NY); fa.diffCoeff.resize(2*NX+2*NY);
    int f = 0;
    const double dc_h = mu * hx / hy;
    for (int i = 0; i < NX; i++) { fa.c0[f] = i;           fa.diffCoeff[f] = dc_h; f++; }
    for (int i = 0; i < NX; i++) { fa.c0[f] = (NY-1)*NX+i; fa.diffCoeff[f] = dc_h; f++; }
    const double dc_v = mu * hy / hx;
    for (int j = 0; j < NY; j++) { fa.c0[f] = j*NX;         fa.diffCoeff[f] = dc_v; f++; }
    for (int j = 0; j < NY; j++) { fa.c0[f] = j*NX+(NX-1);  fa.diffCoeff[f] = dc_v; f++; }
    return fa;
}

// ============================================================
// CPU matrix assembly — replaces the CUDA kernels
// ============================================================

void assemble_cpu(HostCR& A,
                  const FaceArrays& interior,
                  const FaceArrays& boundary,
                  const std::vector<int>& od01,
                  const std::vector<int>& od10)
{
    thrust::fill(A.values.begin(),          A.values.end(),          0.0);
    thrust::fill(A.diagonal_values.begin(), A.diagonal_values.end(), 0.0);

    for (int f = 0; f < (int)interior.c0.size(); f++) {
        int c0 = interior.c0[f], c1 = interior.c1[f];
        double dc = interior.diffCoeff[f];
        A.values[od01[f]] -= dc;
        A.values[od10[f]] -= dc;
        A.diagonal_values[c0] += dc;
        A.diagonal_values[c1] += dc;
    }
    for (int f = 0; f < (int)boundary.c0.size(); f++)
        A.diagonal_values[boundary.c0[f]] += boundary.diffCoeff[f];
}

// ============================================================
// Verification (identical to GPU version)
// ============================================================

double verify_vs_poisson5pt(const HostCR& A, int NX, int NY)
{
    double max_err = 0.0;
    for (int c = 0; c < NX*NY; c++) {
        max_err = std::max(max_err, std::abs(A.diagonal_values[c] - 4.0));
        for (int k = A.row_offsets[c]; k < A.row_offsets[c+1]; k++)
            max_err = std::max(max_err, std::abs(A.values[k] - (-1.0)));
    }
    return max_err;
}

// ============================================================
// Main
// ============================================================

int main(int argc, char* argv[])
{
    if (argc != 3) {
        std::fprintf(stderr, "Usage: %s <grid_size> <max_iter>\n", argv[0]);
        return 1;
    }

    const int    NX  = (int)std::atof(argv[1]);
    const int    NY  = NX;
    const int    max_iter = (int)std::atof(argv[2]);
    const int    nCells   = NX * NY;
    const double mu       = 1.0;
    const double hx       = 1.0 / NX;
    const double hy       = 1.0 / NY;

    printf("\n=== 2D diffusion CR assembly + CG+SA solve  [CPU] ===\n");
    printf("Grid: %d x %d  |  cells: %d  |  mu: %.1f\n\n", NX, NY, nCells, mu);

    CpuTimer t;

    // ---- Sparsity + face index maps ----
    t.tic();
    std::vector<int> od01, od10;
    int nInterior;
    HostCR A = build_2d_cr_host(NX, NY, od01, od10, nInterior);
    const int nnz_offdiag = (int)A.num_entries;
    const int nnz_total   = nnz_offdiag + nCells;
    double t_sparsity = t.toc();

    printf("[Sparsity build]\n");
    printf("  off-diag nnz = %d   total nnz = %d\n", nnz_offdiag, nnz_total);
    printf("  time: %.2f ms\n\n", t_sparsity);

    // ---- Face geometry ----
    FaceArrays h_int = build_interior_faces(NX, NY, mu);
    FaceArrays h_bnd = build_boundary_faces(NX, NY, mu);

    // ---- Assembly ----
    t.tic();
    assemble_cpu(A, h_int, h_bnd, od01, od10);
    double t_assemble = t.toc();

    printf("[Matrix assembly  (CPU)]\n");
    printf("  time: %.3f ms\n\n", t_assemble);

    // ---- Verification ----
    double max_err = verify_vs_poisson5pt(A, NX, NY);
    printf("[Verification vs. poisson5pt]\n");
    printf("  Max abs error: %e  (%s)\n\n",
           max_err, max_err < 1e-12 ? "PASS" : "FAIL");

    // ---- CR-SA preconditioner ----
    printf("[CR-SA preconditioner build]\n");
    t.tic();
    cusp::precond::cr_smoothed_aggregation
        M(cusp::make_cr_const_view(A));
    double t_sa = t.toc();
    printf("  Time:   %.1f ms\n", t_sa);
    printf("  Levels: %zu\n\n", M.levels.size() + 1);

    // ---- CG solve ----
    const double cell_vol = hx * hy;
    cusp::array1d<double, cusp::host_memory> x(nCells, 0.0);
    cusp::array1d<double, cusp::host_memory> b(nCells, cell_vol);

    cusp::monitor<double> monitor(b, max_iter, 1e-10, 0, /*verbose=*/false);

    printf("[CG solve  (tol=1e-10, max_iter=%d)]\n", max_iter);
    t.tic();
    cusp::krylov::cg(A, x, b, monitor, M);
    double t_cg = t.toc();

    const int    iters    = (int)monitor.iteration_count();
    const double res_norm = monitor.residual_norm();

    printf("  Converged:      %s\n", monitor.converged() ? "yes" : "NO");
    printf("  Iterations:     %d\n", iters);
    printf("  Final residual: %.3e\n", res_norm);
    printf("  Total time:     %.2f ms\n", t_cg);
    printf("  Time / iter:    %.3f ms\n\n", t_cg / iters);

    // ---- Solution check ----
    double sym_err = 0.0, x_max = 0.0;
    for (int j = 0; j < NY; j++)
        for (int i = 0; i < NX; i++)
            x_max = std::max(x_max, x[j*NX + i]);
    for (int j = 0; j < NY; j++)
        for (int i = 0; i < NX/2; i++)
            sym_err = std::max(sym_err,
                std::abs(x[j*NX + i] - x[j*NX + (NX-1-i)]));

    printf("[Solution check]\n");
    printf("  Peak value:       %.6f  (expected ~0.0737)\n", x_max);
    printf("  X-symmetry error: %e  (%s)\n\n",
           sym_err, sym_err < 1e-8 ? "PASS" : "FAIL");

    // ---- Summary ----
    double t_total = t_sparsity + t_assemble + t_sa + t_cg;
    printf("╔══════════════════════════════════════════════╗\n");
    printf("║  Summary (NX=%d NY=%d, %d cells, nnz=%d)\n", NX, NY, nCells, nnz_total);
    printf("╠══════════════════════════════════════════════╣\n");
    printf("║  Sparsity build        : %8.2f ms\n", t_sparsity);
    printf("║  Assembly (CPU)        : %8.3f ms\n", t_assemble);
    printf("║  CR-SA build           : %8.1f ms\n", t_sa);
    printf("║  CG solve (%3d iters)  : %8.2f ms\n", iters, t_cg);
    printf("╠══════════════════════════════════════════════╣\n");
    printf("║  Total                 : %8.2f ms\n", t_total);
    printf("╚══════════════════════════════════════════════╝\n");

    bool pass = (max_err < 1e-12) && monitor.converged() && (sym_err < 1e-8);
    return pass ? 0 : 1;
}
