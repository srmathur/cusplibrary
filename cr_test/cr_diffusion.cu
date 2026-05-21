/*
 * cr_diffusion.cu — GPU assembly of the 2D diffusion operator into a cr_matrix.
 *
 * Problem: -∇²u = f  on [0,1]×[0,1] with Dirichlet u=0 on all boundaries,
 * discretised on a uniform NX×NY cell-centred FVM grid.
 *
 * Key ideas demonstrated:
 *  - Off-diagonal CSR entries are face-indexed, so each CUDA thread writes its
 *    two off-diagonal slots directly without conflict.
 *  - Diagonal entries accumulate contributions from multiple faces, so they are
 *    updated with atomicAdd directly into cr_matrix::diagonal_values.
 *  - Boundary faces have no off-diagonal entry; they only add to the diagonal of
 *    the interior cell (Dirichlet ghost-cell at u=0).
 *  - The assembled cr_matrix is passed directly to CG.
 *  - A full CSR (diagonal merged back in) is derived from the cr_matrix for the
 *    SA preconditioner, which does not yet understand cr_format.
 *
 * Expected result: the assembled matrix is identical to cusp::gallery::poisson5pt
 * (diagonal = 4, off-diagonal = -1 for a unit-diffusivity uniform grid).
 */

#include <cusp/cr_matrix.h>
#include <cusp/csr_matrix.h>
#include <cusp/array1d.h>
#include <cusp/monitor.h>
#include <cusp/krylov/cg.h>
#include <cusp/precond/aggregation/smoothed_aggregation.h>
#include <cusp/gallery/poisson.h>
#include <cusp/print.h>

#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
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
// CUDA kernels
// ============================================================

/*
 * One thread per interior face.
 * Off-diagonal writes: direct (no conflict, each face owns its two slots).
 * Diagonal writes:     atomicAdd into the separate diagonal_values array.
 */
__global__ void fill_interior_faces_kernel(
    int            nFaces,
    const int*     face_c0,
    const int*     face_c1,
    const double*  face_diffCoeff,
    const int*     offdiag01_idx,
    const int*     offdiag10_idx,
    double*        offdiag_values,
    double*        diagonal_values)
{
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= nFaces) return;

    int    c0 = face_c0[f];
    int    c1 = face_c1[f];
    double dc = face_diffCoeff[f];

    // Off-diagonal: direct write, no sync needed
    offdiag_values[offdiag01_idx[f]] -= dc;
    offdiag_values[offdiag10_idx[f]] -= dc;

    // Diagonal: atomic accumulation directly into diagonal_values
    atomicAdd(&diagonal_values[c0], dc);
    atomicAdd(&diagonal_values[c1], dc);
}

/*
 * One thread per boundary face.
 * Only adds to the diagonal of the adjacent interior cell.
 */
__global__ void fill_boundary_faces_kernel(
    int            nFaces,
    const int*     face_c0,
    const double*  face_diffCoeff,
    double*        diagonal_values)
{
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= nFaces) return;

    atomicAdd(&diagonal_values[face_c0[f]], face_diffCoeff[f]);
}

// ============================================================
// Host-side CR sparsity construction for 2D uniform grid
// ============================================================
//
// Cell numbering: c(i,j) = j*NX + i   (i = x-index, j = y-index)
//
// CSR column order within each row (ascending, diagonal excluded):
//   below: (j-1)*NX+i  [if j>0]
//   left:   j*NX+(i-1) [if i>0]
//   right:  j*NX+(i+1) [if i<NX-1]
//   above: (j+1)*NX+i  [if j<NY-1]

cusp::cr_matrix<int, double, cusp::host_memory>
build_2d_cr_host(int NX, int NY,
                 std::vector<int>& offdiag01_idx_out,
                 std::vector<int>& offdiag10_idx_out,
                 int& nInteriorFaces_out)
{
    const int nCells = NX * NY;

    // ---- Build off-diagonal-only CSR row_offsets and column_indices ----
    std::vector<int> row_off(nCells + 1, 0);
    for (int j = 0; j < NY; j++) {
        for (int i = 0; i < NX; i++) {
            int c = j*NX + i;
            int nnz_row = 0;              // diagonal is NOT counted here
            if (j > 0)    nnz_row++;
            if (i > 0)    nnz_row++;
            if (i < NX-1) nnz_row++;
            if (j < NY-1) nnz_row++;
            row_off[c + 1] = nnz_row;
        }
    }
    for (int c = 0; c < nCells; c++)
        row_off[c + 1] += row_off[c];

    const int nnz_offdiag = row_off[nCells];
    std::vector<int> col_idx(nnz_offdiag);

    // Fill columns in sorted order (no diagonal column)
    std::vector<int> ptr(row_off.begin(), row_off.begin() + nCells);
    for (int j = 0; j < NY; j++) {
        for (int i = 0; i < NX; i++) {
            int c = j*NX + i;
            if (j > 0)    col_idx[ptr[c]++] = (j-1)*NX + i;
            if (i > 0)    col_idx[ptr[c]++] =  j*NX + (i-1);
            // diagonal skipped
            if (i < NX-1) col_idx[ptr[c]++] =  j*NX + (i+1);
            if (j < NY-1) col_idx[ptr[c]++] = (j+1)*NX + i;
        }
    }

    // ---- Build face→off-diagonal-values-index maps ----
    // Horizontal interior faces: connect (i,j)↔(i,j+1)
    //   flat index: fH(i,j) = j*NX + i,  j=0..NY-2, i=0..NX-1
    // Vertical interior faces: connect (i,j)↔(i+1,j)
    //   flat index: fV(i,j) = NX*(NY-1) + j*(NX-1) + i,  i=0..NX-2, j=0..NY-1

    const int nHFaces   = NX * (NY - 1);
    const int nVFaces   = (NX - 1) * NY;
    const int nInterior = nHFaces + nVFaces;

    std::vector<int> od01(nInterior), od10(nInterior);

    // Find index of entry (row r, column c_target) in the off-diagonal values array
    auto find_col = [&](int r, int c_target) -> int {
        for (int k = row_off[r]; k < row_off[r + 1]; k++)
            if (col_idx[k] == c_target) return k;
        assert(false && "column not found");
        return -1;
    };

    // Horizontal interior faces
    for (int j = 0; j < NY - 1; j++) {
        for (int i = 0; i < NX; i++) {
            int f  = j*NX + i;
            int c0 = j*NX + i;
            int c1 = (j+1)*NX + i;
            od01[f] = find_col(c0, c1);
            od10[f] = find_col(c1, c0);
        }
    }

    // Vertical interior faces
    for (int j = 0; j < NY; j++) {
        for (int i = 0; i < NX - 1; i++) {
            int f  = nHFaces + j*(NX-1) + i;
            int c0 = j*NX + i;
            int c1 = j*NX + (i+1);
            od01[f] = find_col(c0, c1);
            od10[f] = find_col(c1, c0);
        }
    }

    // ---- Assemble cr_matrix (values zeroed; kernels will fill them) ----
    cusp::cr_matrix<int, double, cusp::host_memory> A;
    A.resize(nCells, nCells, nnz_offdiag);
    thrust::copy(row_off.begin(), row_off.end(), A.row_offsets.begin());
    thrust::copy(col_idx.begin(), col_idx.end(), A.column_indices.begin());
    thrust::fill(A.values.begin(),          A.values.end(),          0.0);
    thrust::fill(A.diagonal_values.begin(), A.diagonal_values.end(), 0.0);

    offdiag01_idx_out  = std::move(od01);
    offdiag10_idx_out  = std::move(od10);
    nInteriorFaces_out = nInterior;
    return A;
}

// ============================================================
// Build face geometry and diffCoeff arrays (host)
// ============================================================
//
// Uniform grid on [0,1]×[0,1]:
//   h_x = 1/NX, h_y = 1/NY
//   FVM diffusion coefficient for one face:
//     diffMetric = |Af|² / dot(Af, ds)
//     diffCoeff  = mu * diffMetric
//
//   horizontal face: diffMetric = h_x/h_y
//   vertical   face: diffMetric = h_y/h_x
//   Both = 1 when h_x = h_y.

struct FaceArrays
{
    std::vector<int>    c0, c1;       // cell indices (c1 unused for boundary)
    std::vector<double> diffCoeff;
};

FaceArrays build_interior_faces(int NX, int NY, double mu)
{
    const double hx = 1.0 / NX;
    const double hy = 1.0 / NY;
    const int nHFaces = NX * (NY - 1);
    const int nVFaces = (NX - 1) * NY;
    const int nTotal  = nHFaces + nVFaces;

    FaceArrays fa;
    fa.c0.resize(nTotal);
    fa.c1.resize(nTotal);
    fa.diffCoeff.resize(nTotal);

    const double dc_h = mu * (hx * hx) / (hx * hy);
    for (int j = 0; j < NY - 1; j++) {
        for (int i = 0; i < NX; i++) {
            int f       = j*NX + i;
            fa.c0[f]    = j*NX + i;
            fa.c1[f]    = (j+1)*NX + i;
            fa.diffCoeff[f] = dc_h;
        }
    }

    const double dc_v = mu * (hy * hy) / (hy * hx);
    for (int j = 0; j < NY; j++) {
        for (int i = 0; i < NX - 1; i++) {
            int f       = nHFaces + j*(NX-1) + i;
            fa.c0[f]    = j*NX + i;
            fa.c1[f]    = j*NX + (i+1);
            fa.diffCoeff[f] = dc_v;
        }
    }

    return fa;
}

FaceArrays build_boundary_faces(int NX, int NY, double mu)
{
    const double hx = 1.0 / NX;
    const double hy = 1.0 / NY;
    const int nBnd = 2*NX + 2*NY;

    FaceArrays fa;
    fa.c0.resize(nBnd);
    fa.diffCoeff.resize(nBnd);
    int f = 0;

    const double dc_h = mu * hx / hy;
    for (int i = 0; i < NX; i++) { fa.c0[f] = i;            fa.diffCoeff[f] = dc_h; f++; }
    for (int i = 0; i < NX; i++) { fa.c0[f] = (NY-1)*NX+i;  fa.diffCoeff[f] = dc_h; f++; }

    const double dc_v = mu * hy / hx;
    for (int j = 0; j < NY; j++) { fa.c0[f] = j*NX;          fa.diffCoeff[f] = dc_v; f++; }
    for (int j = 0; j < NY; j++) { fa.c0[f] = j*NX+(NX-1);   fa.diffCoeff[f] = dc_v; f++; }

    return fa;
}

// ============================================================
// CR → full CSR conversion (for SA preconditioner input)
// ============================================================
//
// Inserts the diagonal back into each row in sorted column order.
// Used only on the host before H2D transfer to build the SA hierarchy.

cusp::csr_matrix<int,double,cusp::host_memory>
cr_to_full_csr(const cusp::cr_matrix<int,double,cusp::host_memory>& A)
{
    int nRows = (int)A.num_rows;
    cusp::csr_matrix<int,double,cusp::host_memory> B;
    B.resize(nRows, (int)A.num_cols, (int)(A.num_entries + nRows));

    int p = 0;
    B.row_offsets[0] = 0;
    for (int i = 0; i < nRows; i++) {
        int rs = A.row_offsets[i];
        int re = A.row_offsets[i + 1];
        bool diag_written = false;
        for (int jj = rs; jj < re; jj++) {
            int j = A.column_indices[jj];
            if (!diag_written && j > i) {
                B.column_indices[p] = i;
                B.values[p++] = A.diagonal_values[i];
                diag_written = true;
            }
            B.column_indices[p] = j;
            B.values[p++] = A.values[jj];
        }
        if (!diag_written) {
            B.column_indices[p] = i;
            B.values[p++] = A.diagonal_values[i];
        }
        B.row_offsets[i + 1] = p;
    }
    return B;
}

// ============================================================
// Timing helpers
// ============================================================

struct GpuTimer
{
    cudaEvent_t start, stop;
    GpuTimer()  { cudaEventCreate(&start); cudaEventCreate(&stop); }
    ~GpuTimer() { cudaEventDestroy(start); cudaEventDestroy(stop); }
    void tic()  { cudaEventRecord(start); }
    float toc() {
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms = 0;
        cudaEventElapsedTime(&ms, start, stop);
        return ms;
    }
};

struct CpuTimer
{
    using Clock = std::chrono::steady_clock;
    Clock::time_point t0;
    void   tic() { t0 = Clock::now(); }
    double toc() {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }
};

std::pair<float,float> run_assembly(
    int nInt, int nBnd, int block,
    int* p_ic0, int* p_ic1, double* p_idc,
    int* p_bc0, double* p_bdc,
    int* p_od01, int* p_od10,
    double* p_offdiag_vals,
    double* p_diag_vals)
{
    GpuTimer t;

    t.tic();
    fill_interior_faces_kernel<<<(nInt + block - 1) / block, block>>>(
        nInt, p_ic0, p_ic1, p_idc, p_od01, p_od10, p_offdiag_vals, p_diag_vals);
    float t_int = t.toc();

    t.tic();
    fill_boundary_faces_kernel<<<(nBnd + block - 1) / block, block>>>(
        nBnd, p_bc0, p_bdc, p_diag_vals);
    float t_bnd = t.toc();

    return {t_int, t_bnd};
}

// ============================================================
// Verification helpers
// ============================================================

double verify_vs_poisson5pt(
    const cusp::cr_matrix<int,double,cusp::host_memory>& A,
    const cusp::array1d<double,cusp::host_memory>&       h_offdiag_vals,
    const cusp::array1d<double,cusp::host_memory>&       h_diag_vals,
    int NX, int NY)
{
    double max_err = 0.0;
    int nCells = NX * NY;

    for (int c = 0; c < nCells; c++) {
        // Check diagonal
        max_err = std::max(max_err, std::abs(h_diag_vals[c] - 4.0));

        // Check off-diagonal entries (all should be -1)
        for (int k = A.row_offsets[c]; k < A.row_offsets[c+1]; k++)
            max_err = std::max(max_err, std::abs(h_offdiag_vals[k] - (-1.0)));
    }
    return max_err;
}

// ============================================================
// Main
// ============================================================

int main(int argc, char* argv[])
{
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " <grid_size> <max_iter>\n";
        return 1;
    }

    const int    NX  = (int) std::atof(argv[1]);
    const int    max_iter = (int) std::atof(argv[2]);
    const int    NY  = NX;
    const int    nCells = NX * NY;
    const double mu  = 1.0;
    const double hx  = 1.0 / NX;
    const double hy  = 1.0 / NY;
    const int    ASSEMBLY_RUNS = 5;

    {
        int dev; cudaGetDevice(&dev);
        cudaDeviceProp p; cudaGetDeviceProperties(&p, dev);
        printf("Device: %s  (sm_%d%d, %.1f GB)\n",
               p.name, p.major, p.minor, p.totalGlobalMem / 1e9);
    }

    printf("\n=== 2D diffusion CR assembly + CG+SA solve ===\n");
    printf("Grid: %d x %d  |  cells: %d  |  mu: %.1f\n\n", NX, NY, nCells, mu);

    // ---- Build CR sparsity on host ----
    CpuTimer cpu;
    cpu.tic();
    std::vector<int> h_od01_vec, h_od10_vec;
    int nInteriorFaces;
    auto h_cr = build_2d_cr_host(NX, NY, h_od01_vec, h_od10_vec, nInteriorFaces);
    double t_sparsity_ms = cpu.toc();

    const int nnz_offdiag = (int)h_cr.num_entries;
    const int nnz_total   = nnz_offdiag + nCells;   // including diagonal

    printf("[Sparsity build — CPU]\n");
    printf("  off-diag nnz = %d   total nnz = %d   interior faces = %d   avg off-diag/row = %.2f\n",
           nnz_offdiag, nnz_total, nInteriorFaces, (double)nnz_offdiag / nCells);
    printf("  time: %.2f ms\n\n", t_sparsity_ms);

    // ---- H2D transfer: CR structure + face index arrays ----
    GpuTimer gpu;
    gpu.tic();

    cusp::cr_matrix<int, double, cusp::device_memory> d_cr;
    d_cr.resize(h_cr.num_rows, h_cr.num_cols, h_cr.num_entries);
    thrust::copy(h_cr.row_offsets.begin(),    h_cr.row_offsets.end(),    d_cr.row_offsets.begin());
    thrust::copy(h_cr.column_indices.begin(), h_cr.column_indices.end(), d_cr.column_indices.begin());
    thrust::fill(d_cr.values.begin(),          d_cr.values.end(),          0.0);
    thrust::fill(d_cr.diagonal_values.begin(), d_cr.diagonal_values.end(), 0.0);

    thrust::device_vector<int> d_od01(h_od01_vec.begin(), h_od01_vec.end());
    thrust::device_vector<int> d_od10(h_od10_vec.begin(), h_od10_vec.end());

    float t_h2d_cr = gpu.toc();

    FaceArrays h_int = build_interior_faces(NX, NY, mu);
    FaceArrays h_bnd = build_boundary_faces(NX, NY, mu);
    const int  nInt  = (int)h_int.c0.size();
    const int  nBnd  = (int)h_bnd.c0.size();

    gpu.tic();
    thrust::device_vector<int>    d_ic0(h_int.c0),  d_ic1(h_int.c1);
    thrust::device_vector<double> d_idc(h_int.diffCoeff);
    thrust::device_vector<int>    d_bc0(h_bnd.c0);
    thrust::device_vector<double> d_bdc(h_bnd.diffCoeff);
    float t_h2d_faces = gpu.toc();

    size_t cr_h2d_bytes =
        (size_t)(nCells + 1 + nnz_offdiag + nInteriorFaces * 2) * sizeof(int)
        + (size_t)(nnz_offdiag + nCells) * sizeof(double);
    size_t face_h2d_bytes =
        (size_t)(nInt * 2 + nBnd) * sizeof(int)
        + (size_t)(nInt + nBnd) * sizeof(double);

    printf("[H2D transfer]\n");
    printf("  CR structure:   %.2f ms   (%.1f MB  →  %.1f GB/s)\n",
           t_h2d_cr, cr_h2d_bytes / 1e6,
           cr_h2d_bytes / 1e9 / (t_h2d_cr * 1e-3));
    printf("  Face arrays:    %.2f ms   (%.1f MB  →  %.1f GB/s)\n\n",
           t_h2d_faces, face_h2d_bytes / 1e6,
           face_h2d_bytes / 1e9 / (t_h2d_faces * 1e-3));

    // Raw device pointers for kernel calls
    int*    p_ic0          = d_ic0.data().get();
    int*    p_ic1          = d_ic1.data().get();
    double* p_idc          = d_idc.data().get();
    int*    p_bc0          = d_bc0.data().get();
    double* p_bdc          = d_bdc.data().get();
    int*    p_od01         = d_od01.data().get();
    int*    p_od10         = d_od10.data().get();
    double* p_offdiag_vals = d_cr.values.data().get();
    double* p_diag_vals    = d_cr.diagonal_values.data().get();

    const int block = 256;

    // ---- Assembly: warm-up then timed runs ----
    auto zero_cr = [&]() {
        thrust::fill(d_cr.values.begin(),          d_cr.values.end(),          0.0);
        thrust::fill(d_cr.diagonal_values.begin(), d_cr.diagonal_values.end(), 0.0);
    };

    zero_cr();
    run_assembly(nInt, nBnd, block,
                 p_ic0, p_ic1, p_idc, p_bc0, p_bdc,
                 p_od01, p_od10, p_offdiag_vals, p_diag_vals);
    cudaDeviceSynchronize();

    std::vector<float> t_int_runs(ASSEMBLY_RUNS), t_bnd_runs(ASSEMBLY_RUNS);
    for (int r = 0; r < ASSEMBLY_RUNS; r++) {
        zero_cr();
        auto [ti, tb] = run_assembly(nInt, nBnd, block,
                                     p_ic0, p_ic1, p_idc, p_bc0, p_bdc,
                                     p_od01, p_od10, p_offdiag_vals, p_diag_vals);
        cudaDeviceSynchronize();
        t_int_runs[r] = ti;
        t_bnd_runs[r] = tb;
    }

    float t_int_min  = *std::min_element(t_int_runs.begin(), t_int_runs.end());
    float t_bnd_min  = *std::min_element(t_bnd_runs.begin(), t_bnd_runs.end());
    float t_int_avg  = std::accumulate(t_int_runs.begin(), t_int_runs.end(), 0.f) / ASSEMBLY_RUNS;
    float t_bnd_avg  = std::accumulate(t_bnd_runs.begin(), t_bnd_runs.end(), 0.f) / ASSEMBLY_RUNS;
    float t_total_min = t_int_min + t_bnd_min;

    const double int_bytes_per_face = 80.0;
    const double bnd_bytes_per_face = 32.0;
    double int_gbytes = nInt * int_bytes_per_face / 1e9;
    double bnd_gbytes = nBnd * bnd_bytes_per_face / 1e9;

    printf("[Matrix assembly  (%d runs, best/avg)]\n", ASSEMBLY_RUNS);
    printf("  Interior faces (%d):\n", nInt);
    printf("    time:  %.3f ms best  /  %.3f ms avg\n", t_int_min, t_int_avg);
    printf("    thru:  %.1f Mfaces/s  (best)\n", nInt / (t_int_min * 1e-3) / 1e6);
    printf("    bw:    %.1f GB/s  (%.0f B/face model)\n",
           int_gbytes / (t_int_min * 1e-3), int_bytes_per_face);
    printf("  Boundary faces (%d):\n", nBnd);
    printf("    time:  %.3f ms best  /  %.3f ms avg\n", t_bnd_min, t_bnd_avg);
    printf("    thru:  %.1f Mfaces/s  (best)\n", nBnd / (t_bnd_min * 1e-3) / 1e6);
    printf("  Total assembly: %.3f ms\n\n", t_total_min);

    // ---- Verify assembled values ----
    cudaDeviceSynchronize();
    cusp::array1d<double, cusp::host_memory> h_offdiag_vals(d_cr.values);
    cusp::array1d<double, cusp::host_memory> h_diag_vals(d_cr.diagonal_values);
    double max_err = verify_vs_poisson5pt(h_cr, h_offdiag_vals, h_diag_vals, NX, NY);
    printf("[Verification vs. poisson5pt]\n");
    printf("  Max abs error: %e  (%s)\n\n",
           max_err, max_err < 1e-12 ? "PASS" : "FAIL");
    if (max_err >= 1e-12) {
        printf("  Row 0 diagonal: %.4f\n", h_diag_vals[0]);
        printf("  Row 0 off-diag: ");
        for (int k = h_cr.row_offsets[0]; k < h_cr.row_offsets[1]; k++)
            printf("col=%d val=%.2f  ", h_cr.column_indices[k], h_offdiag_vals[k]);
        printf("\n");
    }

    // ---- SA preconditioner build ----
    // Merge diagonal back into a full CSR for the SA (cr_format not yet supported there).
    h_cr.values          = h_offdiag_vals;
    h_cr.diagonal_values = h_diag_vals;
    auto h_full_csr = cr_to_full_csr(h_cr);
    cusp::csr_matrix<int, double, cusp::device_memory> d_full_csr(h_full_csr);

    printf("[SA preconditioner build]\n");
    cpu.tic();
    cusp::precond::aggregation::smoothed_aggregation<int, double, cusp::device_memory>
        M(d_full_csr);
    cudaDeviceSynchronize();
    double t_sa_ms = cpu.toc();
    printf("  Time:   %.1f ms  (wall clock, includes GPU work)\n", t_sa_ms);
    printf("  Levels: %zu\n\n", M.sa_levels.size());

    // ---- CG solve — uses d_cr directly via cusp::multiply(cr_format) ----
    const double cell_vol = hx * hy;
    cusp::array1d<double, cusp::device_memory> x(nCells, 0.0);
    cusp::array1d<double, cusp::device_memory> b(nCells, cell_vol);

    cusp::monitor<double> monitor(b, max_iter, 1e-10, 0, /*verbose=*/false);

    printf("[CG solve  (tol=1e-10, max_iter=%d)]\n", max_iter);
    gpu.tic();
    cusp::krylov::cg(d_cr, x, b, monitor, M);
    float t_cg_ms = gpu.toc();

    const int    iters    = (int)monitor.iteration_count();
    const double res_norm = monitor.residual_norm();

    // SpMV bandwidth: CR reads row_offsets + col_indices + off-diag values + diagonal_values + x; writes y
    double spmv_bytes = (nCells + 1) * 4.0          // row_offsets
                      + nnz_offdiag * 4.0            // column_indices
                      + nnz_offdiag * 8.0            // off-diagonal values
                      + nCells * 8.0                 // diagonal_values
                      + 2.0 * nCells * 8.0;          // x (read) + y (write)
    double cg_gbytes  = iters * spmv_bytes / 1e9;

    printf("  Converged:      %s\n", monitor.converged() ? "yes" : "NO");
    printf("  Iterations:     %d\n", iters);
    printf("  Final residual: %.3e\n", res_norm);
    printf("  Total time:     %.2f ms\n", t_cg_ms);
    printf("  Time / iter:    %.3f ms\n", t_cg_ms / iters);
    printf("  SpMV bw (A×p):  %.1f GB/s  (%.0f bytes/SpMV, lower bound)\n\n",
           cg_gbytes / (t_cg_ms * 1e-3), spmv_bytes);

    // ---- Solution check ----
    cusp::array1d<double, cusp::host_memory> h_x(x);
    double sym_err = 0.0;
    double x_max   = 0.0;
    for (int j = 0; j < NY; j++)
        for (int i = 0; i < NX; i++)
            x_max = std::max(x_max, h_x[j*NX + i]);
    for (int j = 0; j < NY; j++)
        for (int i = 0; i < NX/2; i++)
            sym_err = std::max(sym_err,
                std::abs(h_x[j*NX + i] - h_x[j*NX + (NX-1-i)]));

    printf("[Solution check]\n");
    printf("  Peak value: %.6f  (expected ~0.0737 for -∇²u=1 on unit square)\n", x_max);
    printf("  X-symmetry error: %e  (%s)\n\n",
           sym_err, sym_err < 1e-8 ? "PASS" : "FAIL");

    // ---- Summary ----
    double t_total_ms = t_sparsity_ms + t_h2d_cr + t_h2d_faces
                      + t_total_min + t_sa_ms + t_cg_ms;
    printf("╔══════════════════════════════════════════════╗\n");
    printf("║  Summary (NX=%d NY=%d, %d cells, nnz=%d)\n", NX, NY, nCells, nnz_total);
    printf("╠══════════════════════════════════════════════╣\n");
    printf("║  Sparsity build (CPU)  : %8.2f ms\n", t_sparsity_ms);
    printf("║  H2D transfer          : %8.2f ms\n", (double)(t_h2d_cr + t_h2d_faces));
    printf("║  Assembly (GPU, best)  : %8.3f ms\n", (double)t_total_min);
    printf("║  SA build              : %8.1f ms\n", t_sa_ms);
    printf("║  CG solve (%3d iters)  : %8.2f ms\n", iters, (double)t_cg_ms);
    printf("╠══════════════════════════════════════════════╣\n");
    printf("║  Total                 : %8.2f ms\n", t_total_ms);
    printf("╚══════════════════════════════════════════════╝\n");

    bool pass = (max_err < 1e-12) && monitor.converged() && (sym_err < 1e-8);
    return pass ? 0 : 1;
}
