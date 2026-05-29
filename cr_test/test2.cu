/*
 * mcsr_diffusion.cu — standalone test for GPU assembly of the 2D diffusion
 * operator into an MCSR matrix.
 *
 * Problem: -∇²u = f  on [0,1]×[0,1] with Dirichlet u=0 on all boundaries,
 * discretised on a uniform NX×NY cell-centred FVM grid.
 *
 * Key ideas demonstrated:
 *  - Off-diagonal CSR entries are face-indexed, so each CUDA thread writes its
 *    two off-diagonal slots directly without conflict.
 *  - Diagonal entries accumulate contributions from multiple faces, so they are
 *    updated with atomicAdd.
 *  - Boundary faces have no off-diagonal entry; they only add to the diagonal of
 *    the interior cell (Dirichlet ghost-cell at u=0).
 *  - The assembled csr member of the MCSR is passed directly to CG and SA.
 *
 * Expected result: the assembled matrix is identical to cusp::gallery::poisson5pt
 * (diagonal = 4, off-diagonal = -1 for a unit-diffusivity uniform grid).
 */

#include <cusp/cr_matrix.h>
#include <cusp/array1d.h>
#include <cusp/monitor.h>
#include <cusp/print.h>

#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/fill.h>

#include <cstdio>
#include <cmath>
#include <cassert>
#include <vector>
#include <algorithm>
#include <chrono>
#include <numeric>
#include <string>

#include "CUSP_CGSolver.h"
#include "DiffusionDiscretizationGPU.h"
#include "utils.h"

std::shared_ptr<cusp::CRConnectivity<int>>
build_2d_cr_connectivity(int NX, int NY)
{
    const int nCells  = NX * NY;
    const int nHFaces = NX * (NY - 1);
    const int nVFaces = (NX - 1) * NY;
    const int nFaces  = nHFaces + nVFaces;

    // ---- Off-diagonal CSR row_offsets ----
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
    for (int c = 0; c < nCells; c++)
        row_off[c + 1] += row_off[c];

    const int nnz_offdiag = row_off[nCells];
    std::vector<int> col_idx(nnz_offdiag);

    // Fill columns in sorted order (diagonal excluded)
    std::vector<int> ptr(row_off.begin(), row_off.begin() + nCells);
    for (int j = 0; j < NY; j++)
        for (int i = 0; i < NX; i++) {
            int c = j*NX + i;
            if (j > 0)    col_idx[ptr[c]++] = (j-1)*NX + i;
            if (i > 0)    col_idx[ptr[c]++] =  j*NX + (i-1);
            if (i < NX-1) col_idx[ptr[c]++] =  j*NX + (i+1);
            if (j < NY-1) col_idx[ptr[c]++] = (j+1)*NX + i;
        }

    // ---- Face→off-diagonal-slot index maps ----
    auto find_col = [&](int r, int c_target) -> int {
        for (int k = row_off[r]; k < row_off[r + 1]; k++)
            if (col_idx[k] == c_target) return k;
        assert(false && "column not found");
        return -1;
    };

    auto conn = std::make_shared<cusp::CRConnectivity<int>>(
        nCells, nCells, nnz_offdiag, nFaces);

    thrust::copy(row_off.begin(), row_off.end(), conn->row_offsets.begin());
    thrust::copy(col_idx.begin(), col_idx.end(), conn->column_indices.begin());

    // Horizontal interior faces
    for (int j = 0; j < NY - 1; j++)
        for (int i = 0; i < NX; i++) {
            int f = j*NX + i;
            conn->offdiag01_idx[f] = find_col(j*NX + i,   (j+1)*NX + i);
            conn->offdiag10_idx[f] = find_col((j+1)*NX+i,  j*NX + i);
        }

    // Vertical interior faces
    for (int j = 0; j < NY; j++)
        for (int i = 0; i < NX - 1; i++) {
            int f = nHFaces + j*(NX-1) + i;
            conn->offdiag01_idx[f] = find_col(j*NX + i,   j*NX + (i+1));
            conn->offdiag10_idx[f] = find_col(j*NX+(i+1), j*NX + i);
        }

    return conn;
}


// ============================================================
// Build face geometry and diffCoeff arrays (host)
// ============================================================
//
// Uniform grid on [0,1]×[0,1]:
//   h_x = 1/NX, h_y = 1/NY
//   cell centroid (i,j): ((i+0.5)*h_x, (j+0.5)*h_y)
//
// FVM diffusion coefficient for one face:
//   diffMetric = |Af|² / dot(Af, ds)
//   diffCoeff  = mu * diffMetric
//
// For a uniform orthogonal mesh:
//   horizontal face: |Af|=h_x, |ds|=h_y, Af‖ds  → diffMetric = h_x/h_y
//   vertical   face: |Af|=h_y, |ds|=h_x, Af‖ds  → diffMetric = h_y/h_x
//   Both = 1 when h_x = h_y.
//
// Boundary faces use a mirror ghost cell at distance h/2 beyond the boundary,
// giving the same diffCoeff as interior faces on the same orientation.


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

    // Horizontal faces: normal in y, Af=(0,hx), ds=(0,hy)
    const double dc_h = mu * (hx * hx) / (hx * hy);  // = mu * hx/hy
    for (int j = 0; j < NY - 1; j++) {
        for (int i = 0; i < NX; i++) {
            int f       = j*NX + i;
            fa.c0[f]    = j*NX + i;
            fa.c1[f]    = (j+1)*NX + i;
            fa.diffCoeff[f] = dc_h;
        }
    }

    // Vertical faces: normal in x, Af=(hy,0), ds=(hx,0)
    const double dc_v = mu * (hy * hy) / (hy * hx);  // = mu * hy/hx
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
    // 4 boundary edges: bottom (j=0), top (j=NY-1), left (i=0), right (i=NX-1)
    // Each boundary face: ghost cell is the mirror of the interior cell across
    // the face, so |ds| = h (same as interior).  diffCoeff is identical.
    const double hx = 1.0 / NX;
    const double hy = 1.0 / NY;
    const int nBnd = 2*NX + 2*NY;

    FaceArrays fa;
    fa.c0.resize(nBnd);
    fa.diffCoeff.resize(nBnd);
    int f = 0;

    // Bottom (j=0): horizontal face orientation, hx/hy
    const double dc_h = mu * hx / hy;
    for (int i = 0; i < NX; i++) { fa.c0[f] = i;          fa.diffCoeff[f] = dc_h; f++; }
    // Top (j=NY-1)
    for (int i = 0; i < NX; i++) { fa.c0[f] = (NY-1)*NX+i; fa.diffCoeff[f] = dc_h; f++; }

    // Left (i=0): vertical face orientation, hy/hx
    const double dc_v = mu * hy / hx;
    for (int j = 0; j < NY; j++) { fa.c0[f] = j*NX;         fa.diffCoeff[f] = dc_v; f++; }
    // Right (i=NX-1)
    for (int j = 0; j < NY; j++) { fa.c0[f] = j*NX+(NX-1);  fa.diffCoeff[f] = dc_v; f++; }

    return fa;
}


// ============================================================
// Verification helpers
// ============================================================

double verify_vs_poisson5pt(
    const cusp::CRConnectivity<int>&                     conn,
    const cusp::array1d<double,cusp::host_memory>&       h_offdiag_vals,
    const cusp::array1d<double,cusp::host_memory>&       h_diag_vals,
    int NX, int NY)
{
    double max_err = 0.0;
    int nCells = NX * NY;

    for (int c = 0; c < nCells; c++) {
        max_err = std::max(max_err, std::abs(h_diag_vals[c] - 4.0));
        for (int k = conn.row_offsets[c]; k < conn.row_offsets[c+1]; k++)
            max_err = std::max(max_err, std::abs(h_offdiag_vals[k] - (-1.0)));
    }
    return max_err;
}

// ============================================================
// Main
// ============================================================

int main(int argc, char* argv[]) 
{
    if (argc < 3 || argc > 4) {
        std::cerr << "Usage: " << argv[0] << " <grid_size> <max_iter> [standard|mis]\n";
        std::cerr << "  standard  — standard_aggregate (better convergence, default)\n";
        std::cerr << "  mis       — mis_aggregate (GPU default, faster build)\n";
        return 1;
    }

    const int    NX  = (int) std::atof(argv[1]);
    const int    max_iter = (int) std::atof(argv[2]);
    const bool   use_standard_agg = (argc < 4 || std::string(argv[3]) != "mis");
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

    // ---- Build CR connectivity on host ----
    CpuTimer cpu;
    cpu.tic();
    auto conn = build_2d_cr_connectivity(NX, NY);
    double t_sparsity_ms = cpu.toc();

    
    printf("  time: %.2f ms\n\n", t_sparsity_ms);

    // ---- H2D transfer: CR structure (via connectivity) + face index maps ----
    //
    // Constructing d_cr from conn triggers H2D for row_offsets and column_indices
    // inside CRConnectivity (lazily, on first access, cached for future matrices).
    // Prefetching offdiag*_idx here so the first kernel launch doesn't pay for it.
    GpuTimer gpu;
    gpu.tic();

    cusp::cr_matrix<int, double, cusp::device_memory> matrix(conn);
    CUSP_LinearSystem ls(matrix);

    printf("start prefetch\n");
    // Prefetch face index maps; device_* methods are no-ops on subsequent calls.
    conn->device_offdiag01_idx();
    conn->device_offdiag10_idx();
    printf("end prefetch\n");

    float t_h2d_cr = gpu.toc();

    FaceArrays h_int = build_interior_faces(NX, NY, mu);
    FaceArrays h_bnd = build_boundary_faces(NX, NY, mu);
    const int  nInt  = (int)h_int.c0.size();
    const int  nBnd  = (int)h_bnd.c0.size();

    printf("end mesh build\n");

    gpu.tic();
    Mesh mesh(h_int, h_bnd);
    float t_h2d_faces = gpu.toc();

    DiffusionDiscretizationGPU discr;
    printf("start discr\n");

    discr.discretize(ls, mesh);
    printf("end discr\n");
                 

    // ---- CG solve ----
    const double cell_vol = hx * hy;

    CUSP_CGSolver solver;
    
    cusp::array1d<double, cusp::device_memory> x(nCells, 0.0);
    cusp::array1d<double, cusp::device_memory> b(nCells, cell_vol);

    solver.solve(ls, x, b, max_iter, use_standard_agg);

    return 0;

}
