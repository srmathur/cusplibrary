/*
 * save_matrix.cu — Build the 2D diffusion CR matrix and RHS, then write both
 * to binary files.
 *
 * Matrix is written in CUSP binary COO format (same as cusp::io::write_binary_file).
 * The format is:
 *   [size_t num_rows] [size_t num_cols] [size_t num_entries]
 *   [int row_indices x num_entries]
 *   [int col_indices x num_entries]
 *   [double values   x num_entries]
 * Entries are sorted by (row, col).  Diagonal entries are included explicitly.
 *
 * RHS is written as:
 *   [size_t n] [double values x n]
 *
 * Usage: ./save_matrix <grid_size> [output_prefix]
 *   grid_size     — NX = NY (uniform square grid)
 *   output_prefix — prefix for output files (default: "diffusion")
 *                   produces <prefix>_matrix.bin and <prefix>_rhs.bin
 */

#include <cusp/cr_matrix.h>
#include <cusp/coo_matrix.h>
#include <cusp/array1d.h>
#include <cusp/io/binary.h>

#include <thrust/copy.h>
#include <thrust/sort.h>
#include <thrust/sequence.h>

#include <cstdio>
#include <cmath>
#include <cassert>
#include <vector>
#include <string>
#include <fstream>
#include <algorithm>

// ============================================================
// Types
// ============================================================

using HostCR = cusp::cr_matrix<int, double, cusp::host_memory>;

struct FaceArrays {
    std::vector<int>    c0, c1;
    std::vector<double> diffCoeff;
};

// ============================================================
// CR sparsity + face index maps
// ============================================================

HostCR build_2d_cr_host(int NX, int NY,
                         std::vector<int>& od01_out,
                         std::vector<int>& od10_out)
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

    auto conn = std::make_shared<cusp::CRConnectivity<int, cusp::host_memory>>(
        nCells, nCells, nnz_offdiag, /*num_faces=*/0);
    thrust::copy(row_off.begin(), row_off.end(), conn->row_offsets.begin());
    thrust::copy(col_idx.begin(), col_idx.end(), conn->column_indices.begin());

    od01_out = std::move(od01);
    od10_out = std::move(od10);
    return HostCR(conn);
}

// ============================================================
// Face geometry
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
        for (int i = 0; i < NX - 1; i++) {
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
    for (int i = 0; i < NX; i++) { fa.c0[f] = i;            fa.diffCoeff[f] = dc_h; f++; }
    for (int i = 0; i < NX; i++) { fa.c0[f] = (NY-1)*NX+i;  fa.diffCoeff[f] = dc_h; f++; }
    const double dc_v = mu * hy / hx;
    for (int j = 0; j < NY; j++) { fa.c0[f] = j*NX;          fa.diffCoeff[f] = dc_v; f++; }
    for (int j = 0; j < NY; j++) { fa.c0[f] = j*NX+(NX-1);   fa.diffCoeff[f] = dc_v; f++; }
    return fa;
}

// ============================================================
// Assembly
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
// Convert CR to full COO (off-diagonal + diagonal)
// ============================================================

cusp::coo_matrix<int, double, cusp::host_memory>
cr_to_coo(const HostCR& A)
{
    const int n           = A.num_rows;
    const int nnz_offdiag = A.num_entries;
    const int nnz_total   = nnz_offdiag + n;

    cusp::coo_matrix<int, double, cusp::host_memory> coo(n, n, nnz_total);

    int idx = 0;
    for (int row = 0; row < n; row++) {
        for (int k = A.row_offsets[row]; k < A.row_offsets[row+1]; k++) {
            coo.row_indices[idx]    = row;
            coo.column_indices[idx] = A.column_indices[k];
            coo.values[idx]         = A.values[k];
            idx++;
        }
    }
    for (int row = 0; row < n; row++) {
        coo.row_indices[idx]    = row;
        coo.column_indices[idx] = row;
        coo.values[idx]         = A.diagonal_values[row];
        idx++;
    }

    coo.sort_by_row_and_column();
    return coo;
}

// ============================================================
// Write RHS as binary: [size_t n][double x n]
// ============================================================

void write_rhs_binary(const cusp::array1d<double, cusp::host_memory>& b,
                      const std::string& filename)
{
    std::ofstream f(filename, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "error: cannot open '%s' for writing\n", filename.c_str());
        std::exit(1);
    }
    size_t n = b.size();
    f.write(reinterpret_cast<const char*>(&n), sizeof(size_t));
    f.write(reinterpret_cast<const char*>(&b[0]), n * sizeof(double));
}

// ============================================================
// Main
// ============================================================

int main(int argc, char* argv[])
{
    if (argc < 2 || argc > 3) {
        std::fprintf(stderr, "Usage: %s <grid_size> [output_prefix]\n", argv[0]);
        return 1;
    }

    const int NX     = std::atoi(argv[1]);
    const int NY     = NX;
    const int nCells = NX * NY;
    const double mu  = 1.0;

    std::string prefix = (argc == 3) ? argv[2] : "diffusion";
    std::string mat_file = prefix + "_matrix.bin";
    std::string rhs_file = prefix + "_rhs.bin";

    printf("Grid: %d x %d  (%d cells)\n", NX, NY, nCells);

    // ---- Build sparsity ----
    std::vector<int> od01, od10;
    HostCR A = build_2d_cr_host(NX, NY, od01, od10);

    // ---- Face geometry ----
    FaceArrays h_int = build_interior_faces(NX, NY, mu);
    FaceArrays h_bnd = build_boundary_faces(NX, NY, mu);

    // ---- Assembly ----
    assemble_cpu(A, h_int, h_bnd, od01, od10);

    // ---- RHS ----
    const double hx = 1.0 / NX, hy = 1.0 / NY;
    const double cell_vol = hx * hy;
    cusp::array1d<double, cusp::host_memory> b(nCells, cell_vol);

    // ---- Convert CR -> full COO ----
    cusp::coo_matrix<int, double, cusp::host_memory> coo = cr_to_coo(A);
    printf("Matrix: %d x %d, nnz = %zu\n", coo.num_rows, coo.num_cols, coo.num_entries);

    // ---- Write matrix ----
    cusp::io::write_matrix_market_file(coo, mat_file);
    printf("Wrote matrix -> %s\n", mat_file.c_str());

    // ---- Write RHS ----
    write_rhs_binary(b, rhs_file);
    printf("Wrote rhs    -> %s  (n=%d)\n", rhs_file.c_str(), nCells);

    return 0;
}
