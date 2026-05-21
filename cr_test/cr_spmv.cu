// Simple SpMV correctness test for cusp::cr_matrix.
//
// Test matrix (4x4):
//   [2  1  0  0]
//   [0  3  1  0]
//   [0  0  4  1]
//   [1  0  0  5]
//
// With x = [1, 1, 1, 1] the expected result is y = [3, 4, 5, 6].
//
// Two tests are run: one on the host (sequential) and one on the device (CUDA).

#include <cusp/cr_matrix.h>
#include <cusp/array1d.h>
#include <cusp/multiply.h>

#include <thrust/copy.h>

#include <cmath>
#include <cstdlib>
#include <iostream>

// ---- helpers ---------------------------------------------------------------

static void build_host_matrix(cusp::cr_matrix<int,float,cusp::host_memory>& A)
{
    // 4 rows, 4 cols, 4 off-diagonal nonzeros
    A.resize(4, 4, 4);

    A.diagonal_values[0] = 2.f;
    A.diagonal_values[1] = 3.f;
    A.diagonal_values[2] = 4.f;
    A.diagonal_values[3] = 5.f;

    A.row_offsets[0] = 0;
    A.row_offsets[1] = 1;
    A.row_offsets[2] = 2;
    A.row_offsets[3] = 3;
    A.row_offsets[4] = 4;

    A.column_indices[0] = 1;  A.values[0] = 1.f;   // A[0,1]
    A.column_indices[1] = 2;  A.values[1] = 1.f;   // A[1,2]
    A.column_indices[2] = 3;  A.values[2] = 1.f;   // A[2,3]
    A.column_indices[3] = 0;  A.values[3] = 1.f;   // A[3,0]
}

static void check(const cusp::array1d<float,cusp::host_memory>& y,
                  const float expected[], int n, const char* label)
{
    bool ok = true;
    for(int i = 0; i < n; ++i)
    {
        if(std::abs(y[i] - expected[i]) > 1e-5f)
        {
            std::cout << label << " FAIL: y[" << i << "] = " << y[i]
                      << ", expected " << expected[i] << "\n";
            ok = false;
        }
    }
    std::cout << label << (ok ? " PASS" : " FAIL") << "\n";
    if(!ok) std::exit(1);
}

// ---- tests -----------------------------------------------------------------

static void test_host()
{
    cusp::cr_matrix<int,float,cusp::host_memory> A;
    build_host_matrix(A);

    cusp::array1d<float,cusp::host_memory> x(4, 1.f);
    cusp::array1d<float,cusp::host_memory> y(4, 0.f);

    cusp::multiply(A, x, y);

    const float expected[] = {3.f, 4.f, 5.f, 6.f};
    check(y, expected, 4, "host  SpMV:");
}

static void test_device()
{
    cusp::cr_matrix<int,float,cusp::host_memory> A_h;
    build_host_matrix(A_h);

    // Manual host->device copy (cusp::convert for cr_matrix not yet implemented).
    cusp::cr_matrix<int,float,cusp::device_memory> A_d;
    A_d.resize(A_h.num_rows, A_h.num_cols, A_h.num_entries);
    thrust::copy(A_h.diagonal_values.begin(), A_h.diagonal_values.end(), A_d.diagonal_values.begin());
    thrust::copy(A_h.row_offsets.begin(),     A_h.row_offsets.end(),     A_d.row_offsets.begin());
    thrust::copy(A_h.column_indices.begin(),  A_h.column_indices.end(),  A_d.column_indices.begin());
    thrust::copy(A_h.values.begin(),          A_h.values.end(),          A_d.values.begin());

    cusp::array1d<float,cusp::device_memory> x(4, 1.f);
    cusp::array1d<float,cusp::device_memory> y(4, 0.f);

    cusp::multiply(A_d, x, y);

    cusp::array1d<float,cusp::host_memory> y_h(y);

    const float expected[] = {3.f, 4.f, 5.f, 6.f};
    check(y_h, expected, 4, "device SpMV:");
}

int main()
{
    test_host();
    test_device();
    return 0;
}
