/*
 *  Copyright 2008-2014 NVIDIA Corporation
 *
 *  Licensed under the Apache License, Version 2.0 (the "License");
 *  you may not use this file except in compliance with the License.
 *  You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 *  Unless required by applicable law or agreed to in writing, software
 *  distributed under the License is distributed on an "AS IS" BASIS,
 *  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  See the License for the specific language governing permissions and
 *  limitations under the License.
 */

#include <cusp/array1d.h>
#include <cusp/array2d.h>
#include <cusp/blas/blas.h>
#include <cusp/copy.h>
#include <cusp/coo_matrix.h>
#include <cusp/elementwise.h>
#include <cusp/format_utils.h>
#include <cusp/multiply.h>
#include <cusp/graph/vertex_coloring.h>

#include <cusp/detail/lu.h>

#include <cusp/precond/aggregation/aggregate.h>
#include <cusp/precond/aggregation/restrict.h>
#include <cusp/precond/aggregation/tentative.h>

#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/for_each.h>
#include <thrust/functional.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/discard_iterator.h>
#include <thrust/iterator/permutation_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/scatter.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform.h>

namespace cusp
{
namespace precond
{

// ============================================================================
// Internal helpers (anonymous namespace avoids ODR conflicts)
// ============================================================================
namespace
{

struct logical_not_pred {
    __host__ __device__ bool operator()(bool x) const { return !x; }
};

template <typename ValueType>
struct jacobi_update_functor
{
    ValueType omega;
    jacobi_update_functor(ValueType omega) : omega(omega) {}

    // (x_i, (b_i, Ax_i, diag_i))  →  x_i + omega*(b_i - Ax_i)/diag_i
    template <typename Tuple>
    __host__ __device__
    ValueType operator()(ValueType x_i, const Tuple& t) const
    {
        return x_i + omega * (thrust::get<0>(t) - thrust::get<1>(t))
                             / thrust::get<2>(t);
    }
};

template <typename ValueType>
struct cr_is_strong_connection
{
    double theta_sq;
    cr_is_strong_connection(double theta) : theta_sq(theta * theta) {}

    template <typename Tuple>
    __host__ __device__
    bool operator()(const Tuple& t) const
    {
        using cusp::abs;
        double aij = (double)abs(thrust::get<0>(t));
        double aii = (double)abs(thrust::get<1>(t));
        double ajj = (double)abs(thrust::get<2>(t));
        return (aij * aij) >= theta_sq * (aii * ajj);
    }
};

template <typename ValueType>
struct scale_lambda_over_diag
{
    ValueType lambda;
    scale_lambda_over_diag(ValueType lambda) : lambda(lambda) {}
    __host__ __device__
    ValueType operator()(ValueType v, ValueType d) const { return v * lambda / d; }
};

// ---- make an off-diagonal CSR view of a CR matrix or view ------------------

template <typename CRMatrix>
auto make_offdiag_view(const CRMatrix& A)
{
    return cusp::make_csr_matrix_view(
        A.num_rows, A.num_cols, A.num_entries,
        cusp::make_array1d_view(A.row_offsets),
        cusp::make_array1d_view(A.column_indices),
        cusp::make_array1d_view(A.values));
}

// ---- CR strength of connection: strong iff |A[i,j]|^2 >= θ²·|d[i]|·|d[j]| -

template <typename CRMatrix, typename COOMatrix>
void cr_strength(const CRMatrix& A, COOMatrix& S, double theta)
{
    typedef typename CRMatrix::index_type   IndexType;
    typedef typename CRMatrix::value_type   ValueType;
    typedef typename CRMatrix::memory_space MemorySpace;

    const size_t nnz = A.num_entries;

    cusp::array1d<IndexType, MemorySpace> row_indices(nnz);
    cusp::offsets_to_indices(A.row_offsets, row_indices);

    cusp::array1d<bool, MemorySpace> is_strong(nnz);
    thrust::transform(
        thrust::make_zip_iterator(::cuda::std::make_tuple(
            A.values.begin(),
            thrust::make_permutation_iterator(A.diagonal_values.begin(), row_indices.begin()),
            thrust::make_permutation_iterator(A.diagonal_values.begin(), A.column_indices.begin()))),
        thrust::make_zip_iterator(::cuda::std::make_tuple(
            A.values.end(),
            thrust::make_permutation_iterator(A.diagonal_values.begin(), row_indices.end()),
            thrust::make_permutation_iterator(A.diagonal_values.begin(), A.column_indices.end()))),
        is_strong.begin(),
        cr_is_strong_connection<ValueType>(theta));

    IndexType nnz_strong = thrust::count(is_strong.begin(), is_strong.end(), true);
    S.resize(A.num_rows, A.num_cols, nnz_strong);

    thrust::copy_if(row_indices.begin(),      row_indices.end(),
                    is_strong.begin(),
                    S.row_indices.begin(),    ::cuda::std::identity{});
    thrust::copy_if(A.column_indices.begin(), A.column_indices.end(),
                    is_strong.begin(),
                    S.column_indices.begin(), ::cuda::std::identity{});
    thrust::copy_if(A.values.begin(),         A.values.end(),
                    is_strong.begin(),
                    S.values.begin(),         ::cuda::std::identity{});
}

// ---- spectral radius of D^{-1}A for a CR matrix or view (power iteration) --

template <typename CRMatrix>
double cr_estimate_rho_DinvA(const CRMatrix& A)
{
    typedef typename CRMatrix::value_type   ValueType;
    typedef typename CRMatrix::memory_space MemorySpace;
    typedef typename cusp::norm_type<ValueType>::type NormType;

    const size_t N = A.num_rows;

    cusp::array1d<ValueType, MemorySpace> x(N), y(N);
    cusp::copy(cusp::random_array<ValueType>(N), x);

    for (int iter = 0; iter < 8; iter++)
    {
        NormType nrm = cusp::blas::nrmmax(x);
        if (nrm > NormType(0))
            cusp::blas::scal(x, ValueType(NormType(1) / nrm));

        cusp::multiply(A, x, y);

        thrust::transform(y.begin(), y.end(),
                          A.diagonal_values.begin(),
                          y.begin(),
                          ::cuda::std::divides<ValueType>());
        x.swap(y);
        // After swap: x = D^{-1}A*(prev x_normalized), y = prev x_normalized
    }
    return (NormType)cusp::blas::nrm2(x) / cusp::blas::nrm2(y);
}

// ---- scale rows of a CSR matrix in-place by a vector -----------------------

template <typename CSRMatrix, typename DiagVector>
void scale_csr_rows_inplace(CSRMatrix& M, const DiagVector& diag)
{
    typedef typename CSRMatrix::index_type   IndexType;
    typedef typename CSRMatrix::value_type   ValueType;
    typedef typename CSRMatrix::memory_space MemorySpace;

    cusp::array1d<IndexType, MemorySpace> row_idx(M.num_entries);
    cusp::offsets_to_indices(M.row_offsets, row_idx);

    thrust::transform(
        M.values.begin(), M.values.end(),
        thrust::make_permutation_iterator(diag.begin(), row_idx.begin()),
        M.values.begin(),
        ::cuda::std::multiplies<ValueType>());
}

// ---- CR-aware smooth prolongator -------------------------------------------
//   P = (1 - ω/ρ) T - (ω/ρ) D^{-1} A_offdiag T

template <typename CRMatrix, typename CSRMatrix>
void cr_smooth_prolongator(const CRMatrix& A, const CSRMatrix& T,
                            CSRMatrix& P, double rho, double omega)
{
    typedef typename CRMatrix::index_type   IndexType;
    typedef typename CRMatrix::value_type   ValueType;
    typedef typename CRMatrix::memory_space MemorySpace;

    const ValueType lambda = ValueType(omega / rho);

    // temp = A_offdiag * T
    auto A_off = make_offdiag_view(A);
    CSRMatrix temp;
    cusp::multiply(A_off, T, temp);

    // Scale rows of temp: temp[i,j] *= lambda / diag[i]
    {
        cusp::array1d<IndexType, MemorySpace> row_idx(temp.num_entries);
        cusp::offsets_to_indices(temp.row_offsets, row_idx);
        thrust::transform(
            temp.values.begin(), temp.values.end(),
            thrust::make_permutation_iterator(A.diagonal_values.begin(), row_idx.begin()),
            temp.values.begin(),
            scale_lambda_over_diag<ValueType>(lambda));
    }

    // T_scaled = (1 - lambda) * T  (copy then scale)
    CSRMatrix T_scaled(T);
    cusp::blas::scal(T_scaled.values, ValueType(ValueType(1) - lambda));

    // P = T_scaled - temp
    cusp::subtract(T_scaled, temp, P);
}

// ---- CSR → CR: extract diagonal to form CR format --------------------------
//   Precondition: exactly one diagonal entry per row.
//   Derived formula: cr_offsets[i] = csr_offsets[i] - i
//
//   The sparsity pattern is captured in a CRConnectivity (no face maps needed
//   for algebraically-constructed matrices).  The cr_matrix is then built from
//   that connectivity so the pattern remains accessible to callers.

template <typename IndexType, typename ValueType, typename MemorySpace>
cusp::cr_matrix<IndexType, ValueType, MemorySpace>
csr_to_cr(const cusp::csr_matrix<IndexType, ValueType, MemorySpace>& A_csr)
{
    const size_t N           = A_csr.num_rows;
    const size_t nnz_total   = A_csr.num_entries;
    const size_t nnz_offdiag = nnz_total - N;

    // Build the sparsity structure into a same-space connectivity (no face maps).
    auto conn = std::make_shared<cusp::CRConnectivity<IndexType, MemorySpace>>(
        N, A_csr.num_cols, nnz_offdiag, /*num_faces=*/0);

    cusp::array1d<IndexType, MemorySpace> row_indices(nnz_total);
    cusp::offsets_to_indices(A_csr.row_offsets, row_indices);

    cusp::array1d<bool, MemorySpace> is_diag(nnz_total);
    thrust::transform(row_indices.begin(), row_indices.end(),
                      A_csr.column_indices.begin(),
                      is_diag.begin(),
                      ::cuda::std::equal_to<IndexType>());

    // cr_offsets[i] = csr_offsets[i] - i
    thrust::transform(A_csr.row_offsets.begin(), A_csr.row_offsets.end(),
                      thrust::make_counting_iterator<IndexType>(0),
                      conn->row_offsets.begin(),
                      ::cuda::std::minus<IndexType>());

    thrust::copy_if(A_csr.column_indices.begin(), A_csr.column_indices.end(),
                    is_diag.begin(),
                    conn->column_indices.begin(),
                    logical_not_pred());

    cusp::cr_matrix<IndexType, ValueType, MemorySpace> A_cr(conn);

    thrust::scatter_if(A_csr.values.begin(),      A_csr.values.end(),
                       row_indices.begin(),
                       is_diag.begin(),
                       A_cr.diagonal_values.begin());

    thrust::copy_if(A_csr.values.begin(), A_csr.values.end(),
                    is_diag.begin(),
                    A_cr.values.begin(),
                    logical_not_pred());

    return A_cr;
}

// ---- CR-aware Galerkin product: R * A * P → CR format ----------------------
//   A * P = D_diag * P + A_offdiag * P  (avoids forming full A as CSR)
//   MatrixType may be cr_matrix or cr_matrix_view.

template <typename MatrixType,
          typename IndexType, typename ValueType, typename MemorySpace>
cusp::cr_matrix<IndexType, ValueType, MemorySpace>
cr_galerkin_product(
        const MatrixType&                                           A,
        const cusp::csr_matrix<IndexType, ValueType, MemorySpace>& P,
        const cusp::csr_matrix<IndexType, ValueType, MemorySpace>& R)
{
    typedef cusp::csr_matrix<IndexType, ValueType, MemorySpace> CSRMatrix;

    // DP = diag(D) * P  (scale each row i of P by diagonal[i])
    CSRMatrix DP(P);
    scale_csr_rows_inplace(DP, A.diagonal_values);

    // AoffP = A_offdiag * P
    auto A_off = make_offdiag_view(A);
    CSRMatrix AoffP;
    cusp::multiply(A_off, P, AoffP);

    // AP = DP + AoffP
    CSRMatrix AP;
    cusp::add(DP, AoffP, AP);

    // RAP = R * AP
    CSRMatrix RAP_csr;
    cusp::multiply(R, AP, RAP_csr);

    return csr_to_cr(RAP_csr);
}

// ---- Convert coarsest CR matrix or view to dense host array2d (for LU) -----

template <typename MatrixType>
void cr_to_dense_host(
        const MatrixType& A,
        cusp::array2d<typename MatrixType::value_type, cusp::host_memory>& D)
{
    typedef typename MatrixType::index_type IndexType;
    typedef typename MatrixType::value_type ValueType;

    const size_t N = A.num_rows;
    D = cusp::array2d<ValueType, cusp::host_memory>(N, N, ValueType(0));

    // Pull the four CR arrays to host (no-op copies when already host_memory).
    cusp::array1d<ValueType, cusp::host_memory> h_diag(A.diagonal_values);
    cusp::array1d<IndexType, cusp::host_memory> h_offsets(A.row_offsets);
    cusp::array1d<IndexType, cusp::host_memory> h_cols(A.column_indices);
    cusp::array1d<ValueType, cusp::host_memory> h_vals(A.values);

    for (size_t i = 0; i < N; i++)
    {
        D(i, i) = h_diag[i];
        for (IndexType jj = h_offsets[i]; jj < h_offsets[i+1]; jj++)
            D(i, h_cols[jj]) = h_vals[jj];
    }
}

// ---- CR-native Gauss-Seidel per-row update functor --------------------------
//   Updates x[row] = (b[row] - sum_{j in offdiag(row)} A[row,j]*x[j]) / diag[row].
//   Diagonal is taken from a separate array (CR format), not from A.values.
//   Safe to execute in parallel for all rows in the same vertex-coloring group.

template <typename IndexType, typename ValueType>
struct gs_cr_update_functor {
    const IndexType* Ap;    // off-diagonal row offsets
    const IndexType* Aj;    // off-diagonal column indices
    const ValueType* Av;    // off-diagonal values
    const ValueType* diag;  // diagonal_values (separate from Av)
          ValueType* x;
    const ValueType* b;

    __host__ __device__
    void operator()(IndexType row) const {
        ValueType rsum = 0;
        for (IndexType jj = Ap[row]; jj < Ap[row + 1]; jj++)
            rsum += Av[jj] * x[Aj[jj]];
        x[row] = (b[row] - rsum) / diag[row];
    }
};

// ---- Compute GS vertex-coloring data for a CR matrix or view ----------------
//   Builds ordering[] (rows sorted by color) and color_offsets[] (host-side
//   prefix sums into ordering).  Mirrors cusp::relaxation::gauss_seidel ctor.

template <typename CRMatrixOrView, typename IntDevVector, typename IntHostVector>
void compute_gs_coloring(const CRMatrixOrView& A,
                         IntDevVector& ordering,
                         IntHostVector& color_offsets)
{
    typedef typename CRMatrixOrView::memory_space MemorySpace;

    // Use the off-diagonal CSR view — vertex coloring only needs adjacency.
    auto offdiag = make_offdiag_view(A);

    cusp::array1d<int, MemorySpace> colors(A.num_rows);
    int max_colors = (int)cusp::graph::vertex_coloring(offdiag, colors);

    ordering.resize(A.num_rows);
    thrust::sequence(ordering.begin(), ordering.end());
    thrust::sort_by_key(colors.begin(), colors.end(), ordering.begin());

    cusp::array1d<int, MemorySpace> temp(max_colors + 1);
    thrust::reduce_by_key(colors.begin(), colors.end(),
                          thrust::constant_iterator<int>(1),
                          thrust::make_discard_iterator(),
                          temp.begin());
    thrust::exclusive_scan(temp.begin(), temp.end(), temp.begin(), 0);
    color_offsets = temp;   // device→host copy when MemorySpace = device_memory
}

} // anonymous namespace

// ============================================================================
// cr_smoothed_aggregation — method implementations
// ============================================================================

template <typename MatrixView>
cr_smoothed_aggregation<MatrixView>
::cr_smoothed_aggregation(const CRMatrixView& A,
                           double theta_, double omega_,
                           size_t max_levels_, size_t min_coarse_,
                           bool standard_agg_,
                           CRSmootherKind smoother_,
                           CRGSSweep gs_sweep_,
                           CRCycleKind cycle_kind_,
                           bool correction_scaling_)
    : cusp::linear_operator<ValueType, MemorySpace>(A.num_rows, A.num_cols),
      fine_view(A),
      fine_rho_DinvA(0.0),
      max_levels_count(max_levels_),
      min_level_size(min_coarse_),
      theta(theta_),
      omega(omega_),
      standard_agg(standard_agg_),
      smoother_kind(smoother_),
      gs_sweep(gs_sweep_),
      cycle_kind(cycle_kind_),
      correction_scaling(correction_scaling_)
{
    build_hierarchy(A);
}

// ---- build_hierarchy -------------------------------------------------------

template <typename MatrixView>
void cr_smoothed_aggregation<MatrixView>
::build_hierarchy(const CRMatrixView& A_fine)
{
    levels.reserve(max_levels_count);
    fine_B.assign(A_fine.num_rows, ValueType(1));

    // First extension: from the fine-level view (no copy of fine data).
    if (A_fine.num_rows > min_level_size && levels.size() < max_levels_count)
        extend_hierarchy_from(A_fine, fine_B, fine_P, fine_R, fine_rho_DinvA);

    // Subsequent extensions: from owned coarse matrices.
    while (!levels.empty()
           && levels.back().A->num_rows > min_level_size
           && levels.size() < max_levels_count)
    {
        Level& parent = levels.back();
        extend_hierarchy_from(*parent.A, parent.B, parent.P, parent.R, parent.rho_DinvA);
    }

    // GS: compute vertex colorings for every level that gets smoothed.
    if (smoother_kind == CRSmootherKind::GaussSeidel)
    {
        // Fine level: reuse a cached coloring when the connectivity object
        // persists across solver rebuilds (same sparsity, new values).
        auto conn = A_fine.connectivity;
        if (conn && conn->has_gs_coloring())
        {
            fine_gs_ordering      = conn->gs_ordering();
            fine_gs_color_offsets = conn->gs_color_offsets();
        }
        else
        {
            compute_gs_coloring(A_fine, fine_gs_ordering, fine_gs_color_offsets);
            if (conn)
                conn->set_gs_coloring(fine_gs_ordering, fine_gs_color_offsets);
        }
        // Coarse levels: topology changes with each rebuild, so no caching.
        for (Level& lev : levels)
            compute_gs_coloring(*lev.A, lev.gs_ordering, lev.gs_color_offsets);
    }

    initialize_coarse_solver();

    // Allocate fine-level workspaces.
    const size_t N_fine = A_fine.num_rows;
    fine_x.resize(N_fine, ValueType(0));
    fine_b.resize(N_fine, ValueType(0));
    fine_residual.resize(N_fine, ValueType(0));
    fine_work.resize(N_fine, ValueType(0));

    // Allocate coarse-level workspaces.
    for (Level& lev : levels)
    {
        const size_t N = lev.A->num_rows;
        lev.x.resize(N, ValueType(0));
        lev.b.resize(N, ValueType(0));
        lev.residual.resize(N, ValueType(0));
        lev.work.resize(N, ValueType(0));
    }
}

// ---- extend_hierarchy_from -------------------------------------------------
//   Works with any MatrixType that has the cr_matrix interface (both cr_matrix
//   and cr_matrix_view qualify).

template <typename MatrixView>
template <typename MatrixType>
void cr_smoothed_aggregation<MatrixView>
::extend_hierarchy_from(const MatrixType& A, Vector& B_parent,
                         CSRMatrix& P_parent, CSRMatrix& R_parent,
                         double& rho_parent)
{
    using cusp::precond::aggregation::standard_aggregate;
    using cusp::precond::aggregation::mis_aggregate;
    using cusp::precond::aggregation::fit_candidates;
    using cusp::precond::aggregation::form_restriction;

    // Strength of connection (off-diagonal COO of strong entries).
    cusp::coo_matrix<IndexType, ValueType, MemorySpace> S;
    cr_strength(A, S, theta);

    IndexVector aggregates(A.num_rows, IndexType(0));
    IndexVector roots(A.num_rows);
    if (standard_agg)
        standard_aggregate(S, aggregates, roots);
    else
        mis_aggregate(S, aggregates, roots);

    // Tentative prolongator + coarse near-nullspace.
    CSRMatrix T;
    Vector B_coarse;
    fit_candidates(aggregates, B_parent, T, B_coarse);

    // Spectral radius of D^{-1}A.
    rho_parent = cr_estimate_rho_DinvA(A);

    // Smoothed prolongator.
    cr_smooth_prolongator(A, T, P_parent, rho_parent, omega);

    // Restriction R = P^T.
    form_restriction(P_parent, R_parent);

    // Galerkin product → new coarse level.
    // push_back is safe: levels was reserved to max_levels_count.
    levels.push_back(Level());
    levels.back().A = std::make_shared<CRMatrix>(
        cr_galerkin_product(A, P_parent, R_parent));
    levels.back().rho_DinvA = 0.0;
    levels.back().B.swap(B_coarse);
}

// ---- initialize_coarse_solver ----------------------------------------------

template <typename MatrixView>
void cr_smoothed_aggregation<MatrixView>
::initialize_coarse_solver()
{
    size_t N;
    if (levels.empty())
    {
        // Fine level is small enough to solve directly.
        N = fine_view.num_rows;
        cr_to_dense_host(fine_view, coarse_lu);
    }
    else
    {
        const CRMatrix& A_coarse = *levels.back().A;
        N = A_coarse.num_rows;
        cr_to_dense_host(A_coarse, coarse_lu);
    }

    coarse_pivot.resize(N);
    cusp::detail::lu_factor(coarse_lu, coarse_pivot);
    coarse_b_h.resize(N);
    coarse_x_h.resize(N);
}

// ---- coarse_solve ----------------------------------------------------------

template <typename MatrixView>
void cr_smoothed_aggregation<MatrixView>
::coarse_solve(const Vector& b, Vector& x) const
{
    cusp::copy(b, coarse_b_h);
    cusp::detail::lu_solve(coarse_lu, coarse_pivot, coarse_b_h, coarse_x_h);
    cusp::copy(coarse_x_h, x);
}

// ---- jacobi_sweep_impl -----------------------------------------------------
//   x += ω/ρ · D^{-1} · (b − A·x)
//   MatrixType may be cr_matrix or cr_matrix_view.

template <typename MatrixView>
template <typename MatrixType>
void cr_smoothed_aggregation<MatrixView>
::jacobi_sweep_impl(const MatrixType& A, double rho_DinvA,
                     const Vector& b, Vector& x, Vector& work)
{
    cusp::multiply(A, x, work);

    const ValueType step = ValueType(omega / rho_DinvA);
    thrust::transform(
        x.begin(), x.end(),
        thrust::make_zip_iterator(::cuda::std::make_tuple(
            b.begin(),
            work.begin(),
            A.diagonal_values.begin())),
        x.begin(),
        jacobi_update_functor<ValueType>(step));
}

// ---- gauss_seidel_sweep_impl -----------------------------------------------
//   One GS sweep (forward, backward, or symmetric) over a CR matrix.
//   Rows within each color group are updated in parallel via thrust::for_each;
//   color groups are processed sequentially to respect GS dependencies.

template <typename MatrixView>
template <typename MatrixType>
void cr_smoothed_aggregation<MatrixView>
::gauss_seidel_sweep_impl(
    const MatrixType& A,
    const cusp::array1d<int, MemorySpace>& ordering,
    const cusp::array1d<int, cusp::host_memory>& color_offsets,
    const Vector& b, Vector& x)
{
    using Func = gs_cr_update_functor<IndexType, ValueType>;
    Func f {
        thrust::raw_pointer_cast(&A.row_offsets[0]),
        thrust::raw_pointer_cast(&A.column_indices[0]),
        thrust::raw_pointer_cast(&A.values[0]),
        thrust::raw_pointer_cast(&A.diagonal_values[0]),
        thrust::raw_pointer_cast(&x[0]),
        thrust::raw_pointer_cast(&b[0])
    };

    const int ncolors = (int)color_offsets.size() - 1;

    if (gs_sweep == CRGSSweep::Forward || gs_sweep == CRGSSweep::Symmetric)
    {
        for (int c = 0; c < ncolors; ++c)
            thrust::for_each(ordering.begin() + color_offsets[c],
                             ordering.begin() + color_offsets[c + 1],
                             f);
    }
    if (gs_sweep == CRGSSweep::Backward || gs_sweep == CRGSSweep::Symmetric)
    {
        for (int c = ncolors - 1; c >= 0; --c)
            thrust::for_each(ordering.begin() + color_offsets[c],
                             ordering.begin() + color_offsets[c + 1],
                             f);
    }
}

// ---- apply_scaled_correction -----------------------------------------------
//   If correction_scaling: x += α*c, α = r^T c / c^T A c  (optimal A-projection).
//   Otherwise:             x += c  (standard unscaled correction).
//   Precondition when correction_scaling: work contains the saved residual r.
//   Postcondition: work is clobbered (holds A*c or r depending on branch taken).

template <typename MatrixView>
template <typename MatrixType>
void cr_smoothed_aggregation<MatrixView>
::apply_scaled_correction(const MatrixType& A,
                           const Vector& c, Vector& work, Vector& x)
{
    if (correction_scaling)
    {
        // work currently holds r (saved before prolongation).
        const ValueType r_dot_c = cusp::blas::dot(work, c);
        cusp::multiply(A, c, work);                              // work = A*c
        const ValueType c_dot_Ac = cusp::blas::dot(c, work);
        const ValueType alpha = (c_dot_Ac > ValueType(0))
                                ? r_dot_c / c_dot_Ac
                                : ValueType(1);
        cusp::blas::axpy(c, x, alpha);
    }
    else
    {
        cusp::blas::axpy(c, x, ValueType(1));
    }
}

// ---- do_cycle --------------------------------------------------------------
//   lvl == 0                → fine level (uses fine_view and fine_* workspaces)
//   0 < lvl < levels.size() → coarse level levels[lvl-1]
//   lvl == levels.size()    → coarsest: direct solve
//
//   kind controls V / W / F behaviour:
//     V — one coarse correction (classic V-cycle)
//     W — two coarse corrections, both recursive W-cycles
//     F — two coarse corrections: first is recursive F-cycle, second is V-cycle

template <typename MatrixView>
void cr_smoothed_aggregation<MatrixView>
::do_cycle(size_t lvl, const Vector& b, Vector& x, CRCycleKind kind)
{
    if (lvl == levels.size())
    {
        coarse_solve(b, x);
        return;
    }

#define CRSA_SMOOTH(A_, rho_, b_, x_, work_, ord_, coff_)              \
    do {                                                                \
        if (smoother_kind == CRSmootherKind::Jacobi)                   \
            jacobi_sweep_impl((A_), (rho_), (b_), (x_), (work_));     \
        else                                                            \
            gauss_seidel_sweep_impl((A_), (ord_), (coff_), (b_), (x_)); \
    } while (0)

    if (lvl == 0)
    {
        // Fine level: use fine_view and fine workspaces; no data copied.
        CRSA_SMOOTH(fine_view, fine_rho_DinvA, b, x, fine_work,
                    fine_gs_ordering, fine_gs_color_offsets);

        cusp::multiply(fine_view, x, fine_residual);
        cusp::blas::axpby(b, fine_residual, fine_residual, ValueType(1), ValueType(-1));

        if (correction_scaling)
            cusp::copy(fine_residual, fine_work);  // save r; fine_work is idle between smooths
        cusp::multiply(fine_R, fine_residual, levels[0].b);
        cusp::blas::fill(levels[0].x, ValueType(0));
        do_cycle(1, levels[0].b, levels[0].x, kind);

        cusp::multiply(fine_P, levels[0].x, fine_residual);  // fine_residual = c
        apply_scaled_correction(fine_view, fine_residual, fine_work, x);

        // W/F: second coarse correction.
        if (kind == CRCycleKind::W || kind == CRCycleKind::F)
        {
            cusp::multiply(fine_view, x, fine_residual);
            cusp::blas::axpby(b, fine_residual, fine_residual, ValueType(1), ValueType(-1));

            if (correction_scaling)
                cusp::copy(fine_residual, fine_work);
            cusp::multiply(fine_R, fine_residual, levels[0].b);
            cusp::blas::fill(levels[0].x, ValueType(0));
            do_cycle(1, levels[0].b, levels[0].x,
                     (kind == CRCycleKind::W) ? CRCycleKind::W : CRCycleKind::V);

            cusp::multiply(fine_P, levels[0].x, fine_residual);  // fine_residual = c2
            apply_scaled_correction(fine_view, fine_residual, fine_work, x);
        }

        CRSA_SMOOTH(fine_view, fine_rho_DinvA, b, x, fine_work,
                    fine_gs_ordering, fine_gs_color_offsets);
    }
    else
    {
        Level& lev = levels[lvl - 1];

        CRSA_SMOOTH(*lev.A, lev.rho_DinvA, b, x, lev.work,
                    lev.gs_ordering, lev.gs_color_offsets);

        cusp::multiply(*lev.A, x, lev.residual);
        cusp::blas::axpby(b, lev.residual, lev.residual, ValueType(1), ValueType(-1));

        if (correction_scaling)
            cusp::copy(lev.residual, lev.work);  // save r; lev.work is idle between smooths
        cusp::multiply(lev.R, lev.residual, levels[lvl].b);
        cusp::blas::fill(levels[lvl].x, ValueType(0));
        do_cycle(lvl + 1, levels[lvl].b, levels[lvl].x, kind);

        cusp::multiply(lev.P, levels[lvl].x, lev.residual);  // lev.residual = c
        apply_scaled_correction(*lev.A, lev.residual, lev.work, x);

        // W/F: second coarse correction.
        if (kind == CRCycleKind::W || kind == CRCycleKind::F)
        {
            cusp::multiply(*lev.A, x, lev.residual);
            cusp::blas::axpby(b, lev.residual, lev.residual, ValueType(1), ValueType(-1));

            if (correction_scaling)
                cusp::copy(lev.residual, lev.work);
            cusp::multiply(lev.R, lev.residual, levels[lvl].b);
            cusp::blas::fill(levels[lvl].x, ValueType(0));
            do_cycle(lvl + 1, levels[lvl].b, levels[lvl].x,
                     (kind == CRCycleKind::W) ? CRCycleKind::W : CRCycleKind::V);

            cusp::multiply(lev.P, levels[lvl].x, lev.residual);  // lev.residual = c2
            apply_scaled_correction(*lev.A, lev.residual, lev.work, x);
        }

        CRSA_SMOOTH(*lev.A, lev.rho_DinvA, b, x, lev.work,
                    lev.gs_ordering, lev.gs_color_offsets);
    }

#undef CRSA_SMOOTH
}

// ---- operator() ------------------------------------------------------------

template <typename MatrixView>
template <typename Array1, typename Array2>
void cr_smoothed_aggregation<MatrixView>
::operator()(const Array1& b, Array2& x)
{
    Vector b_vec(b.size());
    cusp::copy(b, b_vec);
    Vector x_vec(x.size(), ValueType(0));

    do_cycle(0, b_vec, x_vec, cycle_kind);

    cusp::copy(x_vec, x);
}

// ---- solve -----------------------------------------------------------------

template <typename MatrixView>
template <typename Array1, typename Array2>
void cr_smoothed_aggregation<MatrixView>
::solve(const Array1& b, Array2& x, cusp::monitor<ValueType>& monitor)
{
    Vector b_vec(b.size());
    cusp::copy(b, b_vec);
    Vector x_vec(x.size());
    cusp::copy(x, x_vec);

    // Compute initial residual r = b - A*x.
    Vector r(b_vec.size());
    cusp::multiply(fine_view, x_vec, r);
    cusp::blas::axpby(b_vec, r, r, ValueType(1), ValueType(-1));

    while (!monitor.finished(r))
    {
        do_cycle(0, b_vec, x_vec, cycle_kind);
        ++monitor;
        cusp::multiply(fine_view, x_vec, r);
        cusp::blas::axpby(b_vec, r, r, ValueType(1), ValueType(-1));
    }

    cusp::copy(x_vec, x);
}

} // namespace precond
} // namespace cusp
