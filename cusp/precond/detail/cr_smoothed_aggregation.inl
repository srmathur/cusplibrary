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

#include <cusp/detail/lu.h>

#include <cusp/precond/aggregation/aggregate.h>
#include <cusp/precond/aggregation/restrict.h>
#include <cusp/precond/aggregation/tentative.h>

#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/permutation_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/scatter.h>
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

// ---- make an off-diagonal CSR view of a CR matrix --------------------------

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

// ---- spectral radius of D^{-1}A for a CR matrix (power iteration) ----------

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

template <typename IndexType, typename ValueType, typename MemorySpace>
cusp::cr_matrix<IndexType, ValueType, MemorySpace>
cr_galerkin_product(
        const cusp::cr_matrix<IndexType, ValueType, MemorySpace>&  A,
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

// ---- Convert coarsest CR matrix to dense host array2d (for LU) -------------

template <typename IndexType, typename ValueType, typename MemorySpace>
void cr_to_dense_host(
        const cusp::cr_matrix<IndexType, ValueType, MemorySpace>& A,
              cusp::array2d<ValueType, cusp::host_memory>&         D)
{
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

} // anonymous namespace

// ============================================================================
// cr_smoothed_aggregation — method implementations
// ============================================================================

template <typename IndexType, typename ValueType, typename MemorySpace>
cr_smoothed_aggregation<IndexType, ValueType, MemorySpace>
::cr_smoothed_aggregation(const CRMatrix& A,
                           double theta_, double omega_,
                           size_t max_levels_, size_t min_coarse_,
                           bool standard_agg_)
    : cusp::linear_operator<ValueType, MemorySpace>(A.num_rows, A.num_cols),
      max_levels_count(max_levels_),
      min_level_size(min_coarse_),
      theta(theta_),
      omega(omega_),
      standard_agg(standard_agg_)
{
    build_hierarchy(A);
}

// ---- build_hierarchy -------------------------------------------------------

template <typename IndexType, typename ValueType, typename MemorySpace>
void cr_smoothed_aggregation<IndexType, ValueType, MemorySpace>
::build_hierarchy(const CRMatrix& A_fine)
{
    levels.reserve(max_levels_count);

    levels.push_back(Level());
    levels.back().A = std::shared_ptr<const CRMatrix>(&A_fine, [](const CRMatrix*){});
    levels.back().rho_DinvA = 0.0;
    levels.back().B.assign(A_fine.num_rows, ValueType(1));

    while (levels.back().A->num_rows > min_level_size
           && levels.size() < max_levels_count)
    {
        extend_hierarchy(*levels.back().A);
    }

    initialize_coarse_solver();

    // Allocate workspace for each level
    for (size_t i = 0; i < levels.size(); i++)
    {
        size_t N = levels[i].A->num_rows;
        levels[i].x.resize(N, ValueType(0));
        levels[i].b.resize(N, ValueType(0));
        levels[i].residual.resize(N, ValueType(0));
        levels[i].work.resize(N, ValueType(0));
    }
}

// ---- extend_hierarchy ------------------------------------------------------

template <typename IndexType, typename ValueType, typename MemorySpace>
void cr_smoothed_aggregation<IndexType, ValueType, MemorySpace>
::extend_hierarchy(const CRMatrix& A)
{
    using cusp::precond::aggregation::standard_aggregate;
    using cusp::precond::aggregation::mis_aggregate;
    using cusp::precond::aggregation::fit_candidates;
    using cusp::precond::aggregation::form_restriction;

    // parent_lvl must be captured before any push_back
    const size_t parent_lvl = levels.size() - 1;

    // Strength of connection (off-diagonal COO of strong entries)
    cusp::coo_matrix<IndexType, ValueType, MemorySpace> S;
    cr_strength(A, S, theta);

    // standard_aggregate produces more regular clusters (better convergence,
    // slower build); mis_aggregate is the GPU default (more parallel, faster
    // build but more CG iterations).  Controlled by the standard_agg flag.
    IndexVector aggregates(A.num_rows, IndexType(0));
    IndexVector roots(A.num_rows);
    if (standard_agg)
        standard_aggregate(S, aggregates, roots);
    else
        mis_aggregate(S, aggregates, roots);

    // Tentative prolongator + coarse near-nullspace.
    // levels[parent_lvl].B is the near-nullspace at this level (ones at level 0,
    // B_coarse propagated from fit_candidates on all subsequent levels).
    CSRMatrix T;
    Vector B_coarse;
    fit_candidates(aggregates, levels[parent_lvl].B, T, B_coarse);

    // Spectral radius of D^{-1}A
    double rho = cr_estimate_rho_DinvA(A);
    levels[parent_lvl].rho_DinvA = rho;

    // Smoothed prolongator
    CSRMatrix P;
    cr_smooth_prolongator(A, T, P, rho, omega);

    // Restriction R = P^T
    CSRMatrix R;
    form_restriction(P, R);

    // Galerkin product → coarse CR matrix.
    // push_back is safe because we reserved max_levels_count.
    levels.push_back(Level());
    levels.back().A = std::make_shared<CRMatrix>(cr_galerkin_product(A, P, R));
    levels.back().rho_DinvA = 0.0;  // set when this level is extended
    levels.back().B.swap(B_coarse); // propagate coarse near-nullspace

    levels[parent_lvl].P.swap(P);
    levels[parent_lvl].R.swap(R);
}

// ---- initialize_coarse_solver ----------------------------------------------

template <typename IndexType, typename ValueType, typename MemorySpace>
void cr_smoothed_aggregation<IndexType, ValueType, MemorySpace>
::initialize_coarse_solver()
{
    const CRMatrix& A_coarse = *levels.back().A;
    const size_t N = A_coarse.num_rows;

    cr_to_dense_host(A_coarse, coarse_lu);
    coarse_pivot.resize(N);
    cusp::detail::lu_factor(coarse_lu, coarse_pivot);

    coarse_b_h.resize(N);
    coarse_x_h.resize(N);
}

// ---- coarse_solve ----------------------------------------------------------

template <typename IndexType, typename ValueType, typename MemorySpace>
void cr_smoothed_aggregation<IndexType, ValueType, MemorySpace>
::coarse_solve(const Vector& b, Vector& x) const
{
    cusp::copy(b, coarse_b_h);
    cusp::detail::lu_solve(coarse_lu, coarse_pivot, coarse_b_h, coarse_x_h);
    cusp::copy(coarse_x_h, x);
}

// ---- jacobi_sweep ----------------------------------------------------------
//   x += ω · D^{-1} · (b − A·x)

template <typename IndexType, typename ValueType, typename MemorySpace>
void cr_smoothed_aggregation<IndexType, ValueType, MemorySpace>
::jacobi_sweep(Level& lev, const Vector& b, Vector& x)
{
    cusp::multiply(*lev.A, x, lev.work);

    // step = omega / rho(D^{-1}A); same formula used by cusp::jacobi_smoother
    const ValueType step = ValueType(omega / lev.rho_DinvA);
    thrust::transform(
        x.begin(), x.end(),
        thrust::make_zip_iterator(::cuda::std::make_tuple(
            b.begin(),
            lev.work.begin(),
            lev.A->diagonal_values.begin())),
        x.begin(),
        jacobi_update_functor<ValueType>(step));
}

// ---- V-cycle ---------------------------------------------------------------

template <typename IndexType, typename ValueType, typename MemorySpace>
void cr_smoothed_aggregation<IndexType, ValueType, MemorySpace>
::vcycle(size_t lvl, const Vector& b, Vector& x)
{
    if (lvl + 1 == levels.size())
    {
        coarse_solve(b, x);
        return;
    }

    Level& lev = levels[lvl];

    jacobi_sweep(lev, b, x);

    // residual = b - A*x
    cusp::multiply(*lev.A, x, lev.residual);
    cusp::blas::axpby(b, lev.residual, lev.residual, ValueType(1), ValueType(-1));

    cusp::multiply(lev.R, lev.residual, levels[lvl+1].b);

    cusp::blas::fill(levels[lvl+1].x, ValueType(0));
    vcycle(lvl + 1, levels[lvl+1].b, levels[lvl+1].x);

    cusp::multiply(lev.P, levels[lvl+1].x, lev.residual);
    cusp::blas::axpy(lev.residual, x, ValueType(1));

    jacobi_sweep(lev, b, x);
}

// ---- operator() ------------------------------------------------------------

template <typename IndexType, typename ValueType, typename MemorySpace>
template <typename Array1, typename Array2>
void cr_smoothed_aggregation<IndexType, ValueType, MemorySpace>
::operator()(const Array1& b, Array2& x)
{
    cusp::blas::fill(x, ValueType(0));

    Vector b_vec(b.size());
    cusp::copy(b, b_vec);
    Vector x_vec(x.size(), ValueType(0));

    vcycle(0, b_vec, x_vec);

    cusp::copy(x_vec, x);
}

} // namespace precond
} // namespace cusp
