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

/*! \file cr_smoothed_aggregation.h
 *  \brief CR-native smoothed aggregation AMG preconditioner.
 *
 *  All multigrid levels store their matrices in CR format (CSR with explicit
 *  diagonal).  No full-CSR copy of any level matrix is ever formed, avoiding
 *  the O(nnz_fine) temporary that the generic SA path creates.
 */

#pragma once

#include <cusp/detail/config.h>
#include <cusp/linear_operator.h>
#include <cusp/cr_matrix.h>
#include <cusp/csr_matrix.h>
#include <cusp/array1d.h>
#include <cusp/array2d.h>
#include <cusp/monitor.h>

#include <vector>

namespace cusp
{
namespace precond
{

/// Identifies the smoother used in CR-native SA-AMG cycle sweeps.
enum class CRSmootherKind { Jacobi, GaussSeidel };

/// Sweep direction for Gauss-Seidel smoothing (ignored for Jacobi).
enum class CRGSSweep { Forward, Backward, Symmetric };

/// Multigrid cycle type.
enum class CRCycleKind { V, W, F };

/*!
 * \brief Algebraic multigrid preconditioner using CR format at every level.
 *
 * \tparam MatrixView  A \p cr_matrix_view (or compatible) type for the fine
 *                     level matrix.  \c IndexType, \c ValueType and
 *                     \c MemorySpace are inferred from this type.
 *
 * \par Overview
 * Smoothed-aggregation AMG where the fine matrix (and all coarse Galerkin
 * products) are kept in cusp::cr_matrix format.  The key advantages over
 * the generic cusp::precond::aggregation::smoothed_aggregation are:
 *
 *  - No copy of the fine matrix is ever made in full-CSR format.
 *  - The prolongator-smoothing SpGEMM only involves A_offdiag (not D+A_offdiag).
 *  - The Galerkin product is split into two CSR SpGEMMs plus a sparse add.
 *  - All coarse matrices are in CR format, so the diagonal is free during
 *    Jacobi sweeps (no cusp::extract_diagonal call).
 *
 * \par Usage
 * \code
 *   cusp::cr_matrix<int,double,cusp::device_memory> A;
 *   // ... fill A ...
 *   cusp::precond::cr_smoothed_aggregation M(cusp::make_cr_const_view(A));
 *   cusp::krylov::cg(A, x, b, monitor, M);
 * \endcode
 */
template <typename MatrixView>
class cr_smoothed_aggregation
    : public cusp::linear_operator<typename MatrixView::value_type,
                                   typename MatrixView::memory_space>
{
public:
    // Types inferred from the view.
    typedef typename MatrixView::index_type   IndexType;
    typedef typename MatrixView::value_type   ValueType;
    typedef typename MatrixView::memory_space MemorySpace;

    typedef cusp::cr_matrix<IndexType, ValueType, MemorySpace>  CRMatrix;
    typedef MatrixView                                           CRMatrixView;
    typedef cusp::csr_matrix<IndexType, ValueType, MemorySpace> CSRMatrix;
    typedef cusp::array1d<ValueType, MemorySpace>               Vector;
    typedef cusp::array1d<IndexType, MemorySpace>               IndexVector;

    /* \cond */
    struct Level
    {
        std::shared_ptr<const CRMatrix> A;  // owned coarse-level matrix
        CSRMatrix P;         // prolongator  (this level → next coarser)
        CSRMatrix R;         // restriction  (next coarser → this level)
        Vector    B;         // near-nullspace vector (propagated across levels)
        Vector    x;         // V-cycle solution workspace
        Vector    b;         // V-cycle rhs workspace
        Vector    residual;  // residual workspace
        Vector    work;      // SpMV temp for Jacobi sweep
        double    rho_DinvA; // spectral radius of D^{-1}A at this level
        // Gauss-Seidel coloring (empty when smoother_kind == Jacobi)
        cusp::array1d<int, MemorySpace>           gs_ordering;
        cusp::array1d<int, cusp::host_memory>     gs_color_offsets;
    };
    /* \endcond */

    /*! Coarse levels of the hierarchy (index 0 = first coarse level).
     *  The fine level is not stored here; it is referenced via \c fine_view. */
    std::vector<Level> levels;

    /*! \cond */
    // Fine-level data — held as a non-owning view; no data is copied.
    CRMatrixView fine_view;
    CSRMatrix    fine_P;         // prolongator from fine to first coarse level
    CSRMatrix    fine_R;         // restriction from first coarse to fine level
    Vector       fine_B;
    Vector       fine_x;
    Vector       fine_b;
    Vector       fine_residual;
    Vector       fine_work;
    double       fine_rho_DinvA;
    // Gauss-Seidel coloring for the fine level (empty when smoother_kind == Jacobi)
    cusp::array1d<int, MemorySpace>       fine_gs_ordering;
    cusp::array1d<int, cusp::host_memory> fine_gs_color_offsets;

    // Host-side LU factorization of the coarsest matrix.
    cusp::array2d<ValueType, cusp::host_memory> coarse_lu;
    cusp::array1d<int,       cusp::host_memory> coarse_pivot;
    // Host workspace for coarse solve (used when MemorySpace = device_memory).
    mutable cusp::array1d<ValueType, cusp::host_memory> coarse_b_h;
    mutable cusp::array1d<ValueType, cusp::host_memory> coarse_x_h;

    size_t        max_levels_count;
    size_t        min_level_size;
    double        theta;            ///< strength-of-connection threshold (0 = all strong)
    double        omega;            ///< Jacobi / prolongator smoothing weight
    bool          standard_agg;    ///< true = standard_aggregate, false = mis_aggregate (GPU default)
    CRSmootherKind smoother_kind;    ///< which smoother to apply in cycle sweeps
    CRGSSweep      gs_sweep;         ///< GS sweep direction (ignored for Jacobi)
    CRCycleKind    cycle_kind;       ///< V, W, or F cycle
    bool           correction_scaling; ///< scale each coarse correction by optimal α = r^T c / c^T A c
    /*! \endcond */

    /*! \brief Construct from a CR matrix view.
     *
     * \param A               non-owning view of the fine-level matrix; the
     *                        caller must keep the underlying matrix alive for
     *                        the lifetime of this object.  Use
     *                        \c cusp::make_cr_const_view to obtain a suitable view.
     * \param theta           strength-of-connection threshold (default 0 = all strong)
     * \param omega           Jacobi / prolongator smoothing weight (default 4/3)
     * \param max_levels      maximum number of AMG levels (default 10)
     * \param min_coarse      minimum coarse-grid size at which to stop coarsening (default 500)
     * \param standard_agg    if true, use standard_aggregate (matches CPU path, better
     *                        convergence); if false, use mis_aggregate (parallel-friendly
     *                        GPU default, faster build but more CG iterations).  Default false.
     */
    cr_smoothed_aggregation(const CRMatrixView& A,
                             double theta               = 0.0,
                             double omega               = 4.0/3.0,
                             size_t max_levels          = 10,
                             size_t min_coarse          = 500,
                             bool   standard_agg        = false,
                             CRSmootherKind smoother    = CRSmootherKind::Jacobi,
                             CRGSSweep gs_sweep         = CRGSSweep::Symmetric,
                             CRCycleKind cycle_kind     = CRCycleKind::V,
                             bool correction_scaling    = false);

    /*! \brief Apply one multigrid cycle as a preconditioner: x = M^{-1} b.
     *
     * \param b   right-hand side
     * \param x   output (overwritten; initial value ignored)
     */
    template <typename Array1, typename Array2>
    void operator()(const Array1& b, Array2& x);

    /*! \brief Solve Ax = b using repeated multigrid cycles.
     *
     * Unlike \c operator(), this method respects the initial value of \c x as
     * the starting guess and iterates until the monitor signals convergence.
     *
     * \param b        right-hand side
     * \param x        on entry: initial guess; on exit: approximate solution
     * \param monitor  convergence monitor (controls tolerance and max iterations)
     */
    template <typename Array1, typename Array2>
    void solve(const Array1& b, Array2& x, cusp::monitor<ValueType>& monitor);

private:

    void build_hierarchy(const CRMatrixView& A_fine);

    template <typename MatrixType>
    void extend_hierarchy_from(const MatrixType& A, Vector& B_parent,
                                CSRMatrix& P_parent, CSRMatrix& R_parent,
                                double& rho_parent);

    void initialize_coarse_solver();

    template <typename MatrixType>
    void jacobi_sweep_impl(const MatrixType& A, double rho_DinvA,
                            const Vector& b, Vector& x, Vector& work);

    template <typename MatrixType>
    void gauss_seidel_sweep_impl(
        const MatrixType& A,
        const cusp::array1d<int, MemorySpace>& ordering,
        const cusp::array1d<int, cusp::host_memory>& color_offsets,
        const Vector& b, Vector& x);

    void do_cycle(size_t lvl, const Vector& b, Vector& x, CRCycleKind kind);
    void coarse_solve(const Vector& b, Vector& x) const;

    // Apply x += α*c where α = r^T c / c^T A c when correction_scaling is set,
    // or x += c otherwise.  On entry work holds the saved residual r (ignored
    // when correction_scaling is false); on exit work is clobbered.
    template <typename MatrixType>
    void apply_scaled_correction(const MatrixType& A,
                                 const Vector& c, Vector& work, Vector& x);
};

} // namespace precond
} // namespace cusp

#include <cusp/precond/detail/cr_smoothed_aggregation.inl>
