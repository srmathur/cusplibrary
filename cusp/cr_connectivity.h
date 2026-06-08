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

/*! \file cr_connectivity.h
 *  \brief Sparsity pattern and face index maps for CR matrices.
 *
 *  \c CRConnectivity<IndexType, MemorySpace> separates the structural
 *  (topology) information of a CR matrix from its numerical coefficients.
 *  It stores:
 *    - the off-diagonal CSR structure (\c row_offsets, \c column_indices)
 *    - two face-to-off-diagonal-slot index maps (\c offdiag01_idx,
 *      \c offdiag10_idx) that let assembly kernels write directly into the
 *      values array
 *
 *  The four \c device_*() accessors behave differently depending on
 *  \c MemorySpace:
 *    - \c host_memory: device copies are allocated lazily on first access
 *      and cached; the H2D transfer happens exactly once per instance
 *      regardless of how many \c cr_matrix objects reference it.
 *    - \c device_memory / universal memory: the arrays are already
 *      device-accessible, so the accessors return const references to the
 *      existing arrays without any copy.
 *
 *  Typical usage with host-side construction:
 *  \code
 *    // Build once on CPU
 *    auto conn = std::make_shared<cusp::CRConnectivity<int>>(nRows, nCols, nnz, nFaces);
 *    // ... fill conn->row_offsets, conn->column_indices,
 *    //           conn->offdiag01_idx, conn->offdiag10_idx ...
 *
 *    // Construct multiple device matrices; each reuses the cached device arrays
 *    cusp::cr_matrix<int,double,cusp::device_memory> A(conn);
 *    cusp::cr_matrix<int,double,cusp::device_memory> B(conn);   // no second H2D
 *
 *    // Assembly kernel needs face index maps on device
 *    const int* od01 = conn->device_offdiag01_idx().data().get();
 *    const int* od10 = conn->device_offdiag10_idx().data().get();
 *  \endcode
 *
 *  Typical usage with device-side construction (e.g. AMG coarse levels):
 *  \code
 *    auto conn = std::make_shared<cusp::CRConnectivity<int, cusp::device_memory>>(
 *        nRows, nCols, nnz, 0);
 *    // fill conn->row_offsets, conn->column_indices via thrust directly
 *    cusp::cr_matrix<int,double,cusp::device_memory> A(conn);
 *    // conn->device_row_offsets() returns a const ref to conn->row_offsets (no copy)
 *  \endcode
 */

#pragma once

#include <cusp/array1d.h>
#include <cusp/memory.h>

#include <memory>
#include <mutex>
#include <type_traits>

namespace cusp
{

/*! \addtogroup sparse_matrices Sparse Matrices
 *  \{
 */

/**
 * \brief Structural (topology) information for a CR sparse matrix.
 *
 * \tparam IndexType   Integer type used for matrix indices (e.g. \c int).
 * \tparam MemorySpace Storage location of the primary arrays.
 *                     Defaults to \c cusp::host_memory.
 *
 * \par Overview
 *  A \p CRConnectivity instance holds the sparsity pattern and face index
 *  maps that are invariant across repeated assemblies of the same mesh.
 *
 *  When \p MemorySpace is \c cusp::host_memory the \c device_*() accessors
 *  perform a lazy one-time H2D transfer and cache the result.  For all other
 *  memory spaces (e.g. \c cusp::device_memory or unified/managed memory) the
 *  data is already device-accessible and the accessors simply return a const
 *  reference to the existing array — no copy is made.
 *
 *  \p CRConnectivity is non-copyable and non-movable.  Always manage
 *  instances through \c std::shared_ptr.
 */
template <typename IndexType, class MemorySpace = cusp::host_memory>
class CRConnectivity
{
public:

    /*! Array type used for the four index arrays. */
    using index_array_type = cusp::array1d<IndexType, MemorySpace>;

    /*! Return type of the \c device_*() accessors.
     *  - \c host_memory   → \c array1d<IndexType, cusp::device_memory>  (cached copy)
     *  - everything else  → \c array1d<IndexType, MemorySpace>           (existing array) */
    using device_array_type = std::conditional_t<
        std::is_same_v<MemorySpace, cusp::host_memory>,
        cusp::array1d<IndexType, cusp::device_memory>,
        cusp::array1d<IndexType, MemorySpace>>;

    size_t num_rows;     /*!< Number of rows (== num_cols for a square matrix). */
    size_t num_cols;     /*!< Number of columns. */
    size_t num_entries;  /*!< Off-diagonal nonzero count. */
    size_t num_faces;    /*!< Interior face count (length of offdiag*_idx arrays). */

    /*! Row offsets of the off-diagonal CSR structure (length num_rows + 1). */
    index_array_type row_offsets;

    /*! Column indices of the off-diagonal nonzeros (length num_entries). */
    index_array_type column_indices;

    /*! For each interior face f, the index into the off-diagonal values array
     *  of the entry (cell0(f), cell1(f)).  Length num_faces. */
    index_array_type offdiag01_idx;

    /*! For each interior face f, the index into the off-diagonal values array
     *  of the entry (cell1(f), cell0(f)).  Length num_faces. */
    index_array_type offdiag10_idx;

    /*! Construct an empty CRConnectivity. */
    CRConnectivity()
        : num_rows(0), num_cols(0), num_entries(0), num_faces(0) {}

    /*! Allocate arrays of the given sizes (values are uninitialized). */
    CRConnectivity(size_t num_rows_, size_t num_cols_,
                   size_t num_entries_, size_t num_faces_)
        : num_rows(num_rows_),
          num_cols(num_cols_),
          num_entries(num_entries_),
          num_faces(num_faces_),
          row_offsets(num_rows_ + 1),
          column_indices(num_entries_),
          offdiag01_idx(num_faces_),
          offdiag10_idx(num_faces_) {}

    CRConnectivity(const CRConnectivity&)            = delete;
    CRConnectivity& operator=(const CRConnectivity&) = delete;
    CRConnectivity(CRConnectivity&&)                 = delete;
    CRConnectivity& operator=(CRConnectivity&&)      = delete;

    /*! Return the device-accessible copy of \c row_offsets.
     *  For \c host_memory: allocates and caches on first call (H2D once).
     *  For other memory spaces: returns a const ref to \c row_offsets directly. */
    const device_array_type& device_row_offsets() const
    {
        if constexpr (std::is_same_v<MemorySpace, cusp::host_memory>) {
            std::call_once(row_flag_, [this] {
                d_row_offsets_.reset(new device_array_type(row_offsets));
            });
            return *d_row_offsets_;
        } else {
            return row_offsets;
        }
    }

    /*! Return the device-accessible copy of \c column_indices.
     *  For \c host_memory: allocates and caches on first call (H2D once).
     *  For other memory spaces: returns a const ref to \c column_indices directly. */
    const device_array_type& device_column_indices() const
    {
        if constexpr (std::is_same_v<MemorySpace, cusp::host_memory>) {
            std::call_once(col_flag_, [this] {
                d_column_indices_.reset(new device_array_type(column_indices));
            });
            return *d_column_indices_;
        } else {
            return column_indices;
        }
    }

    /*! Return the device-accessible copy of \c offdiag01_idx.
     *  For \c host_memory: allocates and caches on first call (H2D once).
     *  For other memory spaces: returns a const ref to \c offdiag01_idx directly. */
    const device_array_type& device_offdiag01_idx() const
    {
        if constexpr (std::is_same_v<MemorySpace, cusp::host_memory>) {
            std::call_once(od01_flag_, [this] {
                d_offdiag01_idx_.reset(new device_array_type(offdiag01_idx));
            });
            return *d_offdiag01_idx_;
        } else {
            return offdiag01_idx;
        }
    }

    /*! Return the device-accessible copy of \c offdiag10_idx.
     *  For \c host_memory: allocates and caches on first call (H2D once).
     *  For other memory spaces: returns a const ref to \c offdiag10_idx directly. */
    const device_array_type& device_offdiag10_idx() const
    {
        if constexpr (std::is_same_v<MemorySpace, cusp::host_memory>) {
            std::call_once(od10_flag_, [this] {
                d_offdiag10_idx_.reset(new device_array_type(offdiag10_idx));
            });
            return *d_offdiag10_idx_;
        } else {
            return offdiag10_idx;
        }
    }

    // ---- Gauss-Seidel coloring cache -----------------------------------------
    //   The coloring depends only on the sparsity pattern, so it can be
    //   computed once and reused across any number of solves that share this
    //   connectivity instance.  All three accessors are const so they work on
    //   the shared_ptr<const CRConnectivity> held by cr_matrix / cr_matrix_view.

    /*! Returns true if a GS vertex coloring has been stored. */
    bool has_gs_coloring() const { return gs_coloring_valid_; }

    /*! Cache a precomputed GS coloring.  Takes ownership by move. */
    void set_gs_coloring(cusp::array1d<int, MemorySpace>       ordering,
                         cusp::array1d<int, cusp::host_memory>  color_offsets) const
    {
        gs_ordering_       = std::move(ordering);
        gs_color_offsets_  = std::move(color_offsets);
        gs_coloring_valid_ = true;
    }

    /*! Return the cached row ordering (sorted by color). */
    const cusp::array1d<int, MemorySpace>& gs_ordering() const
    {
        return gs_ordering_;
    }

    /*! Return the cached host-side color-group offsets into gs_ordering(). */
    const cusp::array1d<int, cusp::host_memory>& gs_color_offsets() const
    {
        return gs_color_offsets_;
    }

    /*! Upload all four arrays to device at once (eager prefetch).
     *  For non-\c host_memory instantiations this is a no-op. */
    void prefetch_to_device() const
    {
        if constexpr (std::is_same_v<MemorySpace, cusp::host_memory>) {
            device_row_offsets();
            device_column_indices();
            device_offdiag01_idx();
            device_offdiag10_idx();
        }
    }

private:

    // Cache for lazy host→device transfers.
    // Declared for all MemorySpace instantiations but only populated when
    // MemorySpace == host_memory; for other spaces device_*() returns the
    // existing arrays directly and these members remain null/uncalled.
    mutable std::once_flag row_flag_;
    mutable std::once_flag col_flag_;
    mutable std::once_flag od01_flag_;
    mutable std::once_flag od10_flag_;

    mutable std::unique_ptr<device_array_type> d_row_offsets_;
    mutable std::unique_ptr<device_array_type> d_column_indices_;
    mutable std::unique_ptr<device_array_type> d_offdiag01_idx_;
    mutable std::unique_ptr<device_array_type> d_offdiag10_idx_;

    // GS coloring cache (lazily populated by cr_smoothed_aggregation).
    mutable bool                                  gs_coloring_valid_ = false;
    mutable cusp::array1d<int, MemorySpace>        gs_ordering_;
    mutable cusp::array1d<int, cusp::host_memory>  gs_color_offsets_;
};

/*! \} */

} // end namespace cusp
