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
 *  \brief Sparsity pattern and face index maps for CR matrices, with lazy GPU upload.
 *
 *  \c CRConnectivity separates the structural (topology) information of a CR matrix
 *  from its numerical coefficients.  It stores on the host:
 *    - the off-diagonal CSR structure (\c row_offsets, \c column_indices)
 *    - two face-to-off-diagonal-slot index maps (\c offdiag01_idx, \c offdiag10_idx)
 *      that let assembly kernels write directly into the values array
 *
 *  Device (GPU) copies of all four arrays are allocated lazily on first access and
 *  then cached, so the H2D transfer for a given connectivity happens exactly once
 *  regardless of how many \c cr_matrix instances reference it.
 *
 *  Typical usage:
 *  \code
 *    // Build once on CPU
 *    auto conn = std::make_shared<cusp::CRConnectivity<int>>(nRows, nCols, nnz, nFaces);
 *    // ... fill conn->row_offsets, conn->column_indices, conn->offdiag01_idx, conn->offdiag10_idx ...
 *
 *    // Construct multiple device matrices; each reuses the cached device arrays
 *    cusp::cr_matrix<int,double,cusp::device_memory> A(conn);
 *    cusp::cr_matrix<int,double,cusp::device_memory> B(conn);   // no second H2D transfer
 *
 *    // Assembly kernel needs face index maps on device
 *    const int* od01 = conn->device_offdiag01_idx().data().get();
 *    const int* od10 = conn->device_offdiag10_idx().data().get();
 *  \endcode
 */

#pragma once

#include <cusp/array1d.h>
#include <cusp/memory.h>

#include <memory>
#include <mutex>

namespace cusp
{

/*! \addtogroup sparse_matrices Sparse Matrices
 *  \{
 */

/**
 * \brief Structural (topology) information for a CR sparse matrix,
 *        with lazy on-demand upload to device memory.
 *
 * \tparam IndexType  Integer type used for matrix indices (e.g. \c int).
 *
 * \par Overview
 *  A \p CRConnectivity instance holds the sparsity pattern and face index
 *  maps that are invariant across repeated assemblies of the same mesh.
 *  All data is always present on the host; device copies are allocated and
 *  populated on the first call to the corresponding \c device_*() accessor
 *  and reused on every subsequent call.
 *
 *  \p CRConnectivity is non-copyable.  Always manage instances through
 *  \c std::shared_ptr<CRConnectivity<IndexType>>.
 */
template <typename IndexType>
class CRConnectivity
{
public:

    size_t num_rows;     /*!< Number of rows (== num_cols for a square matrix). */
    size_t num_cols;     /*!< Number of columns. */
    size_t num_entries;  /*!< Off-diagonal nonzero count. */
    size_t num_faces;    /*!< Interior face count (length of offdiag*_idx arrays). */

    /*! Row offsets of the off-diagonal CSR structure (length num_rows + 1). */
    cusp::array1d<IndexType, cusp::host_memory> row_offsets;

    /*! Column indices of the off-diagonal nonzeros (length num_entries). */
    cusp::array1d<IndexType, cusp::host_memory> column_indices;

    /*! For each interior face f, the index into the off-diagonal values array
     *  of the entry (cell0(f), cell1(f)). Length num_faces. */
    cusp::array1d<IndexType, cusp::host_memory> offdiag01_idx;

    /*! For each interior face f, the index into the off-diagonal values array
     *  of the entry (cell1(f), cell0(f)). Length num_faces. */
    cusp::array1d<IndexType, cusp::host_memory> offdiag10_idx;

    /*! Construct an empty CRConnectivity. */
    CRConnectivity()
        : num_rows(0), num_cols(0), num_entries(0), num_faces(0) {}

    /*! Allocate host arrays of the given sizes (values are uninitialized). */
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

    /*! Return the device copy of \c row_offsets, uploading on first call. */
    const cusp::array1d<IndexType, cusp::device_memory>& device_row_offsets() const
    {
        std::call_once(row_flag_, [this] {
            d_row_offsets_.reset(
                new cusp::array1d<IndexType, cusp::device_memory>(row_offsets));
        });
        return *d_row_offsets_;
    }

    /*! Return the device copy of \c column_indices, uploading on first call. */
    const cusp::array1d<IndexType, cusp::device_memory>& device_column_indices() const
    {
        std::call_once(col_flag_, [this] {
            d_column_indices_.reset(
                new cusp::array1d<IndexType, cusp::device_memory>(column_indices));
        });
        return *d_column_indices_;
    }

    /*! Return the device copy of \c offdiag01_idx, uploading on first call. */
    const cusp::array1d<IndexType, cusp::device_memory>& device_offdiag01_idx() const
    {
        std::call_once(od01_flag_, [this] {
            d_offdiag01_idx_.reset(
                new cusp::array1d<IndexType, cusp::device_memory>(offdiag01_idx));
        });
        return *d_offdiag01_idx_;
    }

    /*! Return the device copy of \c offdiag10_idx, uploading on first call. */
    const cusp::array1d<IndexType, cusp::device_memory>& device_offdiag10_idx() const
    {
        std::call_once(od10_flag_, [this] {
            d_offdiag10_idx_.reset(
                new cusp::array1d<IndexType, cusp::device_memory>(offdiag10_idx));
        });
        return *d_offdiag10_idx_;
    }

    /*! Upload all four arrays to device at once (optional eager prefetch). */
    void prefetch_to_device() const
    {
        device_row_offsets();
        device_column_indices();
        device_offdiag01_idx();
        device_offdiag10_idx();
    }

private:

    mutable std::once_flag row_flag_;
    mutable std::once_flag col_flag_;
    mutable std::once_flag od01_flag_;
    mutable std::once_flag od10_flag_;

    mutable std::unique_ptr<cusp::array1d<IndexType, cusp::device_memory>> d_row_offsets_;
    mutable std::unique_ptr<cusp::array1d<IndexType, cusp::device_memory>> d_column_indices_;
    mutable std::unique_ptr<cusp::array1d<IndexType, cusp::device_memory>> d_offdiag01_idx_;
    mutable std::unique_ptr<cusp::array1d<IndexType, cusp::device_memory>> d_offdiag10_idx_;
};

/*! \} */

} // end namespace cusp
