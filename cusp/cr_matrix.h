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

/*! \file cr_matrix.h
 *  \brief Compressed Row matrix format with separate diagonal storage.
 *
 *  The CR (Compressed Row with explicit diagonal) format is identical to CSR
 *  except that:
 *    - The diagonal entry of each row is NOT stored in row_offsets /
 *      column_indices / values; it is always implicitly present.
 *    - Diagonal values are stored in a separate \c diagonal_values array of
 *      length \c num_rows, which may have a different element type
 *      (\c DiagValueType) than the off-diagonal values (\c ValueType).
 *    - \c num_entries counts only the off-diagonal nonzeros.
 *
 *  This layout is useful when the diagonal has a structurally different role
 *  (e.g. a different precision or a special representation) from the rest of
 *  the matrix.
 */

#pragma once

#include <cusp/detail/config.h>

#include <cusp/array1d.h>
#include <cusp/memory.h>
#include <cusp/cr_connectivity.h>

#include <cusp/detail/format.h>
#include <cusp/detail/matrix_base.h>
#include <cusp/detail/type_traits.h>

#include <memory>

namespace cusp
{

// forward definition
template <typename ArrayType1,
          typename ArrayType2,
          typename ArrayType3,
          typename ArrayType4,
          typename IndexType,
          typename ValueType,
          typename MemorySpace,
          typename DiagValueType>
class cr_matrix_view;

/*! \addtogroup sparse_matrices Sparse Matrices
 */

/*! \addtogroup sparse_matrix_containers Sparse Matrix Containers
 *  \ingroup sparse_matrices
 *  \{
 */

/**
 * \brief Compressed Row (CR) representation of a sparse matrix with separate diagonal storage.
 *
 * \tparam IndexType     Type used for matrix indices (e.g. \c int).
 * \tparam ValueType     Type used for off-diagonal matrix values (e.g. \c float).
 * \tparam MemorySpace   A memory space (e.g. \c cusp::host_memory or \c cusp::device_memory).
 * \tparam DiagValueType Type used for diagonal values.  Defaults to \c ValueType.
 *
 * \par Overview
 *  A \p cr_matrix is a sparse matrix container that stores the off-diagonal
 *  nonzeros in CSR form (\c row_offsets, \c column_indices, \c values) and
 *  keeps the diagonal entries in a separate \c diagonal_values array of length
 *  \c num_rows.  Column indices in \c column_indices never refer to the diagonal
 *  element of a row.  \c num_entries is the count of off-diagonal nonzeros only.
 *
 * \note Column indices within each row must be sorted and must not include the
 *       diagonal column of that row.
 * \note The matrix should not contain duplicate entries.
 * \note The matrix is assumed to be square (num_rows == num_cols) so that every
 *       row has exactly one diagonal entry.
 *
 * \par Example
 *  The following code snippet creates the 3-by-3 matrix
 *  \code
 *    [10  0 20]
 *    [ 0 30  0]
 *    [40  0 50]
 *  \endcode
 *  using a \p cr_matrix on the host.
 *
 *  \code
 *  #include <cusp/cr_matrix.h>
 *  #include <cusp/print.h>
 *
 *  int main()
 *  {
 *    // 3x3 matrix, 2 off-diagonal nonzeros (A[0,2] and A[2,0])
 *    cusp::cr_matrix<int,float,cusp::host_memory> A(3,3,2);
 *
 *    // diagonal values (row 0,1,2)
 *    A.diagonal_values[0] = 10;
 *    A.diagonal_values[1] = 30;
 *    A.diagonal_values[2] = 50;
 *
 *    // off-diagonal row_offsets
 *    A.row_offsets[0] = 0;
 *    A.row_offsets[1] = 1;
 *    A.row_offsets[2] = 1;
 *    A.row_offsets[3] = 2;
 *
 *    // off-diagonal entries
 *    A.column_indices[0] = 2;  A.values[0] = 20;  // A[0,2]
 *    A.column_indices[1] = 0;  A.values[1] = 40;  // A[2,0]
 *  }
 *  \endcode
 */
template <typename IndexType,
          typename ValueType,
          class    MemorySpace,
          typename DiagValueType = ValueType>
class cr_matrix
    : public cusp::detail::matrix_base<IndexType,ValueType,MemorySpace,cusp::cr_format>
{
private:

    typedef cusp::detail::matrix_base<IndexType,ValueType,MemorySpace,cusp::cr_format> Parent;

public:

    /*! \cond */
    // Structural arrays are const views into CRConnectivity — no copying of sparsity data.
    typedef typename cusp::array1d<IndexType,     MemorySpace>::const_view row_offsets_array_type;
    typedef typename cusp::array1d<IndexType,     MemorySpace>::const_view column_indices_array_type;
    typedef typename cusp::array1d<ValueType,     MemorySpace> values_array_type;
    typedef typename cusp::array1d<DiagValueType, MemorySpace> diagonal_values_array_type;

    typedef typename cusp::cr_matrix<IndexType, ValueType, MemorySpace, DiagValueType> container;

    // view: const structural arrays (can't modify sparsity through a view), mutable value arrays.
    typedef typename cusp::cr_matrix_view<
            typename row_offsets_array_type::view,
            typename column_indices_array_type::view,
            typename values_array_type::view,
            typename diagonal_values_array_type::view,
            IndexType, ValueType, MemorySpace, DiagValueType> view;

    typedef typename cusp::cr_matrix_view<
            typename row_offsets_array_type::const_view,
            typename column_indices_array_type::const_view,
            typename values_array_type::const_view,
            typename diagonal_values_array_type::const_view,
            IndexType, ValueType, MemorySpace, DiagValueType> const_view;

    template<typename MemorySpace2>
    struct rebind
    {
        typedef cusp::cr_matrix<IndexType, ValueType, MemorySpace2, DiagValueType> type;
    };
    /*! \endcond */

    /*! Storage for the row offsets of the off-diagonal CSR structure (length num_rows+1). */
    row_offsets_array_type row_offsets;

    /*! Storage for the column indices of the off-diagonal nonzeros (length num_entries). */
    column_indices_array_type column_indices;

    /*! Storage for the off-diagonal nonzero values (length num_entries). */
    values_array_type values;

    /*! Storage for the diagonal values (length num_rows). */
    diagonal_values_array_type diagonal_values;

    /*! Shared reference to the connectivity that owns the sparsity structure.
     *  Always has the same \c MemorySpace as the matrix. */
    std::shared_ptr<const CRConnectivity<IndexType, MemorySpace>> connectivity;

    /*! Construct a \p cr_matrix from a \p CRConnectivity<IndexType, MemorySpace>.
     *
     *  \c row_offsets and \c column_indices are bound as const views into \p conn —
     *  no structural data is copied.  \c values and \c diagonal_values are
     *  zero-initialised as owning arrays.
     *
     *  \param conn  Shared pointer to a \p CRConnectivity with the same \c MemorySpace.
     */
    cr_matrix(std::shared_ptr<const CRConnectivity<IndexType, MemorySpace>> conn);

    /*! Overload accepting a non-const shared_ptr (delegates to the const version). */
    cr_matrix(std::shared_ptr<CRConnectivity<IndexType, MemorySpace>> conn)
        : cr_matrix(std::shared_ptr<const CRConnectivity<IndexType, MemorySpace>>(std::move(conn))) {}

}; // class cr_matrix
/*! \}
 */


/**
 * \addtogroup sparse_matrix_views Sparse Matrix Views
 *  \ingroup sparse_matrices
 *  \{
 */

/**
 * \brief View of a \p cr_matrix
 *
 * \tparam ArrayType1    Type of \c row_offsets array view.
 * \tparam ArrayType2    Type of \c column_indices array view.
 * \tparam ArrayType3    Type of \c values (off-diagonal) array view.
 * \tparam ArrayType4    Type of \c diagonal_values array view.
 * \tparam IndexType     Type used for matrix indices (e.g. \c int).
 * \tparam ValueType     Type used for off-diagonal matrix values (e.g. \c float).
 * \tparam MemorySpace   A memory space (e.g. \c cusp::host_memory or \c cusp::device_memory).
 * \tparam DiagValueType Type used for diagonal values.  Defaults to \c ValueType.
 *
 * \par Overview
 *  A \p cr_matrix_view is a non-owning view of a \p cr_matrix (or compatible
 *  arrays).  It provides the same interface as \p cr_matrix without allocating
 *  or owning storage.
 */
template <typename ArrayType1,
          typename ArrayType2,
          typename ArrayType3,
          typename ArrayType4,
          typename IndexType     = typename ArrayType1::value_type,
          typename ValueType     = typename ArrayType3::value_type,
          typename MemorySpace   = typename cusp::minimum_space<
                                       typename ArrayType1::memory_space,
                                       typename ArrayType2::memory_space,
                                       typename ArrayType3::memory_space,
                                       typename ArrayType4::memory_space>::type,
          typename DiagValueType = typename ArrayType4::value_type>
class cr_matrix_view
    : public cusp::detail::matrix_base<IndexType,ValueType,MemorySpace,cusp::cr_format>
{
private:

    typedef cusp::detail::matrix_base<IndexType,ValueType,MemorySpace,cusp::cr_format> Parent;

public:

    /*! \cond */
    typedef ArrayType1 row_offsets_array_type;
    typedef ArrayType2 column_indices_array_type;
    typedef ArrayType3 values_array_type;
    typedef ArrayType4 diagonal_values_array_type;

    typedef typename cusp::cr_matrix<IndexType, ValueType, MemorySpace, DiagValueType> container;

    typedef typename cusp::cr_matrix_view<ArrayType1, ArrayType2, ArrayType3, ArrayType4,
                                          IndexType, ValueType, MemorySpace, DiagValueType> view;
    typedef typename cusp::cr_matrix_view<ArrayType1, ArrayType2, ArrayType3, ArrayType4,
                                          IndexType, ValueType, MemorySpace, DiagValueType> const_view;
    /*! \endcond */

    /*! View of the row offsets of the off-diagonal CSR structure. */
    row_offsets_array_type row_offsets;

    /*! View of the column indices of the off-diagonal nonzeros. */
    column_indices_array_type column_indices;

    /*! View of the off-diagonal nonzero values. */
    values_array_type values;

    /*! View of the diagonal values. */
    diagonal_values_array_type diagonal_values;

    /*! Optional back-pointer to the source connectivity.
     *  Set when the view is constructed from a \p cr_matrix; null otherwise.
     *  Used by consumers (e.g. \p cr_smoothed_aggregation) to cache
     *  topology-derived data (such as GS vertex coloring) on the connectivity
     *  object so it survives preconditioner rebuilds with the same sparsity. */
    std::shared_ptr<const CRConnectivity<IndexType, MemorySpace>> connectivity;

    /*! Construct an empty \p cr_matrix_view. */
    cr_matrix_view(void) : Parent() {}

    /*! Construct a \p cr_matrix_view from existing arrays.
     *  \c connectivity is left null — use the \p cr_matrix constructors below
     *  to preserve the back-pointer when constructing from an owned matrix. */
    cr_matrix_view(size_t    num_rows,
                   size_t    num_cols,
                   size_t    num_entries,
                   ArrayType1 row_offsets,
                   ArrayType2 column_indices,
                   ArrayType3 values,
                   ArrayType4 diagonal_values)
        : Parent(num_rows, num_cols, num_entries),
          row_offsets(row_offsets),
          column_indices(column_indices),
          values(values),
          diagonal_values(diagonal_values) {}

    /*! Construct a \p cr_matrix_view from an existing \p cr_matrix.
     *  Copies the \c connectivity pointer so topology caches are accessible. */
    cr_matrix_view(cr_matrix<IndexType,ValueType,MemorySpace,DiagValueType>& matrix)
        : Parent(matrix),
          row_offsets(matrix.row_offsets),
          column_indices(matrix.column_indices),
          values(matrix.values),
          diagonal_values(matrix.diagonal_values),
          connectivity(matrix.connectivity) {}

    /*! Construct a \p cr_matrix_view from an existing const \p cr_matrix.
     *  Copies the \c connectivity pointer so topology caches are accessible. */
    cr_matrix_view(const cr_matrix<IndexType,ValueType,MemorySpace,DiagValueType>& matrix)
        : Parent(matrix),
          row_offsets(matrix.row_offsets),
          column_indices(matrix.column_indices),
          values(matrix.values),
          diagonal_values(matrix.diagonal_values),
          connectivity(matrix.connectivity) {}

    /*! Construct a \p cr_matrix_view from an existing \p cr_matrix_view.
     *  Propagates the \c connectivity pointer if set. */
    cr_matrix_view(cr_matrix_view& matrix)
        : Parent(matrix),
          row_offsets(matrix.row_offsets),
          column_indices(matrix.column_indices),
          values(matrix.values),
          diagonal_values(matrix.diagonal_values),
          connectivity(matrix.connectivity) {}

    /*! Construct a \p cr_matrix_view from an existing const \p cr_matrix_view.
     *  Propagates the \c connectivity pointer if set. */
    cr_matrix_view(const cr_matrix_view& matrix)
        : Parent(matrix),
          row_offsets(matrix.row_offsets),
          column_indices(matrix.column_indices),
          values(matrix.values),
          diagonal_values(matrix.diagonal_values),
          connectivity(matrix.connectivity) {}

    /*! Resize matrix dimensions and underlying storage.
     *
     *  \param num_rows    Number of rows.
     *  \param num_cols    Number of columns.
     *  \param num_entries Number of off-diagonal nonzero entries.
     */
    void resize(size_t num_rows, size_t num_cols, size_t num_entries);

}; // class cr_matrix_view
/*! \}
 */


/* Convenience functions */

/**
 *  Construct a \p cr_matrix_view from individual arrays.
 *
 *  \param num_rows        Number of rows.
 *  \param num_cols        Number of columns.
 *  \param num_entries     Number of off-diagonal nonzero entries.
 *  \param row_offsets     Row offsets array.
 *  \param column_indices  Off-diagonal column indices array.
 *  \param values          Off-diagonal values array.
 *  \param diagonal_values Diagonal values array.
 *
 *  \return \p cr_matrix_view constructed from input arrays.
 */
template <typename ArrayType1,
          typename ArrayType2,
          typename ArrayType3,
          typename ArrayType4>
cr_matrix_view<ArrayType1,ArrayType2,ArrayType3,ArrayType4>
make_cr_matrix_view(size_t num_rows,
                    size_t num_cols,
                    size_t num_entries,
                    ArrayType1 row_offsets,
                    ArrayType2 column_indices,
                    ArrayType3 values,
                    ArrayType4 diagonal_values)
{
    return cr_matrix_view<ArrayType1,ArrayType2,ArrayType3,ArrayType4>
           (num_rows, num_cols, num_entries,
            row_offsets, column_indices, values, diagonal_values);
}

/**
 *  Construct a \p cr_matrix_view from an existing \p cr_matrix_view (identity copy).
 */
template <typename ArrayType1,
          typename ArrayType2,
          typename ArrayType3,
          typename ArrayType4,
          typename IndexType,
          typename ValueType,
          typename MemorySpace,
          typename DiagValueType>
cr_matrix_view<ArrayType1,ArrayType2,ArrayType3,ArrayType4,
               IndexType,ValueType,MemorySpace,DiagValueType>
make_cr_matrix_view(
    const cr_matrix_view<ArrayType1,ArrayType2,ArrayType3,ArrayType4,
                         IndexType,ValueType,MemorySpace,DiagValueType>& m)
{
    return cr_matrix_view<ArrayType1,ArrayType2,ArrayType3,ArrayType4,
                          IndexType,ValueType,MemorySpace,DiagValueType>(m);
}

/**
 *  Construct a \p cr_matrix_view from an existing \p cr_matrix.
 *  The \c connectivity pointer is propagated so topology caches survive.
 */
template <typename IndexType, typename ValueType, class MemorySpace, typename DiagValueType>
typename cr_matrix<IndexType,ValueType,MemorySpace,DiagValueType>::view
make_cr_matrix_view(cr_matrix<IndexType,ValueType,MemorySpace,DiagValueType>& m)
{
    typename cr_matrix<IndexType,ValueType,MemorySpace,DiagValueType>::view v(
        m.num_rows, m.num_cols, m.num_entries,
        make_array1d_view(m.row_offsets),
        make_array1d_view(m.column_indices),
        make_array1d_view(m.values),
        make_array1d_view(m.diagonal_values));
    v.connectivity = m.connectivity;
    return v;
}

/**
 *  Construct a const \p cr_matrix_view from an existing const \p cr_matrix.
 *  The \c connectivity pointer is propagated so topology caches survive.
 */
template <typename IndexType, typename ValueType, class MemorySpace, typename DiagValueType>
typename cr_matrix<IndexType,ValueType,MemorySpace,DiagValueType>::const_view
make_cr_matrix_view(const cr_matrix<IndexType,ValueType,MemorySpace,DiagValueType>& m)
{
    typename cr_matrix<IndexType,ValueType,MemorySpace,DiagValueType>::const_view v(
        m.num_rows, m.num_cols, m.num_entries,
        make_array1d_view(m.row_offsets),
        make_array1d_view(m.column_indices),
        make_array1d_view(m.values),
        make_array1d_view(m.diagonal_values));
    v.connectivity = m.connectivity;
    return v;
}

/**
 *  Construct a const \p cr_matrix_view from an existing \p cr_matrix,
 *  regardless of whether the source is const or not.  This is the
 *  preferred way to pass a \p cr_matrix to a read-only consumer.
 *  The \c connectivity pointer is propagated so topology caches survive.
 */
template <typename IndexType, typename ValueType, class MemorySpace, typename DiagValueType>
typename cr_matrix<IndexType,ValueType,MemorySpace,DiagValueType>::const_view
make_cr_const_view(const cr_matrix<IndexType,ValueType,MemorySpace,DiagValueType>& m)
{
    return make_cr_matrix_view(m);
}
/*! \}
 */

} // end namespace cusp

#include <cusp/detail/cr_matrix.inl>
