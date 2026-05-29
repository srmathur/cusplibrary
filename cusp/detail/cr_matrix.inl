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

#include <cusp/format_utils.h>

#include <type_traits>

namespace cusp
{

// Forward definitions
template <typename T1, typename T2> void convert(const T1&, T2&);

//////////////////
// Constructors //
//////////////////

template <typename IndexType, typename ValueType, class MemorySpace, typename DiagValueType>
cr_matrix<IndexType,ValueType,MemorySpace,DiagValueType>
::cr_matrix(std::shared_ptr<const CRConnectivity<IndexType>> conn)
    : Parent(conn->num_rows, conn->num_cols, conn->num_entries),
      values(conn->num_entries, ValueType(0)),
      diagonal_values(conn->num_rows, DiagValueType(0)),
      connectivity(conn)
{
    if constexpr (std::is_same_v<MemorySpace, cusp::device_memory>) {
        row_offsets    = conn->device_row_offsets();
        column_indices = conn->device_column_indices();
    } else {
        row_offsets    = conn->row_offsets;
        column_indices = conn->column_indices;
    }
}

template <typename IndexType, typename ValueType, class MemorySpace, typename DiagValueType>
template <typename MatrixType>
cr_matrix<IndexType,ValueType,MemorySpace,DiagValueType>
::cr_matrix(const MatrixType& matrix)
{
    cusp::convert(matrix, *this);
}

//////////////////////
// Member Functions //
//////////////////////

template <typename IndexType, typename ValueType, class MemorySpace, typename DiagValueType>
void
cr_matrix<IndexType,ValueType,MemorySpace,DiagValueType>
::resize(size_t num_rows, size_t num_cols, size_t num_entries)
{
    Parent::resize(num_rows, num_cols, num_entries);
    row_offsets.resize(num_rows + 1);
    column_indices.resize(num_entries);
    values.resize(num_entries);
    diagonal_values.resize(num_rows);
}

template <typename IndexType, typename ValueType, class MemorySpace, typename DiagValueType>
void
cr_matrix<IndexType,ValueType,MemorySpace,DiagValueType>
::swap(cr_matrix& matrix)
{
    Parent::swap(matrix);
    row_offsets.swap(matrix.row_offsets);
    column_indices.swap(matrix.column_indices);
    values.swap(matrix.values);
    diagonal_values.swap(matrix.diagonal_values);
}

template <typename IndexType, typename ValueType, class MemorySpace, typename DiagValueType>
template <typename MatrixType>
cr_matrix<IndexType,ValueType,MemorySpace,DiagValueType>&
cr_matrix<IndexType,ValueType,MemorySpace,DiagValueType>
::operator=(const MatrixType& matrix)
{
    cusp::convert(matrix, *this);
    return *this;
}

///////////////////////////
// View Member Functions //
///////////////////////////

template <typename ArrayType1, typename ArrayType2, typename ArrayType3, typename ArrayType4,
          typename IndexType, typename ValueType, typename MemorySpace, typename DiagValueType>
void
cr_matrix_view<ArrayType1,ArrayType2,ArrayType3,ArrayType4,
               IndexType,ValueType,MemorySpace,DiagValueType>
::resize(size_t num_rows, size_t num_cols, size_t num_entries)
{
    Parent::resize(num_rows, num_cols, num_entries);
    row_offsets.resize(num_rows + 1);
    column_indices.resize(num_entries);
    values.resize(num_entries);
    diagonal_values.resize(num_rows);
}

} // end namespace cusp

#include <cusp/convert.h>
