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

namespace cusp
{

//////////////////
// Constructors //
//////////////////

template <typename IndexType, typename ValueType, class MemorySpace, typename DiagValueType>
cr_matrix<IndexType,ValueType,MemorySpace,DiagValueType>
::cr_matrix(std::shared_ptr<const CRConnectivity<IndexType, MemorySpace>> conn)
    : Parent(conn->num_rows, conn->num_cols, conn->num_entries),
      row_offsets(cusp::make_array1d_view(conn->row_offsets)),
      column_indices(cusp::make_array1d_view(conn->column_indices)),
      values(conn->num_entries, ValueType(0)),
      diagonal_values(conn->num_rows, DiagValueType(0)),
      connectivity(conn)
{}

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
