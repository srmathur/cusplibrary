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

/*
 * CR SpMV — warp-per-row kernel, modelled on csr_vector_spmv.h.
 *
 * Each warp owns one row.  Thread lane 0 picks up the diagonal entry and
 * initialises the accumulator; all lanes then split the off-diagonal entries.
 * The per-lane sums are reduced within the warp's shared-memory segment and
 * the final result is written by lane 0.
 */

#pragma once

#include <cusp/system/cuda/arch.h>
#include <cusp/system/cuda/utils.h>

#include <thrust/device_ptr.h>

#include <algorithm>

namespace cusp
{
namespace system
{
namespace cuda
{
namespace detail
{

template <typename RowIterator,
          typename ColumnIterator,
          typename ValueIterator1,   // off-diagonal values (ValueType)
          typename DiagIterator,     // diagonal values    (DiagValueType)
          typename ValueIterator2,   // x
          typename ValueIterator3,   // y
          typename UnaryFunction,
          typename BinaryFunction1,
          typename BinaryFunction2,
          unsigned int VECTORS_PER_BLOCK,
          unsigned int THREADS_PER_VECTOR>
__global__ void
spmv_cr_vector_kernel(const unsigned int num_rows,
                      const RowIterator    Ap,
                      const ColumnIterator Aj,
                      const ValueIterator1 Ax,
                      const DiagIterator   diag,
                      const ValueIterator2 x,
                      ValueIterator3       y,
                      UnaryFunction   initialize,
                      BinaryFunction1 combine,
                      BinaryFunction2 reduce)
{
    typedef typename ::cuda::std::iterator_traits<RowIterator>::value_type    IndexType;
    typedef typename ::cuda::std::iterator_traits<ValueIterator3>::value_type ValueType;

    __shared__ volatile ValueType sdata[VECTORS_PER_BLOCK * THREADS_PER_VECTOR + THREADS_PER_VECTOR / 2];
    __shared__ volatile IndexType ptrs[VECTORS_PER_BLOCK][2];

    const IndexType THREADS_PER_BLOCK = VECTORS_PER_BLOCK * THREADS_PER_VECTOR;

    const IndexType thread_id   = THREADS_PER_BLOCK * blockIdx.x + threadIdx.x;
    const IndexType thread_lane = threadIdx.x & (THREADS_PER_VECTOR - 1);
    const IndexType vector_id   = thread_id   /  THREADS_PER_VECTOR;
    const IndexType vector_lane = threadIdx.x /  THREADS_PER_VECTOR;
    const IndexType num_vectors = VECTORS_PER_BLOCK * gridDim.x;

    for(IndexType row = vector_id; row < num_rows; row += num_vectors)
    {
        if(thread_lane < 2)
            ptrs[vector_lane][thread_lane] = Ap[row + thread_lane];

        const IndexType row_start = ptrs[vector_lane][0];
        const IndexType row_end   = ptrs[vector_lane][1];

        // Lane 0 seeds the accumulator with the diagonal contribution;
        // all other lanes start at zero and contribute only off-diagonal terms.
        ValueType sum = (thread_lane == 0)
            ? reduce(initialize(y[row]), combine(ValueType(diag[row]), x[row]))
            : ValueType(0);

        if (THREADS_PER_VECTOR == 32 && row_end - row_start > 32)
        {
            IndexType jj = row_start - (row_start & (THREADS_PER_VECTOR - 1)) + thread_lane;
            if(jj >= row_start && jj < row_end)
                sum = reduce(sum, combine(Ax[jj], x[Aj[jj]]));
            for(jj += THREADS_PER_VECTOR; jj < row_end; jj += THREADS_PER_VECTOR)
                sum = reduce(sum, combine(Ax[jj], x[Aj[jj]]));
        }
        else
        {
            for(IndexType jj = row_start + thread_lane; jj < row_end; jj += THREADS_PER_VECTOR)
                sum = reduce(sum, combine(Ax[jj], x[Aj[jj]]));
        }

        sdata[threadIdx.x] = sum;

        ValueType temp;
        if (THREADS_PER_VECTOR > 16) { temp = sdata[threadIdx.x + 16]; sdata[threadIdx.x] = sum = reduce(sum, temp); }
        if (THREADS_PER_VECTOR >  8) { temp = sdata[threadIdx.x +  8]; sdata[threadIdx.x] = sum = reduce(sum, temp); }
        if (THREADS_PER_VECTOR >  4) { temp = sdata[threadIdx.x +  4]; sdata[threadIdx.x] = sum = reduce(sum, temp); }
        if (THREADS_PER_VECTOR >  2) { temp = sdata[threadIdx.x +  2]; sdata[threadIdx.x] = sum = reduce(sum, temp); }
        if (THREADS_PER_VECTOR >  1) { temp = sdata[threadIdx.x +  1]; sdata[threadIdx.x] = sum = reduce(sum, temp); }

        if(thread_lane == 0)
            y[row] = ValueType(sdata[threadIdx.x]);
    }
}


template <unsigned int THREADS_PER_VECTOR,
          typename DerivedPolicy,
          typename MatrixType,
          typename VectorType1,
          typename VectorType2,
          typename UnaryFunction,
          typename BinaryFunction1,
          typename BinaryFunction2>
void __spmv_cr_vector(cuda::execution_policy<DerivedPolicy>& exec,
                      const MatrixType&  A,
                      const VectorType1& x,
                      VectorType2&       y,
                      UnaryFunction   initialize,
                      BinaryFunction1 combine,
                      BinaryFunction2 reduce)
{
    typedef typename MatrixType::index_type IndexType;

    typedef typename MatrixType::row_offsets_array_type::const_iterator     RowIterator;
    typedef typename MatrixType::column_indices_array_type::const_iterator  ColumnIterator;
    typedef typename MatrixType::values_array_type::const_iterator          ValueIterator1;
    typedef typename MatrixType::diagonal_values_array_type::const_iterator DiagIterator;
    typedef typename VectorType1::const_iterator                            ValueIterator2;
    typedef typename VectorType2::iterator                                  ValueIterator3;

    const size_t THREADS_PER_BLOCK = 128;
    const size_t VECTORS_PER_BLOCK = THREADS_PER_BLOCK / THREADS_PER_VECTOR;

    const size_t MAX_BLOCKS = cusp::system::cuda::detail::max_active_blocks(
        spmv_cr_vector_kernel<RowIterator, ColumnIterator, ValueIterator1, DiagIterator,
                              ValueIterator2, ValueIterator3,
                              UnaryFunction, BinaryFunction1, BinaryFunction2,
                              VECTORS_PER_BLOCK, THREADS_PER_VECTOR>,
        THREADS_PER_BLOCK, (size_t) 0);
    const size_t NUM_BLOCKS = ::cuda::std::min<size_t>(MAX_BLOCKS,
                                  DIVIDE_INTO(A.num_rows, VECTORS_PER_BLOCK));

    cudaStream_t s = stream(thrust::detail::derived_cast(exec));

    spmv_cr_vector_kernel<RowIterator, ColumnIterator, ValueIterator1, DiagIterator,
                          ValueIterator2, ValueIterator3,
                          UnaryFunction, BinaryFunction1, BinaryFunction2,
                          VECTORS_PER_BLOCK, THREADS_PER_VECTOR>
        <<<NUM_BLOCKS, THREADS_PER_BLOCK, 0, s>>>
        (A.num_rows,
         A.row_offsets.begin(), A.column_indices.begin(), A.values.begin(),
         A.diagonal_values.begin(),
         x.begin(), y.begin(),
         initialize, combine, reduce);
}


template <typename DerivedPolicy,
          typename MatrixType,
          typename VectorType1,
          typename VectorType2,
          typename UnaryFunction,
          typename BinaryFunction1,
          typename BinaryFunction2>
void multiply(cuda::execution_policy<DerivedPolicy>& exec,
              const MatrixType&  A,
              const VectorType1& x,
              VectorType2&       y,
              UnaryFunction   initialize,
              BinaryFunction1 combine,
              BinaryFunction2 reduce,
              cusp::cr_format,
              cusp::array1d_format,
              cusp::array1d_format)
{
    typedef typename MatrixType::index_type IndexType;

    // Select threads-per-vector based on average off-diagonal nnz per row.
    const IndexType offdiag_per_row = (A.num_rows > 0) ? A.num_entries / A.num_rows : 0;

    if (offdiag_per_row <=  2) { __spmv_cr_vector< 2>(exec, A, x, y, initialize, combine, reduce); return; }
    if (offdiag_per_row <=  4) { __spmv_cr_vector< 4>(exec, A, x, y, initialize, combine, reduce); return; }
    if (offdiag_per_row <=  8) { __spmv_cr_vector< 8>(exec, A, x, y, initialize, combine, reduce); return; }
    if (offdiag_per_row <= 16) { __spmv_cr_vector<16>(exec, A, x, y, initialize, combine, reduce); return; }
    __spmv_cr_vector<32>(exec, A, x, y, initialize, combine, reduce);
}

} // end namespace detail
} // end namespace cuda
} // end namespace system
} // end namespace cusp
