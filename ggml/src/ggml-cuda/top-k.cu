#include "argsort.cuh"
#include "top-k.cuh"

#include <numeric>
#include <vector>

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// widest row whose keys one block holds in registers, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_SELECT
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_SELECT 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_SELECT 16384
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_SELECT

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    const auto popc = [](const ggml_cuda_thread_mask_t mask) {
        if constexpr (warp_size == 64) {
            return __popcll(mask);
        } else {
            return __popc(mask);
        }
    };
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > threshold) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = col;
        } else if (key == threshold) {
            nties++;
        }
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = col;
        }
        pos += popc(ties);
    }
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, shift);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
        }

        top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms, states, ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

// the sum of value over all threads of the block
template <int nwarps>
static __device__ __forceinline__ int top_k_block_sum(int value, int * __restrict__ warp_sums) {
    value = warp_reduce_sum<WARP_SIZE>(value);
    if constexpr (nwarps == 1) {
        return value;
    }
    const int lane = threadIdx.x % WARP_SIZE;
    if (lane == 0) {
        warp_sums[threadIdx.x / WARP_SIZE] = value;
    }
    __syncthreads();
    const int total = warp_reduce_sum<WARP_SIZE>(lane < nwarps ? warp_sums[lane] : 0);
    __syncthreads();
    return total;
}

// the largest threshold with at least k keys at or above it: the k-th largest key, found bit by bit
// stops early when exactly k keys are left, then the threshold lies below all of them
template <int nwarps, int nkeys>
static __device__ __forceinline__ uint32_t top_k_threshold(const uint32_t (&keys)[nkeys], const int k, int * __restrict__ warp_sums) {
    uint32_t threshold = 0;
    for (int bit = 31; bit >= 0; --bit) {
        const uint32_t candidate = threshold | (1U << bit);
        int count = 0;
#pragma unroll
        for (int i = 0; i < nkeys; ++i) {
            count += keys[i] >= candidate;
        }
        count = top_k_block_sum<nwarps>(count, warp_sums);
        if (count == k) {
            return candidate - 1;
        }
        if (count > k) {
            threshold = candidate;
        }
    }
    return threshold;
}

// the key of a value, never 0: a selection does not count the slots with the key 0
static __device__ __forceinline__ uint32_t top_k_value_key(float value) {
    return max(top_k_float_to_ordered(value), 1U);
}

// each block selects among the values of one row
struct top_k_row_source {
    const float * values;
    int           ncols;

    __device__ __forceinline__ int      width(int) const { return ncols; }
    __device__ __forceinline__ size_t   group(int block) const { return block; }
    __device__ __forceinline__ uint32_t key(int block, int col) const { return top_k_value_key(values[(size_t) block * ncols + col]); }
    __device__ __forceinline__ int      result(int, int col, uint32_t) const { return col; }
};

struct top_k_candidate {
    uint32_t key;
    int      column;
};

// each block selects among the values of one part of a row, the results of all parts of a row lie side by side
struct top_k_part_source {
    const float * values;
    int           ncols;
    int           part_cols;
    int           nparts;
    int           first_column;     // the column of the first value, and the part of the first block,
    int           first_part;       // when the rows continue those of other sources
    int           row_parts;        // the parts of a row in all sources

    __device__ __forceinline__ int begin(int block) const { return block % nparts * part_cols; }

    __device__ __forceinline__ int      width(int block) const { return min(part_cols, ncols - begin(block)); }
    __device__ __forceinline__ size_t   group(int block) const { return (size_t) (block / nparts) * row_parts + first_part + block % nparts; }
    __device__ __forceinline__ uint32_t key(int block, int i) const {
        return top_k_value_key(values[(size_t) (block / nparts) * ncols + begin(block) + i]);
    }
    __device__ __forceinline__ top_k_candidate result(int block, int i, uint32_t key) const { return { key, first_column + begin(block) + i }; }
};

// each block selects among the candidates of all parts of one row
struct top_k_candidate_source {
    const top_k_candidate * candidates;
    int                     ncandidates;

    __device__ __forceinline__ int      width(int) const { return ncandidates; }
    __device__ __forceinline__ size_t   group(int block) const { return block; }
    __device__ __forceinline__ uint32_t key(int block, int i) const { return candidates[(size_t) block * ncandidates + i].key; }
    __device__ __forceinline__ int      result(int block, int i, uint32_t) const { return candidates[(size_t) block * ncandidates + i].column; }
};

// gives the selected keys of a warp consecutive places in the results, in column order
struct top_k_places {
    int next;

    // all lanes call this together
    __device__ __forceinline__ int take(const bool selected) {
        const uint32_t lanes = (uint32_t) ggml_cuda_ballot(selected);
        const int      place = next + __popc(lanes & ((1U << (threadIdx.x % WARP_SIZE)) - 1));
        next += __popc(lanes);
        return place;
    }
};

// each warp keeps the keys of a contiguous part of the source's columns in registers, one row of lanes per key
// writes the columns above the threshold, then the lowest columns at the threshold, both in column order
template <int nwarps, int nkeys, typename Source, typename Result>
static __global__ void top_k_select_kernel(const Source source, Result * __restrict__ dst, const int k) {
    __shared__ int warp_sums[nwarps];

    const int block     = blockIdx.x;
    const int warp      = threadIdx.x / WARP_SIZE;
    const int ncols     = source.width(block);
    const int warp_keys = (ncols + nwarps*WARP_SIZE - 1) / (nwarps*WARP_SIZE);
    const int col_begin = warp * warp_keys * WARP_SIZE + threadIdx.x % WARP_SIZE;
    Result *  results   = dst + source.group(block) * k;

    uint32_t keys[nkeys];
#pragma unroll
    for (int i = 0; i < nkeys; ++i) {
        const int col = col_begin + i*WARP_SIZE;
        keys[i] = i < warp_keys && col < ncols ? source.key(block, col) : 0;
    }

    const uint32_t threshold = top_k_threshold<nwarps>(keys, k, warp_sums);

    // the upper half counts the keys above the threshold, the lower half those at the threshold
    uint32_t counts = 0;
#pragma unroll
    for (int i = 0; i < nkeys; ++i) {
        counts += keys[i] > threshold ? 1U << 16 : keys[i] == threshold ? 1U : 0U;
    }
    counts = warp_reduce_sum<WARP_SIZE>((int) counts);
    if (threadIdx.x % WARP_SIZE == 0) {
        warp_sums[warp] = counts;
    }
    __syncthreads();
    uint32_t total  = 0;
    uint32_t before = 0;
    for (int w = 0; w < nwarps; ++w) {
        total  += (uint32_t) warp_sums[w];
        before += w < warp ? (uint32_t) warp_sums[w] : 0;
    }

    top_k_places above = { (int) (before >> 16) };
    top_k_places at    = { (int) ((total >> 16) + (before & 0xFFFF)) };
#pragma unroll
    for (int i = 0; i < nkeys; ++i) {
        const bool is_above    = keys[i] > threshold;
        const bool is_at       = keys[i] == threshold;
        const int  place_above = above.take(is_above);
        const int  place_at    = at.take(is_at);
        if (is_above || (is_at && place_at < k)) {
            results[is_above ? place_above : place_at] = source.result(block, col_begin + i*WARP_SIZE, keys[i]);
        }
    }
}

template <int nwarps, int nkeys, typename Source>
static bool top_k_try_select(const Source & source, int * dst, const int ncols, const int64_t nrows, const int k, cudaStream_t stream) {
    if (ncols > nwarps*WARP_SIZE*nkeys) {
        return false;
    }
    static_assert(nwarps*WARP_SIZE*nkeys < 1 << 16, "the counts do not fit in 16 bits");
    top_k_select_kernel<nwarps, nkeys><<<(int) nrows, nwarps*WARP_SIZE, 0, stream>>>(source, dst, k);
    return true;
}

template <typename Source>
static void top_k_select_cuda(const Source & source, int * dst, const int ncols, const int64_t nrows, const int k, cudaStream_t stream) {
    const bool launched =
        top_k_try_select< 1,  4>(source, dst, ncols, nrows, k, stream) || top_k_try_select< 4,  2>(source, dst, ncols, nrows, k, stream) ||
        top_k_try_select< 4,  4>(source, dst, ncols, nrows, k, stream) ||
        top_k_try_select< 4,  8>(source, dst, ncols, nrows, k, stream) || top_k_try_select< 4, 16>(source, dst, ncols, nrows, k, stream) ||
        top_k_try_select< 4, 24>(source, dst, ncols, nrows, k, stream) || top_k_try_select< 4, 32>(source, dst, ncols, nrows, k, stream) ||
        top_k_try_select<16, 16>(source, dst, ncols, nrows, k, stream) || top_k_try_select<16, 24>(source, dst, ncols, nrows, k, stream) ||
        top_k_try_select<16, 32>(source, dst, ncols, nrows, k, stream);
    GGML_ASSERT(launched);
}

static constexpr int TOP_K_PART_NWARPS = 4;
static constexpr int TOP_K_PART_NKEYS  = 32;
static constexpr int TOP_K_PART_NCOLS  = TOP_K_PART_NWARPS*WARP_SIZE*TOP_K_PART_NKEYS;

static int top_k_count_parts(const std::vector<top_k_row_source> & sources) {
    return std::accumulate(sources.begin(), sources.end(), 0, [](int nparts, const top_k_row_source & source) {
        return nparts + (source.ncols + TOP_K_PART_NCOLS - 1) / TOP_K_PART_NCOLS;
    });
}

// whether one block can select among the candidates of all parts of a row
static bool top_k_fits_parts(const int nparts, const int64_t nrows, const int64_t k) {
    return k <= TOP_K_PART_NCOLS && nparts * k <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_SELECT && nparts * nrows <= INT_MAX;
}

// the k largest of each part, then the k largest of those: reads the values once
// the rows of the sources side by side are the rows to select from
static void top_k_parts_cuda(
        ggml_cuda_pool & pool,
        const std::vector<top_k_row_source> & sources, int * dst, const int64_t nrows, const int k, cudaStream_t stream) {
    const int row_parts   = top_k_count_parts(sources);
    const int ncandidates = row_parts * k;

    ggml_cuda_pool_alloc<top_k_candidate> candidates(pool, (size_t) nrows * ncandidates);

    int first_column = 0;
    int first_part   = 0;
    for (const top_k_row_source & source : sources) {
        const int nparts = top_k_count_parts({ source });
        const top_k_part_source parts = { source.values, source.ncols, TOP_K_PART_NCOLS, nparts, first_column, first_part, row_parts };
        top_k_select_kernel<TOP_K_PART_NWARPS, TOP_K_PART_NKEYS>
            <<<(int) (nrows * nparts), TOP_K_PART_NWARPS*WARP_SIZE, 0, stream>>>(parts, candidates.get(), k);
        first_column += source.ncols;
        first_part   += nparts;
    }

    const top_k_candidate_source merged = { candidates.get(), ncandidates };
    top_k_select_cuda(merged, dst, ncandidates, nrows, k, stream);
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    const int device = ggml_cuda_get_device();

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_SELECT && nrows <= INT_MAX) {
        top_k_select_cuda(top_k_row_source{ src0_d, (int) ncols }, dst_d, ncols, nrows, k, stream);
        return;
    }

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

    const std::vector<top_k_row_source> rows = { { src0_d, (int) ncols } };
    if (top_k_fits_parts(top_k_count_parts(rows), nrows, k)) {
        top_k_parts_cuda(pool, rows, dst_d, nrows, k, stream);
        return;
    }

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}

static std::vector<top_k_row_source> top_k_concat_sources(const ggml_tensor * concat) {
    return {
        { (const float *) concat->src[0]->data, (int) concat->src[0]->ne[0] },
        { (const float *) concat->src[1]->data, (int) concat->src[1]->ne[0] },
    };
}

bool ggml_cuda_top_k_concat_supported(const ggml_tensor * concat, const ggml_tensor * dst) {
    const auto is_row_source = [](const ggml_tensor * src) {
        return src->type == GGML_TYPE_F32 && ggml_is_contiguous(src) && src->ne[0] > 0;
    };
    return dst->op == GGML_OP_TOP_K && dst->src[0] == concat && ggml_get_op_params_i32(concat, 0) == 0 &&
        concat->ne[0] > GGML_CUDA_TOP_K_NCOLS_THRESHOLD_SELECT && concat->ne[0] <= INT_MAX &&
        is_row_source(concat->src[0]) && is_row_source(concat->src[1]) &&
        top_k_fits_parts(top_k_count_parts(top_k_concat_sources(concat)), ggml_nrows(concat), dst->ne[0]);
}

void ggml_cuda_op_top_k_concat(ggml_backend_cuda_context & ctx, const ggml_tensor * concat, ggml_tensor * dst) {
    top_k_parts_cuda(ctx.pool(), top_k_concat_sources(concat), (int *) dst->data, ggml_nrows(concat), dst->ne[0], ctx.stream());
}
