#include "common.cuh"
#include "mmid.cuh"

// To reduce shared memory use, store "it" and "iex_used" with 22/10 bits each.
struct mm_ids_helper_store {
    uint32_t data;

    __device__ mm_ids_helper_store(const uint32_t it, const uint32_t iex_used) {
        data = (it & 0x003FFFFF) | (iex_used << 22);
    }

    __device__ uint32_t it() const {
        return data & 0x003FFFFF;
    }

    __device__ uint32_t iex_used() const {
        return data >> 22;
    }
};
static_assert(sizeof(mm_ids_helper_store) == 4, "unexpected size for mm_ids_helper_store");

// the generic path passes 0, which needs no padding since it never groups lanes by token
template <int n> struct mm_ids_pow2 { static constexpr int value = 2*mm_ids_pow2<(n + 1)/2>::value; };
template <>      struct mm_ids_pow2<1> { static constexpr int value = 1; };
template <>      struct mm_ids_pow2<0> { static constexpr int value = 1; };

// Writes the tiles of an expert that owns the compact columns [col_first, col_stop).
static __device__ __forceinline__ void write_tile_specs(
        ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec, const int expert, const int col_first, const int col_stop, const int n_cols,
        const uint3 tile_width) {
    int col_low  = col_first;
    int col_high = min(col_first + int(tile_width.z), col_stop);

    // The while loop covers all tiles at the seams containing the column with % tile_width == 0.
    while (col_high > fastdiv(col_low + tile_width.z - 1, tile_width) * tile_width.z) {
        tile_spec[fastdiv(col_low + tile_width.z - 1, tile_width)]
            = {expert, col_low, col_high, /*padding =*/ 0};

        col_low  = col_high;
        col_high = min(col_high + int(tile_width.z), col_stop);
    }

    // Finally, at most one extra tile_spec between the seams per expert.
    tile_spec[fastdiv(n_cols + tile_width.z - 1, tile_width) + expert]
        = {expert, col_low, col_high, /*padding =*/ 0};
}

// Helper function for mul_mat_id, converts ids to a more convenient format.
// ids_src1 describes how to permute the flattened column indices of src1 in order to get a compact src1 tensor sorted by expert.
// ids_dst describes the same mapping but for the dst tensor.
// The first (n_tokens*n_expert_used + J - 1) / tile_width elements of tile_spec contain the specication for
//   matrix multiplication tiles at token positions which are exactly divided by tile_width.
// Additionally the following n_expert elements of tile_spec may contain additional tiles that fall between these seams.
template <int n_expert_used_template>
__launch_bounds__(ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mm_ids_helper(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_tokens, const int n_expert_used_var, const int nchannels_y, const uint3 tile_width,
        const int si1, const int sis1, const bool write_inverse) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int n_expert_used = n_expert_used_template == 0 ? n_expert_used_var : n_expert_used_template;
    const int expert = blockIdx.x;

    extern __shared__ char data_mm_ids_helper[];
    mm_ids_helper_store * store = (mm_ids_helper_store *) data_mm_ids_helper;

    int nex_prev   = 0; // Number of columns for experts with a lower index.
    int it_compact = 0; // Running index for the compact slice of this expert.

    if constexpr (n_expert_used_template == 0) {
        // Generic implementation:
        for (int it = 0; it < n_tokens; ++it) {
            int iex_used = -1; // The index at which the expert is used, if any.
            for (int iex = threadIdx.x; iex < n_expert_used; iex += warp_size) {
                const int expert_used = ids[it*si1 + iex];
                nex_prev += expert_used < expert;
                if (expert_used == expert) {
                    iex_used = iex;
                }
            }

            if (iex_used != -1) {
                store[it_compact] = mm_ids_helper_store(it, iex_used);
            }

            if (warp_reduce_any<warp_size>(iex_used != -1)) {
                it_compact++;
            }
        }
    } else {
        // Implementation optimized for specific numbers of experts used:
        // a warp holds a whole number of token slots, so the slot count is padded to a power of 2
        constexpr int neu_padded = mm_ids_pow2<n_expert_used_template>::value;
        static_assert(neu_padded <= warp_size && warp_size % neu_padded == 0, "bad n_expert_used");
        for (int it0 = 0; it0 < n_tokens; it0 += warp_size/neu_padded) {
            const int it = it0 + threadIdx.x / neu_padded;

            const int iex = threadIdx.x % neu_padded; // The index at which the expert is used, if any.
            const int expert_used = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens ?
                ids[it*si1 + iex] : INT_MAX;
            const int iex_used = expert_used == expert ? iex : -1;
            nex_prev += expert_used < expert;

            // Whether the threads at this token position have used the expert:
            const int it_compact_add_self = warp_reduce_any<neu_padded>(iex_used != -1);

            // Do a scan over threads at lower token positions in warp to get the correct index for writing data:
            int it_compact_add_lower = 0;
#pragma unroll
            for (int offset = neu_padded; offset < warp_size; offset += neu_padded) {
                const int tmp = ggml_cuda_shfl_up(it_compact_add_self, offset, warp_size);
                if (threadIdx.x >= static_cast<unsigned int>(offset)) {
                    it_compact_add_lower += tmp;
                }
            }

            if (iex_used != -1) {
                store[it_compact + it_compact_add_lower] = mm_ids_helper_store(it, iex_used);
            }

            // The thread with the highest index in the warp always has the sum over the whole warp, use it to increment all threads:
            it_compact += ggml_cuda_shfl(it_compact_add_lower + it_compact_add_self, warp_size - 1, warp_size);
        }
    }
    nex_prev = warp_reduce_sum<warp_size>(nex_prev);
    ggml_cuda_syncwarp();

    for (int itc = threadIdx.x; itc < it_compact; itc += warp_size) {
        const mm_ids_helper_store store_it = store[itc];
        const int it       = store_it.it();
        const int iex_used = store_it.iex_used();
        ids_dst[nex_prev + itc] = it*n_expert_used + iex_used;
        // ids_src1 holds the forward map, or the inverse map (token slot -> compact row) for quant dedup
        if (write_inverse) {
            ids_src1[it*n_expert_used + iex_used] = nex_prev + itc;
        } else {
            ids_src1[nex_prev + itc] = it*sis1 + iex_used % nchannels_y;
        }
    }

    if (threadIdx.x == 0) {
        write_tile_specs(tile_spec, expert, nex_prev, nex_prev + it_compact, n_tokens*n_expert_used, tile_width);
    }
}

template <int n_expert_used_template>
static void launch_mm_ids_helper(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_experts, const int n_tokens, const int n_expert_used_var, const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse, cudaStream_t stream) {
    GGML_ASSERT(n_tokens          < (1 << 22) && "too few bits in mm_ids_helper_store");
    GGML_ASSERT(n_expert_used_var < (1 << 10) && "too few bits in mm_ids_helper_store");

    const int id = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[id].warp_size;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
    CUDA_SET_SHARED_MEMORY_LIMIT(mm_ids_helper<n_expert_used_template>, smpbo);

    const uint3 tile_width_fd = init_fastdiv_values(tile_width);

    const dim3 num_blocks(n_experts, 1, 1);
    const dim3 block_size(warp_size, 1, 1);
    const size_t nbytes_shared = n_tokens*sizeof(mm_ids_helper_store);
    GGML_ASSERT(nbytes_shared <= smpbo);
    mm_ids_helper<n_expert_used_template><<<num_blocks, block_size, nbytes_shared, stream>>>
        (ids, ids_src1, ids_dst, tile_spec, n_tokens, n_expert_used_var, nchannels_y, tile_width_fd, si1, sis1, write_inverse);
}

// The same result as mm_ids_helper by a counting sort, for many tokens: it reads the ids twice and not once per expert.
// A chunk is one block of threads with one id each. counts and offsets: [n_chunks, n_experts]
static constexpr int MM_IDS_SORT_THREADS         = 256;
static constexpr int MM_IDS_SORT_MIN_TOKENS      = 512;
static constexpr int MM_IDS_SORT_MAX_EXPERT_USED = 32;
static constexpr int MM_IDS_SCAN_THREADS         = 1024;

static __device__ __forceinline__ int read_id(
        const int32_t * __restrict__ ids, const int si1, const int n_tokens, const int n_expert_used, const int it, const int iex) {
    return iex < n_expert_used && it < n_tokens ? ids[(int64_t) it*si1 + iex] : -1;
}

static __global__ void mm_ids_count(
        const int32_t * __restrict__ ids, int32_t * __restrict__ counts, const int n_experts, const int n_chunks,
        const int n_tokens, const int n_expert_used, const int tokens_per_chunk, const int si1) {
    extern __shared__ int s_count[];
    for (int expert = threadIdx.x; expert < n_experts; expert += blockDim.x) {
        s_count[expert] = 0;
    }
    __syncthreads();

    const int slot   = threadIdx.x / n_expert_used;
    const int expert = slot < tokens_per_chunk ?
        read_id(ids, si1, n_tokens, n_expert_used, blockIdx.x*tokens_per_chunk + slot, threadIdx.x % n_expert_used) : -1;
    if (expert >= 0) {
        atomicAdd(&s_count[expert], 1);
    }
    __syncthreads();

    for (int i = threadIdx.x; i < n_experts; i += blockDim.x) {
        counts[(int64_t) i*n_chunks + blockIdx.x] = s_count[i];
    }
}

// Exclusive prefix sum of n values in one block. Each step takes the next blockDim.x values, one per thread, so that the
// threads of a warp write to the same cache lines.
static __global__ void mm_ids_scan(int32_t * __restrict__ values, const int n) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int n_warps   = MM_IDS_SCAN_THREADS / warp_size;
    __shared__ int s_warp[n_warps];
    const int warp = threadIdx.x / warp_size;
    const int lane = threadIdx.x % warp_size;

    int before = 0; // sum of the steps so far
    for (int first = 0; first < n; first += MM_IDS_SCAN_THREADS) {
        const int i     = first + threadIdx.x;
        const int value = i < n ? values[i] : 0;

        int sum = value; // of this value and those before it in the warp
#pragma unroll
        for (int offset = 1; offset < warp_size; offset *= 2) {
            const int lower = ggml_cuda_shfl_up(sum, offset, warp_size);
            sum += lane >= offset ? lower : 0;
        }
        if (lane == warp_size - 1) {
            s_warp[warp] = sum;
        }
        __syncthreads();

        int lower_warps = 0;
        int all_warps   = 0;
#pragma unroll
        for (int w = 0; w < n_warps; ++w) {
            lower_warps += w < warp ? s_warp[w] : 0;
            all_warps   += s_warp[w];
        }
        if (i < n) {
            values[i] = before + lower_warps + sum - value;
        }
        before += all_warps;
        __syncthreads();
    }
}

static __global__ void mm_ids_place(
        const int32_t * __restrict__ ids, const int32_t * __restrict__ offsets, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst,
        const int n_chunks, const int n_tokens, const int n_expert_used, const int tokens_per_chunk, const int nchannels_y,
        const int si1, const int sis1, const bool write_inverse) {
    __shared__ int s_expert[MM_IDS_SORT_THREADS];
    const int slot   = threadIdx.x / n_expert_used;
    const int it     = blockIdx.x*tokens_per_chunk + slot;
    const int iex    = threadIdx.x % n_expert_used;
    const int expert = slot < tokens_per_chunk ? read_id(ids, si1, n_tokens, n_expert_used, it, iex) : -1;
    s_expert[threadIdx.x] = expert;
    __syncthreads();
    if (expert < 0) {
        return;
    }

    int rank = 0; // earlier uses of the expert in this chunk
    for (int i = 0; i < int(threadIdx.x); ++i) {
        rank += s_expert[i] == expert;
    }
    const int col = offsets[(int64_t) expert*n_chunks + blockIdx.x] + rank;
    ids_dst[col] = it*n_expert_used + iex;
    if (write_inverse) {
        ids_src1[it*n_expert_used + iex] = col;
    } else {
        ids_src1[col] = it*sis1 + iex % nchannels_y;
    }
}

static __global__ void mm_ids_tiles(
        const int32_t * __restrict__ offsets, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec, const int n_experts, const int n_chunks,
        const int n_cols, const uint3 tile_width) {
    const int expert = blockIdx.x*blockDim.x + threadIdx.x;
    if (expert < n_experts) {
        const int col_stop = expert + 1 < n_experts ? offsets[(int64_t) (expert + 1)*n_chunks] : n_cols;
        write_tile_specs(tile_spec, expert, offsets[(int64_t) expert*n_chunks], col_stop, n_cols, tile_width);
    }
}

static void launch_mm_ids_sort(
        ggml_backend_cuda_context & ctx, const int32_t * ids, int32_t * ids_src1, int32_t * ids_dst, ggml_cuda_mm_id_tile_spec * tile_spec,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse, cudaStream_t stream) {
    constexpr int threads = MM_IDS_SORT_THREADS;
    const int tokens_per_chunk = threads / n_expert_used;
    const int n_chunks         = (n_tokens + tokens_per_chunk - 1) / tokens_per_chunk;

    ggml_cuda_pool_alloc<int32_t> offsets(ctx.pool(), (size_t) n_experts*n_chunks);
    mm_ids_count<<<n_chunks, threads, n_experts*sizeof(int), stream>>>(
        ids, offsets.get(), n_experts, n_chunks, n_tokens, n_expert_used, tokens_per_chunk, si1);
    mm_ids_scan<<<1, MM_IDS_SCAN_THREADS, 0, stream>>>(offsets.get(), n_experts*n_chunks);
    mm_ids_place<<<n_chunks, threads, 0, stream>>>(
        ids, offsets.get(), ids_src1, ids_dst, n_chunks, n_tokens, n_expert_used, tokens_per_chunk, nchannels_y, si1, sis1, write_inverse);
    mm_ids_tiles<<<(n_experts + threads - 1) / threads, threads, 0, stream>>>(
        offsets.get(), tile_spec, n_experts, n_chunks, n_tokens*n_expert_used, init_fastdiv_values(tile_width));
}

void ggml_cuda_launch_mm_ids_helper(
        ggml_backend_cuda_context & ctx,
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse, cudaStream_t stream) {
    if (n_tokens >= MM_IDS_SORT_MIN_TOKENS && n_expert_used <= MM_IDS_SORT_MAX_EXPERT_USED) {
        launch_mm_ids_sort(ctx, ids, ids_src1, ids_dst, tile_spec,
            n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse, stream);
        return;
    }
    switch (n_expert_used) {
        case  2:
            launch_mm_ids_helper< 2>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse, stream);
            break;
        case  4:
            launch_mm_ids_helper< 4>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse, stream);
            break;
        case  6:
            launch_mm_ids_helper< 6>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse, stream);
            break;
        case  8:
            launch_mm_ids_helper< 8>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse, stream);
            break;
        case 10:
            launch_mm_ids_helper<10>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse, stream);
            break;
        case 16:
            launch_mm_ids_helper<16>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse, stream);
            break;
        case 32:
            launch_mm_ids_helper<32>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse, stream);
            break;
        default:
            launch_mm_ids_helper< 0>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse, stream);
            break;
    }
}
