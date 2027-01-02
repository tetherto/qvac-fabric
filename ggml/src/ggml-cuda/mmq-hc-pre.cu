#include "mmq-hc-pre.cuh"
#include "convert.cuh"
#include "mma.cuh"
#include "mmq-few.cuh"
#include "quantize.cuh"
#include "quantize-mmq-q8_1.cuh"

#include <type_traits>

static constexpr ggml_prec HC_PREC     = GGML_PREC_Q8;
static constexpr int       HC_J        = 64; // tokens per block
static constexpr int       HC_NTHREADS = 256;
static constexpr int       HC_I        = 128; // values of n_embd per block

// Writes the values of a tile as Q8_1 for MMQ with Q8_0 weights, and as F32 if dst is set. One warp per token.
static __device__ __forceinline__ void hc_pre_write_q8_1(
        const float (* s)[HC_I], float * __restrict__ dst, block_q8_1_mmq * __restrict__ q8_1, const int n_embd, const int n_tokens, const int token0, const int embd0) {
    constexpr mmq_q8_1_ds_layout ds_layout = MMQ_Q8_1_DS_LAYOUT_D4;
    const int i = 4*threadIdx.x;
    for (int token = token0 + threadIdx.y; token < min(token0 + HC_J, n_tokens); token += HC_NTHREADS/WARP_SIZE) {
        const float * v = s[token - token0] + i;
        const float4  x = make_float4(v[0], v[1], v[2], v[3]);
        if (dst != nullptr) {
            *(float4 *) (dst + (int64_t) token*n_embd + embd0 + i) = x;
        }
        mmq_q8_1_store<ds_layout>(q8_1[(int64_t) embd0/HC_I*n_tokens + token], i, mmq_q8_1_quantize<ds_layout>(x));
    }
}

// A block computes the same rows of all streams one after the other, so that the gates and the sums stay in registers.
// It asks for the values of a stream before the matmul of the gate, so that they arrive in the meantime, and converts them after it.
// normalize: x is multiplied by norm_scales and gamma first, see ggml_cuda_hc_norm
// quantize: the result is also written to q8_1, and to dst only if dst is set
template <ggml_type type, bool normalize, bool quantize, typename x_t>
__launch_bounds__(HC_NTHREADS, 1)
static __global__ void mul_mat_q_hc_pre(
        const char * __restrict__ w, const int * __restrict__ y, const x_t * __restrict__ x, const float * __restrict__ norm_scales,
        const float * __restrict__ gamma, float * __restrict__ dst, block_q8_1_mmq * __restrict__ q8_1, const int n_embd, const int hc, const int n_tokens,
        const int blocks_per_row, const int stride_row_w, const float scale) {
#ifdef TURING_MMA_AVAILABLE
    static_assert(ggml_cuda_mmq_get_nthreads(type, HC_J, false, HC_PREC) == HC_NTHREADS && ggml_cuda_mmq_get_I(type, HC_J, false, HC_PREC) == HC_I,
                  "the tile has to match the MMQ configuration");
    constexpr int n_sums = HC_J*HC_I / HC_NTHREADS;

    // neighboring blocks read the same tokens, whose values are next to each other in memory
    const int token0 = blockIdx.y*HC_J;
    const int embd0  = blockIdx.x*HC_I;
    const int * y_tile = y + token0*(sizeof(block_q8_1_mmq)/sizeof(int));

    float sums[n_sums] = {0.0f};
    for (int ih = 0; ih < hc; ++ih) {
        const int row0 = ih*n_embd + embd0;

        x_t xs[n_sums];
        mul_mat_q_for_each_output<type, HC_J, HC_PREC>([&](const int c, const int i, const int j) {
            const int64_t token = token0 + j;
            if (token < n_tokens) {
                xs[c] = x[token*hc*n_embd + row0 + i];
            }
        });

        float gates[n_sums] = {0.0f};
        mul_mat_q_accumulate<type, HC_J, false, HC_PREC, false>(
            gates, w, nullptr, row0*stride_row_w, y_tile, stride_row_w, n_tokens, HC_I - 1, 0, blocks_per_row, /*prefetch_x =*/ token0 == 0);

        mul_mat_q_for_each_output<type, HC_J, HC_PREC>([&](const int c, const int i, const int j) {
            const int token = token0 + j;
            if (token >= n_tokens) {
                return;
            }
            float value = ggml_cuda_cast<float>(xs[c]);
            if constexpr (normalize) {
                value = norm_scales[token*hc + ih] * value * gamma[row0 + i];
            }
            sums[c] += value * (1.0f / (1.0f + expf(-gates[c])));
        });
    }

    if constexpr (quantize) {
        // the tiles are done, so their shared memory can hold the result
        extern __shared__ int data_mul_mat_q[];
        float (* s)[HC_I] = (float (*)[HC_I]) data_mul_mat_q;
        mul_mat_q_for_each_output<type, HC_J, HC_PREC>([&](const int c, const int i, const int j) {
            s[j][i] = scale * sums[c];
        });
        __syncthreads();
        hc_pre_write_q8_1(s, dst, q8_1, n_embd, n_tokens, token0, embd0);
        return;
    }
    mul_mat_q_for_each_output<type, HC_J, HC_PREC>([&](const int c, const int i, const int j) {
        if (token0 + j < n_tokens) {
            dst[(int64_t) (token0 + j)*n_embd + embd0 + i] = scale * sums[c];
        }
    });
#else
    GGML_UNUSED_VARS(w, y, x, norm_scales, gamma, dst, q8_1, n_embd, hc, n_tokens, blocks_per_row, stride_row_w, scale);
    NO_DEVICE_CODE;
#endif // TURING_MMA_AVAILABLE
}

bool ggml_cuda_hc_up_pre_supported(const ggml_tensor * up, const ggml_tensor * pre, const ggml_cuda_hc_norm * norm) {
    const ggml_tensor * w  = up->src[0];
    const ggml_tensor * lo = up->src[1];
    const ggml_tensor * x  = norm != nullptr ? norm->x : pre->src[0];

    const auto & device = ggml_cuda_info().devices[ggml_cuda_get_device()];
    if (!turing_mma_available(device.cc) || w->type != GGML_TYPE_Q8_0 || !ggml_is_matrix(w) || !ggml_is_contiguous(w) ||
        ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    if (norm == nullptr && ggml_cuda_should_use_mmq_few(w, lo, nullptr, device.cc)) { // faster as two kernels
        return false;
    }
    for (const ggml_tensor * t : { lo, x, (const ggml_tensor *) pre }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
            return false;
        }
    }
    const int64_t n_embd   = pre->ne[0];
    const int64_t n_tokens = pre->ne[1];
    return ggml_is_matrix(lo) && lo->ne[1] == n_tokens && n_embd % HC_I == 0 && x->ne[0] == n_embd && x->ne[2] == n_tokens &&
        w->ne[1] == n_embd*x->ne[1] && ggml_get_op_params_i32(pre, 1) != 0;
}

static size_t get_nbytes_shared(const int cc) {
    const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(GGML_TYPE_Q8_0, HC_J, /*fallback =*/ false, cc, HC_PREC);
    GGML_ASSERT(config.nthreads == HC_NTHREADS && config.I == HC_I);
    return mmq_get_nbytes_shared(config, cc);
}

template <bool normalize, bool quantize, typename x_t, typename... Args>
static void launch_hc_up_pre(const dim3 grid, const int cc, cudaStream_t stream, const char * w, const int * y, const x_t * x, Args... args) {
    const size_t nbytes_shared = std::max(get_nbytes_shared(cc), quantize ? HC_J*HC_I*sizeof(float) : 0);
    CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q_hc_pre<GGML_TYPE_Q8_0, normalize, quantize, x_t>), nbytes_shared);
    mul_mat_q_hc_pre<GGML_TYPE_Q8_0, normalize, quantize, x_t><<<grid, dim3(WARP_SIZE, HC_NTHREADS/WARP_SIZE, 1), nbytes_shared, stream>>>(w, y, x, args...);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_hc_up_pre(ggml_backend_cuda_context & ctx, const ggml_tensor * up, ggml_tensor * pre, const ggml_cuda_hc_norm * norm,
        void * q8_1, const bool only_q8_1) {
    GGML_ASSERT(ggml_cuda_hc_up_pre_supported(up, pre, norm) && (q8_1 != nullptr || !only_q8_1));
    const ggml_tensor * w  = up->src[0];
    const ggml_tensor * lo = up->src[1];
    const ggml_tensor * x  = norm != nullptr ? norm->x : pre->src[0];

    const int64_t n_embd    = pre->ne[0];
    const int64_t n_tokens  = pre->ne[1];
    const int64_t n_lo      = GGML_PAD(lo->ne[0], MATRIX_ROW_PADDING);
    const int64_t lo_stride = lo->nb[1] / sizeof(float);

    // a block reads a full tile, up to HC_J - 1 columns more than there are
    ggml_cuda_pool_alloc<char> lo_q8_1(ctx.pool(), (n_tokens + HC_J) * n_lo / QK8_1_MMQ * sizeof(block_q8_1_mmq));
    quantize_mmq_q8_1_cuda((const float *) lo->data, nullptr, lo_q8_1.ptr, w->type, lo->ne[0], lo_stride, lo_stride*n_tokens, lo_stride*n_tokens,
                           n_lo, n_tokens, 1, 1, ctx.stream());

    const auto launch = [&](auto normalize, auto quantize, const auto * x_data) {
        launch_hc_up_pre<decltype(normalize)::value, decltype(quantize)::value>(
            dim3(n_embd / HC_I, (n_tokens + HC_J - 1) / HC_J, 1), ggml_cuda_info().devices[ctx.device].cc, ctx.stream(),
            (const char *) w->data, (const int *) lo_q8_1.ptr, x_data, norm != nullptr ? norm->scales : nullptr,
            norm != nullptr ? (const float *) norm->gamma->data : nullptr, only_q8_1 ? nullptr : (float *) pre->data, (block_q8_1_mmq *) q8_1,
            (int) n_embd, (int) x->ne[1], (int) n_tokens, (int) (w->ne[0] / ggml_blck_size(w->type)), (int) (w->nb[1] / ggml_type_size(w->type)),
            ggml_get_op_params_f32(pre, 0));
    };
    const auto launch_x = [&](auto normalize, const auto * x_data) {
        if (q8_1 != nullptr) {
            launch(normalize, std::true_type{}, x_data);
        } else {
            launch(normalize, std::false_type{}, x_data);
        }
    };
    if (norm == nullptr) {
        launch_x(std::false_type{}, (const float *) x->data);
    } else if (norm->x_bf16) {
        launch_x(std::true_type{}, (const nv_bfloat16 *) x->data);
    } else {
        launch_x(std::true_type{}, (const float *) x->data);
    }
}
