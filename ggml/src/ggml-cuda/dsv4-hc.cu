#include "common.cuh"
#include "dsv4-hc.cuh"
#include "f32-values.cuh"
#include "quantize-mmq-q8_1.cuh"


static constexpr int DSV4_HC = 4;


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

// normalize: x is multiplied by norm_scales and gamma first, see ggml_cuda_hc_norm
template <bool gated, bool normalize>
static __global__ void dsv4_hc_pre_f32(
        const ggml_cuda_f32_values x,
        const float * weights,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale,
        const float * norm_scales,
        const float * gamma) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        float xv = x.load(i0*sx0 + ih*sx1 + it*sx2);
        if constexpr (normalize) {
            xv = norm_scales[ih + it*hc] * xv * gamma[i0 + ih*n_embd];
        }
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-weights[i0*sw0 + ih*sw1 + it*sw2]));
        } else {
            wv = weights[ih*sw0 + it*sw1];
        }
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = scale * sum;
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
template <bool has_comb, bool gated>
static __global__ void dsv4_hc_post_f32(
        const float * x,
        const float * residual,
        const float * post,
        const float * comb,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float p = post[idst*sp0 + it*sp1];
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float sum = x[i0*sx0 + it*sx1] * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += residual[i0*sr0 + isrc*sr1 + it*sr2] * comb[idst*sc0 + isrc*sc1 + it*sc2];
        }
    } else {
        sum += residual[i0*sr0 + idst*sr1 + it*sr2];
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = sum;
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_hc_norm * norm, const int64_t first) {
    const ggml_tensor * x       = norm != nullptr ? norm->x : dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = dst->ne[1];
    GGML_ASSERT(first + n_tokens <= x->ne[2]);

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    GGML_ASSERT(norm == nullptr || gated);
    auto kernel = norm != nullptr ? dsv4_hc_pre_f32<true, true> : gated ? dsv4_hc_pre_f32<true, false> : dsv4_hc_pre_f32<false, false>;
    ggml_cuda_kernel_launch(kernel, launch_params,
            ggml_cuda_f32_values{ x->data, norm != nullptr && norm->x_bf16 } + first*nbx2 / sizeof(float), (const float *) weights->data, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float), nbx2 / sizeof(float),
            nbw0 / sizeof(float), nbw1 / sizeof(float), nbw2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float),
            scale,
            norm != nullptr ? norm->scales + first*hc : nullptr,
            norm != nullptr ? (const float *) norm->gamma->data : nullptr);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the SCALE -> SIGMOID -> SCALE chain
    const bool          gated = gate_scale_in != nullptr;
    const ggml_tensor * post  = gated ? gate_scale_in->src[0] : dst->src[2];

    const float gate_in  = gated ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(residual->type == GGML_TYPE_F32);
    GGML_ASSERT(post->type == GGML_TYPE_F32);
    GGML_ASSERT(comb == nullptr || comb->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int block_size = 256;
    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = comb ? (gated ? dsv4_hc_post_f32<true,  true> : dsv4_hc_post_f32<true,  false>)
                       : (gated ? dsv4_hc_post_f32<false, true> : dsv4_hc_post_f32<false, false>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x->data, (const float *) residual->data,
            (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float),
            nbr0 / sizeof(float), nbr1 / sizeof(float), nbr2 / sizeof(float),
            nbp0 / sizeof(float), nbp1 / sizeof(float),
            nbc0 / sizeof(float), nbc1 / sizeof(float), nbc2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            gate_in, gate_out);
}

static __device__ __forceinline__ float sum_of_squares(const float4 v) {
    return v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
}

// where the kernel puts 4 normalized values, from value i0 of token it on: into the Q8_1 copy for MMQ, or into memory
template <mmq_q8_1_ds_layout ds_layout>
struct hc_norm_to_q8_1 {
    block_q8_1_mmq * blocks;
    float *          scales; // of the norm, [hc, n_tokens]
    int64_t          n_tokens;

    __device__ __forceinline__ void store4(const int64_t it, const int64_t i0, const float4 xn) const {
        mmq_q8_1_store<ds_layout>(blocks[i0/QK8_1_MMQ*n_tokens + it], i0 % QK8_1_MMQ, mmq_q8_1_quantize<ds_layout>(xn));
    }
    __device__ __forceinline__ void store_scale(const int64_t stream, const float scale) const { scales[stream] = scale; }
};

struct hc_norm_to_f32 {
    float * data;
    int64_t stride; // of a token

    __device__ __forceinline__ void store4(const int64_t it, const int64_t i0, const float4 xn) const {
        *(float4 *) (data + it*stride + i0) = xn;
    }
    __device__ __forceinline__ void store_scale(const int64_t, const float) const {}
};

// One block per token and stream, a thread holds vpt times 4 values. The streams of a token run next to each other, so that
// they share the read of x. The norm reduces in the order of rms_norm_f32.
// gate_scale: if it is not 0, the weights are gate_scale*sigmoid(post)
template <typename norm_out_t, int block_size, int vpt>
static __global__ void hc_post_norm_f32(
        const ggml_cuda_f32_values x, const ggml_cuda_f32_values residual, const float * post, const float * gamma, const ggml_cuda_f32_values dst,
        const norm_out_t norm_out, const int n_embd, const int hc, const int64_t post_stride, const float gate_scale, const float eps) {
    ggml_cuda_pdl_lc();
    extern __shared__ float s_sum[];

    const int64_t stream = blockIdx.x;
    const int64_t it     = stream / hc;
    const int64_t ih     = stream % hc;

    const float4 * gamma4 = (const float4 *) (gamma + ih*n_embd);
    const ggml_cuda_f32_values x_token    = x        + it*n_embd;
    const ggml_cuda_f32_values stream_in  = residual + stream*n_embd;
    const ggml_cuda_f32_values stream_out = dst      + stream*n_embd;
    ggml_cuda_pdl_sync();
    const float    w         = post[ih + it*post_stride];
    const float    p         = gate_scale != 0.0f ? gate_scale * (1.0f / (1.0f + expf(-w))) : w;

    float4 v[vpt];
    float  sum = 0.0f;
#pragma unroll
    for (int k = 0; k < vpt; ++k) {
        const int i = threadIdx.x + k*block_size;
        if (i < n_embd/4) {
            const float4 xi = x_token.load4(i);
            const float4 ri = stream_in.load4(i);
            v[k] = make_float4(xi.x*p + ri.x, xi.y*p + ri.y, xi.z*p + ri.z, xi.w*p + ri.w);
            stream_out.store4(i, v[k]);
            sum += sum_of_squares(v[k]);
        }
    }

    const float scale = rsqrtf(block_reduce<block_reduce_method::SUM, block_size>(sum, s_sum) / n_embd + eps);
    if (threadIdx.x == 0) {
        norm_out.store_scale(stream, scale);
    }

#pragma unroll
    for (int k = 0; k < vpt; ++k) {
        const int i = threadIdx.x + k*block_size;
        if (i < n_embd/4) {
            const float4 g = gamma4[i];
            norm_out.store4(it, ih*n_embd + 4*i, make_float4(scale*v[k].x*g.x, scale*v[k].y*g.y, scale*v[k].z*g.z, scale*v[k].w*g.w));
        }
    }
}

// sigmoid, scale: null, or the nodes that compute the weights of the HC_POST
template <typename norm_out_t>
static void launch_hc_post_norm(ggml_backend_cuda_context & ctx, ggml_tensor * post, const ggml_tensor * norm, const ggml_tensor * mul,
        const ggml_tensor * sigmoid, const ggml_tensor * scale, const bool x_bf16, const bool residual_bf16, const bool post_bf16, const norm_out_t norm_out) {
    const ggml_tensor * weights = sigmoid != nullptr ? sigmoid->src[0] : post->src[2];
    const int64_t       n_embd  = post->ne[0];
    const int64_t       hc      = post->ne[1];

    const auto launch = [&](auto kernel, int block_size) {
        const ggml_cuda_kernel_launch_params params(dim3(post->ne[2]*hc, 1, 1), dim3(block_size, 1, 1), WARP_SIZE*sizeof(float), ctx.stream());
        ggml_cuda_kernel_launch(kernel, params,
            ggml_cuda_f32_values{ post->src[0]->data, x_bf16 }, ggml_cuda_f32_values{ post->src[1]->data, residual_bf16 }, (const float *) weights->data,
            (const float *) mul->src[1]->data, ggml_cuda_f32_values{ post->data, post_bf16 }, norm_out,
            (int) n_embd, (int) hc, (int64_t) (weights->nb[1] / sizeof(float)), scale != nullptr ? ggml_get_op_params_f32(scale, 0) : 0.0f,
            ggml_get_op_params_f32(norm, 0));
    };
    if (n_embd <= 4*512) {
        launch(hc_post_norm_f32<norm_out_t,  512, 1>,  512);
    } else if (n_embd <= 4*1024) {
        launch(hc_post_norm_f32<norm_out_t, 1024, 1>, 1024);
    } else {
        launch(hc_post_norm_f32<norm_out_t, 1024, 4>, 1024);
    }
}

static constexpr int64_t HC_POST_NORM_MAX_EMBD = 4*4*1024;

bool ggml_cuda_hc_post_norm_supported(const ggml_tensor * post, const ggml_tensor * norm, const ggml_tensor * mul) {
    const ggml_tensor * x        = post->src[0];
    const ggml_tensor * residual = post->src[1];
    const ggml_tensor * weights  = post->src[2];
    const ggml_tensor * gamma    = mul->src[1];
    const int64_t       n_embd   = post->ne[0];
    const int64_t       hc       = post->ne[1];
    for (const ggml_tensor * t : { x, residual, post, gamma }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
            return false;
        }
    }
    return post->src[3] == nullptr && weights->type == GGML_TYPE_F32 && weights->nb[0] == sizeof(float) &&
        norm->src[0] == post && mul->src[0] == norm && ggml_is_matrix(gamma) && gamma->ne[0] == n_embd && gamma->ne[1] == hc &&
        n_embd % QK8_1_MMQ == 0 && n_embd*hc % MATRIX_ROW_PADDING == 0 && n_embd <= HC_POST_NORM_MAX_EMBD;
}

void ggml_cuda_op_hc_post_norm(ggml_backend_cuda_context & ctx, ggml_tensor * post, const ggml_tensor * norm, const ggml_tensor * mul,
        const ggml_type weight_type, void * q8_1, float * scales, const bool x_bf16, const bool residual_bf16, const bool post_bf16) {
    GGML_ASSERT(ggml_cuda_hc_post_norm_supported(post, norm, mul));

    const auto launch = [&](auto ds_layout) {
        launch_hc_post_norm(ctx, post, norm, mul, nullptr, nullptr, x_bf16, residual_bf16, post_bf16,
            hc_norm_to_q8_1<decltype(ds_layout)::value>{ (block_q8_1_mmq *) q8_1, scales, post->ne[2] });
    };
    switch (mmq_get_q8_1_ds_layout(weight_type)) {
        case MMQ_Q8_1_DS_LAYOUT_D4:
            launch(std::integral_constant<mmq_q8_1_ds_layout, MMQ_Q8_1_DS_LAYOUT_D4>{});
            break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:
            launch(std::integral_constant<mmq_q8_1_ds_layout, MMQ_Q8_1_DS_LAYOUT_DS4>{});
            break;
        case MMQ_Q8_1_DS_LAYOUT_D2S6:
            launch(std::integral_constant<mmq_q8_1_ds_layout, MMQ_Q8_1_DS_LAYOUT_D2S6>{});
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_cuda_op_hc_post_norm_f32(ggml_backend_cuda_context & ctx, ggml_tensor * post, const ggml_tensor * norm, const ggml_tensor * mul,
        const ggml_tensor * sigmoid, const ggml_tensor * scale) {
    GGML_ASSERT(ggml_cuda_hc_post_norm_supported(post, norm, mul));
    launch_hc_post_norm(ctx, post, norm, mul, sigmoid, scale, false, false, false,
        hc_norm_to_f32{ (float *) mul->data, (int64_t) (mul->nb[2] / sizeof(float)) });
}
