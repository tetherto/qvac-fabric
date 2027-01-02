#pragma once

#include "common.cuh"
#include "ggml.h"

// A normalized stream gamma*rms_norm(x) that is not in memory: the readers compute it from x and the scale of the norm.
struct ggml_cuda_hc_norm {
    const ggml_tensor * x      = nullptr; // [n_embd, hc, n_tokens]
    const ggml_tensor * gamma  = nullptr; // [n_embd, hc]
    const float *       scales = nullptr; // [hc, n_tokens]
    bool                x_bf16 = false;   // how x is stored
};

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// norm: what to use in place of src[0], dst starts at its token first
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_hc_norm * norm = nullptr, int64_t first = 0);
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused SCALE -> SIGMOID -> SCALE chain feeding src[2]
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr);

// HC_POST -> RMS_NORM -> MUL by gamma in one kernel. It stores dst of the HC_POST, the Q8_1 copy of the normalized streams
// for MMQ with weights of type weight_type, and the scales of the norm, but not the normalized streams.
// x_bf16, residual_bf16, post_bf16: how the input of the HC_POST and the streams before and after it are stored
bool ggml_cuda_hc_post_norm_supported(const ggml_tensor * post, const ggml_tensor * norm, const ggml_tensor * mul);
void ggml_cuda_op_hc_post_norm(ggml_backend_cuda_context & ctx, ggml_tensor * post, const ggml_tensor * norm, const ggml_tensor * mul,
        ggml_type weight_type, void * q8_1, float * scales, bool x_bf16 = false, bool residual_bf16 = false, bool post_bf16 = false);

// The same with the normalized streams stored in mul. sigmoid, scale: null, or the nodes SIGMOID -> SCALE that compute the
// weights of the HC_POST, which the kernel then computes itself.
void ggml_cuda_op_hc_post_norm_f32(ggml_backend_cuda_context & ctx, ggml_tensor * post, const ggml_tensor * norm, const ggml_tensor * mul,
        const ggml_tensor * sigmoid, const ggml_tensor * scale);
