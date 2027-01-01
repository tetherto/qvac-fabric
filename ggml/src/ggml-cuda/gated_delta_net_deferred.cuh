#pragma once

#include "common.cuh"
#include "gdn-rec-idx.cuh"

// GGML_OP_GATED_DELTA_NET_DEFERRED; base_out != nullptr writes the new base state there (the recurrent cache,
// see ggml_cuda_try_gdn_deferred_cache_fusion) instead of the dst tail. per-seq stride is always D = S_v*S_v*H
void ggml_cuda_op_gated_delta_net_deferred(ggml_backend_cuda_context & ctx, ggml_tensor * dst, float * base_out);

// GGML_OP_GDN_CONV_DEFERRED
void ggml_cuda_op_gdn_conv_deferred(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// the tensor that holds q, k and v of the GATED_DELTA_NET_DEFERRED dst if its kernels can also read them in BF16, else null
const ggml_tensor * ggml_cuda_gdn_deferred_bf16_input(const ggml_tensor * dst, int device);

// the size in F32 of the outputs at the start of dst if the kernels can also write them in BF16, else 0
size_t ggml_cuda_gdn_deferred_bf16_output_nbytes(const ggml_tensor * dst, int device);
