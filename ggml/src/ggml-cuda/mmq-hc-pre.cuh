#pragma once

#include "dsv4-hc.cuh"

// The matmul by the up weights of a hyper-connection mixer and the gated HC_PRE that reads its result, in one kernel.
// norm: what the HC_PRE reads in place of its src[0], or nullptr
bool ggml_cuda_hc_up_pre_supported(const ggml_tensor * up, const ggml_tensor * pre, const ggml_cuda_hc_norm * norm);
// q8_1: where to write the Q8_1 copy of the result for MMQ with Q8_0 weights, or nullptr. only_q8_1: the result itself is not stored.
void ggml_cuda_op_hc_up_pre(ggml_backend_cuda_context & ctx, const ggml_tensor * up, ggml_tensor * pre, const ggml_cuda_hc_norm * norm,
        void * q8_1 = nullptr, bool only_q8_1 = false);
