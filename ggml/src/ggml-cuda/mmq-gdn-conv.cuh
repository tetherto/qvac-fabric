#pragma once

#include "mmq.cuh"

// The input projection of a gated delta net and the GDN_CONV_DEFERRED that reads its first rows, in one kernel, so that
// these rows never go through memory. Returns the node of the conv if nothing else reads them, or -1.
int ggml_cuda_match_mm_gdn_conv(const ggml_cgraph * cgraph, int i_mm, int device);

// shared_src1: the Q8_1 copy of src1 that other matmuls use too, or nullptr
void ggml_cuda_op_mm_gdn_conv(ggml_backend_cuda_context & ctx, ggml_tensor * mm, ggml_tensor * conv, const ggml_cuda_mmq_shared_src1 * shared_src1);
