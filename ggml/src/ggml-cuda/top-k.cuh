#include "common.cuh"

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// TOP_K of the rows of two tensors side by side, without the CONCAT. Writes dst after it has read both tensors.
bool ggml_cuda_top_k_concat_supported(const ggml_tensor * concat, const ggml_tensor * dst);
void ggml_cuda_op_top_k_concat(ggml_backend_cuda_context & ctx, const ggml_tensor * concat, ggml_tensor * dst);
