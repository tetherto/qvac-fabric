#include "common.cuh"

void ggml_cuda_op_top_k_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_top_k_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Writes a grouped list of cells and its F16 mask in one pass. Each list ends after a whole number of steps of length_step cells,
// lengths gets that number of cells per list. Of the padding behind it only the last step of list and mask is written.
void ggml_cuda_op_top_k_rows_with_mask(ggml_backend_cuda_context & ctx, ggml_tensor * list, ggml_tensor * mask, int32_t * lengths, int length_step);
