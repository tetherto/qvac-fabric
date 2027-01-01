#pragma once

#include "common.cuh"

// The arg-max of a wide quantized output head whose logits nobody else reads: MUL_MAT -> ARGMAX.
// A 2-bit copy of the rows rules out almost all of them, the arithmetic of the mat-vec scores the rest.

// whether this build has the kernels and the device can run them
bool ggml_cuda_head_screen_available(int device);

// GGML_CUDA_HEAD_SCREEN=0 turns the screening off
bool ggml_cuda_head_screen_enabled();

// whether the head, or the rows of it that a view holds, has a shape and a type that can be screened
bool ggml_cuda_head_screen_shape_supported(const ggml_tensor * head);

// device bytes of the copy for this head
size_t ggml_cuda_head_screen_nbytes(const ggml_tensor * head);

// device bytes of the copy that ctx holds
size_t ggml_cuda_head_screen_nbytes_held(const ggml_backend_cuda_context & ctx);

// whether the product can be replaced by estimates of its scores (GGML_HINT_DRAFT_SHORTLIST)
bool ggml_cuda_head_estimate_supported(const ggml_tensor * logits);

bool ggml_cuda_head_screen_supported(const ggml_tensor * logits, const ggml_tensor * argmax);

// gives ctx a copy of the head, false without the memory for it; n_writes counts the writes to the head's buffer
bool ggml_cuda_head_screen_prepare(ggml_backend_cuda_context & ctx, const ggml_tensor * head, const ggml_cuda_write_counter & n_writes);

// whether the head's buffer was written since ctx got its copy
bool ggml_cuda_head_screen_is_stale(const ggml_backend_cuda_context & ctx);

void ggml_cuda_op_head_estimate(ggml_backend_cuda_context & ctx, ggml_tensor * logits);

// the estimates overwrite logits
void ggml_cuda_op_head_screen(ggml_backend_cuda_context & ctx, ggml_tensor * logits, ggml_tensor * argmax);
