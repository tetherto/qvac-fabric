#pragma once
#include "common.cuh"

#define CUDA_CONV2D_DW_BLOCK_SIZE 256
void ggml_cuda_op_conv2d_dw(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// IM2COL + RESHAPE + MUL_MAT that form a depthwise 1D convolution, computed without the columns
void ggml_cuda_op_im2col_conv_1d_dw(ggml_backend_cuda_context & ctx, const ggml_tensor * im2col, ggml_tensor * mul_mat);
