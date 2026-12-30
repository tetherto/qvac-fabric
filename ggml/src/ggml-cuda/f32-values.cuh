#pragma once

#include "common.cuh"
#include "convert.cuh"

// Values of an F32 tensor. They are stored in BF16 if only kernels that ask for the storage read them.
struct ggml_cuda_f32_values {
    void * data;
    bool   bf16;

    __host__ __device__ ggml_cuda_f32_values operator+(const int64_t offset) const {
        return { (char *) data + offset*(int64_t) (bf16 ? sizeof(nv_bfloat16) : sizeof(float)), bf16 };
    }

    __device__ __forceinline__ void store(const int64_t i, const float value) const {
        if (bf16) {
            ((nv_bfloat16 *) data)[i] = ggml_cuda_cast<nv_bfloat16>(value);
        } else {
            ((float *) data)[i] = value;
        }
    }
};
