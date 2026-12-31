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

    __device__ __forceinline__ float load(const int64_t i) const {
        return bf16 ? ggml_cuda_cast<float>(((const nv_bfloat16 *) data)[i]) : ((const float *) data)[i];
    }

    __device__ __forceinline__ void store(const int64_t i, const float value) const {
        if (bf16) {
            ((nv_bfloat16 *) data)[i] = ggml_cuda_cast<nv_bfloat16>(value);
        } else {
            ((float *) data)[i] = value;
        }
    }

    // the values 4*i to 4*i + 3
    __device__ __forceinline__ float4 load4(const int64_t i) const {
        if (!bf16) {
            return ((const float4 *) data)[i];
        }
        const bf16x4 b = ((const bf16x4 *) data)[i];
        return make_float4(ggml_cuda_cast<float>(b.v[0]), ggml_cuda_cast<float>(b.v[1]), ggml_cuda_cast<float>(b.v[2]), ggml_cuda_cast<float>(b.v[3]));
    }

    __device__ __forceinline__ void store4(const int64_t i, const float4 value) const {
        if (bf16) {
            ((bf16x4 *) data)[i] = { ggml_cuda_cast<nv_bfloat16>(value.x), ggml_cuda_cast<nv_bfloat16>(value.y),
                                     ggml_cuda_cast<nv_bfloat16>(value.z), ggml_cuda_cast<nv_bfloat16>(value.w) };
        } else {
            ((float4 *) data)[i] = value;
        }
    }

private:
    struct alignas(8) bf16x4 {
        nv_bfloat16 v[4];
    };
};

// the values of the F32 tensor t, bf16: the tensor that t is or views is stored in BF16
static inline ggml_cuda_f32_values ggml_cuda_f32_values_of(const ggml_tensor * t, const bool bf16) {
    const ggml_tensor * root = t->view_src != nullptr ? t->view_src : t;
    return ggml_cuda_f32_values{ root->data, bf16 } + ((const char *) t->data - (const char *) root->data) / (int64_t) sizeof(float);
}
