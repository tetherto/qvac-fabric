#pragma once

#include "mmq.cuh"

// 4 values of a thread in the Q8_1 format of MMQ. The 32 or 64 values that share a scale are held by neighbouring threads.
struct mmq_q8_1_values {
    char4 q;
    float d;
    float sum;
};

template <mmq_q8_1_ds_layout ds_layout>
static __device__ __forceinline__ mmq_q8_1_values mmq_q8_1_quantize(const float4 xi) {
    constexpr int vals_per_scale = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 64 : 32;
    constexpr int vals_per_sum   = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 16 : 32;

    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));

    // Exchange max. abs. value between vals_per_scale/4 threads.
#pragma unroll
    for (int offset = vals_per_scale/8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, offset, WARP_SIZE));
    }

    mmq_q8_1_values v;
    const float d_inv = 127.0f / amax;
    v.q.x = roundf(xi.x*d_inv);
    v.q.y = roundf(xi.y*d_inv);
    v.q.z = roundf(xi.z*d_inv);
    v.q.w = roundf(xi.w*d_inv);
    v.d   = 1.0f / d_inv;
    v.sum = 0.0f;
    if (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        int sum_q = int(v.q.x) + int(v.q.y) + int(v.q.z) + int(v.q.w);

        // Calculate sums across vals_per_sum/4 threads.
#pragma unroll
        for (int offset = vals_per_sum/8; offset > 0; offset >>= 1) {
            sum_q += ggml_cuda_shfl_xor(sum_q, offset, WARP_SIZE);
        }

        v.sum = v.d * float(sum_q);
    }
    return v;
}

// iqs: index of the first of the 4 values in block y
template <mmq_q8_1_ds_layout ds_layout>
static __device__ __forceinline__ void mmq_q8_1_store(block_q8_1_mmq & y, const int64_t iqs, const mmq_q8_1_values & v) {
    // Write back 4 int8 values as a single 32 bit value for better memory bandwidth:
    char4 * yqs4 = (char4 *) y.qs;
    yqs4[iqs/4] = v.q;

    if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
        if (iqs % 16 == 0 && iqs < 96) {
            y.d2s6[2 + iqs/16] = v.sum;
            if (iqs % 64 == 0) {
                y.d2s6[iqs/64] = v.d;
            }
        }
    } else if (iqs % 32 == 0) {
        if (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
            y.ds4[iqs/32] = make_half2(v.d, v.sum);
        } else {
            y.d4[iqs/32]  = v.d;
        }
    }
}
