#pragma once

#include "common.cuh"
#include "f32-values.cuh"

#include <cstdint>

struct ggml_cuda_gdn_mma_args {
    ggml_cuda_f32_values q; // q, k and v have the same storage
    ggml_cuda_f32_values k;
    ggml_cuda_f32_values v;
    const float * g;
    const float * beta;
    const float * state;
    ggml_cuda_f32_values dst;
    float *       state_out;

    int64_t H;
    int64_t H_k;
    int64_t n_tokens;
    int64_t n_seqs;
    int64_t rq3;
    int64_t sq1;
    int64_t sq2;
    int64_t sq3;
    int64_t sv1;
    int64_t sv2;
    int64_t sv3;
    int64_t sb1;
    int64_t sb2;
    int64_t sb3;
    int64_t sd3; // floats from one seq to the next in dst
    float   scale;
    bool    eligible;

    // ragged: the tokens of seq s are [seq_begin[s], seq_end[s]) and sq3/sv3/sb3/sd3 are unused (else null)
    const int32_t * seq_begin;
    const int32_t * seq_end;
};

// whether ggml_cuda_gdn_mma_launch runs a block of this shape
bool ggml_cuda_gdn_mma_supported(int device, const ggml_cuda_gdn_mma_args & args);

// whether the kernel for a block of this shape can also read q, k and v and write dst in BF16
bool ggml_cuda_gdn_mma_supports_bf16(int device, const ggml_cuda_gdn_mma_args & args);

// state_out may be state, or nullptr if nothing reads the state after the last token
bool ggml_cuda_gdn_mma_launch(int device, const ggml_cuda_gdn_mma_args & args, cudaStream_t stream);
