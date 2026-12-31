#pragma once

#include "common.cuh"

// Generic elementwise fusion: groups of pointwise, row-norm, concat and ssm_conv nodes are
// compiled at runtime with NVRTC into one kernel each. Build with GGML_CUDA_NVRTC_FUSION,
// disable at runtime with GGML_CUDA_NVRTC_FUSION=0.
// Compiled kernels are cached in GGML_CUDA_NVRTC_CACHE_DIR (0 disables the cache), else in
// %LOCALAPPDATA%\ggml-nvrtc on Windows, $XDG_CACHE_HOME/ggml-nvrtc, or ~/.cache/ggml-nvrtc.

struct ggml_cuda_nvrtc_plan;

#include <vector>

// the quantized copy of src1 that a group of matmuls reads: a generated kernel that computes src1 can also write it.
// FP8 with a static input scale, or the Q8_1 copy of MMQ
struct ggml_cuda_nvrtc_quant_sink {
    const ggml_tensor *              src1        = nullptr;
    uint8_t *                        values      = nullptr; // FP8: row-major like src1, Q8_1: blocks of block_q8_1_mmq
    float *                          scale       = nullptr; // FP8: receives input_scale
    float                            input_scale = 0.0f;
    int                              q8_1_layout = -1;      // >= 0: Q8_1 with this mmq_q8_1_ds_layout
    int                              min_anchor  = 0;       // first node at which the workspace is free
    std::vector<const ggml_tensor *> matmuls;               // nodes that read the copy
    int                              group       = -1;

    // set by the plan
    bool fulfilled    = false;
    bool src1_written = true;
};

// an F32 input that may be stored in BF16, see ggml_cuda_bf16_results
struct ggml_cuda_nvrtc_bf16_input {
    const ggml_tensor * x;      // as the node reads it
    int                 reader; // the only node that reads it

    // set by the plan: a generated kernel reads x and asks how it is stored
    bool accepted = false;
};

#ifdef GGML_CUDA_NVRTC_FUSION

// whether a generated kernel can write the Q8_1 copy of src1 in this layout
bool ggml_cuda_nvrtc_q8_1_sink_supported(const ggml_tensor * src1, int q8_1_layout);

bool ggml_cuda_nvrtc_fusion_enabled();

// GGML_CUDA_NVRTC_VERIFY=1: the generated kernels run next to the normal path instead of replacing it
bool ggml_cuda_nvrtc_fusion_verify();

// graph_optimize: keep the inputs of each fused group alive until the group runs
void ggml_cuda_nvrtc_fusion_add_alloc_deps(
        const ggml_cgraph * cgraph, void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *), void * user_data);

void ggml_cuda_nvrtc_fusion_add_alloc_deps_cached(
        const ggml_cgraph * cgraph, void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *), void * user_data);

void ggml_cuda_nvrtc_fusion_alloc_deps_cache_stats(uint64_t * hits, uint64_t * misses, uint64_t * capacity);

// build the plan for one evaluation of cgraph (before CUDA graph capture), nullptr if nothing fuses
ggml_cuda_nvrtc_plan * ggml_cuda_nvrtc_fusion_plan(
        ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, std::vector<ggml_cuda_nvrtc_quant_sink> * sinks,
        std::vector<ggml_cuda_nvrtc_bf16_input> * bf16_inputs);
void ggml_cuda_nvrtc_fusion_free(ggml_cuda_nvrtc_plan * plan);

// true if node i is handled by the plan: its group was launched here or it is computed by a group
bool ggml_cuda_nvrtc_fusion_run(ggml_cuda_nvrtc_plan * plan, ggml_backend_cuda_context & ctx, int i);

// GGML_CUDA_NVRTC_VERIFY=1: compare the groups that end at or before last_done against the normal path
void ggml_cuda_nvrtc_fusion_after(ggml_cuda_nvrtc_plan * plan, ggml_backend_cuda_context & ctx, int last_done);

// index of the first node after i that the plan handles (cgraph->n_nodes if none)
int ggml_cuda_nvrtc_fusion_next_claimed(const ggml_cuda_nvrtc_plan * plan, int i);

#endif // GGML_CUDA_NVRTC_FUSION
