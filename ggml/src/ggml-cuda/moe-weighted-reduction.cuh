#pragma once

#include "common.cuh"

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

// matches the router weights of a MoE applied to the expert outputs and the sum over the experts, from the first MUL at node_idx
// The nodes behind the weighted sum that add the shared expert to it: ADD, or SIGMOID -> MUL -> ADD with a gate per token.
struct ggml_cuda_moe_shared_expert {
    const ggml_tensor * out        = nullptr; // output of the shared expert, nullptr: no match
    const ggml_tensor * gate       = nullptr; // [1, n_tokens] before the SIGMOID, nullptr: no gate
    ggml_tensor *       dst        = nullptr; // result of the ADD
    int                 node_count = 0;
};

bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match);

// matches the nodes that add the shared expert, directly behind the weighted sum that starts at node_idx
bool ggml_cuda_match_moe_shared_expert(
        const ggml_cgraph * cgraph,
        int node_idx,
        const ggml_cuda_moe_weighted_reduction_match & sum,
        ggml_cuda_moe_shared_expert & shared);

// moves each weighted sum behind the nodes that compute the shared expert, so that one kernel can add both
void ggml_cuda_move_moe_sums_to_shared_expert(ggml_cgraph * cgraph);

// shared: also adds the shared expert, the result is shared->dst
void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_cuda_moe_weighted_reduction_match & sum,
                                         const ggml_cuda_moe_shared_expert * shared = nullptr);
