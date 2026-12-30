#pragma once

#include "common.cuh"

#include <vector>

// Consecutive nodes that compute each token on its own, e.g. in the hyper-connections of Qwen4. A slice of tokens at a
// time goes through all of them, so that each node reads the result of the one before from the L2 cache.
struct ggml_cuda_token_chain {
    int     first    = 0;
    int     last     = 0;
    int64_t n_tokens = 0;
    int64_t slice    = 0; // tokens per slice

    std::vector<const ggml_tensor *> temporary; // read only inside the chain: all slices share the memory of the first

    bool is_temporary(const ggml_tensor * t) const;
};

// the chain that starts at node first, if running it in slices pays on this device
bool ggml_cuda_match_token_chain(const ggml_cgraph * cgraph, int first, ggml_cuda_token_chain & chain);

// whether the slices can run one after the other in the memory that the nodes were given
bool ggml_cuda_token_chain_memory_ok(const ggml_cgraph * cgraph, const ggml_cuda_token_chain & chain);

using ggml_cuda_compute_node_t = bool (*)(ggml_backend_cuda_context & ctx, ggml_tensor * node);

bool ggml_cuda_run_token_chain(
        ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const ggml_cuda_token_chain & chain, ggml_cuda_compute_node_t compute);
