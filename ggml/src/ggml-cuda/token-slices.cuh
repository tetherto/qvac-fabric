#pragma once

#include "common.cuh"
#include "dsv4-hc.cuh"

#include <vector>

// Consecutive nodes that compute each token on its own, e.g. in the hyper-connections of Qwen4. A slice of tokens at a
// time goes through all of them, so that each node reads the result of the one before from the L2 cache.
struct ggml_cuda_token_chain {
    int     first    = 0;
    int     last     = 0;
    int64_t n_tokens = 0;
    int64_t slice    = 0; // tokens per slice, all of them if only a kernel for the whole chain pays

    std::vector<const ggml_tensor *> temporary; // read only inside the chain: all slices share the memory of the first

    bool is_temporary(const ggml_tensor * t) const;
};

// the chain that starts at node first, if running it in slices or with the kernel of a mixer pays on this device
bool ggml_cuda_match_token_chain(const ggml_cgraph * cgraph, int first, ggml_cuda_token_chain & chain);

// whether the slices can run one after the other in the memory that the nodes were given
bool ggml_cuda_token_chain_memory_ok(const ggml_cgraph * cgraph, const ggml_cuda_token_chain & chain);

// HC_POST -> RMS_NORM -> MUL by gamma whose result only matmuls and one gated HC_PRE read, so that it need not be stored
struct ggml_cuda_hc_norm_match {
    int post = -1; // nodes of the graph
    int norm = -1;
    int mul  = -1;
    int pre  = -1;

    std::vector<const ggml_tensor *> matmuls;
};

// the match in a chain that starts with the HC_POST
bool ggml_cuda_match_hc_norm(const ggml_cgraph * cgraph, const ggml_cuda_token_chain & chain, ggml_cuda_hc_norm_match & match);

// whether the result of the HC_POST is still in memory when the HC_PRE reads it
bool ggml_cuda_hc_norm_memory_ok(const ggml_cgraph * cgraph, const ggml_cuda_hc_norm_match & match);

// whether the chain is only the matmul up and the gated HC_PRE pre that reads its result
bool ggml_cuda_match_hc_up_pre(const ggml_cgraph * cgraph, const ggml_cuda_token_chain & chain, int & up, int & pre);

// whether nothing but these matmuls reads the values of node i, all as src1
bool ggml_cuda_only_matmuls_read(const ggml_cgraph * cgraph, int i, const std::vector<ggml_tensor *> & matmuls);

// [SIGMOID -> SCALE ->] HC_POST -> RMS_NORM -> MUL by gamma, which one kernel computes and stores
struct ggml_cuda_hc_post_norm_match {
    int post    = -1; // nodes of the graph
    int norm    = -1;
    int mul     = -1;
    int sigmoid = -1; // of the weights, -1 if the HC_POST is the first node
    int scale   = -1;
};

// the match that starts at node first, if the HC_POST starts no chain
bool ggml_cuda_match_hc_post_norm(const ggml_cgraph * cgraph, int first, ggml_cuda_hc_post_norm_match & match);

// the match that is a whole chain, which is not worth cutting into slices
bool ggml_cuda_match_hc_post_norm(const ggml_cgraph * cgraph, const ggml_cuda_token_chain & chain, ggml_cuda_hc_post_norm_match & match);

using ggml_cuda_compute_node_t = bool (*)(ggml_backend_cuda_context & ctx, ggml_tensor * node);

// hc_norm: the normalized streams that an HC_PRE in the chain reads, if they are not in memory
bool ggml_cuda_run_token_chain(
        ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const ggml_cuda_token_chain & chain,
        const ggml_cuda_hc_norm * hc_norm, ggml_cuda_compute_node_t compute);
