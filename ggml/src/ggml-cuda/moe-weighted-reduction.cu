#include "moe-weighted-reduction.cuh"
#include "f32-values.cuh"
#include "convert.cuh"
#include "ggml-impl.h"

#include <algorithm>
#include <vector>

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || first->type != GGML_TYPE_F32 || !ggml_is_contiguous(first)) {
        return false;
    }

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == GGML_TYPE_F32 && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != GGML_TYPE_F32 || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != GGML_TYPE_F32) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}

// ggml_can_fuse_subgraph() accepts at most this many nodes
static constexpr int MOE_MAX_FUSED_NODES = 31;

static const ggml_tensor * other_src(const ggml_tensor * node, const ggml_tensor * src) {
    return node->src[0] == src ? node->src[1] : node->src[1] == src ? node->src[0] : nullptr;
}

static bool is_f32_like(const ggml_tensor * t, const ggml_tensor * shape) {
    return t != nullptr && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_are_same_shape(t, shape);
}

static bool is_token_gate(const ggml_tensor * t, const ggml_tensor * sum) {
    return t != nullptr && t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_SIGMOID && t->type == GGML_TYPE_F32 &&
        t->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(t->src[0]) && t->ne[0] == 1 && ggml_nelements(t) == ggml_nrows(sum);
}

// the shared expert that the ADD at node i_add adds to the sum; its nodes have to be the ones directly before the ADD
static bool describe_shared_expert(const ggml_cgraph * cgraph, const int i_add, const ggml_tensor * sum, ggml_cuda_moe_shared_expert & shared) {
    ggml_tensor * add = cgraph->nodes[i_add];
    const ggml_tensor * out = other_src(add, sum);
    if (add->op != GGML_OP_ADD || !is_f32_like(add, sum) || !is_f32_like(out, sum) || out == sum) {
        return false;
    }
    shared = { out, nullptr, add, 1 };
    if (i_add < 2 || out != cgraph->nodes[i_add - 1] || out->op != GGML_OP_MUL) {
        return true;
    }
    const ggml_tensor * gate  = cgraph->nodes[i_add - 2];
    const ggml_tensor * gated = other_src(out, gate);
    if (is_token_gate(gate, sum) && is_f32_like(gated, sum)) {
        shared = { gated, gate->src[0], add, 3 };
    }
    return true;
}

static bool can_fuse_shared_expert(const ggml_cgraph * cgraph, const int node_idx, const int node_count) {
    std::vector<ggml_op> ops(node_count);
    for (int i = 0; i < node_count; ++i) {
        ops[i] = cgraph->nodes[node_idx + i]->op;
    }
    const int i_dst = node_idx + node_count - 1;
    return node_count <= MOE_MAX_FUSED_NODES && ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &i_dst, 1);
}

bool ggml_cuda_match_moe_shared_expert(const ggml_cgraph * cgraph, const int node_idx, const ggml_cuda_moe_weighted_reduction_match & sum,
                                       ggml_cuda_moe_shared_expert & shared) {
    const int first = node_idx + sum.node_count;
    for (const int count : { 1, 3 }) {
        ggml_cuda_moe_shared_expert found;
        if (first + count <= cgraph->n_nodes && describe_shared_expert(cgraph, first + count - 1, sum.dst, found) && found.node_count == count &&
            can_fuse_shared_expert(cgraph, node_idx, sum.node_count + count)) {
            shared = found;
            return true;
        }
    }
    return false;
}

// the only node that reads the sum, -1 if there are others or the sum is an output of the graph
static int find_only_reader(const ggml_cgraph * cgraph, const int i_sum) {
    const ggml_tensor * sum = cgraph->nodes[i_sum];
    if ((sum->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ggml_node_get_use_count(cgraph, i_sum) != 1) {
        return -1;
    }
    for (int i = i_sum + 1; i < cgraph->n_nodes; ++i) {
        if (other_src(cgraph->nodes[i], sum) != nullptr) {
            return i;
        }
    }
    return -1;
}

void ggml_cuda_move_moe_sums_to_shared_expert(ggml_cgraph * cgraph) {
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_moe_weighted_reduction_match sum;
        // the MUL by the scales of the experts stays behind the matmul, which one kernel computes with it
        if (!ggml_cuda_match_moe_weighted_reduction(cgraph, i, sum) || sum.expert_scale != nullptr) {
            continue;
        }
        const int stop  = i + sum.node_count;
        const int i_add = find_only_reader(cgraph, stop - 1);
        ggml_cuda_moe_shared_expert shared;
        if (i_add >= 0 && describe_shared_expert(cgraph, i_add, sum.dst, shared) && sum.node_count + shared.node_count <= MOE_MAX_FUSED_NODES) {
            std::rotate(cgraph->nodes + i, cgraph->nodes + stop, cgraph->nodes + i_add + 1 - shared.node_count);
            i = i_add;
        } else {
            i = stop - 1;
        }
    }
}

// shared, shared_gate: optional, see ggml_cuda_moe_shared_expert
template <typename T>
static __global__ void moe_weighted_reduction(const T * __restrict__     experts,
                                              const float * __restrict__ expert_scale,
                                              const float * __restrict__ weights,
                                              const ggml_cuda_f32_values shared,
                                              const float * __restrict__ shared_gate,
                                              const ggml_cuda_f32_values dst,
                                              const int64_t              n_embd,
                                              const int                  n_expert_used,
                                              const int                  blocks_per_token) {
    // neighboring blocks read the same token, whose values are next to each other in memory
    const int64_t token = blockIdx.x / blocks_per_token;
    const int64_t col   = (int64_t) (blockIdx.x % blocks_per_token) * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    float          sum         = (ggml_cuda_cast<float>(experts[first_row * n_embd + col]) * first_scale) * weights[first_row];

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float   scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        sum += (ggml_cuda_cast<float>(experts[row * n_embd + col]) * scale) * weights[row];
    }
    if (shared_gate != nullptr) {
        sum += shared.load(token * n_embd + col) * (1.0f / (1.0f + expf(-shared_gate[token])));
    } else if (shared.data != nullptr) {
        sum += shared.load(token * n_embd + col);
    }
    dst.store(token * n_embd + col, sum);
}

static const float * f32_data(const ggml_tensor * t) {
    GGML_ASSERT(t == nullptr || (t->type == GGML_TYPE_F32 && ggml_is_contiguous(t)));
    return t != nullptr ? (const float *) t->data : nullptr;
}

static ggml_cuda_f32_values values_of(const ggml_tensor * t, const bool bf16) {
    return { const_cast<float *>(f32_data(t)), bf16 };
}

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx, const ggml_cuda_moe_weighted_reduction_match & sum,
                                         const ggml_cuda_moe_shared_expert * shared) {
    const ggml_tensor * experts = sum.experts;
    const ggml_tensor * dst     = shared != nullptr ? shared->dst : sum.dst;
    GGML_ASSERT(experts->type == GGML_TYPE_F32 && ggml_is_contiguous(experts));

    constexpr int threads          = 256;
    const int64_t n_embd           = experts->ne[0];
    const int     n_expert_used    = (int) experts->ne[1];
    const int64_t n_tokens         = experts->ne[2] * experts->ne[3];
    const int     blocks_per_token = (n_embd + threads - 1) / threads;

    const ggml_cuda_f32_values shared_out = shared != nullptr ? values_of(shared->out, ctx.bf16_results.read(shared->out)) : ggml_cuda_f32_values{};
    const ggml_cuda_f32_values result     = values_of(dst, ctx.bf16_results.write(dst));
    ctx.bf16_count += result.bf16;

    const auto launch = [&](const auto * experts_data) {
        moe_weighted_reduction<<<n_tokens * blocks_per_token, threads, 0, ctx.stream()>>>(
            experts_data, f32_data(sum.expert_scale), f32_data(sum.weights), shared_out,
            f32_data(shared != nullptr ? shared->gate : nullptr), result, n_embd, n_expert_used, blocks_per_token);
    };
    if (ctx.bf16_results.read(experts)) {
        launch((const nv_bfloat16 *) experts->data);
    } else {
        launch((const float *) experts->data);
    }
    CUDA_CHECK(cudaGetLastError());
}
