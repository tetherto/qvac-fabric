#pragma once

// Depthwise causal 1D conv lowered through im2col, run as one pass over the padded input:
//   IM2COL(x [ncs, 1, channels*seqs]) -> RESHAPE -> MUL_MAT(w [nc, 1, channels]) -> PERMUTE -> CONT [channels, tokens, 1, seqs]
// with an optional RESHAPE -> SILU behind it. Included after the Vulkan graph and buffer overlap helpers.
static constexpr int dw_conv_nodes = 5;
static constexpr int dw_conv_silu_nodes = 7;

static bool ggml_vk_dw_conv_im2col_ok(const ggml_tensor * im) {
    const auto * x = im->src[1];
    const int32_t * p = reinterpret_cast<const int32_t *>(im->op_params);
    const int32_t s0 = p[0], p0 = p[2], d0 = p[4], is_2d = p[6];
    return !is_2d && s0 == 1 && p0 == 0 && d0 >= 1 && im->ne[0] > 1 && im->ne[1] == x->ne[0] - (im->ne[0] - 1) * d0 &&
           im->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && x->ne[1] == 1 && x->ne[3] == 1 && ggml_is_contiguous(x);
}

static bool ggml_vk_dw_conv_product_ok(const ggml_tensor * im, const ggml_tensor * mm, const ggml_tensor * perm) {
    const auto * w = mm->src[0], * cols = mm->src[1];
    return w->type == GGML_TYPE_F32 && ggml_is_contiguous(w) && w->ne[0] == im->ne[0] && w->ne[1] == 1 && w->ne[3] == 1 &&
           cols->ne[0] == im->ne[0] && cols->ne[1] == im->ne[1] && cols->ne[2] == w->ne[2] &&
           cols->ne[2] * cols->ne[3] == im->ne[2] &&
           perm->src[0] == mm && perm->ne[0] == mm->ne[2] && perm->ne[1] == mm->ne[1] && perm->ne[2] == 1 &&
           perm->ne[3] == mm->ne[3] && perm->nb[0] == mm->nb[2] && perm->nb[1] == mm->nb[1] && perm->nb[3] == mm->nb[3];
}

// The user of t in (i, end), if it is the next link of the chain
static int ggml_vk_dw_conv_link(const ggml_cgraph * g, const ggml_tensor * t, ggml_op op, int slot, int i, int end) {
    for (int j = i + 1; j < end; ++j) {
        if (g->nodes[j]->op == op && g->nodes[j]->src[slot] == t) {
            return j;
        }
    }
    return -1;
}

struct vk_dw_conv_match {
    int idx[dw_conv_silu_nodes] = {};
    int count = 0; // 0: no match
};

static constexpr ggml_op dw_conv_ops[dw_conv_silu_nodes] = { GGML_OP_IM2COL, GGML_OP_RESHAPE, GGML_OP_MUL_MAT,
    GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_RESHAPE, GGML_OP_UNARY };

static int ggml_vk_dw_conv_chain(const ggml_cgraph * g, int i, int end, int * idx) {
    idx[0] = i;
    for (int k = 1; k < dw_conv_silu_nodes; ++k) {
        const int slot = dw_conv_ops[k] == GGML_OP_MUL_MAT ? 1 : 0;
        idx[k] = ggml_vk_dw_conv_link(g, g->nodes[idx[k - 1]], dw_conv_ops[k], slot, idx[k - 1], end);
        if (idx[k] < 0) {
            return k;
        }
    }
    return dw_conv_silu_nodes;
}

// Structural only: the same match for every token count
static vk_dw_conv_match ggml_vk_match_dw_conv(const ggml_cgraph * g, int i) {
    constexpr int reach = 48;
    vk_dw_conv_match m;
    if (g->nodes[i]->op != GGML_OP_IM2COL || !ggml_vk_dw_conv_im2col_ok(g->nodes[i])) {
        return m;
    }
    const int found = ggml_vk_dw_conv_chain(g, i, std::min(g->n_nodes, i + reach), m.idx);
    if (found < dw_conv_nodes || !ggml_vk_dw_conv_product_ok(g->nodes[i], g->nodes[m.idx[2]], g->nodes[m.idx[3]])) {
        return m;
    }
    const bool silu = found == dw_conv_silu_nodes && ggml_get_unary_op(g->nodes[m.idx[6]]) == GGML_UNARY_OP_SILU;
    for (const int count : { silu ? dw_conv_silu_nodes : dw_conv_nodes, dw_conv_nodes }) {
        if (ggml_can_fuse_subgraph_ext(g, m.idx, count, dw_conv_ops, &m.idx[count - 1], 1)) {
            m.count = count;
            break;
        }
    }
    return m;
}

// Put the chain in consecutive nodes, behind the nodes it crosses, and keep its inputs allocated until its last node.
template<class IsSrcOf>
static void ggml_vk_order_dw_conv(ggml_cgraph * g, const ggml_backend_graph_optimize_params * params, IsSrcOf is_src_of) {
    for (int i = 0; i < g->n_nodes; ++i) {
        const auto m = ggml_vk_match_dw_conv(g, i);
        if (!m.count) {
            continue;
        }
        std::set<const ggml_tensor *> chain;
        for (int k = 0; k < m.count; ++k) {
            chain.insert(g->nodes[m.idx[k]]);
        }
        const int last = m.idx[m.count - 1];
        const auto in_chain = [&](const ggml_tensor * t) { return chain.count(t) != 0; };
        const bool tied = std::any_of(g->nodes + i, g->nodes + last, [&](const ggml_tensor * t) {
            return !in_chain(t) && std::any_of(chain.begin(), chain.end(), [&](const ggml_tensor * c) { return is_src_of(t, c); });
        });
        if (tied) {
            continue;
        }
        ggml_tensor * x = g->nodes[i]->src[1], * w = g->nodes[m.idx[2]]->src[0], * out = g->nodes[last];
        std::stable_partition(g->nodes + i, g->nodes + last, [&](const ggml_tensor * t) { return !in_chain(t); });
        if (params && params->add_alloc_dep) {
            for (auto * t : { x, w }) {
                params->add_alloc_dep(params->user_data, t->view_src ? t->view_src : t, out);
            }
        }
        i = last;
    }
}

// The number of nodes from i that one pass runs, 0 if it cannot
static int ggml_vk_dw_conv_span(const ggml_backend_vk_context * ctx, const ggml_cgraph * g, int i) {
    if (g->nodes[i]->op != GGML_OP_IM2COL || !ggml_vk_glue_fusions_enabled(ctx->device) ||
        !ggml_vk_route_switch_on("GGML_VK_FUSE_DW_CONV")) {
        return 0;
    }
    const auto m = ggml_vk_match_dw_conv(g, i);
    if (!m.count || m.idx[m.count - 1] != i + m.count - 1) {
        return 0;
    }
    const auto * x = g->nodes[i]->src[1], * w = g->nodes[i + 2]->src[0], * out = g->nodes[i + m.count - 1];
    const auto & lim = ctx->device->properties.limits;
    for (const auto * t : { x, w, out }) {
        if (!ggml_vk_glue_buffer_ok(t->buffer || !t->view_src ? t : t->view_src) || get_misalign_bytes(ctx, t) != 0 ||
            ggml_nbytes(t) > lim.maxStorageBufferRange) {
            return 0;
        }
    }
    const auto * conv = g->nodes[i + dw_conv_nodes - 1];
    const auto & denoms = ctx->device->pipeline_dw_conv_f32->wg_denoms;
    if (CEIL_DIV(conv->ne[0], denoms[0]) > lim.maxComputeWorkGroupCount[0] ||
        CEIL_DIV(conv->ne[1], denoms[1]) > lim.maxComputeWorkGroupCount[1] || conv->ne[3] > lim.maxComputeWorkGroupCount[2] ||
        !ggml_is_contiguous(out) || ggml_vk_fusion_reads_overlap(ctx, out, { x, w })) {
        return 0;
    }
    return m.count;
}

static void ggml_vk_dw_conv(ggml_backend_vk_context * ctx, vk_context & subctx, const ggml_cgraph * g, int i) {
    const int count = ctx->num_additional_fused_ops + 1;
    const auto * x = g->nodes[i]->src[1], * w = g->nodes[i + 2]->src[0], * conv = g->nodes[i + dw_conv_nodes - 1];
    const auto * out = g->nodes[i + count - 1];
    const uint32_t channels = uint32_t(conv->ne[0]), tokens = uint32_t(conv->ne[1]), seqs = uint32_t(conv->ne[3]);
    const uint32_t row = uint32_t(x->nb[2]);
    const vk_op_ssm_conv_push_constants pc = {
        row, row * channels, uint32_t(w->nb[2]), uint32_t(conv->nb[0]), uint32_t(conv->nb[1]), uint32_t(conv->nb[3]),
        uint32_t(w->ne[0]), uint32_t(x->ne[0]), channels, tokens, seqs,
    };
    auto & pipeline = count == dw_conv_silu_nodes ? ctx->device->pipeline_dw_conv_silu_f32 : ctx->device->pipeline_dw_conv_f32;
    ggml_pipeline_request_descriptor_sets(ctx, pipeline, 1);
    const auto src = ggml_vk_tensor_subbuffer(ctx, x);
    ggml_vk_dispatch_pipeline(ctx, subctx, pipeline, { src, ggml_vk_tensor_subbuffer(ctx, w), src, ggml_vk_tensor_subbuffer(ctx, out) },
                              pc, { channels, tokens, seqs });
    ctx->dw_conv_count.fetch_add(1, std::memory_order_relaxed);
}
