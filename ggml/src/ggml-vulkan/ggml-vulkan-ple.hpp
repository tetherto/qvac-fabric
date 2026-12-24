#pragma once

// Qwen4's per-layer embedding block in two passes. PLE_GATE: norms, dot product and gate of the value rows.
// PLE_INJECT: dilated causal conv, SiLU and both adds. Included after the depthwise conv fusion.
static constexpr int ple_reach = 96; // nodes a block may span

static bool ggml_vk_ple_route_on(const ggml_backend_vk_context * ctx, const vk_pipeline & pipeline, const char * name) {
#ifdef GGML_VULKAN_CHECK_RESULTS
    GGML_UNUSED_VARS(ctx, pipeline, name);
    return false; // the per-node checks need every node's output
#else
    return pipeline && ggml_vk_glue_fusions_enabled(ctx->device) && ggml_vk_route_switch_on(name);
#endif
}

static bool ggml_vk_ple_gate_on(const ggml_backend_vk_context * ctx) {
    return ggml_vk_ple_route_on(ctx, ctx->device->pipeline_ple_gate, "GGML_VK_FUSE_PLE_GATE");
}

static bool ggml_vk_ple_inject_on(const ggml_backend_vk_context * ctx) {
    return ggml_vk_ple_route_on(ctx, ctx->device->pipeline_ple_inject, "GGML_VK_FUSE_PLE_INJECT");
}

// The nodes one pass replaces. Nothing outside the block may read them.
struct vk_ple_chain {
    const ggml_cgraph * graph;
    std::vector<const ggml_tensor *> nodes;

    bool take(const ggml_tensor * t, ggml_op op, int uses = 1) {
        if (!t || t->op != op || t->view_src || (t->flags & GGML_TENSOR_FLAG_OUTPUT) || !(t->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            !ggml_vk_is_f32_contiguous(t) || ggml_vk_use_count(graph, t) != uses) {
            return false;
        }
        nodes.push_back(t);
        return true;
    }

    bool take_unary(const ggml_tensor * t, ggml_unary_op op) {
        return take(t, GGML_OP_UNARY) && ggml_get_unary_op(t) == op;
    }

    bool has(const ggml_tensor * t) const { return std::find(nodes.begin(), nodes.end(), t) != nodes.end(); }
};

// t, or the tensor it is a reshape of
static const ggml_tensor * ggml_vk_ple_rows(const ggml_tensor * t) {
    return t->view_src && ggml_vk_conv_whole(t, t->view_src) ? t->view_src : t;
}

struct vk_ple_norm {
    const ggml_tensor * x = nullptr, * w = nullptr;
    float eps = 0.0f;
};

// mul = rms_norm(x) * w, with a weight per column and stream
static bool ggml_vk_match_ple_norm(vk_ple_chain & chain, const ggml_tensor * mul, vk_ple_norm & n) {
    const auto * rms = mul->src[0], * w = mul->src[1];
    if (mul->op != GGML_OP_MUL || mul->ne[0] != ple_gate_columns || mul->ne[3] != 1 || !chain.take(rms, GGML_OP_RMS_NORM) ||
        !ggml_vk_is_f32_contiguous(rms->src[0]) || !ggml_vk_is_f32_contiguous(w) || !ggml_is_matrix(w) ||
        w->ne[0] != mul->ne[0] || w->ne[1] != mul->ne[1]) {
        return false;
    }
    n = { ggml_vk_ple_rows(rms->src[0]), w, ggml_get_op_params_f32(rms, 0) };
    return true;
}

// gate = sigmoid(sign(s) * sqrt(clamp(|s|))) with s = scale(sum_rows(key * query))
static bool ggml_vk_match_ple_dot(vk_ple_chain & chain, const ggml_tensor * gate, vk_ple_gate_push_constants & pc,
                                  const ggml_tensor *& key, const ggml_tensor *& query) {
    if (!chain.take_unary(gate, GGML_UNARY_OP_SIGMOID) || !chain.take(gate->src[0], GGML_OP_MUL)) {
        return false;
    }
    const auto * sgn = gate->src[0]->src[0], * mag = gate->src[0]->src[1];
    if (!chain.take_unary(sgn, GGML_UNARY_OP_SGN) || !chain.take(mag, GGML_OP_SQRT) ||
        !chain.take(mag->src[0], GGML_OP_CLAMP) || !chain.take_unary(mag->src[0]->src[0], GGML_UNARY_OP_ABS)) {
        return false;
    }
    const auto * clamp = mag->src[0], * scale = sgn->src[0];
    if (clamp->src[0]->src[0] != scale || !chain.take(scale, GGML_OP_SCALE, 2) || !chain.take(scale->src[0], GGML_OP_SUM_ROWS) ||
        !chain.take(scale->src[0]->src[0], GGML_OP_MUL)) {
        return false;
    }
    const auto * dot = scale->src[0]->src[0];
    key = dot->src[0];
    query = dot->src[1];
    pc.dot_scale = ggml_get_op_params_f32(scale, 0);
    pc.dot_bias  = ggml_get_op_params_f32(scale, 1);
    pc.mag_min   = ggml_get_op_params_f32(clamp, 0);
    pc.mag_max   = ggml_get_op_params_f32(clamp, 1);
    return chain.take(key, GGML_OP_MUL) && chain.take(query, GGML_OP_MUL) && ggml_are_same_shape(key, query) &&
           gate->ne[0] == 1 && gate->ne[1] == dot->ne[1] && gate->ne[2] == dot->ne[2] && dot->ne[3] == 1;
}

// The position of the first replaced node, -1 if one is not in this graph
static int ggml_vk_ple_chain_start(const vk_ple_chain & chain, int end) {
    size_t left = chain.nodes.size();
    for (int i = end - 1; i >= std::max(0, end - ple_reach); --i) {
        if (chain.has(chain.graph->nodes[i]) && --left == 0) {
            return i;
        }
    }
    return -1;
}

// Structural only: the same match for every token count
static bool ggml_vk_match_ple_gate(vk_ple_chain & chain, int end, ggml_backend_vk_context::ple_gate_match & m) {
    ggml_tensor * out = chain.graph->nodes[end];
    vk_ple_norm key, query, norm;
    if (out->op != GGML_OP_MUL || out->view_src || !(out->flags & GGML_TENSOR_FLAG_COMPUTE) || !ggml_vk_is_f32_contiguous(out) ||
        !out->src[0] || out->src[0]->op != GGML_OP_RMS_NORM || !ggml_vk_match_ple_norm(chain, out, norm)) {
        return false;
    }
    const auto * gated = norm.x;
    if (gated->op != GGML_OP_MUL || gated->view_src || !(gated->flags & GGML_TENSOR_FLAG_COMPUTE) ||
        !ggml_vk_is_f32_contiguous(gated) || !ggml_are_same_shape(gated, out) || !chain.take(gated->src[0], GGML_OP_REPEAT)) {
        return false;
    }
    const auto * value = gated->src[0]->src[0], * k = out, * q = out;
    if (!ggml_vk_is_f32_contiguous(value) || value->ne[0] != out->ne[0] || value->ne[1] != 1 || value->ne[2] != out->ne[2] ||
        value->ne[3] != 1 || !ggml_are_same_shape(gated->src[0], gated) || !ggml_vk_match_ple_dot(chain, gated->src[1], m.pc, k, q) ||
        !ggml_are_same_shape(k, out) || !ggml_vk_match_ple_norm(chain, k, key) || !ggml_vk_match_ple_norm(chain, q, query)) {
        return false;
    }
    chain.nodes.push_back(gated);
    m.pc.key_eps   = key.eps;
    m.pc.query_eps = query.eps;
    m.pc.out_eps   = norm.eps;
    m.src   = { key.x, query.x, ggml_vk_ple_rows(value), key.w, query.w, norm.w };
    m.gated = const_cast<ggml_tensor *>(gated);
    m.out   = out;
    m.first = ggml_vk_ple_chain_start(chain, end);
    m.end   = end;
    return m.first >= 0;
}

// The concat's readers are the conv and views of its last columns; returns the first such column, -1 for another reader
static int64_t ggml_vk_ple_concat_tail_from(const ggml_cgraph * g, int concat, int end, const ggml_tensor * conv_input) {
    const auto * cc = g->nodes[concat];
    int open = ggml_vk_use_count(g, cc);
    int64_t from = cc->ne[0];
    for (int i = concat + 1; i < g->n_nodes && open > 0; ++i) {
        const auto * t = g->nodes[i];
        if (!ggml_vk_node_reads(t, cc)) {
            continue;
        }
        const bool direct = t->src[0] == cc;
        if (t == conv_input || (i < end && t->src[1] == conv_input)) {
            open -= direct;
        } else if (direct && ggml_vk_conv_tail_reader(t, cc, cc->src[0]->ne[0], from)) {
            --open;
        } else if (direct) {
            return -1;
        }
    }
    return open == 0 ? from : -1;
}

static bool ggml_vk_ple_concat_ok(const ggml_tensor * cc, int64_t channels, int64_t tokens, int64_t seqs) {
    const auto * state = cc->src[0], * tr = cc->src[1];
    const int64_t history = (ple_inject_taps - 1) * int64_t(ple_inject_dilation);
    return ggml_get_op_params_i32(cc, 0) == 0 && !(cc->flags & GGML_TENSOR_FLAG_OUTPUT) && cc->ne[0] == history + tokens &&
           cc->ne[1] == channels && cc->ne[2] == seqs && cc->ne[3] == 1 && ggml_vk_is_f32_contiguous(cc) &&
           ggml_vk_is_f32_contiguous(state) && state->ne[0] == history && state->ne[1] == channels && state->ne[2] == seqs &&
           tr->op == GGML_OP_TRANSPOSE && tr->view_src && tr->view_offs == 0 && ggml_vk_is_f32_contiguous(tr->view_src) &&
           ggml_nelements(tr) == ggml_nelements(tr->view_src) && tr->nb[1] == sizeof(float) &&
           tr->nb[0] == channels * sizeof(float) && tr->nb[2] == tr->nb[0] * tokens;
}

// Structural only: the same match for every token count
static bool ggml_vk_match_ple_inject(vk_ple_chain & chain, int i, ggml_backend_vk_context::ple_inject_match & m) {
    const auto * g = chain.graph;
    const auto conv = ggml_vk_match_dw_conv(g, i);
    if (conv.count != dw_conv_silu_nodes) {
        return false;
    }
    const auto * im = g->nodes[i], * x = im->src[1], * cc = x->view_src, * w = g->nodes[conv.idx[2]]->src[0];
    const int silu = conv.idx[dw_conv_silu_nodes - 1], reach = std::min(g->n_nodes, silu + ple_reach);
    const int shaped = ggml_vk_dw_conv_link(g, g->nodes[silu], GGML_OP_RESHAPE, 0, silu, reach);
    const int inner = shaped < 0 ? -1 : ggml_vk_dw_conv_link(g, g->nodes[shaped], GGML_OP_ADD, 1, shaped, reach);
    const int end = inner < 0 ? -1 : ggml_vk_dw_conv_link(g, g->nodes[inner], GGML_OP_ADD, 1, inner, reach);
    if (end < 0 || !cc || cc->op != GGML_OP_CONCAT || !ggml_vk_conv_whole(x, cc) || w->ne[0] != ple_inject_taps ||
        ggml_get_op_params_i32(im, 4) != int(ple_inject_dilation) || ggml_vk_use_count(g, x) != 1 ||
        ggml_vk_use_count(g, g->nodes[shaped]) != 1 ||
        !chain.take(g->nodes[silu], GGML_OP_UNARY) || !chain.take(g->nodes[inner], GGML_OP_ADD)) {
        return false;
    }
    const auto * product = g->nodes[conv.idx[4]]; // [channels, tokens, 1, seqs]
    const int64_t channels = product->ne[0], tokens = product->ne[1], seqs = product->ne[3];
    ggml_tensor * out = g->nodes[end];
    const auto * gated = g->nodes[inner]->src[0], * hidden = out->src[0];
    if (channels % 4 != 0 || !ggml_vk_ple_concat_ok(cc, channels, tokens, seqs) || !(out->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return false;
    }
    for (const auto * t : { gated, hidden, (const ggml_tensor *) out }) {
        if (!ggml_vk_is_f32_contiguous(t) || !ggml_are_same_shape(t, g->nodes[shaped])) {
            return false;
        }
    }
    const int concat = ggml_vk_find_node(g, cc, std::max(0, i - ple_reach), i);
    const int64_t tail_from = concat < 0 ? -1 : ggml_vk_ple_concat_tail_from(g, concat, end, x);
    if (tail_from < 0) {
        return false;
    }
    for (int k : { 0, 2, 4 }) {
        chain.nodes.push_back(g->nodes[conv.idx[k]]);
    }
    const auto * tr = cc->src[1];
    m.conv = { cc, cc->src[0], tr->view_src, uint32_t(tr->nb[0]), uint32_t(tr->nb[2]), w, nullptr, -1, tail_from };
    m.gated  = ggml_vk_ple_rows(gated);
    m.hidden = ggml_vk_ple_rows(hidden);
    m.out    = out;
    m.concat = concat;
    m.end    = end;
    return true;
}

static bool ggml_vk_ple_binding_ok(const ggml_backend_vk_context * ctx, const ggml_tensor * t) {
    return ggml_vk_glue_buffer_ok(t) && t->data && get_misalign_bytes(ctx, t) == 0 &&
           ggml_nbytes(t) <= ctx->device->properties.limits.maxStorageBufferRange;
}

// Whether src still holds its rows at the pass: no node after its definition writes over it
static bool ggml_vk_ple_src_kept(const vk_ple_chain & chain, const ggml_tensor * src, int first, int end) {
    for (int i = end - 1; i >= first; --i) {
        const auto * t = chain.graph->nodes[i];
        if (t == src) {
            return true;
        }
        if (!chain.has(t) && t->buffer && !ggml_op_is_empty(t->op) && !ggml_is_empty(t) && ggml_vk_tensors_overlap(t, src, false)) {
            return false;
        }
    }
    return true;
}

static bool ggml_vk_ple_gate_safe(const ggml_backend_vk_context * ctx, const vk_ple_chain & chain,
                                  const ggml_backend_vk_context::ple_gate_match & m) {
    // an eval callback may inspect the operands of the graph's last node
    if (!ggml_vk_has_compute_node_after(chain.graph, m.end) || ggml_is_empty(m.out) ||
        m.out->ne[2] > ctx->device->properties.limits.maxComputeWorkGroupCount[1] || !ggml_vk_ple_binding_ok(ctx, m.gated) ||
        !ggml_vk_ple_binding_ok(ctx, m.out) || ggml_vk_tensors_overlap(m.gated, m.out, false)) {
        return false;
    }
    for (const auto * t : m.src) {
        if (!ggml_vk_ple_binding_ok(ctx, t) || ggml_vk_tensors_overlap(t, m.out, false) ||
            ggml_vk_tensors_overlap(t, m.gated, false) || !ggml_vk_ple_src_kept(chain, t, m.first, m.end)) {
            return false;
        }
    }
    // the gated rows are written at the end: only the block itself may read them before that
    return std::none_of(chain.graph->nodes + m.first, chain.graph->nodes + m.end, [&](const ggml_tensor * t) {
        return !chain.has(t) && !ggml_op_is_empty(t->op) && ggml_vk_node_reads(t, m.gated);
    });
}

static bool ggml_vk_ple_inject_safe(const ggml_backend_vk_context * ctx, const vk_ple_chain & chain,
                                    const ggml_backend_vk_context::ple_inject_match & m) {
    const auto & c = m.conv;
    if (ggml_is_empty(m.out) || !ggml_vk_ple_binding_ok(ctx, m.out) || !ggml_vk_ple_binding_ok(ctx, c.concat) ||
        ggml_vk_fusion_reads_overlap(ctx, m.out, { c.x, c.state, c.kern })) {
        return false;
    }
    // the adds are elementwise, so the output may take the place of either residual
    if (ggml_vk_tensors_overlap(m.gated, m.out, true) || ggml_vk_tensors_overlap(m.hidden, m.out, true)) {
        return false;
    }
    const auto srcs = { c.x, c.state, c.kern, m.gated, m.hidden };
    return std::all_of(srcs.begin(), srcs.end(), [&](const ggml_tensor * t) {
        return ggml_vk_ple_binding_ok(ctx, t) && ggml_vk_ple_src_kept(chain, t, m.concat, m.end);
    });
}

static bool ggml_vk_ple_claim(ggml_backend_vk_context * ctx, const vk_ple_chain & chain, int first, int end) {
    std::vector<int> index;
    for (int i = first; i < end; ++i) {
        if (chain.has(chain.graph->nodes[i])) {
            index.push_back(i);
        }
    }
    if (index.size() != chain.nodes.size() || ctx->skip_node[end] ||
        std::any_of(index.begin(), index.end(), [&](int i) { return ctx->skip_node[i] != 0; })) {
        return false;
    }
    for (int i : index) {
        ctx->skip_node[i] = 1;
    }
    return true;
}

// Finds the blocks of a graph before it is recorded and marks the nodes their passes replace
static void ggml_vk_plan_ple(ggml_backend_vk_context * ctx, const ggml_cgraph * g) {
    ctx->ple_gates.clear();
    ctx->ple_injects.clear();
    const bool gate = ggml_vk_ple_gate_on(ctx), inject = ggml_vk_ple_inject_on(ctx);
    for (int i = 0; i < g->n_nodes; ++i) {
        const ggml_op op = g->nodes[i]->op;
        vk_ple_chain chain { g, {} };
        ggml_backend_vk_context::ple_gate_match a;
        ggml_backend_vk_context::ple_inject_match b;
        if (gate && op == GGML_OP_MUL && ggml_vk_match_ple_gate(chain, i, a) && ggml_vk_ple_gate_safe(ctx, chain, a) &&
            ggml_vk_ple_claim(ctx, chain, a.first, a.end)) {
            ctx->ple_gates.push_back(a);
        } else if (inject && op == GGML_OP_IM2COL && ggml_vk_match_ple_inject(chain, i, b) &&
                   ggml_vk_ple_inject_safe(ctx, chain, b) && ggml_vk_ple_claim(ctx, chain, b.concat, b.end)) {
            ctx->ple_injects.push_back(b);
        }
    }
}

// Keeps the inputs of both passes, and the gated rows, allocated until the node that runs the pass
static void ggml_vk_ple_add_alloc_deps(const ggml_backend_vk_context * ctx, const ggml_cgraph * g,
                                       const ggml_backend_graph_optimize_params * params) {
    const bool gate = ggml_vk_ple_gate_on(ctx), inject = ggml_vk_ple_inject_on(ctx);
    const auto keep = [&](const ggml_tensor * t, ggml_tensor * until) {
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(t->view_src ? t->view_src : t), until);
    };
    for (int i = 0; i < g->n_nodes; ++i) {
        const ggml_op op = g->nodes[i]->op;
        vk_ple_chain chain { g, {} };
        ggml_backend_vk_context::ple_gate_match a;
        ggml_backend_vk_context::ple_inject_match b;
        if (gate && op == GGML_OP_MUL && ggml_vk_match_ple_gate(chain, i, a)) {
            for (const auto * t : { a.src[0], a.src[1], a.src[2], (const ggml_tensor *) a.gated }) {
                keep(t, a.out);
            }
        } else if (inject && op == GGML_OP_IM2COL && ggml_vk_match_ple_inject(chain, i, b)) {
            for (const auto * t : { b.conv.x, b.conv.state, b.gated }) {
                keep(t, b.out);
            }
        }
    }
}

// Selects the pass that runs at node i, if a block ends or its concat is there; returns its label
static const char * ggml_vk_select_ple(ggml_backend_vk_context * ctx, int i) {
    for (const auto & m : ctx->ple_gates) {
        if (m.end == i) {
            ctx->fused_ple_gate = &m;
            std::copy(m.src.begin(), m.src.end(), ctx->fused_extra_srcs);
            ctx->fused_extra_dst = m.gated;
            return "PLE_GATE";
        }
    }
    for (const auto & m : ctx->ple_injects) {
        if (m.concat == i) {
            ctx->ssm_conv_direct_matches.push_back(m.conv);
            ctx->fused_concat_tail = int(ctx->ssm_conv_direct_matches.size()) - 1;
            return "CONCAT_TAIL";
        }
        if (m.end == i) {
            ctx->fused_ple_inject = &m;
            const ggml_tensor * srcs[] = { m.conv.x, m.conv.state, m.conv.kern, m.gated, m.hidden };
            std::copy(std::begin(srcs), std::end(srcs), ctx->fused_extra_srcs);
            return "PLE_INJECT";
        }
    }
    return nullptr;
}

static void ggml_vk_ple_gate(ggml_backend_vk_context * ctx, vk_context & subctx) {
    const auto & m = *ctx->fused_ple_gate;
    vk_pipeline & pipeline = ctx->device->pipeline_ple_gate;
    ggml_pipeline_request_descriptor_sets(ctx, pipeline, 1);
    const auto at = [&](const ggml_tensor * t) { return ggml_vk_tensor_subbuffer(ctx, t); };
    ggml_vk_dispatch_pipeline(ctx, subctx, pipeline,
        { at(m.src[0]), at(m.src[1]), at(m.src[2]), at(m.src[3]), at(m.src[4]), at(m.src[5]), at(m.gated), at(m.out) },
        m.pc, { uint32_t(m.out->ne[1]), uint32_t(m.out->ne[2]), 1 });
    ctx->ple_gate_count.fetch_add(1, std::memory_order_relaxed);
}

static void ggml_vk_ple_inject(ggml_backend_vk_context * ctx, vk_context & subctx) {
    const auto & m = *ctx->fused_ple_inject;
    const auto * tr = m.conv.concat->src[1]; // [tokens, channels, seqs]
    const vk_ple_inject_push_constants pc { uint32_t(tr->ne[1]), uint32_t(tr->ne[0]) };
    vk_pipeline & pipeline = ctx->device->pipeline_ple_inject;
    ggml_pipeline_request_descriptor_sets(ctx, pipeline, 1);
    const auto at = [&](const ggml_tensor * t) { return ggml_vk_tensor_subbuffer(ctx, t); };
    ggml_vk_dispatch_pipeline(ctx, subctx, pipeline,
        { at(m.conv.x), at(m.conv.kern), at(m.conv.state), at(m.gated), at(m.hidden), at(m.out) },
        pc, { pc.channels, pc.tokens, uint32_t(tr->ne[2]) });
    ctx->ple_inject_count.fetch_add(1, std::memory_order_relaxed);
}
