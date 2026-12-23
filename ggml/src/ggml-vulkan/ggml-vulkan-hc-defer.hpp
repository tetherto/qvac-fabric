#pragma once

// Reserve only within this slice; logical uses and externally visible aliases belong to the parent graph.
using vk_hc_pair_match = ggml_backend_vk_context::moe_hc_match;

static bool ggml_vk_hc_pair_row_gather(const ggml_tensor * t) {
    return (t->view_src ? t->view_src : t)->op == GGML_OP_GET_ROWS;
}

static bool ggml_vk_hc_pair_cropped(const ggml_tensor * hc) {
    // The final attention block and the residual (reshape -> gather -> reshape)
    // are cropped together. This also rejects a multi-row crop, not just decode.
    return ggml_vk_hc_pair_row_gather(hc->src[0]) || ggml_vk_hc_pair_row_gather(hc->src[1]);
}

// Structural only: do not key allocator dependencies on dispatch width, switch
// values, or allocations. Otherwise toggling the switch can change unrelated
// gallocr-dependent fusion decisions and the A/B comparison itself.
static bool ggml_vk_hc_pair_post_shape(const ggml_cgraph * g, int i, int writer, const vk_hc_pair_match & m) {
    if (i < 0 || i + 2 >= writer || !ggml_vk_hc_post_rms_norm_pair_ok(g, i) ||
        g->nodes[m.hc]->src[1] != g->nodes[i] || !ggml_node_has_n_uses(g, i, 2)) {
        return false;
    }
    const auto * post = g->nodes[i], * rms = g->nodes[i + 1], * mul = g->nodes[i + 2];
    return (post->flags & rms->flags & mul->flags & GGML_TENSOR_FLAG_COMPUTE) &&
           ggml_node_has_n_uses(g, i + 1, 1) && mul->op == GGML_OP_MUL &&
           (mul->src[0] == rms || mul->src[1] == rms) && !ggml_vk_hc_pair_cropped(post) &&
           ggml_is_matrix(post->src[0]) && ggml_is_matrix(post->src[2]) && post->ne[1] == 4 &&
           ggml_are_same_layout(post, g->nodes[m.hc]);
}

static bool ggml_vk_hc_pair_gate_shape(const ggml_cgraph * g, int i, int writer, const vk_hc_pair_match & m) {
    if (i < 0 || i + 1 >= writer || g->nodes[i + 1] != m.shared || m.shared->op != GGML_OP_MUL ||
        m.shared->src[1] != g->nodes[i] || !ggml_node_has_n_uses(g, i, 1) || !ggml_node_has_n_uses(g, i + 1, 1)) {
        return false;
    }
    const auto * sig = g->nodes[i], * hc = g->nodes[m.hc];
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
        !(sig->flags & m.shared->flags & GGML_TENSOR_FLAG_COMPUTE) ||
        ggml_vk_hc_pair_cropped(hc) || (hc->src[1]->op == GGML_OP_DSV4_HC_POST && ggml_vk_hc_pair_cropped(hc->src[1]))) {
        return false;
    }
    return ggml_is_matrix(sig) && sig->ne[0] == 1 && sig->ne[1] == hc->ne[2] &&
           ggml_are_same_layout(sig->src[0], sig) && ggml_is_matrix(m.shared) && m.shared->ne[0] == hc->ne[0] &&
           m.shared->ne[1] == hc->ne[2] && ggml_are_same_layout(m.shared->src[0], m.shared);
}

// A reshape of a whole contiguous allocation is fine, not a row crop or a
// +4-byte view, even on devices supporting 4-byte descriptor base alignment.
static bool ggml_vk_hc_pair_binding_ok(const ggml_backend_vk_context * ctx, const ggml_tensor * t) {
    const auto & lim = ctx->device->properties.limits;
    return t->buffer && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
           (!t->view_src || (!t->view_offs && ggml_nbytes(t) == ggml_nbytes(t->view_src))) &&
           ggml_nbytes(t) <= lim.maxStorageBufferRange &&
           ggml_vk_tensor_buffer_offset(ctx, t) % lim.minStorageBufferOffsetAlignment == 0;
}

// Only cross FFN ops with explicit destinations. In particular, do not
// assume a recurrent/cache/custom op only stores to its logical output.
static bool ggml_vk_hc_pair_gap_op(const ggml_tensor * t) {
    switch (t->op) {
        case GGML_OP_ADD: case GGML_OP_ADD_ID: case GGML_OP_MUL: case GGML_OP_DIV: case GGML_OP_SCALE:
        case GGML_OP_UNARY: case GGML_OP_GLU: case GGML_OP_RMS_NORM: case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_MUL_MAT: case GGML_OP_MUL_MAT_ID: case GGML_OP_SOFT_MAX: case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K: case GGML_OP_SUM_ROWS: case GGML_OP_CLAMP: case GGML_OP_FILL: case GGML_OP_CPY:
        case GGML_OP_CONT: case GGML_OP_DUP:
            return true;
        case GGML_OP_GET_ROWS:
            return t->src[0]->op != GGML_OP_REPEAT; // broadcast gather can read the REPEAT's input instead
        default:
            return false;
    }
}

// The parent hash of a slice can contain foreign buffers and views not yet initialized on this backend.
static vk_subbuffer ggml_vk_hc_pair_range(const ggml_backend_vk_context * ctx, const ggml_tensor * t) {
    const auto * root = t->view_src ? t->view_src : t;
    if (!root->data || ggml_is_empty(t)) { return {}; }
    const auto buffer = t->buffer ? t->buffer : root->buffer;
    if (buffer && ggml_backend_buffer_is_vk(buffer)) {
        const auto * b = static_cast<const ggml_backend_vk_buffer_context *>(buffer->context);
        return {b->dev_buffer, vk_tensor_offset(t) + t->view_offs, ggml_nbytes(t)};
    }
    if (!ctx->device->uma) { return {}; }
    vk_buffer mapped;
    size_t offset = 0;
    const void * data = t->data ? t->data : static_cast<const char *>(root->data) + t->view_offs;
    ggml_vk_host_get(ctx->device, data, mapped, offset);
    return {std::move(mapped), offset, ggml_nbytes(t)};
}

struct vk_hc_pair_lifetime {
    int defined = -1, first_read = -1, last_read = -1;
};
using vk_hc_pair_lifetimes = std::unordered_map<const ggml_tensor *, vk_hc_pair_lifetime>;

static vk_hc_pair_lifetimes ggml_vk_hc_pair_lifetimes(const ggml_cgraph * g) {
    vk_hc_pair_lifetimes life;
    const auto & parent = g->visited_hash_set;
    life.reserve(g->n_nodes + g->n_leafs);
    for (size_t k = 0; k < parent.size; ++k) {
        if (ggml_bitset_get(parent.used, k)) { life.try_emplace(parent.keys[k]); }
    }
    for (int j = 0; j < g->n_nodes; ++j) {
        auto * t = g->nodes[j];
        auto & dst = life[t];
        if (!t->view_src && !ggml_vk_is_empty(t) && (t->flags & GGML_TENSOR_FLAG_COMPUTE) && ggml_is_contiguous(t)) {
            dst.defined = j;
        }
        for (const auto * src : t->src) {
            if (!src) { continue; }
            auto & use = life[src];
            // ggml_cast lists its own result as a source: that is the node's write, not a read before it
            if (src == t) { continue; }
            if (use.first_read < 0) { use.first_read = j; }
            use.last_read = j;
        }
    }
    return life;
}

// Lazy, per graph_compute invocation: never reuse allocation or liveness evidence on a subsequent call.
struct vk_hc_pair_alias_index {
    struct observer {
        const ggml_tensor * tensor;
        uint64_t begin, end, max_end;
        int owner_defined, last_read;
    };
    std::unordered_map<const vk_buffer_struct *, std::vector<observer>> buffers;

    void build(const ggml_backend_vk_context * ctx, const ggml_cgraph * g) {
        const auto life = ggml_vk_hc_pair_lifetimes(g);
        for (const auto & entry : life) {
            const auto * t = entry.first;
            const auto r = ggml_vk_hc_pair_range(ctx, t);
            if (!r.buffer) { continue; }
            const auto & use = entry.second;
            const auto owner = t->view_src ? life.find(t->view_src) : life.end();
            const int produced = !t->view_src ? use.defined : owner != life.end() ? owner->second.defined : -1;
            const int defined = use.first_read < 0 || produced < use.first_read ? produced : -1;
            buffers[r.buffer.get()].push_back({t, r.offset, r.offset + r.size, 0, defined, use.last_read});
        }
        for (auto & bucket : buffers) {
            auto & ranges = bucket.second;
            std::sort(ranges.begin(), ranges.end(), [](const observer & a, const observer & b) { return a.begin < b.begin; });
            uint64_t max_end = 0;
            for (auto & r : ranges) { r.max_end = max_end = std::max(max_end, r.end); }
        }
    }

    // gallocr gives overlapping arena tensors disjoint lifetimes. The store may go when each tensor over its range is
    // last read before it and never by the host, or is defined after it before any read.
    bool private_store(const ggml_backend_vk_context * ctx, const ggml_cgraph * g, int store,
            const ggml_tensor * omitted, const vk_subbuffer & range) {
        if (omitted->view_src || (omitted->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT))) { return false; }
        if (buffers.empty()) { build(ctx, g); }
        const auto bucket = buffers.find(range.buffer.get());
        if (bucket == buffers.end()) { return false; }
        const auto & ranges = bucket->second;
        const bool arena = ggml_backend_buffer_get_usage(omitted->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE;
        auto it = std::upper_bound(ranges.begin(), ranges.end(), range.offset,
                [](uint64_t begin, const observer & o) { return begin < o.max_end; });
        for (; it != ranges.end() && it->begin < range.offset + range.size; ++it) {
            const auto * t = it->tensor;
            if (it->end <= range.offset || t == omitted) { continue; }
            const auto * root = t->view_src ? t->view_src : t;
            const bool host_reads = ((t->flags | root->flags) & GGML_TENSOR_FLAG_OUTPUT) != 0;
            const bool retired = it->last_read < store && !host_reads;
            // Allocator reuse credits reads of their own newly defined root, never a presumed full physical overwrite.
            const bool redefined = it->owner_defined > store && root != omitted && root->buffer == omitted->buffer;
            if (!arena || !(retired || redefined)) { return false; }
        }
        return true;
    }
};

template<size_t N>
static bool ggml_vk_hc_pair_overlaps(const vk_subbuffer & r, const std::array<vk_subbuffer, N> & ranges) {
    return std::any_of(ranges.begin(), ranges.end(), [&](const vk_subbuffer & p) { return ggml_vk_subbuffers_overlap(r, p); });
}

template<size_t N>
static bool ggml_vk_hc_pair_gap_ok(const ggml_backend_vk_context * ctx, const ggml_cgraph * g, int start, int gap,
        int writer, const vk_hc_pair_match & m, const std::array<vk_subbuffer, N> & inputs, const vk_subbuffer & omitted,
        bool protect_input_reads) {
    auto overlaps = [&](const vk_subbuffer & r) {
        return ggml_vk_subbuffers_overlap(r, omitted) || ggml_vk_hc_pair_overlaps(r, inputs);
    };
    for (int j = start; j < gap; ++j) {
        if (ctx->skip_node[j]) { return false; }
    }
    for (const auto & conv : ctx->short_conv_dyn_matches) {
        if (conv.scale >= gap && conv.scale < m.hc) { return false; } // SCALE writes hidden state
    }
    for (int j = gap; j < m.hc; ++j) {
        if (j >= m.add && j < m.add + m.slots->ne[1]) {
            // The same writer may already be reserved by the other switch.
            if (ctx->skip_node[j] && ctx->moe_hc.hc != m.hc) { return false; }
            continue; // the ADDs have no physical reads or writes
        }
        auto * t = g->nodes[j];
        if (ctx->skip_node[j]) { return false; }
        if (ggml_vk_is_empty(t) || !(t->flags & GGML_TENSOR_FLAG_COMPUTE)) { continue; }
        if (!ggml_vk_hc_pair_gap_op(t) || !t->buffer) { return false; }
        // A fused routed writer stores into the MUL's packed prefix, not its
        // own MMID allocation. Include that range even on unscheduled graphs.
        if (j == writer || t == m.slots) {
            auto packed = ggml_vk_tensor_range(ctx, m.slots);
            packed.size /= 2;
            if (overlaps(packed)) { return false; }
        } else if (overlaps(ggml_vk_tensor_range(ctx, t))) {
            return false;
        }
        for (const auto * src : t->src) {
            if (!src || (t == m.slots && m.router && src == g->nodes[writer])) { continue; }
            if (!src->buffer) { return false; }
            const auto r = ggml_vk_tensor_range(ctx, src);
            if (ggml_vk_subbuffers_overlap(r, omitted) || (protect_input_reads && ggml_vk_hc_pair_overlaps(r, inputs))) { return false; }
        }
    }
    return true;
}

template<size_t N>
static bool ggml_vk_hc_pair_consumer_ok(const ggml_backend_vk_context * ctx, const ggml_cgraph * g,
        const vk_hc_pair_match & m, const std::array<vk_subbuffer, N> & inputs, const ggml_tensor * omitted,
        const vk_subbuffer & omitted_range) {
    const auto * hc = g->nodes[m.hc];
    const auto * norm = m.norm ? g->nodes[m.hc + 2] : nullptr;
    const auto * rms = m.norm ? g->nodes[m.hc + 1] : nullptr;
    const auto physical = ggml_vk_moe_hc_tensors(m.slots, m.router, m.shared, hc, norm, rms);
    for (const auto * t : physical) {
        if (!t || t == m.slots) { continue; } // the writer's packed prefix was checked in the gap
        if (!ggml_vk_hc_pair_binding_ok(ctx, t)) { return false; }
        if (t == omitted) { continue; }
        const auto r = ggml_vk_tensor_range(ctx, t);
        if (ggml_vk_subbuffers_overlap(r, omitted_range) || ggml_vk_hc_pair_overlaps(r, inputs)) { return false; }
    }
    if (ctx->skip_node[m.hc] || (m.norm && (ctx->skip_node[m.hc + 1] || ctx->skip_node[m.hc + 2] ||
            !(rms->flags & norm->flags & GGML_TENSOR_FLAG_COMPUTE)))) { return false; }
    // A producer G2 can also read the next down's inject rows right here.
    if (m.norm && ggml_vk_hc_producer_enabled()) {
        const auto * down = ggml_vk_hc_producer_down(g, m.hc + 2);
        if (down && (!down->src[0]->buffer || ggml_vk_subbuffers_overlap(omitted_range, ggml_vk_hc_pair_range(ctx, down->src[0])))) {
            return false;
        }
    }
    return true;
}

template<size_t N>
static bool ggml_vk_hc_pair_allocated(const ggml_backend_vk_context * ctx, const ggml_cgraph * g, int start,
        int gap, int writer, const vk_hc_pair_match & m, const std::array<const ggml_tensor *, N> & inputs,
        const ggml_tensor * omitted, bool protect_input_reads, vk_hc_pair_alias_index & aliases) {
    if (!ggml_vk_hc_pair_binding_ok(ctx, omitted)) { return false; }
    const auto omitted_range = ggml_vk_tensor_range(ctx, omitted);
    std::array<vk_subbuffer, N> ranges;
    for (size_t k = 0; k < N; ++k) {
        if (!ggml_vk_hc_pair_binding_ok(ctx, inputs[k])) { return false; }
        ranges[k] = ggml_vk_tensor_range(ctx, inputs[k]);
        if (ggml_vk_subbuffers_overlap(omitted_range, ranges[k])) { return false; }
        for (size_t j = 0; j < k; ++j) {
            if (ggml_vk_subbuffers_overlap(ranges[k], ranges[j])) { return false; }
        }
    }
    return ggml_vk_hc_pair_gap_ok(ctx, g, start, gap, writer, m, ranges, omitted_range, protect_input_reads) &&
           ggml_vk_hc_pair_consumer_ok(ctx, g, m, ranges, omitted, omitted_range) &&
           aliases.private_store(ctx, g, start, omitted, omitted_range);
}

// The caller has selected the ordinary fused attention post, passed its
// overwrite veto, and checked parity of the producer/consumer pipeline variants.
static bool ggml_vk_can_defer_post(const ggml_backend_vk_context * ctx, const ggml_cgraph * g,
        int i, int writer, const vk_hc_pair_match & m, vk_hc_pair_alias_index & aliases) {
    if (!ggml_vk_hc_pair_post_shape(g, i, writer, m) ||
        (!m.norm && !ggml_vk_has_compute_node_after(g, m.hc))) { return false; } // callback can inspect a terminal HC input
    const auto * post = g->nodes[i], * rms = g->nodes[i + 1], * mul = g->nodes[i + 2];
    const auto * gamma = mul->src[mul->src[0] == rms ? 1 : 0];
    if (!ggml_vk_hc_pair_binding_ok(ctx, gamma) || !ggml_vk_hc_pair_binding_ok(ctx, mul) ||
        !ggml_vk_hc_producer_norm_ok(ctx, rms, mul, post) ||
        ggml_vk_fusion_reads_overlap(ctx, mul, {post->src[1]})) { return false; }
    return ggml_vk_hc_pair_allocated(ctx, g, i, i + 3, writer, m,
        std::array<const ggml_tensor *, 3>{post->src[0], post->src[1], post->src[2]}, post, true, aliases);
}

static bool ggml_vk_can_fold_shared(const ggml_backend_vk_context * ctx, const ggml_cgraph * g,
        int i, int writer, const vk_hc_pair_match & m, vk_hc_pair_alias_index & aliases) {
    if (!ggml_vk_hc_pair_gate_shape(g, i, writer, m)) { return false; }
    const auto * sig = g->nodes[i], * row = m.shared->src[0];
    if (!ggml_vk_hc_pair_binding_ok(ctx, sig) || !row->buffer || !sig->src[0]->buffer ||
        ggml_vk_fusion_reads_overlap(ctx, sig, {row, sig->src[0], m.shared})) { return false; }
    if (!aliases.private_store(ctx, g, i, sig, ggml_vk_tensor_range(ctx, sig))) { return false; }
    return ggml_vk_hc_pair_allocated(ctx, g, i, i + 2, writer, m,
        std::array<const ggml_tensor *, 2>{row, sig->src[0]}, m.shared, false, aliases);
}

static void ggml_vk_hc_pair_alloc_deps(const ggml_cgraph * g, int writer, const vk_hc_pair_match & m,
        ggml_tensor * until, const ggml_backend_graph_optimize_params * params) {
    auto pin = [&](ggml_tensor * t) { params->add_alloc_dep(params->user_data, t->view_src ? t->view_src : t, until); };
    // Search backward in the *ordered* split, not in model construction
    // order; do not pin inputs from a post or gate outside this slice.
    auto * post = g->nodes[m.hc]->src[1];
    if (post->op == GGML_OP_DSV4_HC_POST) {
        int j = writer - 1;
        while (j >= 0 && g->nodes[j] != post && g->nodes[j]->op != GGML_OP_DSV4_HC_POST) { --j; }
        if (ggml_vk_hc_pair_post_shape(g, j, writer, m)) {
            for (auto * t : {post->src[0], post->src[1], post->src[2]}) { pin(t); }
        }
    }
    if (m.shared->op == GGML_OP_MUL) {
        int j = writer - 1;
        while (j >= 0 && g->nodes[j] != m.shared && g->nodes[j]->op != GGML_OP_DSV4_HC_POST) { --j; }
        if (ggml_vk_hc_pair_gate_shape(g, j - 1, writer, m)) {
            pin(m.shared->src[0]);
            pin(g->nodes[j - 1]->src[0]);
        }
    }
}

struct vk_shared_expert_sum {
    int writer = -1, routed = -1, sum = -1; // the routed MUL_MAT_ID, the last ADD of its slots, the ADD of the shared expert
};

// sum = ADD(ADD(.., slot view), MUL(shared, SIGMOID(gate))) with the shared expert computed after the routed experts
static vk_shared_expert_sum ggml_vk_find_late_shared_expert(const ggml_cgraph * g, int i) {
    constexpr int reach = 64;
    const auto * sum = g->nodes[i];
    if (sum->op != GGML_OP_ADD || sum->src[0]->op != GGML_OP_ADD || sum->src[1]->op != GGML_OP_MUL) {
        return {};
    }
    const auto * gated = sum->src[1], * sig = gated->src[1], * slots = sum->src[0]->src[1]->view_src;
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || sig->ne[0] != 1 || !slots) {
        return {};
    }
    const auto * mm = slots->op == GGML_OP_MUL ? slots->src[0] : slots;
    if (mm->op != GGML_OP_MUL_MAT_ID) {
        return {};
    }
    const int lo = std::max(0, i - reach);
    const int writer = ggml_vk_find_node(g, mm, lo, i);
    if (writer < 0 || ggml_vk_find_node(g, gated, writer + 1, i) < 0) {
        return {};
    }
    return { writer, ggml_vk_find_node(g, sum->src[0], writer + 1, i), i };
}

// The nodes of [begin, end) that the shared expert needs
template<class IsSrcOf>
static std::set<const ggml_tensor *> ggml_vk_shared_expert_nodes(const ggml_cgraph * g, int begin, int end,
                                                                 const ggml_tensor * gated, IsSrcOf is_src_of) {
    std::set<const ggml_tensor *> needed { gated };
    for (int j = end - 1; j >= begin; --j) {
        const auto * t = g->nodes[j];
        if (std::any_of(needed.begin(), needed.end(), [&](const ggml_tensor * n) { return n != t && is_src_of(n, t); })) {
            needed.insert(t);
        }
    }
    return needed;
}

// Run the shared expert before the routed projections and its ADD right behind the slot ADDs, the order that the
// MoE + HC combine and the shared gate fold match. Structural only: the same order for every token count.
template<class IsSrcOf>
static void ggml_vk_order_shared_expert(ggml_cgraph * g, IsSrcOf is_src_of) {
    for (int i = 0; i < g->n_nodes; ++i) {
        const auto m = ggml_vk_find_late_shared_expert(g, i);
        if (m.writer < 0 || m.routed < 0) {
            continue;
        }
        ggml_tensor * sum = g->nodes[m.sum], * routed = g->nodes[m.routed];
        // the up, gate and GLU of a routed pair stay right before their down projection
        const int begin = m.writer >= 3 && ggml_vk_routed_pair_shape(g, m.writer - 3) ? m.writer - 3 : m.writer;
        const auto needed = ggml_vk_shared_expert_nodes(g, begin, m.sum, sum->src[1], is_src_of);
        if (needed.count(g->nodes[m.writer])) {
            continue;
        }
        std::stable_partition(g->nodes + begin, g->nodes + m.sum, [&](const ggml_tensor * t) { return needed.count(t) != 0; });
        const int next = ggml_vk_find_node(g, routed, m.writer, m.sum) + 1;
        if (std::none_of(g->nodes + next, g->nodes + m.sum, [&](const ggml_tensor * t) { return is_src_of(sum, t); })) {
            std::rotate(g->nodes + next, g->nodes + m.sum, g->nodes + m.sum + 1);
        }
    }
}

// graphs of up to this many tokens share one node order
static constexpr int64_t ggml_vk_few_tokens = 63;

// how far before a selection its indexer and the projections of its attention are looked for
static constexpr int ggml_vk_select_order_reach = 64;
// a projection that reads this much runs longer than a selection
static constexpr size_t ggml_vk_select_cover_bytes = 4 * 1024 * 1024;

// the TOP_K of a selection over an indexer that reads its keys through a row list, as graphs of few tokens build it
static bool ggml_vk_is_few_token_selection(const ggml_cgraph * g, int i) {
    const auto * score = g->nodes[i]->src[0];
    return ggml_vk_can_fuse_select_mask(g, i) && score->op == GGML_OP_LIGHTNING_INDEXER && score->src[4] != nullptr;
}

// Compute the indexer's rotated queries right behind the key projection of the same input, so that the two projections run
// together and the norm runs beside the key's cache write
template<class IsSrcOf>
static void ggml_vk_join_indexer_queries(ggml_cgraph * g, int begin, int end, const ggml_tensor * queries, IsSrcOf is_src_of) {
    const ggml_tensor * projection = queries;
    while (projection != nullptr && projection->op != GGML_OP_MUL_MAT) {
        projection = projection->src[0];
    }
    const int from = projection ? ggml_vk_find_node(g, projection, begin, end) : -1;
    if (from < 0) {
        return;
    }
    const auto key = std::find_if(g->nodes + begin, g->nodes + from, [&](const ggml_tensor * t) {
        return t->op == GGML_OP_MUL_MAT && t->src[1] == projection->src[1];
    });
    if (key == g->nodes + from) {
        return;
    }
    const auto needed = ggml_vk_shared_expert_nodes(g, int(key - g->nodes) + 1, end, queries, is_src_of);
    std::stable_partition(key + 1, g->nodes + end, [&](const ggml_tensor * t) { return needed.count(t) != 0; });
}

// A selection is one workgroup a row that mostly waits. Run what it does not need behind it, from the attention's wide
// projection on, so that both share a barrier. Structural only: the same order for every token count of such graphs.
template<class IsSrcOf>
static void ggml_vk_order_select_list(ggml_cgraph * g, const ggml_backend_graph_optimize_params * params, IsSrcOf is_src_of) {
    for (int i = 0; i + 1 < g->n_nodes; ++i) {
        if (g->nodes[i]->op != GGML_OP_TOP_K || !ggml_vk_is_few_token_selection(g, i)) {
            continue;
        }
        const int begin = std::max(0, i - ggml_vk_select_order_reach);
        const auto * mask = g->nodes[i + 1];
        const auto needed = ggml_vk_shared_expert_nodes(g, begin, i + 1, mask, is_src_of);
        const auto wide = std::find_if(g->nodes + begin, g->nodes + i, [&](const ggml_tensor * t) {
            return t->op == GGML_OP_MUL_MAT && needed.count(t) == 0 && ggml_nbytes(t->src[0]) >= ggml_vk_select_cover_bytes;
        });
        if (wide == g->nodes + i) {
            continue;
        }
        ggml_tensor * projection = *wide;
        std::stable_partition(wide, g->nodes + i + 2, [&](const ggml_tensor * t) { return needed.count(t) != 0; });
        ggml_vk_join_indexer_queries(g, begin, ggml_vk_find_node(g, mask->src[2], begin, i), mask->src[2]->src[0], is_src_of);
        for (int s = 0; s < GGML_MAX_SRC && params && params->add_alloc_dep; ++s) {
            if (mask->src[s] != nullptr) {
                params->add_alloc_dep(params->user_data, mask->src[s]->view_src ? mask->src[s]->view_src : mask->src[s], projection);
            }
        }
    }
}

// The nodes that follow the router in ggml_vk_ffn_router_shape: shared gate, gate + up projection, SWIGLU. The down
// projection comes along, it stays right behind the SWIGLU. Empty unless all are found.
static std::vector<const ggml_tensor *> ggml_vk_ffn_router_followers(const ggml_cgraph * g, int router) {
    constexpr int reach = 64;
    const auto * x = g->nodes[router]->src[1];
    const ggml_tensor * shared = nullptr, * gate_up = nullptr, * glu = nullptr;
    for (int j = router + 1; j < std::min(router + reach, g->n_nodes); ++j) {
        const auto * t = g->nodes[j];
        if (t->op == GGML_OP_MUL_MAT && t->src[1] == x && t->ne[0] == 1) {
            shared = t;
        } else if (t->op == GGML_OP_MUL_MAT && t->src[1] == x && t->ne[0] == 1024) {
            gate_up = t;
        } else if (t->op == GGML_OP_GLU && gate_up && t->src[0] == gate_up) {
            glu = t;
        } else if (t->op == GGML_OP_MUL_MAT && glu && shared && t->src[1] == glu) {
            return { shared, gate_up, glu, t };
        }
    }
    return {};
}

// the normalized weights of the experts picked from the router's logits: the last node of the expert selection, -1 if none
static int ggml_vk_find_expert_weights(const ggml_cgraph * g, int router) {
    constexpr int reach = 24;
    const ggml_tensor * probs = nullptr;
    for (int j = router + 1; j < std::min(router + reach, g->n_nodes); ++j) {
        const auto * t = g->nodes[j];
        if (t->op == GGML_OP_SOFT_MAX && t->src[0] == g->nodes[router]) {
            probs = t;
        } else if (t->op == GGML_OP_DIV && probs != nullptr) {
            return j;
        }
    }
    return -1;
}

// Move the shared expert's down projection behind the expert selection. Both need the router's pass only, and the
// selection, one workgroup, has to go out first to run beside the projection.
template<class IsSrcOf>
static void ggml_vk_order_selection_before_down(ggml_cgraph * g, const ggml_backend_graph_optimize_params * params, int router, int down, IsSrcOf is_src_of) {
    const int weights = ggml_vk_find_expert_weights(g, router);
    const ggml_tensor * projection = g->nodes[down];
    if (weights < down || std::any_of(g->nodes + down + 1, g->nodes + weights + 1, [&](const ggml_tensor * t) { return is_src_of(t, projection); })) {
        return;
    }
    const auto end = std::find_if(g->nodes + weights + 1, g->nodes + g->n_nodes, [](const ggml_tensor * t) { return t->op != GGML_OP_RESHAPE; });
    std::rotate(g->nodes + down, g->nodes + down + 1, end);
    if (params && params->add_alloc_dep) {
        params->add_alloc_dep(params->user_data, g->nodes[router], *(end - 1)); // the projection must not take the logits' memory
    }
}

// Structural only: one order for graphs of few tokens, one for all others.
template<class IsSrcOf>
static void ggml_vk_order_ffn_router(ggml_cgraph * g, const ggml_backend_graph_optimize_params * params, IsSrcOf is_src_of) {
    for (int i = 0; i < g->n_nodes; ++i) {
        const auto * router = g->nodes[i];
        if (router->op != GGML_OP_MUL_MAT || router->ne[0] != 256 || router->src[0]->ne[0] != 2048 || router->src[0]->type != GGML_TYPE_F32) {
            continue;
        }
        int at = i;
        const auto followers = ggml_vk_ffn_router_followers(g, i);
        for (const auto * t : followers) {
            const int from = ggml_vk_find_node(g, t, ++at, g->n_nodes);
            if (std::any_of(g->nodes + at, g->nodes + from, [&](const ggml_tensor * n) { return is_src_of(t, n); })) {
                break;
            }
            std::rotate(g->nodes + at, g->nodes + from, g->nodes + from + 1);
        }
        if (router->ne[1] <= ggml_vk_few_tokens && !followers.empty() && g->nodes[at] == followers.back()) {
            ggml_vk_order_selection_before_down(g, params, i, at, is_src_of);
        }
    }
}
