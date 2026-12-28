#pragma once

// The arg-max of a wide Q6_K head whose logits nobody else reads: MUL_MAT -> ARGMAX.
// A 2-bit copy of the rows rules out almost all of them, the mat-vec's own arithmetic scores the rest (head_screen.glsl).
// Included after the Vulkan mat-vec and buffer overlap helpers.
static constexpr int64_t head_screen_k            = 2048;
static constexpr int64_t head_screen_min_rows     = 1 << 15;
static constexpr int64_t head_screen_max_rows     = 1 << 18;
static constexpr uint32_t head_screen_groups_x    = 512;
static constexpr uint32_t head_screen_scan_rows   = 1024;
static constexpr uint32_t head_screen_list_groups = 256;
static constexpr size_t  head_screen_cols         = mul_mat_vecq_max_cols;
static constexpr size_t  head_screen_state_words  = head_screen_cols * (head_screen_k / 4 + 4 + 1 + 1 + 2 * head_screen_list_groups) + 1;

struct vk_head_screen_ranges {
    vk_subbuffer codes, scales, margins, state;
    size_t size;
};

static vk_head_screen_ranges ggml_vk_head_screen_ranges(const ggml_backend_vk_context * ctx, int64_t rows) {
    const size_t align = ctx->device->properties.limits.minStorageBufferOffsetAlignment;
    const auto & buf = ctx->head_screen.buffer;
    size_t end = 0;
    const auto next = [&](size_t bytes) {
        const vk_subbuffer range { buf, end, bytes };
        end += ggml_vk_align_size(bytes, align);
        return range;
    };
    vk_head_screen_ranges r;
    r.codes   = next(size_t(rows) * head_screen_k / 4);
    r.scales  = next(size_t(rows) * sizeof(float));
    r.margins = next(size_t(rows) * sizeof(float));
    r.state   = next((head_screen_state_words + head_screen_cols * size_t(rows)) * sizeof(uint32_t));
    r.size    = end;
    return r;
}

static bool ggml_vk_head_screen_enabled(const ggml_backend_vk_context * ctx) {
    const char * sw = getenv("GGML_VK_HEAD_SCREEN");
    return ctx->device->pipeline_head_screen_pick && !(sw && atoi(sw) == 0);
}

static bool ggml_vk_head_screen_shape_ok(const ggml_backend_vk_context * ctx, const ggml_tensor * w) {
    return w->type == GGML_TYPE_Q6_K && ggml_is_matrix(w) && ggml_is_contiguous(w) && w->ne[0] == head_screen_k &&
           w->ne[1] >= head_screen_min_rows && w->ne[1] <= head_screen_max_rows && w->ne[1] % 2 == 0 &&
           ggml_nbytes(w) <= ctx->device->properties.limits.maxStorageBufferRange;
}

static bool ggml_vk_head_screen_weight_ok(const ggml_backend_vk_context * ctx, const ggml_tensor * w) {
    return ggml_vk_head_screen_shape_ok(ctx, w) &&
           w->buffer && ggml_backend_buffer_is_vk(w->buffer) && !(w->flags & GGML_TENSOR_FLAG_PARAM) &&
           ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
           get_misalign_bytes(ctx, w) == 0 && !ggml_vk_bf16_write_pending(ctx, w->buffer);
}

// The bytes of the buffer the context holds, or that this head would take: known from its shape, before any allocation
static size_t ggml_vk_head_screen_size(const ggml_backend_vk_context * ctx, const ggml_tensor * head) {
    if (ctx->head_screen.buffer) {
        return ctx->head_screen.buffer->size;
    }
    const bool screened = head && !ctx->device->disable_fusion && ggml_vk_head_screen_enabled(ctx) && ggml_vk_head_screen_shape_ok(ctx, head);
    return screened ? ggml_vk_head_screen_ranges(ctx, head->ne[1]).size : 0;
}

static bool ggml_vk_head_screen_row_tensor_ok(const ggml_backend_vk_context * ctx, const ggml_tensor * t, ggml_type type) {
    return t->type == type && ggml_is_matrix(t) && ggml_is_contiguous(t) && t->buffer && get_misalign_bytes(ctx, t) == 0;
}

// The exact scores must come from the kernel that the unfused node would run
static bool ggml_vk_head_screen_same_kernel(ggml_backend_vk_context * ctx, const ggml_tensor * mm) {
    const auto & dev = ctx->device;
    const uint32_t cols = uint32_t(mm->ne[1]);
    if (cols > ggml_vk_mul_mat_vec_cols(ctx, mm->src[0], mm->src[1], mm)) {
        return false;
    }
    const bool q8 = ggml_vk_mmvq_reads_q8(ctx, mm, head_screen_cols);
    if (!q8 && cols > mul_mat_vec_max_cols) {
        return false;
    }
    const auto & unfused = q8 ? dev->pipeline_dequant_mul_mat_vec_q8_1_f32[DMMV_WG_SIZE_SUBGROUP][GGML_TYPE_Q6_K][cols - 1]
                              : dev->pipeline_dequant_mul_mat_vec_f32_f32[DMMV_WG_SIZE_SUBGROUP][GGML_TYPE_Q6_K][cols - 1];
    return unfused && ggml_vk_get_dequantize_mul_mat_vec(ctx, GGML_TYPE_Q6_K, q8 ? GGML_TYPE_Q8_1 : GGML_TYPE_F32, cols,
                                                         mm->ne[0], head_screen_k) == unfused;
}

static bool ggml_vk_head_screen_reserve(ggml_backend_vk_context * ctx, int64_t rows) {
    const size_t size = ggml_vk_head_screen_ranges(ctx, rows).size;
    auto & head = ctx->head_screen;
    if (head.buffer) {
        return size <= head.buffer->size; // one copy a context, for the first head seen
    }
    try {
        head.buffer = ggml_vk_create_buffer_device(ctx->device, size);
    } catch (const vk::SystemError &) {
        return false;
    }
    GGML_LOG_INFO("ggml_vulkan: %s output head screen buffer size = %8.2f MiB\n", ctx->device->name.c_str(), size / 1024.0 / 1024.0);
    return head.buffer != nullptr;
}

// Nobody but the ARGMAX behind it reads the product
static bool ggml_vk_head_screen_unread(const ggml_cgraph * g, int i) {
    const ggml_tensor * mm = g->nodes[i];
    const int32_t hint = ggml_get_op_params_i32(mm, 1);
    return ggml_node_get_use_count(g, i) == 1 &&
           (hint == GGML_HINT_ARGMAX_ONLY || (hint == GGML_HINT_NONE && !(mm->flags & GGML_TENSOR_FLAG_OUTPUT)));
}

static bool ggml_vk_can_fuse_head_screen(ggml_backend_vk_context * ctx, const ggml_cgraph * g, int i) {
    if (g->nodes[i]->op != GGML_OP_MUL_MAT || i + 1 >= g->n_nodes || g->nodes[i + 1]->op != GGML_OP_ARGMAX ||
        g->nodes[i + 1]->src[0] != g->nodes[i] || !ggml_vk_head_screen_enabled(ctx)) {
        return false;
    }
    const ggml_tensor * mm = g->nodes[i], * best = g->nodes[i + 1];
    return mm->ne[1] <= int64_t(head_screen_cols) && ggml_vk_head_screen_unread(g, i) && !ctx->skip_node[i + 1] &&
           ggml_vk_head_screen_weight_ok(ctx, mm->src[0]) &&
           ggml_vk_head_screen_row_tensor_ok(ctx, mm->src[1], GGML_TYPE_F32) &&
           ggml_vk_head_screen_row_tensor_ok(ctx, mm, GGML_TYPE_F32) &&
           ggml_vk_head_screen_row_tensor_ok(ctx, best, GGML_TYPE_I32) &&
           ggml_can_fuse_subgraph(g, i, { GGML_OP_MUL_MAT, GGML_OP_ARGMAX }, { i, i + 1 }) &&
           ggml_vk_head_screen_same_kernel(ctx, mm) && ggml_vk_head_screen_reserve(ctx, mm->ne[0]);
}

static void ggml_vk_head_screen_pack(ggml_backend_vk_context * ctx, vk_context & subctx, const ggml_tensor * w,
                                     const vk_head_screen_ranges & r, const vk_head_screen_push_constants & pc) {
    auto & head = ctx->head_screen;
    const auto * buf = (ggml_backend_vk_buffer_context *) w->buffer->context;
    const uint64_t epoch = buf->bf16_epoch.load(std::memory_order_relaxed);
    const size_t offset = vk_tensor_offset(w) + w->view_offs;
    if (head.epoch == epoch && head.offset == offset && head.rows == pc.rows) {
        return;
    }
    auto & pipe = ctx->device->pipeline_head_screen_pack;
    ggml_pipeline_request_descriptor_sets(ctx, pipe, 1);
    ggml_vk_dispatch_pipeline(ctx, subctx, pipe, { ggml_vk_tensor_subbuffer(ctx, w), r.codes, r.scales, r.margins }, pc,
                              { head_screen_groups_x, CEIL_DIV(pc.rows, head_screen_groups_x), 1 });
    head.epoch  = epoch;
    head.offset = offset;
    head.rows   = pc.rows;
}

// The input as the mat-vec reads it: F32, or the Q8_1 copy in prealloc_y
static vk_subbuffer ggml_vk_head_screen_input(ggml_backend_vk_context * ctx, vk_context & subctx, const ggml_tensor * mm, bool & q8) {
    vk_subbuffer in;
    q8 = ggml_vk_begin_q8_fold(ctx, subctx, mm, in, head_screen_cols);
    if (!q8) {
        return ggml_vk_tensor_subbuffer(ctx, mm->src[1]);
    }
    vk_pipeline quantize = ggml_vk_get_quantize_pipeline(ctx, GGML_TYPE_Q8_1);
    ggml_pipeline_request_descriptor_sets(ctx, quantize, 1);
    ggml_vk_matvec_quantize_b(ctx, subctx, quantize, mm->src[1], ggml_vk_tensor_subbuffer(ctx, mm->src[1]), in, ggml_nelements(mm->src[1]));
    return in;
}

static void ggml_vk_head_screen(ggml_backend_vk_context * ctx, vk_context & subctx, const ggml_cgraph * g, int i) {
    const ggml_tensor * mm = g->nodes[i], * w = mm->src[0];
    const uint32_t rows = uint32_t(mm->ne[0]), cols = uint32_t(mm->ne[1]), k = uint32_t(head_screen_k);
    const vk_head_screen_push_constants pc { rows, cols };
    const vk_mat_vec_push_constants mat_vec = { k, k, k, rows, 0, k, rows, 0, 0, 1, 1, 1, 1 };
    const vk_head_screen_ranges r = ggml_vk_head_screen_ranges(ctx, rows);
    const vk_subbuffer weight = ggml_vk_tensor_subbuffer(ctx, w), scores = ggml_vk_tensor_subbuffer(ctx, mm);

    ggml_vk_head_screen_pack(ctx, subctx, w, r, pc);
    bool q8 = false;
    const vk_subbuffer x = ggml_vk_head_screen_input(ctx, subctx, mm, q8);

    auto & dev = ctx->device;
    vk_pipeline & input = dev->pipeline_head_screen_input[q8], & screen = dev->pipeline_head_screen[cols - 1];
    vk_pipeline & exact_list = dev->pipeline_head_screen_exact[q8][0], & exact_guess = dev->pipeline_head_screen_exact[q8][1];
    vk_pipeline & list = dev->pipeline_head_screen_list, & pick = dev->pipeline_head_screen_pick;
    for (auto * pipe : { &input, &screen, &exact_guess, &list, &exact_list, &pick }) {
        ggml_pipeline_request_descriptor_sets(ctx, *pipe, 1);
    }

    const uint32_t pairs_x = head_screen_groups_x * screen->wg_denoms[0];
    const auto exact = [&](vk_pipeline & pipe, uint32_t groups) {
        ggml_vk_sync_buffers(ctx, subctx);
        ggml_vk_dispatch_pipeline(ctx, subctx, pipe, { weight, x, scores, scores, scores, r.state }, mat_vec, { groups, 1, 1 });
    };
    ggml_vk_sync_buffers(ctx, subctx); // also behind the last use of the state buffer
    ggml_vk_dispatch_pipeline(ctx, subctx, input, { x, r.state }, pc, { cols, 1, 1 });
    ggml_vk_sync_buffers(ctx, subctx);
    ggml_vk_dispatch_pipeline(ctx, subctx, screen, { r.codes, r.scales, r.state, scores }, pc,
                              { pairs_x, CEIL_DIV(rows / 2, pairs_x), 1 });
    exact(exact_guess, cols);
    ggml_vk_sync_buffers(ctx, subctx);
    ggml_vk_dispatch_pipeline(ctx, subctx, list, { scores, r.margins, r.state }, pc, { CEIL_DIV(rows, head_screen_scan_rows), 1, 1 });
    exact(exact_list, head_screen_list_groups);
    ggml_vk_sync_buffers(ctx, subctx);
    ggml_vk_dispatch_pipeline(ctx, subctx, pick, { r.state, ggml_vk_tensor_subbuffer(ctx, g->nodes[i + 1]) }, pc, { cols, 1, 1 });
    if (q8) {
        ctx->prealloc_y_need_sync = true;
    }
    ctx->head_screen_count.fetch_add(1, std::memory_order_relaxed);
}
