// The sigmoid gate of an attention output, stored as the f16 rows of the output projection, which alone reads it.

// gate: the second half of every [query | gate] head of its base
static bool ggml_vk_attn_gate_f16_layout(const ggml_tensor * gate, const ggml_tensor * attn, const ggml_tensor * mul) {
    const ggml_tensor * base = gate->view_src;
    const size_t head_bytes = size_t(gate->ne[0]) * sizeof(float);
    return gate->op == GGML_OP_VIEW && base != nullptr && base->view_src == nullptr && gate->type == GGML_TYPE_F32 && ggml_vk_is_f32_contiguous(base) &&
           ggml_vk_is_f32_contiguous(attn) && ggml_are_same_shape(gate, attn) && ggml_are_same_shape(attn, mul) &&
           gate->ne[0] % 4 == 0 && gate->ne[3] == 1 && gate->nb[0] == sizeof(float) && gate->view_offs == head_bytes &&
           gate->nb[1] == 2 * head_bytes && gate->nb[2] == gate->nb[1] * gate->ne[1] && ggml_nelements(base) == 2 * ggml_nelements(gate);
}

// The GEMM that reads the product at i + 1 and can read it as f16 rows, or -1
static int ggml_vk_attn_gate_f16_consumer(ggml_backend_vk_context * ctx, const ggml_cgraph * g, int i) {
    const ggml_tensor * sig = g->nodes[i], * mul = g->nodes[i + 1], * gate = sig->src[0], * attn = mul->src[0];
    const vk_pipeline & pipeline = ctx->device->pipeline_attn_gate_f16;
    const char * value = getenv("GGML_VK_ATTN_GATE_F16");
    if ((value && atoi(value) == 0) || !pipeline || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || mul->src[1] != sig ||
        !ggml_vk_attn_gate_f16_layout(gate, attn, mul) || !ggml_vk_is_vec4_addressable(ctx, gate->view_src) || !ggml_vk_is_vec4_addressable(ctx, attn) ||
        CEIL_DIV(ggml_nelements(attn) / 4, pipeline->wg_denoms[0]) > ctx->device->properties.limits.maxComputeWorkGroupCount[0]) {
        return -1;
    }
    const int mm = ggml_vk_gdn_out_f16b_consumer(ctx, g, i + 1);
    return mm >= 0 && g->nodes[mm]->src[1]->ne[1] == gate->ne[2] ? mm : -1;
}

static void ggml_vk_attn_gate_f16(ggml_backend_vk_context * ctx, vk_context & subctx, const ggml_cgraph * g, int i) {
    const ggml_tensor * gate = g->nodes[i]->src[0], * attn = g->nodes[i + 1]->src[0], * b = ctx->fused_gdn_f16b->src[1];
    const uint32_t padding = ggml_vk_f16_row_padding(ctx->device, b->ne[0], b->ne[1]);
    const uint32_t stride = uint32_t(b->ne[0]) + padding;
    const vk_attn_gate_f16_push_constants pc = { uint32_t(gate->ne[0] / 4), uint32_t(b->ne[0] / 4), uint32_t(b->ne[1]), stride / 4 };
    const vk_subbuffer rows = ggml_vk_reserve_f16b(ctx, subctx, ctx->fused_gdn_f16b, b->ne[1] * stride * sizeof(ggml_fp16_t), padding);
    vk_pipeline & pipeline = ctx->device->pipeline_attn_gate_f16;
    ggml_pipeline_request_descriptor_sets(ctx, pipeline, 1);
    ggml_vk_dispatch_pipeline(ctx, subctx, pipeline, { ggml_vk_tensor_subbuffer(ctx, gate->view_src), ggml_vk_tensor_subbuffer(ctx, attn), rows },
                              pc, { pc.row * pc.rows, 1, 1 });
    ctx->attn_gate_f16_count.fetch_add(1, std::memory_order_relaxed);
}
