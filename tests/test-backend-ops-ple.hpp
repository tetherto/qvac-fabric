enum class ple_pass { gate, inject };
enum class ple_probe { valid, read_dot, read_concat, overwrite_value, overwrite_state, inject_rms };

// The per-layer embedding block as Qwen4 builds it, with the conv history written back
struct test_ple_block : test_vk_glue_fusion {
    static constexpr int64_t columns = 2048, taps = 4;
    static constexpr int dilation = 3, history = (taps - 1) * dilation;
    const int64_t tokens, seqs;
    const ple_pass pass;
    const ple_probe probe;
    const int64_t streams = probe == ple_probe::inject_rms ? 1 : 4;
    const int64_t channels = columns * streams;
    std::vector<ggml_tensor *> outputs;

    static bool declines(ple_pass pass, ple_probe probe) {
        return pass == ple_pass::gate ? probe == ple_probe::read_dot || probe == ple_probe::overwrite_value :
                                        probe == ple_probe::read_concat || probe == ple_probe::overwrite_state;
    }

    test_ple_block(int64_t tokens, int64_t seqs, ple_pass pass, ple_probe probe = ple_probe::valid) :
        test_vk_glue_fusion(pass == ple_pass::gate ? "GGML_VK_FUSE_PLE_GATE" : "GGML_VK_FUSE_PLE_INJECT",
                            pass == ple_pass::gate ? "ggml_backend_vk_ple_gate_count" : "ggml_backend_vk_ple_inject_count",
                            !declines(pass, probe)),
        tokens(tokens), seqs(seqs), pass(pass), probe(probe) {}

    std::string op_desc(ggml_tensor *) override { return "PLE_BLOCK"; }
    std::string vars() override {
        static constexpr const char * passes[] = {"gate", "inject"};
        static constexpr const char * probes[] = {"valid", "read_dot", "read_concat", "overwrite_value", "overwrite_state", "inject_rms"};
        return VARS_TO_STR2(tokens, seqs) + ",pass=" + passes[int(pass)] + ",probe=" + probes[int(probe)];
    }
    bool use_host_reference() override { return false; } // compare with the CPU as well as with the unfused graph
    double max_nmse_err() override { return 1e-6; }
    // The unfused ADD can supply partial sums in a different reduction order.
    double replay_max_nmse(ggml_tensor * t) override { return t->op == GGML_OP_RMS_NORM ? 1e-12 : 0.0; }

    ggml_tensor * scaled_norm(ggml_context * ctx, ggml_tensor * x, int64_t rows, int64_t streams) {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, columns, streams);
        return ggml_mul(ctx, ggml_rms_norm(ctx, ggml_reshape_3d(ctx, x, columns, streams, rows), 1e-6f), w);
    }

    ggml_tensor * keep(ggml_tensor * t) {
        outputs.push_back(t);
        return t;
    }

    void expand(ggml_tensor * t) const {
        if (gf) { ggml_build_forward_expand(gf, t); }
    }

    ggml_tensor * build_gate(ggml_context * ctx, ggml_tensor * dot) {
        ggml_tensor * s = ggml_scale(ctx, dot, 1.0f / sqrtf(float(columns)));
        ggml_tensor * mag = ggml_sqrt(ctx, ggml_clamp(ctx, ggml_abs(ctx, s), 1e-6f, INFINITY));
        return ggml_sigmoid(ctx, ggml_mul(ctx, ggml_sgn(ctx, s), mag));
    }

    ggml_tensor * build_conv(ggml_context * ctx, ggml_tensor * padded) {
        ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, taps, 1, channels);
        ggml_tensor * shape = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, taps, 1);
        ggml_tensor * cols = ggml_im2col(ctx, shape, ggml_reshape_3d(ctx, padded, padded->ne[0], 1, channels * seqs), 1, 0, 0, 0,
                                         dilation, 0, false, GGML_TYPE_F32);
        ggml_tensor * y = ggml_mul_mat(ctx, w, ggml_reshape_4d(ctx, cols, taps, tokens, channels, seqs));
        y = ggml_cont(ctx, ggml_permute(ctx, y, 2, 1, 0, 3));
        return ggml_silu(ctx, ggml_reshape_3d(ctx, y, channels, tokens, seqs));
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t rows = tokens * seqs;
        outputs.clear();
        // computed inputs, which the allocator may give away after their last reader
        ggml_tensor * key    = ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, channels, rows), 0.5f);
        ggml_tensor * hidden = ggml_scale(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, columns, streams, rows), 0.75f);
        ggml_tensor * value  = ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, columns, rows), 0.25f);
        ggml_tensor * state  = ggml_scale(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, history, channels, seqs), 0.5f);

        ggml_tensor * k = scaled_norm(ctx, key, rows, streams), * q = scaled_norm(ctx, hidden, rows, streams);
        ggml_tensor * dot = ggml_sum_rows(ctx, ggml_mul(ctx, k, q));
        ggml_tensor * gate = build_gate(ctx, dot);
        ggml_tensor * repeated = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, value, columns, 1, rows), columns, streams, rows, 1);
        ggml_tensor * gated = keep(ggml_mul(ctx, repeated, gate));
        if (probe == ple_probe::overwrite_value) {
            expand(gated);
            expand(ggml_scale_inplace(ctx, value, 2.0f));
        }
        ggml_tensor * normalized = keep(scaled_norm(ctx, ggml_reshape_2d(ctx, gated, channels, rows), rows, streams));

        ggml_tensor * padded = ggml_concat(ctx, state,
            ggml_transpose(ctx, ggml_reshape_3d(ctx, ggml_reshape_2d(ctx, normalized, channels, rows), channels, tokens, seqs)), 0);
        ggml_tensor * tail = ggml_view_3d(ctx, padded, history, channels, seqs, padded->nb[1], padded->nb[2], tokens * sizeof(float));
        expand(keep(ggml_cpy(ctx, tail, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, history, channels, seqs))));
        if (probe == ple_probe::overwrite_state) {
            expand(ggml_scale_inplace(ctx, state, 2.0f));
        }
        ggml_tensor * conv = ggml_reshape_3d(ctx, build_conv(ctx, padded), columns, streams, rows);
        ggml_tensor * out = keep(ggml_add(ctx, hidden, ggml_add(ctx, gated, conv)));
        if (probe == ple_probe::inject_rms) {
            return keep(ggml_rms_norm(ctx, out, 1e-6f));
        }
        if (probe == ple_probe::read_dot || probe == ple_probe::read_concat) {
            expand(out);
            out = keep(ggml_sqr(ctx, probe == ple_probe::read_dot ? dot : padded));
        }
        return out;
    }

    std::vector<ggml_tensor *> fusion_test_nodes() override { return outputs; }

    uint64_t begin_fusion_check(ggml_backend_t backend) override {
        const auto has = backend_proc<backend_supported_fn>(backend, "ggml_backend_vk_ple_block_supported");
        supported = has && has(backend);
        counter.sample(backend);
        return counter.before;
    }
};

static void add_ple_block_tests(std::vector<std::unique_ptr<test_case>> & cases) {
    cases.emplace_back(new test_ple_block(1, 1, ple_pass::inject, ple_probe::inject_rms));
    for (auto pass : { ple_pass::gate, ple_pass::inject }) {
        for (int64_t tokens : { 1, 2, 9, 24, 25, 520 }) {
            cases.emplace_back(new test_ple_block(tokens, 1, pass));
        }
        cases.emplace_back(new test_ple_block(1, 8, pass));
        cases.emplace_back(new test_ple_block(26, 3, pass));
        for (auto probe : { ple_probe::read_dot, ple_probe::read_concat, ple_probe::overwrite_value, ple_probe::overwrite_state }) {
            cases.emplace_back(new test_ple_block(25, 1, pass, probe));
        }
    }
}
