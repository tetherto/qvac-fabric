enum class dw_conv_probe { valid, plain, read_product, strided };

// A dilated depthwise causal conv lowered through im2col, as the Qwen4 per-layer embedding builds it
struct test_dw_conv : test_vk_glue_fusion {
    const int64_t channels, tokens, seqs, taps;
    const int dilation;
    const dw_conv_probe probe;
    ggml_tensor * input = nullptr, * conv = nullptr, * result = nullptr, * reader = nullptr;

    test_dw_conv(int64_t channels, int64_t tokens, int64_t seqs, int64_t taps, int dilation, dw_conv_probe probe = dw_conv_probe::valid) :
        test_vk_glue_fusion("GGML_VK_FUSE_DW_CONV", "ggml_backend_vk_dw_conv_count",
                            probe == dw_conv_probe::valid || probe == dw_conv_probe::plain),
        channels(channels), tokens(tokens), seqs(seqs), taps(taps), dilation(dilation), probe(probe) {}

    std::string op_desc(ggml_tensor *) override { return "DW_CONV"; }
    std::string vars() override {
        static constexpr const char * probes[] = {"valid", "plain", "read_product", "strided"};
        return VARS_TO_STR5(channels, tokens, seqs, taps, dilation) + ",probe=" + probes[int(probe)];
    }
    bool use_host_reference() override { return false; } // compare with the CPU as well as with the unfused graph
    // the mat-mul of the unfused route is about 7e-8 from the CPU, the fused pass below 1e-13
    double max_nmse_err(ggml_backend_t) override { return expected_fusion_delta() > 0 ? 1e-12 : 1e-6; }
    double replay_max_nmse(ggml_tensor *) override { return 1e-6; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int stride = probe == dw_conv_probe::strided ? 2 : 1;
        input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, (taps - 1) * dilation + (tokens - 1) * stride + 1, 1, channels * seqs);
        ggml_tensor * weight = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, taps, 1, channels);
        ggml_tensor * shape = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, taps, 1);
        ggml_tensor * cols = ggml_im2col(ctx, shape, ggml_scale(ctx, input, 0.5f), stride, 0, 0, 0, dilation, 0, false, GGML_TYPE_F32);
        ggml_tensor * product = ggml_mul_mat(ctx, weight, ggml_reshape_4d(ctx, cols, taps, tokens, channels, seqs));
        conv = ggml_cont(ctx, ggml_permute(ctx, product, 2, 1, 0, 3));
        result = probe == dw_conv_probe::plain ? conv : ggml_silu(ctx, ggml_reshape_3d(ctx, conv, channels, tokens, seqs));
        if (probe == dw_conv_probe::read_product) {
            if (gf) { ggml_build_forward_expand(gf, result); }
            reader = ggml_sqr(ctx, product);
            return reader;
        }
        return result;
    }

    std::vector<ggml_tensor *> fusion_test_nodes() override {
        return reader ? std::vector<ggml_tensor *>{result, reader} : std::vector<ggml_tensor *>{result};
    }
};
