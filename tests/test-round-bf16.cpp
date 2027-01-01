#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#ifdef ROUND_BF16_TEST_METAL
#    include "ggml-metal.h"
#else
#include "ggml-vulkan.h"
#endif
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

#ifdef ROUND_BF16_TEST_METAL
static constexpr const char * kGeluFusion = "CPY+UNARY+CPY+CPY";
#else
static constexpr const char * kGeluFusion = "ROUND_GELU_ERF";
#endif

struct fusion_api {
    void * info;
    void (*set)(void *, bool);
    int (*stats)(void *, const char **, uint64_t *, int);
    uint64_t count(const char * label = nullptr) {
        int n = stats(info, nullptr, nullptr, 0);
        std::vector<const char *> labels(n);
        std::vector<uint64_t> counts(n);
        stats(info, labels.data(), counts.data(), n);
        uint64_t sum = 0;
        for (int i = 0; i < n; ++i) {
            if (!label || std::strcmp(labels[i], label) == 0) sum += counts[i];
        }
        return sum;
    }
};

enum test_mode {
    ROUND, KEEP_DOWN, SHARE_DOWN, TRANSPOSE,
    GELU, KEEP_UP, KEEP_ACT, SILU, SHARE_UP, SHARE_ACT, TRANSPOSE_BF16, GELU_TANH,
    GELU_UNRETAINED, GELU_KEEP_STORED, GELU_SHARE_STORED,
};

// Enumerate every BF16 encoding, placed in the high half of an F32 word.
static constexpr unsigned kBf16Shift = 16;
static constexpr unsigned kAllBf16Patterns = 1u << kBf16Shift;

static std::vector<float> generic_round(ggml_backend_t backend, const std::vector<float> & values) {
    auto * ctx = ggml_init({1 << 20, nullptr, true});
    // Transpose both inputs so neither cast can use the contiguous conversion kernel.
    auto * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, values.size() + 1);
    ggml_set_input(input);
    auto * down = ggml_cast(ctx, ggml_transpose(ctx, input), GGML_TYPE_BF16);
    auto * out = ggml_cast(ctx, ggml_transpose(ctx, down), GGML_TYPE_F32);
    GGML_ASSERT(!ggml_is_contiguous(down->src[0]) && !ggml_is_contiguous(out->src[0]));
    ggml_set_output(out);
    auto * graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, out);
    auto alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    GGML_ASSERT(ggml_gallocr_alloc_graph(alloc, graph));
    std::vector<float> data(ggml_nelements(input), 0.f);
    for (size_t i = 0; i < values.size(); ++i) data[2*i] = values[i];
    ggml_backend_tensor_set(input, data.data(), 0, data.size()*sizeof(float));
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(out, data.data(), 0, data.size()*sizeof(float));
    std::vector<float> result(values.size());
    for (size_t i = 0; i < result.size(); ++i) result[i] = data[2*i];
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    return result;
}

static void run(ggml_backend_t backend, fusion_api & api, int n, test_mode mode, bool round_fusion) {
    ggml_context * ctx = ggml_init({16*1024*1024, nullptr, true});
    const bool activation = mode >= GELU;
    const bool matrix = mode == TRANSPOSE || mode == TRANSPOSE_BF16;
    ggml_tensor * input = matrix ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 17, 19) : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_set_input(input);
    auto * src = mode == TRANSPOSE ? ggml_transpose(ctx, input) : input;
    auto * down = ggml_cast(ctx, src, GGML_TYPE_BF16);
    auto * up = ggml_cast(ctx, mode == TRANSPOSE_BF16 ? ggml_transpose(ctx, down) : down, GGML_TYPE_F32);
    const bool keep_down = mode == KEEP_DOWN || (activation && mode != GELU_UNRETAINED);
    if (keep_down) ggml_set_output(down);
    auto * out = mode == SHARE_DOWN ? ggml_add(ctx, up, ggml_cast(ctx, down, GGML_TYPE_F32)) : up;
    if (activation) {
        auto * act = mode == SILU ? ggml_silu(ctx, up) : mode == GELU_TANH ? ggml_gelu(ctx, up) : ggml_gelu_erf(ctx, up);
        if (mode == KEEP_UP) ggml_set_output(up);
        if (mode == KEEP_ACT) ggml_set_output(act);
        auto * stored = ggml_cast(ctx, act, GGML_TYPE_BF16);
        if (mode == GELU_KEEP_STORED) ggml_set_output(stored);
        out = ggml_cast(ctx, stored, GGML_TYPE_F32);
        if (mode == GELU_SHARE_STORED) out = ggml_add(ctx, out, ggml_cast(ctx, stored, GGML_TYPE_F32));
        if (mode == SHARE_UP) out = ggml_add(ctx, out, up);
        if (mode == SHARE_ACT) out = ggml_add(ctx, out, act);
    }
    ggml_set_output(out);
    auto * graph = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(graph, out);
    auto alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    GGML_ASSERT(ggml_gallocr_alloc_graph(alloc, graph));
    size_t count = ggml_nelements(input);
    std::vector<float> values(count), reference(count), actual(count);
    const uint32_t edges[] = {0, 0x80000000u, 1, 0x007fffffu, 0x00800000u, 0x3f808000u,
        0x3f818000u, 0xbf808000u, 0x7f7fffffu, 0x7f800000u, 0xff800000u, 0x7fc00000u,
        0x7f800001u, 0x7fffffffu, 0xffc00001u};
    for (size_t i = 0; i < count; ++i) {
        uint32_t bits = i < sizeof(edges)/sizeof(edges[0]) ? edges[i] : uint32_t(i*2654435761u);
        if (activation && mode != GELU_UNRETAINED && i < kAllBf16Patterns) bits = uint32_t(i) << kBf16Shift;
        std::memcpy(&values[i], &bits, sizeof(bits));
    }
    ggml_backend_tensor_set(input, values.data(), 0, values.size()*sizeof(float));
    api.set(api.info, false);
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    ggml_backend_tensor_get(out, reference.data(), 0, reference.size()*sizeof(float));
    std::vector<uint8_t> saved_down(ggml_nbytes(down));
    ggml_backend_tensor_get(down, saved_down.data(), 0, saved_down.size());
    std::vector<uint8_t> zero(saved_down.size(), 0);
    ggml_backend_tensor_set(down, zero.data(), 0, zero.size());
    if (mode == ROUND) {
        const auto generic = generic_round(backend, values);
        GGML_ASSERT(std::memcmp(generic.data(), reference.data(), count*sizeof(float)) == 0);
    }
    const char * label = activation ? kGeluFusion : nullptr;
    auto before = api.count(label);
    api.set(api.info, true);
    ggml_backend_tensor_set(input, values.data(), 0, values.size()*sizeof(float));
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    ggml_backend_tensor_get(out, actual.data(), 0, actual.size()*sizeof(float));
    for (size_t i = 0; i < count; ++i) {
#ifdef ROUND_BF16_TEST_METAL
        // Metal may canonicalize NaN payloads when GELU and the BF16 cast share a kernel.
        if (mode == GELU && std::isnan(reference[i]) && std::isnan(actual[i])) {
            continue;
        }
#endif
        if (std::memcmp(&reference[i], &actual[i], sizeof(float)) != 0) {
            uint32_t a, b;
            std::memcpy(&a, &reference[i], sizeof(a));
            std::memcpy(&b, &actual[i], sizeof(b));
            std::cerr << "MISMATCH mode=" << mode << " i=" << i << " reference=" << std::hex << a << " actual=" << b << std::dec << std::endl;
            GGML_ASSERT(false);
        }
    }
    auto fused = api.count(label) - before;
    if (activation) {
        GGML_ASSERT(fused == ((mode == GELU || mode == GELU_UNRETAINED) && round_fusion ? 1 : 0));
    } else {
        GGML_ASSERT(mode == ROUND && round_fusion ? fused > 0 : fused == 0);
    }
    if (keep_down) {
        std::vector<uint8_t> actual_down(saved_down.size());
        ggml_backend_tensor_get(down, actual_down.data(), 0, actual_down.size());
        GGML_ASSERT(saved_down == actual_down);
    }
    std::cout << "PASS n=" << count << " mode=" << mode << " fused=" << fused << std::endl;
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
}

#ifdef ROUND_BF16_TEST_VULKAN
enum binary_case { MATCHING, ROW, COLUMN, KEEP_BINARY, SHARE_BINARY, STRIDED, BEFORE_GELU };

static void set_binary_input(ggml_tensor * tensor, int seed) {
    std::vector<float> data(ggml_nelements(tensor));
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = float(int((i * seed) % 521) - 260) / 113.f;
    }
    ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
}

static std::vector<uint32_t> compute_binary(ggml_backend_t backend, ggml_cgraph * graph,
                                            ggml_tensor * a, ggml_tensor * b, ggml_tensor * out) {
    set_binary_input(a, 17);
    set_binary_input(b, 31);
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    std::vector<uint32_t> bits(ggml_nelements(out));
    ggml_backend_tensor_get(out, bits.data(), 0, ggml_nbytes(out));
    return bits;
}

static void run_binary(ggml_backend_t backend, fusion_api & api, ggml_op op, binary_case mode, bool round, bool gelu) {
    constexpr int width = 257;
    constexpr int rows = 7;
    auto * ctx = ggml_init({1 << 20, nullptr, true});
    auto * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows);
    auto * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, mode == COLUMN ? 1 : mode == STRIDED ? rows : width,
                                 mode == ROW ? 1 : mode == STRIDED ? width : rows);
    ggml_set_input(a);
    ggml_set_input(b);
    auto * rhs = mode == STRIDED ? ggml_transpose(ctx, b) : b;
    auto * x = op == GGML_OP_MUL ? ggml_mul(ctx, a, rhs) : ggml_add(ctx, a, rhs);
    if (mode == KEEP_BINARY) ggml_set_output(x);
    auto * out = ggml_cast(ctx, ggml_cast(ctx, x, GGML_TYPE_BF16), GGML_TYPE_F32);
    if (mode == SHARE_BINARY) out = ggml_add(ctx, out, x);
    if (mode == BEFORE_GELU) out = ggml_cast(ctx, ggml_cast(ctx, ggml_gelu_erf(ctx, out), GGML_TYPE_BF16), GGML_TYPE_F32);
    ggml_set_output(out);
    auto * graph = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(graph, out);
    auto alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    GGML_ASSERT(ggml_gallocr_alloc_graph(alloc, graph));
    api.set(api.info, false);
    const auto reference = compute_binary(backend, graph, a, b, out);
    const char * label = op == GGML_OP_ADD ? "ROUND_ADD_3" : "ROUND_MUL";
    const auto before = api.count(label);
    const auto before_gelu = api.count(kGeluFusion);
    api.set(api.info, true);
    GGML_ASSERT(compute_binary(backend, graph, a, b, out) == reference);
    const bool eligible = mode == MATCHING || mode == ROW || (mode == BEFORE_GELU && !gelu);
    GGML_ASSERT(api.count(label) - before == (round && eligible ? 1 : 0));
    GGML_ASSERT(api.count(kGeluFusion) - before_gelu == (gelu && mode == BEFORE_GELU ? 1 : 0));
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
}

static void test_binary_rounding(ggml_backend_t backend, fusion_api & api, bool round, bool gelu) {
    for (auto mode : { MATCHING, ROW, COLUMN, KEEP_BINARY, SHARE_BINARY, STRIDED, BEFORE_GELU }) {
        run_binary(backend, api, GGML_OP_ADD, mode, round, gelu);
        run_binary(backend, api, GGML_OP_MUL, mode, round, gelu);
    }
}
#endif

int main() {
#ifdef ROUND_BF16_TEST_METAL
    auto       reg          = ggml_backend_metal_reg();
    const bool round_fusion = std::getenv("GGML_METAL_FUSION_ROUND_BF16_DISABLE") == nullptr;
#else
    auto         reg          = ggml_backend_vk_reg();
    const char * toggle       = std::getenv("GGML_VK_FUSE_ROUND_BF16");
    const bool   round_fusion = toggle == nullptr || std::atoi(toggle) != 0;
#endif
    if (!reg || ggml_backend_reg_dev_count(reg) == 0) {
        return 77;
    }
    auto dev     = ggml_backend_reg_dev_get(reg, 0);
    auto backend = ggml_backend_dev_init(dev, nullptr);
    if (!backend) {
        return 77;
    }
    auto probe = ggml_init({ ggml_tensor_overhead() * 3, nullptr, true });
    GGML_ASSERT(probe);
    auto       input     = ggml_new_tensor_1d(probe, GGML_TYPE_F32, 32);
    auto       down      = ggml_cast(probe, input, GGML_TYPE_BF16);
    auto       up        = ggml_cast(probe, down, GGML_TYPE_F32);
    const bool supported = ggml_backend_supports_op(backend, down) && ggml_backend_supports_op(backend, up);
    ggml_free(probe);
    if (!supported) {
        std::cout << "SKIP: device lacks F32/BF16 cast support" << std::endl;
        ggml_backend_free(backend);
        return 77;
    }
    auto get = (void * (*)(ggml_backend_dev_t))ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_get");
    auto set = (void (*)(void *, bool))ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_set_enabled");
    auto init = (void (*)(void *))ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_stats_init");
    auto stats = (int (*)(void *, const char **, uint64_t *, int))ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_stats_get");
    if (!get || !set || !init || !stats || !get(dev)) {
        ggml_backend_free(backend);
        return 77;
    }
    fusion_api api{get(dev), set, stats};
    init(api.info);
    for (int n : { 1, 3, 7, 31, 255, 257, 1025, 65539 }) {
        run(backend, api, n, ROUND, round_fusion);
    }
    for (auto mode : { KEEP_DOWN, SHARE_DOWN, TRANSPOSE }) {
        run(backend, api, 1025, mode, round_fusion);
    }
#ifdef ROUND_BF16_TEST_METAL
    const bool gelu_fusion = round_fusion && std::getenv("GGML_METAL_FUSION_ROUND_GELU_ERF_DISABLE") == nullptr;
#else
    const char * gelu_toggle = std::getenv("GGML_VK_FUSE_ROUND_GELU_ERF");
    const bool gelu_fusion = round_fusion && (!gelu_toggle || std::atoi(gelu_toggle) != 0);
    test_binary_rounding(backend, api, round_fusion, gelu_fusion);
    for (auto mode : { GELU_UNRETAINED, GELU_KEEP_STORED, GELU_SHARE_STORED }) {
        run(backend, api, 1025, mode, gelu_fusion);
    }
#endif
    for (int n : { int(kAllBf16Patterns), int(kAllBf16Patterns + 3) }) {
        for (auto mode : { GELU, KEEP_UP, KEEP_ACT, SILU, SHARE_UP, SHARE_ACT, TRANSPOSE_BF16, GELU_TANH }) {
            run(backend, api, n, mode, gelu_fusion);
        }
    }
    ggml_backend_free(backend);
}
