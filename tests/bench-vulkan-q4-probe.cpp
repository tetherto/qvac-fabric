#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-vulkan.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <vector>

constexpr int columns = 7329;
constexpr int warmup = 5;
constexpr int samples = 31;
constexpr unsigned seed = 7002;

static void initialize(ggml_tensor * t, unsigned state) {
    std::vector<float> f(ggml_nelements(t));
    for (auto & x : f) {
        state = state * 1664525u + 1013904223u;
        x = float(int(state >> 16) - 32768) / 32768.f;
    }
    std::vector<char> packed(ggml_nbytes(t));
    GGML_ASSERT(ggml_quantize_chunk(t->type, f.data(), packed.data(), 0, ggml_nrows(t), t->ne[0], nullptr) == packed.size());
    ggml_backend_tensor_set(t, packed.data(), 0, packed.size());
}

static double measure(ggml_backend_t gpu, ggml_cgraph * graph, int discard = warmup, int count = samples) {
    using clock = std::chrono::steady_clock;
    std::vector<double> times;
    for (int i = -discard; i < count; ++i) {
        const auto start = clock::now();
        GGML_ASSERT(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS);
        if (i >= 0) {
            times.push_back(std::chrono::duration<double, std::micro>(clock::now() - start).count());
        }
    }
    std::sort(times.begin(), times.end());
    return times[count / 2];
}

static void projection(ggml_backend_t gpu, int rows, int depth, std::ofstream & out) {
    auto ctx = ggml_init({8u << 20, nullptr, true});
    auto w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, depth, rows);
    auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, depth, columns);
    auto dest = ggml_mul_mat(ctx, w, x);
    GGML_ASSERT(ggml_prec_set_acc(dest, GGML_PREC_F32));
    GGML_ASSERT(ggml_backend_supports_op(gpu, dest));
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, dest);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    GGML_ASSERT(buffer);
    initialize(w, seed);
    initialize(x, seed + 1);
    std::printf("%d,%d,%.3f\n", rows, depth, measure(gpu, graph));
    std::vector<char> bytes(ggml_nbytes(dest));
    ggml_backend_tensor_get(dest, bytes.data(), 0, bytes.size());
    GGML_ASSERT(out.write(bytes.data(), bytes.size()));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

static void mask_rows(ggml_tensor * mask) {
    constexpr int registers = 3;
    constexpr float bias = -3.f;
    std::vector<ggml_fp16_t> data(ggml_nelements(mask));
    for (int row = 1; row <= ggml_nrows(mask); ++row) {
        std::fill_n(data.data() + row * columns - registers, registers, ggml_fp32_to_fp16(bias));
    }
    ggml_backend_tensor_set(mask, data.data(), 0, ggml_nbytes(mask));
}

static void sweep(ggml_backend_t gpu, ggml_cgraph * graph, ggml_tensor * dest, bool masked,
                  const std::vector<char> & reference) {
    constexpr int rounds = 7;
    constexpr int discarded = 2;
    constexpr int measured = 9;
    std::mt19937 order(seed);
    std::string trials = "0123456789abcdef";
    std::vector<char> bytes(reference.size());
    for (int round = 0; round <= rounds; ++round) {
        std::shuffle(trials.begin(), trials.end(), order);
        for (char code : trials) {
            GGML_ASSERT(setenv("DFLOW_FA_TRIAL", std::string(2, code).c_str(), 1) == 0);
            const double us = measure(gpu, graph, discarded, measured);
            ggml_backend_tensor_get(dest, bytes.data(), 0, bytes.size());
            GGML_ASSERT(bytes == reference);
            std::printf("trial,%d,%d,%c,%.3f\n", int(masked), round, code, us);
        }
    }
}

static void attention(ggml_backend_t gpu, bool masked, std::ofstream & out, bool trials) {
    constexpr int width = 128;
    constexpr int heads = 18;
    constexpr int alignment = 32;
    constexpr int rows = (columns + alignment - 1) / alignment * alignment;
    auto ctx = ggml_init({8u << 20, nullptr, true});
    auto q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, columns, heads);
    auto k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, width, columns, heads);
    auto v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, width, columns, heads);
    auto mask = masked ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, columns, rows) : nullptr;
    auto dest = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.f / std::sqrt(float(width)), 0.f, 0.f);
    GGML_ASSERT(ggml_prec_set_acc(dest, GGML_PREC_F32));
    GGML_ASSERT(ggml_backend_supports_op(gpu, dest));
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, dest);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    GGML_ASSERT(buffer);
    initialize(q, seed);
    initialize(k, seed + 1);
    initialize(v, seed + 2);
    if (mask) mask_rows(mask);
    GGML_ASSERT(setenv("DFLOW_FA_TRIAL", "00", 1) == 0);
    std::printf("attention,%d,%.3f\n", int(masked), measure(gpu, graph));
    std::vector<char> bytes(ggml_nbytes(dest));
    ggml_backend_tensor_get(dest, bytes.data(), 0, bytes.size());
    GGML_ASSERT(out.write(bytes.data(), bytes.size()));
    if (trials) sweep(gpu, graph, dest, masked, bytes);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 2 || argc == 3);
    std::ofstream out(argv[1], std::ios::binary);
    GGML_ASSERT(out);
    auto gpu = ggml_backend_vk_init(0);
    GGML_ASSERT(gpu);
    std::puts("m,k,median_us");
    projection(gpu, 2304, 2304, out);
    projection(gpu, 2304, 9216, out);
    projection(gpu, 6912, 2304, out);
    projection(gpu, 9216, 2304, out);
    const bool trials = argc == 3 && std::string(argv[2]) == "--sweep";
    attention(gpu, false, out, trials);
    attention(gpu, true, out, trials);
    out.close();
    GGML_ASSERT(out);
    ggml_backend_free(gpu);
    return 0;
}
