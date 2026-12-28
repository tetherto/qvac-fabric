#include "ggml-cpp.h"
#include "upstream/dit.h"

#include <cstdlib>
#include <iostream>

namespace {
bool check(ggml_backend_t backend, int width) {
    constexpr int    rows = 6;
    ggml_context_ptr ctx(ggml_init({ 2 * 1024 * 1024, nullptr, true }));
    auto *           x         = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, width, 3, rows / 3);
    auto *           graph     = ggml_new_graph(ctx.get());
    auto *           original  = dit_normalize_heads(ctx.get(), x, false);
    auto *           optimized = dit_normalize_heads(ctx.get(), x, true);
    ggml_build_forward_expand(graph, original);
    ggml_build_forward_expand(graph, optimized);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) {
        return false;
    }
    constexpr float    scales[rows] = { 0, 1e-8f, 1e-4f, 0.1f, 1, 100 };
    std::vector<float> data(width * rows);
    for (int i = 0; i < width * rows; ++i) {
        data[i] = scales[i / width] * float(i % 17 - 8);
    }
    ggml_backend_tensor_set(x, data.data(), 0, ggml_nbytes(x));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        return false;
    }
    std::vector<float> baseline(data.size()), result(data.size());
    ggml_backend_tensor_get(original, baseline.data(), 0, ggml_nbytes(original));
    ggml_backend_tensor_get(optimized, result.data(), 0, ggml_nbytes(optimized));
    for (int i = 0; i < width * rows; ++i) {
        if (!(std::abs(result[i] - baseline[i]) < 1e-6f)) {
            return false;
        }
    }
    return true;
}
}  // namespace

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    const char *     device = argc > 1 ? argv[1] : "CPU";
    ggml_backend_ptr backend(ggml_backend_init_by_name(device, nullptr));
    if (!backend || !(check(backend.get(), 128) && check(backend.get(), 64))) {
        std::cerr << "Flash regression on " << device << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
