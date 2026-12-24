#include "ggml-cpp.h"
#include "upstream/dit.h"

#include <cstdlib>
#include <iostream>

namespace {
constexpr int channels = 64;

bool check(ggml_backend_t backend, int frames, int taps, bool use_ssm, int planes = 1) {
    ggml_context_ptr ctx(ggml_init({ 2 * 1024 * 1024, nullptr, true }));
    auto *           x     = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, channels, frames);
    auto *           w     = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, channels, taps, planes);
    auto *           zeros = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, channels * (taps - 1));
    auto *           y     = dit_convolution(ctx.get(), x, w, taps, zeros, use_ssm);
    if ((y->src[0]->op == GGML_OP_SSM_CONV) != (use_ssm && taps == 4 && planes == 1)) {
        return false;
    }
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, y);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) {
        return false;
    }
    std::vector<float> data(channels * frames), weights(channels * taps * planes, 7.0f);
    for (int i = 0; i < channels * frames; ++i) {
        data[i] = float(i % 31 - 15) / 16;
    }
    for (int i = 0; i < channels * taps; ++i) {
        weights[i] = float(i % 17 - 8) / 8;
    }
    ggml_backend_tensor_set(x, data.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(w, weights.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_memset(zeros, 0, 0, ggml_nbytes(zeros));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        return false;
    }
    std::vector<float> result(data.size());
    ggml_backend_tensor_get(y, result.data(), 0, ggml_nbytes(y));
    for (int i = 0; i < channels * frames; ++i) {
        float sum = 0;
        for (int tap = 0; tap < taps; ++tap) {
            const int source = i - (taps - 1 - tap) * channels;
            if (source >= 0) {
                sum += data[source] * weights[tap * channels + i % channels];
            }
        }
        if (!(std::abs(result[i] - sum / (1.0f + std::exp(-sum))) < 1e-5f)) {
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
    if (!backend || !(check(backend.get(), 1, 4, true) && check(backend.get(), 37, 4, true) &&
                      check(backend.get(), 11, 3, true) && check(backend.get(), 37, 4, false) &&
                      check(backend.get(), 37, 4, true, 2))) {
        std::cerr << "Flash regression on " << device << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
