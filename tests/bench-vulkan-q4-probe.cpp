#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-vulkan.h"
#include "q4-probe.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <random>
#include <string>
#include <vector>

using namespace q4_probe;

static constexpr int rounds = 7;
static constexpr int samples = 9;
static constexpr unsigned seed = 7002;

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

struct projection {
    ggml_backend_t gpu;
    ggml_context * ctx;
    ggml_cgraph * graph;
    ggml_tensor * dest;
    ggml_backend_buffer_t buffer;
    std::vector<char> reference;
    std::vector<char> actual;

    projection(ggml_backend_t backend, shape s) : gpu(backend) {
        ctx = ggml_init({8u << 20, nullptr, true});
        auto w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, s.depth, s.rows);
        auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.depth, columns);
        dest = ggml_mul_mat(ctx, w, x);
        GGML_ASSERT(ggml_prec_set_acc(dest, GGML_PREC_F32));
        GGML_ASSERT(ggml_backend_supports_op(gpu, dest));
        graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, dest);
        buffer = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        GGML_ASSERT(buffer);
        initialize(w, seed);
        initialize(x, seed + 1);
        actual.resize(ggml_nbytes(dest));
    }

    ~projection() {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }

    void compute() {
        GGML_ASSERT(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS);
    }

    void read() {
        ggml_backend_tensor_get(dest, actual.data(), 0, actual.size());
        if (reference.empty()) {
            reference = actual;
        }
        GGML_ASSERT(reference == actual);
    }

    void measure(const trial & t, int round) {
        const std::string selection(count, t.code);
        GGML_ASSERT(setenv(env, selection.c_str(), 1) == 0);
        std::fprintf(stderr, "START %c %d\n", t.code, round);
        compute();
        if (round >= 0) {
            for (int i = 0; i < samples; ++i) {
                compute();
            }
        }
        read();
        std::fprintf(stderr, "MATCH %c %d\n", t.code, round);
    }
};

static void sweep(ggml_backend_t gpu, shape s) {
    projection p(gpu, s);
    std::vector<trial> order(std::begin(trials), std::end(trials));
    std::mt19937 rng(seed);
    for (int round = -1; round < rounds; ++round) {
        std::fprintf(stderr, "SHAPE %d %d\n", s.rows, s.depth);
        for (const auto & t : order) {
            std::fprintf(stderr, "MODE %c %d %u %u %u\n", t.code, int(t.mode), t.rows, t.cols, t.panel_mib);
            p.measure(t, round);
        }
        std::shuffle(order.begin(), order.end(), rng);
    }
}

int main() {
    auto gpu = ggml_backend_vk_init(0);
    GGML_ASSERT(gpu);
    for (const auto & s : projections) {
        sweep(gpu, s);
    }
    ggml_backend_free(gpu);
    return 0;
}
