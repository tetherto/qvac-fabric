#include "../src/flash/language.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>

namespace {
constexpr int skipped_visit = 24;
constexpr int suffix = 32;
constexpr int last_layer = 39;

bool finite_input(llama_context * ctx, int layer, int width) {
    const float * row = llama_get_embeddings_layer_inp(ctx, layer);
    return row && std::all_of(row, row + width, [](float x) { return std::isfinite(x); });
}

bool check_positions(llama_model * model, llama_context * ctx) {
    for (int layer : { skipped_visit, suffix, last_layer }) {
        llama_set_embeddings_layer_inp(ctx, layer, true);
    }
    llama_token token = 1;
    llama_pos pos = llama_model_n_ctx_train(model) - 1;
    auto batch = llama_batch_get_one(&token, 1);
    batch.pos = &pos;
    if (llama_decode(ctx, batch) != 0) {
        return false;
    }
    const int width = llama_model_n_embd(model);
    for (int layer : { skipped_visit, suffix, last_layer }) {
        if (!finite_input(ctx, layer, width)) {
            return false;
        }
    }
    const auto * skipped = llama_get_embeddings_layer_inp(ctx, skipped_visit);
    if (!std::equal(skipped, skipped + width, llama_get_embeddings_layer_inp(ctx, suffix))) {
        return false;
    }
    ++pos;
    return llama_decode(ctx, batch) == -1;
}

bool run(const char * path) {
    auto mp = llama_model_default_params();
    auto                              cp = llama_context_default_params();
    std::array<ggml_backend_dev_t, 2> devices{};
    flash::configure_language_device("CPU", devices, mp, cp);
    if (!mp.devices || mp.devices[0] || mp.n_gpu_layers != 0 || cp.op_offload || cp.offload_kqv) {
        return false;
    }
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(path, mp),
                                                                    llama_model_free);
    char                                                      loop[32];
    if (!model || llama_model_n_layer(model.get()) != last_layer + 1 ||
        llama_model_meta_val_str(model.get(), "qwen35.loop.depth", loop, sizeof(loop)) < 1) {
        return false;
    }
    cp.n_ctx = 512;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
    return ctx && check_positions(model.get(), ctx.get());
}
}

int main() {
    const char * path = std::getenv("ACE_MUSIC_FLASH_LM");
    if (!path || !*path) {
        std::fprintf(stderr, "Set ACE_MUSIC_FLASH_LM to the converted Flash lm.gguf\n");
        return 77;
    }
    llama_backend_init();
    const bool ok = run(path);
    llama_backend_free();
    return ok ? 0 : 1;
}
