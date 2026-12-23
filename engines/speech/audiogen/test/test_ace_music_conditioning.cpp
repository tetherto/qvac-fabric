#include "ggml-cpp.h"
#include "upstream/dit.h"

#include <cstdlib>
#include <iostream>

namespace {
constexpr int width = 512;

bool check_upload(ggml_backend_t backend, bool resident) {
    ggml_context_ptr ctx(ggml_init({ 2 * 1024 * 1024, nullptr, true }));
    Dit              model{};
    model.resident_condition = resident;
    model.in_source          = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, width);
    model.in_prompt          = ggml_dup_tensor(ctx.get(), model.in_source);
    model.in_lyric           = ggml_dup_tensor(ctx.get(), model.in_source);
    model.in_mask            = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, width);
    model.in_marks           = ggml_dup_tensor(ctx.get(), model.in_mask);
    model.in_codes           = ggml_dup_tensor(ctx.get(), model.in_mask);
    model.in_positions       = ggml_dup_tensor(ctx.get(), model.in_mask);
    model.in_reverse         = ggml_dup_tensor(ctx.get(), model.in_mask);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) {
        return false;
    }
    for (int window : { 1, 7 }) {
        DitCondition c{};
        c.source.resize(width);
        c.prompt.resize(width);
        c.lyric.resize(width);
        c.mask.resize(width);
        c.marks.resize(width);
        c.codes.assign(width, window);
        dit_upload_condition(&model, c, width);
        c.codes.front() = -1;
        dit_upload_condition(&model, c, width);
        int32_t code = 0;
        ggml_backend_tensor_get(model.in_codes, &code, 0, sizeof(code));
        if (code != (resident ? window : -1)) {
            return false;
        }
    }
    return true;
}

bool check(ggml_backend_t backend) {
    ggml_context_ptr ctx(ggml_init({ 2 * 1024 * 1024, nullptr, true }));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!cpu) {
        return false;
    }
    const bool on_gpu = ggml_backend_dev_type(ggml_backend_get_device(backend)) != GGML_BACKEND_DEVICE_TYPE_CPU;
    ggml_backend_sched_ptr sched(backend_sched_new({ backend, on_gpu ? cpu.get() : backend, on_gpu }, 128));
    auto *                 fixed    = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, width);
    auto *                 changing = ggml_dup_tensor(ctx.get(), fixed);
    ggml_set_input(fixed);
    ggml_set_input(changing);
    dit_retain_input(sched.get(), backend, fixed);
    auto * result = ggml_add(ctx.get(), ggml_scale(ctx.get(), fixed, 2.0f), changing);
    ggml_set_output(result);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, result);
    if (!ggml_backend_sched_alloc_graph(sched.get(), graph) ||
        ggml_backend_sched_get_tensor_backend(sched.get(), fixed) != backend) {
        return false;
    }
    std::vector<float> data(width);
    for (int window : { 1, 7 }) {
        std::fill(data.begin(), data.end(), float(window));
        ggml_backend_tensor_set(fixed, data.data(), 0, ggml_nbytes(fixed));
        for (int step = 0; step < 32; ++step) {
            std::fill(data.begin(), data.end(), float(step));
            ggml_backend_tensor_set(changing, data.data(), 0, ggml_nbytes(changing));
            if (ggml_backend_sched_graph_compute(sched.get(), graph) != GGML_STATUS_SUCCESS) {
                return false;
            }
            ggml_backend_tensor_get(result, data.data(), 0, ggml_nbytes(result));
            if (!std::all_of(data.begin(), data.end(), [=](float x) { return x == 2 * window + step; })) {
                return false;
            }
        }
    }
    return true;
}
}  // namespace

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    const char *     device = argc > 1 ? argv[1] : "CPU";
    ggml_backend_ptr backend(ggml_backend_init_by_name(device, nullptr));
    if (!backend || !check(backend.get()) || !check_upload(backend.get(), true) ||
        !check_upload(backend.get(), false)) {
        std::cerr << "Flash regression on " << device << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
