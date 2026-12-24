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

template <class T> bool retained(Dit & m, ggml_tensor * input, const std::vector<T> & expected) {
    if (!(input->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        ggml_backend_sched_get_tensor_backend(m.sched, input) != m.backends.backend ||
        ggml_nbytes(input) != expected.size() * sizeof(T)) {
        return false;
    }
    std::vector<T> actual(expected.size());
    ggml_backend_tensor_get(input, actual.data(), 0, ggml_nbytes(input));
    return actual == expected;
}

bool check_window(Dit & m, int size, int window) {
    DitCondition c{};
    c.source.assign(size, float(window + 1));
    c.prompt.assign(size, float(window + 2));
    c.lyric.assign(size, float(window + 3));
    c.mask.assign(size, window + 4);
    c.marks.assign(size, window + 5);
    c.codes.assign(size, window + 6);
    std::vector<int32_t> positions(size), reverse(size);
    for (int i = 0; i < size; ++i) {
        positions[i] = i;
        reverse[i]   = size - 1 - i;
    }
    std::vector<float> data(size);
    for (int step = 0; step < 32; ++step) {
        dit_upload_condition(&m, c, size);
        std::fill(data.begin(), data.end(), float(step));
        ggml_backend_tensor_set(m.in_value, data.data(), 0, ggml_nbytes(m.in_value));
        if (!c.uploaded || ggml_backend_sched_graph_compute(m.sched, m.graph) != GGML_STATUS_SUCCESS) {
            return false;
        }
        if (!retained(m, m.in_source, c.source) || !retained(m, m.in_prompt, c.prompt) ||
            !retained(m, m.in_lyric, c.lyric) || !retained(m, m.in_mask, c.mask) || !retained(m, m.in_marks, c.marks) ||
            !retained(m, m.in_codes, c.codes) || !retained(m, m.in_positions, positions) ||
            !retained(m, m.in_reverse, reverse)) {
            return false;
        }
        ggml_backend_tensor_get(m.velocity, data.data(), 0, ggml_nbytes(m.velocity));
        const float expected = float(step + 6 * window + 21 + size - 1);
        if (!std::all_of(data.begin(), data.end(), [=](float x) { return x == expected; })) {
            return false;
        }
    }
    return true;
}

bool check_graph(Dit & m, int size) {
    ggml_context_ptr ctx(ggml_init({ 2 * 1024 * 1024, nullptr, true }));
    auto             input = [&](ggml_type type) {
        auto * tensor = ggml_new_tensor_1d(ctx.get(), type, size);
        ggml_set_input(tensor);
        return tensor;
    };
    m.in_value     = input(GGML_TYPE_F32);
    m.in_source    = input(GGML_TYPE_F32);
    m.in_prompt    = input(GGML_TYPE_F32);
    m.in_lyric     = input(GGML_TYPE_F32);
    m.in_mask      = input(GGML_TYPE_I32);
    m.in_marks     = input(GGML_TYPE_I32);
    m.in_codes     = input(GGML_TYPE_I32);
    m.in_positions = input(GGML_TYPE_I32);
    m.in_reverse   = input(GGML_TYPE_I32);
    dit_retain_condition(&m);

    auto * sum = ggml_add(ctx.get(), m.in_source, m.in_prompt);
    sum        = ggml_add(ctx.get(), sum, m.in_lyric);
    for (auto * ids : { m.in_mask, m.in_marks, m.in_codes, m.in_positions, m.in_reverse }) {
        sum = ggml_add(ctx.get(), sum, ggml_cast(ctx.get(), ids, GGML_TYPE_F32));
    }
    m.velocity = ggml_add(ctx.get(), sum, m.in_value);
    ggml_set_output(m.velocity);
    m.graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(m.graph, m.velocity);
    const bool ok =
        ggml_backend_sched_alloc_graph(m.sched, m.graph) && check_window(m, size, 1) && check_window(m, size, 7);
    ggml_backend_sched_reset(m.sched);
    return ok;
}

bool check(ggml_backend_t backend) {
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!cpu) {
        return false;
    }
    const bool on_gpu = ggml_backend_dev_type(ggml_backend_get_device(backend)) != GGML_BACKEND_DEVICE_TYPE_CPU;
    Dit        m{};
    m.backends = { backend, on_gpu ? cpu.get() : backend, on_gpu };
    ggml_backend_sched_ptr sched(backend_sched_new(m.backends, 128));
    m.sched              = sched.get();
    m.resident_condition = true;
    return check_graph(m, width) && check_graph(m, width / 2);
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
