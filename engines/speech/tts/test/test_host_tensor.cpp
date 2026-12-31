#include "host_tensor.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"

#include <cstdio>

template<class T>
static bool rejected(const ggml_tensor * tensor, bool measure) {
    std::vector<T> out = {42};
    try {
        tts_cpp::read_host_tensor(tensor, out, measure);
    } catch (const std::runtime_error &) {
        return out == std::vector<T>{42};
    }
    return false;
}

int main() {
    ggml_context * ctx = ggml_init({4096, nullptr, true});
    ggml_tensor * index = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
    ggml_tensor * weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
    ggml_tensor * wide = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 4);
    auto buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
    if (!buffer) {
        ggml_free(ctx);
        return 1;
    }
    const std::vector<int32_t> ids = {3, 5, 7, 9};
    const std::vector<float> values = {0.5f, 1.0f, 1.5f, 2.0f};
    ggml_backend_tensor_set(index, ids.data(), 0, ids.size() * sizeof(int32_t));
    ggml_backend_tensor_set(weight, values.data(), 0, values.size() * sizeof(float));
    std::vector<int32_t> index_out;
    std::vector<float> weight_out;
    tts_cpp::read_host_tensor(index, index_out);
    tts_cpp::read_host_tensor(weight, weight_out);
    bool ok = index_out == ids && weight_out == values;
    ggml_tensor strided = *index;
    strided.nb[0] *= 2;
    ggml_tensor oversized = *index;
    oversized.ne[1] = INT64_MAX;
    for (bool measure : {false, true}) {
        ok = ok && rejected<int32_t>(wide, measure) && rejected<float>(wide, measure) &&
             rejected<int32_t>(weight, measure) && rejected<float>(index, measure) &&
             rejected<int32_t>(&strided, measure) && rejected<int32_t>(&oversized, measure);
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    if (!ok) std::fprintf(stderr, "host tensor validation failed\n");
    return ok ? 0 : 1;
}
