#pragma once

#include "ggml-backend.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace tts_cpp {

// Raw backend transfers do not convert the source to the destination type.
template<class T>
size_t host_tensor_count(const ggml_tensor * tensor) {
    static_assert(std::is_same_v<T, int32_t> || std::is_same_v<T, float>);
    constexpr auto expected = std::is_same_v<T, int32_t> ? GGML_TYPE_I32 : GGML_TYPE_F32;
    if (!tensor || tensor->type != expected) {
        throw std::runtime_error(std::string("expected ") + ggml_type_name(expected) +
                                 " tensor: " + (tensor ? tensor->name : "<missing>"));
    }
    size_t count = 1;
    const size_t limit = std::vector<T>().max_size();
    for (int64_t dim : tensor->ne) {
        if (dim <= 0 || static_cast<uint64_t>(dim) > limit / count) {
            throw std::runtime_error(std::string("invalid tensor size: ") + tensor->name);
        }
        count *= static_cast<size_t>(dim);
    }
    if (!ggml_is_contiguous(tensor) || ggml_nbytes(tensor) != count * sizeof(T)) {
        throw std::runtime_error(std::string("invalid tensor layout: ") + tensor->name);
    }
    return count;
}

template<class T>
void read_host_tensor(const ggml_tensor * tensor, std::vector<T> & out, bool metadata_only = false) {
    out.resize(host_tensor_count<T>(tensor));
    if (!metadata_only) {
        ggml_backend_tensor_get(tensor, out.data(), 0, out.size() * sizeof(T));
    }
}

} // namespace tts_cpp
