#pragma once

#include "ggml.h"
#include "timeline.h"

#include <limits>

namespace flash {
struct DecoderLayout {
    int latents, samples, chunk, overlap, fft, hop;

    bool valid() const {
        return latents == latent_width && samples == frames_per_code && fft == 4096 && hop == 480 &&
               chunk > 0 && chunk <= window && overlap >= 0 && overlap < chunk;
    }
};

inline bool valid_silence(const ggml_tensor * tensor) {
    return tensor && tensor->type == GGML_TYPE_F32 && tensor->ne[0] == latent_width && tensor->ne[1] > 0 &&
           tensor->ne[1] <= std::numeric_limits<int>::max() && tensor->ne[2] == 1 && tensor->ne[3] == 1;
}
}
