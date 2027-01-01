#pragma once

#include "dr_wav.h"

#include <algorithm>
#include <limits>
#include <vector>

namespace tts_wav {

inline bool decode_mono(drwav & wav, std::vector<float> & samples) {
    const size_t channels = wav.channels;
    const drwav_uint64 frames = wav.totalPCMFrameCount;
    // Downstream feature extraction uses int sample counts. Never allocate
    // from an RF64 frame count before decoding the corresponding audio.
    if (!channels || !wav.sampleRate || wav.sampleRate > std::numeric_limits<int>::max() ||
        !wav.bitsPerSample || !frames ||
        frames > std::numeric_limits<int>::max() || frames > samples.max_size()) {
        return false;
    }

    constexpr size_t block_samples = 16384;
    const size_t block_frames = std::max<size_t>(1, block_samples / channels);
    std::vector<float> block(block_frames * channels);
    std::vector<float> mono;
    while (mono.size() < frames) {
        const size_t count = std::min(block_frames, static_cast<size_t>(frames) - mono.size());
        if (drwav_read_pcm_frames_f32(&wav, count, block.data()) != count) {
            return false;
        }
        for (size_t i = 0; i < count; ++i) {
            float sum = 0;
            for (size_t c = 0; c < channels; ++c) {
                sum += block[i * channels + c];
            }
            mono.push_back(sum / static_cast<float>(channels));
        }
    }
    samples.swap(mono);
    return true;
}

} // namespace tts_wav
