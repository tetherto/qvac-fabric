#pragma once
#include "output-file.h"
#include "timeline.h"

#include <cstring>
#include <filesystem>
#include <optional>

namespace flash {
// Preserve the decoder's float samples, including peaks above full scale.
// Refresh RIFF, fact and data lengths after every published window.
class Wave {
    OutputFile           out;
    uint32_t             bytes  = 0;
    static constexpr int stride = 4 * channels;

    void write32(uint32_t v) {
        for (int i = 0; i < 4; ++i) {
            const auto byte = static_cast<unsigned char>(v >> (8 * i));
            out.write(&byte, 1);
        }
    }

  public:
    float  peak       = 0;
    size_t over_range = 0;

    double seconds() const { return double(bytes) / (stride * sample_rate); }

    explicit Wave(const std::filesystem::path & path) : out(path) {
        out.write("RIFF", 4);
        write32(48);
        out.write("WAVEfmt ", 8);
        write32(16);
        write32(3 | (channels << 16));
        write32(sample_rate);
        write32(sample_rate * stride);
        write32(stride | (32 << 16));
        out.write("fact", 4);
        write32(4);
        write32(0);
        out.write("data", 4);
        write32(0);
    }

    void append(const float * pcm, size_t count) {
        static_assert(sizeof(float) == 4);
        std::vector<char> block(count * 4);
        for (size_t i = 0; i < count; ++i) {
            peak = std::max(peak, std::abs(pcm[i]));
            over_range += std::abs(pcm[i]) > 1.0f;
            uint32_t value;
            std::memcpy(&value, pcm + i, sizeof(value));
            for (int j = 0; j < 4; ++j) {
                block[4 * i + j] = static_cast<char>(value >> (8 * j));
            }
        }
        out.write(block.data(), block.size());
        bytes += uint32_t(block.size());
        out.seek(4);
        write32(48 + bytes);
        out.seek(44);
        write32(bytes / stride);
        out.seek(52);
        write32(bytes);
        out.seek(0, SEEK_END);
        out.publish();
    }
};

struct Outputs {
    Wave                      wave;
    OutputFile                plan;
    OutputFile                codes;
    std::optional<OutputFile> abc;

    Outputs(const std::filesystem::path & path, bool with_abc) :
        wave(path),
        plan(path, ".plan"),
        codes(path, ".codes") {
        if (with_abc) {
            abc.emplace(path, ".abc");
        }
    }
};
}  // namespace flash
