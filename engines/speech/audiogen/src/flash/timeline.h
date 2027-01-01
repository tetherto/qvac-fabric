#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace flash {
constexpr int frames_per_code = 1920;
constexpr int channels        = 2;
constexpr int sample_rate     = 48000;
constexpr int latent_width    = 128;
constexpr int overlap         = 256;
constexpr int window          = 768;

// Only the last 256 codes may be revised by the next diffusion pass.
class Timeline {
    std::vector<float> pending;
  public:
    std::vector<int32_t> codes;
    std::vector<float>   reference;

    template <typename Sink>
    void accept(const std::vector<float> & latent, std::vector<float> & pcm, bool final, Sink publish) {
        const size_t size = codes.size();
        if ((!final && size != window) || size > window || size < 2 || latent.size() != size * latent_width ||
            pcm.size() != size * frames_per_code * channels || pending.size() > pcm.size()) {
            throw std::runtime_error("Invalid Flash window");
        }
        auto valid = [](float x) {
            return std::isfinite(x);
        };
        if (!std::all_of(latent.begin(), latent.end(), valid) || !std::all_of(pcm.begin(), pcm.end(), valid)) {
            throw std::runtime_error("Non-finite Flash output");
        }
        for (size_t i = 0; i < pending.size(); ++i) {
            float weight = float(i / channels) / float(pending.size() / channels - 1);
            pcm[i]       = (1 - weight) * pending[i] + weight * pcm[i];
        }
        size_t keep  = final ? 0 : overlap;
        size_t count = (size - keep) * frames_per_code * channels;
        publish(pcm.data(), count);
        pending.assign(pcm.begin() + count, pcm.end());
        reference.assign(latent.end() - keep * latent_width, latent.end());
        codes.erase(codes.begin(), codes.end() - keep);
    }

    template <typename Sink> void finish(Sink publish) {
        if (codes.size() * frames_per_code * channels != pending.size()) {
            throw std::runtime_error("Unrendered music tokens");
        }
        if (!pending.empty()) {
            publish(pending.data(), pending.size());
        }
        pending.clear();
        codes.clear();
        reference.clear();
    }
};
}  // namespace flash
