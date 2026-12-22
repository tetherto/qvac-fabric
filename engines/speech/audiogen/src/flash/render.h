#pragma once

#include "language.h"
#include "timeline.h"
#include "upstream/audio-decoder.h"
#include "upstream/dit-generate.h"

#include <chrono>

namespace flash {
class Renderer {
    Dit                          dit{};
    AudioDecoder                 decoder{};
    DitRequest                   request{};
    Timeline                     timeline;
    double                       diffusion_time = 0, decoder_time = 0;

    std::vector<float> condition(const DitTower &             tower,
                                 const ggml_fp16_t *          table,
                                 const char *                 name,
                                 const std::vector<int32_t> & ids,
                                 size_t                       limit) {
        auto * tensor = ggml_get_tensor(dit.file.meta, name);
        if (!tensor || !table || tensor->type != GGML_TYPE_F16 || tensor->ne[0] != tower.hidden || ids.empty() ||
            ids.size() > limit ||
            std::any_of(ids.begin(), ids.end(), [&](int32_t id) { return id < 0 || id >= tensor->ne[1]; })) {
            throw std::runtime_error(std::string("Invalid or overlong DiT condition: ") + name);
        }
        return dit_encode_text(&dit, tower, table, ids.data(), int(ids.size()));
    }

    template <typename Sink> void render(bool final, Sink emit) {
        request.music_tokens = timeline.codes;
        request.reference    = timeline.reference;
        request.redo         = request.reference.empty() ? 0 : 16;
        using Clock          = std::chrono::steady_clock;
        const auto start     = Clock::now();
        auto       latent    = dit_generate(&dit, request);
        const auto split     = Clock::now();
        diffusion_time += std::chrono::duration<double>(split - start).count();
        auto pcm = audio_decoder_decode(&decoder, latent.data(), int(timeline.codes.size()), 0, false);
        decoder_time += std::chrono::duration<double>(Clock::now() - split).count();
        timeline.accept(latent, pcm, final, emit);
    }

  public:
    double diffusion_seconds() const { return diffusion_time; }

    double decoder_seconds() const { return decoder_time; }



    explicit Renderer(const Request & r) {
        dit_load(&dit, (r.models / "dit.gguf").string().c_str());
        try {
            audio_decoder_load(&decoder, (r.models / "decoder.gguf").string().c_str());
        } catch (...) {
            dit_free(&dit);
            throw;
        }
        request.seed         = r.seed;
        request.steps        = 16;
        request.sampler      = "midpoint";
        request.full_context = false;
    }

    Renderer(const Renderer &)             = delete;
    Renderer & operator=(const Renderer &) = delete;

    ~Renderer() {
        audio_decoder_free(&decoder);
        dit_free(&dit);
    }

    void prepare(const std::vector<int32_t> & prompt, const std::vector<int32_t> & lyrics) {
        request.prompt = condition(dit.prompt, dit.prompt_embed, "prompt.embed", prompt, 512);
        request.lyric  = condition(dit.lyric, dit.lyric_embed, "lyric.embed", lyrics, 2048);
    }

    template <typename Sink> void push(int code, Sink emit) {
        if (code < 0 || code >= music_vocab) {
            throw std::runtime_error("Invalid music token");
        }
        timeline.codes.push_back(code);
        if (timeline.codes.size() == window) {
            render(false, emit);
        }
    }

    template <typename Sink> void finish(Sink emit) {
        if (timeline.codes.size() > timeline.reference.size() / latent_width) {
            render(true, emit);
        }
        timeline.finish(emit);
    }
};
}  // namespace flash
