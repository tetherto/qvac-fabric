#pragma once

#include "llama.h"
#include "request.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <vector>

namespace flash {
constexpr int music_vocab      = 32768;
constexpr int codes_per_second = 25;
enum class Stage { plan, score, music };

inline void configure_language_device(const std::string &                 name,
                                      std::array<ggml_backend_dev_t, 2> & devices,
                                      llama_model_params &                mp,
                                      llama_context_params &              cp) {
    if (name.empty()) {
        return;
    }
    auto * device = ggml_backend_dev_by_name(name.c_str());
    if (!device) {
        throw std::runtime_error("Unknown device");
    }
    devices = { device, nullptr };
    if (ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        devices[0]      = nullptr;
        mp.n_gpu_layers = 0;
        cp.op_offload   = false;
        cp.offload_kqv  = false;
    }
    mp.devices = devices.data();
}

class Language {
    std::array<ggml_backend_dev_t, 2>                             devices{};
    std::unique_ptr<llama_model, decltype(&llama_model_free)>     model{ nullptr, llama_model_free };
    std::unique_ptr<llama_context, decltype(&llama_free)>         ctx{ nullptr, llama_free };
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler{ nullptr, llama_sampler_free };
    const llama_vocab *                                           vocab = nullptr;
    std::vector<llama_token_data>                                 candidates;
    llama_token                                                   first, end_chat, end_text;

    llama_token special(const std::string & text) const {
        const auto ids = encode(text);
        if (ids.size() != 1) {
            throw std::runtime_error("Missing Flash token " + text);
        }
        return ids.front();
    }

    void decode(llama_token * ids, int count) {
        while (count > 0) {
            int batch = std::min(count, int(llama_n_batch(ctx.get())));
            if (llama_decode(ctx.get(), llama_batch_get_one(ids, batch)) != 0) {
                throw std::runtime_error("Language model decode failed");
            }
            ids += batch;
            count -= batch;
        }
    }

    void begin(const std::string & prefix, Stage stage, int limit, uint32_t seed) {
        auto ids = encode(prefix);
        if (ids.empty() || ids.size() + limit > llama_n_ctx(ctx.get())) {
            throw std::runtime_error("Flash context exceeded. Shorten the score, lyrics or duration.");
        }
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        decode(ids.data(), int(ids.size()));
        const bool music = stage == Stage::music;
        sampler.reset(llama_sampler_chain_init(llama_sampler_chain_default_params()));
        if (stage != Stage::plan) {
            llama_sampler_chain_add(sampler.get(),
                                    llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), music ? 50 : 100,
                                                                 music ? 1.2f : 1.005f, 0, 0));
        }
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_k(music ? 100 : 30));
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_p(music ? 0.95f : 0.9f, 1));
        if (stage == Stage::score) {
            llama_sampler_chain_add(sampler.get(), llama_sampler_init_temp(0.7f));
        }
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_dist(seed));
    }

    llama_token next(bool music) {
        const float * logits = llama_get_logits_ith(ctx.get(), -1);
        if (!logits) {
            throw std::runtime_error("No LM logits");
        }
        candidates.clear();
        auto add = [&](int id) {
            if (std::isfinite(logits[id])) {
                candidates.push_back({ id, logits[id], 0 });
            }
        };
        if (music) {
            for (int i = first; i < first + music_vocab; ++i) {
                add(i);
            }
            add(end_chat);
            if (end_text != end_chat) {
                add(end_text);
            }
        } else {
            for (int i = 0; i < llama_vocab_n_tokens(vocab); ++i) {
                if (i < first || i >= first + music_vocab) {
                    add(i);
                }
            }
        }
        if (candidates.empty()) {
            throw std::runtime_error("No finite LM logits");
        }
        llama_token_data_array choices{ candidates.data(), candidates.size(), -1, false };
        llama_sampler_apply(sampler.get(), &choices);
        if (choices.selected < 0 || size_t(choices.selected) >= choices.size) {
            throw std::runtime_error("Flash sampling failed");
        }
        auto id = choices.data[choices.selected].id;
        llama_sampler_accept(sampler.get(), id);
        return id;
    }

  public:
    explicit Language(const Request & r) {
        auto mp = llama_model_default_params();
        auto cp = llama_context_default_params();
        configure_language_device(r.device, devices, mp, cp);
        model.reset(llama_model_load_from_file((r.models / "lm.gguf").string().c_str(), mp));
        if (!model) {
            throw std::runtime_error("Cannot load Flash language model");
        }
        vocab = llama_model_get_vocab(model.get());
        first = special("<|00000|>");
        if (special("<|32767|>") != first + music_vocab - 1 || special("<|01024|>") != first + 1024) {
            throw std::runtime_error("Invalid music vocabulary");
        }
        end_chat = special("<|im_end|>");
        end_text = special("<|endoftext|>");
        char loop[32];
        if (llama_model_meta_val_str(model.get(), "qwen35.loop.depth", loop, sizeof(loop)) < 1) {
            throw std::runtime_error("Expected loop-enabled Flash LM. Run convert_lm.py first.");
        }
        cp.n_ctx     = std::min(24576, llama_model_n_ctx_train(model.get()));
        cp.n_threads = cp.n_threads_batch = r.threads;
        cp.n_batch                        = 512;
        ctx.reset(llama_init_from_model(model.get(), cp));
        if (!ctx) {
            throw std::runtime_error("Cannot initialize language model");
        }
    }

    std::vector<llama_token> encode(const std::string & text) const {
        std::vector<llama_token> ids(text.size() + 8);
        int n = llama_tokenize(vocab, text.data(), int(text.size()), ids.data(), int(ids.size()), false, true);
        if (n < 0) {
            throw std::runtime_error("Cannot tokenize input");
        }
        ids.resize(n);
        return ids;
    }

    std::string generate_text(const std::string & prefix, Stage stage, uint32_t seed) {
        const int         limit = stage == Stage::plan ? 1024 : 8192;
        const std::string stop  = stage == Stage::plan ? "</think>" : "</abc>";
        begin(prefix, stage, limit, seed);
        std::string text;
        for (int i = 0; i < limit; ++i) {
            auto id = next(false);
            if (id == end_chat || id == end_text) {
                break;
            }
            char piece[1024];
            int  n = llama_token_to_piece(vocab, id, piece, sizeof(piece), 0, true);
            if (n < 0) {
                throw std::runtime_error("Invalid text token");
            }
            text.append(piece, n);
            const auto end = text.find(stop);
            if (end != std::string::npos) {
                return trim(text.substr(0, end));
            }
            decode(&id, 1);
        }
        throw std::runtime_error("Incomplete text stage, missing " + stop);
    }

    template <typename Sink> void music(const std::string & prefix, const Request & r, Sink emit) {
        int limit = codes_per_second * r.seconds;
        begin(prefix, Stage::music, limit, r.seed + 1);
        for (int i = 0; i < limit; ++i) {
            auto id = next(true);
            if (id == end_chat || id == end_text) {
                if (i < 2) {
                    throw std::runtime_error("No music generated");
                }
                return;
            }
            emit(id - first);
            if (i + 1 < limit) {
                decode(&id, 1);
            }
        }
    }
};
}  // namespace flash
