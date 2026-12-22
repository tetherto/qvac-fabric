#include "render.h"
#include "wave.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>

namespace {
using namespace flash;


void write_text(const fs::path & path, const std::string & text) {
    std::ofstream file;
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.open(path);
    file << text << '\n';
    file.close();
}

void generate(const Request & r) {
    using Clock  = std::chrono::steady_clock;
    auto start   = Clock::now();
    auto elapsed = [&] {
        return std::chrono::duration<double>(Clock::now() - start).count();
    };
    for (auto name : { "lm.gguf", "dit.gguf", "decoder.gguf" }) {
        if (!fs::is_regular_file(r.models / name)) {
            throw std::runtime_error("Missing " + (r.models / name).string());
        }
    }
    auto path = r.output.string();
    for (auto suffix : { "", ".plan", ".abc", ".codes" }) {
        if (fs::exists(path + suffix)) {
            throw std::runtime_error("Output exists: " + path + suffix);
        }
    }
    backend_load();
    llama_log_set(
        [](ggml_log_level level, const char * text, void *) {
            if (level >= GGML_LOG_LEVEL_WARN) {
                std::fputs(text, stderr);
            }
        },
        nullptr);
    if (!r.device.empty() && !backend_set_device(r.device.c_str())) {
        throw std::runtime_error("Unknown device");
    }
    Language lm(r);
    Renderer audio(r);
    double   loaded = elapsed();
    std::cerr << "Models ready in " << loaded << " s. Planning...\n";
    auto         user = chat(r);
    Plan         plan(r, lm.generate_text(user, Stage::plan, r.seed));
    const double planned = elapsed();
    write_text(path + ".plan", plan.prefix());
    auto prefix = user + plan.prefix();
    if (r.abc) {
        prefix += "\n<abc>\n";
        std::cerr << (r.score.empty() ? "Composing ABC...\n" : "Using supplied ABC...\n");
        auto score = r.score.empty() ? lm.generate_text(prefix, Stage::score, r.seed) : r.score;
        if (score.empty()) {
            throw std::runtime_error("Empty ABC");
        }
        write_text(path + ".abc", score);
        prefix += score + "\n</abc>";
    }
    const double composed = elapsed();
    audio.prepare(lm.encode(plan.description()), lm.encode(plan.words(r)));
    const double prepared = elapsed();
    std::cerr << "Generating music...\n";
    Wave   wav(r.output);
    double first   = 0;
    auto   publish = [&](const float * samples, size_t count) {
        wav.append(samples, count);
        if (!first) {
            first = elapsed();
        }
        std::cerr << "Published " << wav.seconds() << " s at " << elapsed() << " s\n";
    };
    std::ostringstream codes;
    int                total = 0;
    lm.music(prefix + "\n\n", r, [&](int code) {
        codes << code << '\n';
        if (++total % 125 == 0) {
            std::cerr << total << " / " << r.seconds * codes_per_second << " codes\n";
        }
        audio.push(code, publish);
    });
    write_text(path + ".codes", trim(codes.str()));
    audio.finish(publish);
    if (wav.peak == 0 || std::abs(wav.seconds() - double(total) / codes_per_second) > 1e-6) {
        throw std::runtime_error("Silent or incomplete output");
    }
    const double wall = elapsed();
    std::cout << "{\"codes\":" << total << ",\"audio_s\":" << wav.seconds() << ",\"load_s\":" << loaded
              << ",\"first_pcm_s\":" << first << ",\"wall_s\":" << wall << ",\"generation_s\":" << wall - loaded
              << ",\"plan_s\":" << planned - loaded << ",\"score_s\":" << composed - planned
              << ",\"condition_s\":" << prepared - composed << ",\"diffusion_s\":" << audio.diffusion_seconds()
              << ",\"decoder_s\":" << audio.decoder_seconds() << ",\"rtf\":" << (wall - loaded) / wav.seconds()
              << ",\"peak\":" << wav.peak << ",\"over_range\":" << wav.over_range;
    std::cout << "}\n";
}
}  // namespace

int main(int argc, char ** argv) {
    std::cerr << "ACE Music V1 Flash | https://acemusic.ai\n";
    if (argc == 1 || (argc == 2 && std::string(argv[1]) == "--help")) {
        std::cerr << "ace-music-cli --models DIR --prompt TEXT --out FILE.wav\n"
                  << "  [--duration 1..600] [--seed N] [--abc] [--score FILE.abc]\n"
                  << "  [--lyrics-file FILE --language es] [--bpm N] [--meter N] [--key 'C major']\n"
                  << "  [--device CPU|MTL0|CUDA0] [--threads N]\n";
        return argc == 1 ? 1 : 0;
    }
    try {
        auto request = flash::parse(argc, argv);
        llama_backend_init();
        generate(request);
        llama_backend_free();
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
