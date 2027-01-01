#pragma once

#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace flash {
namespace fs = std::filesystem;

inline std::string trim(const std::string & text) {
    const auto start = text.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) {
        return {};
    }
    return text.substr(start, text.find_last_not_of(" \t\r\n") - start + 1);
}

inline std::string read_text(const fs::path & file, size_t limit) {
    if (!fs::is_regular_file(file) || fs::file_size(file) > limit) {
        throw std::runtime_error("Missing or oversized input: " + file.string());
    }
    std::ifstream      in(file);
    std::ostringstream data;
    data << in.rdbuf();
    if (in.bad() || trim(data.str()).empty()) {
        throw std::runtime_error("Cannot read " + file.string());
    }
    return trim(data.str());
}

inline uint32_t number(const std::string & text, uint32_t low, uint32_t high) {
    uint32_t n      = 0;
    auto     result = std::from_chars(text.data(), text.data() + text.size(), n);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || n < low || n > high) {
        throw std::invalid_argument("Expected " + std::to_string(low) + ".." + std::to_string(high) + ", got " + text);
    }
    return n;
}

struct Request {
    fs::path    models, output;
    std::string prompt, lyrics, language, score, device, key, bpm, meter;
    int         seconds   = 30;
    uint32_t    seed      = 7;
    int         threads   = 8;
    bool        abc       = false;
};

inline Request parse(int argc, char ** argv) {
    Request r;
    for (int i = 1; i < argc; ++i) {
        std::string opt = argv[i];
        if (opt == "--abc") {
            r.abc = true;
            continue;
        }
        if (++i >= argc) {
            throw std::invalid_argument("Missing value for " + opt);
        }
        std::string v = argv[i];
        if (opt == "--models") {
            r.models = v;
        } else if (opt == "--out") {
            r.output = v;
        } else if (opt == "--prompt") {
            r.prompt = trim(v);
        } else if (opt == "--duration") {
            r.seconds = number(v, 1, 600);
        } else if (opt == "--threads") {
            r.threads = number(v, 1, 256);
        } else if (opt == "--seed") {
            r.seed = number(v, 0, UINT32_MAX - 2);
        } else if (opt == "--language") {
            r.language = v;
        } else if (opt == "--key") {
            r.key = v;
        } else if (opt == "--bpm") {
            r.bpm = std::to_string(number(v, 1, 400));
        } else if (opt == "--meter") {
            r.meter = std::to_string(number(v, 1, 32));
        } else if (opt == "--lyrics-file") {
            r.lyrics = read_text(v, 16384);
        } else if (opt == "--score") {
            r.score = read_text(v, 65536);
            r.abc   = true;
        } else if (opt == "--device") {
            r.device = v;
        } else {
            throw std::invalid_argument("Unknown option " + opt);
        }
    }
    if (r.prompt.empty() || r.models.empty() || r.output.extension() != ".wav") {
        throw std::invalid_argument("Supply --models, --prompt and --out with a .wav extension");
    }
    if (r.prompt.size() + r.lyrics.size() > 16384 || r.language.find_first_of("\r\n") != std::string::npos ||
        r.key.find_first_of("\r\n") != std::string::npos) {
        throw std::invalid_argument("Invalid prompt or metadata");
    }
    if (r.key.size() > 64 || r.language.size() > 16 || r.score.find("</abc>") != std::string::npos ||
        r.score.find("<abc>") != std::string::npos) {
        throw std::invalid_argument("Invalid metadata or ABC delimiters");
    }
    if (r.lyrics.empty()) {
        r.language = "zxx";
    }
    return r;
}

inline const std::string instruction = "# Instruction\nGenerate audio semantic tokens based on the given conditions:";

inline std::string chat(const Request & r) {
    return "<|im_start|>system\n" + instruction + "<|im_end|>\n<|im_start|>user\n# Caption\n" + r.prompt +
           "\n\n# Lyric\n" + (r.lyrics.empty() ? "[Instrumental]" : r.lyrics) +
           "\n\n\n# Reference\nnone\nuse_abc: " + (r.abc ? "true" : "false") + "<|im_end|>\n<|im_start|>assistant\n";
}

// Flash emits a flat plan. Only consume its known scalar fields, never execute YAML tags.
inline std::string field(const std::string & plan, const std::string & key, const std::string & fallback) {
    std::istringstream lines(plan);
    std::string        line;
    while (std::getline(lines, line)) {
        if (line.rfind(key + ":", 0) != 0) {
            continue;
        }
        auto value = trim(line.substr(key.size() + 1));
        if (key == "caption") {
            if (value == ">" || value == "|") {
                value.clear();
            }
            while (std::getline(lines, line) && !line.empty() && line.front() == ' ') {
                value += (value.empty() ? "" : " ") + trim(line);
            }
        }
        if (value.size() >= 2 && (value.front() == '"' || value.front() == '\'') && value.front() == value.back()) {
            value = value.substr(1, value.size() - 2);
        }
        if (!value.empty() && value != "N/A" && value != "null" && value != "|" && value != ">") {
            return value;
        }
    }
    return fallback;
}

struct Plan {
    std::string caption, bpm, meter, key, language, duration;

    Plan(const Request & r, const std::string & text) :
        caption(field(text, "caption", r.prompt)),
        bpm(r.bpm.empty() ? field(text, "bpm", "N/A") : r.bpm),
        meter(r.meter.empty() ? field(text, "timesignature", "N/A") : r.meter),
        key(r.key.empty() ? field(text, "keyscale", "N/A") : r.key),
        language(r.language.empty() ? field(text, "language", "N/A") : r.language),
        duration(std::to_string(r.seconds)) {}

    std::string prefix() const {
        return "<think>\nbpm: " + bpm + "\ncaption: " + caption + "\nduration: " + duration + "\nkeyscale: " + key +
               "\nlanguage: " + language + "\ntimesignature: " + meter + "\n</think>";
    }

    std::string description() const {
        return instruction + "\n\n# Caption\n" + caption + "\n\n# Metas\n- bpm: " + bpm +
               "\n- timesignature: " + meter + "\n- keyscale: " + key + "\n- duration: " + duration +
               " seconds\n<|endoftext|>\n";
    }

    std::string words(const Request & r) const {
        return "# Languages\n" + language + "\n\n# Lyric\n" + r.lyrics + "<|endoftext|>\n";
    }
};
}  // namespace flash
