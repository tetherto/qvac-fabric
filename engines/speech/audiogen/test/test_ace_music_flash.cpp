#include "request.h"
#include "layout.h"
#include "wave.h"

#include <iostream>
#include <limits>

namespace {
using namespace flash;

void check(bool ok) {
    if (!ok) {
        throw std::runtime_error("Flash invariant failed");
    }
}

template <class F> void rejects(F fn) {
    try {
        fn();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error("Invalid input accepted");
}

void check_devices() {
    auto options = [](std::vector<std::string> values) {
        std::vector<std::string> args{"cli", "--models", "models", "--out", "song.wav", "--prompt", "piano"};
        args.insert(args.end(), values.begin(), values.end());
        std::vector<char *> argv;
        for (auto & arg : args) {
            argv.push_back(arg.data());
        }
        return parse(int(argv.size()), argv.data());
    };
    auto selected = options({"--device", "CPU", "--threads", "4", "--duration", "600"});
    check(selected.device == "CPU" && selected.threads == 4 && selected.seconds == 600);
    rejects([&] { options({"--duration", "601"}); });
    rejects([&] { options({"--threads", "0"}); });
    rejects([&] { options({"--device"}); });
}

void check_layout() {
    check(DecoderLayout{128, 1920, 128, 16, 4096, 480}.valid());
    check(!DecoderLayout{128, 1920, 128, 128, 4096, 480}.valid());
    check(!DecoderLayout{128, 1920, 0, 0, 4096, 480}.valid());
    check(!DecoderLayout{128, 1920, 128, 16, 4096, 0}.valid());
    check(!DecoderLayout{128, 1920, 128, 16, 2048, 480}.valid());
    check(!valid_silence(nullptr));
    ggml_tensor table{};
    table.type = GGML_TYPE_F32;
    table.ne[0] = 128;
    table.ne[1] = table.ne[2] = table.ne[3] = 1;
    check(valid_silence(&table));
    table.ne[1] = 0;
    check(!valid_silence(&table));
    table.ne[1] = 1;
    table.type = GGML_TYPE_F16;
    check(!valid_silence(&table));
}

void check_plan() {
    Request r;
    r.prompt   = "solo piano";
    r.abc      = true;
    r.language = "zxx";
    r.bpm      = "92";
    check(chat(r).find("solo piano\n\n# Lyric\n[Instrumental]\n\n\n# Reference\nnone\nuse_abc: true") !=
          std::string::npos);
    Plan p(r, "<think>\nbpm: 45\ncaption: A warm\n  solo piano.\nduration: 219\nkeyscale: E major\ntimesignature: 4");
    check(p.caption == "A warm solo piano." && p.bpm == "92" && p.duration == "30");
    check(p.description().find("- keyscale: E major\n- duration: 30 seconds\n<|endoftext|>\n") != std::string::npos);
    check(p.words(r) == "# Languages\nzxx\n\n# Lyric\n<|endoftext|>\n");
    check(number("600", 1, 600) == 600);
    for (auto bad : { "0", "-2", "601", "2.5", "8s", "4294967296" }) {
        rejects([&] { number(bad, 1, 600); });
    }
}

void check_stream(int length) {
    Timeline t;
    int      submitted = 0, windows = 0;
    size_t   received = 0;
    auto     publish  = [&](const float * data, size_t n) {
        check(n > 0 && data[0] == data[1]);
        if (received == 0) {
            check(data[0] == 1);
        }
        if (windows > 1 && n >= overlap * frames_per_code * channels) {
            check(data[0] == float(windows - 1));
            check(data[overlap * frames_per_code * channels - 1] == float(windows));
        }
        received += n;
    };
    while (submitted < length) {
        while (submitted < length && t.codes.size() < window) {
            t.codes.push_back(submitted++);
        }
        ++windows;
        if (windows > 1) {
            check(t.reference.size() == overlap * latent_width && t.reference[0] == float(windows - 1));
        }
        check(t.codes.front() == int(received / (frames_per_code * channels)));
        std::vector<float> latent(t.codes.size() * latent_width, float(windows));
        std::vector<float> pcm(t.codes.size() * frames_per_code * channels, float(windows));
        t.accept(latent, pcm, t.codes.size() < window, publish);
    }
    t.finish([&](const float * data, size_t n) {
        check(data[0] == float(windows));
        received += n;
    });
    check(received == size_t(length) * frames_per_code * channels && t.codes.empty());
}

void check_output_claims() {
    const fs::path path = "test-flash-claim.wav";
    for (auto suffix : { ".abc", ".codes", ".plan", "" }) {
        const auto occupied = path.string() + suffix;
        {
            OutputFile owner(occupied);
            owner.write_text("original");
            rejects([&] { Outputs other(path, true); });
        }
        std::ifstream file(occupied);
        std::string content;
        check(std::getline(file, content) && content == "original");
        file.close();
        fs::remove(occupied);
        check(!fs::exists(path));
    }
    {
        Outputs plain(path, false);
        check(!plain.abc && !fs::exists(path.string() + ".abc"));
    }
    {
        Outputs first(path, true);
        rejects([&] { Outputs second(path, true); });
        for (auto suffix : { ".abc", ".codes", ".plan" }) {
            rejects([&] { OutputFile other(path.string() + suffix); });
        }
    }
    for (auto suffix : { "", ".abc", ".codes", ".plan" }) {
        check(!fs::exists(path.string() + suffix));
    }
}

void check_wave() {
    fs::path path = "test-flash-output.wav";
    check(!fs::exists(path));
    {
        Wave  wav(path);
        float block[4] = { 0, 1, -1, 1.25f };
        wav.append(block, 4);
        check(fs::file_size(path) == 72);
        rejects([&] { Wave other(path); });
        check(fs::file_size(path) == 72);
        wav.append(block, 4);
        check(wav.over_range == 2 && wav.peak == 1.25f);
    }
    std::ifstream in(path, std::ios::binary);
    auto          at = [&](int offset) {
        in.seekg(offset);
        return in.get();
    };
    check(at(4) == 80 && at(20) == 3 && at(22) == 2 && at(44) == 4 && at(52) == 32);
    in.close();
    fs::remove(path);
}
}  // namespace

int main() {
    try {
        check_devices();
        check_layout();
        check_plan();
        check_output_claims();
        check_wave();
        for (int length : { 2, 256, 750, 767, 768, 769, 1280, 1281, 1500 }) {
            check_stream(length);
        }
        Timeline t;
        t.codes = { 1, 2 };
        std::vector<float> pcm(2 * frames_per_code * channels, 0);
        std::vector<float> latent(2 * latent_width, 0);
        auto               ignore = [](const float *, size_t) {
        };
        rejects([&] { t.accept(latent, pcm, false, ignore); });
        pcm[1] = std::numeric_limits<float>::infinity();
        rejects([&] { t.accept(latent, pcm, true, ignore); });
        rejects([&] { t.finish(ignore); });
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
