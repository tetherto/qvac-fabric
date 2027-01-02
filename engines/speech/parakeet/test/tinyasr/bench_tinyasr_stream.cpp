// End-to-end streaming RTF, reproducible: one Engine, one warm-up session, then N timed
// sessions of accept_waveform() in CHUNK_MS blocks + finalize() (wall clock around the whole
// session, no real-time sleeps), median reported with the worst single accept() latency, and
// offline transcribe() timed the same way on the same Engine for comparison.
//   bench-tinyasr-stream MODEL.gguf AUDIO.wav LANG [beam=1] [threads=4] [chunk_ms=320] [runs=7] [backend=cpu]
// With no arguments it runs a self-check on a synthetic pack (registered as a unit test).
#include "tinyasr_fixtures.h"

#include "parakeet/tinyasr.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

using namespace parakeet::tinyasr;
using Clock = std::chrono::steady_clock;

namespace {

std::vector<float> read_wav_pcm16_mono(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    std::vector<char> b((std::istreambuf_iterator<char>(f)), {});
    std::vector<float> out;
    for (size_t p = 12; p + 8 <= b.size();) {
        uint32_t sz = 0;
        std::memcpy(&sz, &b[p + 4], 4);
        if (!std::memcmp(&b[p], "data", 4)) {
            const size_t n = std::min<size_t>(sz, b.size() - p - 8) / 2;
            out.resize(n);
            for (size_t i = 0; i < n; ++i) {
                int16_t s;
                std::memcpy(&s, &b[p + 8 + 2 * i], 2);
                out[i] = s / 32768.0f;
            }
            break;
        }
        p += 8 + sz + (sz & 1);
    }
    return out;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

} // namespace

int main(int argc, char ** argv) {
    const bool self_check = argc < 4;
    std::string model_path, lang;
    std::vector<float> pcm;
    if (self_check) {
        const auto dir = std::filesystem::temp_directory_path() / "qvac-tinyasr-bench";
        std::filesystem::create_directories(dir);
        model_path = (dir / "zip.gguf").string();
        tinyasr_fixtures::write_synth_zipformer(model_path);
        std::mt19937 rng(1);
        std::normal_distribution<float> nd(0.0f, 0.1f);
        pcm.resize(16000 * 2);
        for (float & v : pcm) v = nd(rng);
    } else {
        model_path = argv[1];
        pcm = read_wav_pcm16_mono(argv[2]);
        lang = argv[3];
    }
    const int beam = argc > 4 ? std::atoi(argv[4]) : 1;
    const int threads = argc > 5 ? std::atoi(argv[5]) : (self_check ? 1 : 4);
    const int chunk_ms = argc > 6 ? std::atoi(argv[6]) : 320;
    const int runs = std::max(1, argc > 7 ? std::atoi(argv[7]) : (self_check ? 2 : 7));
    Options opts;
    opts.model_path = model_path;
    opts.n_threads = threads;
    opts.backend = argc > 8 ? argv[8] : "cpu";
    opts.use_gpu = opts.backend != "cpu";
    if (pcm.empty()) {
        std::fprintf(stderr, "bench-tinyasr-stream: cannot read 16 kHz PCM16 WAV\n");
        return 1;
    }
    Engine eng(opts);
    const double dur = pcm.size() / 16000.0;
    TranscribeRequest req;
    req.language = lang;
    req.beam_size = beam;
    const size_t step = std::max<size_t>(160, (size_t) 16 * (size_t) chunk_ms);

    double worst = 0.0;
    auto stream_once = [&]() {
        auto s = eng.create_stream(req);
        worst = 0.0;
        for (size_t p = 0; p < pcm.size(); p += step) {
            const auto c0 = Clock::now();
            s->accept_waveform(pcm.data() + p, std::min(step, pcm.size() - p), 16000);
            worst = std::max(worst, std::chrono::duration<double, std::milli>(Clock::now() - c0).count());
        }
        return s->finalize();
    };
    Result rs = stream_once(); // warm-up
    Result ro;
    std::vector<double> sw, ow, worst_v;
    for (int i = 0; i < runs; ++i) {
        auto t0 = Clock::now();
        rs = stream_once();
        sw.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        worst_v.push_back(worst);
        t0 = Clock::now();
        ro = eng.transcribe(pcm.data(), pcm.size(), 16000, req);
        ow.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    }
    const double s_ms = median(sw), o_ms = median(ow);
    std::printf("audio %.2f s, beam %d, threads %d, chunk %d ms, backend %s, %d runs (median)\n", dur, beam, threads,
                chunk_ms, eng.backend_name(), runs);
    std::printf("stream : %.1f ms  RTF %.4f  %.1fx RT  worst accept() %.1f ms  encoder_coreml=%d\n", s_ms,
                s_ms / 1000.0 / dur, dur * 1000.0 / s_ms, median(worst_v), rs.encoder_used_coreml ? 1 : 0);
    std::printf("offline: %.1f ms  RTF %.4f  %.1fx RT\n", o_ms, o_ms / 1000.0 / dur, dur * 1000.0 / o_ms);
    if (self_check) {
        const bool ok = rs.encoder_frames > 0 && ro.encoder_frames > 0 && std::isfinite(s_ms) && s_ms > 0.0 &&
                        std::isfinite(o_ms) && o_ms > 0.0;
        std::printf("bench-tinyasr-stream self-check: %s\n", ok ? "PASSED" : "FAILED");
        return ok ? 0 : 1;
    }
    std::printf("stream text : %s\noffline text: %s\n", rs.text.c_str(), ro.text.c_str());
    return 0;
}
