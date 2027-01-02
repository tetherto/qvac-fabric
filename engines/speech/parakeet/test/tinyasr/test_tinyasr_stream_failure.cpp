// A Stream whose accept_waveform() or finalize() throws part-way (here: an injected
// allocation failure) must become Failed: further audio and finalize() are rejected
// until reset(), and reset() restores a clean session. Before the fix the stream stayed
// Active and retrying the same block crashed in beam search on half-updated hypotheses.
#include "tinyasr_fixtures.h"

#include "parakeet/tinyasr.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
long long g_countdown = -1; // throw std::bad_alloc when it reaches 0; -1 = off
void * counted_alloc(size_t n) {
    if (g_countdown >= 0 && g_countdown-- == 0) throw std::bad_alloc();
    void * p = std::malloc(n ? n : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
} // namespace
void * operator new(size_t n) { return counted_alloc(n); }
void * operator new[](size_t n) { return counted_alloc(n); }
void operator delete(void * p) noexcept { std::free(p); }
void operator delete[](void * p) noexcept { std::free(p); }
void operator delete(void * p, size_t) noexcept { std::free(p); }
void operator delete[](void * p, size_t) noexcept { std::free(p); }

using namespace parakeet::tinyasr;

namespace {

void require(bool cond, const std::string & msg) {
    if (!cond) throw std::runtime_error(msg);
}

template <class F> bool throws(F && f) {
    try { f(); } catch (const std::exception &) { return true; }
    return false;
}

} // namespace

int main() {
    try {
        const auto dir = std::filesystem::temp_directory_path() / "qvac-tinyasr-stream-failure";
        std::filesystem::create_directories(dir);
        const std::string path = (dir / "zip.gguf").string();
        tinyasr_fixtures::write_synth_zipformer(path);

        Options opts;
        opts.model_path = path;
        opts.backend = "cpu";
        opts.n_threads = 1;
        Engine eng(opts);

        std::mt19937 rng(3);
        std::normal_distribution<float> nd(0.0f, 0.1f);
        std::vector<float> a(32000), b(32000);
        for (float & v : a) v = nd(rng);
        for (float & v : b) v = nd(rng);
        TranscribeRequest req;
        req.beam_size = 4;

        auto run_clean = [&](Stream & s) {
            s.accept_waveform(a.data(), a.size(), 16000);
            s.accept_waveform(b.data(), b.size(), 16000);
            return s.finalize();
        };
        const Result clean = run_clean(*eng.create_stream(req));
        require(clean.encoder_frames > 0, "clean run");

        int accept_failures = 0, finalize_failures = 0;
        for (int phase = 0; phase < 2; ++phase) {
            for (long long n = 0;; n += 101) {
                auto s = eng.create_stream(req);
                s->accept_waveform(a.data(), a.size(), 16000);
                if (phase == 1) s->accept_waveform(b.data(), b.size(), 16000);
                g_countdown = n;
                const bool threw = phase == 0
                    ? throws([&] { s->accept_waveform(b.data(), b.size(), 16000); })
                    : throws([&] { s->finalize(); });
                g_countdown = -1;
                if (!threw) break;
                ++(phase == 0 ? accept_failures : finalize_failures);
                require(throws([&] { s->accept_waveform(b.data(), b.size(), 16000); }),
                        "accept_waveform() after a failed call must throw until reset()");
                // finalize() must throw, unless the failure hit after the stream was already
                // finalized (e.g. copying the returned Result): then it returns the clean result.
                Result late;
                if (!throws([&] { late = s->finalize(); })) {
                    require(phase == 1 && late.text == clean.text && late.encoder_frames == clean.encoder_frames,
                            "finalize() after a failed call must throw until reset()");
                }
                s->reset(req);
                const Result again = run_clean(*s);
                require(again.text == clean.text && again.encoder_frames == clean.encoder_frames,
                        "reset() after a failed call must give the clean result");
            }
        }
        require(accept_failures > 0 && finalize_failures > 0, "failure injection must hit both paths");
        std::printf("test-tinyasr-stream-failure: PASSED (%d accept, %d finalize failure points)\n",
                    accept_failures, finalize_failures);
        return 0;
    } catch (const std::exception & e) {
        g_countdown = -1;
        std::fprintf(stderr, "test-tinyasr-stream-failure: FAILED: %s\n", e.what());
        return 1;
    }
}
