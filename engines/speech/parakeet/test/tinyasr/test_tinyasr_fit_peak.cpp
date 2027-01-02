// Measured decoder heap peak must stay within the fit estimate's decoder term.
// Fixture: synthetic TDT Zapformer where duration 0 dominates and one non-blank token is
// nearly free, so TDT beam search emits max_symbols_per_step tokens on every frame and
// keeps a growing set of waiting histories.
#include "tinyasr_fixtures.h"

#include "tinyasr/tinyasr_decoder.h"
#include "tinyasr/tinyasr_model.h"
#include "gguf.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <new>
#include <random>
#include <stdexcept>
#include <string>

#if defined(__APPLE__)
#include <malloc/malloc.h>
#define QVP_ALLOC_SIZE(p) malloc_size(p)
#elif defined(__GLIBC__)
#include <malloc.h>
#define QVP_ALLOC_SIZE(p) malloc_usable_size(p)
#endif

#if defined(QVP_ALLOC_SIZE)
namespace {
std::atomic<long long> g_live{ 0 };
std::atomic<long long> g_peak{ 0 };
void track(void * p) {
    if (!p) return;
    const long long n = (long long) QVP_ALLOC_SIZE(p);
    const long long v = g_live.fetch_add(n) + n;
    long long pk = g_peak.load();
    while (v > pk && !g_peak.compare_exchange_weak(pk, v)) {}
}
} // namespace
void * operator new(size_t n) { void * p = std::malloc(n ? n : 1); if (!p) throw std::bad_alloc(); track(p); return p; }
void * operator new[](size_t n) { return operator new(n); }
void * operator new(size_t n, const std::nothrow_t &) noexcept { void * p = std::malloc(n ? n : 1); track(p); return p; }
void * operator new[](size_t n, const std::nothrow_t &) noexcept { return operator new(n, std::nothrow); }
void operator delete(void * p) noexcept { if (p) { g_live -= (long long) QVP_ALLOC_SIZE(p); std::free(p); } }
void operator delete[](void * p) noexcept { operator delete(p); }
void operator delete(void * p, size_t) noexcept { operator delete(p); }
void operator delete[](void * p, size_t) noexcept { operator delete(p); }
#endif

using namespace parakeet::tinyasr;

namespace {

void require(bool cond, const std::string & msg) {
    if (!cond) throw std::runtime_error(msg);
}

void write_zero_duration_fixture(const std::string & base, const std::string & path) {
    tinyasr_fixtures::write_synth_zapformer(base);
    ggml_context * ctx = nullptr;
    gguf_context * gf = gguf_init_from_file(base.c_str(), { false, &ctx });
    require(gf && ctx, "reopen zapformer fixture");
    float * dur_b = (float *) ggml_get_tensor(ctx, "join.dur.bias")->data;
    ggml_tensor * dur_w = ggml_get_tensor(ctx, "join.dur.weight");
    float * out_b = (float *) ggml_get_tensor(ctx, "join.out.bias")->data;
    for (int d = 0; d < 5; ++d) dur_b[d] = d == 0 ? 8.0f : -8.0f; // duration 0 dominates
    std::memset(dur_w->data, 0, ggml_nbytes(dur_w));
    out_b[0] = -30.0f; // blank never wins
    out_b[5] = 30.0f;  // one non-blank token costs ~0 log-prob per emission
    gguf_context * out = gguf_init_empty();
    gguf_set_kv(out, gf);
    for (int64_t i = 0; i < gguf_get_n_tensors(gf); ++i) {
        gguf_add_tensor(out, ggml_get_tensor(ctx, gguf_get_tensor_name(gf, i)));
    }
    require(gguf_write_to_file(out, path.c_str(), false), "write zero-duration fixture");
    gguf_free(out);
    gguf_free(gf);
    ggml_free(ctx);
}

} // namespace

int main() {
#if !defined(QVP_ALLOC_SIZE)
    std::printf("test-tinyasr-fit-peak: SKIPPED (no allocation size query on this platform)\n");
    return 0;
#else
    try {
        const auto dir = std::filesystem::temp_directory_path() / "qvac-tinyasr-fit-peak";
        std::filesystem::create_directories(dir);
        const std::string base = (dir / "zap.gguf").string(), path = (dir / "zap-d0.gguf").string();
        write_zero_duration_fixture(base, path);

        detail::TinyAsrModel model(path, false, 1, "cpu");
        const auto & cfg = model.config();
        require(cfg.is_tdt(), "fixture must be TDT");
        const int lang = model.resolve_language("ja");
        const uint64_t n_allowed = model.allowed_token_ids(lang).size();

        struct Case { int frames, beam, max_sym; };
        for (const Case c : { Case{ 24, 4, 64 }, Case{ 24, 2, 16 }, Case{ 24, 1, 64 }, Case{ 24, 4, 1 } }) {
            std::mt19937 rng(11);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<float> enc((size_t) c.frames * (size_t) cfg.encoder_out_dim);
            for (float & v : enc) v = nd(rng);

            detail::TransducerDecoder dec(model, lang, c.beam, c.max_sym);
            const long long base_live = g_live.load();
            g_peak.store(base_live);
            require(dec.decode_frames(enc.data(), c.frames), "decode");
            Result res;
            dec.extract_result(res, true);
            const long long peak = g_peak.load() - base_live;
            const uint64_t est = detail::decoder_host_bytes(cfg, n_allowed, c.beam, c.max_sym, (uint64_t) c.frames);
            std::printf("frames=%d beam=%d max_sym=%d tokens=%zu peak=%lld estimate=%llu\n", c.frames, c.beam,
                        c.max_sym, res.tokens.size(), peak, (unsigned long long) est);
            require(res.tokens.size() == (size_t) c.frames * (size_t) c.max_sym,
                    "fixture must emit max_symbols_per_step tokens per frame");
            require(peak > 0 && (uint64_t) peak <= est, "decoder heap peak exceeds the fit estimate");
        }
        std::printf("test-tinyasr-fit-peak: PASSED\n");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "test-tinyasr-fit-peak: FAILED: %s\n", e.what());
        return 1;
    }
#endif
}
