// End-to-end token timestamps for output_downsampling_factor 1 and 2, offline and
// streaming, through the public Engine/Stream API: TokenSpan::time_s must equal
// frame * 0.02 * od, Result::encoder_frames must cover the audio at that stride, and no
// token may be stamped past the end of the audio. (All shipped packs use od = 2, so only a
// synthetic pack exercises od = 1.)
#include "tinyasr_fixtures.h"

#include "parakeet/tinyasr.h"
#include "gguf.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace parakeet::tinyasr;

namespace {

void require(bool cond, const std::string & msg) {
    if (!cond) throw std::runtime_error(msg);
}

// Synthetic Zipformer with output downsampling `od` and a joiner that emits a token often.
std::string write_od_fixture(const std::filesystem::path & dir, int od) {
    const std::string base = (dir / "zip.gguf").string();
    tinyasr_fixtures::write_synth_zipformer(base);
    ggml_context * ctx = nullptr;
    gguf_context * gf = gguf_init_from_file(base.c_str(), { false, &ctx });
    require(gf && ctx, "open fixture");
    gguf_context * out = gguf_init_empty();
    gguf_set_kv(out, gf);
    gguf_set_val_u32(out, "tinyasr.output_downsampling_factor", (uint32_t) od);
    std::vector<tinyasr_fixtures::SynthTensor> ts;
    for (int64_t i = 0; i < gguf_get_n_tensors(gf); ++i) {
        const char * name = gguf_get_tensor_name(gf, i);
        ggml_tensor * t = ggml_get_tensor(ctx, name);
        tinyasr_fixtures::SynthTensor st;
        st.name = name;
        for (int d = 0; d < ggml_n_dims(t); ++d) st.ne.push_back(t->ne[d]);
        st.data.assign((const float *) t->data, (const float *) t->data + ggml_nelements(t));
        if (st.name == "enc.out_ds.bias") {
            st.ne = { od };
            st.data.assign((size_t) od, 0.0f);
        } else if (st.name == "join.out.bias") {
            st.data[0] = -2.0f; // blank slightly disfavoured: tokens on many frames
        }
        ts.push_back(std::move(st));
    }
    const std::string path = (dir / ("zip-od" + std::to_string(od) + ".gguf")).string();
    tinyasr_fixtures::write_gguf_file(path, out, ts);
    gguf_free(out);
    gguf_free(gf);
    ggml_free(ctx);
    return path;
}

void check(const Result & r, int od, double audio_s, const char * what) {
    const double step = 0.02 * od;
    require(r.encoder_frames > 0, std::string(what) + ": no encoder frames");
    // Encoder frames cover the audio at the od stride, less the 7-feature-frame (70 ms)
    // subsampling context and one output frame of rounding.
    require(r.encoder_frames * step >= audio_s - 0.07 - step, std::string(what) + ": too few encoder frames");
    require(r.encoder_frames * step <= audio_s + step, std::string(what) + ": too many encoder frames");
    require(!r.tokens.empty(), std::string(what) + ": fixture must emit tokens");
    for (const auto & tk : r.tokens) {
        require(std::fabs(tk.time_s - tk.frame * step) < 1e-9, std::string(what) + ": time_s != frame * 0.02 * od");
        require(tk.frame < r.encoder_frames, std::string(what) + ": token frame beyond encoder output");
    }
    std::printf("  od=%d %s: %d frames, %zu tokens, last token %.2f s of %.2f s (+tail)\n", od, what, r.encoder_frames,
                r.tokens.size(), r.tokens.back().time_s, audio_s);
}

} // namespace

int main() {
    try {
        const auto dir = std::filesystem::temp_directory_path() / "qvac-tinyasr-timestamps";
        std::filesystem::create_directories(dir);
        std::mt19937 rng(5);
        std::normal_distribution<float> nd(0.0f, 0.1f);
        std::vector<float> pcm(16000 * 3);
        for (float & v : pcm) v = nd(rng);
        const double audio_s = pcm.size() / 16000.0;
        int offline_frames[3] = { 0, 0, 0 };
        for (int od : { 1, 2 }) {
            Options opts;
            opts.model_path = write_od_fixture(dir, od);
            opts.backend = "cpu";
            opts.n_threads = 1;
            Engine eng(opts);
            TranscribeRequest req;
            const Result off = eng.transcribe(pcm.data(), pcm.size(), 16000, req);
            check(off, od, audio_s, "offline");
            offline_frames[od] = off.encoder_frames;
            auto s = eng.create_stream(req);
            for (size_t p = 0; p < pcm.size(); p += 5120) s->accept_waveform(pcm.data() + p, std::min<size_t>(5120, pcm.size() - p), 16000);
            check(s->finalize(0.0f), od, audio_s, "stream");
        }
        require(std::abs(offline_frames[1] - 2 * offline_frames[2]) <= 1, "od=1 must give twice the od=2 frames");
        std::printf("test-tinyasr-timestamps: PASSED\n");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "test-tinyasr-timestamps: FAILED: %s\n", e.what());
        return 1;
    }
}
