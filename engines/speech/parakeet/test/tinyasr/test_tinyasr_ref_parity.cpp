// Opt-in encoder parity against the released TinyASR runtime (Rust, TINYASR_KERNEL=f32).
// TINYASR_REF_PARITY="<model.gguf>|<clip prefix>|<lang>[;...]": each prefix has <prefix>.fbank.npy
// and <prefix>.enc.npy dumped by the runtime for the same clip. Skipped when unset.
// Every frame must match (per-frame cos >= 0.9999, overall rel L2 <= 1e-3).
#include "tinyasr/tinyasr_encoder.h"
#include "tinyasr/tinyasr_model.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace parakeet::tinyasr;

namespace {

std::vector<float> load_npy_f32(const std::string & path, std::vector<size_t> & shape) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    char magic[8];
    uint16_t hl = 0;
    f.read(magic, 8);
    f.read(reinterpret_cast<char *>(&hl), 2);
    std::string h(hl, ' ');
    f.read(&h[0], hl);
    if (h.find("'<f4'") == std::string::npos) throw std::runtime_error(path + ": not float32");
    const size_t s = h.find("'shape': (") + 10, e = h.find(')', s);
    std::stringstream ss(h.substr(s, e - s));
    std::string tok;
    size_t n = 1;
    while (std::getline(ss, tok, ',')) {
        if (tok.find_first_of("0123456789") != std::string::npos) {
            shape.push_back(std::stoul(tok));
            n *= shape.back();
        }
    }
    std::vector<float> v(n);
    f.read(reinterpret_cast<char *>(v.data()), (std::streamsize) (n * sizeof(float)));
    if (!f) throw std::runtime_error(path + ": short read");
    return v;
}

} // namespace

int main() {
    const char * spec = std::getenv("TINYASR_REF_PARITY");
    if (!spec || !*spec) {
        std::printf("test-tinyasr-ref-parity: SKIPPED (TINYASR_REF_PARITY not set)\n");
        return 0;
    }
    try {
        std::stringstream all(spec);
        std::string item;
        int checked = 0;
        while (std::getline(all, item, ';')) {
            const size_t a = item.find('|'), b = item.find('|', a + 1);
            if (a == std::string::npos || b == std::string::npos) throw std::runtime_error("bad spec: " + item);
            const std::string model_path = item.substr(0, a), prefix = item.substr(a + 1, b - a - 1), lang = item.substr(b + 1);
            std::vector<size_t> fs, es;
            const auto fbank = load_npy_f32(prefix + ".fbank.npy", fs);
            const auto ref = load_npy_f32(prefix + ".enc.npy", es);
            detail::TinyAsrModel model(model_path, false, 2, "cpu");
            const auto & cfg = model.config();
            int out_frames = 0;
            const int lid = model.resolve_language(lang);
            const auto enc = cfg.arch == Arch::Zipformer
                ? detail::zipformer_encode_offline(model, fbank.data(), (int) fs[0], lid, out_frames)
                : detail::zapformer_encode_offline(model, fbank.data(), (int) fs[0], lid, out_frames);
            if ((size_t) out_frames != es[0] || enc.size() != ref.size()) throw std::runtime_error(prefix + ": frame count");
            const size_t D = es[1], T = es[0];
            double min_cos = 1.0, num = 0.0, den = 0.0;
            for (size_t t = 0; t < T; ++t) {
                double dot = 0, na = 0, nb = 0;
                for (size_t d = 0; d < D; ++d) {
                    const double x = enc[t * D + d], y = ref[t * D + d];
                    dot += x * y; na += x * x; nb += y * y;
                    num += (x - y) * (x - y); den += y * y;
                }
                min_cos = std::min(min_cos, dot / std::sqrt(std::max(na * nb, 1e-30)));
            }
            const double rel = std::sqrt(num / std::max(den, 1e-30));
            std::printf("[ref-parity] %s: frames %zu/%zu min_cos=%.7f rel_l2=%.3g\n", prefix.c_str(), T, es[0], min_cos, rel);
            if (!(min_cos >= 0.9999) || !(rel <= 1e-3)) throw std::runtime_error(prefix + ": encoder differs from the runtime");
            ++checked;
        }
        std::printf("test-tinyasr-ref-parity: PASSED (%d clips)\n", checked);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "test-tinyasr-ref-parity: FAILED: %s\n", e.what());
        return 1;
    }
}
