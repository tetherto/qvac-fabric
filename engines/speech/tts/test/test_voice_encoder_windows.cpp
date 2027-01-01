// voice_encoder_embed against chatterbox.models.voice_encoder.VoiceEncoder.embeds_from_wavs written as plain loops:
// silence below 20 dB cut from both ends, then one 160-frame partial every 77 mel frames (sample_rate 16000, rate 1.3).
// Small random weights, no model file.

#include "voice_encoder.h"
#include "voice_features.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static constexpr int kPartial = 160;
static constexpr int kStep    = 77;     // round(16000 / 1.3 / 160)

static double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

static void normalise(std::vector<double> & v) {
    double sq = 0.0;
    for (double x : v) sq += x * x;
    for (double & x : v) x /= std::sqrt(sq);
}

// librosa.effects.trim(wav, top_db=20)
static std::vector<float> trim(const std::vector<float> & wav) {
    const int n = (int) wav.size();
    std::vector<double> rms;
    for (int centre = 0; centre <= n; centre += 512) {
        double sq = 0.0;
        for (int i = centre - 1024; i < centre + 1024; ++i) if (i >= 0 && i < n) sq += (double) wav[i] * wav[i];
        rms.push_back(std::sqrt(sq / 2048));
    }
    const double loudest = *std::max_element(rms.begin(), rms.end());
    int first = -1, last = -1;
    for (int f = 0; f < (int) rms.size(); ++f) {
        if (20.0 * std::log10(std::max(rms[f], 1e-5) / loudest) <= -20.0) continue;
        if (first < 0) first = f;
        last = f;
    }
    return { wav.begin() + first * 512, wav.begin() + std::min(n, (last + 1) * 512) };
}

static std::vector<double> embed_partial(const voice_encoder_weights & w, const float * mel) {
    const int H = w.hidden;
    std::vector<double> x(mel, mel + (size_t) kPartial * w.n_mels), h;
    for (const auto & L : w.lstm) {
        std::vector<double> c(H, 0.0), seq((size_t) kPartial * H);
        h.assign(H, 0.0);
        for (int t = 0; t < kPartial; ++t) {
            std::vector<double> g(4 * H);
            for (int k = 0; k < 4 * H; ++k) {
                g[k] = (double) L.b_ih[k] + L.b_hh[k];
                for (int i = 0; i < L.I; ++i) g[k] += L.w_ih[(size_t) k * L.I + i] * x[(size_t) t * L.I + i];
                for (int i = 0; i < H; ++i)   g[k] += L.w_hh[(size_t) k * H + i] * h[i];
            }
            for (int k = 0; k < H; ++k) {
                c[k] = sigmoid(g[H + k]) * c[k] + sigmoid(g[k]) * std::tanh(g[2 * H + k]);
                h[k] = sigmoid(g[3 * H + k]) * std::tanh(c[k]);
                seq[(size_t) t * H + k] = h[k];
            }
        }
        x = seq;
    }
    std::vector<double> e(w.embedding);
    for (int o = 0; o < w.embedding; ++o) {
        e[o] = w.proj_b[o];
        for (int k = 0; k < H; ++k) e[o] += w.proj_w[(size_t) o * H + k] * h[k];
        e[o] = std::max(e[o], 0.0);
    }
    normalise(e);
    return e;
}

int main() {
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    auto fill = [&](std::vector<float> & v, size_t n, float scale) {
        v.resize(n);
        for (float & x : v) x = scale * normal(rng);
    };

    voice_encoder_weights w;
    w.hidden = w.embedding = 16;
    const int H = w.hidden;
    for (int l = 0; l < w.n_layers; ++l) {
        voice_encoder_lstm_layer L;
        L.H = H;
        L.I = l == 0 ? w.n_mels : H;
        fill(L.w_ih, (size_t) 4 * H * L.I, 0.3f);
        fill(L.w_hh, (size_t) 4 * H * H, 0.3f);
        fill(L.b_ih, 4 * H, 0.1f);
        fill(L.b_hh, 4 * H, 0.1f);
        w.lstm.push_back(L);
    }
    fill(w.proj_w, (size_t) w.embedding * H, 1.0f);
    fill(w.proj_b, w.embedding, 0.1f);
    fill(w.mel_fb, (size_t) w.n_mels * 201, 0.02f);
    for (float & x : w.mel_fb) x = std::fabs(x);

    int failed = 0;
    // Half a second of near silence at both ends. The kept part has the partials get_num_wins counts for it.
    const struct { int samples, partials; } cases[] = { {38400, 2}, {80000, 6}, {160000, 12} };
    for (const auto & c : cases) {
        std::vector<float> wav((size_t) c.samples + 16000);
        for (int i = 0; i < (int) wav.size(); ++i) {
            const bool voice = i >= 8000 && i < 8000 + c.samples;
            wav[i] = normal(rng) * (voice ? 0.1f + 0.1f * (float) std::fabs(std::sin(0.0002 * i)) : 1e-3f);
        }
        const std::vector<float> kept = trim(wav);
        std::vector<float> mel = mel_extract_16k_40(kept, w.mel_fb);
        const int frames = (int) mel.size() / w.n_mels;
        mel.resize((size_t) (kPartial + kStep * (c.partials - 1)) * w.n_mels, 0.0f);

        std::vector<double> want(w.embedding, 0.0);
        for (int p = 0; p < c.partials; ++p) {
            const std::vector<double> e = embed_partial(w, mel.data() + (size_t) p * kStep * w.n_mels);
            for (int o = 0; o < w.embedding; ++o) want[o] += e[o];
        }
        normalise(want);

        std::vector<float> got;
        if (!voice_encoder_embed(wav, w, /*backend=*/ nullptr, got) || got.size() != want.size()) return 1;
        double err = 0.0, peak = 0.0;
        for (int o = 0; o < w.embedding; ++o) {
            err  = std::max(err, std::fabs(got[o] - want[o]));
            peak = std::max(peak, std::fabs(want[o]));
        }
        const bool ok = err <= 1e-4 * peak;
        fprintf(stderr, "%s: %4d mel frames kept, %2d partials, relative error %.2e\n", ok ? "PASS" : "FAIL", frames, c.partials, err / peak);
        failed += !ok;
    }
    return failed ? 1 : 0;
}
