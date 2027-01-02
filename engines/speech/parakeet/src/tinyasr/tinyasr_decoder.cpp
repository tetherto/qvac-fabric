#include "tinyasr/tinyasr_decoder.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>

#if defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
#include <arm_neon.h>
#endif

namespace parakeet::tinyasr::detail {
namespace {

inline float dot_f32(const float * a, const float * b, int n) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int i = 0;
    for (; i + 3 < n; i += 4) {
        s0 += a[i]     * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

#if defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
// R rows x N vectors: R * N independent FMA chains, each output keeps its own 4 lanes, so the result does not depend on R or N.
template <int R, int N>
size_t matmul_block(const float * W, const float * bias, const float * x, float * y, size_t rows, int cols, size_t ldy) {
    size_t r = 0;
    for (; r + R <= rows; r += R) {
        float32x4_t acc[R][N] = {};
        for (int k = 0; k < cols; k += 4) {
            float32x4_t v[N];
            for (int i = 0; i < N; ++i) v[i] = vld1q_f32(x + (size_t) i * cols + k);
            for (int j = 0; j < R; ++j) {
                const float32x4_t w = vld1q_f32(W + (r + j) * cols + k);
                for (int i = 0; i < N; ++i) acc[j][i] = vfmaq_f32(acc[j][i], w, v[i]);
            }
        }
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < R; ++j) y[i * ldy + r + j] = (bias ? bias[r + j] : 0.0f) + vaddvq_f32(acc[j][i]);
        }
    }
    return r;
}
#endif

// y[i][r] = bias[r] + dot(W[r], x[i]) for n vectors x [n, cols]. `ldy` is the row stride of y, bias may be null.
void matmul_f32(const float * W, const float * bias, const float * x, float * y, size_t rows, int cols, size_t n, size_t ldy) {
    for (size_t i = 0; i < n; ) {
        const float * xi = x + i * (size_t) cols;
        float * yi = y + i * ldy;
        size_t m = 1, r = 0;
#if defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
        if (cols % 4 == 0) {
            m = std::min<size_t>(n - i, 4);
            switch (m) {
                case 4: r = matmul_block<4, 4>(W, bias, xi, yi, rows, cols, ldy); break;
                case 3: r = matmul_block<4, 3>(W, bias, xi, yi, rows, cols, ldy); break;
                case 2: r = matmul_block<8, 2>(W, bias, xi, yi, rows, cols, ldy); break;
                default: r = matmul_block<16, 1>(W, bias, xi, yi, rows, cols, ldy); break;
            }
        }
#endif
        for (; r < rows; ++r) {
            for (size_t j = 0; j < m; ++j) {
                yi[j * ldy + r] = (bias ? bias[r] : 0.0f) + dot_f32(W + r * (size_t) cols, xi + j * (size_t) cols, cols);
            }
        }
        i += m;
    }
}

#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
// Rows [r0, r1) (r0 a multiple of 4) of y[i][r] = bias[r] + dot(W[r], x[i]) for N vectors with codes xq and block scales xd.
template <int N>
void matmul_q8_rows(const Q8Matrix & m, const float * bias, const int8_t * xq, const float * xd, float * y,
                    size_t r0, size_t r1, size_t ldy) {
    const int nb = m.cols / 32;
    constexpr int G = N == 1 ? 4 : N == 2 ? 2 : 1; // groups of 4 rows per step
    for (size_t r = r0; r < r1; ) {
        const int g = r + 4 * G <= r1 ? G : 1;
        float32x4_t acc[G][N] = {};
        for (int b = 0; b < nb; ++b) {
            int8x16_t v[N][2];
            for (int i = 0; i < N; ++i) {
                v[i][0] = vld1q_s8(xq + (size_t) i * m.cols + b * 32);
                v[i][1] = vld1q_s8(xq + (size_t) i * m.cols + b * 32 + 16);
            }
            for (int j = 0; j < g; ++j) {
                const int8_t * w = m.q.data() + ((r + 4 * j) * (size_t) m.cols) + b * 128;
                const float32x4_t d = vld1q_f32(m.d.data() + (r + 4 * j) * (size_t) nb + b * 4);
                int32x4_t sum[N] = {};
                for (int h = 0; h < 2; ++h, w += 64) {
                    const int8x16_t w0 = vld1q_s8(w), w1 = vld1q_s8(w + 16), w2 = vld1q_s8(w + 32), w3 = vld1q_s8(w + 48);
                    for (int i = 0; i < N; ++i) {
                        sum[i] = vdotq_laneq_s32(sum[i], w0, v[i][h], 0);
                        sum[i] = vdotq_laneq_s32(sum[i], w1, v[i][h], 1);
                        sum[i] = vdotq_laneq_s32(sum[i], w2, v[i][h], 2);
                        sum[i] = vdotq_laneq_s32(sum[i], w3, v[i][h], 3);
                    }
                }
                for (int i = 0; i < N; ++i) {
                    acc[j][i] = vfmaq_f32(acc[j][i], vcvtq_f32_s32(sum[i]), vmulq_n_f32(d, xd[(size_t) i * nb + b]));
                }
            }
        }
        for (int j = 0; j < g; ++j, r += 4) {
            for (int i = 0; i < N; ++i) {
                float out[4];
                vst1q_f32(out, acc[j][i]);
                for (size_t k = 0; k < 4 && r + k < r1; ++k) y[i * ldy + r + k] = (bias ? bias[r + k] : 0.0f) + out[k];
            }
        }
    }
}

// 16-bit codes v = 255 * hi + lo as two rows of 8-bit codes, one scale per 32 values and row.
void quantize_q16(const float * x, size_t n, int8_t * hi, int8_t * lo, float * d_hi, float * d_lo) {
    for (size_t b = 0; b < n / 32; ++b, x += 32, hi += 32, lo += 32) {
        float amax = 0.0f;
        for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(x[k]));
        d_lo[b] = amax / 32512.0f;
        d_hi[b] = 255.0f * d_lo[b];
        const float inv = amax > 0.0f ? 32512.0f / amax : 0.0f;
        for (int k = 0; k < 32; ++k) {
            const float v = x[k] * inv;
            const float h = std::nearbyint(v / 255.0f);
            hi[k] = (int8_t) h;
            lo[k] = (int8_t) std::max(-127.0f, std::min(127.0f, std::nearbyint(v - 255.0f * h)));
        }
    }
}

// 8-bit codes and one scale per 32 values.
void quantize_q8(const float * x, size_t n, int8_t * q, float * d) {
    for (size_t b = 0; b < n / 32; ++b, x += 32, q += 32) {
        float32x4_t m = vdupq_n_f32(0.0f);
        for (int k = 0; k < 32; k += 4) m = vmaxq_f32(m, vabsq_f32(vld1q_f32(x + k)));
        d[b] = vmaxvq_f32(m) / 127.0f;
        const float inv = d[b] > 0.0f ? 1.0f / d[b] : 0.0f;
        for (int k = 0; k < 32; k += 8) {
            const int16x4_t lo = vmovn_s32(vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(x + k), inv)));
            const int16x4_t hi = vmovn_s32(vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(x + k + 4), inv)));
            vst1_s8(q + k, vmovn_s16(vcombine_s16(lo, hi)));
        }
    }
}
#endif

#if defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
// 2^floor(t) * polynomial of the fraction, t = x * log2(e)
inline float32x4_t exp_f32x4(float32x4_t x) {
    const float32x4_t t = vminq_f32(vmaxq_f32(vmulq_n_f32(x, 1.44269504f), vdupq_n_f32(-126.0f)), vdupq_n_f32(126.0f));
    const float32x4_t i = vrndmq_f32(t);
    const float32x4_t f = vsubq_f32(t, i);
    float32x4_t p = vfmaq_n_f32(vdupq_n_f32(0.009618129f), f, 0.001333355f);
    p = vfmaq_f32(vdupq_n_f32(0.05550411f), f, p);
    p = vfmaq_f32(vdupq_n_f32(0.2402265f), f, p);
    p = vfmaq_f32(vdupq_n_f32(0.6931472f), f, p);
    p = vfmaq_f32(vdupq_n_f32(1.0f), f, p);
    return vmulq_f32(vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(i), vdupq_n_s32(127)), 23)), p);
}
#endif

// y = tanh(x), y may alias x
void tanh_f32(const float * x, float * y, size_t n) {
    size_t i = 0;
#if defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (; i + 4 <= n; i += 4) {
        const float32x4_t v = vld1q_f32(x + i);
        vst1q_f32(y + i, vsubq_f32(one, vdivq_f32(vdupq_n_f32(2.0f), vaddq_f32(exp_f32x4(vaddq_f32(v, v)), one))));
    }
#endif
    for (; i < n; ++i) y[i] = std::tanh(x[i]);
}

// y = sigmoid(x), y may alias x
void sigmoid_f32(const float * x, float * y, size_t n) {
    size_t i = 0;
#if defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vdivq_f32(one, vaddq_f32(one, exp_f32x4(vnegq_f32(vld1q_f32(x + i))))));
#endif
    for (; i < n; ++i) y[i] = 1.0f / (1.0f + std::exp(-x[i]));
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float silu_f32(float x) {
    return x * sigmoid_f32(x);
}

inline float log_add_exp(float a, float b) {
    if (a < b) std::swap(a, b);
    if (b == -std::numeric_limits<float>::infinity()) return a;
    return a + std::log1p(std::exp(b - a));
}

float log_sum_exp(const float * v, size_t n) {
    float m = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < n; ++i) m = std::max(m, v[i]);
    float sum = 0.0f;
    size_t i = 0;
#if defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (; i + 4 <= n; i += 4) acc = vaddq_f32(acc, exp_f32x4(vsubq_f32(vld1q_f32(v + i), vdupq_n_f32(m))));
    sum = vaddvq_f32(acc);
#endif
    for (; i < n; ++i) sum += std::exp(v[i] - m);
    return m + std::log(sum);
}

// Decode one UTF-8 codepoint starting at `pos` and advance `pos`.
uint32_t next_utf8_cp(const std::string & s, size_t & pos) {
    const unsigned char c = static_cast<unsigned char>(s[pos]);
    if (c < 0x80) { ++pos; return c; }
    if ((c & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        const uint32_t cp = ((uint32_t) (c & 0x1F) << 6) | ((uint32_t) s[pos + 1] & 0x3F);
        pos += 2;
        return cp;
    }
    if ((c & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        const uint32_t cp = ((uint32_t) (c & 0x0F) << 12) | (((uint32_t) s[pos + 1] & 0x3F) << 6) |
                            ((uint32_t) s[pos + 2] & 0x3F);
        pos += 3;
        return cp;
    }
    if ((c & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        const uint32_t cp = ((uint32_t) (c & 0x07) << 18) | (((uint32_t) s[pos + 1] & 0x3F) << 12) |
                            (((uint32_t) s[pos + 2] & 0x3F) << 6) | ((uint32_t) s[pos + 3] & 0x3F);
        pos += 4;
        return cp;
    }
    ++pos;
    return c;
}

bool is_alnum_cp(uint32_t cp) {
    if ((cp >= '0' && cp <= '9') || (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp < 0x80) return false;
    if (cp >= 0x00A0 && cp <= 0x00BF) return false; // Latin-1 punctuation (« » ¡ ¿ etc.)
    if (cp >= 0x2000 && cp <= 0x206F) return false; // General Punctuation
    if (cp >= 0x2500 && cp <= 0x25FF) return false; // Box / Block (incl. U+2581 ▁)
    if (cp >= 0x3000 && cp <= 0x303F) return false; // CJK Symbols and Punctuation
    if (cp >= 0xFF01 && cp <= 0xFF0F) return false; // Fullwidth punct
    if (cp >= 0xFF1A && cp <= 0xFF20) return false;
    if (cp >= 0xFF3B && cp <= 0xFF40) return false;
    if (cp >= 0xFF5B && cp <= 0xFF65) return false;
    return true;
}

void replace_all(std::string & s, const std::string & from, const std::string & to) {
    if (from.empty()) return;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
}

// Match upstream TelegramMessenger/TinyASR `text::balance_quotes`:
// TinyASR v5.6 emits shared quote tokens `«` (id 13) and `»` (id 14), often with
// inverted direction or unpaired. Normalize leading quote direction to `«`,
// trailing direction to `»`, then drop any unmatched quote markers.
void balance_quotes(std::vector<std::string> & words) {
    static const std::string kOpen = "\xC2\xAB";  // «
    static const std::string kClose = "\xC2\xBB"; // »

    for (std::string & w : words) {
        if (w.find(kOpen) == std::string::npos && w.find(kClose) == std::string::npos) continue;

        size_t front_edge = w.size();
        size_t last_alnum_end = 0;
        for (size_t pos = 0; pos < w.size(); ) {
            const size_t start = pos;
            const uint32_t cp = next_utf8_cp(w, pos);
            if (is_alnum_cp(cp)) {
                if (front_edge == w.size()) front_edge = start;
                last_alnum_end = pos;
            }
        }

        // Leading non-alnum prefix: » -> «
        std::string head = w.substr(0, front_edge);
        std::string rest = w.substr(front_edge);
        replace_all(head, kClose, kOpen);
        w = head + rest;

        // Recompute trailing non-alnum suffix after potential replacement (lengths equal, 2 bytes each)
        std::string pre = w.substr(0, last_alnum_end);
        std::string tail = w.substr(last_alnum_end);
        replace_all(tail, kOpen, kClose);
        w = pre + tail;
    }

    std::vector<size_t> open_stack;
    for (size_t i = 0; i < words.size(); ++i) {
        std::string & w = words[i];
        if (w.find(kOpen) == std::string::npos && w.find(kClose) == std::string::npos) continue;
        std::string out;
        out.reserve(w.size());
        for (size_t pos = 0; pos < w.size(); ) {
            const size_t start = pos;
            const uint32_t cp = next_utf8_cp(w, pos);
            if (cp == 0x00AB) {
                open_stack.push_back(i);
                out.append(w, start, pos - start);
            } else if (cp == 0x00BB) {
                if (!open_stack.empty()) {
                    open_stack.pop_back();
                    out.append(w, start, pos - start);
                }
            } else {
                out.append(w, start, pos - start);
            }
        }
        w = std::move(out);
    }

    for (size_t idx : open_stack) {
        const size_t k = words[idx].rfind(kOpen);
        if (k != std::string::npos) {
            words[idx].erase(k, kOpen.size());
        }
    }

    words.erase(std::remove_if(words.begin(), words.end(),
                               [](const std::string & s) { return s.empty(); }),
                words.end());
}

// Extract the two UTF-8 characters of a quote pair string (e.g. "“”", "„”", "「」").
bool split_quote_pair(const std::string & quotes, std::string & open_q, std::string & close_q) {
    if (quotes.empty()) return false;
    auto next_cp = [&](size_t pos) -> size_t {
        if (pos >= quotes.size()) return pos;
        unsigned char c = (unsigned char) quotes[pos];
        if (c < 0x80) return pos + 1;
        if ((c & 0xE0) == 0xC0) return std::min(quotes.size(), pos + 2);
        if ((c & 0xF0) == 0xE0) return std::min(quotes.size(), pos + 3);
        if ((c & 0xF8) == 0xF0) return std::min(quotes.size(), pos + 4);
        return pos + 1;
    };
    const size_t p1 = next_cp(0);
    const size_t p2 = next_cp(p1);
    if (p1 == 0 || p2 <= p1 || p2 != quotes.size()) return false;
    open_q = quotes.substr(0, p1);
    close_q = quotes.substr(p1, p2 - p1);
    return true;
}

} // namespace

void Q8Matrix::build(const float * w, size_t n_rows, int n_cols) {
    q.clear();
    d.clear();
    rows = n_rows;
    cols = n_cols;
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    if (cols <= 0 || cols % 32 != 0) return;
    const size_t nb = (size_t) cols / 32;
    const size_t padded = (rows + 3) & ~(size_t) 3;
    q.assign(padded * (size_t) cols, 0);
    d.assign(padded * nb, 0.0f);
    // Packs share one scale over a group of 32 columns up to the whole row. The widest group that gives the weights back
    // is the one they were stored with, so the codes are not rounded a second time.
    for (size_t group = (size_t) cols; ; group /= 2) {
        if (group % 32 != 0) group = 32;
        bool exact = true;
        for (size_t r = 0; r < rows && (exact || group == 32); ++r) {
            const float * row = w + r * (size_t) cols;
            const size_t base = r / 4 * 4;
            for (size_t g0 = 0; g0 < (size_t) cols; g0 += group) {
                const size_t g1 = std::min((size_t) cols, g0 + group);
                float amax = 0.0f;
                for (size_t c = g0; c < g1; ++c) amax = std::max(amax, std::fabs(row[c]));
                const float scale = amax / 127.0f;
                for (size_t c = g0; c < g1; ++c) {
                    const float code = scale > 0.0f ? std::round(row[c] / scale) : 0.0f;
                    exact = exact && std::fabs(code * scale - row[c]) <= 1e-3f * scale;
                    q[base * (size_t) cols + c / 4 * 16 + r % 4 * 4 + c % 4] = (int8_t) code;
                }
                for (size_t b = g0 / 32; b < g1 / 32; ++b) d[base * nb + b * 4 + r % 4] = scale;
            }
        }
        if (exact || group == 32) return;
    }
#else
    (void) w;
#endif
}

void Q8Matrix::take(std::vector<float> & w, size_t n_rows, int n_cols) {
    build(w.data(), n_rows, n_cols);
    if (!empty()) std::vector<float>().swap(w);
}

DecoderPool::DecoderPool(int n_workers) {
    for (int i = 0; i < n_workers; ++i) threads_.emplace_back([this] { work(); });
}

DecoderPool::~DecoderPool() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_work_.notify_all();
    for (std::thread & t : threads_) t.join();
}

static inline void cpu_relax() {
#if defined(__GNUC__) && defined(__aarch64__)
    __asm__ __volatile__("yield");
#elif defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    __builtin_ia32_pause();
#endif
}

void DecoderPool::drain(uint32_t gen) {
    uint64_t s = state_.load(std::memory_order_acquire);
    while ((uint32_t) (s >> 32) == gen && (s & 0xffff) < ((s >> 16) & 0xffff)) {
        if (!state_.compare_exchange_weak(s, s + 1, std::memory_order_acq_rel, std::memory_order_acquire)) continue;
        (*fn_)((int) (s & 0xffff));
        left_.fetch_sub(1, std::memory_order_release);
        s = state_.load(std::memory_order_acquire);
    }
}

void DecoderPool::work() {
    constexpr int kSpin = 1 << 14; // search calls come in quick succession, so wait a moment before sleeping
    auto gen = [&] { return (uint32_t) (state_.load(std::memory_order_acquire) >> 32); };
    uint32_t seen = 0;
    while (true) {
        for (int i = 0; gen() == seen && i < kSpin; ++i) cpu_relax();
        if (gen() == seen) {
            std::unique_lock<std::mutex> lk(mu_);
            ++sleeping_;
            cv_work_.wait(lk, [&] { return stop_ || gen() != seen; });
            --sleeping_;
            if (stop_) return;
        }
        seen = gen();
        drain(seen);
    }
}

void DecoderPool::run(int n, const std::function<void(int)> & fn) {
    if (threads_.empty() || n <= 1 || n > 0xffff) {
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    fn_ = &fn;
    left_.store(n, std::memory_order_relaxed);
    const uint32_t gen = (uint32_t) (state_.load(std::memory_order_relaxed) >> 32) + 1;
    bool wake = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        state_.store((uint64_t) gen << 32 | (uint64_t) n << 16, std::memory_order_release);
        wake = sleeping_ > 0;
    }
    if (wake) cv_work_.notify_all();
    drain(gen);
    while (left_.load(std::memory_order_acquire) > 0) cpu_relax();
}

constexpr size_t kMaxCache = 512; // predictor states kept by ensure_predictor()

uint64_t decoder_host_bytes(const ModelConfig & cfg, uint64_t n_allowed, int beam_size,
                            int max_symbols_per_step, uint64_t out_frames) {
    auto add = [](uint64_t a, uint64_t b) {
        return a > std::numeric_limits<uint64_t>::max() - b ? std::numeric_limits<uint64_t>::max() : a + b;
    };
    auto mul = [](uint64_t a, uint64_t b) {
        return (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) ? std::numeric_limits<uint64_t>::max() : a * b;
    };
    const uint64_t B = (uint64_t) std::max(1, beam_size);
    const uint64_t S = (uint64_t) std::max(1, max_symbols_per_step);
    const bool tdt = cfg.is_tdt();
    // Greedy (RNN-T and TDT) and TDT beam emit up to S tokens per frame; RNN-T beam emits <= 1.
    const uint64_t max_tokens = mul(std::max<uint64_t>(1ull, out_frames), (B == 1 || tdt) ? S : 1ull);
    // tokens + frames + token_log_probs. advance_hypothesis() push_back()s onto a copy whose
    // capacity equals its size, so the vectors can hold up to 2x their length.
    const uint64_t hist = mul(mul(max_tokens, (uint64_t) (sizeof(int32_t) + sizeof(int) + sizeof(float))), 2ull);
    const uint64_t fixed = mul(add(add((uint64_t) cfg.joiner_dim, (uint64_t) cfg.context_size),
                                   mul((uint64_t) cfg.dec_lstm_hidden, 2ull)), sizeof(float));
    const uint64_t lanes = (uint64_t) joiner_batch_size((int) B);
    uint64_t hyps = 1, shells = 1, cache = 0, score_rows = lanes, lists = 0;
    if (B > 1) {
        // decode_beam(): RNN-T keeps B hypotheses per frame. A TDT round makes up to B * B, of which at least B stay on the frame to fill the next round.
        uint64_t per_frame = B, window = 1;
        if (tdt) {
            per_frame = add(mul(S - 1, B * B - B), B * B);
            // Hypotheses wait unpruned until their frame, at most the longest duration away.
            for (int d : cfg.tdt_durations) window = std::max(window, (uint64_t) std::max(0, d));
            window = std::min(window, std::max<uint64_t>(1ull, out_frames));
        }
        // hyps_ (kept until the frame is complete) + its copy in next + new ones, the B parents and the child being built
        hyps = add(mul(2ull, mul(window, per_frame)), add(mul(2ull, B), 2ull));
        shells = 8; // spare capacity of hyps_, cur, next and stay
        cache = mul(std::min<uint64_t>(kMaxCache, mul(max_tokens, B)),
                    add(add(mul(max_tokens, sizeof(int32_t)), fixed), 256ull));
        // RNN-T keeps the rows of all B hypotheses, resize() can hold old + doubled storage.
        if (!tdt) score_rows = mul((B + lanes - 1) / lanes * lanes, 3ull);
        // lses, top, cands, pending, dur_lps and the temporaries of update_predictor()
        lists = add(mul(B, 192ull),
                    mul(add(add((uint64_t) cfg.num_durations, mul((uint64_t) cfg.dec_lstm_hidden, 4ull)),
                            mul((uint64_t) cfg.decoder_dim, 2ull * (uint64_t) cfg.context_size + 4ull)),
                        sizeof(float)));
    }
    const uint64_t per_hyp = add(add(hist, fixed), mul(shells, sizeof(Hypothesis)));
    const uint64_t scratch = add(lists, mul(add(mul(score_rows, n_allowed), mul(lanes, (uint64_t) cfg.joiner_dim)),
                                            sizeof(float)));
    const uint64_t result_spans = mul(max_tokens, add((uint64_t) sizeof(TokenSpan), 16ull));
    return add(add(add(mul(hyps, per_hyp), cache), scratch), result_spans);
}

void HotwordTrie::build(const ModelConfig & cfg, const std::vector<int32_t> & allowed_ids,
                        const std::vector<std::string> & hotwords, float score_bonus) {
    nodes.clear();
    nodes.push_back(HotwordNode{});
    score = (std::isfinite(score_bonus) && score_bonus > 0.0f) ? score_bonus : 0.0f;
    if (hotwords.empty() || score <= 0.0f) return;

    // Build piece -> all allowed equivalent token IDs (multilingual packs with
    // first_block_all can have identical spellings in block 0 and lang block k).
    std::unordered_map<std::string, std::vector<int32_t>> piece_to_ids;
    size_t max_piece_len = 0;
    piece_to_ids.reserve(allowed_ids.size() * 2);
    for (int32_t tid : allowed_ids) {
        if (tid == cfg.blank_id || tid < 0 || tid >= cfg.vocab_size) continue;
        const std::string & p = cfg.tokens[(size_t) tid];
        if (p.empty() || (tid == 12 && p == "\"")) continue;
        piece_to_ids[p].push_back(tid);
        if (p.size() > max_piece_len) max_piece_len = p.size();
    }
    if (piece_to_ids.empty()) return;

    auto tokenize_greedy = [&](const std::string & sp_str) -> std::vector<const std::vector<int32_t> *> {
        std::vector<const std::vector<int32_t> *> seq;
        size_t pos = 0;
        while (pos < sp_str.size()) {
            const size_t max_l = std::min(max_piece_len, sp_str.size() - pos);
            const std::vector<int32_t> * found = nullptr;
            size_t found_len = 0;
            for (size_t l = max_l; l >= 1; --l) {
                auto it = piece_to_ids.find(sp_str.substr(pos, l));
                if (it != piece_to_ids.end()) {
                    found = &it->second;
                    found_len = l;
                    break;
                }
            }
            if (!found || found->empty()) return {};
            seq.push_back(found);
            pos += found_len;
        }
        return seq;
    };

    auto insert_seq = [&](const std::vector<const std::vector<int32_t> *> & seq) {
        if (seq.empty()) return;
        int cur = 0;
        for (const std::vector<int32_t> * tids : seq) {
            // All equivalent IDs for this spelling share one child state.
            int nxt = -1;
            for (int32_t tid : *tids) {
                for (const auto & kv : nodes[(size_t) cur].next) {
                    if (kv.first == tid) { nxt = kv.second; break; }
                }
                if (nxt >= 0) break;
            }
            if (nxt < 0) {
                nxt = (int) nodes.size();
                nodes.push_back(HotwordNode{});
            }
            for (int32_t tid : *tids) {
                bool exists = false;
                for (const auto & kv : nodes[(size_t) cur].next) {
                    if (kv.first == tid) { exists = true; break; }
                }
                if (!exists) {
                    nodes[(size_t) cur].next.emplace_back(tid, nxt);
                }
            }
            cur = nxt;
        }
        nodes[(size_t) cur].is_end = true;
    };

    auto to_sp = [](const std::string & phrase, bool leading_space) -> std::string {
        std::string out;
        if (leading_space) out += "\xE2\x96\x81";
        bool prev_space = false;
        for (unsigned char c : phrase) {
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                if (!prev_space && !out.empty()) out += "\xE2\x96\x81";
                prev_space = true;
            } else {
                out.push_back((char) c);
                prev_space = false;
            }
        }
        return out;
    };

    for (const std::string & raw : hotwords) {
        // Trim ASCII whitespace.
        size_t s = 0, e = raw.size();
        while (s < e && std::isspace((unsigned char) raw[s])) ++s;
        while (e > s && std::isspace((unsigned char) raw[e - 1])) --e;
        if (e <= s) continue;
        std::string clean = raw.substr(s, e - s);
        std::string lower = clean;
        std::transform(lower.begin(), lower.end(), lower.begin(),
                       [](unsigned char c) { return (char) std::tolower(c); });

        insert_seq(tokenize_greedy(to_sp(clean, true)));
        insert_seq(tokenize_greedy(to_sp(clean, false)));
        if (lower != clean) {
            insert_seq(tokenize_greedy(to_sp(lower, true)));
            insert_seq(tokenize_greedy(to_sp(lower, false)));
        }
    }
}

int HotwordTrie::step(int state, int32_t token_id, float & pending, float & delta) const noexcept {
    delta = 0.0f;
    if (empty()) return 0;
    auto find_child = [&](int s) -> int {
        for (const auto & kv : nodes[(size_t) s].next) {
            if (kv.first == token_id) return kv.second;
        }
        return -1;
    };
    int nxt = find_child(state);
    if (nxt >= 0) {
        delta = score;
        if (nodes[(size_t) nxt].is_end) {
            pending = 0.0f;
            // Stay on node if longer phrases extend it, else return to root.
            return nodes[(size_t) nxt].next.empty() ? 0 : nxt;
        }
        pending += score;
        return nxt;
    }
    // Failed partial match: cancel uncommitted partial prefix bonus, then retry from root.
    delta = -pending;
    pending = 0.0f;
    if (state != 0) {
        int root_nxt = find_child(0);
        if (root_nxt >= 0) {
            delta += score;
            if (nodes[(size_t) root_nxt].is_end) {
                return nodes[(size_t) root_nxt].next.empty() ? 0 : root_nxt;
            }
            pending = score;
            return root_nxt;
        }
    }
    return 0;
}

float HotwordTrie::preview_delta(int state, int32_t token_id, float pending) const noexcept {
    if (empty()) return 0.0f;
    float tmp_pending = pending;
    float delta = 0.0f;
    (void) step(state, token_id, tmp_pending, delta);
    return delta;
}

float HotwordTrie::lookup_bonus(int state, int32_t token_id) const noexcept {
    if (empty()) return 0.0f;
    for (const auto & kv : nodes[(size_t) state].next) {
        if (kv.first == token_id) return score;
    }
    if (state != 0) {
        for (const auto & kv : nodes[0].next) {
            if (kv.first == token_id) return score;
        }
    }
    return 0.0f;
}

TransducerDecoder::TransducerDecoder(const TinyAsrModel & model, int lang_id, int beam_size, int max_symbols_per_step,
                                     const std::vector<std::string> & hotwords, float hotword_score, bool chunked)
    : model_(model) {
    reset(lang_id, beam_size, max_symbols_per_step, hotwords, hotword_score, chunked);
}

void TransducerDecoder::reset(int lang_id, int beam_size, int max_symbols_per_step,
                              const std::vector<std::string> & hotwords, float hotword_score, bool chunked) {
    lang_id_ = lang_id;
    chunked_ = chunked;
    beam_size_ = std::max(1, beam_size);
    max_symbols_per_step_ = std::max(1, max_symbols_per_step);
    allowed_ids_ = model_.allowed_token_ids(lang_id_);
    const int J = model_.config().joiner_dim;
    const auto & dj = model_.dj();
    allowed_w_.resize(allowed_ids_.size() * (size_t) J);
    allowed_b_.resize(allowed_ids_.size());
    for (size_t i = 0; i < allowed_ids_.size(); ++i) {
        const int32_t tid = allowed_ids_[i];
        allowed_b_[i] = dj.join_out_b[(size_t) tid];
        std::memcpy(allowed_w_.data() + i * (size_t) J,
                    dj.join_out_w.data() + (size_t) tid * (size_t) J,
                    (size_t) J * sizeof(float));
    }
    allowed_q_ = {};
    if (dj.use_q8) allowed_q_.take(allowed_w_, allowed_ids_.size(), J);
    lstm_inputs_.clear();
    hotwords_.build(model_.config(), allowed_ids_, hotwords, hotword_score);
    global_frame_ = 0;
    pred_cache_.clear();
    const int n_workers = std::min(model_.n_threads(), 4) - 1;
    if (n_workers <= 0) {
        pool_.reset();
    } else if (!pool_ || pool_->size() != n_workers + 1) {
        pool_ = std::make_unique<DecoderPool>(n_workers);
    }

    hyps_.clear();
    hyps_.resize(1);
    init_hypothesis(hyps_[0]);
}

void TransducerDecoder::init_hypothesis(Hypothesis & hyp) const {
    const auto & cfg = model_.config();
    const auto & dj = model_.dj();
    hyp.tokens.clear();
    hyp.frames.clear();
    hyp.token_log_probs.clear();
    hyp.log_prob = 0.0f;
    hyp.skip_frames = 0;
    hyp.hw_state = 0;
    hyp.hw_pending = 0.0f;

    // The released runtime starts with blank in every context slot (model.rs start state).
    // With chunked encoder output, empty slots (-1) before the blank give fewer word errors.
    hyp.ctx.assign((size_t) cfg.context_size, chunked_ ? -1 : cfg.blank_id);
    hyp.ctx.back() = cfg.blank_id;

    // Optional v7 LSTM initializes by stepping through blank_id (SOS).
    if (dj.lstm_hidden > 0) {
        hyp.lstm_h.assign((size_t) dj.lstm_hidden, 0.0f);
        hyp.lstm_c.assign((size_t) dj.lstm_hidden, 0.0f);
        Hypothesis * one = &hyp;
        lstm_step(&one, &cfg.blank_id, 1);
    } else {
        hyp.lstm_h.clear();
        hyp.lstm_c.clear();
    }

    Hypothesis * one = &hyp;
    compute_decoder_proj(&one, 1);
}

void TransducerDecoder::compute_decoder_proj(Hypothesis * const * hyps, size_t n) const {
    const auto & cfg = model_.config();
    const auto & dj = model_.dj();
    const int D = cfg.decoder_dim;
    const int C = cfg.context_size;
    const size_t Ds = (size_t) D;

    std::vector<float> dec_out(n * Ds);
    if (C == 1) {
        for (size_t i = 0; i < n; ++i) {
            const int32_t tok = hyps[i]->ctx[0];
            if (tok >= 0 && tok < cfg.vocab_size) std::memcpy(dec_out.data() + i * Ds, dj.emb.data() + (size_t) tok * Ds, Ds * sizeof(float));
        }
    } else {
        // Grouped Conv1d: groups = D / 4 (group size 4), kernel = k1, out_t = C - k1 + 1.
        const int k1 = dj.conv_k1;
        const int out_t = C - k1 + 1;
        std::vector<float> h1((size_t) out_t * Ds);
        std::vector<float> c2(dj.conv2_k > 1 ? n * Ds : 0);
        for (size_t i = 0; i < n; ++i) {
            std::fill(h1.begin(), h1.end(), 0.0f);
            for (int u = 0; u < out_t; ++u) {
                float * dst = h1.data() + (size_t) u * Ds;
                for (int k = 0; k < k1; ++k) {
                    const int32_t tok = hyps[i]->ctx[(size_t) (u + k)];
                    if (tok < 0 || tok >= cfg.vocab_size) continue;
                    const float * e = dj.emb.data() + (size_t) tok * Ds;
                    for (int g = 0; g < D; g += 4) {
                        const float * w = dj.conv_w.data() + (size_t) g * 4u * (size_t) k1 + k;
                        for (int j = 0; j < 4; ++j) {
                            for (int o = 0; o < 4; ++o) dst[g + o] += w[(size_t) (o * 4 + j) * (size_t) k1] * e[g + j];
                        }
                    }
                }
                for (int c = 0; c < D; ++c) dst[c] = std::max(0.0f, dst[c]); // ReLU
            }
            std::memcpy(dec_out.data() + i * Ds, h1.data() + (size_t) (out_t - 1) * Ds, Ds * sizeof(float));
            if (dj.conv2_k > 1) {
                float * dst = c2.data() + i * Ds;
                for (int c = 0; c < D; ++c) {
                    const float * w = dj.c2_dw_w.data() + (size_t) c * (size_t) dj.conv2_k;
                    float acc = dj.c2_dw_b[(size_t) c];
                    for (int k = 0; k < dj.conv2_k; ++k) acc += w[k] * h1[(size_t) k * Ds + (size_t) c];
                    dst[c] = acc;
                }
            }
        }
        if (dj.conv2_k > 1) {
            // Zapformer gated conv2 branch: v, g = chunk(conv2_in(c2), 2); dec_out += c2_gate * conv2_out(v * silu(g))
            const size_t half = Ds / 2;
            std::vector<float> vg(n * Ds), gated(n * half), proj(n * Ds);
            matmul(dj.c2_in_w.data(), dj.c2_in_b.data(), c2.data(), vg.data(), Ds, D, n);
            for (size_t i = 0; i < n; ++i) {
                for (size_t j = 0; j < half; ++j) gated[i * half + j] = vg[i * Ds + j] * silu_f32(vg[i * Ds + half + j]);
            }
            matmul(dj.c2_out_w.data(), nullptr, gated.data(), proj.data(), Ds, (int) half, n);
            for (size_t j = 0; j < n * Ds; ++j) dec_out[j] += dj.c2_gate * proj[j];
        }
    }

    // Optional v7 LSTM residual
    if (dj.lstm_hidden > 0) {
        const size_t H = (size_t) dj.lstm_hidden;
        std::vector<float> h(n * H), proj(n * Ds);
        for (size_t i = 0; i < n; ++i) std::memcpy(h.data() + i * H, hyps[i]->lstm_h.data(), H * sizeof(float));
        matmul(dj.lstm_proj_q, false, dj.lstm_proj_w.data(), nullptr, h.data(), proj.data(), Ds, (int) H, n);
        for (size_t j = 0; j < n * Ds; ++j) dec_out[j] += dj.lstm_gate * proj[j];
    }

    // Optional per-language decoder embedding
    if (!dj.lang_dec.empty() && lang_id_ >= 0 && lang_id_ < dj.lang_dec_rows) {
        const float * ld = dj.lang_dec.data() + (size_t) lang_id_ * Ds;
        for (size_t i = 0; i < n; ++i) {
            for (size_t r = 0; r < Ds; ++r) dec_out[i * Ds + r] += ld[r];
        }
    }

    // Joiner decoder projection: dec_proj = join_dec_w @ dec_out + join_dec_b
    const size_t J = (size_t) cfg.joiner_dim;
    std::vector<float> out(n * J);
    matmul(dj.join_dec_q, false, dj.join_dec_w.data(), dj.join_dec_b.data(), dec_out.data(), out.data(), J, D, n);
    for (size_t i = 0; i < n; ++i) {
        hyps[i]->dec_proj.assign(out.begin() + (ptrdiff_t) (i * J), out.begin() + (ptrdiff_t) ((i + 1) * J));
    }
}

void TransducerDecoder::advance_hypothesis(Hypothesis & hyp, int32_t token_id, int frame,
                                           float tok_log_prob, bool defer_prediction) const {
    hyp.tokens.push_back(token_id);
    hyp.frames.push_back(frame);
    hyp.token_log_probs.push_back(tok_log_prob);
    if (defer_prediction) {
        hyp.dec_proj.clear();
    } else {
        Hypothesis * one = &hyp;
        update_predictor(&one, 1);
    }
}

const std::vector<float> & TransducerDecoder::lstm_input(int32_t token_id) const {
    constexpr size_t kMaxInputs = 256;
    auto it = lstm_inputs_.find(token_id);
    if (it != lstm_inputs_.end()) return it->second;
    if (lstm_inputs_.size() >= kMaxInputs) lstm_inputs_.clear();
    const auto & dj = model_.dj();
    const int D = model_.config().decoder_dim;
    std::vector<float> gates((size_t) (4 * dj.lstm_hidden));
    matmul(dj.lstm_w_ih.data(), dj.lstm_b_ih.data(), dj.emb.data() + (size_t) token_id * (size_t) D, gates.data(), gates.size(), D, 1);
    for (size_t r = 0; r < gates.size(); ++r) gates[r] += dj.lstm_b_hh[r];
    return lstm_inputs_.emplace(token_id, std::move(gates)).first->second;
}

void TransducerDecoder::lstm_step(Hypothesis * const * hyps, const int32_t * tokens, size_t n) const {
    const auto & dj = model_.dj();
    const size_t H = (size_t) dj.lstm_hidden;
    std::vector<float> h(n * H), gates(n * 4 * H);
    for (size_t i = 0; i < n; ++i) std::memcpy(h.data() + i * H, hyps[i]->lstm_h.data(), H * sizeof(float));
    matmul(dj.lstm_w_hh_q, false, dj.lstm_w_hh.data(), nullptr, h.data(), gates.data(), 4 * H, (int) H, n);
    for (size_t i = 0; i < n; ++i) {
        const std::vector<float> & in = lstm_input(tokens[i]);
        float * g = gates.data() + i * 4 * H;
        float * cell = hyps[i]->lstm_c.data();
        float * out = hyps[i]->lstm_h.data();
        for (size_t j = 0; j < 4 * H; ++j) g[j] += in[j];
        sigmoid_f32(g, g, 2 * H); // input and forget gates
        tanh_f32(g + 2 * H, g + 2 * H, H);
        sigmoid_f32(g + 3 * H, g + 3 * H, H);
        for (size_t j = 0; j < H; ++j) cell[j] = g[H + j] * cell[j] + g[j] * g[2 * H + j];
        tanh_f32(cell, out, H);
        for (size_t j = 0; j < H; ++j) out[j] *= g[3 * H + j];
    }
}

void TransducerDecoder::update_predictor(Hypothesis * const * hyps, size_t n) const {
    std::vector<int32_t> tokens(n);
    for (size_t i = 0; i < n; ++i) {
        auto & ctx = hyps[i]->ctx;
        tokens[i] = hyps[i]->tokens.back();
        std::move(ctx.begin() + 1, ctx.end(), ctx.begin());
        ctx.back() = tokens[i];
    }
    if (model_.dj().lstm_hidden > 0) lstm_step(hyps, tokens.data(), n);
    compute_decoder_proj(hyps, n);
}

void TransducerDecoder::ensure_predictor(std::vector<Hypothesis *> & hyps) {
    std::vector<Hypothesis *> todo;
    auto load = [&](Hypothesis & hyp) {
        auto it = pred_cache_.find(hyp.tokens);
        if (it == pred_cache_.end()) return false;
        hyp.ctx = it->second.ctx;
        hyp.lstm_h = it->second.lstm_h;
        hyp.lstm_c = it->second.lstm_c;
        hyp.dec_proj = it->second.dec_proj;
        return true;
    };
    for (Hypothesis * hyp : hyps) {
        if (hyp->dec_proj.empty() && !load(*hyp)) todo.push_back(hyp);
    }
    if (todo.empty()) return;
    update_predictor(todo.data(), todo.size());
    if (pred_cache_.size() + todo.size() > kMaxCache) pred_cache_.clear();
    for (const Hypothesis * hyp : todo) {
        pred_cache_.emplace(hyp->tokens, PredictorState{ hyp->ctx, hyp->lstm_h, hyp->lstm_c, hyp->dec_proj });
    }
}

void TransducerDecoder::split_rows(size_t rows, size_t work, const std::function<void(size_t, size_t)> & fn) const {
    const size_t n_chunks = pool_ ? (size_t) pool_->size() : 1;
    if (n_chunks <= 1 || work < (1u << 15)) {
        fn(0, rows);
        return;
    }
    // Chunks start on 16-row blocks so every row takes the same kernel path as in one call.
    const size_t step = (rows / n_chunks + 15) & ~(size_t) 15;
    pool_->run((int) ((rows + step - 1) / step), [&](int c) { fn((size_t) c * step, std::min(rows, ((size_t) c + 1) * step)); });
}

void TransducerDecoder::matmul(const float * W, const float * bias, const float * x, float * y, size_t rows, int cols, size_t n) const {
    split_rows(rows, rows * (size_t) cols * n, [&](size_t r0, size_t r1) {
        matmul_f32(W + r0 * (size_t) cols, bias ? bias + r0 : nullptr, x, y + r0, r1 - r0, cols, n, rows);
    });
}

void TransducerDecoder::matmul(const Q8Matrix & q, bool wide, const float * W, const float * bias, const float * x, float * y,
                               size_t rows, int cols, size_t n) const {
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    if (!q.empty()) {
        const size_t C = (size_t) cols;
        const size_t nb = C / 32;
        const size_t m = wide ? 2 * n : n;
        std::vector<int8_t> xq(m * C);
        std::vector<float> xd(m * nb);
        std::vector<float> wide_y(wide ? m * rows : 0);
        if (wide) {
            for (size_t i = 0; i < n; ++i) {
                quantize_q16(x + i * C, C, xq.data() + 2 * i * C, xq.data() + (2 * i + 1) * C,
                             xd.data() + 2 * i * nb, xd.data() + (2 * i + 1) * nb);
            }
        } else {
            quantize_q8(x, xq.size(), xq.data(), xd.data());
        }
        float * out = wide ? wide_y.data() : y;
        const float * b = wide ? nullptr : bias;
        split_rows(rows, rows * C * m / 4, [&](size_t r0, size_t r1) {
            for (size_t i = 0; i < m; i += 4) {
                const int8_t * c = xq.data() + i * C;
                const float * d = xd.data() + i * nb;
                float * yi = out + i * rows;
                switch (std::min<size_t>(m - i, 4)) {
                    case 1: matmul_q8_rows<1>(q, b, c, d, yi, r0, r1, rows); break;
                    case 2: matmul_q8_rows<2>(q, b, c, d, yi, r0, r1, rows); break;
                    case 3: matmul_q8_rows<3>(q, b, c, d, yi, r0, r1, rows); break;
                    default: matmul_q8_rows<4>(q, b, c, d, yi, r0, r1, rows); break;
                }
            }
            for (size_t i = 0; wide && i < n; ++i) {
                const float * hi = out + 2 * i * rows;
                const float * lo = hi + rows;
                for (size_t r = r0; r < r1; ++r) y[i * rows + r] = (bias ? bias[r] : 0.0f) + (hi[r] + lo[r]);
            }
        });
        return;
    }
#endif
    (void) q;
    (void) wide;
    matmul(W, bias, x, y, rows, cols, n);
}

void TransducerDecoder::project_encoder(const float * enc_out, int n_frames, std::vector<float> & enc_proj) const {
    const auto & cfg = model_.config();
    const auto & dj = model_.dj();
    const int E = cfg.encoder_out_dim;
    const int J = cfg.joiner_dim;
    enc_proj.resize((size_t) n_frames * (size_t) J);
    matmul(dj.join_enc_w.data(), dj.join_enc_b.data(), enc_out, enc_proj.data(), (size_t) J, E, (size_t) n_frames);
}

bool TransducerDecoder::decode_frames(const float * enc_out, int n_frames,
                                      const std::atomic<uint64_t> * cancel_gen,
                                      uint64_t start_gen) {
    if (!enc_out || n_frames <= 0) return true;
    if (cancel_gen && cancel_gen->load(std::memory_order_relaxed) != start_gen) {
        return false;
    }
    std::vector<float> enc_proj;
    project_encoder(enc_out, n_frames, enc_proj);
    if (cancel_gen && cancel_gen->load(std::memory_order_relaxed) != start_gen) {
        return false;
    }
    const bool ok = (beam_size_ <= 1)
        ? decode_greedy(enc_proj, n_frames, cancel_gen, start_gen)
        : decode_beam(enc_proj, n_frames, cancel_gen, start_gen);
    if (ok) {
        global_frame_ += n_frames;
    }
    return ok;
}

bool TransducerDecoder::decode_greedy(const std::vector<float> & enc_proj, int n_frames,
                                      const std::atomic<uint64_t> * cancel_gen, uint64_t start_gen) {
    const auto & cfg = model_.config();
    const auto & dj = model_.dj();
    const int J = cfg.joiner_dim;
    const bool tdt = cfg.is_tdt();
    Hypothesis & hyp = hyps_[0];

    const size_t n_allowed = allowed_ids_.size();
    std::vector<float> h((size_t) J);
    std::vector<float> logits(n_allowed);
    int t = hyp.skip_frames;
    hyp.skip_frames = 0;

    while (t < n_frames) {
        if (cancel_gen && cancel_gen->load(std::memory_order_relaxed) != start_gen) {
            return false;
        }
        const float * ep = enc_proj.data() + (size_t) t * (size_t) J;
        int emitted = 0;
        while (true) {
            if (cancel_gen && cancel_gen->load(std::memory_order_relaxed) != start_gen) {
                return false;
            }
            for (int j = 0; j < J; ++j) {
                h[(size_t) j] = std::tanh(ep[j] + hyp.dec_proj[(size_t) j]);
            }

            // Compute logits over packed allowed vocabulary rows, then argmax with exact hotword delta.
            matmul(allowed_q_, true, allowed_w_.data(), allowed_b_.data(), h.data(), logits.data(), n_allowed, J, 1);
            int32_t best_id = cfg.blank_id;
            size_t best_idx = 0;
            float best_score = -std::numeric_limits<float>::infinity();
            float max_l = -std::numeric_limits<float>::infinity();
            const bool use_hw = !hotwords_.empty();
            for (size_t i = 0; i < n_allowed; ++i) {
                const float v = logits[i];
                if (v > max_l) max_l = v;
                const int32_t tid = allowed_ids_[i];
                const float biased = (use_hw && tid != cfg.blank_id)
                                         ? (v + hotwords_.preview_delta(hyp.hw_state, tid, hyp.hw_pending))
                                         : v;
                if (biased > best_score) {
                    best_score = biased;
                    best_id = tid;
                    best_idx = i;
                }
            }

            auto token_logp = [&]() -> float {
                double sum_exp = 0.0;
                for (size_t i = 0; i < n_allowed; ++i) {
                    sum_exp += std::exp((double) (logits[i] - max_l));
                }
                return logits[best_idx] - (max_l + (float) std::log(sum_exp));
            };

            if (!tdt) {
                if (best_id == cfg.blank_id) {
                    ++t;
                    break;
                }
                const float lp = token_logp();
                float hw_delta = 0.0f;
                if (use_hw) {
                    hyp.hw_state = hotwords_.step(hyp.hw_state, best_id, hyp.hw_pending, hw_delta);
                }
                hyp.log_prob += lp + hw_delta;
                advance_hypothesis(hyp, best_id, global_frame_ + t, lp);
                if (++emitted >= max_symbols_per_step_) {
                    ++t;
                    break;
                }
            } else {
                int best_di = 0;
                float best_dv = -std::numeric_limits<float>::infinity();
                for (int d = 0; d < cfg.num_durations; ++d) {
                    const float dv = dj.join_dur_b[(size_t) d] +
                                     dot_f32(dj.join_dur_w.data() + (size_t) d * (size_t) J, h.data(), J);
                    if (dv > best_dv) {
                        best_dv = dv;
                        best_di = d;
                    }
                }
                const int step = cfg.tdt_durations[(size_t) best_di];
                if (best_id == cfg.blank_id) {
                    t += std::max(1, step);
                    break;
                }
                const float lp = token_logp();
                float hw_delta = 0.0f;
                if (use_hw) {
                    hyp.hw_state = hotwords_.step(hyp.hw_state, best_id, hyp.hw_pending, hw_delta);
                }
                hyp.log_prob += lp + hw_delta;
                advance_hypothesis(hyp, best_id, global_frame_ + t, lp);
                if (step > 0) {
                    t += step;
                    break;
                }
                if (++emitted >= max_symbols_per_step_) {
                    ++t;
                    break;
                }
            }
        }
    }

    if (t > n_frames) {
        hyp.skip_frames = t - n_frames;
    }
    return true;
}

// Same search as the released runtime (model.rs beam search): hypotheses wait in `hyps_` until their frame
// (skip_frames == 0), and only the hypotheses on one frame compete with each other.
bool TransducerDecoder::decode_beam(const std::vector<float> & enc_proj, int n_frames,
                                    const std::atomic<uint64_t> * cancel_gen, uint64_t start_gen) {
    const auto & cfg = model_.config();
    const auto & dj = model_.dj();
    const int J = cfg.joiner_dim;
    const bool tdt = cfg.is_tdt();
    const int n_dur = tdt ? cfg.num_durations : 0;
    const size_t B = (size_t) beam_size_;
    const size_t n_allowed = allowed_ids_.size();
    const bool use_hw = !hotwords_.empty();

    struct Cand {
        float score;
        size_t hyp;
        size_t idx; // in allowed_ids_
        int step;   // frames to advance, 0 = stay
    };

    const size_t batch = joiner_batch_size(beam_size_);
    std::vector<float> hidden(batch * (size_t) J);
    std::vector<float> scores(batch * n_allowed);
    std::vector<float> lses(B);
    std::vector<float> dur_lps((size_t) n_dur);
    std::vector<std::pair<float, size_t>> top;
    std::vector<Cand> cands;
    std::vector<Hypothesis *> pending;

    // Sorted insert, equal scores keep the earlier entry first.
    auto insert_cand = [&](const Cand & c) {
        if (cands.size() >= B && !(c.score > cands.back().score)) return;
        size_t pos = cands.size();
        while (pos > 0 && c.score > cands[pos - 1].score) --pos;
        cands.insert(cands.begin() + (ptrdiff_t) pos, c);
        if (cands.size() > B) cands.pop_back();
    };

    // Equal token histories on the same frame add their probabilities, the first one is kept.
    auto push_merge = [](std::vector<Hypothesis> & list, Hypothesis && hyp) {
        for (Hypothesis & o : list) {
            if (o.skip_frames == hyp.skip_frames && o.tokens == hyp.tokens) {
                o.log_prob = log_add_exp(o.log_prob, hyp.log_prob);
                return;
            }
        }
        list.push_back(std::move(hyp));
    };

    for (int t = 0; t < n_frames; ++t) {
        const float * ep = enc_proj.data() + (size_t) t * (size_t) J;
        std::vector<Hypothesis> cur;
        std::vector<Hypothesis> next; // skip_frames counts from frame t + 1
        // Copy, so a cancel or an exception inside the frame leaves the hypotheses of the last full frame in `hyps_`.
        for (const Hypothesis & hyp : hyps_) {
            if (hyp.skip_frames == 0) {
                cur.push_back(hyp);
            } else {
                next.push_back(hyp);
                next.back().skip_frames -= 1;
            }
        }

        // The released runtime uses 6 rounds (TDT_MAX_SYM + 1), the same as max_symbols_per_step = 6.
        const int rounds = tdt ? max_symbols_per_step_ : 1;
        for (int round = 0; round < rounds && !cur.empty(); ++round) {
            if (cancel_gen && cancel_gen->load(std::memory_order_relaxed) != start_gen) {
                return false;
            }
            const size_t keep = std::min(B, cur.size());
            for (size_t i = 0; tdt && i < keep; ++i) {
                size_t best = i;
                for (size_t j = i + 1; j < cur.size(); ++j) {
                    if (cur[j].log_prob > cur[best].log_prob) best = j;
                }
                std::swap(cur[i], cur[best]);
            }
            cur.resize(keep);

            pending.clear();
            for (Hypothesis & hyp : cur) pending.push_back(&hyp);
            ensure_predictor(pending);

            std::vector<Hypothesis> stay;
            auto apply_cands = [&]() {
                for (const Cand & c : cands) {
                    const int32_t tid = allowed_ids_[c.idx];
                    Hypothesis hyp = cur[c.hyp];
                    if (tid != cfg.blank_id) {
                        const size_t row = tdt ? c.hyp % batch : c.hyp;
                        const float tok_lp = scores[row * n_allowed + c.idx] - lses[c.hyp];
                        float hw_delta = 0.0f;
                        if (use_hw) hyp.hw_state = hotwords_.step(hyp.hw_state, tid, hyp.hw_pending, hw_delta);
                        advance_hypothesis(hyp, tid, global_frame_ + t, tok_lp, /*defer_prediction=*/true);
                    }
                    hyp.log_prob = c.score;
                    hyp.skip_frames = std::max(0, c.step - 1);
                    push_merge(c.step == 0 ? stay : next, std::move(hyp));
                }
            };

            if (!tdt) {
                // all lanes stay in `scores` until the candidates of every hypothesis are ranked
                scores.resize(((keep + batch - 1) / batch) * batch * n_allowed);
            }
            cands.clear();
            for (size_t hi = 0; hi < keep; ++hi) {
                const size_t lane = hi % batch;
                const size_t row0 = tdt ? 0 : hi - lane;
                if (lane == 0) {
                    const size_t count = std::min(batch, keep - hi);
                    for (size_t i = 0; i < count; ++i) {
                        const auto & proj = cur[hi + i].dec_proj;
                        float * dst = hidden.data() + i * (size_t) J;
                        for (int j = 0; j < J; ++j) dst[j] = ep[j] + proj[(size_t) j];
                        tanh_f32(dst, dst, (size_t) J);
                    }
                    matmul(allowed_q_, true, allowed_w_.data(), allowed_b_.data(), hidden.data(), scores.data() + row0 * n_allowed, n_allowed, J, count);
                }
                const Hypothesis & hyp = cur[hi];
                const float * logits = scores.data() + (row0 + lane) * n_allowed;
                lses[hi] = log_sum_exp(logits, n_allowed);

                auto hw_bonus = [&](size_t i) -> float {
                    const int32_t tid = allowed_ids_[i];
                    return use_hw && tid != cfg.blank_id ? hotwords_.preview_delta(hyp.hw_state, tid, hyp.hw_pending) : 0.0f;
                };

                top.clear();
                for (size_t i = 0; i < n_allowed; ++i) {
#if defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
                    // Skip 16 tokens at once while none of them beats the worst kept one.
                    while (!use_hw && top.size() >= B && i + 16 <= n_allowed) {
                        const float32x4_t a = vmaxq_f32(vld1q_f32(logits + i), vld1q_f32(logits + i + 4));
                        const float32x4_t b = vmaxq_f32(vld1q_f32(logits + i + 8), vld1q_f32(logits + i + 12));
                        if (vmaxvq_f32(vmaxq_f32(a, b)) - lses[hi] > top.back().first) break;
                        i += 16;
                    }
                    if (i == n_allowed) break;
#endif
                    const float v = logits[i] - lses[hi] + hw_bonus(i);
                    if (top.size() >= B && !(v > top.back().first)) continue;
                    size_t pos = top.size();
                    while (pos > 0 && v > top[pos - 1].first) --pos;
                    top.insert(top.begin() + (ptrdiff_t) pos, { v, i });
                    if (top.size() > B) top.pop_back();
                }

                if (!tdt) {
                    for (const auto & tk : top) insert_cand({ hyp.log_prob + tk.first, hi, tk.second, 1 });
                    continue;
                }

                const float * h = hidden.data() + lane * (size_t) J;
                for (int d = 0; d < n_dur; ++d) {
                    dur_lps[(size_t) d] = dj.join_dur_b[(size_t) d] + dot_f32(dj.join_dur_w.data() + (size_t) d * (size_t) J, h, J);
                }
                const float dur_lse = log_sum_exp(dur_lps.data(), (size_t) n_dur);

                // Each hypothesis keeps its own best B (token, duration) pairs.
                cands.clear();
                for (const auto & tk : top) {
                    const bool blank = allowed_ids_[tk.second] == cfg.blank_id;
                    for (int d = 0; d < n_dur; ++d) {
                        const int step = cfg.tdt_durations[(size_t) d];
                        if (blank && step < 1) continue; // a blank must advance
                        insert_cand({ hyp.log_prob + tk.first + (dur_lps[(size_t) d] - dur_lse), hi, tk.second, step });
                    }
                }
                apply_cands();
            }
            if (!tdt) apply_cands();
            cur = std::move(stay);
        }
        // Still on this frame after the last round: move on by one frame.
        for (Hypothesis & hyp : cur) push_merge(next, std::move(hyp));
        // Chunked encoder output is less certain, waiting hypotheses that skip it would win with too few tokens.
        if (tdt && chunked_ && next.size() > B) {
            std::stable_sort(next.begin(), next.end(), [](const Hypothesis & x, const Hypothesis & y) { return x.log_prob > y.log_prob; });
            next.resize(B);
        }
        hyps_ = std::move(next);
    }
    return true;
}

void TransducerDecoder::extract_result(Result & out, bool finalized) const {
    const auto & cfg = model_.config();
    out.language = cfg.lang_codes[(size_t) lang_id_];
    out.encoder_frames = global_frame_;
    out.tokens.clear();
    out.mean_log_prob = 0.0f;
    if (hyps_.empty()) {
        out.text.clear();
        return;
    }
    // Equal token histories that wait for different frames count as one result. On equal scores the later one wins.
    const Hypothesis * best_ptr = nullptr;
    float best_score = 0.0f;
    for (size_t i = 0; i < hyps_.size(); ++i) {
        const auto same = [&](const Hypothesis & o) { return o.tokens == hyps_[i].tokens; };
        if (std::any_of(hyps_.begin(), hyps_.begin() + (ptrdiff_t) i, same)) continue;
        float score = hyps_[i].log_prob;
        for (size_t j = i + 1; j < hyps_.size(); ++j) {
            if (same(hyps_[j])) score = log_add_exp(score, hyps_[j].log_prob);
        }
        if (finalized && !hotwords_.empty()) score -= hyps_[i].hw_pending;
        if (!best_ptr || !(score < best_score)) {
            best_ptr = &hyps_[i];
            best_score = score;
        }
    }
    const Hypothesis & best = *best_ptr;
    out.tokens.reserve(best.tokens.size());
    const double frame_step_s = 0.02 * (double) cfg.output_downsampling_factor;
    double lp_sum = 0.0;
    int lp_count = 0;
    for (size_t i = 0; i < best.tokens.size(); ++i) {
        const int32_t tid = best.tokens[i];
        const int fr = best.frames[i];
        const float lp = (i < best.token_log_probs.size()) ? best.token_log_probs[i] : 0.0f;
        out.tokens.push_back({ tid, cfg.tokens[(size_t) tid], fr, (double) fr * frame_step_s, lp });
        // Average over content tokens (exclude <eou> marker id 12).
        if (!(tid == 12 && cfg.tokens[(size_t) tid] == "\"")) {
            lp_sum += (double) lp;
            ++lp_count;
        }
    }
    out.mean_log_prob = (lp_count > 0) ? (float) (lp_sum / (double) lp_count) : 0.0f;
    out.text = format_tokens(cfg, lang_id_, best.tokens);
}

std::string TransducerDecoder::format_tokens(const ModelConfig & cfg, int lang_id, const std::vector<int32_t> & ids) {
    static const std::string kSpMark = "\xE2\x96\x81"; // U+2581 ▁
    static const std::string kOpenQ  = "\xC2\xAB";     // «
    static const std::string kCloseQ = "\xC2\xBB";     // »

    std::vector<std::string> words;
    bool pending_space = false;

    for (int32_t tid : ids) {
        if (tid < 0 || tid >= cfg.vocab_size || tid == cfg.blank_id) continue;
        const std::string & p = cfg.tokens[(size_t) tid];
        if (p.empty() || p == "<blk>" || p == "<sos/eos>" || p == "<unk>" || p == "<unused>") continue;
        if (p.rfind("<reserved", 0) == 0 || p.rfind("<dup:", 0) == 0) continue;
        // TinyASR v5.6: shared id 12 ("\"" in piece table) is the <eou> marker.
        if (tid == 12 && p == "\"") continue;

        size_t cur = 0;
        while (cur < p.size()) {
            const size_t at = p.find(kSpMark, cur);
            if (at == cur) {
                pending_space = true;
                cur += kSpMark.size();
                continue;
            }
            const size_t seg_end = (at == std::string::npos) ? p.size() : at;
            std::string seg = p.substr(cur, seg_end - cur);
            const bool starts_word = pending_space || words.empty();
            pending_space = false;
            if (!seg.empty()) {
                if (starts_word) {
                    words.push_back(std::move(seg));
                } else {
                    words.back() += seg;
                }
            }
            if (at == std::string::npos) break;
            pending_space = true;
            cur = at + kSpMark.size();
        }
    }

    balance_quotes(words);

    std::string open_q, close_q;
    const bool map_quotes = (lang_id >= 0 && lang_id < (int) cfg.langs.size()) &&
                            split_quote_pair(cfg.langs[(size_t) lang_id].quotes, open_q, close_q);

    std::string text;
    for (size_t i = 0; i < words.size(); ++i) {
        if (map_quotes) {
            replace_all(words[i], kOpenQ, open_q);
            replace_all(words[i], kCloseQ, close_q);
        }
        if (i > 0) text.push_back(' ');
        text += words[i];
    }

    size_t start = 0;
    while (start < text.size() && text[start] == ' ') ++start;
    size_t end = text.size();
    while (end > start && text[end - 1] == ' ') --end;
    return text.substr(start, end - start);
}

} // namespace parakeet::tinyasr::detail
