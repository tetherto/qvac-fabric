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

// 4-row blocked GEMV y[r] = bias[r] + dot(W[r], x) over contiguous [rows, cols].
// Sharing x loads across 4 rows keeps the inner loop compute-bound with explicit
// NEON FMA on ARM64 (macOS/Linux/iOS/Android) and 4-way unrolling elsewhere.
void matvec_bias_f32(const float * __restrict W, const float * __restrict bias,
                     const float * __restrict x, float * __restrict y,
                     size_t rows, int cols) {
    size_t r = 0;
#if defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
    for (; r + 3 < rows; r += 4) {
        const float * __restrict w0 = W + (r + 0) * (size_t) cols;
        const float * __restrict w1 = W + (r + 1) * (size_t) cols;
        const float * __restrict w2 = W + (r + 2) * (size_t) cols;
        const float * __restrict w3 = W + (r + 3) * (size_t) cols;
        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f);
        int k = 0;
        for (; k + 3 < cols; k += 4) {
            const float32x4_t xv = vld1q_f32(x + k);
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + k), xv);
            a1 = vfmaq_f32(a1, vld1q_f32(w1 + k), xv);
            a2 = vfmaq_f32(a2, vld1q_f32(w2 + k), xv);
            a3 = vfmaq_f32(a3, vld1q_f32(w3 + k), xv);
        }
        float s0 = vaddvq_f32(a0);
        float s1 = vaddvq_f32(a1);
        float s2 = vaddvq_f32(a2);
        float s3 = vaddvq_f32(a3);
        for (; k < cols; ++k) {
            const float xk = x[k];
            s0 += w0[k] * xk;
            s1 += w1[k] * xk;
            s2 += w2[k] * xk;
            s3 += w3[k] * xk;
        }
        y[r + 0] = bias[r + 0] + s0;
        y[r + 1] = bias[r + 1] + s1;
        y[r + 2] = bias[r + 2] + s2;
        y[r + 3] = bias[r + 3] + s3;
    }
#else
    for (; r + 3 < rows; r += 4) {
        const float * __restrict w0 = W + (r + 0) * (size_t) cols;
        const float * __restrict w1 = W + (r + 1) * (size_t) cols;
        const float * __restrict w2 = W + (r + 2) * (size_t) cols;
        const float * __restrict w3 = W + (r + 3) * (size_t) cols;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int k = 0; k < cols; ++k) {
            const float xk = x[k];
            a0 += w0[k] * xk;
            a1 += w1[k] * xk;
            a2 += w2[k] * xk;
            a3 += w3[k] * xk;
        }
        y[r + 0] = bias[r + 0] + a0;
        y[r + 1] = bias[r + 1] + a1;
        y[r + 2] = bias[r + 2] + a2;
        y[r + 3] = bias[r + 3] + a3;
    }
#endif
    for (; r < rows; ++r) {
        y[r] = bias[r] + dot_f32(W + r * (size_t) cols, x, cols);
    }
}

#if defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
// N beam entries share each weight load; per-row reduction order matches matvec_bias_f32.
template <int N>
void joiner_block(const float * W, const float * bias, const float * x, float * y,
                  size_t rows, int cols, size_t ldy) {
    size_t r = 0;
    for (; r + 3 < rows; r += 4) {
        float32x4_t acc[N][4] = {};
        for (int k = 0; k < cols; k += 4) {
            float32x4_t v[N];
            for (int i = 0; i < N; ++i) v[i] = vld1q_f32(x + (size_t) i * cols + k);
            for (int j = 0; j < 4; ++j) {
                const auto w = vld1q_f32(W + (r + j) * cols + k);
                for (int i = 0; i < N; ++i) acc[i][j] = vfmaq_f32(acc[i][j], w, v[i]);
            }
        }
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < 4; ++j) y[i * ldy + r + j] = bias[r + j] + vaddvq_f32(acc[i][j]);
        }
    }
    for (; r < rows; ++r) {
        for (int i = 0; i < N; ++i) y[i * ldy + r] = bias[r] + dot_f32(W + r * cols, x + (size_t) i * cols, cols);
    }
}
#endif

// Apply the same joiner weights to up to four beam entries, preserving GEMV reduction order.
// `ldy` is the row stride of y, so callers can split rows across threads.
void joiner_batch(const float * W, const float * bias, const float * x, float * y,
                  size_t rows, int cols, size_t count, size_t ldy) {
#if defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
    if (cols % 4 == 0) {
        switch (count) {
            case 4: joiner_block<4>(W, bias, x, y, rows, cols, ldy); return;
            case 3: joiner_block<3>(W, bias, x, y, rows, cols, ldy); return;
            case 2: joiner_block<2>(W, bias, x, y, rows, cols, ldy); return;
            default: break;
        }
    }
#endif
    for (size_t i = 0; i < count; ++i) {
        matvec_bias_f32(W, bias, x + i * cols, y + i * ldy, rows, cols);
    }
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
    for (size_t i = 0; i < n; ++i) sum += std::exp(v[i] - m);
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

void DecoderPool::drain() {
    for (int i = next_.fetch_add(1); i < n_tasks_; i = next_.fetch_add(1)) (*fn_)(i);
}

void DecoderPool::work() {
    uint64_t seen = 0;
    while (true) {
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_work_.wait(lk, [&] { return stop_ || gen_ != seen; });
            if (stop_) return;
            seen = gen_;
        }
        drain();
        std::lock_guard<std::mutex> lk(mu_);
        if (--busy_ == 0) cv_done_.notify_one();
    }
}

void DecoderPool::run(int n, const std::function<void(int)> & fn) {
    if (threads_.empty() || n <= 1) {
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        fn_ = &fn;
        n_tasks_ = n;
        next_.store(0);
        busy_ = (int) threads_.size();
        ++gen_;
    }
    cv_work_.notify_all();
    drain();
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&] { return busy_ == 0; });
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
                                     const std::vector<std::string> & hotwords, float hotword_score)
    : model_(model) {
    reset(lang_id, beam_size, max_symbols_per_step, hotwords, hotword_score);
}

void TransducerDecoder::reset(int lang_id, int beam_size, int max_symbols_per_step,
                              const std::vector<std::string> & hotwords, float hotword_score) {
    lang_id_ = lang_id;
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
    hyp.ctx.assign((size_t) cfg.context_size, cfg.blank_id);

    // Optional v7 LSTM initializes by stepping through blank_id (SOS).
    if (dj.lstm_hidden > 0) {
        hyp.lstm_h.assign((size_t) dj.lstm_hidden, 0.0f);
        hyp.lstm_c.assign((size_t) dj.lstm_hidden, 0.0f);
        const float * emb_row = dj.emb.data() + (size_t) cfg.blank_id * (size_t) cfg.decoder_dim;
        const int H = dj.lstm_hidden;
        const int D = cfg.decoder_dim;
        std::vector<float> gates((size_t) (4 * H));
        for (int r = 0; r < 4 * H; ++r) {
            gates[(size_t) r] = dj.lstm_b_ih[(size_t) r] + dj.lstm_b_hh[(size_t) r] +
                                dot_f32(dj.lstm_w_ih.data() + (size_t) r * (size_t) D, emb_row, D);
        }
        for (int i = 0; i < H; ++i) {
            const float ig = sigmoid_f32(gates[(size_t) i]);
            const float fg = sigmoid_f32(gates[(size_t) (H + i)]);
            const float gg = std::tanh(gates[(size_t) (2 * H + i)]);
            const float og = sigmoid_f32(gates[(size_t) (3 * H + i)]);
            const float nc = fg * hyp.lstm_c[(size_t) i] + ig * gg;
            hyp.lstm_c[(size_t) i] = nc;
            hyp.lstm_h[(size_t) i] = og * std::tanh(nc);
        }
    } else {
        hyp.lstm_h.clear();
        hyp.lstm_c.clear();
    }

    compute_decoder_proj(hyp);
}

void TransducerDecoder::compute_decoder_proj(Hypothesis & hyp) const {
    const auto & cfg = model_.config();
    const auto & dj = model_.dj();
    const int D = cfg.decoder_dim;
    const int C = cfg.context_size;

    // Gather context embeddings: emb_ctx[t, d] for t = 0..C-1.
    std::vector<float> emb_ctx((size_t) C * (size_t) D, 0.0f);
    for (int t = 0; t < C; ++t) {
        const int32_t tok = hyp.ctx[(size_t) t];
        if (tok >= 0 && tok < cfg.vocab_size) {
            const float * src = dj.emb.data() + (size_t) tok * (size_t) D;
            std::memcpy(emb_ctx.data() + (size_t) t * (size_t) D, src, (size_t) D * sizeof(float));
        }
    }

    std::vector<float> dec_out((size_t) D, 0.0f);
    if (C == 1) {
        std::memcpy(dec_out.data(), emb_ctx.data(), (size_t) D * sizeof(float));
    } else {
        // Grouped Conv1d: groups = D / 4 (group size 4), kernel = k1, out_t = C - k1 + 1.
        const int k1 = dj.conv_k1;
        const int out_t = C - k1 + 1;
        std::vector<float> h1((size_t) out_t * (size_t) D, 0.0f);
        for (int u = 0; u < out_t; ++u) {
            float * dst_u = h1.data() + (size_t) u * (size_t) D;
            for (int c = 0; c < D; ++c) {
                const int g_base = (c / 4) * 4;
                const float * w_c = dj.conv_w.data() + (size_t) c * 4u * (size_t) k1;
                float acc = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    const float * w_cj = w_c + (size_t) j * (size_t) k1;
                    for (int k = 0; k < k1; ++k) {
                        acc += w_cj[k] * emb_ctx[(size_t) (u + k) * (size_t) D + (size_t) (g_base + j)];
                    }
                }
                dst_u[c] = acc > 0.0f ? acc : 0.0f; // ReLU
            }
        }

        if (dj.conv2_k > 1) {
            // Zapformer gated conv2 branch:
            // h1_aligned = h1[out_t - 1]
            // c2 = conv2_dw(h1)  -> [D]
            // v, g = chunk(conv2_in(c2), 2)
            // dec_out = h1_aligned + c2_gate * conv2_out(v * silu(g))
            const float * h1_last = h1.data() + (size_t) (out_t - 1) * (size_t) D;
            std::vector<float> c2((size_t) D);
            for (int c = 0; c < D; ++c) {
                const float * w = dj.c2_dw_w.data() + (size_t) c * (size_t) dj.conv2_k;
                float acc = dj.c2_dw_b[(size_t) c];
                for (int k = 0; k < dj.conv2_k; ++k) {
                    acc += w[k] * h1[(size_t) k * (size_t) D + (size_t) c];
                }
                c2[(size_t) c] = acc;
            }
            const int half = D / 2;
            std::vector<float> vg((size_t) D);
            for_rows(D, D, [&](int r0, int r1) {
                for (int r = r0; r < r1; ++r) {
                    vg[(size_t) r] = dj.c2_in_b[(size_t) r] +
                                     dot_f32(dj.c2_in_w.data() + (size_t) r * (size_t) D, c2.data(), D);
                }
            });
            std::vector<float> gated((size_t) half);
            for (int i = 0; i < half; ++i) {
                gated[(size_t) i] = vg[(size_t) i] * silu_f32(vg[(size_t) (half + i)]);
            }
            for_rows(D, half, [&](int r0, int r1) {
                for (int r = r0; r < r1; ++r) {
                    const float proj = dot_f32(dj.c2_out_w.data() + (size_t) r * (size_t) half, gated.data(), half);
                    dec_out[(size_t) r] = h1_last[r] + dj.c2_gate * proj;
                }
            });
        } else {
            std::memcpy(dec_out.data(), h1.data(), (size_t) D * sizeof(float));
        }
    }

    // Optional v7 LSTM residual
    if (dj.lstm_hidden > 0) {
        const int H = dj.lstm_hidden;
        for_rows(D, H, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                dec_out[(size_t) r] += dj.lstm_gate *
                                       dot_f32(dj.lstm_proj_w.data() + (size_t) r * (size_t) H, hyp.lstm_h.data(), H);
            }
        });
    }

    // Optional per-language decoder embedding
    if (!dj.lang_dec.empty() && lang_id_ >= 0 && lang_id_ < dj.lang_dec_rows) {
        const float * ld = dj.lang_dec.data() + (size_t) lang_id_ * (size_t) D;
        for (int r = 0; r < D; ++r) {
            dec_out[(size_t) r] += ld[r];
        }
    }

    // Joiner decoder projection: dec_proj = join_dec_w @ dec_out + join_dec_b
    const int J = cfg.joiner_dim;
    hyp.dec_proj.resize((size_t) J);
    for_rows(J, D, [&](int j0, int j1) {
        for (int j = j0; j < j1; ++j) {
            hyp.dec_proj[(size_t) j] = dj.join_dec_b[(size_t) j] +
                                       dot_f32(dj.join_dec_w.data() + (size_t) j * (size_t) D, dec_out.data(), D);
        }
    });
}

void TransducerDecoder::advance_hypothesis(Hypothesis & hyp, int32_t token_id, int frame,
                                           float tok_log_prob, bool defer_prediction) const {
    hyp.tokens.push_back(token_id);
    hyp.frames.push_back(frame);
    hyp.token_log_probs.push_back(tok_log_prob);
    if (defer_prediction) {
        hyp.dec_proj.clear();
    } else {
        update_predictor(hyp);
    }
}

void TransducerDecoder::update_predictor(Hypothesis & hyp) const {
    const auto & cfg = model_.config();
    const auto & dj = model_.dj();
    const int32_t token_id = hyp.tokens.back();

    for (int i = 0; i + 1 < cfg.context_size; ++i) {
        hyp.ctx[(size_t) i] = hyp.ctx[(size_t) (i + 1)];
    }
    hyp.ctx.back() = token_id;

    if (dj.lstm_hidden > 0) {
        const int H = dj.lstm_hidden;
        const int D = cfg.decoder_dim;
        const float * emb_row = dj.emb.data() + (size_t) token_id * (size_t) D;
        std::vector<float> gates((size_t) (4 * H));
        for_rows(4 * H, D + H, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                gates[(size_t) r] = dj.lstm_b_ih[(size_t) r] + dj.lstm_b_hh[(size_t) r] +
                                    dot_f32(dj.lstm_w_ih.data() + (size_t) r * (size_t) D, emb_row, D) +
                                    dot_f32(dj.lstm_w_hh.data() + (size_t) r * (size_t) H, hyp.lstm_h.data(), H);
            }
        });
        for (int i = 0; i < H; ++i) {
            const float ig = sigmoid_f32(gates[(size_t) i]);
            const float fg = sigmoid_f32(gates[(size_t) (H + i)]);
            const float gg = std::tanh(gates[(size_t) (2 * H + i)]);
            const float og = sigmoid_f32(gates[(size_t) (3 * H + i)]);
            const float nc = fg * hyp.lstm_c[(size_t) i] + ig * gg;
            hyp.lstm_c[(size_t) i] = nc;
            hyp.lstm_h[(size_t) i] = og * std::tanh(nc);
        }
    }

    compute_decoder_proj(hyp);
}

void TransducerDecoder::ensure_predictor(std::vector<Hypothesis *> & hyps) {
    for (Hypothesis * hyp : hyps) {
        if (!hyp->dec_proj.empty()) continue;
        auto it = pred_cache_.find(hyp->tokens);
        if (it != pred_cache_.end()) {
            hyp->ctx = it->second.ctx;
            hyp->lstm_h = it->second.lstm_h;
            hyp->lstm_c = it->second.lstm_c;
            hyp->dec_proj = it->second.dec_proj;
            continue;
        }
        update_predictor(*hyp);
        if (pred_cache_.size() >= kMaxCache) pred_cache_.clear();
        pred_cache_.emplace(hyp->tokens, PredictorState{ hyp->ctx, hyp->lstm_h, hyp->lstm_c, hyp->dec_proj });
    }
}

void TransducerDecoder::for_rows(int rows, int cols, const std::function<void(int, int)> & fn) const {
    const int n_chunks = pool_ ? pool_->size() : 1;
    if (n_chunks <= 1 || (int64_t) rows * cols < (1 << 16)) {
        fn(0, rows);
        return;
    }
    const int step = (rows + n_chunks - 1) / n_chunks;
    pool_->run(n_chunks, [&](int c) {
        const int r0 = std::min(rows, c * step);
        const int r1 = std::min(rows, r0 + step);
        if (r1 > r0) fn(r0, r1);
    });
}

void TransducerDecoder::joiner_rows(const float * hidden, float * scores, size_t count) {
    const int J = model_.config().joiner_dim;
    const size_t n_allowed = allowed_ids_.size();
    const int n_chunks = pool_ ? pool_->size() : 1;
    if (n_chunks <= 1) {
        joiner_batch(allowed_w_.data(), allowed_b_.data(), hidden, scores, n_allowed, J, count, n_allowed);
        return;
    }
    // Chunks start on 4-row blocks so every row takes the same kernel path as one call.
    const size_t step = ((n_allowed / (size_t) n_chunks) + 3) & ~(size_t) 3;
    pool_->run(n_chunks, [&](int c) {
        const size_t r0 = std::min(n_allowed, (size_t) c * step);
        const size_t r1 = (c + 1 == n_chunks) ? n_allowed : std::min(n_allowed, r0 + step);
        if (r1 <= r0) return;
        joiner_batch(allowed_w_.data() + r0 * (size_t) J, allowed_b_.data() + r0, hidden, scores + r0,
                     r1 - r0, J, count, n_allowed);
    });
}

void TransducerDecoder::project_encoder(const float * enc_out, int n_frames, std::vector<float> & enc_proj) const {
    const auto & cfg = model_.config();
    const auto & dj = model_.dj();
    const int E = cfg.encoder_out_dim;
    const int J = cfg.joiner_dim;
    enc_proj.resize((size_t) n_frames * (size_t) J);
    // Frames are independent, so split them as rows.
    for_rows(n_frames, J * E, [&](int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
            const float * x = enc_out + (size_t) t * (size_t) E;
            float * y = enc_proj.data() + (size_t) t * (size_t) J;
            matvec_bias_f32(dj.join_enc_w.data(), dj.join_enc_b.data(), x, y, (size_t) J, E);
        }
    });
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
            joiner_rows(h.data(), logits.data(), 1);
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
                        for (int j = 0; j < J; ++j) hidden[i * (size_t) J + (size_t) j] = std::tanh(ep[j] + proj[(size_t) j]);
                    }
                    joiner_rows(hidden.data(), scores.data() + row0 * n_allowed, count);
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
