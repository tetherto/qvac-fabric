#include "tinyasr/tinyasr_cpu_ops.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#if defined(__APPLE__) && defined(__aarch64__)
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#endif

namespace parakeet::tinyasr::detail {
namespace {

#if defined(__aarch64__) && defined(__ARM_NEON)

using vf = float32x4_t;

inline vf splat(float v) { return vdupq_n_f32(v); }
inline vf load(const float * p) { return vld1q_f32(p); }

inline float * row(const ggml_tensor * t, int64_t i1, int64_t i2 = 0) {
    return (float *) ((char *) t->data + i1 * t->nb[1] + i2 * t->nb[2]);
}

inline int64_t stride(const ggml_tensor * t) { return (int64_t) (t->nb[1] / sizeof(float)); }

// Per-thread scratch. Each slot is one live buffer.
float * scratch(int slot, int64_t n) {
    thread_local std::vector<float> buf[3];
    if ((int64_t) buf[slot].size() < n) buf[slot].resize((size_t) n);
    return buf[slot].data();
}

// exp for |x| <= 87
inline vf v_exp(vf x) {
    const vf shift = splat(0x1.8p23f);
    const vf z = vfmaq_f32(shift, x, splat(0x1.715476p+0f));
    const vf n = vsubq_f32(z, shift);
    const vf r = vfmsq_f32(vfmsq_f32(x, n, splat(0x1.62e4p-1f)), n, splat(0x1.7f7d1cp-20f));
    vf p = vfmaq_f32(splat(0x1.573e2ep-5f), r, splat(0x1.0e4020p-7f));
    p = vfmaq_f32(splat(0x1.555e66p-3f), p, r);
    p = vfmaq_f32(splat(0x1.fffdb6p-2f), p, r);
    p = vfmaq_f32(splat(0x1.ffffecp-1f), p, r);
    p = vfmaq_f32(splat(1.0f), p, r);
    return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(vreinterpretq_s32_f32(z), 23)));
}

// log1p(exp(z)), with log1p(e) for e in [0, 1] as a minimax polynomial (error 3e-8)
inline vf v_softplus(vf z) {
    const vf e = v_exp(vnegq_f32(vminq_f32(vabsq_f32(z), splat(87.0f))));
    vf p = vfmaq_f32(splat(0.0360845465f), e, splat(-0.0064526195f));
    p = vfmaq_f32(splat(-0.0953225323f), p, e);
    p = vfmaq_f32(splat(0.167647887f), p, e);
    p = vfmaq_f32(splat(-0.240730768f), p, e);
    p = vfmaq_f32(splat(0.331798257f), p, e);
    p = vfmaq_f32(splat(-0.499874045f), p, e);
    p = vfmaq_f32(splat(0.999996424f), p, e);
    return vfmaq_f32(vmaxq_f32(z, splat(0.0f)), p, e);
}

// softplus(x - shift) - 0.08 * x - offset
inline vf v_swoosh(vf x, float shift, float offset) {
    return vaddq_f32(v_softplus(vsubq_f32(x, splat(shift))), vfmsq_f32(splat(-offset), x, splat(0.08f)));
}

// 0.25 * softplus(4 * x - 1) - 0.08 * x - 0.0783
inline vf v_swash(vf x) {
    const vf z = vfmaq_f32(splat(-1.0f), x, splat(4.0f));
    return vfmaq_f32(vfmsq_f32(splat(-0.07831542175f), x, splat(0.08f)), v_softplus(z), splat(0.25f));
}

inline vf v_sigmoid(vf x) {
    const vf e = v_exp(vmaxq_f32(vminq_f32(vnegq_f32(x), splat(87.0f)), splat(-87.0f)));
    return vdivq_f32(splat(1.0f), vaddq_f32(splat(1.0f), e));
}

inline vf v_silu(vf x) { return vmulq_f32(x, v_sigmoid(x)); }

inline vf v_tanh(vf x) {
    const vf e = v_exp(vmaxq_f32(vmulq_f32(vabsq_f32(x), splat(-2.0f)), splat(-87.0f)));
    const vf t = vdivq_f32(vsubq_f32(splat(1.0f), e), vaddq_f32(splat(1.0f), e));
    return vbslq_f32(vdupq_n_u32(0x80000000u), x, t);
}

// y[i] = f(x[i]...) in vectors of 4. The tail runs in the same lanes.
template <typename F, typename... X>
inline void map_vec(int64_t n, float * y, F f, const X *... x) {
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        for (int j = 0; j < 16; j += 4) vst1q_f32(y + i + j, f(load(x + i + j)...));
    }
    for (; i + 4 <= n; i += 4) vst1q_f32(y + i, f(load(x + i)...));
    for (; i < n; i += 4) {
        const size_t left = (size_t) std::min<int64_t>(4, n - i) * sizeof(float);
        auto load_tail = [&](const float * p) {
            float t[4] = {};
            std::memcpy(t, p + i, left);
            return vld1q_f32(t);
        };
        float t[4];
        vst1q_f32(t, f(load_tail(x)...));
        std::memcpy(y + i, t, left);
    }
}

// act(x + b) + res. b and res can be null.
void bias_act(int64_t n, float * y, const float * x, const float * b, Act act, const float * res = nullptr) {
    auto run = [&](auto f) {
        if (b && res) map_vec(n, y, [f](vf v, vf w, vf r) { return vaddq_f32(r, f(vaddq_f32(v, w))); }, x, b, res);
        else if (b)   map_vec(n, y, [f](vf v, vf w) { return f(vaddq_f32(v, w)); }, x, b);
        else if (res) map_vec(n, y, [f](vf v, vf r) { return vaddq_f32(r, f(v)); }, x, res);
        else if (act != Act::None || x != y) map_vec(n, y, f, x);
    };
    switch (act) {
        case Act::None:    return run([](vf v) { return v; });
        case Act::SwooshL: return run([](vf v) { return v_swoosh(v, 4.0f, 0.035f); });
        case Act::SwooshR: return run([](vf v) { return v_swoosh(v, 1.0f, 0.313261687f); });
        case Act::Swash:   return run([](vf v) { return v_swash(v); });
        case Act::Silu:    return run([](vf v) { return v_silu(v); });
    }
}

// C [m, n] = A [m, k] * B, all row-major, B is [k, n] or [n, k] when b_trans.
void gemm(int64_t m, int64_t n, int64_t k, const float * A, int64_t lda, const float * B, int64_t ldb, bool b_trans, float * C, int64_t ldc) {
    if (m <= 0) return;
#if defined(__APPLE__)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, b_trans ? CblasTrans : CblasNoTrans, (int) m, (int) n, (int) k,
                1.0f, A, (int) lda, B, (int) ldb, 0.0f, C, (int) ldc);
#else
    constexpr int64_t NR = 16;
    float * panel = scratch(2, k * NR);
    for (int64_t j0 = 0; j0 < n; j0 += NR) {
        const int64_t nr = std::min(NR, n - j0);
        for (int64_t l = 0; l < k; ++l) {
            for (int64_t j = 0; j < NR; ++j) panel[l * NR + j] = j >= nr ? 0.0f : b_trans ? B[(j0 + j) * ldb + l] : B[l * ldb + j0 + j];
        }
        for (int64_t i0 = 0; i0 < m; i0 += 4) {
            // a short last group repeats its last row
            const float * a[4];
            vf acc[4][4];
            for (int i = 0; i < 4; ++i) {
                a[i] = A + std::min(i0 + i, m - 1) * lda;
                for (int v = 0; v < 4; ++v) acc[i][v] = splat(0.0f);
            }
            for (int64_t l = 0; l < k; ++l) {
                const float32x4x4_t b = vld1q_f32_x4(panel + l * NR);
                for (int i = 0; i < 4; ++i) {
                    for (int v = 0; v < 4; ++v) acc[i][v] = vfmaq_n_f32(acc[i][v], b.val[v], a[i][l]);
                }
            }
            for (int64_t i = 0; i < std::min<int64_t>(4, m - i0); ++i) {
                float * c = C + (i0 + i) * ldc + j0;
                float tail[NR];
                float * out = nr == NR ? c : tail;
                for (int v = 0; v < 4; ++v) vst1q_f32(out + 4 * v, acc[i][v]);
                if (nr < NR) std::memcpy(c, tail, (size_t) nr * sizeof(float));
            }
        }
    }
#endif
}

// N pixels x 16 channels: y[p * nc + c] = sum_j w[j][c] * x[j][p * xs + c]
template <int N>
inline void dw_taps(float * y, const float * const * w, const float * const * x, int taps, int64_t nc, int64_t xs, int64_t c) {
    vf acc[N][4];
    for (int p = 0; p < N; ++p) {
        for (int v = 0; v < 4; ++v) acc[p][v] = splat(0.0f);
    }
    for (int j = 0; j < taps; ++j) {
        const float32x4x4_t wv = vld1q_f32_x4(w[j] + c);
        for (int p = 0; p < N; ++p) {
            for (int v = 0; v < 4; ++v) acc[p][v] = vfmaq_f32(acc[p][v], wv.val[v], vld1q_f32(x[j] + p * xs + c + 4 * v));
        }
    }
    for (int p = 0; p < N; ++p) {
        for (int v = 0; v < 4; ++v) vst1q_f32(y + p * nc + c + 4 * v, acc[p][v]);
    }
}

// One row of a depthwise conv, pixels [p0, p1) to y. rows[i] is the input row of kernel row i, null when it is padding.
// w is [kh * kw, nc], xs is the input stride. Pixels outside [lo, hi) are padding.
void dw_row(float * y, const float * const * rows, const float * w, int64_t nc, int64_t xs, int kh, int kw, int64_t pad,
            int64_t lo, int64_t hi, int64_t p0, int64_t p1) {
    std::vector<const float *> wp((size_t) (kh * kw)), xp((size_t) (kh * kw));
    for (int64_t p = p0; p < p1;) {
        // four pixels share the weight loads when no tap is padding
        const int64_t np = p + 4 <= p1 && p - pad >= lo && p + 3 - pad + kw <= hi ? 4 : 1;
        int taps = 0;
        for (int i = 0; i < kh; ++i) {
            for (int j = 0; j < kw; ++j) {
                const int64_t s = p - pad + j;
                if (!rows[i] || s < lo || s >= hi) continue;
                wp[(size_t) taps] = w + (i * kw + j) * nc;
                xp[(size_t) taps++] = rows[i] + s * xs;
            }
        }
        float * out = y + (p - p0) * nc;
        int64_t c = 0;
        for (; c + 16 <= nc; c += 16) {
            if (np == 4) dw_taps<4>(out, wp.data(), xp.data(), taps, nc, xs, c);
            else         dw_taps<1>(out, wp.data(), xp.data(), taps, nc, xs, c);
        }
        for (; c < nc; ++c) {
            for (int64_t q = 0; q < np; ++q) {
                float sum = 0.0f;
                for (int t = 0; t < taps; ++t) sum = std::fma(wp[(size_t) t][c], xp[(size_t) t][q * xs + c], sum);
                out[q * nc + c] = sum;
            }
        }
        p += np;
    }
}

// Depthwise weight [taps, nc] to [nc, taps] order.
const float * dw_weight(const ggml_tensor * w, int64_t nc, int slot) {
    const int64_t taps = ggml_nelements(w) / nc;
    const float * src = (const float *) w->data;
    float * dst = scratch(slot, nc * taps);
    for (int64_t c = 0; c < nc; ++c) {
        for (int64_t k = 0; k < taps; ++k) dst[k * nc + c] = src[c * taps + k];
    }
    return dst;
}

// Blocks are split over threads. Their bounds depend only on n, as the rounding of cblas_sgemm can change with its size.
template <typename F>
void for_blocks(int64_t n, int64_t block, int ith, int nth, F f) {
    const int64_t blocks = (n + block - 1) / block;
    for (int64_t i = blocks * ith / nth; i < blocks * (ith + 1) / nth; ++i) f(i * block, std::min(n, (i + 1) * block));
}

// Rows per gemm call: large enough to pay for the packing, small enough to balance the threads.
int64_t gemm_block(int64_t n) {
    return std::min<int64_t>(256, (n / 256 + 1) * 16);
}

template <typename F>
void for_rows(int64_t n, int ith, int nth, F f) {
    for (int64_t i = n * ith / nth; i < n * (ith + 1) / nth; ++i) f(i);
}

const float * data_or_null(const ggml_tensor * t) { return t ? (const float *) t->data : nullptr; }

// src: W * x, b, res. userdata: act
void bias_act_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const ggml_tensor * x = dst->src[0], * res = dst->src[2];
    for_rows(dst->ne[1], ith, nth, [&](int64_t i) {
        bias_act(dst->ne[0], row(dst, i), row(x, i), data_or_null(dst->src[1]), (Act) (intptr_t) userdata, res ? row(res, i) : nullptr);
    });
}

// src: x, w, b, res. userdata: act
void linear_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const ggml_tensor * x = dst->src[0], * w = dst->src[1], * res = dst->src[3];
    const int64_t n = dst->ne[0];
    for_blocks(dst->ne[1], gemm_block(dst->ne[1]), ith, nth, [&](int64_t i0, int64_t i1) {
        gemm(i1 - i0, n, w->ne[0], row(x, i0), stride(x), (const float *) w->data, stride(w), true, row(dst, i0), stride(dst));
        for (int64_t i = i0; i < i1; ++i) {
            bias_act(n, row(dst, i), row(dst, i), data_or_null(dst->src[2]), (Act) (intptr_t) userdata, res ? row(res, i) : nullptr);
        }
    });
}

// Inlined copy: the rows are too short for a memcpy call.
inline void copy_channels(float * dst, const float * src, int64_t n) {
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) vst1q_f32_x2(dst + i, vld1q_f32_x2(src + i));
    for (; i < n; ++i) vst1q_lane_f32(dst + i, vld1q_dup_f32(src + i), 0);
}

// userdata: sw | sh << 8 | pw << 16 | act << 24
void conv2d_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const ggml_tensor * x = dst->src[0], * w = dst->src[1], * b = dst->src[2];
    const intptr_t arg = (intptr_t) userdata;
    const int64_t sw = arg & 255, sh = (arg >> 8) & 255, pw = (arg >> 16) & 255;
    const int64_t kw = w->ne[0], kh = w->ne[1], ic = w->ne[2], oc = w->ne[3], ow = dst->ne[1], k = kw * kh * ic;
    // weight rows in the channels-last order of the input
    float * wt = scratch(0, oc * k);
    const float * src = (const float *) w->data;
    for (int64_t o = 0; o < oc; ++o) {
        for (int64_t c = 0; c < ic; ++c) {
            for (int64_t j = 0; j < kw * kh; ++j) wt[o * k + j * ic + c] = *src++;
        }
    }
    constexpr int64_t BLOCK = 8;
    const int64_t padded = (x->ne[1] + 2 * pw) * ic;
    float * col = scratch(1, BLOCK * ow * k + padded);
    float * line = col + BLOCK * ow * k;
    std::fill(line, line + padded, 0.0f);
    for_blocks(dst->ne[2], BLOCK, ith, nth, [&](int64_t h0, int64_t h1) {
        for (int64_t h = h0; h < h1; ++h) {
            for (int64_t i = 0; i < kh; ++i) {
                const float * in = row(x, 0, h * sh + i);
                if (pw > 0) {
                    std::memcpy(line + pw * ic, in, (size_t) (x->ne[1] * ic) * sizeof(float));
                    in = line;
                }
                float * out = col + (h - h0) * ow * k + i * kw * ic;
                for (int64_t p = 0; p < ow; ++p) {
                    for (int64_t j = 0; j < kw; ++j) copy_channels(out + p * k + j * ic, in + (p * sw + j) * ic, ic);
                }
            }
        }
        float * y = row(dst, 0, h0);
        const int64_t m = (h1 - h0) * ow;
        gemm(m, oc, k, col, k, wt, k, true, y, oc);
        for (int64_t p = 0; p < m; ++p) bias_act(oc, y + p * oc, y + p * oc, (const float *) b->data, (Act) (arg >> 24));
    });
}

// src: x, w, b. userdata: pw | ph << 8
void dwconv_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const ggml_tensor * x = dst->src[0], * w = dst->src[1];
    const float * b = data_or_null(dst->src[2]);
    const int64_t nc = dst->ne[0], ow = dst->ne[1], pw = (intptr_t) userdata & 255, ph = (intptr_t) userdata >> 8;
    const int kw = (int) w->ne[0], kh = (int) w->ne[1];
    const float * wt = dw_weight(w, nc, 0);
    std::vector<const float *> rows((size_t) kh);
    // one row per block, or parts of the row when there is only one
    for_blocks(ow * dst->ne[2], dst->ne[2] > 1 ? ow : 16, ith, nth, [&](int64_t i0, int64_t i1) {
        const int64_t h = i0 / ow, p0 = i0 % ow, p1 = p0 + i1 - i0;
        for (int i = 0; i < kh; ++i) {
            const int64_t s = h - ph + i;
            rows[(size_t) i] = s >= 0 && s < x->ne[2] ? row(x, 0, s) : nullptr;
        }
        float * y = row(dst, p0, h);
        dw_row(y, rows.data(), wt, nc, stride(x), kh, kw, pw, 0, x->ne[1], p0, p1);
        for (int64_t p = 0; p < p1 - p0; ++p) bias_act(nc, y + p * nc, y + p * nc, b, Act::None);
    });
}

// userdata: chunk edge scales [K, C, 2]
void zip_dwconv_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const ggml_tensor * x = dst->src[0], * cw = dst->src[1], * kw = dst->src[3];
    const float * cb = (const float *) dst->src[2]->data, * kb = (const float *) dst->src[4]->data;
    const float * edge = (const float *) userdata;
    constexpr int64_t BLOCK = 16;
    const int64_t nc = dst->ne[0], T = dst->ne[1], left = x->ne[1] - T, K = kw->ne[0], pad = K / 2;
    const float * cwt = dw_weight(cw, nc, 0);
    const float * kwt = dw_weight(kw, nc, 1);
    float * tmp = scratch(2, (BLOCK + 1) * nc);
    float * bias = tmp + BLOCK * nc;
    const float * in = row(x, left);
    for_blocks(T, BLOCK, ith, nth, [&](int64_t t0, int64_t t1) {
        dw_row(row(dst, t0), &in, cwt, nc, stride(x), 1, (int) cw->ne[0], pad, -left, T, t0, t1);
        dw_row(tmp, &in, kwt, nc, stride(x), 1, (int) K, pad, 0, T, t0, t1);
        for (int64_t t = t0; t < t1; ++t) {
            float * y = row(dst, t);
            const float * k = tmp + (t - t0) * nc;
            for (int64_t c = 0; c < nc; ++c) bias[c] = k[c] + kb[c];
            if (t < K || t + K >= T) {
                for (int64_t c = 0; c < nc; ++c) {
                    float s = 1.0f;
                    if (t < K) s += edge[c * K + t];
                    if (t + K >= T) s += edge[(nc + c) * K + K - T + t];
                    bias[c] *= s;
                }
            }
            for (int64_t c = 0; c < nc; ++c) y[c] += cb[c];
            bias_act(nc, y, y, bias, Act::SwooshR);
        }
    });
}

// src: x, g, y (optional)
void gate_op(ggml_tensor * dst, int ith, int nth, void *) {
    const ggml_tensor * x = dst->src[0], * g = dst->src[1], * y = dst->src[2];
    for_rows(dst->ne[1], ith, nth, [&](int64_t i) {
        if (y) map_vec(dst->ne[0], row(dst, i), [](vf a, vf b, vf c) { return v_silu(vmulq_f32(vaddq_f32(a, c), v_sigmoid(b))); }, row(x, i), row(g, i), row(y, i));
        else   map_vec(dst->ne[0], row(dst, i), [](vf a, vf b) { return vmulq_f32(a, v_sigmoid(b)); }, row(x, i), row(g, i));
    });
}

void tanh_gate_op(ggml_tensor * dst, int ith, int nth, void *) {
    const int64_t n = dst->ne[0];
    for_rows(dst->ne[1], ith, nth, [&](int64_t i) {
        const float * x = row(dst->src[0], i);
        map_vec(n, row(dst, i), [](vf s, vf v) { return vmulq_f32(v, v_tanh(s)); }, x, x + n);
    });
}

void softmax(int64_t n, float * y) {
    vf mv = splat(-INFINITY);
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) mv = vmaxq_f32(mv, vld1q_f32(y + i));
    float m = vmaxvq_f32(mv);
    for (; i < n; ++i) m = std::max(m, y[i]);
    // masked keys get exactly zero
    map_vec(n, y, [m](vf v) {
        const vf d = vsubq_f32(v, splat(m));
        const vf e = v_exp(vmaxq_f32(d, splat(-87.0f)));
        return vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(e), vcgtq_f32(d, splat(-87.0f))));
    }, y);
    vf sv = splat(0.0f);
    for (i = 0; i + 4 <= n; i += 4) sv = vaddq_f32(sv, vld1q_f32(y + i));
    float sum = vaddvq_f32(sv);
    for (; i < n; ++i) sum += y[i];
    const float inv = 1.0f / sum;
    for (i = 0; i < n; ++i) y[i] *= inv;
}

// src: q, k, p, pos, mask (optional)
void attn_weights_op(ggml_tensor * dst, int ith, int nth, void *) {
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * p = dst->src[2], * pos = dst->src[3], * mask = dst->src[4];
    const int64_t n = dst->ne[0], T = dst->ne[1], H = dst->ne[2], qd = q->ne[0] / H, pd = p->ne[0] / H, np = pos->ne[1];
    float * band = scratch(0, pd * np);
    for (int64_t h = 0; h < H; ++h) {
        // position vectors of this head, one row per channel
        for (int64_t i = 0; i < np; ++i) {
            for (int64_t c = 0; c < pd; ++c) band[c * np + i] = row(pos, i)[h * pd + c];
        }
        for_blocks(T, gemm_block(T), ith, nth, [&](int64_t t0, int64_t t1) {
            gemm(t1 - t0, n, qd, row(q, t0) + h * qd, stride(q), row(k, 0) + h * qd, stride(k), true, row(dst, t0, h), n);
            for (int64_t t = t0; t < t1; ++t) {
                float * y = row(dst, t, h);
                // key j is at relative position T - 1 - t + j
                for (int64_t c = 0; c < pd; ++c) {
                    const float v = (row(p, t) + h * pd)[c];
                    const float * r = band + c * np + T - 1 - t;
                    for (int64_t j = 0; j < n; ++j) y[j] += v * r[j];
                }
                if (mask) {
                    const float * m = row(mask, t);
                    for (int64_t j = 0; j < n; ++j) y[j] += m[j];
                }
                softmax(n, y);
            }
        });
    }
}

// src: aw, v, y, g (both or none). userdata: heads
void attn_apply_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const ggml_tensor * aw = dst->src[0], * v = dst->src[1], * y = dst->src[2], * g = dst->src[3];
    const int64_t H = (intptr_t) userdata, vd = v->ne[0] / H;
    for_blocks(dst->ne[1], gemm_block(dst->ne[1]), ith, nth, [&](int64_t t0, int64_t t1) {
        for (int64_t h = 0; h < H; ++h) {
            gemm(t1 - t0, vd, v->ne[1], row(aw, t0, h), stride(aw), row(v, 0) + h * vd, stride(v), false, row(dst, t0) + h * vd, stride(dst));
        }
        if (!g) return;
        for (int64_t t = t0; t < t1; ++t) {
            map_vec(dst->ne[0], row(dst, t), [](vf a, vf b, vf c) { return vmulq_f32(vaddq_f32(a, b), v_sigmoid(c)); }, row(dst, t), row(y, t), row(g, t));
        }
    });
}

// Mean of (x - b)^2. b can be null.
float mean_sq(int64_t n, const float * x, const float * b = nullptr) {
    float32x4x4_t s = {{ splat(0.0f), splat(0.0f), splat(0.0f), splat(0.0f) }};
    int64_t c = 0;
    for (; c + 16 <= n; c += 16) {
        for (int v = 0; v < 4; ++v) {
            const vf a = load(x + c + 4 * v);
            const vf d = b ? vsubq_f32(a, load(b + c + 4 * v)) : a;
            s.val[v] = vfmaq_f32(s.val[v], d, d);
        }
    }
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(s.val[0], s.val[1]), vaddq_f32(s.val[2], s.val[3])));
    for (; c < n; ++c) {
        const float d = b ? x[c] - b[c] : x[c];
        sum += d * d;
    }
    return sum / (float) n;
}

// src: x, bias. userdata: the bits of scale, eps
void rms_norm_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    float p[2];
    std::memcpy(p, &userdata, sizeof(p));
    for_rows(dst->ne[1], ith, nth, [&](int64_t i) {
        const float * x = row(dst->src[0], i);
        const float s = p[0] / std::sqrt(mean_sq(dst->ne[0], x, data_or_null(dst->src[1])) + p[1] * p[1]);
        map_vec(dst->ne[0], row(dst, i), [s](vf v) { return vmulq_n_f32(v, s); }, x);
    });
}

void mean_sq_op(ggml_tensor * dst, int ith, int nth, void *) {
    const ggml_tensor * x = dst->src[0];
    for_rows(x->ne[1], ith, nth, [&](int64_t i) { ((float *) dst->data)[i] = mean_sq(x->ne[0], row(x, i)); });
}

void scale_clamp_op(ggml_tensor * dst, int ith, int nth, void *) {
    for_rows(dst->ne[1], ith, nth, [&](int64_t i) {
        const float s = ((const float *) dst->src[1]->data)[i];
        map_vec(dst->ne[0], row(dst, i), [s](vf v) { return vminq_f32(vmaxq_f32(vmulq_n_f32(v, s), splat(-5.0f)), splat(5.0f)); }, row(dst->src[0], i));
    });
}

void transpose_op(ggml_tensor * dst, int ith, int nth, void *) {
    const ggml_tensor * x = dst->src[0];
    const int64_t c0 = x->ne[0] * ith / nth, c1 = x->ne[0] * (ith + 1) / nth, step = stride(x);
    for (int64_t n = 0; n < x->ne[2]; ++n) {
        for (int64_t t0 = 0; t0 < x->ne[1]; t0 += 16) {
            const float * in = row(x, t0, n);
            const int64_t len = std::min<int64_t>(16, x->ne[1] - t0);
            for (int64_t c = c0; c < c1; ++c) {
                float * out = row(dst, c, n) + t0;
                for (int64_t t = 0; t < len; ++t) out[t] = in[t * step + c];
            }
        }
    }
}

// src: x, weights, cached_sum. userdata: cached frames
void weighted_mean_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const ggml_tensor * x = dst->src[0];
    const float * w = (const float *) dst->src[1]->data, * cached = data_or_null(dst->src[2]);
    const int64_t T = x->ne[1], frames = (intptr_t) userdata;
    for_blocks(x->ne[0], 16, ith, nth, [&](int64_t c0, int64_t c1) {
        const int64_t n = c1 - c0;
        float sum[16] = {}, base[16] = {};
        if (cached) std::copy(cached + c0, cached + c1, base);
        for (int64_t t = 0; t < T; ++t) {
            const float * in = row(x, t) + c0;
            const float inv = 1.0f / (float) (frames + t + 1);
            map_vec(n, sum, [](vf s, vf v) { return vaddq_f32(s, v); }, sum, in);
            map_vec(n, row(dst, t) + c0, [inv](vf s, vf b, vf v) { return vmulq_f32(vmulq_n_f32(vaddq_f32(s, b), inv), v); }, sum, base, w + c0);
        }
        if (cached) map_vec(n, row(dst, T) + c0, [](vf s, vf b) { return vaddq_f32(s, b); }, sum, base);
    });
}

void mix_op(ggml_tensor * dst, int ith, int nth, void *) {
    for_rows(dst->ne[1], ith, nth, [&](int64_t i) {
        map_vec(dst->ne[0], row(dst, i), [](vf o, vf x) { return vfmaq_f32(o, vsubq_f32(x, o), splat(0.25f)); }, row(dst->src[0], i), row(dst->src[1], i));
    });
}

// userdata: up
void bypass_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const float * s = (const float *) dst->src[2]->data;
    for_rows(dst->ne[1], ith, nth, [&](int64_t i) {
        const float * o = row(dst->src[0], i), * x = row(dst->src[1], i / (intptr_t) userdata);
        float * y = row(dst, i);
        for (int64_t c = 0; c < dst->ne[0]; ++c) y[c] = o[c] + (x[c] - o[c]) * s[c];
    });
}

// userdata: weights
void downsample_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const auto & w = *(const std::vector<float> *) userdata;
    const ggml_tensor * x = dst->src[0];
    const int64_t ds = (int64_t) w.size(), n = dst->ne[0];
    for_rows(dst->ne[1], ith, nth, [&](int64_t i) {
        float * y = row(dst, i);
        std::fill(y, y + n, 0.0f);
        for (int64_t j = 0; j < ds; ++j) {
            const float * r = row(x, std::min(i * ds + j, x->ne[1] - 1));
            for (int64_t c = 0; c < n; ++c) y[c] += r[c] * w[(size_t) j];
        }
    });
}

#else

// TINYASR_CPU_OPS is false here, so no graph uses these.
constexpr ggml_custom_op_t bias_act_op = nullptr, linear_op = nullptr, conv2d_op = nullptr, dwconv_op = nullptr, zip_dwconv_op = nullptr,
    gate_op = nullptr, tanh_gate_op = nullptr, attn_weights_op = nullptr, attn_apply_op = nullptr, rms_norm_op = nullptr, mean_sq_op = nullptr,
    scale_clamp_op = nullptr, transpose_op = nullptr, weighted_mean_op = nullptr, mix_op = nullptr, bypass_op = nullptr, downsample_op = nullptr;

#endif

ggml_tensor * custom(ggml_context * ctx, std::vector<ggml_tensor *> src, int64_t ne0, int64_t ne1, int64_t ne2, ggml_custom_op_t fn, const void * userdata = nullptr) {
    return ggml_custom_4d(ctx, GGML_TYPE_F32, ne0, ne1, ne2, 1, src.data(), (int) src.size(), fn, GGML_N_TASKS_MAX, const_cast<void *>(userdata));
}

} // namespace

ggml_tensor * cpu_linear(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, Act act, ggml_tensor * res) {
    void * arg = (void *) (intptr_t) act;
    if (w->type == GGML_TYPE_F32) return custom(ctx, { x, w, b, res }, w->ne[1], x->ne[1], 1, linear_op, arg);
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    if (!b && !res && act == Act::None) return y;
    ggml_tensor * src[] = { b, res };
    return ggml_custom_inplace(ctx, y, src, 2, bias_act_op, GGML_N_TASKS_MAX, arg);
}

ggml_tensor * cpu_conv2d(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, Act act, int sw, int sh, int pw) {
    return custom(ctx, { x, w, b }, w->ne[3], (x->ne[1] + 2 * pw - w->ne[0]) / sw + 1, (x->ne[2] - w->ne[1]) / sh + 1,
                  conv2d_op, (const void *) (intptr_t) (sw | sh << 8 | pw << 16 | (int) act << 24));
}

ggml_tensor * cpu_dwconv(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, int pw, int ph, int64_t ow, int64_t oh) {
    return custom(ctx, { x, w, b }, x->ne[0], ow, oh, dwconv_op, (const void *) (intptr_t) (pw | ph << 8));
}

ggml_tensor * cpu_zip_dwconv_swoosh(ggml_context * ctx, ggml_tensor * x, int T, ggml_tensor * causal_w, ggml_tensor * causal_b,
                                    ggml_tensor * chunk_w, ggml_tensor * chunk_b, const std::vector<float> & scale) {
    return custom(ctx, { x, causal_w, causal_b, chunk_w, chunk_b }, x->ne[0], T, 1, zip_dwconv_op, scale.data());
}

ggml_tensor * cpu_gate(ggml_context * ctx, ggml_tensor * x, ggml_tensor * g, ggml_tensor * y) {
    return custom(ctx, { x, g, y }, x->ne[0], x->ne[1], 1, gate_op);
}

ggml_tensor * cpu_tanh_gate(ggml_context * ctx, ggml_tensor * x) {
    return custom(ctx, { x }, x->ne[0] / 3, x->ne[1], 1, tanh_gate_op);
}

ggml_tensor * cpu_attn_weights(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * p, ggml_tensor * pos, ggml_tensor * mask, int heads) {
    return custom(ctx, { q, k, p, pos, mask }, k->ne[1], q->ne[1], heads, attn_weights_op);
}

ggml_tensor * cpu_attn_apply(ggml_context * ctx, ggml_tensor * aw, ggml_tensor * v, int heads, ggml_tensor * y, ggml_tensor * g) {
    return custom(ctx, { aw, v, y, g }, v->ne[0], aw->ne[1], 1, attn_apply_op, (const void *) (intptr_t) heads);
}

ggml_tensor * cpu_rms_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * bias, float scale, float eps) {
    const float p[2] = { scale, eps };
    int64_t bits;
    std::memcpy(&bits, p, sizeof(bits));
    return custom(ctx, { x, bias }, x->ne[0], x->ne[1], 1, rms_norm_op, (const void *) (intptr_t) bits);
}

ggml_tensor * cpu_mean_sq(ggml_context * ctx, ggml_tensor * x) {
    return custom(ctx, { x }, x->ne[1], 1, 1, mean_sq_op);
}

ggml_tensor * cpu_scale_clamp(ggml_context * ctx, ggml_tensor * x, ggml_tensor * s) {
    return custom(ctx, { x, s }, x->ne[0], x->ne[1], 1, scale_clamp_op);
}

ggml_tensor * cpu_transpose(ggml_context * ctx, ggml_tensor * x) {
    return custom(ctx, { x }, x->ne[1], x->ne[0], x->ne[2], transpose_op);
}

ggml_tensor * cpu_weighted_mean(ggml_context * ctx, ggml_tensor * x, ggml_tensor * weights, ggml_tensor * cached_sum, int64_t cached_frames) {
    return custom(ctx, { x, weights, cached_sum }, x->ne[0], x->ne[1] + (cached_sum ? 1 : 0), 1, weighted_mean_op, (const void *) (intptr_t) cached_frames);
}

ggml_tensor * cpu_mix(ggml_context * ctx, ggml_tensor * orig, ggml_tensor * x) {
    return custom(ctx, { orig, x }, x->ne[0], x->ne[1], 1, mix_op);
}

ggml_tensor * cpu_bypass(ggml_context * ctx, ggml_tensor * orig, ggml_tensor * x, ggml_tensor * scale, int up) {
    return custom(ctx, { orig, x, scale }, orig->ne[0], orig->ne[1], 1, bypass_op, (const void *) (intptr_t) up);
}

ggml_tensor * cpu_downsample(ggml_context * ctx, ggml_tensor * x, const std::vector<float> & weights) {
    const int64_t ds = (int64_t) weights.size();
    return custom(ctx, { x }, x->ne[0], (x->ne[1] + ds - 1) / ds, 1, downsample_op, &weights);
}

} // namespace parakeet::tinyasr::detail
