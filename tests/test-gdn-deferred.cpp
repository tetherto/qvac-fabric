// Checks ggml_gated_delta_net_deferred against ggml_gated_delta_net over simulated speculative
// decoding cycles: each cycle runs a verify block, then rolls back a random number of tokens.
// The snapshot path keeps the true state by picking a snapshot slot; the deferred path keeps a
// base state, the recorded rows and a pending count. Both must produce the same outputs.
// With append, a block that fits behind the pending rows is only recorded and must leave the base as it is.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

struct gdn_cfg {
    int S;
    int H_k;
    int H;
    int n_seqs;
    int K;
    int G; // 1 = scalar gate per head, S = per-channel gate (KDA)
};

// a long prompt first, then verify blocks of 1..K+1 tokens (short ones with append) with an occasional long one
static int block_size(std::mt19937 & rng, int cycle, int K, bool append) {
    if (cycle == 0) {
        return 2 * K + 3;
    }
    if (cycle % 7 == 3) {
        return K + 1 + (int) (rng() % (2 * K));
    }
    return 1 + (int) (rng() % (append ? K / 3 + 1 : K + 1));
}

// {pending, read_row, write_row} of each seq: the same row twice where its block is appended
static std::vector<int32_t> make_rec_idx(const std::vector<int32_t> & pending, const std::vector<int32_t> & half, const std::vector<bool> & appended) {
    std::vector<int32_t> idx;
    for (size_t s = 0; s < pending.size(); ++s) {
        const int32_t read_row  = (int32_t) (2 * s) + half[s];
        const int32_t other_row = (int32_t) (2 * s) + 1 - half[s];
        idx.insert(idx.end(), { pending[s], read_row, appended[s] ? read_row : other_row });
    }
    return idx;
}

static std::vector<bool> fits_behind_pending(const std::vector<int32_t> & pending, int T, int K, bool append) {
    std::vector<bool> fits;
    for (const int32_t p : pending) {
        fits.push_back(append && p + T <= K);
    }
    return fits;
}

static void fill_unit_rows(std::vector<float> & x, int S, std::mt19937 & rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t i = 0; i < x.size(); i += S) {
        float sum = 0.0f;
        for (int j = 0; j < S; ++j) {
            x[i + j] = nd(rng);
            sum += x[i + j] * x[i + j];
        }
        const float inv = 1.0f / std::sqrt(sum);
        for (int j = 0; j < S; ++j) {
            x[i + j] *= inv;
        }
    }
}

static bool run_cfg(ggml_backend_t backend, const gdn_cfg & c, int n_cycles, uint32_t seed, bool append) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);

    const int S = c.S, H = c.H, H_k = c.H_k, n_seqs = c.n_seqs, K = c.K, G = c.G;
    const int64_t n_rec   = ggml_gated_delta_net_rec_size(S, H_k, S, H, G, K);
    const int64_t n_state = (int64_t) S * S * H * n_seqs;

    // the true state for the snapshot path; base, record and pending count for the deferred path.
    // each seq owns two record rows (2*s and 2*s + 1) and alternates between them
    std::vector<float>   state_true(n_state);
    std::vector<float>   base(n_state);
    std::vector<float>   rec(n_rec * 2 * n_seqs, 0.0f);
    std::vector<int32_t> pending(n_seqs, 0);
    std::vector<int32_t> half(n_seqs, 0);

    for (auto & x : state_true) {
        x = 0.1f * ud(rng);
    }
    base = state_true;

    double max_diff   = 0.0;
    bool   bitwise    = true;
    int    n_appended = 0;

    for (int cycle = 0; cycle < n_cycles; ++cycle) {
        const int T = block_size(rng, cycle, K, append);
        const std::vector<bool> appended = fits_behind_pending(pending, T, K, append);

        ggml_init_params ip = { 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);

        ggml_tensor * q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_k, T, n_seqs);
        ggml_tensor * k    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_k, T, n_seqs);
        ggml_tensor * v    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H,   T, n_seqs);
        ggml_tensor * g    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, G, H,   T, n_seqs);
        ggml_tensor * beta = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H,   T, n_seqs);
        ggml_tensor * st_a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, H, n_seqs);
        ggml_tensor * st_b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, H, n_seqs);
        ggml_tensor * rc   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_rec, 2 * n_seqs);
        ggml_tensor * idx  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 3, n_seqs);

        ggml_tensor * out_a = ggml_gated_delta_net(ctx, q, k, v, g, beta, st_a, K);
        ggml_tensor * out_b = ggml_gated_delta_net_deferred(ctx, q, k, v, g, beta, st_b, rc, idx, nullptr, nullptr, K);
        ggml_gdn_deferred_set_append(out_b, append);

        if (!ggml_backend_supports_op(backend, out_a) || !ggml_backend_supports_op(backend, out_b)) {
            ggml_free(ctx);
            printf("  S=%3d H_k=%d H=%2d seqs=%d K=%d G=%3d append=%d: not supported, skipped\n", S, H_k, H, n_seqs, K, G, append);
            return true;
        }

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out_a);
        ggml_build_forward_expand(gf, out_b);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buf) {
            fprintf(stderr, "failed to allocate tensors\n");
            ggml_free(ctx);
            return false;
        }

        std::vector<float> hq(ggml_nelements(q)), hk(ggml_nelements(k)), hv(ggml_nelements(v));
        std::vector<float> hg(ggml_nelements(g)), hb(ggml_nelements(beta));
        fill_unit_rows(hq, S, rng);
        fill_unit_rows(hk, S, rng);
        for (auto & x : hv) {
            x = ud(rng);
        }
        for (auto & x : hg) {
            x = -std::log1p(std::exp(2.0f * ud(rng))) * 0.5f; // log decay < 0
        }
        for (auto & x : hb) {
            x = 1.0f / (1.0f + std::exp(-2.0f * ud(rng)));
        }

        ggml_backend_tensor_set(q,    hq.data(), 0, ggml_nbytes(q));
        ggml_backend_tensor_set(k,    hk.data(), 0, ggml_nbytes(k));
        ggml_backend_tensor_set(v,    hv.data(), 0, ggml_nbytes(v));
        ggml_backend_tensor_set(g,    hg.data(), 0, ggml_nbytes(g));
        ggml_backend_tensor_set(beta, hb.data(), 0, ggml_nbytes(beta));
        ggml_backend_tensor_set(st_a, state_true.data(), 0, ggml_nbytes(st_a));
        ggml_backend_tensor_set(st_b, base.data(),       0, ggml_nbytes(st_b));
        ggml_backend_tensor_set(rc,   rec.data(),        0, ggml_nbytes(rc));
        const std::vector<int32_t> hidx = make_rec_idx(pending, half, appended);
        ggml_backend_tensor_set(idx,  hidx.data(),       0, ggml_nbytes(idx));

        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "graph compute failed\n");
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return false;
        }

        std::vector<float> ra(ggml_nelements(out_a)), rb(ggml_nelements(out_b));
        ggml_backend_tensor_get(out_a, ra.data(), 0, ggml_nbytes(out_a));
        ggml_backend_tensor_get(out_b, rb.data(), 0, ggml_nbytes(out_b));

        const int64_t n_attn = (int64_t) S * H * T * n_seqs;
        for (int64_t i = 0; i < n_attn; ++i) {
            const double d = std::fabs((double) ra[i] - (double) rb[i]);
            max_diff = std::max(max_diff, d);
            if (ra[i] != rb[i]) {
                bitwise = false;
            }
        }

        // roll back a random number of tokens per sequence, at most what a snapshot can restore
        const int R = std::min(T, K);
        for (int s = 0; s < n_seqs; ++s) {
            const int r = (int) (rng() % std::min(T, K));
            const size_t n_seq_state = (size_t) S * S * H;
            memcpy(state_true.data() + s * n_seq_state,
                   ra.data() + n_attn + (size_t) r * n_state + s * n_seq_state, n_seq_state * sizeof(float));
            const size_t base_off = s * n_seq_state;
            if (appended[s] && memcmp(base.data() + base_off, rb.data() + n_attn + base_off, n_seq_state * sizeof(float)) != 0) {
                fprintf(stderr, "  cycle %d (T = %d): an appended block changed the base of seq %d\n", cycle, T, s);
                return false;
            }
            n_appended += appended[s];
            half[s]     = appended[s] ? half[s] : 1 - half[s];
            pending[s]  = (appended[s] ? pending[s] : 0) + R - r;
        }
        memcpy(base.data(), rb.data() + n_attn, n_state * sizeof(float));
        ggml_backend_tensor_get(rc, rec.data(), 0, ggml_nbytes(rc));

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);

        if (max_diff > 1e-4) {
            fprintf(stderr, "  cycle %d (T = %d): max diff %g\n", cycle, T, max_diff);
            return false;
        }
    }

    printf("  S=%3d H_k=%d H=%2d seqs=%d K=%d G=%3d appended=%d: max diff %g%s\n", S, H_k, H, n_seqs, K, G, n_appended, max_diff,
           bitwise ? " (bitwise)" : "");
    return !append || K == 1 || n_appended > 0; // a record of one row is never empty after a block
}

// checks ggml_gdn_conv_deferred over draft/verify/rollback cycles against a host reference that
// keeps the true conv state (the last 3 conv inputs of the kept tokens)
static bool run_conv(ggml_backend_t backend, int C, int head_dim, int n_norm, int n_seqs, int K, int n_cycles, uint32_t seed, bool append) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);

    const int   d_conv = 4;
    const int   n_win  = d_conv - 1;
    const float eps    = 1e-6f;
    const int64_t n_hist = (int64_t) (K + n_win) * C;

    std::vector<float> w(d_conv * C);
    for (auto & x : w) {
        x = ud(rng);
    }

    std::vector<float>   state(n_win * C * n_seqs);  // true window, [n_win][C] per seq
    std::vector<float>   hist(n_hist * 2 * n_seqs);  // two history rows per seq
    std::vector<int32_t> pending(n_seqs, 0);
    std::vector<int32_t> half(n_seqs, 0);

    // start from a non-zero state: put it in the read row with pending 0
    for (int s = 0; s < n_seqs; ++s) {
        for (int j = 0; j < n_win; ++j) {
            for (int c = 0; c < C; ++c) {
                const float v = ud(rng);
                state[(s * n_win + j) * C + c] = v;
                hist[(2 * s) * n_hist + j * C + c] = v;
            }
        }
    }

    double max_diff   = 0.0;
    int    n_appended = 0;

    for (int cycle = 0; cycle < n_cycles; ++cycle) {
        const int T = block_size(rng, cycle, K, append);
        const std::vector<bool> appended = fits_behind_pending(pending, T, K, append);

        ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);

        ggml_tensor * x  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, T, n_seqs);
        ggml_tensor * wt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_conv, C);
        ggml_tensor * h  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_hist, 2 * n_seqs);
        ggml_tensor * id = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 3, n_seqs);

        ggml_tensor * y = ggml_gdn_conv_deferred(ctx, x, wt, h, id, K, n_norm, head_dim, eps);
        ggml_gdn_deferred_set_append(y, append);

        if (!ggml_backend_supports_op(backend, y)) {
            ggml_free(ctx);
            printf("  conv C=%d seqs=%d K=%d append=%d: not supported, skipped\n", C, n_seqs, K, append);
            return true;
        }

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

        std::vector<float> hx(ggml_nelements(x));
        for (auto & v : hx) {
            v = ud(rng);
        }
        const std::vector<int32_t> hidx = make_rec_idx(pending, half, appended);

        ggml_backend_tensor_set(x,  hx.data(),   0, ggml_nbytes(x));
        ggml_backend_tensor_set(wt, w.data(),    0, ggml_nbytes(wt));
        ggml_backend_tensor_set(h,  hist.data(), 0, ggml_nbytes(h));
        ggml_backend_tensor_set(id, hidx.data(), 0, ggml_nbytes(id));

        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return false;
        }

        std::vector<float> hy(ggml_nelements(y));
        ggml_backend_tensor_get(y, hy.data(), 0, ggml_nbytes(y));
        ggml_backend_tensor_get(h, hist.data(), 0, ggml_nbytes(h));

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);

        const int R = std::min(T, K);
        for (int s = 0; s < n_seqs; ++s) {
            // reference: conv input = [true window | x], then silu and per-head l2 norm
            auto ci = [&](int i, int c) {
                return i < n_win ? state[(s * n_win + i) * C + c] : hx[((size_t) s * T + (i - n_win)) * C + c];
            };
            std::vector<float> ref(C);
            for (int t = 0; t < T; ++t) {
                for (int c = 0; c < C; ++c) {
                    float sum = 0.0f;
                    for (int j = 0; j < d_conv; ++j) {
                        sum += ci(t + j, c) * w[c * d_conv + j];
                    }
                    ref[c] = sum / (1.0f + expf(-sum));
                }
                for (int hh = 0; hh < n_norm; ++hh) {
                    double sq = 0.0;
                    for (int c = 0; c < head_dim; ++c) {
                        sq += ref[hh * head_dim + c] * ref[hh * head_dim + c];
                    }
                    for (int c = 0; c < head_dim; ++c) {
                        ref[hh * head_dim + c] /= sqrtf((float) sq + eps);
                    }
                }
                for (int c = 0; c < C; ++c) {
                    max_diff = std::max(max_diff, (double) std::fabs(ref[c] - hy[((size_t) s * T + t) * C + c]));
                }
            }

            // roll back r of the T tokens; the window becomes the last 3 inputs of the kept prefix
            const int r = (int) (rng() % (R + 1));
            const int m = T - r;
            std::vector<float> win(n_win * C);
            for (int j = 0; j < n_win; ++j) {
                for (int c = 0; c < C; ++c) {
                    win[j * C + c] = ci(m + j, c);
                }
            }
            std::copy(win.begin(), win.end(), state.begin() + (size_t) s * n_win * C);
            n_appended += appended[s];
            half[s]     = appended[s] ? half[s] : 1 - half[s];
            pending[s]  = (appended[s] ? pending[s] : 0) + R - r;
        }

        if (max_diff > 1e-4) {
            fprintf(stderr, "  conv cycle %d (T = %d): max diff %g\n", cycle, T, max_diff);
            return false;
        }
    }

    printf("  conv C=%d head_dim=%d n_norm=%d seqs=%d K=%d appended=%d: max diff %g\n", C, head_dim, n_norm, n_seqs, K, n_appended, max_diff);
    return !append || K == 1 || n_appended > 0; // a record of one row is never empty after a block
}

// one gated delta net layer with raw gates and the gated norm of its outputs, the state read and written in the cache
struct gated_layer {
    static constexpr int S = 128;

    int  H_k, n_seqs, K;
    bool deferred; // else ggml_gated_delta_net with activated gates

    std::vector<float>   state, rec;
    std::vector<int32_t> rec_idx;

    int H() const { return 2 * H_k; }

    ggml_tensor * build_gdn(ggml_context * ctx, ggml_tensor * qkv, ggml_tensor * gates, ggml_tensor * dt, ggml_tensor * a, ggml_tensor * st,
                            ggml_tensor * rc, ggml_tensor * idx) const {
        const int64_t T = qkv->ne[1];
        const size_t  es = sizeof(float), row = qkv->nb[1], seq = qkv->nb[2];
        ggml_tensor * q = ggml_view_4d(ctx, qkv, S, H_k, T, n_seqs, S*es, row, seq, 0);
        ggml_tensor * k = ggml_view_4d(ctx, qkv, S, H_k, T, n_seqs, S*es, row, seq, S*H_k*es);
        ggml_tensor * v = ggml_view_4d(ctx, qkv, S, H(), T, n_seqs, S*es, row, seq, 2*S*H_k*es);
        ggml_tensor * g = ggml_view_4d(ctx, gates, 1, H(), T, n_seqs, es, gates->nb[1], gates->nb[2], H()*es);
        ggml_tensor * b = ggml_view_4d(ctx, gates, 1, H(), T, n_seqs, es, gates->nb[1], gates->nb[2], 0);
        if (deferred) {
            return ggml_gated_delta_net_deferred(ctx, q, k, v, g, b, st, rc, idx, dt, a, K);
        }
        ggml_tensor * decay = ggml_softplus(ctx, ggml_add(ctx, ggml_cont(ctx, g), ggml_reshape_2d(ctx, dt, 1, H())));
        decay = ggml_mul(ctx, decay, ggml_reshape_2d(ctx, a, 1, H()));
        return ggml_gated_delta_net(ctx, q, k, v, decay, ggml_sigmoid(ctx, ggml_cont(ctx, b)), st, 1);
    }

    // runs a block of T tokens on hx (qkv, gates, z, dt, a, gamma) and returns its normalized outputs, empty on failure
    std::vector<float> run(ggml_backend_t backend, int T, const std::vector<std::vector<float>> & hx) {
        ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        const int64_t D = (int64_t) S*S*H(), n_attn = (int64_t) S*H()*T*n_seqs;
        const size_t  es = sizeof(float);

        ggml_tensor * qkv   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S*(2*H_k + H()), T, n_seqs);
        ggml_tensor * gates = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2*H(), T, n_seqs);
        ggml_tensor * z     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H(), T, n_seqs);
        ggml_tensor * dt    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H());
        ggml_tensor * a     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H());
        ggml_tensor * gamma = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S);
        ggml_tensor * st    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, H(), n_seqs);
        ggml_tensor * rc    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ggml_gated_delta_net_rec_size(S, H_k, S, H(), 1, K), 2*n_seqs);
        ggml_tensor * idx   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 3, n_seqs);

        // the cache view first: the op, its state tail and the copy are then adjacent, as backends fuse them
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_tensor * cache = ggml_view_2d(ctx, st, D, n_seqs, D*es, 0);
        ggml_build_forward_expand(gf, cache);
        ggml_tensor * out = build_gdn(ctx, qkv, gates, dt, a, st, rc, idx);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_view_2d(ctx, out, D, n_seqs, D*es, n_attn*es), cache));
        ggml_tensor * attn = ggml_view_4d(ctx, out, S, H(), T, n_seqs, S*es, S*H()*es, S*H()*T*es, 0);
        ggml_build_forward_expand(gf, attn);
        ggml_tensor * gate = ggml_sigmoid(ctx, z);
        ggml_build_forward_expand(gf, gate);
        ggml_tensor * y = ggml_mul(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, attn, 1e-6f), gamma), gate);
        ggml_build_forward_expand(gf, ggml_scale(ctx, y, 1.0f));

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        std::vector<float> res;
        if (buf && ggml_backend_supports_op(backend, out)) {
            const std::vector<ggml_tensor *> inputs = { qkv, gates, z, dt, a, gamma };
            for (size_t i = 0; i < inputs.size(); ++i) {
                ggml_backend_tensor_set(inputs[i], hx[i].data(), 0, ggml_nbytes(inputs[i]));
            }
            ggml_backend_tensor_set(st, state.data(), 0, ggml_nbytes(st));
            rec.resize(ggml_nelements(rc), 0.0f);
            ggml_backend_tensor_set(rc, rec.data(), 0, ggml_nbytes(rc));
            ggml_backend_tensor_set(idx, rec_idx.data(), 0, ggml_nbytes(idx));
            if (ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS) {
                res.resize(n_attn);
                ggml_backend_tensor_get(y, res.data(), 0, ggml_nbytes(y));
                ggml_backend_tensor_get(st, state.data(), 0, ggml_nbytes(st));
                ggml_backend_tensor_get(rc, rec.data(), 0, ggml_nbytes(rc));
            }
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return res;
    }
};

static std::vector<std::vector<float>> random_layer_inputs(std::mt19937 & rng, const gated_layer & l, int T) {
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    const size_t S = gated_layer::S, H = l.H(), n = (size_t) T * l.n_seqs;
    std::vector<std::vector<float>> x = {
        std::vector<float>(S * (2*l.H_k + H) * n), std::vector<float>(2 * H * n), std::vector<float>(S * H * n),
        std::vector<float>(H), std::vector<float>(H), std::vector<float>(S),
    };
    fill_unit_rows(x[0], (int) S, rng);
    for (size_t i = 1; i < x.size(); ++i) {
        for (float & v : x[i]) {
            v = ud(rng);
        }
    }
    for (float & v : x[4]) {
        v = -0.05f - 0.1f * std::fabs(v); // a < 0: the state decays
    }
    return x;
}

static double max_abs_diff(const std::vector<float> & x, const std::vector<float> & y) {
    double d = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        d = std::max(d, (double) std::fabs(x[i] - y[i]));
    }
    return d;
}

// A prompt followed by a short block that replays the rows the prompt recorded, both against ggml_gated_delta_net:
// backends may run the prompt and its norm in one kernel, which has to leave the same base and rows as the op.
static bool run_gated_prompt(ggml_backend_t backend, int n_prompt, int n_seqs, int K, uint32_t seed) {
    std::mt19937 rng(seed);
    gated_layer plain    = { 16, n_seqs, K, false, {}, {}, std::vector<int32_t>(3 * n_seqs) };
    gated_layer deferred = { 16, n_seqs, K, true,  {}, {}, {} };
    plain.state = std::vector<float>((size_t) gated_layer::S * gated_layer::S * plain.H() * n_seqs, 0.01f);
    deferred.state = plain.state;

    double diff = 0.0;
    std::vector<int32_t> pending(n_seqs, 0), half(n_seqs, 0);
    for (const int T : { n_prompt, 3 }) {
        deferred.rec_idx = make_rec_idx(pending, half, std::vector<bool>(n_seqs, false));
        const auto x  = random_layer_inputs(rng, plain, T);
        const auto yb = deferred.run(backend, T, x); // first: a backend without the op need not run the reference
        const auto ya = yb.empty() ? yb : plain.run(backend, T, x);
        if (ya.empty()) {
            printf("  prompt of %d: not supported, skipped\n", n_prompt);
            return true;
        }
        diff = std::max(diff, max_abs_diff(ya, yb));
        std::fill(pending.begin(), pending.end(), std::min(T, K));
        std::fill(half.begin(), half.end(), 1);
    }
    printf("  prompt of %d, seqs=%d K=%d: max diff %g\n", n_prompt, n_seqs, K, diff);
    return diff < 1e-3;
}

static bool check_recurrent_inputs(ggml_backend_t backend) {
    constexpr int S = 16, K = 2;
    ggml_context * ctx = ggml_init({ 32 * ggml_tensor_overhead() + 4 * ggml_graph_overhead(), nullptr, true });
    ggml_tensor * x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, 3);
    ggml_tensor * w    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, S);
    ggml_tensor * st   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, S, 2);
    ggml_tensor * q    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, 1, 3);
    ggml_tensor * g    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 1, 3);
    ggml_tensor * base = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, 1, 2);
    ggml_tensor * off  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 3);
    ggml_tensor * idx  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 3 + 2*K + 2, 2);
    ggml_tensor * hist = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (K + 1)*S, 4);
    ggml_tensor * rec  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ggml_gated_delta_net_rec_size(S, 1, S, 1, 1, K), 4);
    ggml_tensor * ops[] = {
        ggml_ssm_conv_ragged(ctx, x, st, w, off, false),
        ggml_gated_delta_net_ragged(ctx, q, q, q, g, g, base, off),
        ggml_gdn_conv_deferred_ragged(ctx, x, w, hist, idx, K, 0, S, 1e-6f),
        ggml_gated_delta_net_deferred_ragged(ctx, q, q, q, g, g, base, rec, idx, nullptr, nullptr, K),
    };
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        ggml_free(ctx);
        return false;
    }
    bool ok = true;
    for (ggml_tensor * op : ops) {
        ggml_cgraph * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, op);
        const bool deferred = op == ops[2] || op == ops[3];
        ggml_tensor * indices = deferred ? idx : off;
        ggml_tensor * state = op == ops[2] ? hist : rec;
        const std::vector<int32_t> valid = deferred ?
            std::vector<int32_t>{ 2, 0, 1, 0, 1, -1, 0, 0, 2,  0, 2, 3, 0, 0, -1, 0, 2, 1 } :
            std::vector<int32_t>{ 0, 2, 3 };
        auto check = [&](int field, int32_t value, bool accept) {
            ggml_backend_buffer_clear(buf, 0);
            auto data = valid;
            data[field] = value;
            ggml_backend_tensor_set(indices, data.data(), 0, ggml_nbytes(indices));
            memset(op->data, 0x55, ggml_nbytes(op));
            memset(state->data, 0x55, ggml_nbytes(state));
            const ggml_status status = ggml_backend_graph_compute(backend, graph);
            auto unchanged = [](ggml_tensor * t) {
                const auto * p = (const uint8_t *) t->data;
                return std::all_of(p, p + ggml_nbytes(t), [](uint8_t b) { return b == 0x55; });
            };
            if (accept ? status != GGML_STATUS_SUCCESS :
                    (status != GGML_STATUS_FAILED || !unchanged(op) || !unchanged(state))) {
                fprintf(stderr, "%s: unexpected result for field %d = %d\n", ggml_op_name(op->op), field, value);
                ok = false;
            }
        };
        if (deferred) {
            check(0, -1, false);  // pending
            check(0, K + 1, false);
            check(1, -1, false);  // read row
            check(11, 4, false);  // write row in the second sequence
            check(11, 1, false);  // duplicate write
            check(3, K, false);   // replay path
            check(6, 1, false);   // parent
            check(16, 1, false);  // overlapping ranges
            check(17, 0, false);
            check(17, 2, false);
            check(10, 0, true);   // shared read
            ggml_gdn_deferred_set_append(op, true);
            check(2, 0, false);   // no room to append
            check(11, 2, true);
        } else {
            check(0, -1, false);
            check(1, 4, false);
            check(2, 2, false);
            check(1, 0, true);    // empty first sequence
        }
        check(0, valid[0], true);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

int main() {
    ggml_backend_load_all();

    const std::vector<gdn_cfg> cfgs = {
        {  16, 2,  6, 1, 4,   1 },
        {  16, 2,  6, 3, 4,   1 },
        {  16, 2,  4, 2, 1,   1 },
        {  32, 1,  3, 2, 8,  32 },
        {  32, 2,  6, 2, 4,   1 },
        { 128, 2,  6, 2, 8,   1 },
        { 128, 4, 12, 1, 16,  1 },
        { 128, 16, 48, 1, 9,  1 }, // qwen3.5 27B linear-attention layer, draft block 8
    };

    bool ok = true;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
            continue;
        }
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        printf("%s:\n", ggml_backend_dev_name(dev));
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU && !check_recurrent_inputs(backend)) {
            ok = false;
        }
        for (const bool append : { false, true }) {
            for (size_t j = 0; j < cfgs.size(); ++j) {
                if (!run_cfg(backend, cfgs[j], 40, 1234 + (uint32_t) j, append)) {
                    printf("  config %zu FAILED\n", j);
                    ok = false;
                }
            }
            if (!run_conv(backend, 256, 32, 4, 2, 4, 40, 99, append)) {
                printf("  conv config 0 FAILED\n");
                ok = false;
            }
            if (!run_conv(backend, 10240, 128, 32, 1, 8, 40, 100, append)) {
                printf("  conv config 1 FAILED\n");
                ok = false;
            }
            if (!run_conv(backend, 8192, 128, 32, 3, 8, 40, 101, append)) {
                printf("  conv config 2 FAILED\n");
                ok = false;
            }
        }
        for (const int n_prompt : { 100, 512, 515, 1030 }) {
            for (const int n_seqs : { 1, 2 }) {
                if (!run_gated_prompt(backend, n_prompt, n_seqs, n_seqs == 1 ? 8 : 5, 7)) {
                    printf("  prompt of %d FAILED\n", n_prompt);
                    ok = false;
                }
            }
        }
        ggml_backend_free(backend);
    }

    printf("%s\n", ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
}
