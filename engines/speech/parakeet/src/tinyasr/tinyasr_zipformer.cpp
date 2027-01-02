#include "tinyasr/tinyasr_cpu_ops.h"
#include "tinyasr/tinyasr_encoder.h"
#include "tinyasr/tinyasr_ops.h"

#include "backend_util.h"
#include "fit_util.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace parakeet::tinyasr::detail {
namespace {

[[noreturn]] void fail(const std::string & msg) {
    throw std::runtime_error("tinyasr zipformer: " + msg);
}

struct GraphHostInput {
    ggml_tensor * tensor = nullptr;
    std::vector<float> data;
};

struct GraphHostOutput {
    ggml_tensor * tensor = nullptr;
    std::vector<float> * dst = nullptr;
};

struct ZipScheduler {
    ggml_backend_sched_t sched = nullptr;
    ggml_backend_t cpu_for_threads = nullptr;
    int n_threads = 4;

    ZipScheduler(const TinyAsrModel & model, size_t max_nodes)
        : n_threads(model.n_threads()) {
        ggml_backend_t backends[2] = { model.backend(), nullptr };
        int count = 1;
        if (model.cpu_backend()) {
            backends[count++] = model.cpu_backend();
            cpu_for_threads = model.cpu_backend();
        } else {
            cpu_for_threads = model.backend();
        }
        sched = ggml_backend_sched_new(backends, nullptr, count, max_nodes, false, false);
        if (!sched) fail("failed to initialize ggml backend scheduler");
    }

    ~ZipScheduler() {
        if (sched) ggml_backend_sched_free(sched);
    }

    static void run_with_sched(ggml_backend_sched_t s, ggml_backend_t cpu_threads, int threads,
                               ggml_cgraph * gf, const std::vector<GraphHostInput> & inputs,
                               const std::vector<GraphHostOutput> & outputs) {
        ggml_backend_sched_reset(s);
        if (!ggml_backend_sched_alloc_graph(s, gf)) {
            fail("ggml_backend_sched_alloc_graph failed");
        }
        for (const auto & in : inputs) {
            if (!in.data.empty()) {
                ggml_backend_tensor_set(in.tensor, in.data.data(), 0, in.data.size() * sizeof(float));
            }
        }
        ::parakeet::backend_set_n_threads(cpu_threads, threads);
        if (ggml_backend_sched_graph_compute(s, gf) != GGML_STATUS_SUCCESS) {
            fail("ggml_backend_sched_graph_compute failed");
        }
        for (const auto & out : outputs) {
            const size_t n = (size_t) ggml_nelements(out.tensor);
            out.dst->resize(n);
            if (n > 0) {
                ggml_backend_tensor_get(out.tensor, out.dst->data(), 0, n * sizeof(float));
            }
        }
    }

    void run(ggml_cgraph * gf, const std::vector<GraphHostInput> & inputs,
             const std::vector<GraphHostOutput> & outputs) {
        run_with_sched(sched, cpu_for_threads, n_threads, gf, inputs, outputs);
    }

    EncoderMemory measure(ggml_cgraph * gf, ggml_context * graph_ctx) {
        ::parakeet::backend_set_n_threads(cpu_for_threads, n_threads);
        size_t sizes[2] = { 0, 0 };
        if (!ggml_backend_sched_reserve_size(sched, gf, sizes)) {
            fail("scheduler measurement failed");
        }
        EncoderMemory mem;
        mem.device_bytes = sizes[0];
        mem.host_compute_bytes = sizes[1];
        mem.host_bytes = fitutil::sat_add(
            (uint64_t) ggml_backend_sched_get_host_size(sched),
            fitutil::sat_add((uint64_t) ggml_get_mem_size(graph_ctx), (uint64_t) ggml_context_overhead()));
        mem.cpu_work_bytes = ggml_backend_sched_get_work_size(sched, cpu_for_threads);
        return mem;
    }
};

// Build chunk_scale[T, C] matching ChunkCausalDepthwiseConv1d._get_chunk_scale(T).
// dw_s_host has ggml layout [K, C, 2] (row-major PyTorch (2, C, K)).
std::vector<float> make_chunk_scale(const std::vector<float> & dw_s_host, int C, int K, int T) {
    std::vector<float> out((size_t) C * (size_t) T, 1.0f); // ggml [T, C]
    const float * left_edge  = dw_s_host.data();
    const float * right_edge = dw_s_host.data() + (size_t) C * (size_t) K;
    for (int c = 0; c < C; ++c) {
        float * dst = out.data() + (size_t) c * (size_t) T;
        const float * le = left_edge  + (size_t) c * (size_t) K;
        const float * re = right_edge + (size_t) c * (size_t) K;
        if (T < K) {
            for (int t = 0; t < T; ++t) {
                dst[t] = 1.0f + le[t] + re[K - T + t];
            }
        } else {
            for (int t = 0; t < K; ++t) {
                dst[t] += le[t];
                dst[T - K + t] += re[t];
            }
        }
    }
    return out;
}

// Zipformer SimpleDownsample: x [C, T] -> [C, (T + ds - 1) / ds]
ggml_tensor * zip_simple_downsample(ggml_context * ctx, bool cpu, ggml_tensor * x, int ds,
                                    const std::vector<float> & ds_weights,
                                    std::vector<GraphHostInput> * host_inputs) {
    if (cpu && TINYASR_CPU_OPS) return cpu_downsample(ctx, x, ds_weights);
    const int C = (int) x->ne[0];
    const int T = (int) x->ne[1];
    const int T_out = (T + ds - 1) / ds;
    const int pad = T_out * ds - T;
    if (pad > 0) {
        x = repeat_last_pad_dim1(ctx, x, pad);
    }
    // x: [C, T_out * ds] -> reshape [C, ds, T_out] -> permute to [ds, C, T_out] -> mul_mat with w[ds, 1] -> [1, C, T_out] -> [C, T_out]
    ggml_tensor * xr = ggml_reshape_3d(ctx, x, C, ds, T_out);
    ggml_tensor * xp = ggml_cont(ctx, ggml_permute(ctx, xr, 1, 0, 2, 3)); // [ds, C, T_out]
    ggml_tensor * xp2 = ggml_reshape_2d(ctx, xp, ds, (int64_t) C * T_out);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ds, 1);
    ggml_set_input(w);
    if (host_inputs) host_inputs->push_back({ w, ds_weights });
    // mul_mat(w[ds, 1], xp2[ds, C*T_out]) -> [1, C*T_out] -> reshape [C, T_out]
    ggml_tensor * out = ggml_mul_mat(ctx, w, xp2);
    return ggml_reshape_2d(ctx, out, C, T_out);
}

// Zipformer SimpleUpsample: x [C, T_ds] -> [C, T_ds * ds] sliced to [C, T_orig]
ggml_tensor * zip_simple_upsample(ggml_context * ctx, ggml_tensor * x, int ds, int T_orig) {
    const int C = (int) x->ne[0];
    const int T_ds = (int) x->ne[1];
    // Repeat each frame ds times: [C, 1, T_ds] -> repeat to [C, ds, T_ds] -> reshape [C, ds * T_ds]
    ggml_tensor * x3 = ggml_reshape_3d(ctx, x, C, 1, T_ds);
    ggml_tensor * rep = ggml_repeat_4d(ctx, x3, C, ds, T_ds, 1);
    ggml_tensor * flat = ggml_reshape_2d(ctx, rep, C, T_ds * ds);
    if (T_orig < T_ds * ds) {
        flat = ggml_cont(ctx, ggml_view_2d(ctx, flat, C, T_orig, flat->nb[1], 0));
    }
    return flat;
}

// Zipformer convert_num_channels: x [C_in, T] -> [C_out, T]
ggml_tensor * zip_convert_channels(ggml_context * ctx, ggml_tensor * x, int C_out) {
    const int C_in = (int) x->ne[0];
    const int T = (int) x->ne[1];
    if (C_out == C_in) return x;
    if (C_out < C_in) {
        return ggml_cont(ctx, ggml_view_2d(ctx, x, C_out, T, x->nb[1], 0));
    }
    return zero_pad_dim0(ctx, x, 0, C_out - C_in);
}

// Zipformer BypassModule: orig + (x - orig) * bypass_scale
ggml_tensor * zip_bypass(ggml_context * ctx, bool cpu, ggml_tensor * orig, ggml_tensor * x, ggml_tensor * scale) {
    if (cpu && TINYASR_CPU_OPS) return cpu_bypass(ctx, orig, x, scale);
    ggml_tensor * diff = ggml_sub(ctx, x, orig);
    return ggml_add(ctx, orig, ggml_mul(ctx, diff, scale));
}

// SimpleUpsample of x, then its bypass with orig
ggml_tensor * zip_upsample_bypass(ggml_context * ctx, bool cpu, ggml_tensor * orig, ggml_tensor * x, ggml_tensor * scale, int ds) {
    if (cpu && TINYASR_CPU_OPS) return cpu_bypass(ctx, orig, x, scale, ds);
    return zip_bypass(ctx, cpu, orig, zip_simple_upsample(ctx, x, ds, (int) orig->ne[1]), scale);
}

ggml_tensor * zip_bias_norm(ggml_context * ctx, bool cpu, ggml_tensor * x, ggml_tensor * bias, const float & scale) {
    return cpu && TINYASR_CPU_OPS ? cpu_rms_norm(ctx, x, bias, scale, 1e-10f) : bias_norm(ctx, x, bias, scale);
}

// Zipformer FeedforwardModule with residual: x + out_proj(SwooshL(in_proj(x)))
ggml_tensor * zip_ffn(ggml_context * ctx, bool cpu, ggml_tensor * x,
                      ggml_tensor * in_w, ggml_tensor * in_b,
                      ggml_tensor * out_w, ggml_tensor * out_b) {
    if (cpu && TINYASR_CPU_OPS) return cpu_linear(ctx, cpu_linear(ctx, x, in_w, in_b, Act::SwooshL), out_w, out_b, Act::None, x);
    ggml_tensor * h = linear(ctx, x, in_w, in_b);
    h = swoosh_l(ctx, h, cpu);
    return ggml_add(ctx, x, linear(ctx, h, out_w, out_b));
}

// Zipformer NonlinAttention with residual (offline & streaming)
// attn_w_h0: [k_len, T, 1] (head 0 of attn_weights)
ggml_tensor * zip_nonlin_attn(ggml_context * ctx, bool cpu, ggml_tensor * x, ggml_tensor * attn_w_h0,
                              ggml_tensor * in_w, ggml_tensor * in_b,
                              ggml_tensor * out_w, ggml_tensor * out_b,
                              ggml_tensor * cached_na_in,   // [H_na, L] or null (offline)
                              ggml_tensor ** cached_na_out) // updated [H_na, L] or null
{
    const bool ops = cpu && TINYASR_CPU_OPS;
    const int T = (int) x->ne[1];
    ggml_tensor * proj = ops ? cpu_linear(ctx, x, in_w, in_b) : linear(ctx, x, in_w, in_b); // [3*H_na, T]
    const int H_na = (int) proj->ne[0] / 3;
    const size_t nb1 = proj->nb[1];
    const size_t esz = ggml_element_size(proj);

    ggml_tensor * y = ggml_view_2d(ctx, proj, H_na, T, nb1, (size_t) (2 * H_na) * esz);
    ggml_tensor * xv; // [H_na, T]
    if (ops) {
        xv = cpu_tanh_gate(ctx, proj);
    } else {
        ggml_tensor * s = ggml_cont(ctx, ggml_view_2d(ctx, proj, H_na, T, nb1, 0));
        ggml_tensor * v = ggml_cont(ctx, ggml_view_2d(ctx, proj, H_na, T, nb1, (size_t) H_na * esz));
        y = ggml_cont(ctx, y);
        xv = ggml_mul(ctx, v, ggml_tanh(ctx, s));
    }

    ggml_tensor * xv_full = xv;
    if (cached_na_in) {
        const int L = (int) cached_na_in->ne[1];
        xv_full = ggml_concat(ctx, cached_na_in, xv, 1); // [H_na, L + T]
        const int k_len = L + T;
        ggml_tensor * next_cache = ggml_cont(ctx, ggml_view_2d(ctx, xv_full, H_na, L,
                                                               xv_full->nb[1],
                                                               (size_t) (k_len - L) * xv_full->nb[1]));
        if (cached_na_out) *cached_na_out = next_cache;
    }

    if (ops) {
        return cpu_linear(ctx, ggml_mul(ctx, cpu_attn_apply(ctx, attn_w_h0, xv_full, 1), y), out_w, out_b, Act::None, x);
    }

    // attn_w_h0: [k_len, T] (view 2d of head 0)
    // xv_full_t: [k_len, H_na]
    // mul_mat(xv_full_t[k_len, H_na], attn_w_h0[k_len, T]) -> [H_na, T]
    ggml_tensor * aw2 = ggml_reshape_2d(ctx, attn_w_h0, attn_w_h0->ne[0], T);
    ggml_tensor * xv_t = ggml_cont(ctx, ggml_transpose(ctx, xv_full));
    ggml_tensor * ctx_v = ggml_mul_mat(ctx, xv_t, aw2); // [H_na, T]
    ctx_v = ggml_mul(ctx, ctx_v, y);
    return ggml_add(ctx, x, linear(ctx, ctx_v, out_w, out_b));
}

// Zipformer SelfAttention with residual (uses precomputed attn_weights [k_len, T, num_heads])
ggml_tensor * zip_self_attn(ggml_context * ctx, bool cpu, ggml_tensor * x, ggml_tensor * attn_weights,
                            int num_heads, int val_head_dim,
                            ggml_tensor * in_w, ggml_tensor * in_b,
                            ggml_tensor * out_w, ggml_tensor * out_b,
                            ggml_tensor * cached_val_in,   // [H*VD, L] or null
                            ggml_tensor ** cached_val_out) // updated [H*VD, L] or null
{
    const bool ops = cpu && TINYASR_CPU_OPS;
    const int T = (int) x->ne[1];
    const int V_dim = num_heads * val_head_dim;
    ggml_tensor * v = ops ? cpu_linear(ctx, x, in_w, in_b) : linear(ctx, x, in_w, in_b); // [V_dim, T]
    int k_len = T;
    if (cached_val_in) {
        const int L = (int) cached_val_in->ne[1];
        v = ggml_concat(ctx, cached_val_in, v, 1); // [V_dim, L + T]
        k_len = L + T;
        ggml_tensor * next_cache = ggml_cont(ctx, ggml_view_2d(ctx, v, V_dim, L,
                                                               v->nb[1],
                                                               (size_t) (k_len - L) * v->nb[1]));
        if (cached_val_out) *cached_val_out = next_cache;
    }

    if (ops) return cpu_linear(ctx, cpu_attn_apply(ctx, attn_weights, v, num_heads), out_w, out_b, Act::None, x);

    // v: [VD, H, k_len] -> permute to [k_len, VD, H]
    ggml_tensor * v3 = ggml_reshape_3d(ctx, v, val_head_dim, num_heads, k_len);
    ggml_tensor * vt = ggml_cont(ctx, ggml_permute(ctx, v3, 1, 2, 0, 3)); // old0(VD)->1, old1(H)->2, old2(k_len)->0
    // mul_mat(vt[k_len, VD, H], attn_weights[k_len, T, H]) -> [VD, T, H]
    ggml_tensor * out = ggml_mul_mat(ctx, vt, attn_weights);
    // permute [VD, T, H] -> [VD, H, T] -> reshape [V_dim, T]
    out = ggml_cont(ctx, ggml_permute(ctx, out, 0, 2, 1, 3));
    out = ggml_reshape_2d(ctx, out, V_dim, T);
    return ggml_add(ctx, x, linear(ctx, out, out_w, out_b));
}

// Zipformer ConvolutionModule with residual (ChunkCausalDepthwiseConv1d, offline or streaming)
ggml_tensor * zip_conv_module(ggml_context * ctx, bool cpu, ggml_tensor * x,
                              const ZipformerConvWeights & cw,
                              int dim, int kernel, int chunk_size_s,
                              ggml_tensor * cached_conv_in,   // [left_pad, dim] or null
                              ggml_tensor ** cached_conv_out, // updated [left_pad, dim] or null
                              ggml_tensor * valid_mask_tc,    // [T, 1] (1 valid, 0 padded) or null
                              std::vector<GraphHostInput> * host_inputs) {
    const int T = (int) x->ne[1];
    const int left_pad = kernel / 2;

    if (cpu && TINYASR_CPU_OPS && (chunk_size_s <= 0 || chunk_size_s >= T)) {
        ggml_tensor * g = cpu_linear(ctx, x, cw.in_w, cw.in_b); // [2 * dim, T]
        g = cpu_gate(ctx, ggml_view_2d(ctx, g, dim, T, g->nb[1], 0), ggml_view_2d(ctx, g, dim, T, g->nb[1], (size_t) dim * sizeof(float))); // [dim, T]
        if (valid_mask_tc) g = ggml_mul(ctx, g, ggml_reshape_2d(ctx, valid_mask_tc, 1, T));
        if (cached_conv_in) {
            g = ggml_concat(ctx, ggml_cont(ctx, ggml_transpose(ctx, cached_conv_in)), g, 1); // [dim, left_pad + T]
            ggml_tensor * tail = ggml_view_2d(ctx, g, dim, left_pad, g->nb[1], (size_t) T * g->nb[1]);
            if (cached_conv_out) *cached_conv_out = ggml_cont(ctx, ggml_transpose(ctx, tail));
        }
        g = cpu_zip_dwconv_swoosh(ctx, g, T, cw.dw_c_w, cw.dw_c_b, cw.dw_k_w, cw.dw_k_b, cw.dw_s_host);
        return cpu_linear(ctx, g, cw.out_w, cw.out_b, Act::None, x);
    }

    ggml_tensor * proj = linear(ctx, x, cw.in_w, cw.in_b); // [2*dim, T]
    ggml_tensor * gated;
    if (cpu) {
        gated = ggml_siglu(ctx, proj);
    } else {
        const size_t offset = (size_t) dim * ggml_element_size(proj);
        ggml_tensor * a = ggml_cont(ctx, ggml_view_2d(ctx, proj, dim, T, proj->nb[1], 0));
        ggml_tensor * g = ggml_cont(ctx, ggml_view_2d(ctx, proj, dim, T, proj->nb[1], offset));
        gated = ggml_mul(ctx, a, ggml_sigmoid(ctx, g));
    }

    // Transpose to planar [T, dim] for 1D depthwise conv along dim0.
    ggml_tensor * xt = ggml_cont(ctx, ggml_transpose(ctx, gated)); // [T, dim]
    if (valid_mask_tc) {
        xt = ggml_mul(ctx, xt, valid_mask_tc);
    }

    ggml_tensor * x_causal = nullptr;
    ggml_tensor * x_chunk = nullptr;

    if (cached_conv_in) {
        // Streaming: prepend cached_conv_in [left_pad, dim] along dim0.
        ggml_tensor * x_cat = ggml_concat(ctx, cached_conv_in, xt, 0); // [left_pad + T, dim]
        const int tot = left_pad + T;
        ggml_tensor * next_cache = ggml_cont(ctx, ggml_view_2d(ctx, x_cat, left_pad, dim,
                                                               x_cat->nb[1],
                                                               (size_t) (tot - left_pad) * ggml_element_size(x_cat)));
        if (cached_conv_out) *cached_conv_out = next_cache;

        x_causal = dw_conv1d_planar(ctx, cw.dw_c_w, cw.dw_c_b, x_cat, /*pad=*/0); // [T, dim]
        ggml_tensor * xk = dw_conv1d_planar(ctx, cw.dw_k_w, cw.dw_k_b, xt, /*pad=*/left_pad); // [T, dim]
        ggml_tensor * cs = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T, dim);
        ggml_set_input(cs);
        if (host_inputs) host_inputs->push_back({ cs, make_chunk_scale(cw.dw_s_host, dim, kernel, T) });
        x_chunk = ggml_mul(ctx, xk, cs);
    } else {
        // Offline (full-context when chunk_size_s <= 0 or >= T, else chunked).
        ggml_tensor * x_lpad = zero_pad_dim0(ctx, xt, left_pad, 0); // [left_pad + T, dim]
        x_causal = dw_conv1d_planar(ctx, cw.dw_c_w, cw.dw_c_b, x_lpad, /*pad=*/0);

        const int cs_len = (chunk_size_s <= 0 || chunk_size_s > T) ? T : chunk_size_s;
        if (cs_len == T) {
            ggml_tensor * xk = dw_conv1d_planar(ctx, cw.dw_k_w, cw.dw_k_b, xt, /*pad=*/left_pad);
            ggml_tensor * cs = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T, dim);
            ggml_set_input(cs);
            if (host_inputs) host_inputs->push_back({ cs, make_chunk_scale(cw.dw_s_host, dim, kernel, T) });
            x_chunk = ggml_mul(ctx, xk, cs);
        } else {
            const int n_chunks = (T + cs_len - 1) / cs_len;
            const int right_pad = n_chunks * cs_len - T;
            ggml_tensor * xp = right_pad > 0 ? zero_pad_dim0(ctx, xt, 0, right_pad) : xt; // [n_chunks*cs_len, dim]
            ggml_tensor * cs_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cs_len, dim);
            ggml_set_input(cs_t);
            if (host_inputs) host_inputs->push_back({ cs_t, make_chunk_scale(cw.dw_s_host, dim, kernel, cs_len) });
            ggml_tensor * acc = nullptr;
            for (int c = 0; c < n_chunks; ++c) {
                ggml_tensor * slice = ggml_cont(ctx, ggml_view_2d(ctx, xp, cs_len, dim, xp->nb[1],
                                                                  (size_t) (c * cs_len) * ggml_element_size(xp)));
                ggml_tensor * yk = dw_conv1d_planar(ctx, cw.dw_k_w, cw.dw_k_b, slice, /*pad=*/left_pad);
                yk = ggml_mul(ctx, yk, cs_t);
                acc = acc ? ggml_concat(ctx, acc, yk, 0) : yk;
            }
            if (right_pad > 0) {
                acc = ggml_cont(ctx, ggml_view_2d(ctx, acc, T, dim, acc->nb[1], 0));
            }
            x_chunk = acc;
        }
    }

    ggml_tensor * y = ggml_add(ctx, x_chunk, x_causal); // [T, dim]
    y = ggml_cont(ctx, ggml_transpose(ctx, y));         // [dim, T]
    y = swoosh_r(ctx, y, cpu);
    return ggml_add(ctx, x, linear(ctx, y, cw.out_w, cw.out_b));
}

// Zipformer RelPositionMultiheadAttentionWeights
ggml_tensor * zip_attn_weights(ggml_context * ctx, bool cpu, ggml_tensor * x, ggml_tensor * pos_emb,
                               int num_heads, int q_dim, int p_dim,
                               ggml_tensor * in_w, ggml_tensor * in_b, ggml_tensor * pos_w,
                               ggml_tensor * attn_mask,        // [k_len, T] or [k_len, 1] additive mask or null
                               ggml_tensor * cached_key_in,    // [H*QD, L] or null
                               ggml_tensor ** cached_key_out)  // updated [H*QD, L] or null
{
    const int T = (int) x->ne[1];
    const int Q_tot = num_heads * q_dim;
    const int L = cached_key_in ? (int) cached_key_in->ne[1] : 0;
    const int k_len = L + T;
    const bool ops = cpu && TINYASR_CPU_OPS;
    ggml_tensor * proj = ops ? cpu_linear(ctx, x, in_w, in_b) : linear(ctx, x, in_w, in_b);
    const size_t key_offset = (size_t) Q_tot * proj->nb[0];

    if (ops) {
        ggml_tensor * q = ggml_view_2d(ctx, proj, Q_tot, T, proj->nb[1], 0);
        ggml_tensor * k = ggml_view_2d(ctx, proj, Q_tot, T, proj->nb[1], key_offset);
        ggml_tensor * p = ggml_view_2d(ctx, proj, num_heads * p_dim, T, proj->nb[1], 2 * key_offset);
        if (cached_key_in) {
            k = ggml_concat(ctx, cached_key_in, k, 1);
            if (cached_key_out) *cached_key_out = ggml_cont(ctx, ggml_view_2d(ctx, k, Q_tot, L, k->nb[1], (size_t) T * k->nb[1]));
        }
        return cpu_attn_weights(ctx, q, k, p, cpu_linear(ctx, pos_emb, pos_w, nullptr), attn_mask, num_heads);
    }

    // Each head is [dim, time] with a time stride spanning the packed projection.
    auto heads = [&](ggml_tensor * src, int dim, int frames, size_t offset) {
        ggml_tensor * view = ggml_view_3d(ctx, src, dim, frames, num_heads,
                                          src->nb[1], (size_t) dim * src->nb[0], offset);
        return cpu ? view : ggml_cont(ctx, view);
    };
    ggml_tensor * qh = heads(proj, q_dim, T, 0);
    ggml_tensor * ph = heads(proj, p_dim, T, 2 * key_offset);
    ggml_tensor * kh;
    if (cached_key_in) {
        ggml_tensor * k = ggml_view_2d(ctx, proj, Q_tot, T, proj->nb[1], key_offset);
        k = ggml_concat(ctx, cached_key_in, cpu ? k : ggml_cont(ctx, k), 1);
        if (cached_key_out) {
            *cached_key_out = ggml_cont(ctx, ggml_view_2d(ctx, k, Q_tot, L, k->nb[1], (size_t) T * k->nb[1]));
        }
        kh = heads(k, q_dim, k_len, 0);
    } else {
        kh = heads(proj, q_dim, T, key_offset);
    }

    // Content scores: mul_mat(kh[QD, k_len, H], qh[QD, T, H]) -> [k_len, T, H]
    ggml_tensor * scores = ggml_mul_mat(ctx, kh, qh);

    // Position scores: pos_emb [pos_dim, seq_len2] -> linear_pos -> [H*PD, seq_len2]
    const int seq_len2 = (int) pos_emb->ne[1];
    ggml_tensor * pe = ggml_mul_mat(ctx, pos_w, pos_emb); // [H*PD, seq_len2]
    ggml_tensor * peh = heads(pe, p_dim, seq_len2, 0);
    // Keep position vectors packed for the four-element CPU dot product.
    if (cpu && p_dim == 4) {
        peh = ggml_cont(ctx, peh);
    }
    ggml_tensor * pscores = ggml_mul_mat(ctx, peh, ph); // [seq_len2, T, H]
    pscores = rel_pos_shift(ctx, pscores, T, L, !cpu); // [k_len, T, H]

    scores = ggml_add(ctx, scores, pscores);
    return ggml_soft_max_ext(ctx, scores, attn_mask, 1.0f, 0.0f);
}

// Graph tensors of one layer's streaming caches. All null for offline.
struct ZipLayerCacheTensors {
    ggml_tensor * key = nullptr;
    ggml_tensor * nonlin_attn = nullptr;
    ggml_tensor * val1 = nullptr;
    ggml_tensor * val2 = nullptr;
    ggml_tensor * conv1 = nullptr;
    ggml_tensor * conv2 = nullptr;
};

// One Zipformer encoder layer of stack s (offline or streaming)
ggml_tensor * zip_layer(ggml_context * ctx, bool cpu, ggml_tensor * x, const ModelConfig & cfg, int s,
                        const ZipformerLayerWeights & ly, ggml_tensor * pos_emb, ggml_tensor * attn_mask, int chunk_size_s,
                        const ZipLayerCacheTensors & in, ZipLayerCacheTensors & out, ggml_tensor * valid_mask_tc,
                        std::vector<GraphHostInput> * host_inputs) {
    const int d = cfg.encoder_dim[(size_t) s];
    const int H = cfg.num_heads[(size_t) s];
    const int qd = cfg.query_head_dim[(size_t) s];
    const int vd = cfg.value_head_dim[(size_t) s];
    const int pd = cfg.pos_head_dim[(size_t) s];
    const int kernel = cfg.cnn_module_kernel[(size_t) s];
    ggml_tensor * src_orig = x;

    ggml_tensor * aw = zip_attn_weights(ctx, cpu, x, pos_emb, H, qd, pd, ly.aw_in_w, ly.aw_in_b, ly.aw_pos_w, attn_mask, in.key, &out.key);
    ggml_tensor * aw_h0 = ggml_view_3d(ctx, aw, aw->ne[0], aw->ne[1], 1, aw->nb[1], aw->nb[2], 0);

    x = zip_ffn(ctx, cpu, x, ly.ff1_in_w, ly.ff1_in_b, ly.ff1_out_w, ly.ff1_out_b);
    x = zip_nonlin_attn(ctx, cpu, x, aw_h0, ly.na_in_w, ly.na_in_b, ly.na_out_w, ly.na_out_b, in.nonlin_attn, &out.nonlin_attn);
    x = zip_self_attn(ctx, cpu, x, aw, H, vd, ly.sa1_in_w, ly.sa1_in_b, ly.sa1_out_w, ly.sa1_out_b, in.val1, &out.val1);
    x = zip_conv_module(ctx, cpu, x, ly.c1, d, kernel, chunk_size_s, in.conv1, &out.conv1, valid_mask_tc, host_inputs);
    x = zip_ffn(ctx, cpu, x, ly.ff2_in_w, ly.ff2_in_b, ly.ff2_out_w, ly.ff2_out_b);
    x = zip_bypass(ctx, cpu, src_orig, x, ly.byp_mid);
    x = zip_self_attn(ctx, cpu, x, aw, H, vd, ly.sa2_in_w, ly.sa2_in_b, ly.sa2_out_w, ly.sa2_out_b, in.val2, &out.val2);
    x = zip_conv_module(ctx, cpu, x, ly.c2, d, kernel, chunk_size_s, in.conv2, &out.conv2, valid_mask_tc, host_inputs);
    x = zip_ffn(ctx, cpu, x, ly.ff3_in_w, ly.ff3_in_b, ly.ff3_out_w, ly.ff3_out_b);
    x = zip_bias_norm(ctx, cpu, x, ly.norm_bias, ly.norm_scale);
    return zip_bypass(ctx, cpu, src_orig, x, ly.byp);
}

// Zipformer Conv2dSubsampling projection (offline or streaming)
// fbank_in: [80, T_fbank, 1, 1] F32
// Output: [d0, T_50hz] F32
ggml_tensor * zip_conv_embed(ggml_context * ctx, bool cpu, const SubsamplingWeights & sub, ggml_tensor * fbank_in,
                             ggml_tensor * cn_cache_in,    // [19, 3, 128, 1] or null (offline)
                             ggml_tensor ** cn_cache_out) { // updated [19, 3, 128, 1] or null
    if (cpu && TINYASR_CPU_OPS) {
        // Channels-last: [C, W, H]
        ggml_tensor * x = ggml_reshape_3d(ctx, fbank_in, 1, fbank_in->ne[0], fbank_in->ne[1]);
        x = cpu_conv2d(ctx, x, sub.conv0_w, sub.conv0_b, Act::SwooshR, /*sw=*/1, /*sh=*/1, /*pw=*/1);
        x = cpu_conv2d(ctx, x, sub.conv1_w, sub.conv1_b, Act::SwooshR, /*sw=*/2, /*sh=*/2, /*pw=*/0);
        x = cpu_conv2d(ctx, x, sub.conv2_w, sub.conv2_b, Act::SwooshR, /*sw=*/2, /*sh=*/1, /*pw=*/0);
        const int64_t C = x->ne[0], W = x->ne[1];
        int64_t T = x->ne[2];
        ggml_tensor * ctx_x = x;
        if (cn_cache_in) {
            const int64_t pad_h = cn_cache_in->ne[1];
            if (T <= pad_h) fail("zipformer streaming chunk too short for ConvNeXt lookahead");
            T -= pad_h;
            ggml_tensor * cache = ggml_cont(ctx, ggml_permute(ctx, cn_cache_in, 1, 2, 0, 3)); // [W, H, C] -> [C, W, H]
            ctx_x = ggml_concat(ctx, cache, x, 2);
            ggml_tensor * tail = ggml_view_3d(ctx, ctx_x, C, W, pad_h, ctx_x->nb[1], ctx_x->nb[2], (size_t) T * ctx_x->nb[2]);
            if (cn_cache_out) *cn_cache_out = ggml_cont(ctx, ggml_permute(ctx, tail, 2, 0, 1, 3));
        }
        ggml_tensor * h = cpu_dwconv(ctx, ctx_x, sub.cn_dw_w, sub.cn_dw_b, /*pw=*/3, /*ph=*/cn_cache_in ? 0 : 3, W, T);
        h = cpu_linear(ctx, ggml_reshape_2d(ctx, h, C, W * T), sub.cn_pw1_w, sub.cn_pw1_b, Act::SwooshL);
        h = cpu_linear(ctx, h, sub.cn_pw2_w, sub.cn_pw2_b, Act::None, ggml_view_2d(ctx, x, C, W * T, x->nb[1], 0));
        h = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, h, C, W, T), 1, 0, 2, 3)); // [W, C, T]
        return cpu_linear(ctx, ggml_reshape_2d(ctx, h, W * C, T), sub.out_w, sub.out_b);
    }

    // 3 Conv2D layers + SwooshR
    ggml_tensor * x = conv2d_f32(ctx, sub.conv0_w, sub.conv0_b, fbank_in, /*sw=*/1, /*sh=*/1, /*pw=*/1, /*ph=*/0);
    x = swoosh_r(ctx, x, cpu);
    x = conv2d_f32(ctx, sub.conv1_w, sub.conv1_b, x, /*sw=*/2, /*sh=*/2, /*pw=*/0, /*ph=*/0);
    x = swoosh_r(ctx, x, cpu);
    x = conv2d_f32(ctx, sub.conv2_w, sub.conv2_b, x, /*sw=*/2, /*sh=*/1, /*pw=*/0, /*ph=*/0);
    x = swoosh_r(ctx, x, cpu);
    // x: [W=19, H=T_conv, C=128, 1]
    const int W = (int) x->ne[0];
    const int H = (int) x->ne[1];
    const int C = (int) x->ne[2];

    ggml_tensor * bypass = x;
    ggml_tensor * dw = nullptr;
    int T_out = H;
    if (cn_cache_in) {
        // Streaming ConvNeXt: H = T_out + 3 (3 right lookahead frames).
        const int pad_h = (int) cn_cache_in->ne[1]; // 3
        if (H <= pad_h) fail("zipformer streaming chunk too short for ConvNeXt lookahead");
        T_out = H - pad_h;
        bypass = ggml_cont(ctx, ggml_view_4d(ctx, x, W, T_out, C, 1, x->nb[1], x->nb[2], x->nb[3], 0));
        ggml_tensor * x_cat = ggml_concat(ctx, cn_cache_in, x, 1); // [19, pad_h + H, 128, 1]
        ggml_tensor * next_cache = ggml_cont(ctx, ggml_view_4d(ctx, x_cat, W, pad_h, C, 1,
                                                               x_cat->nb[1], x_cat->nb[2], x_cat->nb[3],
                                                               (size_t) T_out * x_cat->nb[1]));
        if (cn_cache_out) *cn_cache_out = next_cache;
        dw = ggml_conv_2d_dw_direct(ctx, sub.cn_dw_w, x_cat, 1, 1, /*pw=*/3, /*ph=*/0, 1, 1);
    } else {
        dw = ggml_conv_2d_dw_direct(ctx, sub.cn_dw_w, x, 1, 1, /*pw=*/3, /*ph=*/3, 1, 1);
    }
    dw = ggml_add(ctx, dw, ggml_reshape_4d(ctx, sub.cn_dw_b, 1, 1, C, 1));

    // Pointwise conv1 -> SwooshL -> pointwise conv2 + residual
    // [W, T_out, C, 1] -> permute [C, W, T_out, 1] -> reshape [C, W*T_out]
    ggml_tensor * dw_c = ggml_cont(ctx, ggml_permute(ctx, dw, 1, 2, 0, 3));
    ggml_tensor * h = linear(ctx, ggml_reshape_2d(ctx, dw_c, C, (int64_t) W * T_out), sub.cn_pw1_w, sub.cn_pw1_b);
    h = swoosh_l(ctx, h, cpu);
    h = linear(ctx, h, sub.cn_pw2_w, sub.cn_pw2_b);
    h = ggml_reshape_4d(ctx, h, C, W, T_out, 1);

    ggml_tensor * h_wct;
    if (cpu) {
        h_wct = ggml_cont(ctx, ggml_permute(ctx, h, 1, 0, 2, 3));
        h_wct = ggml_add(ctx, h_wct, ggml_permute(ctx, bypass, 0, 2, 1, 3));
    } else {
        ggml_tensor * bypass_c = ggml_cont(ctx, ggml_permute(ctx, bypass, 1, 2, 0, 3));
        h = ggml_add(ctx, bypass_c, h);
        h_wct = ggml_cont(ctx, ggml_permute(ctx, h, 1, 0, 2, 3));
    }
    ggml_tensor * flat = ggml_reshape_2d(ctx, h_wct, (int64_t) W * C, T_out);

    return linear(ctx, flat, sub.out_w, sub.out_b);
}

// Subsampling + BiasNorm + optional language embedding
ggml_tensor * zip_subsampling(ggml_context * ctx, const TinyAsrModel & model,
                              ggml_tensor * fbank_in, int lang_id,
                              ggml_tensor * cn_cache_in, ggml_tensor ** cn_cache_out,
                              std::vector<GraphHostInput> * host_inputs) {
    const auto & sub = model.subsampling();
    const bool cpu = ::parakeet::backend_is_cpu(model.backend());
    ggml_tensor * out = zip_conv_embed(ctx, cpu, sub, fbank_in, cn_cache_in, cn_cache_out);
    out = zip_bias_norm(ctx, cpu, out, sub.norm_bias, sub.norm_scale);

    // Optional language embedding added to 50 Hz encoder input
    const auto & dj = model.dj();
    if (!dj.lang_embed.empty() && lang_id >= 0 && lang_id < dj.lang_embed_rows) {
        const int d0 = dj.lang_embed_dim;
        ggml_tensor * le = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d0);
        ggml_set_input(le);
        if (host_inputs) {
            const float * row = dj.lang_embed.data() + (size_t) lang_id * (size_t) d0;
            host_inputs->push_back({ le, std::vector<float>(row, row + d0) });
        }
        out = ggml_add(ctx, out, le);
    }
    return out;
}

// Build additive chunked attention mask [T_s, T_s] (0 allowed, -1000 masked).
std::vector<float> make_zip_chunk_attn_mask(int T_s, int chunk_s, int left_chunks) {
    std::vector<float> mask((size_t) T_s * (size_t) T_s, 0.0f);
    for (int t = 0; t < T_s; ++t) {
        const int tc = t / chunk_s;
        for (int s = 0; s < T_s; ++s) {
            const int sc = s / chunk_s;
            if (sc > tc || (left_chunks >= 0 && sc < tc - left_chunks)) {
                mask[(size_t) t * (size_t) T_s + (size_t) s] = -1000.0f;
            }
        }
    }
    return mask;
}

ggml_tensor * zip_full_dim_output(ggml_context * ctx, const std::vector<ggml_tensor *> & outputs,
                                  const std::vector<int> & encoder_dims) {
    const int n = (int) outputs.size();
    ggml_tensor * acc = outputs.back();
    int cur_dim = encoder_dims.back();
    const int T = (int) acc->ne[1];
    for (int i = n - 2; i >= 0; --i) {
        const int d = encoder_dims[(size_t) i];
        if (d > cur_dim) {
            ggml_tensor * src = outputs[(size_t) i];
            ggml_tensor * slice = ggml_cont(ctx, ggml_view_2d(ctx, src, d - cur_dim, T,
                                                              src->nb[1],
                                                              (size_t) cur_dim * ggml_element_size(src)));
            acc = ggml_concat(ctx, acc, slice, 0);
            cur_dim = d;
        }
    }
    return acc;
}

} // namespace

void EncoderStreamState::init(const TinyAsrModel & model) {
    const auto & cfg = model.config();
    processed_50hz_frames = 0;
    zip_layers.clear();
    zap_layers.clear();

    if (cfg.arch == Arch::Zipformer) {
        // ConvNeXt left pad: [W=19, H=3, C=128]
        convnext_cache.assign(19u * 3u * 128u, 0.0f);
        zip_layers.resize((size_t) cfg.total_layers());
        int idx = 0;
        for (int s = 0; s < cfg.n_stacks; ++s) {
            const int nl = cfg.num_encoder_layers[(size_t) s];
            const int d = cfg.encoder_dim[(size_t) s];
            const int ds = cfg.downsampling_factor[(size_t) s];
            const int H = cfg.num_heads[(size_t) s];
            const int qd = cfg.query_head_dim[(size_t) s];
            const int vd = cfg.value_head_dim[(size_t) s];
            const int left_s = cfg.left_context_frames / ds;
            const int na_dim = (3 * d) / 4;
            const int conv_pad = cfg.cnn_module_kernel[(size_t) s] / 2;
            for (int l = 0; l < nl; ++l) {
                auto & c = zip_layers[(size_t) idx++];
                c.key.assign((size_t) (H * qd) * (size_t) left_s, 0.0f);
                c.nonlin_attn.assign((size_t) na_dim * (size_t) left_s, 0.0f);
                c.val1.assign((size_t) (H * vd) * (size_t) left_s, 0.0f);
                c.val2.assign((size_t) (H * vd) * (size_t) left_s, 0.0f);
                c.conv1.assign((size_t) conv_pad * (size_t) d, 0.0f);
                c.conv2.assign((size_t) conv_pad * (size_t) d, 0.0f);
            }
        }
    } else {
        // Zapformer causal ConvNeXt left pad: [W=19, H=6, C=128]
        convnext_cache.assign(19u * 6u * 128u, 0.0f);
        zap_layers.resize((size_t) cfg.total_layers());
        int idx = 0;
        for (int s = 0; s < cfg.n_stacks; ++s) {
            const int nl = cfg.num_encoder_layers[(size_t) s];
            const int d = cfg.encoder_dim[(size_t) s];
            const int ds = cfg.downsampling_factor[(size_t) s];
            const int H = cfg.num_heads[(size_t) s];
            const int qd = cfg.query_head_dim[(size_t) s];
            const int vd = cfg.value_head_dim[(size_t) s];
            const int left_s = cfg.left_context_frames / ds;
            const int kernel = cfg.cnn_module_kernel[(size_t) s];
            const int conv_pad = std::max(0, kernel - 1);
            for (int l = 0; l < nl; ++l) {
                auto & c = zap_layers[(size_t) idx++];
                const auto & ly = model.zap_stacks()[(size_t) s].layers[(size_t) l];
                c.key.assign((size_t) (H * qd) * (size_t) left_s, 0.0f);
                c.value.assign((size_t) (H * vd) * (size_t) left_s, 0.0f);
                c.conv.assign((size_t) conv_pad * (size_t) d, 0.0f);
                const float bf = 100.0f * std::fabs(ly.norm_ballast_frames);
                c.norm_len = bf;
                c.norm_stats = bf * ly.norm_ballast_rms * ly.norm_ballast_rms;
                c.attn_wm_sum.assign((size_t) (H * vd), 0.0f);
                c.attn_wm_frames = 0;
                if (kernel > 0) {
                    c.conv_wm_sum.assign((size_t) d, 0.0f);
                } else {
                    c.conv_wm_sum.clear();
                }
                c.conv_wm_frames = 0;
            }
        }
    }
}

ggml_backend_sched_t EncoderStreamState::ensure_scheduler(const TinyAsrModel & model, size_t max_nodes) {
    if (sched && sched_max_nodes >= max_nodes) {
        return sched;
    }
    release_scheduler();
    ggml_backend_t backends[2] = { model.backend(), nullptr };
    int count = 1;
    if (model.cpu_backend()) {
        backends[count++] = model.cpu_backend();
    }
    sched = ggml_backend_sched_new(backends, nullptr, count, max_nodes, false, false);
    if (!sched) fail("failed to initialize persistent stream scheduler");
    sched_max_nodes = max_nodes;
    return sched;
}

uint64_t stream_state_host_bytes(const TinyAsrModel & model) {
    const auto & cfg = model.config();
    const uint64_t pad_h = (cfg.arch == Arch::Zipformer) ? 3ull : 6ull;
    // Account for both current and next ping-pong buffers (x2) for ConvNeXt and per-layer caches.
    uint64_t bytes = fitutil::sat_mul(fitutil::sat_mul(19ull * 128ull, pad_h), sizeof(float) * 2ull);
    for (int s = 0; s < cfg.n_stacks; ++s) {
        const uint64_t d = (uint64_t) cfg.encoder_dim[(size_t) s];
        const uint64_t ds = (uint64_t) cfg.downsampling_factor[(size_t) s];
        const uint64_t nl = (uint64_t) cfg.num_encoder_layers[(size_t) s];
        const uint64_t H = (uint64_t) cfg.num_heads[(size_t) s];
        const uint64_t qd = (uint64_t) cfg.query_head_dim[(size_t) s];
        const uint64_t vd = (uint64_t) cfg.value_head_dim[(size_t) s];
        const uint64_t left_s = (uint64_t) std::max(1, cfg.left_context_frames / std::max(1, (int) ds));
        const uint64_t k = (uint64_t) cfg.cnn_module_kernel[(size_t) s];
        uint64_t per_layer_floats = 0;
        if (cfg.arch == Arch::Zipformer) {
            const uint64_t na_dim = (3ull * d) / 4ull;
            const uint64_t conv_pad = k / 2ull;
            per_layer_floats = fitutil::sat_add(
                fitutil::sat_mul(left_s, fitutil::sat_add(fitutil::sat_mul(H, qd), fitutil::sat_add(na_dim, fitutil::sat_mul(2ull * H, vd)))),
                fitutil::sat_mul(2ull * conv_pad, d));
        } else {
            const uint64_t conv_pad = (k > 1) ? (k - 1ull) : 0ull;
            per_layer_floats = fitutil::sat_add(
                fitutil::sat_mul(left_s, fitutil::sat_add(fitutil::sat_mul(H, qd), fitutil::sat_mul(H, vd))),
                fitutil::sat_add(fitutil::sat_mul(H, vd),
                                 k > 0 ? fitutil::sat_add(fitutil::sat_mul(conv_pad, d), d) : 0ull));
        }
        const uint64_t stack_bytes = fitutil::sat_mul(fitutil::sat_mul(nl, per_layer_floats), sizeof(float) * 2ull);
        bytes = fitutil::sat_add(bytes, stack_bytes);
    }
    return bytes;
}

std::vector<float> zipformer_encode_offline(const TinyAsrModel & model,
                                            const float * fbank,
                                            int n_frames,
                                            int lang_id,
                                            int & out_frames,
                                            int chunk_size,
                                            const std::atomic<uint64_t> * cancel_gen,
                                            uint64_t start_gen) {
    out_frames = 0;
    if (!fbank || n_frames < 9) {
        return {};
    }
    if (cancel_gen && cancel_gen->load(std::memory_order_relaxed) != start_gen) return {};

    const auto & cfg = model.config();
    const bool cpu = ::parakeet::backend_is_cpu(model.backend());
    const int T_50 = (n_frames - 7) / 2;
    if (T_50 <= 0) return {};

    const int max_nodes = 16384 + cfg.total_layers() * 512;
    const size_t ctx_bytes = (size_t) max_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, false);
    ggml_context * ctx = ggml_init({ ctx_bytes, nullptr, true });
    if (!ctx) fail("graph context allocation failed");

    std::vector<float> result;
    try {
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
        std::vector<GraphHostInput> host_inputs;
        std::vector<GraphHostOutput> host_outputs;

        ggml_tensor * fb_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, cfg.n_mels, n_frames, 1, 1);
        ggml_set_input(fb_in);
        host_inputs.push_back({ fb_in, std::vector<float>(fbank, fbank + (size_t) n_frames * (size_t) cfg.n_mels) });

        ggml_tensor * x = zip_subsampling(ctx, model, fb_in, lang_id, nullptr, nullptr, &host_inputs);
        // x: [d0, T_50]

        const int left_chunks = (chunk_size > 0) ? std::max(1, cfg.left_context_frames / chunk_size) : -1;
        std::vector<ggml_tensor *> stack_outputs;
        stack_outputs.reserve((size_t) cfg.n_stacks);

        for (int s = 0; s < cfg.n_stacks; ++s) {
            const int d = cfg.encoder_dim[(size_t) s];
            const int ds = cfg.downsampling_factor[(size_t) s];
            const auto & st = model.zip_stacks()[(size_t) s];

            x = zip_convert_channels(ctx, x, d);
            ggml_tensor * stack_orig = x;

            if (ds > 1) {
                x = zip_simple_downsample(ctx, cpu, x, ds, st.ds_weights_host, &host_inputs);
            }
            const int T_s = (int) x->ne[1];
            const int chunk_s = (chunk_size > 0) ? (chunk_size / ds) : -1;

            // Positional encoding for this stack: [pos_dim, 2*T_s - 1]
            ggml_tensor * pos_emb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cfg.pos_dim, 2 * T_s - 1);
            ggml_set_input(pos_emb);
            host_inputs.push_back({ pos_emb, compute_compact_rel_pos(cfg.pos_dim, T_s, /*left=*/0) });

            ggml_tensor * attn_mask = nullptr;
            if (chunk_s > 0) {
                attn_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T_s, T_s);
                ggml_set_input(attn_mask);
                host_inputs.push_back({ attn_mask, make_zip_chunk_attn_mask(T_s, chunk_s, left_chunks) });
            }

            ZipLayerCacheTensors no_cache;
            for (const auto & ly : st.layers) {
                x = zip_layer(ctx, cpu, x, cfg, s, ly, pos_emb, attn_mask, chunk_s, {}, no_cache, nullptr, &host_inputs);
            }

            if (ds > 1) {
                x = zip_upsample_bypass(ctx, cpu, stack_orig, x, st.comb_scale, ds);
            }
            stack_outputs.push_back(x);
        }

        ggml_tensor * full = zip_full_dim_output(ctx, stack_outputs, cfg.encoder_dim);
        ggml_tensor * out = zip_simple_downsample(ctx, cpu, full, cfg.output_downsampling_factor,
                                                  model.zip_out_ds_weights(), &host_inputs);
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);

        if (cancel_gen && cancel_gen->load(std::memory_order_relaxed) != start_gen) {
            ggml_free(ctx);
            return {};
        }

        out_frames = (int) out->ne[1];
        host_outputs.push_back({ out, &result });

        ZipScheduler sched(model, (size_t) max_nodes);
        sched.run(gf, host_inputs, host_outputs);
    } catch (...) {
        ggml_free(ctx);
        throw;
    }

    ggml_free(ctx);
    return result;
}

EncoderMemory zipformer_measure_encoder(const TinyAsrModel & model, int n_frames, int chunk_size) {
    const auto & cfg = model.config();
    const bool cpu = ::parakeet::backend_is_cpu(model.backend());
    const int T_50 = (n_frames - 7) / 2;
    if (T_50 <= 0) return {};

    const int max_nodes = 16384 + cfg.total_layers() * 512;
    const size_t ctx_bytes = (size_t) max_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, false);
    ggml_context * ctx = ggml_init({ ctx_bytes, nullptr, true });
    if (!ctx) fail("graph context allocation failed");

    EncoderMemory mem;
    try {
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);

        ggml_tensor * fb_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, cfg.n_mels, n_frames, 1, 1);
        ggml_set_input(fb_in);

        // Shape-only measurement (`host_inputs = nullptr`): creates identical graph nodes
        // without materializing gigabytes of temporary chunk-scale vectors on host.
        ggml_tensor * x = zip_subsampling(ctx, model, fb_in, 0, nullptr, nullptr, nullptr);

        std::vector<ggml_tensor *> stack_outputs;
        stack_outputs.reserve((size_t) cfg.n_stacks);

        for (int s = 0; s < cfg.n_stacks; ++s) {
            const int d = cfg.encoder_dim[(size_t) s];
            const int ds = cfg.downsampling_factor[(size_t) s];
            const auto & st = model.zip_stacks()[(size_t) s];

            x = zip_convert_channels(ctx, x, d);
            ggml_tensor * stack_orig = x;
            if (ds > 1) {
                x = zip_simple_downsample(ctx, cpu, x, ds, st.ds_weights_host, nullptr);
            }
            const int T_s = (int) x->ne[1];
            const int chunk_s = (chunk_size > 0) ? (chunk_size / ds) : -1;

            ggml_tensor * pos_emb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cfg.pos_dim, 2 * T_s - 1);
            ggml_set_input(pos_emb);
            ggml_tensor * attn_mask = nullptr;
            if (chunk_s > 0) {
                attn_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T_s, T_s);
                ggml_set_input(attn_mask);
            }
            ZipLayerCacheTensors no_cache;
            for (const auto & ly : st.layers) {
                x = zip_layer(ctx, cpu, x, cfg, s, ly, pos_emb, attn_mask, chunk_s, {}, no_cache, nullptr, nullptr);
            }
            if (ds > 1) {
                x = zip_upsample_bypass(ctx, cpu, stack_orig, x, st.comb_scale, ds);
            }
            stack_outputs.push_back(x);
        }

        ggml_tensor * full = zip_full_dim_output(ctx, stack_outputs, cfg.encoder_dim);
        ggml_tensor * out = zip_simple_downsample(ctx, cpu, full, cfg.output_downsampling_factor,
                                                  model.zip_out_ds_weights(), nullptr);
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);

        ZipScheduler sched(model, (size_t) max_nodes);
        mem = sched.measure(gf, ctx);
    } catch (...) {
        ggml_free(ctx);
        throw;
    }

    ggml_free(ctx);
    return mem;
}

namespace {

// Shared Zipformer streaming graph builder used by both `zipformer_encode_chunk`
// and `zipformer_measure_streaming_encoder` (when `state == nullptr`, builds exact
// peak streaming graph shape with zero host-vector materialization).
ggml_tensor * build_zipformer_streaming_graph(ggml_context * ctx,
                                              ggml_cgraph * gf,
                                              const TinyAsrModel & model,
                                              const float * fbank_chunk,
                                              int chunk_fbank_frames,
                                              int valid_50hz_frames,
                                              int lang_id,
                                              const EncoderStreamState * state,
                                              std::vector<float> * next_cn_cache,
                                              std::vector<ZipformerLayerCache> * next_caches,
                                              std::vector<GraphHostInput> * host_inputs,
                                              std::vector<GraphHostOutput> * host_outputs) {
    const auto & cfg = model.config();
    const bool cpu = ::parakeet::backend_is_cpu(model.backend());

    ggml_tensor * fb_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, cfg.n_mels, chunk_fbank_frames, 1, 1);
    ggml_set_input(fb_in);
    if (host_inputs && fbank_chunk) {
        host_inputs->push_back({ fb_in, std::vector<float>(fbank_chunk, fbank_chunk + (size_t) chunk_fbank_frames * (size_t) cfg.n_mels) });
    }

    ggml_tensor * cn_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 19, 3, 128, 1);
    ggml_set_input(cn_in);
    if (host_inputs && state) {
        host_inputs->push_back({ cn_in, state->convnext_cache });
    }

    ggml_tensor * cn_out = nullptr;
    ggml_tensor * x = zip_subsampling(ctx, model, fb_in, lang_id, cn_in, &cn_out, host_inputs);
    ggml_set_output(cn_out);
    ggml_build_forward_expand(gf, cn_out);
    if (host_outputs && next_cn_cache) {
        host_outputs->push_back({ cn_out, next_cn_cache });
    }

    std::vector<ggml_tensor *> stack_outputs;
    stack_outputs.reserve((size_t) cfg.n_stacks);
    int layer_idx = 0;

    for (int s = 0; s < cfg.n_stacks; ++s) {
        const int d = cfg.encoder_dim[(size_t) s];
        const int ds = cfg.downsampling_factor[(size_t) s];
        const int nl = cfg.num_encoder_layers[(size_t) s];
        const int H = cfg.num_heads[(size_t) s];
        const int qd = cfg.query_head_dim[(size_t) s];
        const int vd = cfg.value_head_dim[(size_t) s];
        const int kernel = cfg.cnn_module_kernel[(size_t) s];
        const int left_s = cfg.left_context_frames / ds;
        const int na_dim = (3 * d) / 4;
        const int conv_pad = kernel / 2;
        const auto & st = model.zip_stacks()[(size_t) s];

        x = zip_convert_channels(ctx, x, d);
        ggml_tensor * stack_orig = x;
        if (ds > 1) {
            x = zip_simple_downsample(ctx, cpu, x, ds, st.ds_weights_host, host_inputs);
        }
        const int T_s = (int) x->ne[1];
        const int k_len = left_s + T_s;

        ggml_tensor * pos_emb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cfg.pos_dim, 2 * T_s + left_s - 1);
        ggml_set_input(pos_emb);
        if (host_inputs) {
            host_inputs->push_back({ pos_emb, compute_compact_rel_pos(cfg.pos_dim, T_s, left_s) });
        }

        const int valid_left = state ? std::min(state->processed_50hz_frames / ds, left_s) : left_s;
        const int valid_cur = std::min(T_s, (valid_50hz_frames + ds - 1) / ds);
        ggml_tensor * attn_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k_len, T_s);
        ggml_set_input(attn_mask);
        if (host_inputs) {
            std::vector<float> kmask((size_t) k_len * (size_t) T_s, 0.0f);
            for (int t = 0; t < T_s; ++t) {
                float * row = kmask.data() + (size_t) t * (size_t) k_len;
                for (int i = 0; i < left_s - valid_left; ++i) row[i] = -1000.0f;
                for (int i = valid_cur; i < T_s; ++i) row[left_s + i] = -1000.0f;
            }
            host_inputs->push_back({ attn_mask, std::move(kmask) });
        }

        ggml_tensor * valid_mask_tc = nullptr;
        if (!state || valid_cur < T_s) {
            valid_mask_tc = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T_s, 1);
            ggml_set_input(valid_mask_tc);
            if (host_inputs) {
                std::vector<float> cm((size_t) T_s, 1.0f);
                for (int i = valid_cur; i < T_s; ++i) cm[(size_t) i] = 0.0f;
                host_inputs->push_back({ valid_mask_tc, std::move(cm) });
            }
        }

        for (int l = 0; l < nl; ++l) {
            const auto & ly = st.layers[(size_t) l];
            const int li = layer_idx++;

            ZipLayerCacheTensors in, out;
            auto cache_in = [&](int64_t ne0, int64_t ne1, std::vector<float> ZipformerLayerCache::* data) {
                ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
                ggml_set_input(t);
                if (host_inputs && state) host_inputs->push_back({ t, state->zip_layers[(size_t) li].*data });
                return t;
            };
            in.key         = cache_in(H * qd, left_s, &ZipformerLayerCache::key);
            in.nonlin_attn = cache_in(na_dim, left_s, &ZipformerLayerCache::nonlin_attn);
            in.val1        = cache_in(H * vd, left_s, &ZipformerLayerCache::val1);
            in.val2        = cache_in(H * vd, left_s, &ZipformerLayerCache::val2);
            in.conv1       = cache_in(conv_pad, d, &ZipformerLayerCache::conv1);
            in.conv2       = cache_in(conv_pad, d, &ZipformerLayerCache::conv2);

            x = zip_layer(ctx, cpu, x, cfg, s, ly, pos_emb, attn_mask, -1, in, out, valid_mask_tc, host_inputs);

            auto reg_out = [&](ggml_tensor * t, std::vector<float> * dst) {
                ggml_set_output(t);
                ggml_build_forward_expand(gf, t);
                if (host_outputs && dst) host_outputs->push_back({ t, dst });
            };
            ZipformerLayerCache * lc_out = next_caches ? &(*next_caches)[(size_t) li] : nullptr;
            reg_out(out.key, lc_out ? &lc_out->key : nullptr);
            reg_out(out.nonlin_attn, lc_out ? &lc_out->nonlin_attn : nullptr);
            reg_out(out.val1, lc_out ? &lc_out->val1 : nullptr);
            reg_out(out.val2, lc_out ? &lc_out->val2 : nullptr);
            reg_out(out.conv1, lc_out ? &lc_out->conv1 : nullptr);
            reg_out(out.conv2, lc_out ? &lc_out->conv2 : nullptr);
        }

        if (ds > 1) {
            x = zip_upsample_bypass(ctx, cpu, stack_orig, x, st.comb_scale, ds);
        }
        stack_outputs.push_back(x);
    }

    ggml_tensor * full = zip_full_dim_output(ctx, stack_outputs, cfg.encoder_dim);
    ggml_tensor * out = zip_simple_downsample(ctx, cpu, full, cfg.output_downsampling_factor,
                                              model.zip_out_ds_weights(), host_inputs);
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);
    return out;
}

} // namespace

EncoderMemory zipformer_measure_streaming_encoder(const TinyAsrModel & model) {
    const auto & cfg = model.config();
    const int chunk_fbank_frames = 2 * cfg.chunk_frames + 13;
    const int max_nodes = 16384 + cfg.total_layers() * 640;
    const size_t ctx_bytes = (size_t) max_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, false);
    ggml_context * ctx = ggml_init({ ctx_bytes, nullptr, true });
    if (!ctx) fail("graph context allocation failed");

    EncoderMemory mem;
    try {
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
        (void) build_zipformer_streaming_graph(
            ctx, gf, model, nullptr, chunk_fbank_frames, cfg.chunk_frames, 0,
            nullptr, nullptr, nullptr, nullptr, nullptr);
        ZipScheduler sched(model, (size_t) max_nodes);
        mem = sched.measure(gf, ctx);
    } catch (...) {
        ggml_free(ctx);
        throw;
    }

    ggml_free(ctx);
    return mem;
}

std::vector<float> zipformer_encode_chunk(const TinyAsrModel & model,
                                          const float * fbank_chunk,
                                          int chunk_fbank_frames,
                                          int valid_50hz_frames,
                                          int lang_id,
                                          EncoderStreamState & state,
                                          int & out_frames) {
    out_frames = 0;
    const auto & cfg = model.config();
    if (!fbank_chunk || chunk_fbank_frames < 15 || valid_50hz_frames <= 0) {
        return {};
    }
    // Streaming subsampling produces T_50 = (chunk_fbank_frames - 7) / 2 - 3 frames.
    const int T_50 = (chunk_fbank_frames - 7) / 2 - 3;
    if (T_50 <= 0) return {};
    const int lcm_ds = cfg.lcm_downsampling_factor();
    if (T_50 % lcm_ds != 0) {
        fail("zipformer streaming chunk 50 Hz length must be a multiple of downsampling factors");
    }

    const int max_nodes = 16384 + cfg.total_layers() * 640;
    const size_t ctx_bytes = (size_t) max_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, false);
    ggml_context * ctx = ggml_init({ ctx_bytes, nullptr, true });
    if (!ctx) fail("graph context allocation failed");

    std::vector<float> result;
    const int n_layers_total = cfg.total_layers();
    std::vector<float> next_cn_cache;
    std::vector<ZipformerLayerCache> next_caches((size_t) n_layers_total);

    try {
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
        std::vector<GraphHostInput> host_inputs;
        std::vector<GraphHostOutput> host_outputs;

        ggml_tensor * out = build_zipformer_streaming_graph(
            ctx, gf, model, fbank_chunk, chunk_fbank_frames, valid_50hz_frames, lang_id,
            &state, &next_cn_cache, &next_caches, &host_inputs, &host_outputs);
        host_outputs.push_back({ out, &result });

        ggml_backend_sched_t sched = state.ensure_scheduler(model, (size_t) max_nodes);
        ggml_backend_t cpu_threads = model.cpu_backend() ? model.cpu_backend() : model.backend();
        ZipScheduler::run_with_sched(sched, cpu_threads, model.n_threads(), gf, host_inputs, host_outputs);
    } catch (...) {
        ggml_free(ctx);
        throw;
    }

    ggml_free(ctx);

    state.convnext_cache = std::move(next_cn_cache);
    state.zip_layers = std::move(next_caches);
    state.processed_50hz_frames += valid_50hz_frames;

    const int valid_out = (std::min(valid_50hz_frames, T_50) + cfg.output_downsampling_factor - 1) / cfg.output_downsampling_factor;
    out_frames = valid_out;
    result.resize((size_t) valid_out * (size_t) cfg.encoder_out_dim);
    return result;
}

} // namespace parakeet::tinyasr::detail
