#include "gated_delta_net_deferred.cuh"
#include "gated-delta-net-mma.cuh"

#include <algorithm>
#include <cstdint>

#ifdef GGML_USE_MUSA
// the MUSA compiler crashes on these kernels, so the ops are not supported there (see ggml_backend_cuda_device_supports_op)
void ggml_cuda_op_gated_delta_net_deferred(ggml_backend_cuda_context & ctx, ggml_tensor * dst, float * base_out) {
    GGML_UNUSED_VARS(ctx, dst, base_out);
    GGML_ABORT("GGML_OP_GATED_DELTA_NET_DEFERRED is not supported on MUSA");
}

const ggml_tensor * ggml_cuda_gdn_deferred_bf16_input(const ggml_tensor * dst, int device) {
    GGML_UNUSED_VARS(dst, device);
    return nullptr;
}

size_t ggml_cuda_gdn_deferred_bf16_output_nbytes(const ggml_tensor * dst, int device) {
    GGML_UNUSED_VARS(dst, device);
    return 0;
}

void ggml_cuda_op_gdn_conv_deferred(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, dst);
    GGML_ABORT("GGML_OP_GDN_CONV_DEFERRED is not supported on MUSA");
}
#else
static __device__ __forceinline__ float gdn_activate_gate(const float g, const float dt, const float a) {
    const float x = g + dt;
    return ((x > 20.0f) ? x : logf(1.0f + expf(x))) * a;
}

static __device__ __forceinline__ float gdn_activate_beta(const float beta) {
    return 1.0f / (1.0f + expf(-beta));
}

static constexpr int GDN_DEFERRED_WARPS    = 4; // of a block
static constexpr int GDN_DEFERRED_COLS_MAX = 8;

// The state columns of a warp. Their sums wait for the same shuffles, and four blocks of 32 columns fit into the registers.
static constexpr __host__ __device__ int gdn_deferred_cols(const int S_v) {
    return S_v / GDN_DEFERRED_WARPS < GDN_DEFERRED_COLS_MAX ? S_v / GDN_DEFERRED_WARPS : GDN_DEFERRED_COLS_MAX;
}

// Returns warp_reduce_sum(x[lane / (warp_size / n)]), and overwrites x. The lanes add the same pairs in the same order, but a
// lane passes the half of the sums that it does not own to its partner: 9 shuffles for 8 sums of 32 lanes in place of 40.
template <int warp_size, int n>
static __device__ __forceinline__ float gdn_reduce_scatter(float (&x)[n], const int lane) {
    static_assert(n <= warp_size && warp_size % n == 0, "each sum needs the same number of lanes");
    int offset = warp_size / 2;
#pragma unroll
    for (int m = n / 2; m > 0; m >>= 1) {
        const bool upper = (lane & offset) != 0;
#pragma unroll
        for (int c = 0; c < m; c++) {
            const float own   = upper ? x[c + m] : x[c];
            const float other = upper ? x[c] : x[c + m];
            x[c] = own + ggml_cuda_shfl_xor(other, offset, warp_size);
        }
        offset >>= 1;
    }
#pragma unroll
    for (int o = warp_size / n / 2; o > 0; o >>= 1) {
        x[0] += ggml_cuda_shfl_xor(x[0], o, warp_size);
    }
    return x[0];
}

// The inverse of the scatter: each lane gets the value of lane c * (warp_size / n) as x[c].
template <int warp_size, int n>
static __device__ __forceinline__ void gdn_all_gather(float (&x)[n], const float own, const int lane) {
    x[0] = own;
    int offset = warp_size / n;
#pragma unroll
    for (int m = 1; m < n; m <<= 1) {
        const bool upper = (lane & offset) != 0;
#pragma unroll
        for (int c = 0; c < m; c++) {
            const float mine  = x[c];
            const float other = ggml_cuda_shfl_xor(mine, offset, warp_size);
            x[c]     = upper ? other : mine;
            x[c + m] = upper ? mine : other;
        }
        offset <<= 1;
    }
}

// gated delta net with a deferred state commit, see ggml_gated_delta_net_deferred. a warp holds gdn_deferred_cols(S_v) state
// columns, with the same arithmetic as gated_delta_net_cuda: replay the pending recorded rows into the base, then run the
// block, writing the new base when the block reaches it and recording the last n_record rows.
// the base may be written in place: each warp reads its columns before writing them and no other warp touches them.
// without replay the state already has the pending rows; a block of no tokens only stores the replayed base.
// an appended block is recorded behind the pending rows and keeps the base, so the first launch computes all of it.
// TREE: a token that does not continue the token before it starts from the replayed base and its path again.
// q, k and v are stored in type T.
template <int S_v, bool KDA, bool TREE, typename T>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * GDN_DEFERRED_WARPS, 2)
gated_delta_net_deferred_cuda(
        const T * q, const T * k, const T * v, const float * g, const float * beta,
        const float * state, float * rec, const int32_t * rec_idx, const float * dt, const float * a,
        const ggml_cuda_f32_values attn_out, float * base_out,
        int64_t H, int64_t H_k, int n_tokens_x, gdn_rec_idx_layout layout, gdn_part launch_part, int64_t s_attn,
        int64_t sq1, int64_t sq2, int64_t sq3,
        int64_t sk1, int64_t sk2, int64_t sk3,
        int64_t sv1, int64_t sv2, int64_t sv3,
        int64_t sg1, int64_t sg2, int64_t sg3,
        int64_t sb1, int64_t sb2, int64_t sb3,
        int64_t ss1, int64_t ss2, int64_t ss3,
        int64_t s_rec, int64_t rec_v, int64_t rec_g, int64_t rec_b,
        const uint3 hk_magic, float scale) {
    constexpr int  COLS = gdn_deferred_cols(S_v);
    const uint32_t h    = blockIdx.x;
    const uint32_t seq  = blockIdx.y;
    const int      lane = threadIdx.x;
    const int      col0 = (blockIdx.z * blockDim.y + threadIdx.y) * COLS;

    constexpr int G         = KDA ? S_v : 1;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    static_assert(S_v % (GDN_DEFERRED_WARPS * COLS) == 0, "S_v must be a multiple of the columns of a block");
    constexpr int rows_per_lane = S_v / warp_size;
    constexpr int lanes_per_col = warp_size / COLS;

    const uint32_t hk = fastmodulo(h, hk_magic);

    // before the first read: the previous kernels may write the base state
    ggml_cuda_pdl_sync();

    const int32_t * idx    = rec_idx + layout.size * seq;
    const bool      append = gdn_appends(idx, layout);
    const gdn_part  part   = append ? gdn_part::all : launch_part;
    if (append && launch_part == gdn_part::tail) {
        return;
    }

    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous
    float s_shard[COLS][rows_per_lane];
    const float * s_in = state + seq * ss3 + h * ss2 + col0 * ss1;
#pragma unroll
    for (int c = 0; c < COLS; c++) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            s_shard[c][r] = s_in[c * ss1 + r * warp_size + lane];
        }
    }

    const bool       replay   = part != gdn_part::tail;
    const int        pending  = replay ? max(0, min(idx[0], layout.K)) : 0;
    const gdn_tokens tokens   = gdn_tokens_of_seq(idx, layout, n_tokens_x, part);
    const int        n_tokens = tokens.n;
    const int        n_record = part == gdn_part::all || part == gdn_part::tail ? layout.K : 0;
    const bool       is_tree  = TREE && gdn_is_tree(layout, gdn_tokens_of_seq(idx, layout, n_tokens_x, gdn_part::all).n);

    const float * rec_in    = rec + (int64_t) idx[1] * s_rec;
    float *       rec_out   = rec + (int64_t) idx[2] * s_rec;
    const int     first_row = append ? gdn_append_row(idx, layout, pending) : 0;

    float * base = base_out + (seq * H + h) * S_v * S_v + col0 * S_v;

    auto store_base = [&]() {
#pragma unroll
        for (int c = 0; c < COLS; c++) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                base[c * S_v + r * warp_size + lane] = s_shard[c][r];
            }
        }
    };
    if (append && base != s_in) {
        store_base();
    }

    // one recurrence step, the same arithmetic as gated_delta_net_cuda
    auto step = [&](const float * k_reg, const float * v_cols, const float * g_ptr, float g_val, float beta_val) {
        float g_exp[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            g_exp[r] = KDA ? expf(g_ptr[r * warp_size + lane]) : r == 0 ? expf(g_val) : g_exp[0];
        }
        float kv[COLS];
#pragma unroll
        for (int c = 0; c < COLS; c++) {
            kv[c] = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv[c] += KDA ? g_exp[r] * s_shard[c][r] * k_reg[r] : s_shard[c][r] * k_reg[r];
            }
        }
        gdn_all_gather<warp_size>(kv, gdn_reduce_scatter<warp_size>(kv, lane), lane);
#pragma unroll
        for (int c = 0; c < COLS; c++) {
            const float delta = (v_cols[c] - (KDA ? kv[c] : g_exp[0] * kv[c])) * beta_val;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[c][r] = g_exp[r] * s_shard[c][r] + k_reg[r] * delta;
            }
        }
    };

    float k_reg[rows_per_lane];
    float q_reg[rows_per_lane];
    float v_reg[COLS];

    for (int i = 0; i < pending; i++) {
        const int     p   = gdn_replayed_row(idx, layout, i);
        const float * k_p = rec_in + (p * H_k + hk) * S_v;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            k_reg[r] = k_p[r * warp_size + lane];
        }
        const float * g_p = rec_in + rec_g + (p * H + h) * G;
        const float * v_p = rec_in + rec_v + (p * H + h) * S_v + col0;
#pragma unroll
        for (int c = 0; c < COLS; c++) {
            v_reg[c] = v_p[c];
        }
        step(k_reg, v_reg, g_p, g_p[0], rec_in[rec_b + p * H + h]);
    }

    const int t_base = n_tokens - min(n_tokens, n_record);

    ggml_cuda_f32_values attn = attn_out + (seq * s_attn + (tokens.first * H + h) * S_v);

    const float dt_h = dt ? dt[h] : 0.0f;
    const float a_h  = a  ? a[h]  : 0.0f;

    if (t_base == 0 && !append) {
        store_base();
    }

    // raw gates (dt, a set): g = softplus(g + dt) * a, beta = sigmoid(beta)
    auto gate_of = [&](const float * g_t) { return dt ? gdn_activate_gate(g_t[0], dt_h, a_h) : g_t[0]; };
    auto beta_of = [&](const int64_t t_x) {
        const float beta_val = beta[seq * sb3 + t_x * sb2 + h * sb1];
        return dt ? gdn_activate_beta(beta_val) : beta_val;
    };

    const auto copy_state = [](float (&dst)[COLS][rows_per_lane], const float (&src)[COLS][rows_per_lane]) {
#pragma unroll
        for (int c = 0; c < COLS; c++) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                dst[c][r] = src[c][r];
            }
        }
    };
    float s_root[COLS][rows_per_lane];
    if (is_tree) {
        copy_state(s_root, s_shard);
    }

    // a parent comes before its children, so the set bits of a path are in its order
    auto restart_from = [&](const int parent) {
        uint64_t path = 0;
        for (int u = parent; u >= 0; u = gdn_tree_parent(idx, layout, u)) {
            path |= uint64_t(1) << u;
        }
        copy_state(s_shard, s_root);
        for (; path != 0; path &= path - 1) {
            const int64_t t_x = tokens.first + __ffsll((long long) path) - 1;
            const T *     k_t = k + seq * sk3 + t_x * sk2 + hk * sk1;
            const float * g_t = g + seq * sg3 + t_x * sg2 + h * sg1;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r] = ggml_cuda_cast<float>(k_t[r * warp_size + lane]);
            }
#pragma unroll
            for (int c = 0; c < COLS; c++) {
                v_reg[c] = ggml_cuda_cast<float>(v[seq * sv3 + t_x * sv2 + h * sv1 + col0 + c]);
            }
            step(k_reg, v_reg, g_t, gate_of(g_t), beta_of(t_x));
        }
    };

    for (int t = 0; t < n_tokens; t++) {
        if (t > 0 && t == t_base) {
            store_base();
        }
        if (is_tree && t > 0 && gdn_tree_parent(idx, layout, t) != t - 1) {
            restart_from(gdn_tree_parent(idx, layout, t));
        }

        const int64_t t_x = tokens.first + t;
        const T *     q_t = q + seq * sq3 + t_x * sq2 + hk * sq1;
        const T *     k_t = k + seq * sk3 + t_x * sk2 + hk * sk1;
        const T *     v_t = v + seq * sv3 + t_x * sv2 + h * sv1;
        const float * g_t = g + seq * sg3 + t_x * sg2 + h * sg1;

        // all loads before the first conversion, which waits for its load
        T k_stored[rows_per_lane];
        T q_stored[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            k_stored[r] = k_t[r * warp_size + lane];
            q_stored[r] = q_t[r * warp_size + lane];
        }
        T v_stored[COLS];
#pragma unroll
        for (int c = 0; c < COLS; c++) {
            v_stored[c] = v_t[col0 + c];
        }
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            k_reg[r] = ggml_cuda_cast<float>(k_stored[r]);
            q_reg[r] = ggml_cuda_cast<float>(q_stored[r]);
        }
#pragma unroll
        for (int c = 0; c < COLS; c++) {
            v_reg[c] = ggml_cuda_cast<float>(v_stored[c]);
        }

        const float g_val    = gate_of(g_t);
        const float beta_val = beta_of(t_x);

        if (t >= t_base) {
            const int rr = first_row + t - t_base;
            if (h < H_k && col0 == 0) {
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    rec_out[(rr * H_k + h) * S_v + r * warp_size + lane] = k_reg[r];
                }
            }
#pragma unroll
            for (int c = 0; c < COLS; c++) {
                if (lane == c) {
                    rec_out[rec_v + (rr * H + h) * S_v + col0 + c] = v_reg[c];
                }
            }
            if (col0 == 0) {
                if constexpr (KDA) {
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        rec_out[rec_g + (rr * H + h) * G + r * warp_size + lane] = g_t[r * warp_size + lane];
                    }
                } else if (lane == 0) {
                    rec_out[rec_g + rr * H + h] = g_val;
                }
                if (lane == 0) {
                    rec_out[rec_b + rr * H + h] = beta_val;
                }
            }
        }

        step(k_reg, v_reg, g_t, g_val, beta_val);

        float attn_cols[COLS];
#pragma unroll
        for (int c = 0; c < COLS; c++) {
            attn_cols[c] = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                attn_cols[c] += s_shard[c][r] * q_reg[r];
            }
        }
        const float attn_col = gdn_reduce_scatter<warp_size>(attn_cols, lane);
        if (lane % lanes_per_col == 0) {
            attn.store(col0 + lane / lanes_per_col, attn_col * scale);
        }
        attn = attn + S_v * H;
    }
    if (n_tokens > 0 && t_base == n_tokens) {
        store_base();
    }
}

template <bool KDA, typename T>
static void launch_gated_delta_net_deferred(int64_t S_v, dim3 grid, dim3 block, cudaStream_t stream,
        const void * q, const void * k, const void * v, const float * g, const float * beta,
        const float * state, float * rec, const int32_t * rec_idx, const float * dt, const float * a,
        ggml_cuda_f32_values attn_out, float * base_out,
        int64_t H, int64_t H_k, int n_tokens, gdn_rec_idx_layout layout, gdn_part part, int64_t s_attn,
        int64_t sq1, int64_t sq2, int64_t sq3, int64_t sk1, int64_t sk2, int64_t sk3,
        int64_t sv1, int64_t sv2, int64_t sv3, int64_t sg1, int64_t sg2, int64_t sg3,
        int64_t sb1, int64_t sb2, int64_t sb3, int64_t ss1, int64_t ss2, int64_t ss3,
        int64_t s_rec, int64_t rec_v, int64_t rec_g, int64_t rec_b, uint3 hk_magic, float scale) {
    const ggml_cuda_kernel_launch_params params = ggml_cuda_kernel_launch_params(grid, block, 0, stream);
#define GDN_DEFERRED_LAUNCH(SV)                                                                                          \
    ggml_cuda_kernel_launch(layout.tree ? gated_delta_net_deferred_cuda<SV, KDA, true, T> :                              \
        gated_delta_net_deferred_cuda<SV, KDA, false, T>, params, (const T *) q, (const T *) k,                          \
        (const T *) v, g, beta, state, rec, rec_idx, dt, a,                                                              \
        attn_out, base_out, H, H_k, n_tokens, layout, part, s_attn,                                                      \
        sq1, sq2, sq3, sk1, sk2, sk3, sv1, sv2, sv3, sg1, sg2, sg3,                                                      \
        sb1, sb2, sb3, ss1, ss2, ss3, s_rec, rec_v, rec_g, rec_b, hk_magic, scale)
    switch (S_v) {
        case 16:  GDN_DEFERRED_LAUNCH(16);  break;
        case 32:  GDN_DEFERRED_LAUNCH(32);  break;
        case 64:  GDN_DEFERRED_LAUNCH(64);  break;
        case 128: GDN_DEFERRED_LAUNCH(128); break;
        default:  GGML_ABORT("fatal error");
    }
#undef GDN_DEFERRED_LAUNCH
}

// records k, v and the activated gates of a block, one block of threads per head and token
template <typename T>
static __global__ void gdn_record_cuda(
        const T * k, const T * v, const float * g, const float * beta, const float * dt, const float * a, float * rec, const int32_t * rec_idx, int n_idx,
        int64_t H, int64_t H_k, int64_t sk1, int64_t sk2, int64_t sk3, int64_t sv1, int64_t sv2, int64_t sv3,
        int64_t sg1, int64_t sg2, int64_t sg3, int64_t sb1, int64_t sb2, int64_t sb3, int64_t s_rec, int64_t rec_v, int64_t rec_g, int64_t rec_b) {
    const int64_t h   = blockIdx.x;
    const int64_t t   = blockIdx.y;
    const int64_t seq = blockIdx.z;
    const int64_t S_v = blockDim.x;
    const int64_t i   = threadIdx.x;

    float * out = rec + rec_idx[n_idx * seq + 2] * s_rec;
    if (h < H_k) {
        out[(t * H_k + h) * S_v + i] = ggml_cuda_cast<float>(k[seq * sk3 + t * sk2 + h * sk1 + i]);
    }
    out[rec_v + (t * H + h) * S_v + i] = ggml_cuda_cast<float>(v[seq * sv3 + t * sv2 + h * sv1 + i]);
    if (i == 0) {
        const float g_val    = g   [seq * sg3 + t * sg2 + h * sg1];
        const float beta_val = beta[seq * sb3 + t * sb2 + h * sb1];
        out[rec_g + t * H + h] = dt ? gdn_activate_gate(g_val, dt[h], a[h]) : g_val;
        out[rec_b + t * H + h] = dt ? gdn_activate_beta(beta_val) : beta_val;
    }
}

// the activated gates of n_tokens tokens as [H, n_tokens, n_seqs], for the tensor core kernel
static __global__ void gdn_gates_cuda(
        const float * g, const float * beta, const float * dt, const float * a, float * g_out, float * beta_out,
        int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sg1, int64_t sg2, int64_t sg3, int64_t sb1, int64_t sb2, int64_t sb3) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H * n_tokens * n_seqs) {
        return;
    }
    const int64_t h   = i % H;
    const int64_t t   = i / H % n_tokens;
    const int64_t seq = i / H / n_tokens;

    const float g_val    = g   [seq * sg3 + t * sg2 + h * sg1];
    const float beta_val = beta[seq * sb3 + t * sb2 + h * sb1];
    g_out[i]    = dt ? gdn_activate_gate(g_val, dt[h], a[h]) : g_val;
    beta_out[i] = dt ? gdn_activate_beta(beta_val) : beta_val;
}

static int64_t gdn_deferred_n_seqs(const ggml_tensor * dst) {
    return dst->src[5]->ne[3];
}

// the seqs of a ragged block: the first token and the end of the tokens before the recorded ones, as [n_seqs, 2]
static __global__ void gdn_head_ranges_cuda(const int32_t * rec_idx, int32_t * ranges, const gdn_rec_idx_layout layout, const int n_seqs) {
    const int seq = blockIdx.x * blockDim.x + threadIdx.x;
    if (seq < n_seqs) {
        const gdn_tokens head = gdn_tokens_of_seq(rec_idx + layout.size * seq, layout, 0, gdn_part::head);
        ranges[seq]          = head.first;
        ranges[n_seqs + seq] = head.first + head.n;
    }
}

static void gdn_deferred_find_head_ranges(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, int32_t * ranges) {
    const ggml_tensor * idx    = dst->src[7];
    const int           n_seqs = gdn_deferred_n_seqs(dst);

    constexpr int block_size = 256;
    gdn_head_ranges_cuda<<<(n_seqs + block_size - 1) / block_size, block_size, 0, ctx.stream()>>>(
        (const int32_t *) idx->data, ranges, gdn_rec_idx_layout_of(dst), n_seqs);
    CUDA_CHECK(cudaGetLastError());
}

// the tokens [first, first + n_tokens) of each seq as a plain gated delta net from the state in base to state_out
// ragged: n_tokens is the mean of the seqs, whose tokens the caller sets in seq_begin and seq_end
// qkv_bf16, out_bf16: q, k and v or the output are stored in BF16
static ggml_cuda_gdn_mma_args gdn_deferred_mma_args(
        const ggml_tensor * dst, const float * base, float * state_out, int64_t first, int64_t n_tokens, bool qkv_bf16, bool out_bf16) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * g = dst->src[3];

    const int64_t S_v = v->ne[0];
    const int64_t H   = v->ne[1];
    const size_t  fs  = sizeof(float);

    ggml_cuda_gdn_mma_args args = {};
    args.q         = ggml_cuda_f32_values_of(q, qkv_bf16) + first * (q->nb[2] / fs);
    args.k         = ggml_cuda_f32_values_of(k, qkv_bf16) + first * (k->nb[2] / fs);
    args.v         = ggml_cuda_f32_values_of(v, qkv_bf16) + first * (v->nb[2] / fs);
    args.state     = base;
    args.dst       = ggml_cuda_f32_values{ dst->data, out_bf16 } + first * S_v * H;
    args.state_out = state_out;
    args.H         = H;
    args.H_k       = q->ne[1];
    args.n_tokens  = n_tokens;
    args.n_seqs    = gdn_deferred_n_seqs(dst);
    args.rq3       = 1;
    args.sq1       = q->nb[1] / fs;
    args.sq2       = q->nb[2] / fs;
    args.sq3       = q->nb[3] / fs;
    args.sv1       = v->nb[1] / fs;
    args.sv2       = v->nb[2] / fs;
    args.sv3       = v->nb[3] / fs;
    args.sb1       = 1;
    args.sb2       = H;
    args.sb3       = H * n_tokens;
    args.sd3       = S_v * H * v->ne[2];
    args.scale     = 1.0f / sqrtf((float) S_v);
    args.eligible  = g->ne[0] == 1 && S_v == 128 && q->ne[0] == 128 && ggml_are_same_stride(q, k);
    return args;
}

// args: the tokens from first on
static void gdn_deferred_run_mma(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, ggml_cuda_gdn_mma_args args, int64_t first) {
    const ggml_tensor * g    = dst->src[3];
    const ggml_tensor * beta = dst->src[4];
    const ggml_tensor * dt   = dst->src[8];
    const ggml_tensor * a    = dst->src[9];

    // the gates of a ragged block cover all tokens of its sequence axis
    const int64_t n_tokens = args.seq_begin != nullptr ? dst->src[2]->ne[2] : args.n_tokens;
    const int64_t n_seqs   = args.seq_begin != nullptr ? 1 : args.n_seqs;
    const int64_t n        = args.H * n_tokens * n_seqs;
    const size_t  fs       = sizeof(float);

    ggml_cuda_pool_alloc<float> gates(ctx.pool(), 2 * n);
    args.g    = gates.get();
    args.beta = gates.get() + n;

    constexpr int block_size = 256;
    gdn_gates_cuda<<<(n + block_size - 1) / block_size, block_size, 0, ctx.stream()>>>(
        (const float *) g->data + first * (g->nb[2] / fs), (const float *) beta->data + first * (beta->nb[2] / fs),
        dt ? (const float *) dt->data : nullptr, a ? (const float *) a->data : nullptr,
        gates.get(), gates.get() + n, args.H, n_tokens, n_seqs,
        g->nb[1] / fs, g->nb[2] / fs, g->nb[3] / fs, beta->nb[1] / fs, beta->nb[2] / fs, beta->nb[3] / fs);

    const bool launched = ggml_cuda_gdn_mma_launch(ctx.device, args, ctx.stream());
    GGML_ASSERT(launched);
}

// the tokens of a seq before its last K ones, which are recorded. ragged: for a seq of the mean length
static int64_t gdn_deferred_n_head(const ggml_tensor * dst) {
    const int64_t n_tokens = dst->src[2]->ne[2] / (gdn_rec_idx_layout_of(dst).ragged ? gdn_deferred_n_seqs(dst) : 1);
    return n_tokens - std::min<int64_t>(n_tokens, ggml_get_op_params_i32(dst, 0));
}

static bool gdn_deferred_supports_bf16(const ggml_tensor * dst, int device, bool qkv_bf16, bool out_bf16) {
    return ggml_cuda_gdn_mma_supports_bf16(device, gdn_deferred_mma_args(dst, nullptr, nullptr, 0, gdn_deferred_n_head(dst), qkv_bf16, out_bf16));
}

const ggml_tensor * ggml_cuda_gdn_deferred_bf16_input(const ggml_tensor * dst, int device) {
    const ggml_tensor * qkv = dst->src[0]->view_src;
    if (qkv == nullptr || dst->src[1]->view_src != qkv || dst->src[2]->view_src != qkv) {
        return nullptr;
    }
    return gdn_deferred_supports_bf16(dst, device, /*qkv_bf16 =*/ true, /*out_bf16 =*/ false) ? qkv : nullptr;
}

size_t ggml_cuda_gdn_deferred_bf16_output_nbytes(const ggml_tensor * dst, int device) {
    return gdn_deferred_supports_bf16(dst, device, /*qkv_bf16 =*/ false, /*out_bf16 =*/ true) ? ggml_nelements(dst->src[2]) * sizeof(float) : 0;
}

void ggml_cuda_op_gated_delta_net_deferred(ggml_backend_cuda_context & ctx, ggml_tensor * dst, float * base_out) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];
    const ggml_tensor * rec   = dst->src[6];
    const ggml_tensor * idx   = dst->src[7];
    const ggml_tensor * dt    = dst->src[8];
    const ggml_tensor * a     = dst->src[9];

    const int64_t S_v      = v->ne[0];
    const int64_t H        = v->ne[1];
    const int64_t n_tokens = v->ne[2];
    const int64_t n_seqs   = gdn_deferred_n_seqs(dst);
    const int64_t H_k      = k->ne[1];
    const int64_t G        = g->ne[0];
    const int     K        = ggml_get_op_params_i32(dst, 0);

    const gdn_rec_idx_layout layout = gdn_rec_idx_layout_of(dst);
    const bool               ragged = layout.ragged;

    GGML_ASSERT(q->ne[1] == H_k);

    const bool kda  = G == S_v;
    const bool bf16 = ctx.bf16_results.read(q);

    const ggml_cuda_f32_values q_d = ggml_cuda_f32_values_of(q, bf16);
    const ggml_cuda_f32_values k_d = ggml_cuda_f32_values_of(k, bf16);
    const ggml_cuda_f32_values v_d = ggml_cuda_f32_values_of(v, bf16);

    const int64_t rec_v = (int64_t) K * S_v * H_k;
    const int64_t rec_g = rec_v + (int64_t) K * S_v * H;
    const int64_t rec_b = rec_g + (int64_t) K * G * H;

    const size_t nbytes_bf16 = ggml_cuda_gdn_deferred_bf16_output_nbytes(dst, ctx.device);
    const ggml_cuda_f32_values attn_out = { dst->data, nbytes_bf16 != 0 && ctx.bf16_results.write(dst, { 0, nbytes_bf16 }) };
    ctx.bf16_count += attn_out.bf16;
    if (base_out == nullptr) {
        base_out = (float *) dst->data + ggml_nelements(v);
    }

    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const dim3 grid(H, n_seqs, S_v / (GDN_DEFERRED_WARPS * gdn_deferred_cols(S_v)));
    const dim3 block(warp_size <= S_v ? warp_size : S_v, GDN_DEFERRED_WARPS, 1);

    const size_t fs = sizeof(float);

    GGML_ASSERT(!kda || !bf16);
    auto launch = kda  ? launch_gated_delta_net_deferred<true, float> :
                  bf16 ? launch_gated_delta_net_deferred<false, nv_bfloat16> :
                         launch_gated_delta_net_deferred<false, float>;

    // the strides of the sequence axis, which a ragged block does not have
    auto stride_seq = [&](const ggml_tensor * t) { return ragged ? 0 : (int64_t) (t->nb[3] / fs); };

    // the tail starts from the base that is already up to date, the other parts replay the pending rows on the state
    auto run = [&](gdn_part part) {
        const bool replay = part != gdn_part::tail;
        launch(S_v, grid, block, ctx.stream(),
            q_d.data, k_d.data, v_d.data, (const float *) g->data, (const float *) beta->data,
            replay ? (const float *) state->data : base_out, (float *) rec->data, (const int32_t *) idx->data,
            dt ? (const float *) dt->data : nullptr, a ? (const float *) a->data : nullptr,
            attn_out, base_out, H, H_k, n_tokens, layout, part, ragged ? 0 : S_v * H * n_tokens,
            q->nb[1] / fs, q->nb[2] / fs, stride_seq(q), k->nb[1] / fs, k->nb[2] / fs, stride_seq(k),
            v->nb[1] / fs, v->nb[2] / fs, stride_seq(v), g->nb[1] / fs, g->nb[2] / fs, stride_seq(g),
            beta->nb[1] / fs, beta->nb[2] / fs, stride_seq(beta),
            replay ? state->nb[1] / fs : S_v, replay ? state->nb[2] / fs : S_v * S_v, replay ? state->nb[3] / fs : S_v * S_v * H,
            rec->nb[1] / fs, rec_v, rec_g, rec_b, init_fastdiv_values(H_k), 1.0f / sqrtf((float) S_v));
    };

    auto record = [&](int64_t first, int64_t count) {
        const auto launch_record = [&](auto type) {
            using T = decltype(type);
            gdn_record_cuda<T><<<dim3(H, count, n_seqs), S_v, 0, ctx.stream()>>>(
                (const T *) (k_d + first * (k->nb[2] / fs)).data, (const T *) (v_d + first * (v->nb[2] / fs)).data,
                (const float *) g->data + first * (g->nb[2] / fs), (const float *) beta->data + first * (beta->nb[2] / fs),
                dt ? (const float *) dt->data : nullptr, a ? (const float *) a->data : nullptr, (float *) rec->data, (const int32_t *) idx->data, layout.size,
                H, H_k, k->nb[1] / fs, k->nb[2] / fs, k->nb[3] / fs, v->nb[1] / fs, v->nb[2] / fs, v->nb[3] / fs,
                g->nb[1] / fs, g->nb[2] / fs, g->nb[3] / fs, beta->nb[1] / fs, beta->nb[2] / fs, beta->nb[3] / fs,
                rec->nb[1] / fs, rec_v, rec_g, rec_b);
            CUDA_CHECK(cudaGetLastError());
        };
        if (bf16) {
            launch_record(nv_bfloat16{});
        } else {
            launch_record(float{});
        }
    };

    // only the last K tokens are recorded, the base is the state in front of them. Both parts run on tensor cores if they are long enough.
    const int64_t                n_head      = gdn_deferred_n_head(dst);
    const int64_t                n_tail      = n_tokens - n_head;
    ggml_cuda_gdn_mma_args       head        = gdn_deferred_mma_args(dst, base_out, base_out, 0, n_head, bf16, attn_out.bf16);
    const ggml_cuda_gdn_mma_args tail        = gdn_deferred_mma_args(dst, base_out, nullptr, n_head, n_tail, bf16, attn_out.bf16);
    const bool                   head_on_mma = ggml_cuda_gdn_mma_supported(ctx.device, head);
    const bool                   tail_on_mma = !ragged && !((layout.tree || layout.append) && n_tokens <= K) && ggml_cuda_gdn_mma_supported(ctx.device, tail);
    if (!head_on_mma && !tail_on_mma) {
        run(gdn_part::all);
        return;
    }
    run(head_on_mma ? gdn_part::none : gdn_part::head);
    if (head_on_mma) {
        ggml_cuda_pool_alloc<int32_t> ranges(ctx.pool());
        if (ragged) {
            head.seq_begin = ranges.alloc(2 * n_seqs);
            head.seq_end   = head.seq_begin + n_seqs;
            gdn_deferred_find_head_ranges(ctx, dst, ranges.get());
        }
        gdn_deferred_run_mma(ctx, dst, head, 0);
    }
    if (tail_on_mma) {
        record(n_head, n_tail);
        gdn_deferred_run_mma(ctx, dst, tail, n_head);
    } else {
        run(gdn_part::tail);
    }
}

// the seq of a ragged block that has the token t, or n_seqs
static __device__ __forceinline__ int gdn_find_seq(const int32_t * rec_idx, const gdn_rec_idx_layout & layout, const int n_seqs, const int t) {
    for (int is = 0; is < n_seqs; ++is) {
        const gdn_tokens tokens = gdn_tokens_of_seq(rec_idx + layout.size * is, layout, 0, gdn_part::all);
        if (t >= tokens.first && t < tokens.first + tokens.n) {
            return is;
        }
    }
    return n_seqs;
}

// causal depthwise conv (d_conv = 4) + SiLU with a deferred conv-state commit, see ggml_gdn_conv_deferred. one block per
// (head of head_dim channels, token, seq), one thread per channel; the leading n_norm heads are L2-normalized.
// ragged: the tokens of all seqs are in the token axis of the grid
static __global__ void gdn_conv_deferred_cuda(
        const float * x, const float * w, float * hist, const int32_t * rec_idx, float * dst,
        int C, int n_tokens_x, gdn_rec_idx_layout layout, int n_seqs, int n_norm, float eps,
        int64_t sx1, int64_t sx2, int64_t s1, int64_t s2, int64_t s_hist) {
    const int ih = blockIdx.x;
    const int is = layout.ragged ? gdn_find_seq(rec_idx, layout, n_seqs, blockIdx.y) : blockIdx.z;
    const int c  = ih * blockDim.x + threadIdx.x;
    if (is == n_seqs) {
        return;
    }

    const int32_t *  idx      = rec_idx + layout.size * is;
    const int        pending  = max(0, min(idx[0], layout.K));
    const gdn_tokens tokens   = gdn_tokens_of_seq(idx, layout, n_tokens_x, gdn_part::all);
    const int        n_tokens = tokens.n;
    const int        t        = blockIdx.y - tokens.first;
    const bool       is_tree  = gdn_is_tree(layout, n_tokens);

    const float * h_in  = hist + (int64_t) idx[1] * s_hist;
    float *       h_out = hist + (int64_t) idx[2] * s_hist;

    const float * xs = x + is * sx2 + tokens.first * sx1 + c;

    // the last four conv inputs up to token t on its path, in front of the block (e < 0) those of the window
    float ci[4];
    int   e = t;
#pragma unroll
    for (int j = 3; j >= 0; --j) {
        ci[j] = e < 0 ? h_in[(int64_t) gdn_window_column(idx, layout, pending, 3, 3 + e) * C + c] : xs[(int64_t) e * sx1];
        e     = is_tree && e >= 0 ? gdn_tree_parent(idx, layout, e) : e - 1;
    }

    const float * wc = w + 4 * c;

    float sumf = 0.0f;
    sumf += ci[0] * wc[0];
    sumf += ci[1] * wc[1];
    sumf += ci[2] * wc[2];
    sumf += ci[3] * wc[3];

    float y = sumf / (1.0f + expf(-sumf));

    if (ih < n_norm) {
        __shared__ float sh[32];
        const int lane = threadIdx.x % WARP_SIZE;
        const int warp = threadIdx.x / WARP_SIZE;
        const float sq = warp_reduce_sum(y * y);
        if (lane == 0) {
            sh[warp] = sq;
        }
        __syncthreads();
        float tot = 0.0f;
        for (int i = 0; i < (int) blockDim.x / WARP_SIZE; ++i) {
            tot += sh[i];
        }
        y *= 1.0f / sqrtf(tot + eps);
    }

    dst[blockIdx.y * s1 + is * s2 + c] = y;

    // keep the last R + 3 conv input columns, i.e. column i - (n_tokens - R) for i >= n_tokens - R
    // append: the window and the replayed rows stay, the inputs go behind them
    const bool append = gdn_appends(idx, layout);
    const int  i0     = append ? -gdn_append_row(idx, layout, pending) : n_tokens - min(n_tokens, layout.K);
    if (t + 3 >= i0) {
        h_out[(int64_t) (t + 3 - i0) * C + c] = ci[3];
    }
    if (t == 0 && !append) {
        for (int i = i0; i < 3; ++i) {
            h_out[(int64_t) (i - i0) * C + c] = ci[i];
        }
    }
}

void ggml_cuda_op_gdn_conv_deferred(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x    = dst->src[0];
    const ggml_tensor * w    = dst->src[1];
    const ggml_tensor * hist = dst->src[2];
    const ggml_tensor * idx  = dst->src[3];

    const int C        = x->ne[0];
    const int n_tokens = x->ne[1];
    const int n_seqs   = ggml_nrows(idx);
    const int n_norm   = ggml_get_op_params_i32(dst, 1);
    const int head_dim = ggml_get_op_params_i32(dst, 2);
    const float eps    = ggml_get_op_params_f32(dst, 3);

    GGML_ASSERT(w->ne[0] == 4 && C % head_dim == 0 && head_dim % WARP_SIZE == 0 && head_dim <= 1024);

    const size_t fs = sizeof(float);

    const gdn_rec_idx_layout layout = gdn_rec_idx_layout_of(dst);
    const bool               ragged = layout.ragged;
    const dim3               grid(C / head_dim, n_tokens, x->ne[2]);
    gdn_conv_deferred_cuda<<<grid, head_dim, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) w->data, (float *) hist->data, (const int32_t *) idx->data,
        (float *) dst->data, C, n_tokens, layout, n_seqs, n_norm, eps,
        x->nb[1] / fs, ragged ? 0 : x->nb[2] / fs, dst->nb[1] / fs, ragged ? 0 : dst->nb[2] / fs, hist->nb[1] / fs);
}
#endif // GGML_USE_MUSA
