#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "gated_delta_net_back.cuh"

#include <algorithm>
#include <type_traits>

#define CUDA_GDN_BACK_MAX_BLOCK_SIZE 1024u

struct ggml_cuda_gated_delta_net_back_kargs {
    uint32_t H;
    uint32_t n_tokens;
    uint32_t n_seqs;
    uint32_t K;
    uint32_t s_off;
    uint32_t sq1, sq2, sq3;
    uint32_t sv1, sv2, sv3;
    uint32_t sb1, sb2, sb3;
    uint32_t neq1, rq3;
    uint32_t off_dk, off_dv, off_dg, off_db, off_ds;
    uint32_t off_scratch;
    float   scale;

    uint32_t chunk_len, n_chunks; // tokens per chunk, number of chunks
    uint32_t stage_len;           // tokens of inputs the scan kernel stages in shared memory at a time
    uint32_t n_group;             // v heads summed into each q/k head's d_q/d_k
    uint32_t n_q;                 // d_q elements
};
static_assert(std::is_trivially_copyable_v<ggml_cuda_gated_delta_net_back_kargs>);

static __host__ __device__ constexpr inline
uint32_t gdn_min(const uint32_t a, const uint32_t b) {
    return a < b ? a : b;
}

static __host__ __device__ constexpr inline
uint32_t gdn_bit_floor(uint32_t x) {
    if (x == 0u)
        return 0u;
    uint32_t r = 1u;
    while (r <= (x >> 1u))
        r <<= 1u;
    return r;
}

static __host__ __device__ constexpr inline
uint32_t compute_lanes_per_col(const uint32_t S_v, const uint32_t warp_size) {
    uint32_t lanes_per_column =
        (S_v >= 128) ? 8u : gdn_min(S_v, warp_size);

    // gated_delta_net.comp relies on S_V % COLS_PER_WG == 0 and
    // S_V % LANES_PER_COLUMN == 0 to avoid bounds checks.
    while (lanes_per_column > 1u) {
        const bool valid_lanes = (warp_size % lanes_per_column) == 0 &&
                                    (S_v % lanes_per_column) == 0;
        const uint32_t cols_per_wg = valid_lanes ? warp_size / lanes_per_column : 0;
        if (valid_lanes && cols_per_wg > 0 && (S_v % cols_per_wg) == 0) {
            break;
        }
        lanes_per_column >>= 1u;
    }

    return lanes_per_column;
}

static __host__ __device__ constexpr inline uint32_t
gdn_back_threads_per_block(const uint32_t S_v, const uint32_t warp_size) {
    const uint32_t lanes_per_col =
        compute_lanes_per_col(S_v, warp_size);

    const uint32_t max_warps = gdn_min(
        gdn_min(32u, S_v * lanes_per_col / warp_size),
        CUDA_GDN_BACK_MAX_BLOCK_SIZE / warp_size);

    return max_warps != 0u
        ? gdn_bit_floor(max_warps) * warp_size
        : gdn_min(S_v, CUDA_GDN_BACK_MAX_BLOCK_SIZE);
}

template < const uint32_t lanes_per_col, typename T >
static __device__ inline T
warp_reduce_partial(T partial) {
    static_assert(lanes_per_col <= (uint32_t) ggml_cuda_get_physical_warp_size(),
                  "a column's lanes must fit within one warp");

    static_assert((lanes_per_col & (lanes_per_col - 1u)) == 0u,
                  "lanes_per_col must be a power of two");

    static_assert(!std::is_integral_v<T>,
                  "warp_reduce_sum ignores width for integral types on Ampere and newer");
    if constexpr (lanes_per_col == 1) {
        return partial;
    } else {
        return warp_reduce_sum<lanes_per_col>(partial);
    }
}

template < const uint32_t rows_active, const uint32_t warp_size >
static __device__ inline float
reduce_token_block(float v,
                   const uint32_t tid,
                   const uint32_t lane_id,
                   const uint32_t warp_id) {

    if constexpr (rows_active <= warp_size) {
        return warp_reduce_sum<rows_active>(v);
    } else {
        extern __shared__ float shared_warp_sums[];

        const float warp_sum = warp_reduce_sum<warp_size>(v);

        // the run spans rows_active / warp_size warps: combine via shared memory, relying on
        // the linear tid -> warp mapping. The leading barrier orders re-use of
        // shared_warp_sums against the previous call's readers.
        __syncthreads();
        if (lane_id == 0u) {
            shared_warp_sums[warp_id] = warp_sum;
        }
        __syncthreads();

        constexpr uint32_t warps_per_run = rows_active / warp_size;
        const uint32_t first = (tid / rows_active) * warps_per_run;
        float total = 0.0f;
#pragma unroll
        for (uint32_t k = 0u; k < warps_per_run; ++k) {
            total += shared_warp_sums[first + k];
        }
        return total;
    }
}


// One token's inputs in shared memory: rows k, q, v, d (and g for KDA) of S_v floats, plus the scalars.
struct gdn_back_tok {
    const float * k;
    const float * q;
    const float * v;
    const float * d;
    const float * g;
    float beta;
};

// Shared-memory staging of the per-token inputs for tokens [t0, t0 + nt): k, q, v, d rows of S_v
// floats, g and beta, for up to n_stage tokens, plus room for the chunk kernel's u_t and sd_t rows.
template <const bool KDA, const uint32_t S_v>
struct gdn_back_stage {
    float * k;
    float * q;
    float * v;
    float * d;
    float * g;
    float * beta;
    float * u;
    float * sd;

    __device__ gdn_back_stage(float * base, const uint32_t n_stage) {
        k    = base;
        q    = k + n_stage * S_v;
        v    = q + n_stage * S_v;
        d    = v + n_stage * S_v;
        g    = d + n_stage * S_v;
        beta = g + n_stage * (KDA ? S_v : 1u);
        u    = beta + n_stage;
        sd   = u + n_stage * S_v;
    }

    static constexpr __host__ __device__ uint32_t floats_per_token() {
        return 6u * S_v + (KDA ? S_v : 1u) + 1u;
    }

    template <const uint32_t block_size>
    __device__ void load(const float * GGML_CUDA_RESTRICT data_q,
                         const float * GGML_CUDA_RESTRICT data_k,
                         const float * GGML_CUDA_RESTRICT data_v,
                         const float * GGML_CUDA_RESTRICT data_g,
                         const float * GGML_CUDA_RESTRICT data_beta,
                         const float * GGML_CUDA_RESTRICT data_d,
                         const ggml_cuda_gated_delta_net_back_kargs & args,
                         const uint32_t iq1, const uint32_t iq3, const uint32_t iv1, const uint32_t iv3,
                         const uint32_t t0, const uint32_t nt, const bool need_q, const bool need_v, const bool need_d) {
        for (uint32_t idx = threadIdx.x; idx < nt * S_v; idx += block_size) {
            const uint32_t tl = idx / S_v;
            const uint32_t e  = idx % S_v;
            const uint32_t t  = t0 + tl;
            const uint32_t k_off  = iq3 * args.sq3 + t * args.sq2 + iq1 * args.sq1;
            const uint32_t gb_off = iv3 * args.sb3 + t * args.sb2 + iv1 * args.sb1;
            k[idx] = data_k[k_off + e];
            if (need_q) {
                q[idx] = data_q[k_off + e];
            }
            if (need_v) {
                v[idx] = data_v[iv3 * args.sv3 + t * args.sv2 + iv1 * args.sv1 + e];
            }
            if (need_d) {
                d[idx] = data_d[(iv3 * args.n_tokens * args.H + iv1) * S_v + t * S_v * args.H + e];
            }
            if constexpr (KDA) {
                g[idx] = data_g[gb_off * S_v + e];
            }
        }
        for (uint32_t tl = threadIdx.x; tl < nt; tl += block_size) {
            const uint32_t gb_off = iv3 * args.sb3 + (t0 + tl) * args.sb2 + iv1 * args.sb1;
            beta[tl] = data_beta[gb_off];
            if constexpr (!KDA) {
                g[tl] = data_g[gb_off];
            }
        }
    }

    __device__ gdn_back_tok tok(const uint32_t tl) const {
        return { k + tl * S_v, q + tl * S_v, v + tl * S_v, d + tl * S_v, g + tl * (KDA ? S_v : 1u), beta[tl] };
    }
};

// Phase A1 for one token: advance the lane's shard of state column j and return u_j.
template <const bool KDA, const uint32_t S_v, const uint32_t lanes_per_col, const uint32_t rows_per_lane>
static __device__ __forceinline__ float
gdn_back_fwd_step(float (&s_shard)[rows_per_lane], const gdn_back_tok & in, const uint32_t j, const uint32_t lane) {
    const float beta_val = in.beta;

    float k_reg[rows_per_lane];
#pragma unroll
    for (uint32_t r = 0; r < rows_per_lane; ++r) {
        const uint32_t i = r * lanes_per_col + lane;
        k_reg[r] = in.k[i];
    }

    float eq_reg[rows_per_lane];
    if constexpr (KDA) {
#pragma unroll
        for (uint32_t r = 0; r < rows_per_lane; ++r) {
            const uint32_t i = r * lanes_per_col + lane;
            eq_reg[r] = exp(in.g[i]);
        }
    } else {
        const float g_val = exp(in.g[0]);
#pragma unroll
        for (uint32_t r = 0; r < rows_per_lane; ++r) {
            eq_reg[r] = g_val;
        }
    }

    const float v_val = in.v[j];

    float kv_shard = 0.0;
#pragma unroll
    for (uint32_t r = 0; r < rows_per_lane; ++r) {
        kv_shard = fma(eq_reg[r], s_shard[r] * k_reg[r], kv_shard);
    }
    const float kv_j = warp_reduce_partial<lanes_per_col>(kv_shard);

    const float u_j     = v_val - kv_j;
    const float delta_j = u_j * beta_val;

#pragma unroll
    for (uint32_t r = 0; r < rows_per_lane; ++r) {
        s_shard[r] = fma(eq_reg[r], s_shard[r], k_reg[r] * delta_j);
    }
    return u_j;
}

// Phase A2 for one token: add the token's seeds (scale*q*d, plus the state-output gradient `seed`
// if given) to the lane's shard of adjoint column j, store it to a_out if given (A_t, read by the
// row pass), then propagate it to the previous token. Returns sd_j; w_j = beta*sd_j.
template <const bool KDA, const uint32_t S_v, const uint32_t lanes_per_col, const uint32_t rows_per_lane>
static __device__ __forceinline__ float
gdn_back_rev_step(float (&carry_shard)[rows_per_lane], float & w_out, float * a_out, const float * seed,
                  const gdn_back_tok & in, const float scale, const uint32_t j, const uint32_t lane) {
    const float beta_val = in.beta;

    float k_reg[rows_per_lane];
    float q_reg[rows_per_lane];
#pragma unroll
    for (uint32_t r = 0; r < rows_per_lane; ++r) {
        const uint32_t i = r * lanes_per_col + lane;
        k_reg[r] = in.k[i];
        q_reg[r] = in.q[i];
    }

    const float g_val = KDA ? 0.0f : exp(in.g[0]);

    const float do_j = in.d[j];

#pragma unroll
    for (uint32_t r = 0; r < rows_per_lane; ++r) {
        carry_shard[r] += scale * q_reg[r] * do_j;
    }

    if (seed != nullptr) {
#pragma unroll
        for (uint32_t r = 0; r < rows_per_lane; ++r) {
            const uint32_t i = r * lanes_per_col + lane;
            carry_shard[r] += seed[j * S_v + i];
        }
    }

    if (a_out != nullptr) {
#pragma unroll
        for (uint32_t r = 0; r < rows_per_lane; ++r) {
            const uint32_t i = r * lanes_per_col + lane;
            a_out[j * S_v + i] = carry_shard[r];
        }
    }

    float sd_shard = 0.0;
#pragma unroll
    for (uint32_t r = 0; r < rows_per_lane; ++r) {
        sd_shard = fma(carry_shard[r], k_reg[r], sd_shard);
    }
    const float sd  = warp_reduce_partial<lanes_per_col>(sd_shard);
    const float w_j = beta_val * sd;

    if constexpr (KDA) {
#pragma unroll
        for (uint32_t r = 0; r < rows_per_lane; ++r) {
            const uint32_t i = r * lanes_per_col + lane;
            carry_shard[r] = fma(k_reg[r], -w_j, carry_shard[r]) * exp(in.g[i]);
        }
    } else {
#pragma unroll
        for (uint32_t r = 0; r < rows_per_lane; ++r) {
            carry_shard[r] = fma(k_reg[r], -w_j, carry_shard[r]) * g_val;
        }
    }

    w_out = w_j;
    return sd;
}

// The state-output gradient seeded at token t (K > 1 keeps the last K states), or nullptr.
template <const uint32_t S_v>
static __device__ __forceinline__ const float *
gdn_back_seed(const float * data_d, const ggml_cuda_gated_delta_net_back_kargs & args,
              const uint32_t iv1, const uint32_t iv3, const uint32_t t) {
    // matches the forward op's slot mapping: slot 0 = most recent state (t = n_tokens-1).
    const int target_slot = int(args.n_tokens) - 1 - int(t);
    if (target_slot >= 0 && target_slot < int(args.K)) {
        const uint32_t state_size = S_v * S_v;
        return data_d + args.s_off + uint32_t(target_slot) * state_size * args.H * args.n_seqs + (iv3 * args.H + iv1) * state_size;
    }
    return nullptr;
}

// Checkpoints: for each v head vh = iv3*H + iv1, n_chunks-1 S states then (after all S) n_chunks-1
// adjoints, each S_v*S_v floats in the state layout. S checkpoint c-1 is the state entering chunk c
// (chunk 0 starts from the input state); A checkpoint c is the carry entering chunk c from the right
// (the last chunk starts from zero).
static __device__ __forceinline__ uint64_t
gdn_back_ckpt_off(const ggml_cuda_gated_delta_net_back_kargs & args, const uint32_t S_v,
                  const bool adjoint, const uint32_t vh, const uint32_t c) {
    const uint64_t n_ckpt = args.n_chunks - 1;
    const uint64_t n_vh   = (uint64_t) args.H * args.n_seqs;
    return ((adjoint ? n_vh : 0) + vh) * n_ckpt * S_v * S_v + (uint64_t) c * S_v * S_v;
}

// The scans are serial in tokens but independent per column, so each block takes one wave of
// columns: up to 256 threads, which spreads a head's scan over several SMs.
static __host__ __device__ constexpr inline uint32_t
gdn_back_scan_threads(const uint32_t S_v, const uint32_t warp_size) {
    return gdn_min(gdn_back_threads_per_block(S_v, warp_size), gdn_min(256u, S_v * compute_lanes_per_col(S_v, warp_size)));
}

// grid (H, n_seqs, 2*n_col_groups): z < n_col_groups runs the forward scan, the rest the reverse
// scan, of v head (iv1, iv3) for column group z % n_col_groups.
template <
    const bool KDA,
    const uint32_t S_v,
    const uint32_t block_size = gdn_back_scan_threads(S_v, ggml_cuda_get_physical_warp_size())
>
__global__ void __launch_bounds__(block_size)
gated_delta_net_back_scan_cuda(const float * data_q_ptr,
                               const float * data_k_ptr,
                               const float * data_v_ptr,
                               const float * data_g_ptr,
                               const float * data_beta_ptr,
                               const float * data_state_ptr,
                               const float * data_d_ptr,
                                     float * data_dst_ptr,
                                     float * ckpt,
                               const ggml_cuda_gated_delta_net_back_kargs args) {

    constexpr const uint32_t warp_size     = ggml_cuda_get_physical_warp_size();
    constexpr const uint32_t lanes_per_col = compute_lanes_per_col(S_v, warp_size);
    constexpr const uint32_t rows_per_lane = S_v / lanes_per_col;
    constexpr const uint32_t cols_per_step = block_size / lanes_per_col;
    constexpr const uint32_t state_size    = S_v * S_v;

    extern __shared__ float gdn_smem[];

    const uint32_t tid = threadIdx.x;
    const uint32_t iv1 = blockIdx.x;                // v head
    const uint32_t iv3 = blockIdx.y;                // v seq
    const uint32_t iq1 = iv1 % args.neq1;           // q/k head
    const uint32_t iq3 = iv3 / args.rq3;            // q/k seq
    const uint32_t vh  = iv3 * args.H + iv1;

    const uint32_t H        = args.H;
    const uint32_t n_tokens = args.n_tokens;
    const uint32_t L        = args.chunk_len;
    const uint32_t n_stage  = args.stage_len;
    const uint32_t state_base = (iv3 * H + iv1) * state_size;

    gdn_back_stage<KDA, S_v> stage(gdn_smem, n_stage);

    ggml_cuda_pdl_sync();
    const float * GGML_CUDA_RESTRICT data_q     = data_q_ptr;
    const float * GGML_CUDA_RESTRICT data_k     = data_k_ptr;
    const float * GGML_CUDA_RESTRICT data_v     = data_v_ptr;
    const float * GGML_CUDA_RESTRICT data_g     = data_g_ptr;
    const float * GGML_CUDA_RESTRICT data_beta  = data_beta_ptr;
    const float * GGML_CUDA_RESTRICT data_state = data_state_ptr;
    const float * GGML_CUDA_RESTRICT data_d     = data_d_ptr;
          float * GGML_CUDA_RESTRICT data_dst   = data_dst_ptr;

    constexpr const uint32_t n_col_groups = S_v / cols_per_step;
    {
        const uint32_t which_col = tid / lanes_per_col;
        const uint32_t lane      = tid % lanes_per_col;
        const uint32_t j         = (blockIdx.z % n_col_groups) * cols_per_step + which_col;

        if (blockIdx.z < n_col_groups) {
            float s_shard[rows_per_lane];
#pragma unroll
            for (uint32_t r = 0; r < rows_per_lane; ++r) {
                s_shard[r] = data_state[state_base + j * S_v + r * lanes_per_col + lane];
            }
            for (uint32_t t0 = 0; t0 < n_tokens; t0 += n_stage) {
                const uint32_t nt = min(n_stage, n_tokens - t0);
                __syncthreads();
                stage.template load<block_size>(data_q, data_k, data_v, data_g, data_beta, data_d, args,
                    iq1, iq3, iv1, iv3, t0, nt, false, true, false);
                __syncthreads();
                for (uint32_t tl = 0; tl < nt; ++tl) {
                    const uint32_t t = t0 + tl;
                    gdn_back_fwd_step<KDA, S_v, lanes_per_col, rows_per_lane>(s_shard, stage.tok(tl), j, lane);
                    if ((t + 1) % L == 0 && t + 1 < n_tokens) {
                        float * dst = ckpt + gdn_back_ckpt_off(args, S_v, false, vh, (t + 1) / L - 1);
#pragma unroll
                        for (uint32_t r = 0; r < rows_per_lane; ++r) {
                            dst[j * S_v + r * lanes_per_col + lane] = s_shard[r];
                        }
                    }
                }
            }
        } else {
            float carry_shard[rows_per_lane];
#pragma unroll
            for (uint32_t r = 0; r < rows_per_lane; ++r) {
                carry_shard[r] = 0.0;
            }
            for (uint32_t t1 = n_tokens; t1 > 0; ) {
                const uint32_t t0 = t1 > n_stage ? t1 - n_stage : 0u;
                __syncthreads();
                stage.template load<block_size>(data_q, data_k, data_v, data_g, data_beta, data_d, args,
                    iq1, iq3, iv1, iv3, t0, t1 - t0, true, false, true);
                __syncthreads();
                for (uint32_t t = t1; t-- > t0; ) {
                    if ((t + 1) % L == 0 && t + 1 < n_tokens) {
                        float * dst = ckpt + gdn_back_ckpt_off(args, S_v, true, vh, (t + 1) / L - 1);
#pragma unroll
                        for (uint32_t r = 0; r < rows_per_lane; ++r) {
                            dst[j * S_v + r * lanes_per_col + lane] = carry_shard[r];
                        }
                    }
                    float w_j;
                    gdn_back_rev_step<KDA, S_v, lanes_per_col, rows_per_lane>(carry_shard, w_j, nullptr,
                        gdn_back_seed<S_v>(data_d, args, iv1, iv3, t), stage.tok(t - t0), args.scale, j, lane);
                    if (lane == 0u) {
                        data_dst[args.off_dv + (iv1 + H * (t + n_tokens * iv3)) * S_v + j] = w_j;
                    }
                }
                t1 = t0;
            }
            // initial-state gradient: layout [S_v, S_v, H, n_seqs]
#pragma unroll
            for (uint32_t r = 0; r < rows_per_lane; ++r) {
                const uint32_t i = r * lanes_per_col + lane;
                data_dst[args.off_ds + state_base + j * S_v + i] = carry_shard[r];
            }
        }
    }
}

// grid (n_blocks): block b takes the (v head, chunk) work items b, b + n_blocks, ...
// Its buffer holds S_t and A_t (S_v*S_v each) for the L tokens of a chunk; u_t and sd_t are in shared memory.
template <
    const bool KDA,
    const uint32_t S_v,
    const uint32_t block_size = gdn_back_threads_per_block(S_v, ggml_cuda_get_physical_warp_size())
>
__global__ void __launch_bounds__(block_size)
gated_delta_net_back_chunk_cuda(const float * data_q_ptr,
                                const float * data_k_ptr,
                                const float * data_v_ptr,
                                const float * data_g_ptr,
                                const float * data_beta_ptr,
                                const float * data_state_ptr,
                                const float * data_d_ptr,
                                      float * data_dst_ptr,
                                      float * ckpt,
                                      float * cbuf,
                                      float * partials,
                                const ggml_cuda_gated_delta_net_back_kargs args) {

    constexpr const uint32_t warp_size     = ggml_cuda_get_physical_warp_size();
    constexpr const uint32_t lanes_per_col = compute_lanes_per_col(S_v, warp_size);
    constexpr const uint32_t rows_per_lane = S_v / lanes_per_col;
    constexpr const uint32_t cols_per_step = block_size / lanes_per_col;
    constexpr const uint32_t rows_active   = (block_size < S_v) ? block_size : S_v;
    constexpr const uint32_t t_tile        = block_size / rows_active;
    constexpr const uint32_t row_waves     = S_v / rows_active;
    constexpr const uint32_t state_size    = S_v * S_v;

    // the first block_size/warp_size floats are reduce_token_block's; the token inputs follow
    extern __shared__ float gdn_smem[];

    const uint32_t tid = threadIdx.x;

    const uint32_t lane_id = threadIdx.x & (warp_size-1);
    const uint32_t warp_id = threadIdx.x / warp_size;
    const uint32_t i_lane  = tid % rows_active;
    const uint32_t t_sub   = tid / rows_active;

    const uint32_t H        = args.H;
    const uint32_t n_tokens = args.n_tokens;
    const uint32_t neq1     = args.neq1;
    const uint32_t L        = args.chunk_len;
    const uint32_t n_group  = args.n_group;
    const float    scale    = args.scale;

    gdn_back_stage<KDA, S_v> stage(gdn_smem + block_size / warp_size, L);

    float * buf_S  = cbuf + (uint64_t) blockIdx.x * (2 * (uint64_t) L * state_size);
    float * buf_A  = buf_S + (uint64_t) L * state_size;
    float * buf_u  = stage.u;
    float * buf_sd = stage.sd;

    ggml_cuda_pdl_sync();
    const float * GGML_CUDA_RESTRICT data_q     = data_q_ptr;
    const float * GGML_CUDA_RESTRICT data_k     = data_k_ptr;
    const float * GGML_CUDA_RESTRICT data_v     = data_v_ptr;
    const float * GGML_CUDA_RESTRICT data_g     = data_g_ptr;
    const float * GGML_CUDA_RESTRICT data_beta  = data_beta_ptr;
    const float * GGML_CUDA_RESTRICT data_state = data_state_ptr;
    const float * GGML_CUDA_RESTRICT data_d     = data_d_ptr;
          float * GGML_CUDA_RESTRICT data_dst   = data_dst_ptr;

    for (uint32_t item = blockIdx.x; item < H * args.n_seqs * args.n_chunks; item += gridDim.x) {
        const uint32_t vh  = item / args.n_chunks;
        const uint32_t c   = item % args.n_chunks;
        const uint32_t iv1 = vh % H;                    // v head
        const uint32_t iv3 = vh / H;                    // v seq
        const uint32_t iq1 = iv1 % args.neq1;           // q/k head
        const uint32_t iq3 = iv3 / args.rq3;            // q/k seq
        const uint32_t z   = (iv1 / args.neq1) * args.rq3 + iv3 % args.rq3; // position in the GQA group sum
        const uint32_t state_base = vh * state_size;

        const uint32_t c0 = c * L;
        const uint32_t c1 = min(c0 + L, n_tokens);

        stage.template load<block_size>(data_q, data_k, data_v, data_g, data_beta, data_d, args,
            iq1, iq3, iv1, iv3, c0, c1 - c0, true, true, true);
        __syncthreads();

        // replay S_t and u_t for the chunk from the checkpoint (phase A1)
        for (uint32_t wave = 0; wave < S_v / cols_per_step; ++wave) {
            const uint32_t which_col = tid / lanes_per_col;
            const uint32_t lane      = tid % lanes_per_col;
            const uint32_t j         = wave * cols_per_step + which_col;

            const float * src = c == 0 ? data_state + state_base : ckpt + gdn_back_ckpt_off(args, S_v, false, vh, c - 1);
            float s_shard[rows_per_lane];
#pragma unroll
            for (uint32_t r = 0; r < rows_per_lane; ++r) {
                s_shard[r] = src[j * S_v + r * lanes_per_col + lane];
            }
            for (uint32_t t = c0; t < c1; ++t) {
                const float u_j = gdn_back_fwd_step<KDA, S_v, lanes_per_col, rows_per_lane>(s_shard, stage.tok(t - c0), j, lane);
                if (lane == 0u) {
                    buf_u[(t - c0) * S_v + j] = u_j;
                }
#pragma unroll
                for (uint32_t r = 0; r < rows_per_lane; ++r) {
                    buf_S[(uint64_t) (t - c0) * state_size + j * S_v + r * lanes_per_col + lane] = s_shard[r];
                }
            }
        }

        // replay A_t and sd_t for the chunk from the checkpoint (phase A2)
        for (uint32_t wave = 0; wave < S_v / cols_per_step; ++wave) {
            const uint32_t which_col = tid / lanes_per_col;
            const uint32_t lane      = tid % lanes_per_col;
            const uint32_t j         = wave * cols_per_step + which_col;

            float carry_shard[rows_per_lane];
            if (c + 1 == args.n_chunks) {
#pragma unroll
                for (uint32_t r = 0; r < rows_per_lane; ++r) {
                    carry_shard[r] = 0.0;
                }
            } else {
                const float * src = ckpt + gdn_back_ckpt_off(args, S_v, true, vh, c);
#pragma unroll
                for (uint32_t r = 0; r < rows_per_lane; ++r) {
                    carry_shard[r] = src[j * S_v + r * lanes_per_col + lane];
                }
            }
            for (uint32_t t = c1; t-- > c0; ) {
                float w_j;
                const float sd = gdn_back_rev_step<KDA, S_v, lanes_per_col, rows_per_lane>(carry_shard, w_j,
                    buf_A + (uint64_t) (t - c0) * state_size, gdn_back_seed<S_v>(data_d, args, iv1, iv3, t),
                    stage.tok(t - c0), scale, j, lane);
                if (lane == 0u) {
                    buf_sd[(t - c0) * S_v + j] = sd;
                }
            }
        }

        // the row pass reads the buffers across all columns, i.e. across threads
        __syncthreads();

        // ---------- phase B: row pass for d_q / d_k / d_g / d_beta ----------
        for (uint32_t tb = c0; tb < c1; tb += t_tile) {
            const uint32_t t  = tb + t_sub;
            const bool t_ok   = (t < c1);
            // tail threads run on a clamped token and discard the result, so all threads reach reduce_token_block's barriers
            const uint32_t tc = t_ok ? t : (c1 - 1u);

            const uint32_t k_off  = iq3 * args.sq3 + tc * args.sq2 + iq1 * args.sq1;
            const uint32_t gb_off = iv3 * args.sb3 + tc * args.sb2 + iv1 * args.sb1;
            const uint32_t tv     = iv1 + H * (t + n_tokens * iv3);  // (v-head, token) output index
            const float beta_val  = data_beta[gb_off];

            const float * do_base = stage.d + (tc - c0) * S_v;
            const float * st_base = buf_S  + (uint64_t) (tc - c0) * state_size;
            const float * a_base  = buf_A  + (uint64_t) (tc - c0) * state_size;
            const float * u_base  = buf_u  + (tc - c0) * S_v;
            const float * sd_base = buf_sd + (tc - c0) * S_v;

            float dbeta  = 0.0;
            float dg_tot = 0.0;

            for (uint32_t rw = 0; rw < row_waves; ++rw) {
                const uint32_t i = rw * rows_active + i_lane;
                const float k_i = data_k[k_off + i];

                float dq = 0.0, dk = 0.0, dg = 0.0;
                dbeta = 0.0;   // every row wave recomputes the same per-token value
                for (uint32_t jj = 0; jj < S_v; ++jj) {
                    const float st_ij = st_base[jj * S_v + i];
                    const float a_ij  = a_base[jj * S_v + i];
                    const float u_j   = u_base[jj];
                    const float sd_j  = sd_base[jj];
                    const float do_j  = do_base[jj];

                    const float delta_j = beta_val * u_j;
                    const float w_j     = beta_val * sd_j;
                    // exp(g)*S_prev reconstructed from the forward update
                    const float sp_ij   = fma(-k_i, delta_j, st_ij);

                    dq    = fma(st_ij, do_j, dq);
                    dk   += fma(a_ij, delta_j, -sp_ij * w_j);
                    dg    = fma(fma(-k_i, w_j, a_ij), sp_ij, dg);
                    dbeta = fma(sd_j, u_j, dbeta);
                }

                // d_q/d_k sum over the GQA group: directly when the group is one v head, otherwise
                // per-v-head partials that gated_delta_net_back_reduce_cuda adds up in group order
                if (t_ok) {
                    const uint32_t row = (iq1 + neq1 * (t + n_tokens * iq3)) * S_v + i;
                    if (n_group == 1u) {
                        data_dst[row]               = scale * dq;
                        data_dst[args.off_dk + row] = dk;
                    } else {
                        partials[(uint64_t) z * args.n_q + row]             = dq;
                        partials[(uint64_t) (n_group + z) * args.n_q + row] = dk;
                    }
                    if constexpr (KDA) {
                        data_dst[args.off_dg + tv * S_v + i] = dg;
                    }
                }
                if constexpr (!KDA) {
                    // scalar d_g: sum over this token's rows
                    dg_tot += reduce_token_block<rows_active, warp_size>(t_ok ? dg : 0.0f,
                                                                        tid,
                                                                        lane_id,
                                                                        warp_id);
                }
            }

            // dbeta is identical across a token's rows (broadcast operands), so any
            // row wave's value is the full per-token sum.
            if (t_ok && i_lane == 0u) {
                data_dst[args.off_db + tv] = dbeta;
                if constexpr (!KDA) {
                    data_dst[args.off_dg + tv] = dg_tot;
                }
            }
        }

        // the next chunk overwrites the buffers and the staged inputs
        __syncthreads();
    }
}

// d_q = scale*dq_0, then fma(scale, dq_z, .); d_k = dk_0 + dk_1 + ...: the order of a per-q/k-head loop over the group.
static __global__ void
gated_delta_net_back_reduce_cuda(const float * partials, float * data_dst, const ggml_cuda_gated_delta_net_back_kargs args) {
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    ggml_cuda_pdl_sync();
    if (e >= args.n_q) {
        return;
    }
    const uint32_t n_group = args.n_group;
    float dq = args.scale * partials[e];
    float dk = partials[(uint64_t) n_group * args.n_q + e];
    for (uint32_t z = 1; z < n_group; ++z) {
        dq  = fma(args.scale, partials[(uint64_t) z * args.n_q + e], dq);
        dk += partials[(uint64_t) (n_group + z) * args.n_q + e];
    }
    data_dst[e]               = dq;
    data_dst[args.off_dk + e] = dk;
}

// Chunk-kernel blocks whose S_t/A_t buffers (buf_bytes each) fit in about 2/3 of L2. Once the buffers
// spill to DRAM, the traffic is that of storing every token's state again.
static uint32_t gdn_back_l2_blocks(const size_t buf_bytes) {
    static int l2_bytes[GGML_CUDA_MAX_DEVICES] = {};
    const int device = ggml_cuda_get_device();
    if (l2_bytes[device] == 0) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
        l2_bytes[device] = prop.l2CacheSize;
    }
    return (uint32_t) std::max<size_t>(1, (size_t) l2_bytes[device] * 2 / 3 / buf_bytes);
}

template <const bool KDA, const uint32_t S_v>
static __host__ inline void
launch_gated_delta_net_back_impl(ggml_backend_cuda_context & ctx,
                                 const float * data_q,
                                 const float * data_k,
                                 const float * data_v,
                                 const float * data_g,
                                 const float * data_beta,
                                 const float * data_state,
                                 const float * data_d,
                                       float * data_dst,
                                 const int64_t n_dst,
                                 const uint32_t neq3,
                                 struct ggml_cuda_gated_delta_net_back_kargs kargs,
                                 cudaStream_t stream) {

    const uint32_t warp_size  = (uint32_t)ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const uint32_t block_size = gdn_back_threads_per_block(S_v, warp_size);
    const dim3 block_dims(block_size, 1, 1);

    // a chunk is one row-pass tile of tokens
    const uint32_t rows_active = block_size < S_v ? block_size : S_v;
    const uint32_t L           = block_size / rows_active;
    const uint32_t n_tokens    = kargs.n_tokens;
    const uint32_t n_chunks    = (n_tokens + L - 1) / L;
    const uint32_t n_vh        = kargs.H * kargs.n_seqs;
    const uint32_t n_group     = (kargs.H / kargs.neq1) * kargs.rq3;
    const size_t   state_size  = (size_t) S_v * S_v;
    const size_t   buf_floats  = 2 * L * state_size;
    const uint32_t n_blocks    = std::min(n_vh * n_chunks, gdn_back_l2_blocks(buf_floats * sizeof(float)));
    const uint32_t n_stage     = 16;

    kargs.chunk_len = L;
    kargs.n_chunks  = n_chunks;
    kargs.n_group   = n_group;
    kargs.n_q       = S_v * kargs.neq1 * n_tokens * neq3;
    kargs.stage_len = n_stage;

    const size_t n_ckpt     = 2 * (size_t) n_vh * (n_chunks - 1) * state_size;
    const size_t n_cbuf     = (size_t) n_blocks * buf_floats;
    const size_t n_part     = n_group > 1 ? 2 * (size_t) n_group * kargs.n_q : 0;
    const size_t n_need     = n_ckpt + n_cbuf + n_part;

    // use the op's scratch tail when it is large enough, otherwise the pool
    ggml_cuda_pool_alloc<float> pool_buf(ctx.pool());
    float * scratch = n_need <= (size_t) (n_dst - kargs.off_scratch) ? data_dst + kargs.off_scratch : pool_buf.alloc(n_need);
    float * ckpt     = scratch;
    float * cbuf     = ckpt + n_ckpt;
    float * partials = cbuf + n_cbuf;

    // shared memory: staged token inputs; the chunk kernel's row pass also keeps one float per warp in front
    const size_t smem_scan  = (size_t) n_stage * (gdn_back_stage<KDA, S_v>::floats_per_token() - 2 * S_v) * sizeof(float); // no u/sd rows
    const size_t smem_chunk = (block_size / warp_size + (size_t) L * gdn_back_stage<KDA, S_v>::floats_per_token()) * sizeof(float);

    const uint32_t scan_threads = gdn_back_scan_threads(S_v, warp_size);
    const uint32_t n_col_groups = S_v / (scan_threads / compute_lanes_per_col(S_v, warp_size));
    ggml_cuda_kernel_launch(gated_delta_net_back_scan_cuda<KDA, S_v>,
        ggml_cuda_kernel_launch_params(dim3(kargs.H, kargs.n_seqs, 2 * n_col_groups), dim3(scan_threads, 1, 1), smem_scan, stream),
        data_q, data_k, data_v, data_g, data_beta, data_state, data_d, data_dst, ckpt, kargs);

    ggml_cuda_kernel_launch(gated_delta_net_back_chunk_cuda<KDA, S_v>,
        ggml_cuda_kernel_launch_params(dim3(n_blocks, 1, 1), block_dims, smem_chunk, stream),
        data_q, data_k, data_v, data_g, data_beta, data_state, data_d, data_dst, ckpt, cbuf, partials, kargs);

    if (n_group > 1) {
        const uint32_t nb = (kargs.n_q + 255) / 256;
        ggml_cuda_kernel_launch(gated_delta_net_back_reduce_cuda,
            ggml_cuda_kernel_launch_params(dim3(nb, 1, 1), dim3(256, 1, 1), 0, stream),
            (const float *) partials, data_dst, kargs);
    }
}

template <const bool KDA>
static __host__ inline void
launch_gated_delta_net_back(ggml_backend_cuda_context & ctx,
                            const float * data_q,
                            const float * data_k,
                            const float * data_v,
                            const float * data_g,
                            const float * data_beta,
                            const float * data_state,
                            const float * data_d,
                                  float * data_dst,
                            const int64_t n_dst,
                            const uint32_t S_v,
                            const uint32_t neq3,
                            const struct ggml_cuda_gated_delta_net_back_kargs& kargs,
                            cudaStream_t stream) {

#define GDN_BACK_S_V_SIZES(X) \
    X(16)                     \
    X(32)                     \
    X(64)                     \
    X(128)

#define GDN_BACK_LAUNCH_CASE(X_ARG_S_V)                                                            \
    case (X_ARG_S_V):                                                                              \
        launch_gated_delta_net_back_impl<KDA, (X_ARG_S_V)>(ctx,                                    \
            data_q, data_k, data_v, data_g, data_beta, data_state, data_d, data_dst, n_dst,        \
            neq3, kargs, stream);                                                                  \
        break;

    switch (S_v) {
    GDN_BACK_S_V_SIZES(GDN_BACK_LAUNCH_CASE)
    default:
        GGML_ABORT("unsupported S_v size");
        break;
    }

#undef GDN_BACK_LAUNCH_CASE
#undef GDN_BACK_S_V_SIZES
}

__host__ void
ggml_cuda_op_gated_delta_net_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {

    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];
    ggml_tensor * src_d     = dst->src[6];

    GGML_TENSOR_LOCALS(uint32_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(uint32_t, nbq, src_q, nb);
    GGML_TENSOR_LOCALS(uint32_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(uint32_t, nbk, src_k, nb);
    GGML_TENSOR_LOCALS(uint32_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(uint32_t, nbv, src_v, nb);
    GGML_TENSOR_LOCALS(uint32_t, nbb, src_beta, nb);

    const uint32_t S_v  = nev0;
    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(neq0 == S_v && nek0 == S_v);
    GGML_ASSERT(ggml_is_contiguous(src_state));
    GGML_ASSERT(ggml_is_contiguous(src_d));
    GGML_ASSERT(kda ? (ggml_is_contiguous(src_g) && ggml_is_contiguous(src_beta))
                    : (src_g->ne[0] == 1 && ggml_are_same_stride(src_g, src_beta)));
    GGML_ASSERT(neq1 == nek1);

    const float * q_d   = (const float *)src_q->data;
    const float * k_d   = (const float *)src_k->data;
    const float * v_d   = (const float *)src_v->data;
    const float * g_d   = (const float *)src_g->data;
    const float * b_d   = (const float *)src_beta->data;
    const float * s_d   = (const float *)src_state->data;
    const float * d_d   = (const float *)src_d->data;
    float *       dst_d = (float *) dst->data;

    constexpr const auto fsz = static_cast<uint32_t>(sizeof(float));

#define GGML_PAD_ALIGNED_NELEM(src) \
    static_cast<uint32_t>(GGML_PAD(ggml_nelements(src) * fsz, GGML_MEM_ALIGN) / fsz)

    const uint32_t pad_q = GGML_PAD_ALIGNED_NELEM(src_q);
    const uint32_t pad_k = GGML_PAD_ALIGNED_NELEM(src_k);
    const uint32_t pad_v = GGML_PAD_ALIGNED_NELEM(src_v);
    const uint32_t pad_g = GGML_PAD_ALIGNED_NELEM(src_g);
    const uint32_t pad_b = GGML_PAD_ALIGNED_NELEM(src_beta);
    const uint32_t pad_s = GGML_PAD_ALIGNED_NELEM(src_state);
#undef GGML_PAD_ALIGNED_NELEM

    const uint32_t H           = nev1;
    const uint32_t n_tokens    = nev2;
    const uint32_t n_seqs      = nev3;

    const uint32_t off_dk      = pad_q;
    const uint32_t off_dv      = off_dk + pad_k;
    const uint32_t off_dg      = off_dv + pad_v;
    const uint32_t off_db      = off_dg + pad_g;
    const uint32_t off_ds      = off_db + pad_b;
    const uint32_t off_scratch = off_ds + pad_s;

    cudaStream_t stream = ctx.stream();

    ggml_cuda_gated_delta_net_back_kargs kargs{};
    kargs.H           = H;
    kargs.n_tokens    = n_tokens;
    kargs.n_seqs      = n_seqs;
    kargs.K           = static_cast<uint32_t>(ggml_get_op_params_i32(dst, 0));
    kargs.s_off       = S_v * H * n_tokens * n_seqs;
    kargs.sq1         = nbq1 / fsz;
    kargs.sq2         = nbq2 / fsz;
    kargs.sq3         = nbq3 / fsz;
    kargs.sv1         = nbv1 / fsz;
    kargs.sv2         = nbv2 / fsz;
    kargs.sv3         = nbv3 / fsz;
    kargs.sb1         = nbb1 / fsz;
    kargs.sb2         = nbb2 / fsz;
    kargs.sb3         = nbb3 / fsz;
    kargs.neq1        = neq1;
    kargs.rq3         = nev3 / neq3;
    kargs.off_dk      = off_dk;
    kargs.off_dv      = off_dv;
    kargs.off_dg      = off_dg;
    kargs.off_db      = off_db;
    kargs.off_ds      = off_ds;
    kargs.off_scratch = off_scratch;
    kargs.scale       = 1.0f / sqrtf((float) S_v);
    const int64_t n_dst = ggml_nelements(dst);
    if (kda) {
        launch_gated_delta_net_back<true>(ctx, q_d, k_d, v_d, g_d, b_d, s_d, d_d, dst_d, n_dst,
                                          S_v, neq3, kargs, stream);
    } else {
        launch_gated_delta_net_back<false>(ctx, q_d, k_d, v_d, g_d, b_d, s_d, d_d, dst_d, n_dst,
                                           S_v, neq3, kargs, stream);
    }

}
