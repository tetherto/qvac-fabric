#include "gated-delta-net-mma.cuh"
#include "mma.cuh"

#include <climits>
#include <mutex>
#include <type_traits>

namespace ggml_cuda_gated_delta_net_mma {
constexpr int D = 128;
using bf16      = nv_bfloat16;

template <int R, int C> struct matrix {
    bf16 hi[R * C], lo[R * C];

    static __device__ __forceinline__ int index(int r, int c) {
#ifdef GGML_USE_HIP
        return r * C + c;
#else
        return 2 * ggml_cuda_mma::swizzle<C / 2, nv_bfloat162>(r * (C / 2) + c / 2, r) + c % 2;
#endif // GGML_USE_HIP
    }

    __device__ __forceinline__ void store2(int r, int c, float2 x) {
#ifdef GGML_USE_MUSA
        store(r, c, x.x);
        store(r, c + 1, x.y);
#else
        const int    i                            = index(r, c);
        const auto   h                            = __float22bfloat162_rn(x);
        const float2 rounded                      = __bfloat1622float2(h);
        *reinterpret_cast<nv_bfloat162 *>(hi + i) = h;
        *reinterpret_cast<nv_bfloat162 *>(lo + i) =
            __float22bfloat162_rn(make_float2(x.x - rounded.x, x.y - rounded.y));
#endif // GGML_USE_MUSA
    }

    // a BF16 value has no residual
    __device__ __forceinline__ void store2(int r, int c, nv_bfloat162 x) {
        *reinterpret_cast<nv_bfloat162 *>(hi + index(r, c)) = x;
    }

    __device__ __forceinline__ void store(int r, int c, float x) {
        const int  i = index(r, c);
        const bf16 h = __float2bfloat16(x);
        hi[i]        = h;
        lo[i]        = __float2bfloat16(x - __bfloat162float(h));
    }
};

template <int C, int V> struct alignas(128) shared {
    matrix<C, D> q, k;
    matrix<C, C> p, inverse;
    matrix<C, V> delta;

    union {
        matrix<D, V> state;
        matrix<C, V> solved;
    } scratch;

    float lower[C * C], prefix[C], beta[C];

    static __device__ __forceinline__ int lower_index(int r, int c) { return r * C + c; }
};

template <int C> struct shared_head {
    matrix<C, D> q[2], k[2]; // of this chunk and the next one
    matrix<C, C> p, inverse;
    float        lower[C * C], prefix[2][C], beta[2][C];
};

#if defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3))
using namespace ggml_cuda_mma;
#ifdef GGML_USE_HIP
using acc    = tile<16, 16, float, DATA_LAYOUT_J_MAJOR>;
using a_tile = tile<16, 8, nv_bfloat162, DATA_LAYOUT_I_MAJOR_MIRRORED>;
using b_tile = a_tile;
#else
using acc    = tile<16, 8, float>;
using a_tile = tile<16, 8, nv_bfloat162>;
using b_tile = tile<8, 8, nv_bfloat162>;
#endif // GGML_USE_HIP

template <class tile_t, bool TRANS, int R, int C>
__device__ __forceinline__ tile_t load(const matrix<R, C> & m, int row, int col, bool low) {
    tile_t       t;
    const bf16 * data = low ? m.lo : m.hi;
#ifdef GGML_USE_HIP
#pragma unroll
    for (int i = 0; i < tile_t::ne; ++i) {
        const int  r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
        const bf16 x = data[TRANS ? m.index(c, r) : m.index(r, c)];
        const bf16 y = data[TRANS ? m.index(c + 1, r) : m.index(r, c + 1)];
        t.x[i]       = __float22bfloat162_rn(make_float2(__bfloat162float(x), __bfloat162float(y)));
    }
#else
    const auto * packed = reinterpret_cast<const nv_bfloat162 *>(data);
    if constexpr (TRANS) {
        load_ldmatrix_trans_swizzled<C / 2>(t, packed, col * (C / 2) + row / 2);
    } else {
        load_ldmatrix_swizzled<C / 2>(t, packed, row * (C / 2) + col / 2);
    }
#endif // GGML_USE_HIP
    return t;
}

// B is addressed as B-transpose. Preserve both BF16 first-order residual terms.
template <int K, bool TA = false, bool TB = false, int AR, int AC, int BR, int BC>
__device__ __forceinline__ void product(acc & c, const matrix<AR, AC> & a, const matrix<BR, BC> & b, int row, int col) {
#pragma unroll
    for (int k = 0; k < K; k += 16) {
        const auto ah = load<a_tile, TA>(a, row, k, false);
        const auto al = load<a_tile, TA>(a, row, k, true);
        const auto bh = load<b_tile, TB>(b, col, k, false);
        const auto bl = load<b_tile, TB>(b, col, k, true);
        mma(c, al, bh);
        mma(c, ah, bl);
        mma(c, ah, bh);
    }
}

template <int R, int C> __device__ __forceinline__ void store(matrix<R, C> & m, const acc & x, int r, int c) {
#pragma unroll
#ifdef GGML_USE_HIP
    for (int i = 0; i < acc::ne; ++i) {
        m.store(r + acc::get_i(i), c + acc::get_j(i), x.x[i]);
    }
#else
    for (int i = 0; i < acc::ne; i += 2) {
        m.store2(r + acc::get_i(i), c + acc::get_j(i), make_float2(x.x[i], x.x[i + 1]));
    }
#endif // GGML_USE_HIP
}
#endif // defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3))

#if defined(AMPERE_MMA_AVAILABLE) && !defined(GGML_USE_HIP)
// 16 columns of accumulators as a factor of the next product: the same thread holds the same elements in both layouts.
struct acc_factor {
    a_tile hi, lo;

    __device__ __forceinline__ acc_factor(const acc * x) {
#pragma unroll
        for (int i = 0; i < a_tile::ne; ++i) {
            const float * pair    = x[i / 2].x + 2 * (i % 2);
            const float2  value   = make_float2(pair[0], pair[1]);
            const auto    h       = __float22bfloat162_rn(value);
            const float2  rounded = __bfloat1622float2(h);
            hi.x[i]               = h;
            lo.x[i]               = __float22bfloat162_rn(make_float2(value.x - rounded.x, value.y - rounded.y));
        }
    }
};

// c[i] += a * (16 columns of rows row + 8 * i of B from column k on), RESIDUALS: with what the rounding of the factors to BF16 lost
template <int TILES, bool TB, bool RESIDUALS, int R, int C>
__device__ __forceinline__ void multiply(acc * c, const acc_factor & a, const matrix<R, C> & b, int row, int k) {
    b_tile bh[TILES], bl[TILES];
#pragma unroll
    for (int i = 0; i < TILES; ++i) {
        bh[i] = load<b_tile, TB>(b, row + 8 * i, k, false);
        if constexpr (RESIDUALS) {
            bl[i] = load<b_tile, TB>(b, row + 8 * i, k, true);
        }
    }
    if constexpr (RESIDUALS) {
#pragma unroll
        for (int i = 0; i < TILES; ++i) {
            mma(c[i], a.lo, bh[i]);
        }
#pragma unroll
        for (int i = 0; i < TILES; ++i) {
            mma(c[i], a.hi, bl[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < TILES; ++i) {
        mma(c[i], a.hi, bh[i]);
    }
}

// Inverse of the unit lower triangular matrix I + lower: lane c computes column c, row by row.
template <int C> __device__ __forceinline__ void invert(shared_head<C> & s) {
    const int col = threadIdx.x;
    float     x[C];
#pragma unroll
    for (int row = 0; row < C; ++row) {
        x[row] = row == col ? 1.f : 0.f;
    }
#pragma unroll
    for (int pivot = 0; pivot < C - 1; ++pivot) {
#pragma unroll
        for (int row = pivot + 1; row < C; ++row) {
            x[row] -= s.lower[row * C + pivot] * x[pivot];
        }
    }
#pragma unroll
    for (int row = 0; row < C; ++row) {
        s.inverse.store(row, col, x[row]);
    }
}

// The part of a head that one warp computes: 16 value columns from v0 on. Their state stays in registers, and so do the
// products of the values. The warps share only q, k and the products between tokens.
// BF16: q, k and v are stored in BF16, and the other factors of the products are rounded to it. The state itself stays F32.
template <int C, bool BF16> struct head_part {
    static constexpr int WARPS = 8;
    static constexpr int TILES = C / 8; // of 16 value columns x 8 tokens
    static_assert(C == 32, "one lane per token");

    const ggml_cuda_gdn_mma_args & a;
    shared_head<C> &               s;
    const int                      lane = threadIdx.x, warp = threadIdx.y, v0 = 16 * warp;

    // The values of the next chunk stay in the type of the storage until they are used: a conversion waits for its load.
    using value  = std::conditional_t<BF16, bf16, float>;
    using value2 = std::conditional_t<BF16, nv_bfloat162, float2>;
    struct alignas(4 * sizeof(value)) value4 {
        value2 lo, hi;
    };

    const value * q = (const value *) a.q.data;
    const value * k = (const value *) a.k.data;
    const value * v = (const value *) a.v.data;

    int64_t soff, n_tok, qoff, voff, goff;
    ggml_cuda_f32_values out;

    acc state[D / 8];

    struct chunk {
        value4 q[C / WARPS], k[C / WARPS];
        value  v[TILES][acc::ne];
        float  g, beta;
    } next;

    __device__ __forceinline__ head_part(const ggml_cuda_gdn_mma_args & a, shared_head<C> & s, int h, int seq) : a(a), s(s) {
        // ragged: the seq's tokens start at token t_beg of a single sequence dimension
        const int64_t t_beg = a.seq_begin ? a.seq_begin[seq] : 0;
        n_tok = a.seq_begin ? a.seq_end[seq] - t_beg : a.n_tokens;
        soff  = ((int64_t) seq * a.H + h) * D * D + v0 * D;
        qoff  = (a.seq_begin ? t_beg * a.sq2 : (seq / a.rq3) * a.sq3) + (h % a.H_k) * a.sq1;
        voff  = (a.seq_begin ? t_beg * a.sv2 : seq * a.sv3) + h * a.sv1 + v0;
        goff  = (a.seq_begin ? t_beg * a.sb2 : seq * a.sb3) + h * a.sb1;
        out   = a.dst + ((a.seq_begin ? t_beg * a.H * D : seq * a.sd3) + h * D + v0);
    }

    __device__ __forceinline__ void load_state() {
#pragma unroll
        for (int j = 0; j < D / 8; ++j) {
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state[j].x[i] = a.state[soff + acc::get_i(i) * D + 8 * j + acc::get_j(i)];
            }
        }
    }

    __device__ __forceinline__ void store_state() const {
        if (a.state_out == nullptr) {
            return;
        }
#pragma unroll
        for (int j = 0; j < D / 8; ++j) {
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                a.state_out[soff + acc::get_i(i) * D + 8 * j + acc::get_j(i)] = state[j].x[i];
            }
        }
    }

    // starts the reads of the chunk at token t0, their users wait for them
    __device__ __forceinline__ void read_next(int64_t t0) {
#pragma unroll
        for (int j = 0; j < C / WARPS; ++j) {
            const int64_t t = t0 + warp + WARPS * j, off = qoff + t * a.sq2 + 4 * lane;
            next.q[j] = next.k[j] = value4{};
            if (t < n_tok) {
                next.q[j] = *reinterpret_cast<const value4 *>(q + off);
                next.k[j] = *reinterpret_cast<const value4 *>(k + off);
            }
        }
#pragma unroll
        for (int j = 0; j < TILES; ++j) {
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int64_t t = t0 + 8 * j + acc::get_j(i);
                next.v[j][i]    = t < n_tok ? v[voff + t * a.sv2 + acc::get_i(i)] : value{};
            }
        }
        if (warp == 0) {
            const int64_t t = t0 + lane;
            next.g          = t < n_tok ? a.g[goff + t * a.sb2] : 0.f;
            next.beta       = t < n_tok ? a.beta[goff + t * a.sb2] : 0.f;
        }
    }

    __device__ __forceinline__ void take_values(acc * values) const {
#pragma unroll
        for (int j = 0; j < TILES; ++j) {
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                values[j].x[i] = ggml_cuda_cast<float>(next.v[j][i]);
            }
        }
    }

    static __device__ __forceinline__ void share(matrix<C, D> & m, int t, int d, const value4 & x) {
        m.store2(t, d, x.lo);
        m.store2(t, d + 2, x.hi);
    }

    __device__ __forceinline__ void share_gates(int buffer) {
        float g = next.g;
#pragma unroll
        for (int offset = 1; offset < C; offset *= 2) {
            const float previous = ggml_cuda_shfl_up(g, offset, 32);
            if (lane >= offset) {
                g += previous;
            }
        }
        s.prefix[buffer][lane] = g;
        s.beta[buffer][lane]   = next.beta;
    }

    __device__ __forceinline__ void share_next(int buffer) {
#pragma unroll
        for (int j = 0; j < C / WARPS; ++j) {
            share(s.q[buffer], warp + WARPS * j, 4 * lane, next.q[j]);
            share(s.k[buffer], warp + WARPS * j, 4 * lane, next.k[j]);
        }
        if (warp == 0) {
            share_gates(buffer);
        }
    }

    // the products between tokens are only written up to the diagonal
    __device__ __forceinline__ void clear_token_products() {
#pragma unroll
        for (int row = warp; row < C; row += WARPS) {
            s.p.store(row, lane, 0.f);
            s.lower[row * C + lane] = 0.f;
        }
    }

    // lower = beta * strict_tril(K K^T * decay), p = tril(Q K^T * decay): six tiles touch the lower triangle, one per warp
    __device__ __forceinline__ void token_products(int buffer, int valid) {
        if (warp >= 6) {
            return;
        }
        const int    r = warp < 2 ? 0 : 16, c = 8 * (warp < 2 ? warp : warp - 2);
        const auto & q = s.q[buffer];
        const auto & k = s.k[buffer];
        acc          kk, qk;
#pragma unroll
        for (int d = 0; d < D; d += 16) {
            const auto kh = load<a_tile, false>(k, r, d, false);
            const auto qh = load<a_tile, false>(q, r, d, false);
            const auto bh = load<b_tile, false>(k, c, d, false);
            if constexpr (!BF16) {
                const auto kl = load<a_tile, false>(k, r, d, true);
                const auto ql = load<a_tile, false>(q, r, d, true);
                const auto bl = load<b_tile, false>(k, c, d, true);
                mma(kk, kl, bh);
                mma(qk, ql, bh);
                mma(kk, kh, bl);
                mma(qk, qh, bl);
            }
            mma(kk, kh, bh);
            mma(qk, qh, bh);
        }
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            const int   row = r + acc::get_i(i), col = c + acc::get_j(i);
            const float decay = row < valid && col <= row ? expf(s.prefix[buffer][row] - s.prefix[buffer][col]) : 0.f;
            s.lower[row * C + col] = col < row ? kk.x[i] * decay * s.beta[buffer][row] : 0.f;
            s.p.store(row, col, qk.x[i] * decay);
        }
    }

    // qs = Q S, ks = K S
    __device__ __forceinline__ void project(acc * qs, acc * ks, int buffer) const {
#pragma unroll
        for (int j = 0; j < D / 16; ++j) {
            const acc_factor f(state + 2 * j);
            multiply<TILES, false, !BF16>(qs, f, s.q[buffer], 0, 16 * j);
            multiply<TILES, false, !BF16>(ks, f, s.k[buffer], 0, 16 * j);
        }
    }

    // values = beta * (values - decay * ks), qs = decay * qs
    __device__ __forceinline__ void apply_gates(acc * values, acc * qs, const acc * ks, int buffer) const {
#pragma unroll
        for (int j = 0; j < TILES; ++j) {
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   t     = 8 * j + acc::get_j(i);
                const float decay = expf(s.prefix[buffer][t]);
                values[j].x[i]    = s.beta[buffer][t] * (values[j].x[i] - decay * ks[j].x[i]);
                qs[j].x[i] *= decay;
            }
        }
    }

    // solved = values * inverse^T
    __device__ __forceinline__ void solve(acc * solved, const acc * values) const {
#pragma unroll
        for (int j = 0; j < C / 16; ++j) {
            multiply<TILES, false, !BF16>(solved, acc_factor(values + 2 * j), s.inverse, 0, 16 * j);
        }
    }

    // out = scale * (qs + solved * p^T)
    __device__ __forceinline__ void write_output(acc * qs, const acc * solved, int64_t t0, int valid) const {
#pragma unroll
        for (int j = 0; j < C / 16; ++j) {
            multiply<TILES, false, !BF16>(qs, acc_factor(solved + 2 * j), s.p, 0, 16 * j);
        }
#pragma unroll
        for (int j = 0; j < TILES; ++j) {
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int t = 8 * j + acc::get_j(i);
                if (t < valid) {
                    out.store((t0 + t) * a.H * D + acc::get_i(i), a.scale * qs[j].x[i]);
                }
            }
        }
    }

    // state = decay to the end of the chunk * state + (solved * decay to the end of the chunk) * K
    __device__ __forceinline__ void update_state(acc * solved, int valid, int buffer) {
        const float end = s.prefix[buffer][valid - 1], decay = expf(end);
#pragma unroll
        for (int j = 0; j < TILES; ++j) {
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                solved[j].x[i] *= expf(end - s.prefix[buffer][8 * j + acc::get_j(i)]);
            }
        }
#pragma unroll
        for (int j = 0; j < D / 8; ++j) {
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state[j].x[i] *= decay;
            }
        }
#pragma unroll
        for (int j = 0; j < C / 16; ++j) {
            const acc_factor f(solved + 2 * j);
#pragma unroll
            for (int d = 0; d < D; d += 32) {
                multiply<4, true, !BF16>(state + d / 8, f, s.k[buffer], d, 16 * j);
            }
        }
    }
};
#endif // defined(AMPERE_MMA_AVAILABLE) && !defined(GGML_USE_HIP)

// Each block owns a head and advances by C tokens. Two buffers for q and k: the next chunk is shared while this one is computed.
template <int C, bool BF16>
static __global__ __launch_bounds__(256, 1) void gdn_head(ggml_cuda_gdn_mma_args a) {
#if defined(AMPERE_MMA_AVAILABLE) && !defined(GGML_USE_HIP)
    constexpr int TILES = head_part<C, BF16>::TILES;
    extern __shared__ __align__(128) unsigned char bytes[];
    auto &       s = *reinterpret_cast<shared_head<C> *>(bytes);
    head_part<C, BF16> part(a, s, blockIdx.x % a.H, blockIdx.x / a.H);

    part.load_state();
    part.clear_token_products();
    part.read_next(0);
    part.share_next(0);
    int buffer = 0;
    for (int64_t t0 = 0; t0 < part.n_tok; t0 += C, buffer ^= 1) {
        const int  valid    = min((int64_t) C, part.n_tok - t0);
        const bool has_next = t0 + C < part.n_tok;
        acc        v[TILES], qs[TILES], ks[TILES], solved[TILES];
        part.take_values(v);
        __syncthreads();
        if (has_next) {
            part.read_next(t0 + C);
        }
        part.token_products(buffer, valid);
        __syncthreads();
        if (part.warp == head_part<C, BF16>::WARPS - 1) {
            invert(s);
        }
        part.project(qs, ks, buffer);
        if (has_next) {
            part.share_next(buffer ^ 1);
        }
        __syncthreads();
        part.apply_gates(v, qs, ks, buffer);
        part.solve(solved, v);
        part.write_output(qs, solved, t0, valid);
        part.update_state(solved, valid, buffer);
    }
    part.store_state();
#else
    GGML_UNUSED_VARS(a);
    NO_DEVICE_CODE;
#endif // defined(AMPERE_MMA_AVAILABLE) && !defined(GGML_USE_HIP)
}

// Each block owns V independent value columns and advances by C tokens.
// Keep recurrent state in FP32; pack high/residual BF16 operands inside the block.
template <int C, int V, int BLOCKS = 1>
static __global__ __launch_bounds__(256, BLOCKS) void gdn_single(ggml_cuda_gdn_mma_args a) {
#if defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3))
    static_assert(ggml_cuda_get_physical_warp_size() == 32, "GDN MMA requires 32-lane warps");
    constexpr int WARPS = 8;
#ifdef GGML_USE_HIP
    constexpr int N = 16;
#else
    constexpr int N = 8;
#endif // GGML_USE_HIP
    static_assert(C >= 16 && (C & (C - 1)) == 0 && V % N == 0 && D % V == 0, "invalid GDN tile");
    extern __shared__ __align__(128) unsigned char bytes[];
    auto &                                         s    = *reinterpret_cast<shared<C, V> *>(bytes);
    const int                                      lane = threadIdx.x, warp = threadIdx.y, tid = warp * 32 + lane;
    const int                                      slice = blockIdx.x % (D / V);
    const int                                      h     = (blockIdx.x / (D / V)) % a.H;
    const int                                      seq   = blockIdx.x / ((D / V) * a.H);
    const int                                      v0    = slice * V;
    const int64_t                                  soff  = ((int64_t) seq * a.H + h) * D * D;
    const float *                                  a_q   = (const float *) a.q.data;
    const float *                                  a_k   = (const float *) a.k.data;
    const float *                                  a_v   = (const float *) a.v.data;
    // ragged: the seq's tokens start at token t_beg of a single sequence dimension
    const int64_t                                  t_beg = a.seq_begin ? a.seq_begin[seq] : 0;
    const int64_t                                  n_tok = a.seq_begin ? a.seq_end[seq] - t_beg : a.n_tokens;
    const int64_t                                  qoff  = a.seq_begin ? t_beg * a.sq2 + (h % a.H_k) * a.sq1
                                                                       : (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t                                  voff  = (a.seq_begin ? t_beg * a.sv2 : seq * a.sv3) + h * a.sv1 + v0;
    const int64_t                                  goff  = (a.seq_begin ? t_beg * a.sb2 : seq * a.sb3) + h * a.sb1;
    float *                                        out   = (float *) a.dst.data + (a.seq_begin ? t_beg * a.H * D : seq * a.sd3) + h * D + v0;
    constexpr int                                  STATE_TILES = (D / 16) * (V / N);
    constexpr int                                  PER_WARP    = STATE_TILES / WARPS;
    static_assert(STATE_TILES % WARPS == 0, "state must divide across warps");
    acc state[PER_WARP];
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int tile_index = warp + j * WARPS, r = (tile_index / (V / N)) * 16, c = (tile_index % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state[j].x[i] = a.state[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)];
        }
    }
    auto read_qk = [&](int64_t t, float4 & q, float4 & k) {
        t += warp;
        q = k = make_float4(0, 0, 0, 0);
        if (t < n_tok) {
            const int64_t off = qoff + t * a.sq2 + 4 * lane;
            if ((((uintptr_t) (a_q + off) | (uintptr_t) (a_k + off)) & 15) == 0) {
                q = *reinterpret_cast<const float4 *>(a_q + off);
                k = *reinterpret_cast<const float4 *>(a_k + off);
            } else {
                q = make_float4(a_q[off], a_q[off + 1], a_q[off + 2], a_q[off + 3]);
                k = make_float4(a_k[off], a_k[off + 1], a_k[off + 2], a_k[off + 3]);
            }
        }
    };
    constexpr int PROJECTION_WARPS = V == 32 ? 4 : WARPS;
    const int     projection_warp  = V == 32 ? warp - 4 : warp;
    auto          read_v           = [&](int64_t t0, int tile, acc & x) {
        const int ti = projection_warp + tile * PROJECTION_WARPS, r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            const int64_t t = t0 + r + acc::get_i(i);
            x.x[i]          = t < n_tok ? a_v[voff + t * a.sv2 + c + acc::get_j(i)] : 0.f;
        }
    };
    // Carry the first eight input rows across chunks to hide global-load latency.
    constexpr bool PREFETCH = C == 16 && V == 32;
    float4         next_q, next_k;
    if constexpr (PREFETCH) {
        read_qk(0, next_q, next_k);
    }
    for (int64_t t0 = 0; t0 < n_tok; t0 += C) {
        const int valid = min((int64_t) C, n_tok - t0);
#pragma unroll
        for (int j = 0; j < C / 8; ++j) {
            const int t = warp + 8 * j, d = 4 * lane;
            float4    q, k;
            if (PREFETCH && j == 0) {
                q = next_q;
                k = next_k;
            } else {
                read_qk(t0 + 8 * j, q, k);
            }
            s.q.store2(t, d, make_float2(q.x * a.scale, q.y * a.scale));
            s.q.store2(t, d + 2, make_float2(q.z * a.scale, q.w * a.scale));
            s.k.store2(t, d, make_float2(k.x, k.y));
            s.k.store2(t, d + 2, make_float2(k.z, k.w));
        }
        // Load gates in parallel before the FP32 prefix scan.
        if (warp == 0) {
            float carry = 0.f;
            for (int base = 0; base < C; base += 32) {
                const int   t    = base + lane;
                float       g    = t < valid ? a.g[goff + (t0 + t) * a.sb2] : 0.f;
                const float beta = t < valid ? a.beta[goff + (t0 + t) * a.sb2] : 0.f;
#pragma unroll
                for (int offset = 1; offset < 32; offset *= 2) {
                    const float previous = ggml_cuda_shfl_up(g, offset, 32);
                    if (lane >= offset) {
                        g += previous;
                    }
                }
                g += carry;
                if (t < C) {
                    s.prefix[t] = g;
                    s.beta[t]   = beta;
                }
                carry = ggml_cuda_shfl(g, 31, 32);
            }
        }
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * WARPS;
            store(s.scratch.state, state[j], (ti / (V / N)) * 16, (ti % (V / N)) * N);
        }
        __syncthreads();
        if constexpr (PREFETCH) {
            if (t0 + C < n_tok) {
                read_qk(t0 + C, next_q, next_k);
            }
        }
        // V32 overlaps Gram work with one output tile per projection warp.
        constexpr bool SPLIT_PROJECTION = C == 16 && V == 32;
        acc            base_output[((C / 16) * (V / N) + WARPS - 1) / WARPS];
        // delta = beta * (v - decay * K S), base output = decay * Q S
        auto           project = [&]() {
            if constexpr (V == 32) {
                if (warp < 4) {
                    return;
                }
            }
            for (int ti = projection_warp; ti < (C / 16) * (V / N); ti += PROJECTION_WARPS) {
                const int r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
                acc       vs, qs, ks;
                read_v(t0, ti / PROJECTION_WARPS, vs);
                product<D, false, true>(qs, s.q, s.scratch.state, r, c);
                product<D, false, true>(ks, s.k, s.scratch.state, r, c);
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    const int   t = r + acc::get_i(i), v = c + acc::get_j(i);
                    const float decay = expf(s.prefix[t]);
                    s.delta.store(t, v, s.beta[t] * (vs.x[i] - decay * ks.x[i]));
                    base_output[ti / WARPS].x[i] = decay * qs.x[i];
                }
            }
        };
        // A = beta * strict_tril(K K^T * decay), P = tril(Q K^T * decay)
        for (int ti = warp; ti < 2 * (C / 16) * (C / N) && (V != 32 || warp < 4); ti += (V == 32 ? 4 : WARPS)) {
            const bool gram = ti < (C / 16) * (C / N);
            const int  t = ti % ((C / 16) * (C / N)), r = (t / (C / N)) * 16, c = (t % (C / N)) * N;
            acc        x;
            if (gram) {
                product<D>(x, s.k, s.k, r, c);
            } else {
                product<D>(x, s.q, s.k, r, c);
            }
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   rr = r + acc::get_i(i), cc = c + acc::get_j(i);
                const float v = rr < valid && cc <= rr ? x.x[i] * expf(s.prefix[rr] - s.prefix[cc]) : 0.f;
                if (gram) {
                    if (cc < rr) {
                        s.lower[s.lower_index(rr, cc)] = v * s.beta[rr];
                    }
                } else {
                    s.p.store(rr, cc, v);
                }
            }
        }
        if constexpr (V == 32) {
            project();
        }
        __syncthreads();
        // inverse = (I + A)^-1 by forward substitution
        for (int row = warp; row < C; row += WARPS) {
            float x[(C + 31) / 32];
#pragma unroll
            for (int j = 0; j < (C + 31) / 32; ++j) {
                const int col = lane + 32 * j;
                x[j]          = col == row ? 1.f : (col < row ? -s.lower[s.lower_index(row, col)] : 0.f);
            }
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float xp = ggml_cuda_shfl(x[pivot / 32], pivot % 32, 32);
#pragma unroll
                for (int j = 0; j < (C + 31) / 32; ++j) {
                    const int col = lane + 32 * j;
                    if (col < pivot) {
                        x[j] -= xp * s.lower[s.lower_index(pivot, col)];
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < (C + 31) / 32; ++j) {
                if (lane + 32 * j < C) {
                    s.inverse.store(row, lane + 32 * j, x[j]);
                }
            }
        }
        if constexpr (V != 32) {
            project();
        }
        __syncthreads();
        // solved = inverse * delta
        for (int ti = warp; ti < (C / 16) * (V / N); ti += WARPS) {
            const int r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
            acc       x;
            product<C, false, true>(x, s.inverse, s.delta, r, c);
            store(s.scratch.solved, x, r, c);
        }
        __syncthreads();
        // out = base output + P * solved
        for (int ti = (SPLIT_PROJECTION ? warp - 4 : warp); ti < (C / 16) * (V / N) && (!SPLIT_PROJECTION || warp >= 4);
             ti += WARPS) {
            const int r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
            acc       x;
            product<C, false, true>(x, s.p, s.scratch.solved, r, c);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int t = r + acc::get_i(i), v = c + acc::get_j(i);
                if (t < valid) {
                    out[(t0 + t) * a.H * D + v] = base_output[ti / WARPS].x[i] + x.x[i];
                }
            }
        }
        // S = decay(chunk) * S + K^T * (solved * decay to chunk end)
        for (int i = tid; i < C * V; i += 256) {
            const int   t = i / V, v = i % V, j = s.scratch.solved.index(t, v);
            const float x = __bfloat162float(s.scratch.solved.hi[j]) + __bfloat162float(s.scratch.solved.lo[j]);
            s.delta.store(t, v, x * expf(s.prefix[valid - 1] - s.prefix[t]));
        }
        __syncthreads();
        const float decay = expf(s.prefix[valid - 1]);
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * WARPS, r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state[j].x[i] *= decay;
            }
            product<C, true, true>(state[j], s.k, s.delta, r, c);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int ti = warp + j * WARPS, r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            if (a.state_out != nullptr) {
                a.state_out[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)] = state[j].x[i];
            }
        }
    }
#else
    GGML_UNUSED_VARS(a);
    NO_DEVICE_CODE;
#endif // defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3))
}

static bool set_shared_memory(int device, const void * kernel, size_t nbytes) {
    ggml_cuda_set_device(device);
    if (nbytes > ggml_cuda_info().devices[device].smpbo) {
        return false;
    }
    const auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, nbytes);
    if (status != cudaSuccess) {
        (void) cudaGetLastError();
    }
    return status == cudaSuccess;
}

template <int C, int V, int BLOCKS = 1> bool init(int device) {
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    static bool           available[GGML_CUDA_MAX_DEVICES] = {};
    std::call_once(once[device], [device] {
        available[device] = set_shared_memory(device, (const void *) gdn_single<C, V, BLOCKS>, sizeof(shared<C, V>));
    });
    return available[device];
}

template <int C, bool BF16> bool init_head(int device) {
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    static bool           available[GGML_CUDA_MAX_DEVICES] = {};
    std::call_once(once[device], [device] {
        available[device] = set_shared_memory(device, (const void *) gdn_head<C, BF16>, sizeof(shared_head<C>));
    });
    return available[device];
}

enum class gdn_path { ar, slice32_one_block, slice32_two_blocks, slice64, whole_head };

// whether four values of q and k can be read at once
static bool is_aligned(const ggml_cuda_gdn_mma_args & a) {
    const size_t nbytes = a.q.bf16 ? sizeof(float4) / 2 : sizeof(float4);
    return ((uintptr_t) a.q.data | (uintptr_t) a.k.data) % nbytes == 0 && (a.sq1 | a.sq2 | a.sq3) % 4 == 0;
}

// measured on DGX Spark and an RTX 5090: 32 tokens take 0.6 of the time of the sequential kernel
static int64_t min_tokens(int cc) {
    return cc >= GGML_CUDA_CC_BLACKWELL && GGML_CUDA_CC_IS_NVIDIA(cc) ? 32 : 64;
}

static gdn_path select_gdn_mma_path(int device, const ggml_cuda_gdn_mma_args & a) {
    GGML_ASSERT(device >= 0 && device < GGML_CUDA_MAX_DEVICES);
    const auto & info = ggml_cuda_info().devices[device];
    if (!a.eligible || a.H_k != 16 || (a.H != 16 && a.H != 32 && a.H != 48 && a.H != 64) || a.n_tokens < min_tokens(info.cc) ||
        a.n_tokens > INT64_MAX - 32 || a.rq3 <= 0 || a.n_seqs <= 0 || a.n_seqs > INT_MAX / (a.H * 4)) {
        return gdn_path::ar;
    }
#ifdef GGML_USE_HIP
    if (!GGML_CUDA_CC_IS_RDNA3_5(info.cc) || a.n_tokens < 2048) {
        return gdn_path::ar;
    }
    return init<16, 64>(device) ? gdn_path::slice64 : gdn_path::ar;
#elif defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(info);
    return gdn_path::ar;
#else
    // Enable only architectures benchmarked for this schedule. MMA support alone does not imply a speedup.
    if (!ampere_mma_available(info.cc) ||
        (info.cc != GGML_CUDA_CC_AMPERE_GA10X && info.cc != GGML_CUDA_CC_ADA_LOVELACE &&
         info.cc != GGML_CUDA_CC_BLACKWELL && info.cc != GGML_CUDA_CC_DGX_SPARK)) {
        return gdn_path::ar;
    }
    // Value splitting pays off when whole heads leave at least half the SMs idle.
    if (a.H * a.n_seqs * 2 <= info.nsm) {
        // A grid that already fits in one wave benefits from a larger register budget.
        if (a.H * a.n_seqs * 4 <= info.nsm) {
            return init<16, 32, 1>(device) ? gdn_path::slice32_one_block : gdn_path::ar;
        }
        return init<16, 32, 2>(device) ? gdn_path::slice32_two_blocks : gdn_path::ar;
    }
    const bool available = is_aligned(a) && (a.q.bf16 ? init_head<32, true>(device) : init_head<32, false>(device));
    return available ? gdn_path::whole_head : gdn_path::ar;
#endif // GGML_USE_HIP
}
}  // namespace
using namespace ggml_cuda_gated_delta_net_mma;

bool ggml_cuda_gdn_mma_supported(int device, const ggml_cuda_gdn_mma_args & a) {
    return select_gdn_mma_path(device, a) != gdn_path::ar;
}

bool ggml_cuda_gdn_mma_supports_bf16(int device, const ggml_cuda_gdn_mma_args & a) {
    return select_gdn_mma_path(device, a) == gdn_path::whole_head;
}

bool ggml_cuda_gdn_mma_launch(int device, const ggml_cuda_gdn_mma_args & a, cudaStream_t stream) {
    const auto path = select_gdn_mma_path(device, a);
    GGML_ASSERT(!(a.q.bf16 || a.dst.bf16) || path == gdn_path::whole_head);
    if (path == gdn_path::ar) {
        return false;
    }
#ifdef GGML_USE_HIP
    gdn_single<16, 64><<<a.H * a.n_seqs * 2, dim3(32, 8), sizeof(shared<16, 64>), stream>>>(a);
#else
    if (path == gdn_path::slice32_two_blocks) {
        gdn_single<16, 32, 2><<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared<16, 32>), stream>>>(a);
    } else if (path == gdn_path::slice32_one_block) {
        gdn_single<16, 32, 1><<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared<16, 32>), stream>>>(a);
    } else {
        const auto kernel = a.q.bf16 ? gdn_head<32, true> : gdn_head<32, false>;
        kernel<<<a.H * a.n_seqs, dim3(32, 8), sizeof(shared_head<32>), stream>>>(a);
    }
#endif // GGML_USE_HIP
    CUDA_CHECK(cudaGetLastError());
    return true;
}
