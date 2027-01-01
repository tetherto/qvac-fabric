#include "common.h"

#ifdef GGML_METAL_HAS_TENSOR

// Prompt scan of the deferred gated delta net (ggml_gated_delta_net_deferred) in blocks of 16 tokens on the matrix units,
// after the block scan of Splash 1.9 (github.com/incoai/splash, Apache-2.0). With S the state before a block, k_t, q_t,
// v_t, b_t (beta) its rows and D(s,t) the product of the decays exp(g) of the tokens s+1..t, the recurrence
//
//   S_t = d_t S_{t-1} + u_t k_t', u_t = b_t (v_t - d_t S_{t-1} k_t), y_t = S_t q_t
//
// is one product [M|O] = S [K'|Q'], a triangular solve that is the same for all 128 rows of a head,
//
//   (1/b + W) u = r, r_t = v_t - D(0,t) M_t, W[t][s] = D(s,t) k_t.k_s (s < t)
//   y_t = D(0,t) O_t + sum_{s<=t} D(s,t) (q_t.k_s) u_s
//
// and one rank-16 update S = D(0,16) S + sum_s D(s,16) u_s k_s'. kernel_gdn_blocks_prep makes the coefficients of the
// solve, kernel_gdn_blocks_scan the products. matmul2d wants half operands: the state, the residuals, the coefficients and
// the updates enter as the sum of two halves (the rows scaled by powers of two first); the keys and queries, which are
// L2-normalized, are rounded to half once, and every product and the solve read the same rounded rows.
//
// The blocks run up to t_base = ntok - min(ntok, K): the state there is the new base, and the last K tokens go one at a
// time as in kernel_gated_delta_net_deferred_scan, which also records them.

// the splits value = half(value) + rest must not be folded
#pragma clang fp reassociate(off)

constant short FC_gdn_blocks_K [[function_constant(FC_GATED_DELTA_NET_DEFERRED + 2)]];

// half rows at half the byte offsets of the f32 ones, see ggml_metal_op::narrow
constant bool FC_gdn_blocks_nin_  [[function_constant(FC_NARROW + 0)]];
constant bool FC_gdn_blocks_nout_ [[function_constant(FC_NARROW + 1)]];
constant bool FC_gdn_blocks_nin  = is_function_constant_defined(FC_gdn_blocks_nin_)  && FC_gdn_blocks_nin_;
constant bool FC_gdn_blocks_nout = is_function_constant_defined(FC_gdn_blocks_nout_) && FC_gdn_blocks_nout_;

// values of q, k and v at the byte offset o of their f32 rows
static inline float4 gdn_in4(device const char * p, uint64_t o) {
    return FC_gdn_blocks_nin ? float4(*(device const half4 *) (p + o/2)) : *(device const float4 *) (p + o);
}

static inline float gdn_in1(device const char * p, uint64_t o) {
    return FC_gdn_blocks_nin ? float(*(device const half *) (p + o/2)) : *(device const float *) (p + o);
}

// value i of the attention output
static inline void gdn_out1(device char * dst, uint64_t i, float v) {
    if (FC_gdn_blocks_nout) {
        ((device half *) dst)[i] = half(clamp(v, -65504.0f, 65504.0f));
    } else {
        ((device float *) dst)[i] = v;
    }
}


#define GDN_B GGML_METAL_GDN_BLOCK

typedef mpp::tensor_ops::matmul2d_descriptor gdn_mm_desc;

// what a head's block solve leaves for the scan
struct gdn_block_sol {
    half   c[2][GDN_B][2*GDN_B]; // [high, low][residual t][update s, decayed to the block's end | output t']
    float4 a[GDN_B/4];           // D(0,t)
    float4 end;                  // x: D(0,16)
};

static_assert(sizeof(gdn_block_sol) == GGML_METAL_GDN_BLOCK_SOL_SIZE, "the size of the solve's scratch");

struct gdn_block_seq {
    int tok0;  // the first token in the sequence axis of the inputs
    int ntok;
    int base;  // the seq's first block in the scratch
};

// the blocks of a seq start at tok0/16 + its index in a ragged batch: disjoint, and at most n_tokens/16 + n_seqs blocks
static inline gdn_block_seq gdn_block_seq_get(constant ggml_metal_kargs_gated_delta_net_deferred & args, device const int * rec_idx, int i) {
    gdn_block_seq res;
    if (args.ragged) {
        device const int * idx = rec_idx + args.n_idx*i;
        res.tok0 = idx[args.n_idx - 2];
        res.ntok = idx[args.n_idx - 1];
        res.base = res.tok0/GDN_B + i;
    } else {
        res.tok0 = 0;
        res.ntok = args.ne22;
        res.base = i*((args.ne22 + GDN_B - 1)/GDN_B);
    }
    return res;
}

// the tokens before the new base
static inline int gdn_block_t_base(constant ggml_metal_kargs_gated_delta_net_deferred & args, int ntok) {
    return ntok <= args.skip_ntok ? 0 : ntok - min(ntok, (int) FC_gdn_blocks_K);
}

// g and beta of a token, activated as in kernel_gated_delta_net_deferred_scan
static inline float2 gdn_block_gates(constant ggml_metal_kargs_gated_delta_net_deferred & args, float gv, float bv, float dt_h, float a_h) {
    if (args.gates) {
        const float x = gv + dt_h;
        gv = ((x > 20.0f) ? x : log(1.0f + exp(x))) * a_h;
        bv = 1.0f/(1.0f + exp(-bv));
    }
    return float2(gv, bv);
}

// grid: (k heads, blocks of the scratch); 4 simdgroups, each solves one of the v heads that share the keys (at most 4)
kernel void kernel_gdn_blocks_prep(
        constant ggml_metal_kargs_gated_delta_net_deferred & args,
        constant int32_t & n_seqs,
        device const char * q,
        device const char * k,
        device const char * g,
        device const char * b,
        device const int  * rec_idx,
        device const float * dt,
        device const float * a,
        device       half * kq_out,
        device       gdn_block_sol * sol_out,
        device const char * v,
        device       half * v_out,
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short B = GDN_B;
    constexpr short D = 128;

    const int hk  = tgpig.x;
    const int blk = tgpig.y;

    // the seq of the block and its first token
    int i3 = -1;
    int t0 = 0;
    int nb = 0;
    gdn_block_seq sq = { 0, 0, 0 };
    if (args.ragged) {
        for (int i = 0; i < n_seqs; ++i) {
            sq = gdn_block_seq_get(args, rec_idx, i);
            const int n = gdn_block_t_base(args, sq.ntok);
            if (blk >= sq.base && blk < sq.base + (n + B - 1)/B) {
                i3 = i;
                t0 = (blk - sq.base)*B;
                nb = min((int) B, n - t0);
                break;
            }
        }
    } else {
        const int per = (args.ne22 + B - 1)/B;
        sq = gdn_block_seq_get(args, rec_idx, blk/per);
        t0 = (blk%per)*B;
        nb = min((int) B, gdn_block_t_base(args, sq.ntok) - t0);
        i3 = nb > 0 ? blk/per : -1;
    }
    if (i3 < 0) {
        return;
    }

    const uint64_t o3 = args.ragged ? 0 : i3;
    const int      tk = sq.tok0 + t0;

    threadgroup half  kq[2*B*D];          // keys, then queries
    threadgroup float4 pr[2][B][B/4];     // k_t.k_s, q_t.k_s
    threadgroup float4 wt[4][2][B][B/4];  // of a v head: the same weighted by D(s,t), 0 past the triangle
    threadgroup float4 en[4][B/4];        // D(s,16)

    // the rows as half, zeros past the block's tokens
    {
        device half4 * out = (device half4 *) (kq_out + ((uint64_t) blk*args.ne11 + hk)*2*B*D);
        FOR_UNROLL (short n = 0; n < 2*B*D/(4*128); ++n) {
            const int  e  = n*128 + tiitg;    // float4 of the 2*B rows
            const int  r  = e/(D/4);
            const int  t  = r%B;
            const bool iq = r >= B;
            half4 val = 0.0h;
            if (t < nb) {
                const uint64_t o = (iq ? o3*args.nb03 + (uint64_t) (tk + t)*args.nb02 + (uint64_t) hk*args.nb01
                                       : o3*args.nb13 + (uint64_t) (tk + t)*args.nb12 + (uint64_t) hk*args.nb11) + 16*(e%(D/4));
                val = half4(gdn_in4(iq ? q : k, o));
            }
            out[e] = val;
            ((threadgroup half4 *) kq)[e] = val;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg < 2) {
        // 16 x 16 products over the 128 dims: element e of a lane is row y + 8*(e/4), column x + e%4
        mpp::tensor_ops::matmul2d<gdn_mm_desc(B, B, D, false, true, false, gdn_mm_desc::mode::multiply), execution_simdgroup> mm;

        auto tA = tensor(kq + sgitg*B*D, extents<int, D, B>(), array<int, 2>{1, D});
        auto tK = tensor(kq,             extents<int, D, B>(), array<int, 2>{1, D});
        auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tK), float>();
        mm.run(tA, tK, cT);

        const short y = (tiisg%8)/2 + 4*(tiisg/16);
        const short x = 4*(tiisg%2) + 8*((tiisg/8)%2);
        FOR_UNROLL (short e = 0; e < 8; ++e) {
            ((threadgroup float *) pr[sgitg][y + 8*(e/4)])[x + e%4] = cT[e];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int rep = args.ne21/args.ne11;
    if (sgitg >= rep) {
        return;
    }
    const int hv = hk + sgitg*args.ne11; // the v heads with this k head: i21 % ne11 == hk

    // half values, by row: a lane of the scan holds 4 tokens of a row, one load instead of 4 scalar ones
    if (FC_gdn_blocks_nin) {
        device half4 * out = (device half4 *) (v_out + (((uint64_t) blk*args.ne21 + hv)*D + 4*tiisg)*B);
        FOR_UNROLL (short t4 = 0; t4 < B/4; ++t4) {
            half4x4 m = half4x4(0.0h);
            FOR_UNROLL (short i = 0; i < 4; ++i) {
                const short t = 4*t4 + i;
                if (t < nb) {
                    m[i] = half4(gdn_in4(v, o3*args.nb23 + (uint64_t) (tk + t)*args.nb22 + (uint64_t) hv*args.nb21 + 16*tiisg));
                }
            }
            m = transpose(m);
            FOR_UNROLL (short i = 0; i < 4; ++i) {
                out[i*(B/4) + t4] = m[i];
            }
        }
    }

    // the decay exp(g) and beta of token tiisg; past the block's tokens nothing decays or writes
    float2 gt = float2(1.0f, 0.0f);
    if (tiisg < nb) {
        const float gv = *(device const float *) (g + o3*args.nb33 + (uint64_t) (tk + tiisg)*args.nb32 + (uint64_t) hv*args.nb31);
        const float bv = *(device const float *) (b + o3*args.nb43 + (uint64_t) (tk + tiisg)*args.nb42 + (uint64_t) hv*args.nb41);
        gt = gdn_block_gates(args, gv, bv, args.gates ? dt[hv] : 0.0f, args.gates ? a[hv] : 0.0f);
        gt.x = exp(gt.x);
    }
    float dc[B];
    float be[B];
    FOR_UNROLL (short t = 0; t < B; ++t) {
        dc[t] = simd_broadcast(gt.x, t);
        be[t] = simd_broadcast(gt.y, t);
    }

    device gdn_block_sol & sol = sol_out[(uint64_t) blk*args.ne21 + hv];

    // lanes 0..15: row t of the weighted k_t.k_s, 16..31: of q_t.k_s
    {
        const short p = tiisg/B;
        const short t = tiisg%B;

        float since = 1.0f; // D(s,t)
        float end   = 1.0f; // D(s,16)
        FOR_UNROLL (short s4 = B/4 - 1; s4 >= 0; --s4) {
            float4 w = pr[p][t][s4];
            float4 e;
            FOR_UNROLL (short i = 3; i >= 0; --i) {
                const short s = 4*s4 + i;
                w[i]  = s <= t ? w[i]*since : 0.0f;
                since = s <= t ? since*dc[s] : since;
                e[i]  = end;
                end  *= dc[s];
            }
            wt[sgitg][p][t][s4] = w;
            if (tiisg == 0) {
                en[sgitg][s4] = e;
            }
        }
        if (tiisg == 0) {
            sol.end = float4(end, 0.0f, 0.0f, 0.0f);
        }

        // D(0,t)
        float at = 1.0f;
        FOR_UNROLL (short s = 0; s < B; ++s) {
            at *= s <= t ? dc[s] : 1.0f;
        }
        if (tiisg < B) {
            ((device float *) sol.a)[tiisg] = at;
        }
    }

    simdgroup_barrier(mem_flags::mem_threadgroup);

    // lane c: the updates and the outputs that a residual of one at token c makes, by forward substitution
    if (tiisg < B) {
        float4 u[B/4];
        float4 o[B/4];
        FOR_UNROLL (short i = 0; i < B/4; ++i) {
            u[i] = 0.0f;
            o[i] = 0.0f;
        }
        FOR_UNROLL (short t = 0; t < B; ++t) {
            float m = 0.0f;
            FOR_UNROLL (short i = 0; i <= t/4; ++i) {
                m += dot(wt[sgitg][0][t][i], u[i]); // u_s = 0 yet for s >= t
            }
            u[t/4][t%4] = be[t]*((t == tiisg ? 1.0f : 0.0f) - m);

            float y = 0.0f;
            FOR_UNROLL (short i = 0; i <= t/4; ++i) {
                y += dot(wt[sgitg][1][t][i], u[i]);
            }
            o[t/4][t%4] = y;
        }
        FOR_UNROLL (short i = 0; i < B/4; ++i) {
            u[i] *= en[sgitg][i];

            const half4 uh = half4(u[i]);
            const half4 oh = half4(o[i]);
            *(device half4 *) &sol.c[0][tiisg][4*i]     = uh;
            *(device half4 *) &sol.c[1][tiisg][4*i]     = half4(u[i] - float4(uh));
            *(device half4 *) &sol.c[0][tiisg][B + 4*i] = oh;
            *(device half4 *) &sol.c[1][tiisg][B + 4*i] = half4(o[i] - float4(oh));
        }
    }
}

// a power of two that brings magnitudes of at most m just below 2^15, and its inverse (finite for m = 0)
static inline float2 gdn_block_scale(float2 m, thread float2 & inv) {
    const uint2 e = clamp(as_type<uint2>(m) >> 23, uint2(15), uint2(254));
    inv = as_type<float2>((e - 14) << 23);
    return as_type<float2>(min(uint2(268) - e, uint2(254)) << 23);
}

// over the four lanes that hold a row
static inline float2 gdn_row_sum(float2 v) {
    v += simd_shuffle_xor(v, 1);
    return v + simd_shuffle_xor(v, 8);
}

static inline float2 gdn_row_max(float2 v) {
    v = max(v, simd_shuffle_xor(v, 1));
    return max(v, simd_shuffle_xor(v, 8));
}

// what the two simdgroups of a threadgroup pass each other: their parts of [M|O] and the values each one read, for two
// blocks in turn (one is read while the other is written)
struct gdn_block_xch {
    float4 v[2][2][32][5];
};

// over the two simdgroups of a threadgroup
static inline float2 gdn_part_sum(float2 v, threadgroup gdn_block_xch & xch, short part, short lane) {
    xch.v[0][part][lane][0].xy = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v += xch.v[0][1 - part][lane][0].xy;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return v;
}

static inline float gdn_max4(float4 v) {
    v = abs(v);
    return max(max(v.x, v.y), max(v.z, v.w));
}

// grid: (16-row groups, v heads, seqs); 2 simdgroups, each carries 16 rows and half of the 128 key columns of a head's
// state in the destinations of matmul2d(16, 32, 16): element 8*h + 4*r + i of tensor n is row y + 8*r, column
// 64*part + 32*n + 16*h + x + i, and the left operands' element 4*r + i is row y + 8*r, input x + i. Halving the columns
// makes the chain of dependent products of a block 16 long instead of 28, which is what counts when the GPU has more cores
// than the op has heads
kernel void kernel_gdn_blocks_scan(
        constant ggml_metal_kargs_gated_delta_net_deferred & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * rec,
        device const int  * rec_idx,
        device       char * dst,
        device       char * dst_fuse,
        device const float * dt,
        device const float * a,
        device       half * kq_in,
        device const gdn_block_sol * sol_in,
        device const half * v_in,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup gdn_block_xch xch;
#define K FC_gdn_blocks_K
    constexpr short B = GDN_B;
    constexpr short D = 128;

    const int i23 = tgpig.z;
    const int i21 = tgpig.y;
    const int rg  = tgpig.x; // 16-row group
    const short part = sgitg; // of the key columns: 64*part ..
    constexpr short NC   = 4;     // 16-column pieces of a part

    const gdn_block_seq sq = gdn_block_seq_get(args, rec_idx, i23);
    const int ntok = sq.ntok;
    if (ntok <= args.skip_ntok) {
        return;
    }

    device const int * idx = rec_idx + args.n_idx*i23;

    const bool tree    = args.n_idx - 2*args.ragged > 3;
    const int  pending = clamp(idx[0], 0, (int) K);
    const int  H       = args.ne21;
    const int  i11     = i21 % args.ne11;
    const int  t_base  = gdn_block_t_base(args, ntok);
    const uint64_t o3  = args.ragged ? 0 : i23;

    const short y   = (tiisg%8)/2 + 4*(tiisg/16);
    const short x   = 4*(tiisg%2) + 8*((tiisg/8)%2);
    const int   i20 = rg*16 + y;      // the lane's rows are i20 and i20 + 8
    const bool  own = x == 0;         // one of the four lanes of a row
    const int   xc  = 64*part + x;    // its first key column

    const float scale = 1.0f/sqrt((float) D);

    // st[r][n]: row i20 + 8*r, columns 16*n + x ..
    float4 st[2][NC];
    {
        device const float * sp = (device const float *) (s + (uint64_t) i23*args.nb53 + (uint64_t) i21*args.nb52);
        FOR_UNROLL (short r = 0; r < 2; ++r) {
            FOR_UNROLL (short n = 0; n < NC; ++n) {
                st[r][n] = *(device const float4 *) (sp + (i20 + 8*r)*D + 16*n + xc);
            }
        }
    }

    device const float * rec_in  = (device const float *) (rec + (uint64_t) idx[1]*args.nb61);
    device       float * rec_out = (device       float *) (rec + (uint64_t) idx[2]*args.nb61);

    // the accepted rows of the previous block, as in the deferred kernel's replay
    for (int pp = 0; pp < pending; ++pp) {
        const int p = tree ? idx[3 + pp] : pp;
        device const float * kp = rec_in + (p*args.ne11 + i11)*D + xc;
        device const float * vp = rec_in + args.rec_v + (p*H + i21)*D + i20;
        const float ge = exp(rec_in[args.rec_g + p*H + i21]);
        const float bp = rec_in[args.rec_b + p*H + i21];

        float4 kk[NC];
        float2 m = 0.0f;
        FOR_UNROLL (short n = 0; n < NC; ++n) {
            kk[n] = *(device const float4 *) (kp + 16*n);
            m += float2(dot(st[0][n], kk[n]), dot(st[1][n], kk[n]));
        }
        const float2 sum = gdn_part_sum(gdn_row_sum(m), xch, part, tiisg);
        const float2 d = (float2(vp[0], vp[8]) - ge*sum)*bp;
        FOR_UNROLL (short n = 0; n < NC; ++n) {
            st[0][n] = st[0][n]*ge + kk[n]*d[0];
            st[1][n] = st[1][n]*ge + kk[n]*d[1];
        }
    }

    const uint64_t o_attn = ((o3*args.ne22 + sq.tok0)*H + i21)*D + i20; // of the attention output, in values
    const uint64_t o_v = o3*args.nb23 + (uint64_t) sq.tok0*args.nb22 + (uint64_t) i21*args.nb21 + i20*sizeof(float);

    if (t_base > 0) {
        mpp::tensor_ops::matmul2d<gdn_mm_desc(B, 2*B, 16, false, true,  false, gdn_mm_desc::mode::multiply),            execution_simdgroup> mm_rd0;
        mpp::tensor_ops::matmul2d<gdn_mm_desc(B, 2*B, 16, false, true,  false, gdn_mm_desc::mode::multiply_accumulate), execution_simdgroup> mm_rd;
        mpp::tensor_ops::matmul2d<gdn_mm_desc(B, 2*B, 16, false, false, false, gdn_mm_desc::mode::multiply),            execution_simdgroup> mm_up0;
        mpp::tensor_ops::matmul2d<gdn_mm_desc(B, 2*B, 16, false, false, false, gdn_mm_desc::mode::multiply_accumulate), execution_simdgroup> mm_up;

        auto lh = mm_rd.get_left_input_cooperative_tensor<half, half, float>();
        auto ll = mm_rd.get_left_input_cooperative_tensor<half, half, float>();
        auto rh = mm_up.get_left_input_cooperative_tensor<half, half, float>();
        auto rl = mm_up.get_left_input_cooperative_tensor<half, half, float>();
        auto uh = mm_up.get_left_input_cooperative_tensor<half, half, float>();
        auto ul = mm_up.get_left_input_cooperative_tensor<half, half, float>();

        // the keys then the queries of 16 columns; the keys of 32 columns; the solve's coefficients
        #define GDN_T_KQ(p) tensor(p, extents<int, 16, 2*B>(), array<int, 2>{1, D})
        #define GDN_T_K(p)  tensor(p, extents<int, 32, B>(),   array<int, 2>{1, D})

        device half * kq0 = kq_in;
        auto s0 = mm_up.get_destination_cooperative_tensor<decltype(uh), decltype(GDN_T_K(kq0)), float>();
        auto s1 = mm_up.get_destination_cooperative_tensor<decltype(uh), decltype(GDN_T_K(kq0)), float>();

        // a cooperative tensor can't be an array element
        #define GDN_EACH(X) X(0, s0) X(1, s1)

        // the rows' scales; bound: at least the largest magnitude of a row
        float2 bound = 0.0f;
        FOR_UNROLL (short n = 0; n < NC; ++n) {
            bound = max(bound, float2(gdn_max4(st[0][n]), gdn_max4(st[1][n])));
        }
        bound = gdn_row_max(bound); // of the part: each scales its own columns

        float2 inv;
        const float2 sc0 = gdn_block_scale(bound, inv);

        #define GDN_LOAD(n, sn) \
            FOR_UNROLL (short e = 0; e < 16; ++e) { \
                sn[e] = st[(e >> 2) & 1][2*n + (e >> 3)][e & 3]*sc0[(e >> 2) & 1]; \
            }
        GDN_EACH(GDN_LOAD)

        for (int t0 = 0; t0 < t_base; t0 += B) {
            const int blk = sq.base + t0/B;

            device half * kq = kq_in + ((uint64_t) blk*args.ne11 + i11)*2*B*D;
            device const gdn_block_sol & sol = sol_in[(uint64_t) blk*H + i21];

            // [M|O] = S [K'|Q']
            auto mo = mm_rd.get_destination_cooperative_tensor<decltype(lh), decltype(GDN_T_KQ(kq)), float>();

            #define GDN_READ(n, sn) \
                FOR_UNROLL (short h = 0; h < 2; ++h) { \
                    FOR_UNROLL (short e = 0; e < 8; ++e) { \
                        const float f = sn[8*h + e]; \
                        const half  hi = half(f); \
                        lh[e] = hi; \
                        ll[e] = half(f - float(hi)); \
                    } \
                    auto tR = GDN_T_KQ(kq + 64*part + 32*n + 16*h); \
                    if (n == 0 && h == 0) { \
                        mm_rd0.run(ll, tR, mo); \
                    } else { \
                        mm_rd.run(ll, tR, mo); \
                    } \
                    mm_rd.run(lh, tR, mo); \
                }
            GDN_EACH(GDN_READ)

            const float4 at = *(device const float4 *) ((device const float *) sol.a + x); // D(0,t) of tokens x ..

            // the residuals and the state's part of the outputs
            float4 out[2];
            float2 rinv;
            {
                threadgroup float4 * xo = xch.v[(t0/B) & 1][part][tiisg];
                threadgroup const float4 * xi = xch.v[(t0/B) & 1][1 - part][tiisg];

                // each simdgroup reads the values of 8 of the 16 rows
                float4 vv = 0.0f;
                if (FC_gdn_blocks_nin) {
                    vv = float4(*(device const half4 *) (v_in + (((uint64_t) blk*H + i21)*D + i20 + 8*part)*B + x));
                } else {
                    FOR_UNROLL (short i = 0; i < 4; ++i) {
                        const int t = t0 + x + i;
                        if (t < t_base) {
                            vv[i] = gdn_in1(v, o_v + (uint64_t) t*args.nb22 + 8*part*sizeof(float));
                        }
                    }
                }

                float4 mr[2];
                FOR_UNROLL (short r = 0; r < 2; ++r) {
                    mr [r] = float4(mo[4*r],     mo[4*r + 1],     mo[4*r + 2],     mo[4*r + 3])*inv[r];
                    out[r] = float4(mo[8 + 4*r], mo[8 + 4*r + 1], mo[8 + 4*r + 2], mo[8 + 4*r + 3])*inv[r];
                    xo[r]     = mr[r];
                    xo[2 + r] = out[r];
                }
                xo[4] = vv;

                threadgroup_barrier(mem_flags::mem_threadgroup);

                float4 res[2];
                FOR_UNROLL (short r = 0; r < 2; ++r) {
                    res[r] = (r == part ? vv : xi[4]) - at*(mr[r] + xi[r]);
                    out[r] = at*(out[r] + xi[2 + r]);
                }
                const float2 rsc = gdn_block_scale(gdn_row_max(float2(gdn_max4(res[0]), gdn_max4(res[1]))), rinv);
                FOR_UNROLL (short r = 0; r < 2; ++r) {
                    const float4 f  = res[r]*rsc[r];
                    const half4  hi = half4(f);
                    const half4  lo = half4(f - float4(hi));
                    FOR_UNROLL (short i = 0; i < 4; ++i) {
                        rh[4*r + i] = hi[i];
                        rl[4*r + i] = lo[i];
                    }
                }
            }

            // [U|Y] = R C
            float4 upd[2];
            {
                auto tCh = tensor((device half *) &sol.c[0][0][0], extents<int, 2*B, B>(), array<int, 2>{1, 2*B});
                auto tCl = tensor((device half *) &sol.c[1][0][0], extents<int, 2*B, B>(), array<int, 2>{1, 2*B});
                auto uy  = mm_up.get_destination_cooperative_tensor<decltype(rh), decltype(tCh), float>();
                mm_up0.run(rl, tCl, uy);
                mm_up .run(rl, tCh, uy);
                mm_up .run(rh, tCl, uy);
                mm_up .run(rh, tCh, uy);

                FOR_UNROLL (short r = 0; r < 2; ++r) {
                    upd[r]  = float4(uy[4*r],     uy[4*r + 1],     uy[4*r + 2],     uy[4*r + 3])*rinv[r];
                    out[r] += float4(uy[8 + 4*r], uy[8 + 4*r + 1], uy[8 + 4*r + 2], uy[8 + 4*r + 3])*rinv[r];
                    FOR_UNROLL (short i = 0; i < 4; ++i) {
                        const int t = t0 + x + i;
                        if (r == part && t < t_base) {
                            gdn_out1(dst, o_attn + (uint64_t) t*H*D + 8*r, out[r][i]*scale);
                        }
                    }
                }
            }

            // S = D(0,16) S + U K, the rows rescaled to the new bound (|k| <= 1)
            const float dend = sol.end.x;
            bound = bound*dend + gdn_row_sum(float2(dot(abs(upd[0]), 1.0f), dot(abs(upd[1]), 1.0f)));

            float2 ninv;
            const float2 nsc  = gdn_block_scale(bound, ninv);
            const float2 keep = dend*(inv*nsc);
            FOR_UNROLL (short r = 0; r < 2; ++r) {
                const float4 f  = upd[r]*nsc[r];
                const half4  hi = half4(f);
                const half4  lo = half4(f - float4(hi));
                FOR_UNROLL (short i = 0; i < 4; ++i) {
                    uh[4*r + i] = hi[i];
                    ul[4*r + i] = lo[i];
                }
            }
            #define GDN_UPDATE(n, sn) \
                { \
                    FOR_UNROLL (short e = 0; e < 16; ++e) { \
                        sn[e] *= keep[(e >> 2) & 1]; \
                    } \
                    auto tK = GDN_T_K(kq + 64*part + 32*n); \
                    mm_up.run(ul, tK, sn); \
                    mm_up.run(uh, tK, sn); \
                }
            GDN_EACH(GDN_UPDATE)

            inv = ninv;
        }

        #define GDN_STORE(n, sn) \
            FOR_UNROLL (short e = 0; e < 16; ++e) { \
                st[(e >> 2) & 1][2*n + (e >> 3)][e & 3] = sn[e]*inv[(e >> 2) & 1]; \
            }
        GDN_EACH(GDN_STORE)

        threadgroup_barrier(mem_flags::mem_threadgroup); // the last block's exchange has been read
    }

    // the new base
    {
        const uint64_t attn_size = (uint64_t) args.ne22*H*D*args.ne23;
        device float * bp = (args.fused ? (device float *) dst_fuse : (device float *) dst + attn_size) + (uint64_t) (i23*H + i21)*D*D;
        FOR_UNROLL (short r = 0; r < 2; ++r) {
            FOR_UNROLL (short n = 0; n < NC; ++n) {
                *(device float4 *) (bp + (i20 + 8*r)*D + 16*n + xc) = st[r][n];
            }
        }
    }

    // the last tokens one at a time, recorded for the replay
    const float dt_h = args.gates ? dt[i21] : 0.0f;
    const float a_h  = args.gates ? a[i21]  : 0.0f;

    for (int t = t_base; t < ntok; ++t) {
        const int rr = t - t_base;
        const uint64_t tk = sq.tok0 + t;

        const uint64_t o_k = o3*args.nb13 + tk*args.nb12 + (uint64_t) i11*args.nb11 + xc*sizeof(float);
        const uint64_t o_q = o3*args.nb03 + tk*args.nb02 + (uint64_t) i11*args.nb01 + xc*sizeof(float);

        const float2 gb = gdn_block_gates(args,
            *(device const float *) (g + o3*args.nb33 + tk*args.nb32 + (uint64_t) i21*args.nb31),
            *(device const float *) (b + o3*args.nb43 + tk*args.nb42 + (uint64_t) i21*args.nb41), dt_h, a_h);
        const float  ge = exp(gb.x);
        const float2 vv = float2(gdn_in1(v, o_v + (uint64_t) t*args.nb22), gdn_in1(v, o_v + (uint64_t) t*args.nb22 + 8*sizeof(float)));

        float4 kk[NC];
        float2 m = 0.0f;
        FOR_UNROLL (short n = 0; n < NC; ++n) {
            kk[n]     = gdn_in4(k, o_k + 16*n*sizeof(float));
            st[0][n] *= ge;
            st[1][n] *= ge;
            m += float2(dot(st[0][n], kk[n]), dot(st[1][n], kk[n]));
        }
        const float2 d = (vv - gdn_part_sum(gdn_row_sum(m), xch, part, tiisg))*gb.y;
        float2 o = 0.0f;
        FOR_UNROLL (short n = 0; n < NC; ++n) {
            const float4 qq = gdn_in4(q, o_q + 16*n*sizeof(float));
            st[0][n] = fma(kk[n], d[0], st[0][n]);
            st[1][n] = fma(kk[n], d[1], st[1][n]);
            o += float2(dot(st[0][n], qq), dot(st[1][n], qq));
        }
        o = gdn_part_sum(gdn_row_sum(o), xch, part, tiisg)*scale;

        if (own && part == 0) {
            gdn_out1(dst, o_attn + (uint64_t) t*H*D,     o[0]);
            gdn_out1(dst, o_attn + (uint64_t) t*H*D + 8, o[1]);

            device float * rv = rec_out + args.rec_v + (rr*H + i21)*D + i20;
            rv[0] = vv[0];
            rv[8] = vv[1];
        }
        if (rg == 0 && i21 < args.ne11 && y == 0) {
            FOR_UNROLL (short n = 0; n < NC; ++n) {
                *(device float4 *) (rec_out + (rr*args.ne11 + i21)*D + 16*n + xc) = kk[n];
            }
        }
        if (rg == 0 && part == 0 && tiisg == 0) {
            rec_out[args.rec_g + rr*H + i21] = gb.x;
            rec_out[args.rec_b + rr*H + i21] = gb.y;
        }
    }
#undef K
}

#endif // GGML_METAL_HAS_TENSOR
