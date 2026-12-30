#include "common.h"

#ifdef GGML_METAL_HAS_TENSOR

constant bool FC_flash_attn_ext_tensor_has_mask  [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 0)]];
constant bool FC_flash_attn_ext_tensor_has_sinks [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 1)]];
constant bool FC_flash_attn_ext_tensor_has_bias  [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 2)]];
constant bool FC_flash_attn_ext_tensor_has_scap  [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 3)]];
constant bool FC_flash_attn_ext_tensor_has_indexed_bias [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 4)]];

// ref: https://arxiv.org/pdf/2307.08691.pdf
template<
    typename T,                                 // Q, K, V and P types
    typename T4,
    short DK,                                   // K head size
    short DV,                                   // V head size
    short Q   = OP_FLASH_ATTN_EXT_TENSOR_NQPSG, // queries per threadgroup
    short C   = OP_FLASH_ATTN_EXT_TENSOR_NCPSG, // cache items per threadgroup
    short NSG = OP_FLASH_ATTN_EXT_TENSOR_NSG>   // number of simd groups
kernel void kernel_flash_attn_ext_tensor(
        constant ggml_metal_kargs_flash_attn_ext & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * sinks,
        device const char * blk,
        device       char * dst,
        device const float * bias_table,
        device const int   * bias_indices,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NT = NW*NSG;
    constexpr short NQ = Q/NSG;
    constexpr short NC = C/NW; // columns per thread

    static_assert(DK % 4 == 0,  "DK must be divisible by 4");
    static_assert(Q % NSG == 0, "Q must be divisible by NSG");
    static_assert(C % NW == 0,  "C must be divisible by NW");

    const int iq3 = tgpig[2];
    const int iq2 = tgpig[1];
    const int iq1 = tgpig[0]*Q;

    const short tiitg = sgitg*NW + tiisg;

    threadgroup T     * sq = (threadgroup T     *) shmem;       // [Q, DK] queries
    threadgroup float * ss = (threadgroup float *) (sq + Q*DK); // [Q, C]  scores
    threadgroup T     * sp = (threadgroup T     *) (ss + Q*C);  // [Q, C]  probabilities
    threadgroup float * sr = (threadgroup float *) (sp + Q*C);  // [Q]     per-row scale of O
    threadgroup int   * sf = (threadgroup int   *) (sr + Q);    // [1]     last iteration (ic0 + 1) that rescaled O

    q += iq1*args.nb01 + iq2*args.nb02 + iq3*args.nb03;

    {
        const int ikv2 = iq2/(args.ne02/args.ne_12_2);
        const int ikv3 = iq3/(args.ne03/args.ne_12_3);

        k += ikv2*args.nb12 + ikv3*args.nb13;
        v += ikv2*args.nb22 + ikv3*args.nb23;
    }

    // with softcap the scale is small (scale/softcap), so it is applied to the scores to keep the precision of Q
    const float qscale = FC_flash_attn_ext_tensor_has_scap ? 1.0f : args.scale;

    // load the queries, with the scale folded in
    for (int i = tiitg; i < Q*DK/4; i += NT) {
        const int j = i/(DK/4);

        float4 q4 = 0.0f;
        if (iq1 + j < args.ne01) {
            q4 = ((device const float4 *) (q + j*args.nb01))[i%(DK/4)];
        }

        ((threadgroup T4 *) sq)[i] = (T4) (q4*qscale);
    }

    device const half * pm[NQ];

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        const short j = jj*NSG + sgitg;

        pm[jj] = (device const half *) (mask + (iq1 + j)*args.nb31 + (iq2%args.ne32)*args.nb32 + (iq3%args.ne33)*args.nb33);
    }

    {
        const int nblk1 = (args.ne01 + Q - 1)/Q;
        const int nblk0 = (args.ne11 + C - 1)/C;

        blk += (((iq3%args.ne33)*args.ne32 + (iq2%args.ne32))*nblk1 + iq1/Q)*nblk0;
    }

    float M[NQ];
    float S[NQ];

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        M[jj] = -FLT_MAX/2;
        S[jj] = 0.0f;
    }

    float slope = 1.0f;

    // ALiBi
    if (FC_flash_attn_ext_tensor_has_bias) {
        const short h = iq2;

        const float base = h < args.n_head_log2 ? args.m0 : args.m1;
        const short exph = h < args.n_head_log2 ? h + 1 : 2*(h - args.n_head_log2) + 1;

        slope = pow(base, exph);
    }

    const int sk = args.ns10;
    const int sv = args.ns20;

    auto tq = tensor(sq, dextents<int32_t, 2>(DK, Q));
    auto ts = tensor(ss, dextents<int32_t, 2>(C,  Q));
    auto tp = tensor(sp, dextents<int32_t, 2>(C,  Q));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(Q, C, DK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<NSG>> mm_qk;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(Q, DV, C, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<NSG>> mm_pv;

    auto tv0 = tensor((device T *) v, dextents<int32_t, 2>(DV, C), array<int, 2>({1, sv}));

    // the O matrix from the paper
    auto co = mm_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();

    FOR_UNROLL (short i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            co[i] = 0.0f;
        }
    }

    if (tiitg == 0) {
        sf[0] = 0;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // the host guarantees ne11 % C == 0
    for (int ic0 = 0, ic = 0; ic < args.ne11; ++ic0, ic += C) {
        char blk_cur = 1;

        if (FC_flash_attn_ext_tensor_has_mask) {
            blk_cur = blk[ic0];

            if (blk_cur == 0) {
                continue;
            }
        }

        // Q*K^T
        {
            auto tk = tensor((device T *) (k + (uint64_t) ic*args.nb11), dextents<int32_t, 2>(DK, C), array<int, 2>({1, sk}));

            mm_qk.run(tq, tk, ts);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // online softmax
        FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
            const short j = jj*NSG + sgitg;

            float s[NC];

            FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                s[ii] = ss[j*C + ii*NW + tiisg];
            }

            if (FC_flash_attn_ext_tensor_has_scap) {
                FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                    s[ii] = args.logit_softcap*precise::tanh(s[ii]*args.scale);
                }
            }

            if (FC_flash_attn_ext_tensor_has_mask && (blk_cur != 2 || FC_flash_attn_ext_tensor_has_indexed_bias) && iq1 + j < args.ne31) {
                const int64_t flat_q = (int64_t) iq3*args.ne01 + (iq1 + j);

                FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                    const int key = ic + ii*NW + tiisg;

                    half m = blk_cur == 2 ? 0.0h : pm[jj][key];
                    if (FC_flash_attn_ext_tensor_has_indexed_bias && iq1 + j < args.ne01 && key < args.ne11) {
                        m = fa_add_indexed_bias(m, bias_table, bias_indices, flat_q, iq2, key, args.bias_n_bins, args.bias_n_keys, args.bias_query_stride);
                    }
                    s[ii] += slope*(float) m;
                }
            }

            float m = M[jj];

            FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                m = max(m, s[ii]);
            }

            m = simd_max(m);

            // lazy rescaling: move the running max only when it grows by more than 8 (e^8 fits in half)
            float ms = 1.0f;

            if (m > M[jj] + 8.0f) {
                ms    = exp(M[jj] - m);
                M[jj] = m;

                if (tiisg == 0) {
                    sf[0] = ic0 + 1;
                }
            }

            float sum = 0.0f;

            FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                // the sum uses the same rounded values as P*V
                const T p = (T) exp(s[ii] - M[jj]);

                sp[j*C + ii*NW + tiisg] = p;

                sum += (float) p;
            }

            S[jj] = S[jj]*ms + simd_sum(sum);

            if (tiisg == 0) {
                sr[j] = ms;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O = diag(ms)*O + P*V
        if (sf[0] == ic0 + 1) {
            FOR_UNROLL (short i = 0; i < co.get_capacity(); ++i) {
                if (co.is_valid_element(i)) {
                    co[i] *= sr[co.get_multidimensional_index(i)[1]];
                }
            }
        }

        {
            auto tv = tensor((device T *) (v + (uint64_t) ic*args.nb21), dextents<int32_t, 2>(DV, C), array<int, 2>({1, sv}));

            mm_pv.run(tp, tv, co);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        const short j = jj*NSG + sgitg;

        // the sink only adds to the denominator - its rescale of O is folded into the final scale
        float ms = 1.0f;

        if (FC_flash_attn_ext_tensor_has_sinks) {
            const float s = ((device const float *) sinks)[iq2];
            const float m = max(M[jj], s);

            ms = exp(M[jj] - m);

            S[jj] = S[jj]*ms + exp(s - m);
        }

        if (tiisg == 0) {
            sr[j] = S[jj] == 0.0f ? 0.0f : ms/S[jj];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL (short i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            co[i] *= sr[co.get_multidimensional_index(i)[1]];
        }
    }

    // store to global memory - rows past ne01 are clipped by the tensor extents
    device float * pdst = (device float *) dst + ((uint64_t) iq3*args.ne2*args.ne1 + iq2 + (uint64_t) iq1*args.ne1)*DV;

    auto td = tensor(pdst, dextents<int32_t, 2>(DV, args.ne01 - iq1), array<int, 2>({1, args.ne1*DV}));

    co.store(td);
}

typedef decltype(kernel_flash_attn_ext_tensor<half, half4, 64, 64>) flash_attn_ext_tensor_t;

template [[host_name("kernel_flash_attn_ext_tensor_f16_dk64_dv64"  )]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, half4, 64,  64>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk128_dv128")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, half4, 128, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk192_dv128")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, half4, 192, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk256_dv256")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, half4, 256, 256>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk512_dv512")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, half4, 512, 512, OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk576_dv512")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, half4, 576, 512, OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE>;

template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk64_dv64"  )]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, bfloat4, 64,  64>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk128_dv128")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, bfloat4, 128, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk192_dv128")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, bfloat4, 192, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk256_dv256")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, bfloat4, 256, 256>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk512_dv512")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, bfloat4, 512, 512, OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk576_dv512")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, bfloat4, 576, 512, OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE>;

constant int32_t FC_flash_attn_ext_rows_tensor_nwg [[function_constant(FC_FLASH_ATTN_EXT_ROWS_TENSOR + 0)]];

// FA over kv_rows lists (ggml_flash_attn_ext_rows) on the matrix units. a threadgroup takes the GQA query heads of one
// KV head for NRT query rows of a list slice: these M = NRT*GQA fused rows (row j, head h at j*GQA + h) share every
// K/V row of the list, so a step gathers its C rows once into threadgroup memory, the K rows for Q*K^T, then the V rows
// in their place for P*V. workgroup iwg takes the steps iwg, iwg + NWG, ... so that the live part of a padded list
// spreads over all of them. each writes its unnormalized O and its S and M per fused row to the temp buffer; a
// workgroup that attended nothing writes S = 0 only (kernel_flash_attn_ext_rows_reduce)
// grid: (NWG, ne01/NRT row blocks * KV heads, slices)
template<
    short DK,
    short DV,
    short NRT, // query rows of a threadgroup
    short GQA, // query heads per KV head
    short C   = OP_FLASH_ATTN_EXT_ROWS_TENSOR_C,
    short NSG = OP_FLASH_ATTN_EXT_ROWS_TENSOR_NSG>
kernel void kernel_flash_attn_ext_rows_tensor(
        constant ggml_metal_kargs_flash_attn_ext_vec & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * rows,
        device       char * tmp,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short M  = NRT*GQA;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NT = NW*NSG;
    constexpr short NQ = M/NSG; // fused rows of a simdgroup in the softmax
    constexpr short NC = C/NW;  // columns of a thread in the softmax
    constexpr short DS = DK > DV ? DK : DV;
    constexpr short NGK = C*(DK/8)/NT; // 16-byte K loads of a thread a step
    constexpr short NGV = C*(DV/8)/NT;

    static_assert(C*(DK/8) % NT == 0 && C*(DV/8) % NT == 0, "a step's rows split evenly over the threads");
    static_assert(M % NSG == 0, "M must be divisible by NSG");
    static_assert(C % NW == 0,  "C must be divisible by NW");
    static_assert(DK % 8 == 0 && DV % 8 == 0, "rows are gathered 16 bytes at a time");

    const int NWG = FC_flash_attn_ext_rows_tensor_nwg;

    const int nrb = args.ne01/NRT;

    const int iwg = tgpig[0];
    const int ikv = tgpig[1]/nrb;
    const int irb = tgpig[1]%nrb;
    const int iq3 = tgpig[2];

    threadgroup half  * sq = (threadgroup half  *) shmem;       // [M, DK] queries
    threadgroup half  * sk = sq + M*DK;                          // [C, DS] the step's K rows, then its V rows
    threadgroup float * ss = (threadgroup float *) (sk + C*DS);  // [M, C]  scores
    threadgroup half  * sp = (threadgroup half  *) (ss + M*C);   // [M, C]  probabilities
    threadgroup half  * sm = sp + M*C;                           // [NRT, C] masks of the step
    threadgroup int   * si = (threadgroup int   *) (sm + NRT*C); // [C]     cells of the step
    threadgroup float * sr = (threadgroup float *) (si + C);     // [M]     per-row scale of O
    threadgroup int   * sf = (threadgroup int   *) (sr + M);     // [NSG]   last step (ic0 + 1) a simdgroup rescaled O

    static_assert(NSG*sizeof(int) <= 16, "the rescale flags fit the 16 bytes the host reserves");

    // the queries with the scale folded in
    for (int i = tiitg; i < M*DK/4; i += NT) {
        const int f = i/(DK/4);
        const int j = irb*NRT + f/GQA;

        const float4 q4 = ((device const float4 *) (q + j*args.nb01 + (ikv*GQA + f%GQA)*args.nb02 + iq3*args.nb03))[i%(DK/4)];

        ((threadgroup half4 *) sq)[i] = (half4) (q4*args.scale);
    }

    if (tiitg < NSG) {
        sf[tiitg] = 0;
    }

    device const int  * list = (device const int *) rows + (int64_t)(iq3%args.ne33)*args.ne11;
    device const char * pm   = mask + (irb*NRT)*args.nb31 + (iq3%args.ne33)*args.nb33;

    k += ikv*args.nb12;
    v += ikv*args.nb22;

    auto tq = tensor(sq, dextents<int32_t, 2>(DK, M));
    auto tk = tensor(sk, dextents<int32_t, 2>(DK, C));
    auto tv = tensor(sk, dextents<int32_t, 2>(DV, C));
    auto ts = tensor(ss, dextents<int32_t, 2>(C,  M));
    auto tp = tensor(sp, dextents<int32_t, 2>(C,  M));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(M, C, DK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<NSG>> mm_qk;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(M, DV, C, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<NSG>> mm_pv;

    // the O matrix from the paper
    auto co = mm_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv), float>();

    FOR_UNROLL (short i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            co[i] = 0.0f;
        }
    }

    float Mr[NQ];
    float Sr[NQ];

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        Mr[jj] = -FLT_MAX/2;
        Sr[jj] = 0.0f;
    }

    bool live = false; // a step of this workgroup was attended

    const int n_steps = args.ne11/C;

    for (int ic0 = iwg; ic0 < n_steps; ic0 += NWG) {
        const int ic = ic0*C;

        // the readers of the previous step's cells, masks and stage are done
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int i = tiitg; i < C; i += NT) {
            si[i] = list[ic + i];
        }
        for (int i = tiitg; i < NRT*C; i += NT) {
            sm[i] = ((device const half *) (pm + (i/C)*args.nb31))[ic + i%C];
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // skip a step that no row attends: each simdgroup reads all the masks, so they all skip together
        {
            bool any = false;
            for (int i = tiisg; i < NRT*C; i += NW) {
                any = any || sm[i] != -INFINITY;
            }
            if (!simd_any(any)) {
                continue;
            }
        }

        live = true;

        // the K rows, 16 bytes a thread; padding (-1) gathers zeros. all the cells, then all the loads, then all the
        // stores: a store to the stage between them would order each load after the previous one
        {
            int   cg[NGK];
            uint4 xg[NGK];

            FOR_UNROLL (short g = 0; g < NGK; ++g) {
                cg[g] = si[(g*NT + tiitg)/(DK/8)];
            }
            FOR_UNROLL (short g = 0; g < NGK; ++g) {
                xg[g] = cg[g] >= 0 ? ((device const uint4 *) (k + (uint64_t) cg[g]*args.nb11))[(g*NT + tiitg)%(DK/8)] : uint4(0);
            }
            FOR_UNROLL (short g = 0; g < NGK; ++g) {
                ((threadgroup uint4 *) sk)[g*NT + tiitg] = xg[g];
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        mm_qk.run(tq, tk, ts);

        // the scores are written and the stage is free for the V rows
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // the V rows: loaded before the softmax, stored after it
        uint4 xv[NGV];
        {
            int cg[NGV];

            FOR_UNROLL (short g = 0; g < NGV; ++g) {
                cg[g] = si[(g*NT + tiitg)/(DV/8)];
            }
            FOR_UNROLL (short g = 0; g < NGV; ++g) {
                xv[g] = cg[g] >= 0 ? ((device const uint4 *) (v + (uint64_t) cg[g]*args.nb21))[(g*NT + tiitg)%(DV/8)] : uint4(0);
            }
        }

        // online softmax
        FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
            const short f = jj*NSG + sgitg;
            const short j = f/GQA;

            float s[NC];

            FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                s[ii] = ss[f*C + ii*NW + tiisg] + (float) sm[j*C + ii*NW + tiisg];
            }

            float m = Mr[jj];

            FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                m = max(m, s[ii]);
            }

            m = simd_max(m);

            // lazy rescaling, as in kernel_flash_attn_ext_tensor
            float ms = 1.0f;

            if (m > Mr[jj] + 8.0f) {
                ms     = exp(Mr[jj] - m);
                Mr[jj] = m;

                // a flag per simdgroup, read by all of them after the barrier below
                if (tiisg == 0) {
                    sf[sgitg] = ic0 + 1;
                }
            }

            float sum = 0.0f;

            FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                // the sum uses the same rounded values as P*V
                const half p = (half) exp(s[ii] - Mr[jj]);

                sp[f*C + ii*NW + tiisg] = p;

                sum += (float) p;
            }

            Sr[jj] = Sr[jj]*ms + simd_sum(sum);

            if (tiisg == 0) {
                sr[f] = ms;
            }
        }

        FOR_UNROLL (short g = 0; g < NGV; ++g) {
            ((threadgroup uint4 *) sk)[g*NT + tiitg] = xv[g];
        }

        // the probabilities, the scales and the V rows are written
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool rescale = false;
        FOR_UNROLL (short i = 0; i < NSG; ++i) {
            rescale = rescale || sf[i] == ic0 + 1;
        }

        if (rescale) {
            FOR_UNROLL (short i = 0; i < co.get_capacity(); ++i) {
                if (co.is_valid_element(i)) {
                    co[i] *= sr[co.get_multidimensional_index(i)[1]];
                }
            }
        }

        mm_pv.run(tp, tv, co);
    }

    // the partials of the fused rows: O [nrows, NWG, DV], then S and M [nrows, NWG, 2]. fused row j*GQA + h of a slice
    // and KV head is at ((iq3*n_kv + ikv)*ne01*GQA + j*GQA + h
    const int64_t nrows = (int64_t) args.ne1*args.ne2*args.ne3;
    const int64_t prow0 = ((int64_t) iq3*args.ne_12_2 + ikv)*args.ne01*GQA + irb*M;

    device float * to = (device float *) tmp;
    device float * ts2 = (device float *) tmp + nrows*NWG*DV;

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        const short f = jj*NSG + sgitg;

        if (tiisg == 0) {
            ts2[((prow0 + f)*NWG + iwg)*2 + 0] = Sr[jj];
            ts2[((prow0 + f)*NWG + iwg)*2 + 1] = Mr[jj];
        }
    }

    if (live) {
        auto td = tensor(to + (prow0*NWG + iwg)*DV, dextents<int32_t, 2>(DV, M), array<int, 2>({1, NWG*DV}));

        co.store(td);
    }
}

typedef decltype(kernel_flash_attn_ext_rows_tensor<256, 256, 1, 8>) flash_attn_ext_rows_tensor_t;

template [[host_name("kernel_flash_attn_ext_rows_tensor_f16_dk256_dv256_r1_g8")]] kernel flash_attn_ext_rows_tensor_t kernel_flash_attn_ext_rows_tensor<256, 256, 1, 8>;
template [[host_name("kernel_flash_attn_ext_rows_tensor_f16_dk256_dv256_r2_g8")]] kernel flash_attn_ext_rows_tensor_t kernel_flash_attn_ext_rows_tensor<256, 256, 2, 8>;
template [[host_name("kernel_flash_attn_ext_rows_tensor_f16_dk128_dv128_r1_g8")]] kernel flash_attn_ext_rows_tensor_t kernel_flash_attn_ext_rows_tensor<128, 128, 1, 8>;
template [[host_name("kernel_flash_attn_ext_rows_tensor_f16_dk128_dv128_r2_g8")]] kernel flash_attn_ext_rows_tensor_t kernel_flash_attn_ext_rows_tensor<128, 128, 2, 8>;

// the output as half rows for the gate made with the projection's int8 tiles (ggml_metal_op::narrow)
constant bool FC_fa_rows_prompt_nout_ [[function_constant(FC_NARROW + 1)]];
constant bool FC_fa_rows_prompt_nout = is_function_constant_defined(FC_fa_rows_prompt_nout_) && FC_fa_rows_prompt_nout_;

// kernel_flash_attn_ext_rows_tensor for a prompt: lists of 4 query rows, a threadgroup the 8 query heads of one KV head for
// a whole list (32 fused rows, row j and head h at 8 j + h). After Splash's sparse chunk tile (Splash,
// runtime/metal/kernels/common/sparse_chunk_tile.h, Apache License 2.0): a step takes 128 cells, simdgroup s scores cells
// 16 s.. with their keys loaded into its registers, the weights go through threadgroup memory, and simdgroup s sums the
// value columns 32 s.. of all 128. Two barriers a step. lane l has the scores of rows y + 8 r at cells x..x + 3 of its 16,
// x = 4 (l&1) + 8 (l>>3&1), y = (l>>1&3) + 4 (l>>4&1): head y of query row r. The attention gate stays
// its own op: made at the end of this kernel it ran 20 times slower (M5 Ultra)
// grid: (KV heads, slices)
kernel void kernel_flash_attn_ext_rows_prompt(
        constant ggml_metal_kargs_flash_attn_ext_rows_prompt & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const int  * rows,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NR  = 4;
    constexpr short GQA = 8;
    constexpr short M   = NR*GQA;
    constexpr short D   = 256;
    constexpr short C   = 128;
    constexpr short NSG = D/32;
    constexpr short NT  = NSG*32;

    const int ikv = tgpig[0];
    const int iq3 = tgpig[1];

    threadgroup half  * sq = (threadgroup half  *) shmem;  // [M, D] queries
    threadgroup half  * sp = sq + M*D;                      // [M, C] weights
    threadgroup float * sm = (threadgroup float *) (sp + M*C); // [NSG, M] row maxima, then row sums

    // the queries with the scale folded in
    for (short i = tiitg; i < M*D/4; i += NT) {
        const short f = i/(D/4);

        const float4 q4 = ((device const float4 *) (q + (f/GQA)*args.nb01 + (ikv*GQA + f%GQA)*args.nb02 + iq3*args.nb03))[i%(D/4)];

        ((threadgroup half4 *) sq)[i] = (half4) (q4*args.scale);
    }

    device const int * list = rows + (int64_t) (iq3%args.ne33)*args.ne11;

    k += ikv*args.nb12;
    v += ikv*args.nb22;

    // the cells up to the last live one: the padding follows it
    int n_live = 0;
    for (int i = tiitg; i < args.ne11; i += NT) {
        n_live = list[i] >= 0 ? i + 1 : n_live;
    }
    n_live = simd_max(n_live);
    if (tiisg == 0) {
        ((threadgroup int *) sm)[sgitg] = n_live;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL (short i = 0; i < NSG; ++i) {
        n_live = max(n_live, ((threadgroup const int *) sm)[i]);
    }

    // the maxima are written before the first barrier of the loop
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short x = 4*(tiisg & 1) + 8*((tiisg >> 3) & 1);
    const short y = ((tiisg >> 1) & 3) + 4*((tiisg >> 4) & 1);

    device const half * pm[NR];
    FOR_UNROLL (short r = 0; r < NR; ++r) {
        pm[r] = (device const half *) (mask + r*args.nb31 + (iq3%args.ne33)*args.nb33) + sgitg*16 + x;
    }

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(M, 16, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroup> mm_qk;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(M, 32, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroup> mm_pv;

    auto tq0 = tensor(sq, extents<int32_t, 32, M>(), array<int, 2>({1, D}));
    auto tp0 = tensor(sp, extents<int32_t, 32, M>(), array<int, 2>({1, C}));

    auto ck = mm_qk.template get_right_input_cooperative_tensor<half, half, float>();
    auto cv = mm_pv.template get_right_input_cooperative_tensor<half, half, float>();
    auto cs = mm_qk.template get_destination_cooperative_tensor<decltype(tq0), decltype(ck), float>();
    auto co = mm_pv.template get_destination_cooperative_tensor<decltype(tp0), decltype(cv), float>();

    FOR_UNROLL (short i = 0; i < 32; ++i) {
        co[i] = 0.0f;
    }

    float4 Mr = -FLT_MAX/2; // the running maximum of the lane's rows y + 8 r
    float4 Sr = 0.0f;       // the lane's part of their sums

    for (int ic = 0; ic < n_live; ic += C) {
        FOR_UNROLL (short i = 0; i < 16; ++i) {
            cs[i] = 0.0f;
        }

        {
            device const int * cells = list + ic + sgitg*16 + y;

            const int c0 = cells[0];
            const int c1 = cells[8];

            device const half * k0 = (device const half *) (k + (uint64_t) max(c0, 0)*args.nb11) + x;
            device const half * k1 = (device const half *) (k + (uint64_t) max(c1, 0)*args.nb11) + x;

            for (short d = 0; d < D; d += 32) {
                FOR_UNROLL (short t = 0; t < 2; ++t) {
                    const half4 a = c0 >= 0 ? *(device const half4 *) (k0 + d + 16*t) : half4(0.0h);
                    const half4 b = c1 >= 0 ? *(device const half4 *) (k1 + d + 16*t) : half4(0.0h);
                    FOR_UNROLL (short i = 0; i < 4; ++i) {
                        ck[8*t + i]     = a[i];
                        ck[8*t + 4 + i] = b[i];
                    }
                }

                auto tq = tensor(sq + d, extents<int32_t, 32, M>(), array<int, 2>({1, D}));

                mm_qk.run(tq, ck, cs);
            }
        }

        float4 s[NR];
        FOR_UNROLL (short r = 0; r < NR; ++r) {
            s[r] = float4(cs[4*r + 0], cs[4*r + 1], cs[4*r + 2], cs[4*r + 3]) + float4(*(device const half4 *) (pm[r] + ic));

            float m = max(max(s[r].x, s[r].y), max(s[r].z, s[r].w));
            m = max(m, simd_shuffle_xor(m, 1));
            m = max(m, simd_shuffle_xor(m, 8));
            if (x == 0) {
                sm[sgitg*M + y + 8*r] = m;
            }
        }

        // the maxima are written, and the weights of the previous step read
        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (short r = 0; r < NR; ++r) {
            float m = -INFINITY;
            FOR_UNROLL (short i = 0; i < NSG; ++i) {
                m = max(m, sm[i*M + y + 8*r]);
            }

            // lazy rescaling, as in kernel_flash_attn_ext_tensor
            float ms = 1.0f;
            if (m > Mr[r] + 8.0f) {
                ms    = exp(Mr[r] - m);
                Mr[r] = m;
            }

            const half4 p = (half4) exp(s[r] - Mr[r]);

            *(threadgroup half4 *) (sp + (y + 8*r)*C + sgitg*16 + x) = p;

            Sr[r] = Sr[r]*ms + (float) p.x + (float) p.y + (float) p.z + (float) p.w;

            // the lane's output rows are the same y + 8 r: elements 4 (g + 2 h) .. of co are row y + 8 (g&1) + 16 (g>>1)
            // (g in 0, 1, 4, 5 for r) and columns x + 16 h
            FOR_UNROLL (short h = 0; h < 2; ++h) {
                const short e0 = 4*((r & 1) + 4*(r >> 1) + 2*h);
                FOR_UNROLL (short e = 0; e < 4; ++e) {
                    co[e0 + e] *= ms;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (short c = 0; c < C && ic + c < n_live; c += 32) {
            // cv has the layout of co, its rows the cells
            FOR_UNROLL (short r = 0; r < 4; ++r) {
                const int cell = list[ic + c + y + 8*r];

                device const half * vp = (device const half *) (v + (uint64_t) max(cell, 0)*args.nb21) + sgitg*32 + x;

                FOR_UNROLL (short h = 0; h < 2; ++h) {
                    const half4 a = cell >= 0 ? *(device const half4 *) (vp + 16*h) : half4(0.0h);
                    const short e0 = 4*((r & 1) + 4*(r >> 1) + 2*h);
                    FOR_UNROLL (short e = 0; e < 4; ++e) {
                        cv[e0 + e] = a[e];
                    }
                }
            }

            auto tp = tensor(sp + c, extents<int32_t, 32, M>(), array<int, 2>({1, C}));

            mm_pv.run(tp, cv, co);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL (short r = 0; r < NR; ++r) {
        float t = Sr[r];
        t += simd_shuffle_xor(t, 1);
        t += simd_shuffle_xor(t, 8);
        if (x == 0) {
            sm[sgitg*M + y + 8*r] = t;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL (short i = 0; i < 32; i += 4) {
        const auto at = co.get_multidimensional_index(i);

        const short f = at[1];
        const short d = at[0];

        float t = 0.0f;
        FOR_UNROLL (short g = 0; g < NSG; ++g) {
            t += sm[g*M + f];
        }

        const float ti = t == 0.0f ? 0.0f : 1.0f/t;

        const float4 o = float4(co[i], co[i + 1], co[i + 2], co[i + 3])*ti;

        const int     tok = iq3*NR + f/GQA;
        const int     h   = ikv*GQA + f%GQA;
        const int64_t at4 = (((int64_t) tok*args.ne02 + h)*D + sgitg*32 + d)/4;

        if (FC_fa_rows_prompt_nout) {
            ((device half4 *) dst)[at4] = half4(o);
        } else {
            ((device float4 *) dst)[at4] = o;
        }
    }
}

constant int32_t FC_flash_attn_ext_rows_reduce_dv   [[function_constant(FC_FLASH_ATTN_EXT_ROWS_TENSOR + 1)]];
constant int32_t FC_flash_attn_ext_rows_reduce_nwg  [[function_constant(FC_FLASH_ATTN_EXT_ROWS_TENSOR + 2)]];
// the attention gate, as in kernel_flash_attn_ext_vec_reduce
constant bool    FC_flash_attn_ext_rows_reduce_gate [[function_constant(FC_FLASH_ATTN_EXT_ROWS_TENSOR + 3)]];

// combines the workgroups of kernel_flash_attn_ext_rows_tensor: a threadgroup per output row, a thread per 4 values. a
// workgroup with S == 0 attended nothing of the row and may not have written its O
kernel void kernel_flash_attn_ext_rows_reduce(
        constant ggml_metal_kargs_flash_attn_ext_rows_reduce & args,
        device const char * htmp,
        device       char * dst,
        device const char * gate,
        device       char * out,
        uint   tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    const int DV  = FC_flash_attn_ext_rows_reduce_dv;
    const int NWG = FC_flash_attn_ext_rows_reduce_nwg;
    const int DV4 = DV/4;

    const int rid = tgpig;
    const int iq2 = rid % args.ne02;
    const int tok = rid / args.ne02;
    const int j   = tok % args.ne01;
    const int iq3 = tok / args.ne01;

    const int64_t prow = ((int64_t) iq3*(args.ne02/args.gqa) + iq2/args.gqa)*args.ne01*args.gqa + j*args.gqa + iq2%args.gqa;

    device const float  * st = (device const float  *) htmp + (int64_t) args.nrows*NWG*DV + prow*NWG*2;
    device const float4 * h4 = (device const float4 *) htmp + prow*NWG*DV4;

    float m = -FLT_MAX/2;
    for (int w = 0; w < NWG; ++w) {
        if (st[2*w + 0] > 0.0f) {
            m = max(m, st[2*w + 1]);
        }
    }

    float  S = 0.0f;
    float4 o = 0.0f;
    for (int w = 0; w < NWG; ++w) {
        const float sw = st[2*w + 0];
        if (sw > 0.0f) {
            const float ms = exp(st[2*w + 1] - m);

            S += sw*ms;
            o += h4[w*DV4 + tiitg]*ms;
        }
    }

    o *= S == 0.0f ? 0.0f : 1.0f/S;

    ((device float4 *) dst)[(int64_t) rid*DV4 + tiitg] = o;

    if (FC_flash_attn_ext_rows_reduce_gate) {
        // after dst: out may be dst itself (a MUL in place)
        device const float4 * gate4 = (device const float4 *) (gate + (rid/args.ne02)*args.nbg2 + (rid%args.ne02)*args.nbg1);

        ((device float4 *) out)[(int64_t) rid*DV4 + tiitg] = (1/(1 + exp(-gate4[tiitg])))*o;
    }
}

// the lightning indexer of few heads (NH of 2, 4 or 8) for prompt-size batches on the matrix units. A simdgroup keeps 16
// query rows (16/NH tokens) in the left operand's registers and walks NB blocks of 32 keys, which the products read from
// the buffer: with no threadgroup memory the simdgroups never wait for each other. the layout of the (16, 32, 32)
// product, which the device checks at init (has_tensor_mmid): with x = 4 bit0 + 8 bit3 and y = bits 1-2 + 4 bit4 of the
// lane, the destination element 8 h + 4 c + e is key x + 16 h + e of row y + 8 c, so the heads of a token are lanes that
// differ in bits 1, 2 and 4. operands rounded to half, as in kernel_lightning_indexer.
// a block of keys that no token of the simdgroup sees gets -inf without the products, see kernel_lightning_indexer_fh
// grid: (keys/(NB*32), tokens/(16/NH), streams), 1 simdgroup
constant short FC_lightning_indexer_mm_nh   [[function_constant(FC_LIGHTNING_INDEXER_MM + 0)]];
constant bool  FC_lightning_indexer_mm_rows [[function_constant(FC_LIGHTNING_INDEXER_MM + 1)]];
constant bool  FC_lightning_indexer_mm_rng  [[function_constant(FC_LIGHTNING_INDEXER_MM + 2)]]; // m: the keys [begin, end) of a token
constant short FC_lightning_indexer_mm_nb   [[function_constant(FC_LIGHTNING_INDEXER_MM + 3)]]; // NB, at most OP_LIGHTNING_INDEXER_MM_NB

// K4: four keys' values, rounded to half
template<typename K4>
kernel void kernel_lightning_indexer_mm(
        constant ggml_metal_kargs_lightning_indexer & args,
        device const char * q,
        device const char * k,
        device const char * w,
        device const char * m,
        device       char * dst,
        device const char * krows,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    constexpr short DK = OP_LIGHTNING_INDEXER_DK;

    const short NB = FC_lightning_indexer_mm_nb;
    const short NH = FC_lightning_indexer_mm_nh;
    const short NT = 16/NH;

    const int i_stream = tgpig.z;
    const int i_batch  = tgpig.y*NT;

    q   += i_stream*args.nbq3;
    k   += FC_lightning_indexer_mm_rows ? 0 : i_stream*args.nbk3;
    w   += i_stream*args.nbw3;
    m   += (i_stream % args.mask_ne3)*args.nbm3;
    dst += i_stream*args.nb3;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroup> mm;

    auto cL0 = mm.get_left_input_cooperative_tensor<half, half, float>();
    auto cL1 = mm.get_left_input_cooperative_tensor<half, half, float>();
    auto cL2 = mm.get_left_input_cooperative_tensor<half, half, float>();
    auto cL3 = mm.get_left_input_cooperative_tensor<half, half, float>();

    const short x = 4*(tiisg%2) + 8*((tiisg/8)%2);
    const short y = (tiisg%8)/2 + 4*(tiisg/16);

    // the tokens of rows y and y + 8, and the row's head
    const short h0 = y%NH;
    const int   t0 = i_batch + y/NH;
    const short h1 = (y + 8)%NH;
    const int   t1 = i_batch + (y + 8)/NH;

    const bool ok0 = t0 < args.n_batch;
    const bool ok1 = t1 < args.n_batch;

    device const half  * m0 = (device const half  *) (m   + (ok0 ? t0 : i_batch)*args.nbm1);
    device const half  * m1 = (device const half  *) (m   + (ok1 ? t1 : i_batch)*args.nbm1);
    device       float * d0 = (device       float *) (dst + (ok0 ? t0 : i_batch)*args.nb1);
    device       float * d1 = (device       float *) (dst + (ok1 ? t1 : i_batch)*args.nb1);

    const int2 r0 = FC_lightning_indexer_mm_rng && ok0 ? *(device const int2 *) m0 : int2(0);
    const int2 r1 = FC_lightning_indexer_mm_rng && ok1 ? *(device const int2 *) m1 : int2(0);

    float w0 = 0.0f;
    float w1 = 0.0f;

    bool loaded = false;

    for (short ib = 0; ib < NB; ++ib) {
        const int i_kv = (tgpig.x*NB + ib)*32;
        if (i_kv >= args.n_kv) {
            break;
        }
        const bool full = i_kv + 32 <= args.n_kv;

        // the mask of the scores that the lane stores
        half4 v0[2] = { half4(-INFINITY), half4(-INFINITY) };
        half4 v1[2] = { half4(-INFINITY), half4(-INFINITY) };
        if (h0 == 0) {
            FOR_UNROLL (short h = 0; h < 2; ++h) {
                const int ik = i_kv + x + 16*h;
                if (FC_lightning_indexer_mm_rng) {
                    const int4 i4 = ik + int4(0, 1, 2, 3);
                    v0[h] = select(half4(-INFINITY), half4(0.0h), i4 >= r0.x && i4 < r0.y);
                    v1[h] = select(half4(-INFINITY), half4(0.0h), i4 >= r1.x && i4 < r1.y);
                } else if (full) {
                    v0[h] = ok0 ? half4(*(device const packed_half4 *) (m0 + ik)) : v0[h];
                    v1[h] = ok1 ? half4(*(device const packed_half4 *) (m1 + ik)) : v1[h];
                } else {
                    for (short e = 0; e < 4 && ik + e < args.n_kv; ++e) {
                        v0[h][e] = ok0 ? m0[ik + e] : v0[h][e];
                        v1[h][e] = ok1 ? m1[ik + e] : v1[h][e];
                    }
                }
            }
        }

        const bool seen = simd_any(any(max(max(v0[0], v0[1]), max(v1[0], v1[1])) > half4(-INFINITY)));

        float4 s0[2] = { float4(0.0f), float4(0.0f) };
        float4 s1[2] = { float4(0.0f), float4(0.0f) };

        if (seen) {
            if (!loaded) {
                loaded = true;

                device const float4 * p0 = (device const float4 *) (q + (ok0 ? t0 : i_batch)*args.nbq2 + h0*args.nbq1) + x/4;
                device const float4 * p1 = (device const float4 *) (q + (ok1 ? t1 : i_batch)*args.nbq2 + h1*args.nbq1) + x/4;

                // left element 8 s + 4 c + e: K x + 16 s + e of row y + 8 c
#define LI_MM_LOAD_Q(cL, ik) \
                FOR_UNROLL (short s = 0; s < 2; ++s) { \
                    const half4 a = (half4) p0[8*(ik) + 4*s]; \
                    const half4 b = (half4) p1[8*(ik) + 4*s]; \
                    FOR_UNROLL (short e = 0; e < 4; ++e) { \
                        cL[8*s + 0 + e] = a[e]; \
                        cL[8*s + 4 + e] = b[e]; \
                    } \
                }
                LI_MM_LOAD_Q(cL0, 0)
                LI_MM_LOAD_Q(cL1, 1)
                LI_MM_LOAD_Q(cL2, 2)
                LI_MM_LOAD_Q(cL3, 3)
#undef LI_MM_LOAD_Q

                w0 = ok0 ? ((device const float *) (w + t0*args.nbw1))[h0] : 0.0f;
                w1 = ok1 ? ((device const float *) (w + t1*args.nbw1))[h1] : 0.0f;
            }

            auto cR = mm.get_right_input_cooperative_tensor<half, half, float>();
            auto cT = mm.get_destination_cooperative_tensor<decltype(cL0), decltype(cR), float>();

            FOR_UNROLL (short i = 0; i < 16; ++i) {
                cT[i] = 0.0f;
            }

            // right element 16 s + 4 j + e: K x + 16 s + e of key y + 8 j
            device const K4 * pk[4];
            bool              pv[4];
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                const int r = i_kv + y + 8*j;
                pv[j] = r < args.n_kv;

                const uint64_t row = FC_lightning_indexer_mm_rows ? ((device const int32_t *) krows)[pv[j] ? r : i_kv] : pv[j] ? r : i_kv;
                pk[j] = (device const K4 *) (k + row*args.nbk2) + x/4;
            }

#define LI_MM_RUN(cL, ik) \
            FOR_UNROLL (short s = 0; s < 2; ++s) { \
                FOR_UNROLL (short j = 0; j < 4; ++j) { \
                    const half4 v = (half4) pk[j][8*(ik) + 4*s]; \
                    FOR_UNROLL (short e = 0; e < 4; ++e) { \
                        cR[16*s + 4*j + e] = v[e]; \
                    } \
                } \
            } \
            mm.run(cL, cR, cT);
            LI_MM_RUN(cL0, 0)
            LI_MM_RUN(cL1, 1)
            LI_MM_RUN(cL2, 2)
            LI_MM_RUN(cL3, 3)
#undef LI_MM_RUN

            FOR_UNROLL (short h = 0; h < 2; ++h) {
                s0[h] = max(float4(cT[8*h + 0], cT[8*h + 1], cT[8*h + 2], cT[8*h + 3]), 0.0f)*w0;
                s1[h] = max(float4(cT[8*h + 4], cT[8*h + 5], cT[8*h + 6], cT[8*h + 7]), 0.0f)*w1;

                s0[h] += simd_shuffle_xor(s0[h], 2);
                s1[h] += simd_shuffle_xor(s1[h], 2);
                if (NH >= 4) {
                    s0[h] += simd_shuffle_xor(s0[h], 4);
                    s1[h] += simd_shuffle_xor(s1[h], 4);
                }
                if (NH >= 8) {
                    s0[h] += simd_shuffle_xor(s0[h], 16);
                    s1[h] += simd_shuffle_xor(s1[h], 16);
                }
            }
        }

        if (h0 == 0) {
            FOR_UNROLL (short h = 0; h < 2; ++h) {
                const int ik = i_kv + x + 16*h;

                s0[h] += float4(v0[h]);
                s1[h] += float4(v1[h]);

                // four keys at a time, the last block's one by one
                if (full) {
                    if (ok0) {
                        *(device packed_float4 *) (d0 + ik) = s0[h];
                    }
                    if (ok1) {
                        *(device packed_float4 *) (d1 + ik) = s1[h];
                    }
                } else {
                    for (short e = 0; e < 4 && ik + e < args.n_kv; ++e) {
                        if (ok0) {
                            d0[ik + e] = s0[h][e];
                        }
                        if (ok1) {
                            d1[ik + e] = s1[h][e];
                        }
                    }
                }
            }
        }
    }
}

typedef decltype(kernel_lightning_indexer_mm<half4>) kernel_lightning_indexer_mm_t;

template [[host_name("kernel_lightning_indexer_mm_f16")]] kernel kernel_lightning_indexer_mm_t kernel_lightning_indexer_mm<half4>;
template [[host_name("kernel_lightning_indexer_mm_f32")]] kernel kernel_lightning_indexer_mm_t kernel_lightning_indexer_mm<float4>;

#endif // GGML_METAL_HAS_TENSOR
