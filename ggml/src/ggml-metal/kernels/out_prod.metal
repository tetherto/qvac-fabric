#include "common.h"
#include "dequantize.h"

template<typename src0_t, typename src1_t>
kernel void kernel_out_prod_impl(
    constant ggml_metal_kargs_out_prod & args,
    device const char * src0,
    device const char * src1,
    device       char * dst,
    uint3   tgpig[[threadgroup_position_in_grid]],
    ushort3 tpitg[[thread_position_in_threadgroup]],
    ushort3   ntg[[threads_per_threadgroup]]) {
    const int i3 = tgpig.z;
    const int i2 = tgpig.y;
    const int i1 = tgpig.x;

    const int dps2 = args.ne02 > 0 ? args.ne2 / args.ne02 : 1;
    const int dps3 = args.ne03 > 0 ? args.ne3 / args.ne03 : 1;

    const int i02 = args.ne02 > 0 ? i2 / dps2 : 0;
    const int i03 = args.ne03 > 0 ? i3 / dps3 : 0;

    device const char * src0_base = src0 + i02*args.nb02 + i03*args.nb03;
    device const char * src1_base = src1 + i1*args.nb10 + i2*args.nb12 + i3*args.nb13;
    device       char * dst_base  = dst  + i1*args.nb1  + i2*args.nb2  + i3*args.nb3;

    for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
        float acc = 0.0f;

        for (int i01 = 0; i01 < args.ne01; ++i01) {
            device const char * src0_row = src0_base + i01*args.nb01;
            const float v0 = (float) *((device const src0_t *)(src0_row + i0*args.nb00));
            const float v1 = (float) *((device const src1_t *)(src1_base + i01*args.nb11));

            acc += v0 * v1;
        }

        *((device float *)(dst_base + i0*args.nb0)) = acc;
    }
}

typedef decltype(kernel_out_prod_impl<float, float>) kernel_out_prod_f32_t;
typedef decltype(kernel_out_prod_impl<half,  float>) kernel_out_prod_f16_f32_t;
typedef decltype(kernel_out_prod_impl<float, half >) kernel_out_prod_f32_f16_t;
typedef decltype(kernel_out_prod_impl<half,  half >) kernel_out_prod_f16_t;

template [[host_name("kernel_out_prod_f32")]]      kernel kernel_out_prod_f32_t      kernel_out_prod_impl<float, float>;
template [[host_name("kernel_out_prod_f16_f32")]]  kernel kernel_out_prod_f16_f32_t  kernel_out_prod_impl<half,  float>;
template [[host_name("kernel_out_prod_f32_f16")]]  kernel kernel_out_prod_f32_f16_t  kernel_out_prod_impl<float, half>;
template [[host_name("kernel_out_prod_f16")]]      kernel kernel_out_prod_f16_t      kernel_out_prod_impl<half,  half>;

template <typename src1_t>
kernel void kernel_out_prod_q8_0_impl(
    constant ggml_metal_kargs_out_prod & args,
    device const char * src0,
    device const char * src1,
    device       char * dst,
    uint3   tgpig[[threadgroup_position_in_grid]],
    ushort3 tpitg[[thread_position_in_threadgroup]],
    ushort3   ntg[[threads_per_threadgroup]]) {
    const int i3 = tgpig.z;
    const int i2 = tgpig.y;
    const int i1 = tgpig.x;

    const int dps2 = args.ne02 > 0 ? args.ne2 / args.ne02 : 1;
    const int dps3 = args.ne03 > 0 ? args.ne3 / args.ne03 : 1;

    const int i02 = args.ne02 > 0 ? i2 / dps2 : 0;
    const int i03 = args.ne03 > 0 ? i3 / dps3 : 0;

    device const char * src0_base = src0 + i02*args.nb02 + i03*args.nb03;
    device const char * src1_base = src1 + i1*args.nb10 + i2*args.nb12 + i3*args.nb13;
    device       char * dst_base  = dst  + i1*args.nb1  + i2*args.nb2  + i3*args.nb3;

    for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
        const int ib = i0 / QK8_0;
        const int ix = i0 % QK8_0;

        float acc = 0.0f;

        for (int i01 = 0; i01 < args.ne01; ++i01) {
            device const char * src0_row_char = src0_base + i01*args.nb01;
            device const block_q8_0 * src0_row = (device const block_q8_0 *) src0_row_char;
            // read the two needed fields through the device pointer instead of
            // copying the whole 34-byte block per iteration: the copy made each
            // thread pull the full block while using 3 bytes of it, defeating
            // coalescing across the threadgroup and multiplying memory traffic
            // ~30x. On slow-bandwidth phone GPUs the resulting command buffers
            // exceeded the OS watchdog during finetuning backward passes
            // (kIOGPUCommandBufferCallbackErrorHang). Same failure class the
            // Vulkan backend already works around with tiled OUT_PROD shaders
            // ("avoid VK_ERROR_DEVICE_LOST due to slow threads").
            device const block_q8_0 * blk = src0_row + ib;

            const float v0 = (float) blk->d * (float) blk->qs[ix];

            device const src1_t * src1_row = (device const src1_t *)(src1_base + i01*args.nb11);
            const float v1 = (float) src1_row[0];

            acc += v0 * v1;
        }

        *((device float *)(dst_base + i0*args.nb0)) = acc;
    }
}

typedef decltype(kernel_out_prod_q8_0_impl<float>) kernel_out_prod_q8_0_f32_t;
typedef decltype(kernel_out_prod_q8_0_impl<half >) kernel_out_prod_q8_0_f16_t;

template [[host_name("kernel_out_prod_q8_0_f32")]] kernel kernel_out_prod_q8_0_f32_t kernel_out_prod_q8_0_impl<float>;
template [[host_name("kernel_out_prod_q8_0_f16")]] kernel kernel_out_prod_q8_0_f16_t kernel_out_prod_q8_0_impl<half>;

template <typename src1_t>
kernel void kernel_out_prod_q4_0_impl(
    constant ggml_metal_kargs_out_prod & args,
    device const char * src0,
    device const char * src1,
    device       char * dst,
    uint3   tgpig[[threadgroup_position_in_grid]],
    ushort3 tpitg[[thread_position_in_threadgroup]],
    ushort3   ntg[[threads_per_threadgroup]]) {
    const int i3 = tgpig.z;
    const int i2 = tgpig.y;
    const int i1 = tgpig.x;

    const int dps2 = args.ne02 > 0 ? args.ne2 / args.ne02 : 1;
    const int dps3 = args.ne03 > 0 ? args.ne3 / args.ne03 : 1;

    const int i02 = args.ne02 > 0 ? i2 / dps2 : 0;
    const int i03 = args.ne03 > 0 ? i3 / dps3 : 0;

    device const char * src0_base = src0 + i02*args.nb02 + i03*args.nb03;
    device const char * src1_base = src1 + i1*args.nb10 + i2*args.nb12 + i3*args.nb13;
    device       char * dst_base  = dst  + i1*args.nb1  + i2*args.nb2  + i3*args.nb3;

    for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
        const int ib = i0 / QK4_0;
        const int ix = i0 % QK4_0;
        const int iq = ix % (QK4_0 / 2);
        const bool upper = ix >= (QK4_0 / 2);

        float acc = 0.0f;

        for (int i01 = 0; i01 < args.ne01; ++i01) {
            device const char * src0_row_char = src0_base + i01*args.nb01;
            device const block_q4_0 * src0_row = (device const block_q4_0 *) src0_row_char;
            // field access through the device pointer instead of a whole-block
            // copy — see the q8_0 kernel above for the rationale.
            device const block_q4_0 * blk = src0_row + ib;

            const uint8_t q = blk->qs[iq];
            const int nibble = upper ? (q >> 4) : (q & 0x0F);
            const float v0 = ((float) blk->d) * ((float) nibble - 8.0f);

            device const src1_t * src1_row = (device const src1_t *)(src1_base + i01*args.nb11);
            const float v1 = (float) src1_row[0];

            acc += v0 * v1;
        }

        *((device float *)(dst_base + i0*args.nb0)) = acc;
    }
}

typedef decltype(kernel_out_prod_q4_0_impl<float>) kernel_out_prod_q4_0_f32_t;
typedef decltype(kernel_out_prod_q4_0_impl<half >) kernel_out_prod_q4_0_f16_t;

template [[host_name("kernel_out_prod_q4_0_f32")]] kernel kernel_out_prod_q4_0_f32_t kernel_out_prod_q4_0_impl<float>;
template [[host_name("kernel_out_prod_q4_0_f16")]] kernel kernel_out_prod_q4_0_f16_t kernel_out_prod_q4_0_impl<half>;

// quantized src0: each thread dequantizes 16 values of a src0 row and accumulates 16 dst values
// used instead of kernel_out_prod_mm without simdgroup mm and when ne1 < 8
template <typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread float4x4 &), typename src1_t>
kernel void kernel_out_prod_q_impl(
    constant ggml_metal_kargs_out_prod & args,
    device const char * src0,
    device const char * src1,
    device       char * dst,
    uint3   tgpig[[threadgroup_position_in_grid]],
    ushort3 tpitg[[thread_position_in_threadgroup]],
    ushort3   ntg[[threads_per_threadgroup]]) {
    const int i3 = tgpig.z;
    const int i2 = tgpig.y;
    const int i1 = tgpig.x;

    const int dps2 = args.ne02 > 0 ? args.ne2 / args.ne02 : 1;
    const int dps3 = args.ne03 > 0 ? args.ne3 / args.ne03 : 1;

    const int i02 = args.ne02 > 0 ? i2 / dps2 : 0;
    const int i03 = args.ne03 > 0 ? i3 / dps3 : 0;

    device const char * src0_base = src0 + i02*args.nb02 + i03*args.nb03;
    device const char * src1_base = src1 + i1*args.nb10 + i2*args.nb12 + i3*args.nb13;
    device       char * dst_base  = dst  + i1*args.nb1  + i2*args.nb2  + i3*args.nb3;

    for (int i = tpitg.x; i < args.ne0/16; i += ntg.x) {
        const int   ib = i / nl;
        const short il = i % nl;

        float4x4 acc = float4x4(0.0f);

        for (int i01 = 0; i01 < args.ne01; ++i01) {
            device const block_q * src0_row = (device const block_q *)(src0_base + i01*args.nb01);

            float4x4 v0;
            dequantize_func(src0_row + ib, il, v0);

            const float v1 = (float) *((device const src1_t *)(src1_base + i01*args.nb11));

            acc += v0*v1;
        }

        for (short j = 0; j < 16; ++j) {
            *((device float *)(dst_base + (16*i + j)*args.nb0)) = acc[j/4][j%4];
        }
    }
}

typedef decltype(kernel_out_prod_q_impl<block_q4_1, 2, dequantize_q4_1, float>) kernel_out_prod_q_f32_t;

template [[host_name("kernel_out_prod_q4_1_f32")]]   kernel kernel_out_prod_q_f32_t kernel_out_prod_q_impl<block_q4_1,   2,     dequantize_q4_1,   float>;
template [[host_name("kernel_out_prod_q5_0_f32")]]   kernel kernel_out_prod_q_f32_t kernel_out_prod_q_impl<block_q5_0,   2,     dequantize_q5_0,   float>;
template [[host_name("kernel_out_prod_q5_1_f32")]]   kernel kernel_out_prod_q_f32_t kernel_out_prod_q_impl<block_q5_1,   2,     dequantize_q5_1,   float>;
template [[host_name("kernel_out_prod_q4_K_f32")]]   kernel kernel_out_prod_q_f32_t kernel_out_prod_q_impl<block_q4_K,   QK_NL, dequantize_q4_K,   float>;
template [[host_name("kernel_out_prod_q5_K_f32")]]   kernel kernel_out_prod_q_f32_t kernel_out_prod_q_impl<block_q5_K,   QK_NL, dequantize_q5_K,   float>;
template [[host_name("kernel_out_prod_q6_K_f32")]]   kernel kernel_out_prod_q_f32_t kernel_out_prod_q_impl<block_q6_K,   QK_NL, dequantize_q6_K,   float>;
template [[host_name("kernel_out_prod_iq4_nl_f32")]] kernel kernel_out_prod_q_f32_t kernel_out_prod_q_impl<block_iq4_nl, 2,     dequantize_iq4_nl, float>;


// 16 consecutive values of a src0 row starting at i0, zero when !in or past ne0
template<typename S0, typename S0_4x4, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread S0_4x4 &), typename T0>
inline void out_prod_mm_load_x(thread S0_4x4 & ra, device const char * px, int i0, int ne0, bool in) {
    ra = S0_4x4(0);

    if (!in) {
        return;
    }

    if (nl == 1) {
        FOR_UNROLL (short i = 0; i < 16; i++) {
            ra[i/4][i%4] = i0 + i < ne0 ? (S0) *((device const T0 *) px + i0 + i) : (S0) 0;
        }
    } else {
        dequantize_func((device const block_q *) px + i0/(16*nl), (i0/16)%nl, ra);
    }
}

// NY values of src1, the i-th at py + i*step and (i*dy, i*dk) from the first, zero past (ny, nk)
template<typename T1, short NY>
inline void out_prod_mm_load_y(thread float * ry, device const char * py, uint64_t step, int ny, int nk, short dy, short dk) {
    FOR_UNROLL (short i = 0; i < NY; i++) {
        ry[i] = i*dy < ny && i*dk < nk ? (float) *(device const T1 *)(py + i*step) : 0.0f;
    }
}

// dst = src0 * src1^T as a tiled GEMM: each threadgroup computes a NR0 x NR1 tile of dst in NK steps of i01
// src1 is staged in f32 so small gradients do not flush to zero
template<
    typename S0, typename S0_4x4, typename S0_8x8,
    typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread S0_4x4 &),
    typename T0, typename T1>
kernel void kernel_out_prod_mm(
        constant ggml_metal_kargs_out_prod & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NR0 = OP_OUT_PROD_MM_NR0;
    constexpr short NR1 = OP_OUT_PROD_MM_NR1;
    constexpr short NK  = OP_OUT_PROD_MM_NK;
    constexpr short NSG = OP_OUT_PROD_MM_NSG;
    constexpr short NT  = NSG*N_SIMDWIDTH;

    // 8x8 blocks of the simdgroup sub-tile along i0 and i1
    constexpr short NB0 = NR0/(8*2);
    constexpr short NB1 = NR1/(8*(NSG/2));

    // src1 values staged per thread and step
    constexpr short NY = NK*NR1/NT;

    static_assert(NK*NR0/16 <= NT, "one 16-value chunk of src0 per thread and step");

    // both tiles are stored as 8x8 blocks, row-major within a block:
    //   sa: block (k/8, i0/8) holds src0[i0, k] at 8*(k%8) + i0%8
    //   sb: block (k/8, i1/8) holds src1[i1, k] at 8*(i1%8) + k%8
    threadgroup S0    * sa = (threadgroup S0    *)(shmem);
    threadgroup float * sb = (threadgroup float *)(shmem + NK*NR0*sizeof(S0));

    const int r1 = tgpig.x*NR1;
    const int r0 = tgpig.y*NR0;

    const int i2 = tgpig.z % args.ne2;
    const int i3 = tgpig.z / args.ne2;

    const int i02 = i2/(args.ne2/args.ne02);
    const int i03 = i3/(args.ne3/args.ne03);

    // src0: each of the first NK*NR0/16 threads stages 16 consecutive values of one row
    const bool  a_ld = tiitg < NK*NR0/16;
    const short a_lk = tiitg/(NR0/16);
    const short a_lx = 16*(tiitg%(NR0/16));

    const bool a_in = a_ld && r0 + a_lx < args.ne0;

    device const char * x = src0 + i02*args.nb02 + i03*args.nb03 + a_lk*args.nb01;

    threadgroup S0 * a_st = sa + 64*((NR0/8)*(a_lk/8) + a_lx/8) + 8*(a_lk%8);

    // src1: consecutive threads along whichever of its two dims is contiguous
    const bool  y_k_contig = args.nb11 < args.nb10;
    const short y_lt = y_k_contig ? tiitg%NK : tiitg%NR1;
    const short y_lu = y_k_contig ? tiitg/NK : tiitg/NR1;
    const short y_ly = y_k_contig ? y_lu : y_lt;
    const short y_lk = y_k_contig ? y_lt : y_lu;

    // per staged value: NT/NK lines further along i1, or NT/NR1 along k
    const short    y_dy   = y_k_contig ? NT/NK : 0;
    const short    y_dk   = y_k_contig ? 0 : NT/NR1;
    const uint64_t y_step = y_dy*args.nb10 + y_dk*args.nb11;

    device const char * y = src1 + i2*args.nb12 + i3*args.nb13 + (r1 + y_ly)*args.nb10 + y_lk*args.nb11;

    S0_4x4 ra;
    float  ry[NY];

    // plain f32/f16 rows are prefetched like src1; dequantizing right away would stall on the loads
    constexpr bool a_pf = nl == 1;

    simdgroup_float8x8 mc[NB0*NB1];

    FOR_UNROLL (short i = 0; i < NB0*NB1; i++) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    if (a_pf) {
        out_prod_mm_load_x<S0, S0_4x4, block_q, nl, dequantize_func, T0>(ra, x, r0 + a_lx, args.ne0, a_in && a_lk < args.ne01);
    }
    out_prod_mm_load_y<T1, NY>(ry, y, y_step, args.ne1 - r1 - y_ly, args.ne01 - y_lk, y_dy, y_dk);

    for (int loop_k = 0; loop_k < args.ne01; loop_k += NK) {
        if (!a_pf) {
            out_prod_mm_load_x<S0, S0_4x4, block_q, nl, dequantize_func, T0>(ra, x + loop_k*args.nb01, r0 + a_lx, args.ne0, a_in && loop_k + a_lk < args.ne01);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (a_ld) {
            FOR_UNROLL (short i = 0; i < 16; i++) {
                *(a_st + 64*(i/8) + i%8) = ra[i/4][i%4];
            }
        }

        FOR_UNROLL (short i = 0; i < NY; i++) {
            const short iy = y_ly + i*y_dy;
            const short ik = y_lk + i*y_dk;

            *(sb + 64*((NR1/8)*(ik/8) + iy/8) + 8*(iy%8) + ik%8) = ry[i];
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (a_pf) {
            out_prod_mm_load_x<S0, S0_4x4, block_q, nl, dequantize_func, T0>(ra, x + (loop_k + NK)*args.nb01, r0 + a_lx, args.ne0, a_in && loop_k + NK + a_lk < args.ne01);
        }
        out_prod_mm_load_y<T1, NY>(ry, y + (loop_k + NK)*args.nb11, y_step, args.ne1 - r1 - y_ly, args.ne01 - loop_k - NK - y_lk, y_dy, y_dk);

        threadgroup const S0    * lsma = sa + 64*NB0*(sgitg%2);
        threadgroup const float * lsmb = sb + 64*NB1*(sgitg/2);

        S0_8x8             ma[NB0];
        simdgroup_float8x8 mb[NB1];

        FOR_UNROLL (short ik = 0; ik < NK/8; ik++) {
            FOR_UNROLL (short i = 0; i < NB0; i++) {
                simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            }

            FOR_UNROLL (short i = 0; i < NB1; i++) {
                simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < NB0*NB1; i++) {
                simdgroup_multiply_accumulate(mc[i], mb[i/NB0], ma[i%NB0], mc[i]);
            }

            lsma += 64*(NR0/8);
            lsmb += 64*(NR1/8);
        }
    }

    // mc[i] covers i1 in [8*(i/NB0), +8) and i0 in [8*(i%NB0), +8) of the simdgroup sub-tile
    const int sr0 = r0 + 8*NB0*(sgitg%2);
    const int sr1 = r1 + 8*NB1*(sgitg/2);

    device char * d = dst + i2*args.nb2 + i3*args.nb3;

    const int ld = args.nb1/sizeof(float);

    if (r0 + NR0 <= args.ne0 && r1 + NR1 <= args.ne1) {
        device float * C = (device float *)(d + sr1*args.nb1) + sr0;

        FOR_UNROLL (short i = 0; i < NB0*NB1; i++) {
            simdgroup_store(mc[i], C + 8*(i%NB0) + 8*(i/NB0)*ld, ld, 0, false);
        }
    } else {
        // partial tile: stage each 8x8 block in a per-simdgroup scratch and store what is inside dst
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float * temp_str = (threadgroup float *) shmem + 64*sgitg;

        for (short i = 0; i < NB0*NB1; i++) {
            simdgroup_store(mc[i], temp_str, 8, 0, false);

            simdgroup_barrier(mem_flags::mem_threadgroup);

            for (short e = tiisg; e < 64; e += N_SIMDWIDTH) {
                const int i0 = sr0 + 8*(i%NB0) + e%8;
                const int i1 = sr1 + 8*(i/NB0) + e/8;

                if (i0 < args.ne0 && i1 < args.ne1) {
                    *((device float *)(d + i1*args.nb1) + i0) = temp_str[e];
                }
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

typedef decltype(kernel_out_prod_mm<float, float4x4, simdgroup_float8x8, float4x4, 1, dequantize_f32, float, float>) out_prod_mm_t;

template [[host_name("kernel_out_prod_mm_f32_f32")]]      kernel out_prod_mm_t kernel_out_prod_mm<float, float4x4, simdgroup_float8x8, float4x4,      1,     dequantize_f32,     float, float>;
template [[host_name("kernel_out_prod_mm_f16_f32")]]      kernel out_prod_mm_t kernel_out_prod_mm<half,  half4x4,  simdgroup_half8x8,  half4x4,       1,     dequantize_f16,     half,  float>;
template [[host_name("kernel_out_prod_mm_q4_0_f32")]]     kernel out_prod_mm_t kernel_out_prod_mm<half,  half4x4,  simdgroup_half8x8,  block_q4_0,    2,     dequantize_q4_0,    float, float>;
template [[host_name("kernel_out_prod_mm_q4_1_f32")]]     kernel out_prod_mm_t kernel_out_prod_mm<half,  half4x4,  simdgroup_half8x8,  block_q4_1,    2,     dequantize_q4_1,    float, float>;
template [[host_name("kernel_out_prod_mm_q5_0_f32")]]     kernel out_prod_mm_t kernel_out_prod_mm<half,  half4x4,  simdgroup_half8x8,  block_q5_0,    2,     dequantize_q5_0,    float, float>;
template [[host_name("kernel_out_prod_mm_q5_1_f32")]]     kernel out_prod_mm_t kernel_out_prod_mm<half,  half4x4,  simdgroup_half8x8,  block_q5_1,    2,     dequantize_q5_1,    float, float>;
template [[host_name("kernel_out_prod_mm_q8_0_f32")]]     kernel out_prod_mm_t kernel_out_prod_mm<half,  half4x4,  simdgroup_half8x8,  block_q8_0,    2,     dequantize_q8_0,    float, float>;
template [[host_name("kernel_out_prod_mm_q4_K_f32")]]     kernel out_prod_mm_t kernel_out_prod_mm<half,  half4x4,  simdgroup_half8x8,  block_q4_K,    QK_NL, dequantize_q4_K,    float, float>;
template [[host_name("kernel_out_prod_mm_q5_K_f32")]]     kernel out_prod_mm_t kernel_out_prod_mm<half,  half4x4,  simdgroup_half8x8,  block_q5_K,    QK_NL, dequantize_q5_K,    float, float>;
template [[host_name("kernel_out_prod_mm_q6_K_f32")]]     kernel out_prod_mm_t kernel_out_prod_mm<half,  half4x4,  simdgroup_half8x8,  block_q6_K,    QK_NL, dequantize_q6_K,    float, float>;
template [[host_name("kernel_out_prod_mm_iq4_nl_f32")]]   kernel out_prod_mm_t kernel_out_prod_mm<half,  half4x4,  simdgroup_half8x8,  block_iq4_nl,  2,     dequantize_iq4_nl,  float, float>;
template [[host_name("kernel_out_prod_mm_tq2_0_f32")]]    kernel out_prod_mm_t kernel_out_prod_mm<half,  half4x4,  simdgroup_half8x8,  block_tq2_0,   QK_NL, dequantize_tq2_0,   float, float>;
