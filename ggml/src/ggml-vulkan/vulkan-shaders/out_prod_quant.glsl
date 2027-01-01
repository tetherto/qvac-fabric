#include "dequant_funcs.glsl"

void out_prod_quant() {
#ifdef NEEDS_INIT_IQ_SHMEM
    init_iq_shmem(gl_WorkGroupSize);
#endif

    const uint idx = gl_GlobalInvocationID.z * (262144 / 2) + gl_GlobalInvocationID.y * (512 / 2) + gl_GlobalInvocationID.x;
    if (idx >= p.ne / 2) {
        return;
    }

    uint ip, i1, i2, i3;
    get_indices(idx, ip, i1, i2, i3, p.ne20 / 2, p.ne21, p.ne22, p.ne23);

    const uint e        = 2 * ip % QUANT_K;
    const uint iqs      = e / QUANT_R;
    const uint i0       = 2 * ip - e + iqs;
    const uint y_offset = QUANT_R == 1 ? 1 : QUANT_K / 2;

    const uint broadcast2 = uint(p.param2);
    const uint broadcast3 = p.param3;
    const uint a_base = get_aoffset() + src0_idx(i0 / QUANT_K, 0, i2 / broadcast2, i3 / broadcast3);
    const uint b_base = get_boffset() + src1_idx(i1, 0, i2, i3);

    const uint d0 = get_doffset() + dst_idx(i0,            i1, i2, i3);
    const uint d1 = get_doffset() + dst_idx(i0 + y_offset, i1, i2, i3);
    const uint k0 = floatBitsToUint(p.param1);

    vec2 acc = k0 != 0 ? vec2(data_d_in[d0], data_d_in[d1]) : vec2(0.0);
    for (uint k = k0; k < p.ne01; k++) {
        const uint ib = a_base + k * p.nb01;
        const vec2 dm = get_dm(ib, 0);
        const vec2 a  = dequantize(ib, iqs, 0) * dm.x + dm.y;
        acc += a * data_b[b_base + k * p.nb11];
    }

    data_d[d0] = acc.x;
    data_d[d1] = acc.y;
}
