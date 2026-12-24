// Arg-max of a wide head: a 2-bit copy of the rows rules out almost every row, the others get their exact score.
// Rows and inputs are compared under one random rotation, which spreads the error of the copy evenly: a score is off by
// more than HEAD_Z standard deviations with a chance of about 1e-14.
#extension GL_EXT_control_flow_attributes : require

const uint  HEAD_K = 2048;
const float HEAD_Z = 8.0;
// the share of an input's length that its int8 rounding may lose before the margin grows
const float HEAD_INPUT_ERR = 0.02;

// the state buffer, in words
const uint HEAD_COLS       = 16;
const uint HEAD_X          = 0;                                // int8 inputs, HEAD_K / 4 words each
const uint HEAD_INFO       = HEAD_X    + HEAD_COLS * HEAD_K / 4; // per input: scale, offset, margin factor
const uint HEAD_KEY        = HEAD_INFO + HEAD_COLS * 4;        // per input: score key and row of the best guess
const uint HEAD_TAU        = HEAD_KEY  + HEAD_COLS;            // per input: exact score of that row
const uint HEAD_GROUPS     = 256;                              // the workgroups that share the list
const uint HEAD_BEST       = HEAD_TAU  + HEAD_COLS;            // per workgroup and input: order key and row
const uint HEAD_COUNT      = HEAD_BEST + HEAD_GROUPS * HEAD_COLS * 2;
const uint HEAD_LIST       = HEAD_COUNT + 1;                   // input and row of each score to compute, up to all
const uint HEAD_ROW_BITS   = 18;
const uint HEAD_ROW_MASK   = (1u << HEAD_ROW_BITS) - 1;
const uint HEAD_SCAN_ROWS  = 1024;                             // rows a workgroup of head_screen_list.comp

// compares like the float, with -0.0 equal to +0.0
uint head_order_key(const float value) {
    const uint bits = floatBitsToUint(value);
    const uint b = bits == 0x80000000u ? 0u : bits;
    return (b & 0x80000000u) != 0 ? ~b : b | 0x80000000u;
}

#ifdef HEAD_ROTATE
const uint HEAD_LANES = 256;
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

shared float head_v[HEAD_K];
shared vec4  head_sum[HEAD_LANES];

float head_sign(const uint round, const uint i) {
    uint h = (i + round * HEAD_K + 1) * 0x9E3779B1u;
    h = (h ^ (h >> 15)) * 0x85EBCA77u;
    h = (h ^ (h >> 13)) * 0xC2B2AE3Du;
    return ((h >> 16) & 1u) != 0 ? -1.0 : 1.0;
}

// three rounds of random signs and a Hadamard transform, which keep the length of head_v
void head_rotate() {
    const uint lane = gl_LocalInvocationID.x;
    const float norm = inversesqrt(float(HEAD_K));
    [[unroll]] for (uint round = 0; round < 3; ++round) {
        barrier();
        [[unroll]] for (uint i = lane; i < HEAD_K; i += HEAD_LANES) {
            head_v[i] *= head_sign(round, i) * norm;
        }
        [[unroll]] for (uint s = 1; s < HEAD_K; s <<= 1) {
            barrier();
            [[unroll]] for (uint i = lane; i < HEAD_K / 2; i += HEAD_LANES) {
                const uint lo = ((i & ~(s - 1)) << 1) | (i & (s - 1));
                const float a = head_v[lo], b = head_v[lo + s];
                head_v[lo]     = a + b;
                head_v[lo + s] = a - b;
            }
        }
    }
    barrier();
}

// the sums of xyz and the largest w over the workgroup, for every lane
vec4 head_reduce(const vec4 part) {
    const uint lane = gl_LocalInvocationID.x;
    barrier();
    head_sum[lane] = part;
    barrier();
    [[unroll]] for (uint s = HEAD_LANES / 2; s > 0; s >>= 1) {
        if (lane < s) {
            const vec4 other = head_sum[lane + s];
            head_sum[lane] = vec4(head_sum[lane].xyz + other.xyz, max(head_sum[lane].w, other.w));
        }
        barrier();
    }
    return head_sum[0];
}
#endif
