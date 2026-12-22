// Exact scores through this mat-vec's own arithmetic, for the rows that head_screen.comp cannot rule out
#include "head_screen.glsl"

layout(constant_id = 3) const uint HEAD_GUESS = 0; // 1: score the best guess of each input, 0: score the listed rows

layout(binding = 5, std430) buffer State { uint state[]; };

shared uvec2 best[HEAD_COLS];

// for lane 0
float exact_score(const uint row) {
    compute_outputs(row, 1);
    return data_d[head_col * p.batch_stride_d + row];
}

void score_guess(const uint lane) {
    head_col = gl_WorkGroupID.x;
    const float score = exact_score(state[HEAD_KEY + head_col] & HEAD_ROW_MASK);
    if (lane == 0) {
        state[HEAD_TAU + head_col] = floatBitsToUint(score);
    }
}

// equal scores keep the larger row, as the CPU backend does
uvec2 better(const uvec2 a, const uvec2 b) {
    return b.x > a.x || (b.x == a.x && b.y > a.y) ? b : a;
}

void start_with_guesses() {
    [[unroll]] for (uint c = 0; c < HEAD_COLS; ++c) {
        best[c] = uvec2(head_order_key(uintBitsToFloat(state[HEAD_TAU + c])), state[HEAD_KEY + c] & HEAD_ROW_MASK);
    }
}

void store_best() {
    [[unroll]] for (uint c = 0; c < HEAD_COLS; ++c) {
        const uint slot = HEAD_BEST + (gl_WorkGroupID.x * HEAD_COLS + c) * 2;
        state[slot]     = best[c].x;
        state[slot + 1] = best[c].y;
    }
}

void score_list(const uint lane) {
    const uint count = state[HEAD_COUNT];
    if (lane == 0) {
        start_with_guesses();
    }
    for (uint i = gl_WorkGroupID.x; i < count; i += HEAD_GROUPS) {
        const uint entry = state[HEAD_LIST + i];
        const uint row = entry & HEAD_ROW_MASK;
        head_col = entry >> HEAD_ROW_BITS;
        const float score = exact_score(row);
        if (lane == 0) {
            best[head_col] = better(best[head_col], uvec2(head_order_key(score), row));
        }
    }
    if (lane == 0) {
        store_best();
    }
}

void main() {
    if (HEAD_GUESS != 0) {
        score_guess(gl_LocalInvocationID.x);
    } else {
        score_list(gl_LocalInvocationID.x);
    }
}
