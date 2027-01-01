#pragma once

#include "common.cuh"

// The rows of rec_idx, one per seq, see ggml_gated_delta_net_deferred: {pending, read_row, write_row}, then {path[K],
// parents[K]} with the tree layout, then {tok_off, n_tok} if all seqs share one sequence axis (ragged)
struct gdn_rec_idx_layout {
    int  size; // of a row
    int  K;
    bool tree;
    bool ragged;
    bool append; // see ggml_gdn_deferred_set_append
};

static constexpr int GDN_REC_IDX_PATH   = 3;
static constexpr int GDN_REC_IDX_RAGGED = 2;
static constexpr int GDN_TREE_K_MAX     = 64; // a path is a mask of 64 tokens

static inline gdn_rec_idx_layout gdn_rec_idx_layout_of(const ggml_tensor * dst) {
    const bool is_conv = dst->op == GGML_OP_GDN_CONV_DEFERRED;
    const bool ragged  = ggml_get_op_params_i32(dst, is_conv ? 4 : 2) != 0;
    const int  size    = dst->src[is_conv ? 3 : 7]->ne[0];
    const bool tree    = size - (ragged ? GDN_REC_IDX_RAGGED : 0) > GDN_REC_IDX_PATH;
    return { size, ggml_get_op_params_i32(dst, 0), tree, ragged, ggml_gdn_deferred_can_append(dst) };
}

// the tokens of each seq that a launch computes: all of them, or those before or from the recorded ones (the last K)
enum class gdn_part { all, none, head, tail };

struct gdn_tokens {
    int64_t first;
    int     n;
};

static __device__ __forceinline__ gdn_tokens gdn_tokens_of_seq(const int32_t * row, const gdn_rec_idx_layout & layout, const int n_tokens, const gdn_part part) {
    const int first  = layout.ragged ? row[layout.size - 2] : 0;
    const int n      = layout.ragged ? row[layout.size - 1] : n_tokens;
    const int n_tail = min(n, layout.K);
    switch (part) {
        case gdn_part::none: return { first, 0 };
        case gdn_part::head: return { first, n - n_tail };
        case gdn_part::tail: return { first + n - n_tail, n_tail };
        default:             return { first, n };
    }
}

// the recorded row that the replay applies as number i
static __device__ __forceinline__ int gdn_replayed_row(const int32_t * row, const gdn_rec_idx_layout & layout, const int i) {
    return layout.tree ? row[GDN_REC_IDX_PATH + i] : i;
}

// whether the block of a seq goes behind its replayed rows and leaves the base as it is
static __device__ __forceinline__ bool gdn_appends(const int32_t * row, const gdn_rec_idx_layout & layout) {
    return layout.append && row[1] == row[2];
}

// the first row that an appended block records
static __device__ __forceinline__ int gdn_append_row(const int32_t * row, const gdn_rec_idx_layout & layout, const int pending) {
    return pending > 0 ? gdn_replayed_row(row, layout, pending - 1) + 1 : 0;
}

// the history column that holds column i of the conv window, n_taps columns behind the replayed rows
static __device__ __forceinline__ int gdn_window_column(const int32_t * row, const gdn_rec_idx_layout & layout, const int pending, const int n_taps, const int i) {
    const int e = pending + i;
    return e < n_taps ? e : n_taps + gdn_replayed_row(row, layout, e - n_taps);
}

// a block of more than K tokens is a chain, its parents are not set
static __device__ __forceinline__ bool gdn_is_tree(const gdn_rec_idx_layout & layout, const int n_tokens) {
    return layout.tree && n_tokens <= layout.K;
}

// the token of a tree that token t continues, -1 for the base
static __device__ __forceinline__ int gdn_tree_parent(const int32_t * row, const gdn_rec_idx_layout & layout, const int t) {
    return min(row[GDN_REC_IDX_PATH + layout.K + t], t - 1);
}
