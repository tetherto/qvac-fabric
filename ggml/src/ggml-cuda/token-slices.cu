#include "token-slices.cuh"
#include "norm.cuh"
#include "ggml-impl.h"

#include <algorithm>
#include <array>
#include <iterator>

// what one slice may touch. DGX Spark: kernels on 18 MB run at the speed of the L2 cache, on 37 MB at that of the memory
static constexpr int64_t TOKEN_SLICE_CACHE_BYTES = 16 * 1024 * 1024;
static constexpr int64_t TOKEN_SLICE_GRANULARITY = 32;
// every slice reads the weights again, so they have to stay in the cache as well
static constexpr int64_t TOKEN_SLICE_MAX_WEIGHT_BYTES = 4 * 1024 * 1024;
// a matmul with fewer rows or tokens than this has too few tiles for all SMs
static constexpr int64_t TOKEN_SLICE_MIN_MATMUL_ROWS = 4096;
static constexpr int64_t TOKEN_SLICE_MATMUL_GRANULARITY = 256;
// with fewer tokens the kernels for a few rows are as fast as those of the mixers
static constexpr int64_t MIXER_KERNEL_MIN_TOKENS = 32;

bool ggml_cuda_token_chain::is_temporary(const ggml_tensor * t) const {
    return std::find(temporary.begin(), temporary.end(), t) != temporary.end();
}

static int last_dim(const ggml_tensor * t) {
    return ggml_n_dims(t) - 1;
}

static const ggml_tensor * root_of(const ggml_tensor * t) {
    return t->view_src != nullptr ? t->view_src : t;
}

static bool is_view(const ggml_tensor * t) {
    return t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE;
}

// the dimension of source s that counts the tokens, -1 if all tokens read the same source
static int token_dim_of_src(const ggml_tensor * node, int s) {
    switch (node->op) {
        case GGML_OP_MUL_MAT:
            return s == 0 ? -1 : 1;
        case GGML_OP_DSV4_HC_PRE:
            return s == 0 || ggml_get_op_params_i32(node, 1) != 0 ? 2 : 1;
        case GGML_OP_DSV4_HC_POST:
            return s == 1 ? 2 : 1;
        default:
            return node->src[s]->ne[last_dim(node)] == 1 ? -1 : last_dim(node);
    }
}

static bool has_tokens_last(const ggml_tensor * t, int dim, int64_t n_tokens) {
    return dim >= 1 && dim == last_dim(t) && t->ne[dim] == n_tokens;
}

static bool sources_can_be_sliced(const ggml_tensor * node, int64_t n_tokens) {
    for (int s = 0; s < GGML_MAX_SRC && node->src[s] != nullptr; ++s) {
        const int dim = token_dim_of_src(node, s);
        if (dim >= 0 && (node->src[s]->type != GGML_TYPE_F32 || !has_tokens_last(node->src[s], dim, n_tokens))) {
            return false;
        }
    }
    return true;
}

static bool is_sliceable_matmul(const ggml_tensor * node) {
    const ggml_tensor * w = node->src[0];
    return node->op == GGML_OP_MUL_MAT && w->op == GGML_OP_NONE && ggml_n_dims(w) == 2 &&
        (int64_t) ggml_nbytes(w) <= TOKEN_SLICE_MAX_WEIGHT_BYTES && w->ne[1] >= TOKEN_SLICE_MIN_MATMUL_ROWS;
}

static bool computes_tokens_alone(const ggml_tensor * node, int64_t n_tokens) {
    if (node->type != GGML_TYPE_F32 || node->view_src != nullptr || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        !ggml_is_contiguous(node) || !has_tokens_last(node, last_dim(node), n_tokens)) {
        return false;
    }
    switch (node->op) {
        case GGML_OP_RMS_NORM:
        case GGML_OP_MUL:
        case GGML_OP_SCALE:
        case GGML_OP_UNARY:
        case GGML_OP_DSV4_HC_PRE:
            break;
        case GGML_OP_DSV4_HC_POST:
            if (node->src[3] != nullptr) {
                return false;
            }
            break;
        case GGML_OP_MUL_MAT:
            if (!is_sliceable_matmul(node)) {
                return false;
            }
            break;
        default:
            return false;
    }
    return sources_can_be_sliced(node, n_tokens);
}

// a view whose tokens lie as far apart as those of the tensor it views
static bool keeps_tokens(const ggml_tensor * t, int64_t n_tokens) {
    if (!is_view(t) || !has_tokens_last(t, last_dim(t), n_tokens)) {
        return false;
    }
    const ggml_tensor * root = t->view_src;
    const int           dim  = last_dim(root);
    return has_tokens_last(root, dim, n_tokens) && t->nb[last_dim(t)] == root->nb[dim] && t->view_offs < root->nb[dim];
}

static int count_reads(const ggml_tensor * node, const ggml_tensor * t) {
    return (int) std::count(node->src, node->src + GGML_MAX_SRC, t);
}

static int count_reads(const ggml_cgraph * cgraph, int begin, int end, const ggml_tensor * t) {
    int n = 0;
    for (int i = begin; i < end; ++i) {
        n += count_reads(cgraph->nodes[i], t);
    }
    return n;
}

// reads of node k and of its views in [k, end) by nodes from end on; -1 if k is an output of the graph
static int count_reads_after(const ggml_cgraph * cgraph, int k, int end) {
    int n = 0;
    for (int i = k; i < end; ++i) {
        const ggml_tensor * t = cgraph->nodes[i];
        if (i != k && !(is_view(t) && t->view_src == cgraph->nodes[k])) {
            continue;
        }
        if (t->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return -1;
        }
        n += ggml_node_get_use_count(cgraph, i) - count_reads(cgraph, i + 1, end, t);
    }
    return n;
}

// the norm of an RMS_NORM + MUL pair, which one kernel computes without storing the norm
static bool is_fused_norm(const ggml_cgraph * cgraph, int i, const ggml_cuda_token_chain & chain) {
    if (i < chain.first || i >= chain.last || cgraph->nodes[i]->op != GGML_OP_RMS_NORM || !chain.is_temporary(cgraph->nodes[i])) {
        return false;
    }
    const ggml_tensor * mul = cgraph->nodes[i + 1];
    return mul->op == GGML_OP_MUL && mul->src[0] == cgraph->nodes[i] && token_dim_of_src(mul, 1) < 0 &&
        mul->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(mul->src[1]) && ggml_node_get_use_count(cgraph, i) == 1;
}

static int find_chain_end(const ggml_cgraph * cgraph, int first, int64_t n_tokens) {
    int end = first;
    while (end < cgraph->n_nodes &&
           (keeps_tokens(cgraph->nodes[end], n_tokens) || computes_tokens_alone(cgraph->nodes[end], n_tokens))) {
        ++end;
    }
    return end;
}

static void find_temporaries(const ggml_cgraph * cgraph, int first, int end, ggml_cuda_token_chain & chain) {
    for (int i = first; i < end; ++i) {
        const bool read = ggml_node_get_use_count(cgraph, i) > 0;
        if (read && !is_view(cgraph->nodes[i]) && count_reads_after(cgraph, i, end) == 0) {
            chain.temporary.push_back(cgraph->nodes[i]);
        }
    }
}

static bool is_result(const ggml_cgraph * cgraph, int begin, int end, const ggml_tensor * t) {
    return std::find(cgraph->nodes + begin, cgraph->nodes + end, root_of(t)) != cgraph->nodes + end;
}

static bool reads_result(const ggml_cgraph * cgraph, int first, int i) {
    const ggml_tensor * node = cgraph->nodes[i];
    return !is_view(node) && std::any_of(node->src, node->src + GGML_MAX_SRC, [&](const ggml_tensor * src) {
        return src != nullptr && is_result(cgraph, first, i, src);
    });
}

// the last node that gains from a slice in the cache
static int find_last_reader(const ggml_cgraph * cgraph, int first, int end) {
    int last = end - 1;
    while (last > first && !reads_result(cgraph, first, last)) {
        --last;
    }
    return last;
}

// the tensors that the nodes of a chain write, and the ones from outside that they read token by token
struct token_chain_memory {
    std::vector<const ggml_tensor *> written;
    std::vector<const ggml_tensor *> read;
    std::vector<const ggml_tensor *> reused; // written and then read
};

static void add_once(std::vector<const ggml_tensor *> & tensors, const ggml_tensor * t) {
    if (std::find(tensors.begin(), tensors.end(), t) == tensors.end()) {
        tensors.push_back(t);
    }
}

static token_chain_memory get_memory(const ggml_cgraph * cgraph, const ggml_cuda_token_chain & chain) {
    token_chain_memory mem;
    for (int i = chain.first; i <= chain.last; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (is_view(node)) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC && node->src[s] != nullptr; ++s) {
            const ggml_tensor * src = node->src[s];
            if (is_result(cgraph, chain.first, i, src)) {
                if (!is_fused_norm(cgraph, i - 1, chain) || src != cgraph->nodes[i - 1]) {
                    add_once(mem.reused, root_of(src));
                }
            } else if (token_dim_of_src(node, s) >= 0) {
                add_once(mem.read, src);
            }
        }
        if (!is_fused_norm(cgraph, i, chain)) {
            mem.written.push_back(node);
        }
    }
    return mem;
}

static int64_t bytes_per_token(const std::vector<const ggml_tensor *> & tensors, int64_t n_tokens) {
    int64_t n = 0;
    for (const ggml_tensor * t : tensors) {
        n += ggml_nbytes(t) / n_tokens;
    }
    return n;
}

static int skip_views(const ggml_cgraph * cgraph, int i, int last) {
    while (i <= last && is_view(cgraph->nodes[i])) {
        ++i;
    }
    return i;
}

static bool has_matmul(const ggml_cgraph * cgraph, const ggml_cuda_token_chain & chain) {
    return std::any_of(cgraph->nodes + chain.first, cgraph->nodes + chain.last + 1,
                       [](const ggml_tensor * t) { return t->op == GGML_OP_MUL_MAT; });
}

static int64_t get_slice(int64_t token_bytes, int64_t granularity) {
    const int64_t slice = TOKEN_SLICE_CACHE_BYTES / token_bytes;
    return std::max(slice - slice % granularity, granularity);
}

// whether one kernel can run the whole chain, which saves passes over the streams for any number of tokens
static bool has_mixer_kernel(const ggml_cgraph * cgraph, const ggml_cuda_token_chain & chain) {
    int up;
    int pre;
    return ggml_cuda_match_hc_up_pre(cgraph, chain, up, pre) ||
        (cgraph->nodes[chain.first]->op == GGML_OP_DSV4_HC_POST && is_fused_norm(cgraph, skip_views(cgraph, chain.first + 1, chain.last), chain));
}

bool ggml_cuda_match_token_chain(const ggml_cgraph * cgraph, int first, ggml_cuda_token_chain & chain) {
    const ggml_tensor * head = cgraph->nodes[first];
    if (head->op != GGML_OP_DSV4_HC_POST && !is_sliceable_matmul(head)) {
        return false;
    }
    if (ggml_cuda_info().devices[ggml_cuda_get_device()].cc != GGML_CUDA_CC_DGX_SPARK) {
        return false;
    }
    chain          = {};
    chain.first    = first;
    chain.n_tokens = head->ne[last_dim(head)];

    const int end = find_chain_end(cgraph, first, chain.n_tokens);
    if (end - first < 2) {
        return false;
    }
    find_temporaries(cgraph, first, end, chain);
    chain.last = find_last_reader(cgraph, first, end);

    const token_chain_memory mem = get_memory(cgraph, chain);
    chain.slice = get_slice(bytes_per_token(mem.written, chain.n_tokens) + bytes_per_token(mem.read, chain.n_tokens),
                            has_matmul(cgraph, chain) ? TOKEN_SLICE_MATMUL_GRANULARITY : TOKEN_SLICE_GRANULARITY);
    // results that fit into the cache as a whole gain nothing from slices
    if (bytes_per_token(mem.reused, chain.n_tokens) * chain.n_tokens > TOKEN_SLICE_CACHE_BYTES && chain.slice < chain.n_tokens) {
        return true;
    }
    chain.slice = chain.n_tokens;
    return chain.n_tokens >= MIXER_KERNEL_MIN_TOKENS && has_mixer_kernel(cgraph, chain);
}

static bool overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

static bool is_same_memory(const ggml_tensor * a, const ggml_tensor * b) {
    return a->data == b->data && ggml_are_same_shape(a, b) && ggml_are_same_stride(a, b);
}

// a node may work in place, but only where both tensors move with the slices or both stay
static bool can_share(const ggml_tensor * a, const ggml_tensor * b, const ggml_cuda_token_chain & chain) {
    return !overlap(a, b) || (is_same_memory(a, b) && chain.is_temporary(a) == chain.is_temporary(b));
}

bool ggml_cuda_token_chain_memory_ok(const ggml_cgraph * cgraph, const ggml_cuda_token_chain & chain) {
    const token_chain_memory mem = get_memory(cgraph, chain);
    for (const ggml_tensor * w : mem.written) {
        const auto ok = [&](const ggml_tensor * t) { return t == w || can_share(w, t, chain); };
        if (!std::all_of(mem.written.begin(), mem.written.end(), ok) || !std::all_of(mem.read.begin(), mem.read.end(), ok)) {
            return false;
        }
    }
    return true;
}

static bool is_gated_hc_pre(const ggml_tensor * node) {
    return node->op == GGML_OP_DSV4_HC_PRE && ggml_get_op_params_i32(node, 1) != 0;
}

static int count_reads_of_root(const ggml_tensor * node, const ggml_tensor * root) {
    return (int) std::count_if(node->src, node->src + GGML_MAX_SRC, [&](const ggml_tensor * src) {
        return src != nullptr && root_of(src) == root;
    });
}

// adds the reader at node i of the MUL or of its views to the match, false if it needs the values of the MUL in memory
static bool add_norm_reader(const ggml_cgraph * cgraph, int i, ggml_cuda_hc_norm_match & match) {
    const ggml_tensor * node = cgraph->nodes[i];
    const ggml_tensor * mul  = cgraph->nodes[match.mul];
    if (is_view(node)) {
        return (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ggml_nelements(node) == ggml_nelements(mul);
    }
    if (count_reads_of_root(node, mul) != 1) {
        return false;
    }
    if (node->op == GGML_OP_MUL_MAT && root_of(node->src[1]) == mul) {
        match.matmuls.push_back(node);
        return true;
    }
    if (is_gated_hc_pre(node) && ggml_are_same_shape(node->src[0], mul) && root_of(node->src[0]) == mul && match.pre < 0) {
        match.pre = i;
        return true;
    }
    return false;
}

static bool find_norm_readers(const ggml_cgraph * cgraph, ggml_cuda_hc_norm_match & match) {
    const ggml_tensor * mul = cgraph->nodes[match.mul];
    if (mul->flags & GGML_TENSOR_FLAG_OUTPUT) {
        return false;
    }
    int n_pending = ggml_node_get_use_count(cgraph, match.mul);
    for (int i = match.mul + 1; i < cgraph->n_nodes && n_pending > 0; ++i) {
        const int n_reads = count_reads_of_root(cgraph->nodes[i], mul);
        if (n_reads == 0) {
            continue;
        }
        if (!add_norm_reader(cgraph, i, match)) {
            return false;
        }
        n_pending += (is_view(cgraph->nodes[i]) ? ggml_node_get_use_count(cgraph, i) : 0) - n_reads;
    }
    return n_pending == 0 && match.pre >= 0 && !match.matmuls.empty();
}

bool ggml_cuda_match_hc_norm(const ggml_cgraph * cgraph, const ggml_cuda_token_chain & chain, ggml_cuda_hc_norm_match & match) {
    match      = {};
    match.post = chain.first;
    match.norm = skip_views(cgraph, chain.first + 1, chain.last);
    match.mul  = match.norm + 1;
    return cgraph->nodes[match.post]->op == GGML_OP_DSV4_HC_POST && is_fused_norm(cgraph, match.norm, chain) &&
        skip_views(cgraph, match.mul + 1, chain.last) > chain.last &&
        ggml_cuda_hc_post_norm_supported(cgraph->nodes[match.post], cgraph->nodes[match.norm], cgraph->nodes[match.mul]) &&
        find_norm_readers(cgraph, match);
}

bool ggml_cuda_match_hc_up_pre(const ggml_cgraph * cgraph, const ggml_cuda_token_chain & chain, int & up, int & pre) {
    up  = chain.first;
    pre = skip_views(cgraph, up + 1, chain.last);
    return pre == chain.last && cgraph->nodes[up]->op == GGML_OP_MUL_MAT && is_gated_hc_pre(cgraph->nodes[pre]) &&
        chain.is_temporary(cgraph->nodes[up]) && count_reads_of_root(cgraph->nodes[pre], cgraph->nodes[up]) == 1 &&
        root_of(cgraph->nodes[pre]->src[1]) == cgraph->nodes[up];
}

bool ggml_cuda_hc_norm_memory_ok(const ggml_cgraph * cgraph, const ggml_cuda_hc_norm_match & match) {
    const ggml_tensor * post = cgraph->nodes[match.post];
    return std::none_of(cgraph->nodes + match.mul + 1, cgraph->nodes + match.pre + 1, [&](const ggml_tensor * node) {
        return !is_view(node) && overlap(node, post);
    });
}

bool ggml_cuda_only_matmuls_read(const ggml_cgraph * cgraph, const int i, const std::vector<ggml_tensor *> & matmuls) {
    const ggml_tensor * t = cgraph->nodes[i];
    if (t->flags & GGML_TENSOR_FLAG_OUTPUT) {
        return false;
    }
    int n_pending = ggml_node_get_use_count(cgraph, i);
    for (int j = i + 1; j < cgraph->n_nodes && n_pending > 0; ++j) {
        const ggml_tensor * node    = cgraph->nodes[j];
        const int           n_reads = count_reads_of_root(node, t);
        if (n_reads == 0) {
            continue;
        }
        const bool is_matmul = n_reads == 1 && node->op == GGML_OP_MUL_MAT && root_of(node->src[1]) == t &&
            std::find(matmuls.begin(), matmuls.end(), node) != matmuls.end();
        if (!is_matmul && (!is_view(node) || (node->flags & GGML_TENSOR_FLAG_OUTPUT))) {
            return false;
        }
        n_pending += (is_view(node) ? ggml_node_get_use_count(cgraph, j) : 0) - n_reads;
    }
    return n_pending == 0;
}

// whether node i has no reader but node reader
static bool is_read_only_by(const ggml_cgraph * cgraph, const int i, const int reader) {
    const ggml_tensor * t = cgraph->nodes[i];
    return (t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ggml_node_get_use_count(cgraph, i) == 1 && count_reads(cgraph->nodes[reader], t) == 1;
}

// the SIGMOID -> SCALE at node first that computes the weights of the HC_POST behind it
static bool match_hc_post_gate(const ggml_cgraph * cgraph, const int first, ggml_cuda_hc_post_norm_match & match) {
    const int last = cgraph->n_nodes - 1;
    match.sigmoid  = first;
    match.scale    = skip_views(cgraph, first + 1, last);
    match.post     = skip_views(cgraph, match.scale + 1, last);
    if (match.post > last) {
        return false;
    }
    const ggml_tensor * sigmoid = cgraph->nodes[match.sigmoid];
    const ggml_tensor * scale   = cgraph->nodes[match.scale];
    const ggml_tensor * raw     = sigmoid->src[0];
    return ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID && scale->op == GGML_OP_SCALE && cgraph->nodes[match.post]->op == GGML_OP_DSV4_HC_POST &&
        raw->type == GGML_TYPE_F32 && raw->nb[0] == sizeof(float) && ggml_is_matrix(raw) &&
        ggml_get_op_params_f32(scale, 0) != 0.0f && ggml_get_op_params_f32(scale, 1) == 0.0f && cgraph->nodes[match.post]->src[2] == scale &&
        is_read_only_by(cgraph, match.sigmoid, match.scale) && is_read_only_by(cgraph, match.scale, match.post);
}

static bool match_hc_post_norm_nodes(const ggml_cgraph * cgraph, const int first, ggml_cuda_hc_post_norm_match & match) {
    const ggml_op op = cgraph->nodes[first]->op;
    match = {};
    if (op == GGML_OP_DSV4_HC_POST) {
        match.post = first;
    } else if (op != GGML_OP_UNARY || !match_hc_post_gate(cgraph, first, match)) {
        return false;
    }
    match.norm = skip_views(cgraph, match.post + 1, cgraph->n_nodes - 1);
    match.mul  = match.norm + 1;
    return match.mul < cgraph->n_nodes && cgraph->nodes[match.norm]->op == GGML_OP_RMS_NORM && cgraph->nodes[match.mul]->op == GGML_OP_MUL &&
        is_read_only_by(cgraph, match.norm, match.mul) && ggml_is_contiguous(cgraph->nodes[match.mul]) &&
        ggml_cuda_hc_post_norm_supported(cgraph->nodes[match.post], cgraph->nodes[match.norm], cgraph->nodes[match.mul]);
}

bool ggml_cuda_match_hc_post_norm(const ggml_cgraph * cgraph, const int first, ggml_cuda_hc_post_norm_match & match) {
    ggml_cuda_token_chain chain;
    return match_hc_post_norm_nodes(cgraph, first, match) && !ggml_cuda_match_token_chain(cgraph, match.post, chain);
}

bool ggml_cuda_match_hc_post_norm(const ggml_cgraph * cgraph, const ggml_cuda_token_chain & chain, ggml_cuda_hc_post_norm_match & match) {
    return chain.slice == chain.n_tokens && match_hc_post_norm_nodes(cgraph, chain.first, match) && skip_views(cgraph, match.mul + 1, chain.last) > chain.last;
}

struct sliced_node {
    ggml_tensor                           node;
    std::array<ggml_tensor, GGML_MAX_SRC> src;
};

static void take_slice(ggml_tensor & t, int dim, int64_t begin, int64_t count) {
    t.data    = (char *) t.data + begin * t.nb[dim];
    t.ne[dim] = count;
    for (int d = dim + 1; d < GGML_MAX_DIMS; ++d) {
        t.nb[d] = t.nb[d - 1] * t.ne[d - 1];
    }
}

static void slice_node(const ggml_cuda_token_chain & chain, const ggml_tensor * node, int64_t begin, int64_t count, sliced_node & out) {
    out.node = *node;
    take_slice(out.node, last_dim(node), chain.is_temporary(node) ? 0 : begin, count);
    for (int s = 0; s < GGML_MAX_SRC && node->src[s] != nullptr; ++s) {
        out.src[s]      = *node->src[s];
        out.node.src[s] = &out.src[s];
        const int dim = token_dim_of_src(node, s);
        if (dim >= 0) {
            take_slice(out.src[s], dim, chain.is_temporary(root_of(node->src[s])) ? 0 : begin, count);
        }
    }
}

static bool run_slice(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const ggml_cuda_token_chain & chain,
                      int64_t begin, int64_t count, const ggml_cuda_hc_norm * hc_norm, ggml_cuda_compute_node_t compute) {
    for (int i = chain.first; i <= chain.last; ++i) {
        if (is_view(cgraph->nodes[i])) {
            continue;
        }
        sliced_node cur;
        slice_node(chain, cgraph->nodes[i], begin, count, cur);
        if (is_fused_norm(cgraph, i, chain)) {
            sliced_node mul;
            slice_node(chain, cgraph->nodes[++i], begin, count, mul);
            mul.node.src[0] = &cur.node;
            ggml_cuda_op_rms_norm_fused(ctx, &cur.node, &mul.node);
        } else if (cur.node.op == GGML_OP_DSV4_HC_PRE && hc_norm != nullptr) {
            ggml_cuda_op_dsv4_hc_pre(ctx, &cur.node, hc_norm, begin);
        } else if (!compute(ctx, &cur.node)) {
            return false;
        }
    }
    return true;
}

bool ggml_cuda_run_token_chain(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const ggml_cuda_token_chain & chain,
                               const ggml_cuda_hc_norm * hc_norm, ggml_cuda_compute_node_t compute) {
    for (int64_t begin = 0; begin < chain.n_tokens; begin += chain.slice) {
        const int64_t count = std::min(chain.slice, chain.n_tokens - begin);
        if (!run_slice(ctx, cgraph, chain, begin, count, hc_norm, compute)) {
            return false;
        }
    }
    return true;
}
