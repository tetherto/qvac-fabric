#include "mmq-gdn-conv.cuh"
#include "f32-values.cuh"
#include "gdn-rec-idx.cuh"
#include "quantize.cuh"

#include <algorithm>

static constexpr ggml_prec GDN_PREC       = GGML_PREC_Q8;
static constexpr int       GDN_J          = 128; // columns of a tile
static constexpr int       GDN_TAPS       = 3;   // tokens before the current one that the conv reads
static constexpr int       GDN_STEP       = GDN_J - GDN_TAPS; // tokens per block, the tiles overlap by the taps
static constexpr int       GDN_NTHREADS   = 256;
static constexpr int       GDN_HEAD       = 128; // channels per block
static constexpr int64_t   GDN_MIN_TOKENS = 256;

struct mm_gdn_conv_args {
    const char *    w;
    const int *     y;
    const float *   conv_w;
    float *         hist;
    const int32_t * rec_idx;
    gdn_rec_idx_layout layout;
    ggml_cuda_f32_values dst;
    int64_t         stride_dst;
    int64_t         stride_hist;
    int             n_channels;
    int             n_tokens;
    int             n_norm;
    float           eps;
    int             blocks_per_row;
    int             stride_row_w;
    int             n_tiles;
};

// Conv, SiLU and the conv history of the tokens [t0, t0 + n_out) of one head, as in gdn_conv_deferred_cuda. s[i] holds the
// conv inputs of token t0 - GDN_TAPS + i and afterwards the outputs. Two threads share a channel, each does half of the tokens.
static __device__ __forceinline__ void gdn_conv_tile(const mm_gdn_conv_args & a, float (* s)[GDN_HEAD], const int head, const int t0, const int n_out) {
    constexpr int n_half = (GDN_STEP + 1) / 2;
    const int tid     = threadIdx.y*WARP_SIZE + threadIdx.x;
    const int c       = tid % GDN_HEAD;
    const int channel = head*GDN_HEAD + c;
    const int n_begin = tid / GDN_HEAD * n_half;
    const int n_end   = min(n_begin + n_half, n_out);

    float x[GDN_TAPS + 1];
#pragma unroll
    for (int i = 0; i < GDN_TAPS; ++i) {
        x[i] = s[n_begin + i][c];
    }
    float wc[GDN_TAPS + 1];
#pragma unroll
    for (int i = 0; i <= GDN_TAPS; ++i) {
        wc[i] = a.conv_w[(GDN_TAPS + 1)*channel + i];
    }
    float *   hist_out   = a.hist + a.rec_idx[2]*a.stride_hist;
    const int first_kept = a.n_tokens - min(a.n_tokens, a.layout.K) - GDN_TAPS;
    __syncthreads();

    for (int n = n_begin; n < n_end; ++n) {
        x[GDN_TAPS] = s[n + GDN_TAPS][c];
        if (t0 + n >= first_kept) {
            hist_out[(int64_t) (t0 + n - first_kept)*a.n_channels + channel] = x[GDN_TAPS];
        }
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i <= GDN_TAPS; ++i) {
            sum += x[i]*wc[i];
        }
        s[n + GDN_TAPS][c] = sum / (1.0f + expf(-sum));
#pragma unroll
        for (int i = 0; i < GDN_TAPS; ++i) {
            x[i] = x[i + 1];
        }
    }
}

// Writes the tokens of the tile, one warp per token. The first n_norm heads are L2-normalized. A lane holds every 32nd channel,
// so that the norm adds up in the order of gdn_conv_deferred_cuda and gives the same bits.
static __device__ __forceinline__ void gdn_conv_write(const mm_gdn_conv_args & a, const float (* s)[GDN_HEAD], const int head, const int t0, const int n_out) {
    constexpr int n_lane = GDN_HEAD / WARP_SIZE;
    for (int n = threadIdx.y; n < n_out; n += GDN_NTHREADS / WARP_SIZE) {
        float v[n_lane];
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < n_lane; ++i) {
            v[i] = s[n + GDN_TAPS][WARP_SIZE*i + threadIdx.x];
            sum += warp_reduce_sum(v[i]*v[i]);
        }
        const float scale = head < a.n_norm ? 1.0f / sqrtf(sum + a.eps) : 1.0f;
        const ggml_cuda_f32_values dst = a.dst + ((t0 + n)*a.stride_dst + head*GDN_HEAD + threadIdx.x);
#pragma unroll
        for (int i = 0; i < n_lane; ++i) {
            dst.store(WARP_SIZE*i, scale*v[i]);
        }
    }
}

// The grid is (column tiles of a band, heads, bands), see ggml_cuda_mmq_get_band.
template <ggml_type type>
__launch_bounds__(GDN_NTHREADS, 1)
static __global__ void mul_mat_q_gdn_conv(const mm_gdn_conv_args a) {
#ifdef TURING_MMA_AVAILABLE
    static_assert(ggml_cuda_mmq_get_nthreads(type, GDN_J, false, GDN_PREC) == GDN_NTHREADS && ggml_cuda_mmq_get_I(type, GDN_J, false, GDN_PREC) == GDN_HEAD,
                  "the tile has to match the MMQ configuration");
    const int jt   = blockIdx.z*gridDim.x + blockIdx.x;
    const int head = blockIdx.y;
    if (jt >= a.n_tiles) {
        return;
    }
    const int t0    = jt*GDN_STEP;
    const int col0  = max(t0 - GDN_TAPS, 0);
    const int n_out = min(GDN_STEP, a.n_tokens - t0);

    float sums[GDN_J*GDN_HEAD / GDN_NTHREADS] = {0.0f};
    mul_mat_q_accumulate<type, GDN_J, false, GDN_PREC, false>(
        sums, a.w, nullptr, head*GDN_HEAD*a.stride_row_w, a.y + col0*(sizeof(block_q8_1_mmq)/sizeof(int)), a.stride_row_w,
        a.n_tokens, GDN_HEAD - 1, 0, a.blocks_per_row, /*prefetch_x =*/ jt == 0);

    // the tiles are done, so their shared memory can hold the conv inputs
    extern __shared__ int data_mul_mat_q[];
    float (* s)[GDN_HEAD] = (float (*)[GDN_HEAD]) data_mul_mat_q;
    const int first = col0 - (t0 - GDN_TAPS);
    mul_mat_q_for_each_output<type, GDN_J, GDN_PREC>([&](const int c, const int i, const int j) {
        s[first + j][i] = sums[c];
    });
    const int tid = threadIdx.y*WARP_SIZE + threadIdx.x;
    if (jt == 0 && tid < GDN_HEAD) {
        const int     pending = max(0, min(a.rec_idx[0], a.layout.K));
        const float * hist_in = a.hist + a.rec_idx[1]*a.stride_hist;
#pragma unroll
        for (int i = 0; i < GDN_TAPS; ++i) {
            s[i][tid] = hist_in[(int64_t) gdn_window_column(a.rec_idx, a.layout, pending, GDN_TAPS, i)*a.n_channels + head*GDN_HEAD + tid];
        }
    }
    __syncthreads();
    gdn_conv_tile(a, s, head, t0, n_out);
    __syncthreads();
    gdn_conv_write(a, s, head, t0, n_out);
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif // TURING_MMA_AVAILABLE
}

static const ggml_tensor * root_of(const ggml_tensor * t) {
    return t->view_src != nullptr ? t->view_src : t;
}

static bool is_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
        t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
}

// The conv after node i_mm. Only operations on its history may come in between, they run before the matmul.
static int find_conv(const ggml_cgraph * cgraph, const int i_mm) {
    const ggml_tensor * hist = nullptr;
    for (int i = i_mm + 1; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (is_noop(node)) {
            continue;
        }
        if (node->op == GGML_OP_GDN_CONV_DEFERRED) {
            return root_of(node->src[0]) == cgraph->nodes[i_mm] && (hist == nullptr || hist == root_of(node->src[2])) ? i : -1;
        }
        if (node->op != GGML_OP_SCALE || node->view_src == nullptr || (hist != nullptr && hist != node->view_src)) {
            return -1;
        }
        hist = node->view_src;
    }
    return -1;
}

// whether t, a view of the matrix mm, covers only the rows from first_row on
static bool is_view_of_rows_from(const ggml_tensor * t, const ggml_tensor * mm, const int64_t first_row) {
    const size_t offset = t->view_offs % mm->nb[1];
    size_t       extent = ggml_element_size(t);
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (t->ne[d] == 1 || t->nb[d] % mm->nb[1] == 0) {
            continue;
        }
        extent += (t->ne[d] - 1)*t->nb[d];
    }
    return offset >= first_row*sizeof(float) && offset + extent <= mm->nb[1];
}

static int count_reads_of_root(const ggml_tensor * node, const ggml_tensor * root) {
    return (int) std::count_if(node->src, node->src + GGML_MAX_SRC, [&](const ggml_tensor * src) {
        return src != nullptr && root_of(src) == root;
    });
}

// whether node, which is not a view, reads only rows of the matmul from first_row on
static bool reads_rows_from(const ggml_tensor * node, const ggml_tensor * mm, const int64_t first_row) {
    return std::all_of(node->src, node->src + GGML_MAX_SRC, [&](const ggml_tensor * src) {
        return src == nullptr || root_of(src) != mm || is_view_of_rows_from(src, mm, first_row);
    });
}

// whether the conv is the only reader of the first n_channels rows of the matmul
static bool reads_alone(const ggml_cgraph * cgraph, const int i_mm, const int i_conv, const int64_t n_channels) {
    const ggml_tensor * mm = cgraph->nodes[i_mm];
    int n_pending = mm->flags & GGML_TENSOR_FLAG_OUTPUT ? -1 : ggml_node_get_use_count(cgraph, i_mm);
    for (int i = i_mm + 1; i < cgraph->n_nodes && n_pending > 0; ++i) {
        const ggml_tensor * node    = cgraph->nodes[i];
        const int           n_reads = count_reads_of_root(node, mm);
        if (n_reads == 0) {
            continue;
        }
        if (is_noop(node)) {
            if (node->flags & GGML_TENSOR_FLAG_OUTPUT) {
                return false;
            }
            n_pending += ggml_node_get_use_count(cgraph, i);
        } else if (i == i_conv ? n_reads != 1 : !reads_rows_from(node, mm, n_channels)) {
            return false;
        }
        n_pending -= n_reads;
    }
    return n_pending == 0;
}

// The last tile reads up to GDN_J - 1 columns past the end.
static size_t nbytes_src1_q8_1(const ggml_tensor * mm) {
    return (mm->ne[1]*GGML_PAD(mm->src[1]->ne[0], MATRIX_ROW_PADDING) / QK8_1_MMQ + GDN_J - 1)*sizeof(block_q8_1_mmq);
}

static bool is_supported_matmul(const ggml_tensor * mm, const int device) {
    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * x = mm->src[1];
    return mm->op == GGML_OP_MUL_MAT && ggml_cuda_info().devices[device].cc == GGML_CUDA_CC_DGX_SPARK && w->type == GGML_TYPE_Q8_0 &&
        ggml_is_matrix(w) && ggml_is_contiguous(w) && ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
        x->type == GGML_TYPE_F32 && ggml_is_matrix(x) && x->nb[0] == sizeof(float) && ggml_is_contiguous(mm) && mm->ne[1] >= GDN_MIN_TOKENS &&
        ggml_cuda_mmq_shared_src1_nbytes(mm, device) >= nbytes_src1_q8_1(mm);
}

static bool is_supported_conv(const ggml_tensor * conv, const ggml_tensor * mm) {
    const ggml_tensor * x = conv->src[0];
    const int           K = ggml_get_op_params_i32(conv, 0);
    return x->view_offs == 0 && x->nb[0] == sizeof(float) && x->nb[1] == mm->nb[1] && x->ne[1] == mm->ne[1] && x->ne[2] == 1 && x->ne[3] == 1 &&
        x->ne[0] % GDN_HEAD == 0 && ggml_get_op_params_i32(conv, 2) == GDN_HEAD && conv->src[1]->ne[0] == GDN_TAPS + 1 &&
        !gdn_rec_idx_layout_of(conv).ragged && mm->ne[1] >= K + GDN_TAPS; // blocks of more than K tokens are never appended
}

int ggml_cuda_match_mm_gdn_conv(const ggml_cgraph * cgraph, const int i_mm, const int device) {
    const ggml_tensor * mm = cgraph->nodes[i_mm];
    if (!is_supported_matmul(mm, device)) {
        return -1;
    }
    const int i_conv = find_conv(cgraph, i_mm);
    if (i_conv < 0 || !is_supported_conv(cgraph->nodes[i_conv], mm)) {
        return -1;
    }
    return reads_alone(cgraph, i_mm, i_conv, cgraph->nodes[i_conv]->src[0]->ne[0]) ? i_conv : -1;
}

ggml_cuda_bf16_results::part ggml_cuda_mm_gdn_conv_gate(const ggml_tensor * mm, const int64_t n_channels) {
    return { n_channels*mm->nb[0], ggml_nbytes(mm) };
}

static void quantize_src1(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const ggml_cuda_mmq_shared_src1 & copy) {
    const ggml_tensor * x = mm->src[1];
    if (*copy.quantized) {
        return;
    }
    const int64_t stride = x->nb[1] / sizeof(float);
    quantize_mmq_q8_1_cuda((const float *) x->data, nullptr, copy.q8_1, mm->src[0]->type, x->ne[0], stride, stride*x->ne[1], stride*x->ne[1],
                           GGML_PAD(x->ne[0], MATRIX_ROW_PADDING), x->ne[1], 1, 1, ctx.stream());
    CUDA_CHECK(cudaGetLastError());
    *copy.quantized = true;
}

// the matmul for the rows from first_row on
static void mul_mat_rows_from(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const int64_t first_row, const ggml_cuda_mmq_shared_src1 & src1) {
    ggml_tensor w   = *mm->src[0];
    ggml_tensor dst = *mm;
    if (ctx.bf16_results.write(mm, ggml_cuda_mm_gdn_conv_gate(mm, first_row))) {
        dst.type = GGML_TYPE_BF16;
        std::transform(mm->nb, mm->nb + GGML_MAX_DIMS, dst.nb, [](const size_t nb) { return nb/2; });
    }
    w.ne[1]   -= first_row;
    w.data     = (char *) w.data + first_row*w.nb[1];
    dst.ne[0] -= first_row;
    dst.data   = (char *) dst.data + first_row*dst.nb[0];
    dst.src[0] = &w;
    ggml_cuda_mul_mat_q(ctx, &w, mm->src[1], nullptr, &dst, nullptr, &src1);
}

static void launch_mm_gdn_conv(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const ggml_tensor * conv, const char * y) {
    const int           cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_tensor * w  = mm->src[0];

    mm_gdn_conv_args args;
    args.w              = (const char *) w->data;
    args.y              = (const int *) y;
    args.conv_w         = (const float *) conv->src[1]->data;
    args.hist           = (float *) conv->src[2]->data;
    args.rec_idx        = (const int32_t *) conv->src[3]->data;
    args.layout         = gdn_rec_idx_layout_of(conv);
    args.dst            = { conv->data, ctx.bf16_results.write(conv) };
    args.stride_dst     = conv->nb[1] / sizeof(float);
    args.stride_hist    = conv->src[2]->nb[1] / sizeof(float);
    args.n_channels     = conv->ne[0];
    args.n_tokens       = conv->ne[1];
    args.n_norm         = ggml_get_op_params_i32(conv, 1);
    args.eps            = ggml_get_op_params_f32(conv, 3);
    args.blocks_per_row = w->ne[0] / ggml_blck_size(w->type);
    args.stride_row_w   = w->nb[1] / ggml_type_size(w->type);
    args.n_tiles        = (args.n_tokens + GDN_STEP - 1) / GDN_STEP;

    const int64_t nbytes_tile = w->ne[0]*GDN_J / QK8_1_MMQ*sizeof(block_q8_1_mmq);
    const int     band        = ggml_cuda_mmq_get_band(cc, nbytes_tile, args.n_tiles, MMQ_MAX_GRID_YZ);
    const dim3    grid(band, args.n_channels / GDN_HEAD, (args.n_tiles + band - 1) / band);

    const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(GGML_TYPE_Q8_0, GDN_J, /*fallback =*/ false, cc, GDN_PREC);
    GGML_ASSERT(config.nthreads == GDN_NTHREADS && config.I == GDN_HEAD);
    const size_t nbytes_shared = std::max<size_t>(mmq_get_nbytes_shared(config, cc), (GDN_J + GDN_TAPS)*GDN_HEAD*sizeof(float));
    CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_q_gdn_conv<GGML_TYPE_Q8_0>, nbytes_shared);
    mul_mat_q_gdn_conv<GGML_TYPE_Q8_0><<<grid, dim3(WARP_SIZE, GDN_NTHREADS/WARP_SIZE, 1), nbytes_shared, ctx.stream()>>>(args);
    CUDA_CHECK(cudaGetLastError());
    ctx.bf16_count += args.dst.bf16;
}

void ggml_cuda_op_mm_gdn_conv(ggml_backend_cuda_context & ctx, ggml_tensor * mm, ggml_tensor * conv, const ggml_cuda_mmq_shared_src1 * shared_src1) {
    bool                       quantized = false;
    ggml_cuda_pool_alloc<char> private_copy(ctx.pool());
    ggml_cuda_mmq_shared_src1  src1;
    if (shared_src1 != nullptr) {
        src1 = *shared_src1;
    } else {
        src1.nbytes    = ggml_cuda_mmq_shared_src1_nbytes(mm, ctx.device);
        src1.q8_1      = private_copy.alloc(src1.nbytes);
        src1.quantized = &quantized;
    }
    quantize_src1(ctx, mm, src1);
    if (conv->ne[0] < mm->ne[0]) {
        mul_mat_rows_from(ctx, mm, conv->ne[0], src1);
    }
    launch_mm_gdn_conv(ctx, mm, conv, src1.q8_1);
}
