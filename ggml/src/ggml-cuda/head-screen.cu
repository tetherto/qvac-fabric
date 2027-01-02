#include "head-screen.cuh"

#include "convert.cuh"
#include "mma.cuh"
#include "quantize.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <cstdlib>
#include <map>
#include <mutex>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// Rows and inputs are compared under one random rotation, which spreads the error of the 2-bit copy evenly: a score is off by more
// than SCREEN_Z standard deviations with a chance of about 1e-14.
static constexpr int   SCREEN_K         = 2048;
static constexpr float SCREEN_Z         = 8.0f;
static constexpr float SCREEN_INPUT_ERR = 0.02f; // share of an input's length that int8 may lose before the margin grows

static constexpr int SCREEN_MIN_ROWS       = 1 << 15;
static constexpr int SCREEN_MAX_INPUTS     = 64;
static constexpr int SCREEN_TILE_ROWS      = 16; // rows and inputs of one matrix product of the first pass
static constexpr int SCREEN_TILE_INPUTS    = 8;
static constexpr int SCREEN_STRIDES        = WARP_SIZE / 4; // uint4 of a row of codes per thread of the first pass
static constexpr int SCREEN_PASS_ROWS      = 64; // rows that a warp of the first pass computes at once
static constexpr int SCREEN_ROWS_PER_BLOCK = 256;
static constexpr int SCREEN_ROWS_PER_CHUNK = 1024; // rows of one block of the second pass
static constexpr int SCREEN_PACK_ROWS      = 4096; // rows dequantized at once

static constexpr int SCREEN_ROTATE_THREADS = 256;
static constexpr int SCREEN_SCORE_THREADS  = 128;
static constexpr int SCREEN_ROW_WORDS      = SCREEN_K / 16; // 16 codes of 2 bits per word
static constexpr int SCREEN_INPUT_WORDS    = SCREEN_K / 4;

struct head_screen_input {
    float scale;
    float offset;
    float margin; // of a row with margin 1
    float tau;    // exact score of the best guess
};

// What the kernels share: the copy of the head, then the workspace of one launch
struct head_screen_args {
    const uint4 * codes;   // [n_rows][WARP_SIZE], lane l holds the values [64l, 64l + 64)
    const float * scales;  // [n_rows]
    const float * margins; // [n_rows]
    int64_t       n_rows;
    int           n_inputs;

    int4 *               x8;     // the rotated inputs, see head_screen_store_input
    head_screen_input *  inputs; // [n_inputs]
    unsigned long long * best;   // [n_inputs] score and row, see head_screen_key
    float *              scores; // [n_inputs][n_rows]
};

// compares like (score, row), with -0.0 equal to 0.0
static __device__ __forceinline__ unsigned long long head_screen_key(const float score, const uint32_t row) {
    const uint32_t bits  = score == 0.0f ? 0 : __float_as_uint(score);
    const uint32_t order = bits >> 31 ? ~bits : bits | 0x80000000u;
    return (unsigned long long) order << 32 | row;
}

static __device__ __forceinline__ uint32_t head_screen_key_row(const unsigned long long key) {
    return (uint32_t) key;
}

static __device__ __forceinline__ float head_screen_sign(const uint32_t round, const uint32_t i) {
    uint32_t h = (i + round * SCREEN_K + 1) * 0x9E3779B1u;
    h = (h ^ (h >> 15)) * 0x85EBCA77u;
    h = (h ^ (h >> 13)) * 0xC2B2AE3Du;
    return (h >> 16) & 1 ? -1.0f : 1.0f;
}

static __device__ __forceinline__ void head_screen_butterfly(float * v, const int i, const int step) {
    const int   lo = ((i & ~(step - 1)) << 1) | (i & (step - 1));
    const float a  = v[lo];
    const float b  = v[lo + step];
    v[lo]        = a + b;
    v[lo + step] = a - b;
}

static __device__ __forceinline__ void head_screen_hadamard(float * v) {
    for (int step = 1; step < SCREEN_K; step <<= 1) {
        __syncthreads();
#pragma unroll
        for (int i = threadIdx.x; i < SCREEN_K / 2; i += SCREEN_ROTATE_THREADS) {
            head_screen_butterfly(v, i, step);
        }
    }
}

// three rounds of random signs and a Hadamard transform, which keep the length of v (shared memory)
static __device__ __forceinline__ void head_screen_rotate(float * v) {
    const float norm = 1.0f / sqrtf((float) SCREEN_K);
    for (int round = 0; round < 3; ++round) {
        __syncthreads();
#pragma unroll
        for (int i = threadIdx.x; i < SCREEN_K; i += SCREEN_ROTATE_THREADS) {
            v[i] *= head_screen_sign(round, i) * norm;
        }
        head_screen_hadamard(v);
    }
    __syncthreads();
}

// the sums of x and y and the largest z over the threads of the block, for every thread; tmp is shared memory
static __device__ __forceinline__ float3 head_screen_reduce(float3 part, float3 * tmp) {
    __syncthreads();
    tmp[threadIdx.x] = part;
    __syncthreads();
    for (int s = SCREEN_ROTATE_THREADS / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            const float3 a = tmp[threadIdx.x];
            const float3 b = tmp[threadIdx.x + s];
            tmp[threadIdx.x] = make_float3(a.x + b.x, a.y + b.y, max(a.z, b.z));
        }
        __syncthreads();
    }
    return tmp[0];
}

static __device__ __forceinline__ int head_screen_code(const float v, const float inv_step) {
    return (int) min(max(floorf(v * inv_step) + 2.0f, 0.0f), 3.0f);
}

// 16 codes: four bytes of four codes, so that one shift and mask gives the codes of four values in a row
static __device__ __forceinline__ uint32_t head_screen_pack_word(const float * v, const float inv_step) {
    uint32_t word = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        word |= (uint32_t) head_screen_code(v[i], inv_step) << (8 * (i % 4) + 2 * (i / 4));
    }
    return word;
}

// one row per block: 2-bit codes with the levels -1.5 to 1.5 and one scale
static __global__ void head_screen_pack(const float * rows, uint32_t * codes, float * scales, float * margins) {
    __shared__ float  v[SCREEN_K];
    __shared__ float3 tmp[SCREEN_ROTATE_THREADS];

    const int64_t row = blockIdx.x;
#pragma unroll
    for (int i = threadIdx.x; i < SCREEN_K; i += SCREEN_ROTATE_THREADS) {
        v[i] = rows[row * SCREEN_K + i];
    }
    head_screen_rotate(v);

    float ww = 0.0f;
#pragma unroll
    for (int i = threadIdx.x; i < SCREEN_K; i += SCREEN_ROTATE_THREADS) {
        ww += v[i] * v[i];
    }
    ww = head_screen_reduce(make_float3(ww, 0.0f, 0.0f), tmp).x;
    const float inv_step = ww > 0.0f ? sqrtf((float) SCREEN_K / ww) : 0.0f;

    float cw = 0.0f;
    float cc = 0.0f;
#pragma unroll
    for (int i = threadIdx.x; i < SCREEN_K; i += SCREEN_ROTATE_THREADS) {
        const float c = head_screen_code(v[i], inv_step) - 1.5f;
        cw += c * v[i];
        cc += c * c;
    }
    const float3 dots = head_screen_reduce(make_float3(cw, cc, 0.0f), tmp);

    if (threadIdx.x == 0) {
        // the scale that leaves an error at a right angle to the row, so that a row close to the input has no bias
        const float scale = ww > 0.0f ? ww / dots.x : 0.0f;
        const float len   = scale * sqrtf(dots.y);
        scales[row]  = scale;
        margins[row] = sqrtf(max(len * len - ww, 0.0f)) + SCREEN_INPUT_ERR * len;
    }
    if (threadIdx.x < SCREEN_ROW_WORDS) {
        codes[row * SCREEN_ROW_WORDS + threadIdx.x] = head_screen_pack_word(v + 16 * threadIdx.x, inv_step);
    }
}

// one input per block, rotated like the rows and rounded to int8
// Word w of an input has the values that the word w / 4 of a row's codes has at every fourth place from w % 4 on. The words lie in
// the order in which the threads of the first pass read them.
static __device__ __forceinline__ void head_screen_store_input(const head_screen_args & args, const int input, const int w, const uint32_t word) {
    const int column = w / 16; // the uint4 of the codes
    const int lane   = input % SCREEN_TILE_INPUTS * 4 + column % 4;
    const int load   = (input / SCREEN_TILE_INPUTS * SCREEN_STRIDES + column / 4) * 4 + w / 4 % 4;
    ((uint32_t *) &args.x8[load * WARP_SIZE + lane])[w % 4] = word;
}

static __device__ __forceinline__ uint32_t head_screen_component(const uint4 & v, const int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

static __global__ void head_screen_rotate_inputs(const float * x, const head_screen_args args) {
    __shared__ float  v[SCREEN_K];
    __shared__ float3 tmp[SCREEN_ROTATE_THREADS];

    const int input = blockIdx.x;
#pragma unroll
    for (int i = threadIdx.x; i < SCREEN_K; i += SCREEN_ROTATE_THREADS) {
        v[i] = x[(int64_t) input * SCREEN_K + i];
    }
    head_screen_rotate(v);

    float3 part = make_float3(0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int i = threadIdx.x; i < SCREEN_K; i += SCREEN_ROTATE_THREADS) {
        part.x += v[i] * v[i];
        part.z = max(part.z, fabsf(v[i]));
    }
    const float3 stats     = head_screen_reduce(part, tmp);
    const float  scale     = stats.z / 127.0f;
    const float  inv_scale = scale > 0.0f ? 1.0f / scale : 0.0f;

    part = make_float3(0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int w = threadIdx.x; w < SCREEN_INPUT_WORDS; w += SCREEN_ROTATE_THREADS) {
        uint32_t word = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float value = v[4 * w + b];
            const float q     = min(max(roundf(value * inv_scale), -127.0f), 127.0f);
            const float lost  = value - q * scale;
            part.x += q;
            part.y += lost * lost;
            word |= (uint32_t) ((int) q & 0xFF) << (8 * b);
        }
        head_screen_store_input(args, input, w, word);
    }
    const float3 sums = head_screen_reduce(part, tmp);

    if (threadIdx.x == 0) {
        const float len  = sqrtf(stats.x);
        const float grow = len > 0.0f ? max(1.0f, sqrtf(sums.y) / (len * SCREEN_INPUT_ERR)) : 1.0f;
        args.inputs[input] = { scale, -1.5f * scale * sums.x, SCREEN_Z / sqrtf((float) SCREEN_K) * len * grow, 0.0f };
        args.best[input]   = 0;
    }
}

static __device__ __forceinline__ unsigned long long head_screen_warp_best(unsigned long long best, const int first_offset) {
    for (int offset = first_offset; offset < WARP_SIZE; offset <<= 1) {
        best = max(best, __shfl_xor_sync(0xFFFFFFFF, best, offset));
    }
    return best;
}

// The first pass: the estimated scores and the best row of each input. A warp computes n_row_tiles x n_groups tiles of 16 rows and
// 8 inputs, with the sums in registers: the inputs, as large as the L1 cache, are then read once for all of these rows.
// Thread t holds the rows t/4 and t/4 + 8 and the input t/4 of a tile, and of each of them the uint4 t%4, t%4 + 4, ...
template <int n_groups>
static __global__ void head_screen_estimate(const head_screen_args args) {
#ifdef TURING_MMA_AVAILABLE
    using namespace ggml_cuda_mma;
    typedef tile<SCREEN_TILE_ROWS, 8, int>                  tile_rows;
    typedef tile<SCREEN_TILE_INPUTS, 8, int>                tile_inputs;
    typedef tile<SCREEN_TILE_ROWS, SCREEN_TILE_INPUTS, int> tile_sums;
    constexpr int n_row_tiles = SCREEN_PASS_ROWS / SCREEN_TILE_ROWS;

    __shared__ unsigned long long best[n_groups][2][WARP_SIZE];

    const int lane = threadIdx.x;
#pragma unroll
    for (int i = 0; i < n_groups * 2; ++i) {
        best[i / 2][i % 2][lane] = 0;
    }

    const int64_t row_begin = (int64_t) blockIdx.x * SCREEN_ROWS_PER_BLOCK;
    for (int64_t row0 = row_begin; row0 < min(row_begin + SCREEN_ROWS_PER_BLOCK, args.n_rows); row0 += SCREEN_PASS_ROWS) {
        tile_sums sums[n_row_tiles][n_groups];

        for (int stride = 0; stride < SCREEN_STRIDES; ++stride) {
            uint4 codes[n_row_tiles][2];
#pragma unroll
            for (int i = 0; i < n_row_tiles * 2; ++i) {
                const int64_t row = min(row0 + i * (SCREEN_TILE_ROWS / 2) + lane / 4, args.n_rows - 1);
                codes[i / 2][i % 2] = args.codes[row * WARP_SIZE + 4 * stride + lane % 4];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int4 x[n_groups];
#pragma unroll
                for (int group = 0; group < n_groups; ++group) {
                    x[group] = args.x8[((group * SCREEN_STRIDES + stride) * 4 + i) * WARP_SIZE + lane];
                }
#pragma unroll
                for (int k = 0; k < 2; ++k) {
#pragma unroll
                    for (int t = 0; t < n_row_tiles; ++t) {
                        const uint32_t words[2] = { head_screen_component(codes[t][0], i), head_screen_component(codes[t][1], i) };
                        tile_rows rows;
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            rows.x[l] = (words[l % 2] >> (4 * k + 2 * (l / 2))) & 0x03030303;
                        }
#pragma unroll
                        for (int group = 0; group < n_groups; ++group) {
                            tile_inputs inputs;
                            inputs.x[0] = k == 0 ? x[group].x : x[group].z;
                            inputs.x[1] = k == 0 ? x[group].y : x[group].w;
                            mma(sums[t][group], rows, inputs);
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int i = 0; i < n_groups * 2; ++i) {
            const int input = i / 2 * SCREEN_TILE_INPUTS + tile_sums::get_j(i % 2);
            if (input < args.n_inputs) {
                const head_screen_input info  = args.inputs[input];
                unsigned long long      found = best[i / 2][i % 2][lane];
#pragma unroll
                for (int t = 0; t < n_row_tiles * 2; ++t) {
                    const int64_t row = row0 + t * (SCREEN_TILE_ROWS / 2) + lane / 4;
                    if (row < args.n_rows) {
                        const float score = args.scales[row] * (info.scale * sums[t / 2][i / 2].x[t % 2 * 2 + i % 2] + info.offset);
                        args.scores[input * args.n_rows + row] = score;
                        found = max(found, head_screen_key(score, row));
                    }
                }
                best[i / 2][i % 2][lane] = found;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < n_groups * 2; ++i) {
        const int                input = i / 2 * SCREEN_TILE_INPUTS + tile_sums::get_j(i % 2);
        const unsigned long long found = head_screen_warp_best(best[i / 2][i % 2][lane], 4);
        if (lane < 4 && input < args.n_inputs) {
            atomicMax(&args.best[input], found);
        }
    }
#else
    GGML_UNUSED(args);
    NO_DEVICE_CODE;
#endif // TURING_MMA_AVAILABLE
}

template <ggml_type type> struct head_screen_dot_traits;
template <> struct head_screen_dot_traits<GGML_TYPE_Q8_0> {
    static constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
    static __device__ __forceinline__ float dot(const void * x, const block_q8_1 * y, const int kbx, const int iqs) {
        return vec_dot_q8_0_q8_1(x, y, kbx, iqs);
    }
};
template <> struct head_screen_dot_traits<GGML_TYPE_Q6_K> {
    static constexpr int vdr = VDR_Q6_K_Q8_1_MMVQ;
    static __device__ __forceinline__ float dot(const void * x, const block_q8_1 * y, const int kbx, const int iqs) {
        return vec_dot_q6_K_q8_1(x, y, kbx, iqs);
    }
};

// the score of a row as the mat-vec computes it, for the first thread of the block; tmp is shared memory
template <ggml_type type>
static __device__ __forceinline__ float head_screen_exact(const void * head, const block_q8_1 * y, const int row, float * tmp) {
    using traits = head_screen_dot_traits<type>;
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int qi = ggml_cuda_type_traits<type>::qi;
    constexpr int blocks_per_row  = SCREEN_K / qk;
    constexpr int blocks_per_iter = traits::vdr * SCREEN_SCORE_THREADS / qi;

    const int tid = threadIdx.x;
    float     sum = 0.0f;
    for (int kbx = tid / (qi / traits::vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
        sum += traits::dot(head, y + kbx * (qk / QK8_1), row * blocks_per_row + kbx, traits::vdr * (tid % (qi / traits::vdr)));
    }
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFF, sum, offset);
    }
    if (tid % WARP_SIZE == 0) {
        tmp[tid / WARP_SIZE] = sum;
    }
    __syncthreads();
    if (tid == 0) {
#pragma unroll
        for (int w = 1; w < SCREEN_SCORE_THREADS / WARP_SIZE; ++w) {
            sum += tmp[w];
        }
    }
    __syncthreads();
    return sum;
}

// one input per block: the exact score of the row with the best estimate
template <ggml_type type>
static __global__ void head_screen_guess(const void * head, const block_q8_1 * y, const head_screen_args args) {
    __shared__ float tmp[SCREEN_SCORE_THREADS / WARP_SIZE];

    const int   input = blockIdx.x;
    const int   row   = head_screen_key_row(args.best[input]);
    const float score = head_screen_exact<type>(head, y + (int64_t) input * (SCREEN_K / QK8_1), row, tmp);
    if (threadIdx.x == 0) {
        args.inputs[input].tau = score;
        args.best[input]       = head_screen_key(score, row);
    }
}

// the rows of the block's chunk whose estimate plus margin reaches the exact score of the guess; count and list are shared memory
static __device__ __forceinline__ void head_screen_list(const head_screen_args & args, const int input, const int64_t row0, int * count, uint16_t * list) {
    const head_screen_input info = args.inputs[input];
#pragma unroll
    for (int i = threadIdx.x; i < SCREEN_ROWS_PER_CHUNK; i += SCREEN_SCORE_THREADS) {
        const int64_t row = row0 + i;
        if (row < args.n_rows && args.scores[input * args.n_rows + row] + info.margin * args.margins[row] >= info.tau) {
            list[atomicAdd(count, 1)] = i;
        }
    }
}

// The second pass: the exact scores of the rows that the first pass cannot rule out. One chunk of rows and one input per block.
template <ggml_type type>
static __global__ void head_screen_refine(const void * head, const block_q8_1 * y, const head_screen_args args) {
    __shared__ float    tmp[SCREEN_SCORE_THREADS / WARP_SIZE];
    __shared__ uint16_t list[SCREEN_ROWS_PER_CHUNK];
    __shared__ int      count;

    const int     input = blockIdx.y;
    const int64_t row0  = (int64_t) blockIdx.x * SCREEN_ROWS_PER_CHUNK;
    if (threadIdx.x == 0) {
        count = 0;
    }
    __syncthreads();
    head_screen_list(args, input, row0, &count, list);
    __syncthreads();

    const int          n_rows = count;
    unsigned long long best   = 0;
    for (int i = 0; i < n_rows; ++i) {
        const int   row   = row0 + list[i];
        const float score = head_screen_exact<type>(head, y + (int64_t) input * (SCREEN_K / QK8_1), row, tmp);
        best = max(best, head_screen_key(score, row));
    }
    if (threadIdx.x == 0 && n_rows > 0) {
        atomicMax(&args.best[input], best);
    }
}

// -1 for an input with a NaN, as the arg-max of its logits
static __global__ void head_screen_pick(const head_screen_args args, int32_t * dst) {
    const int input = threadIdx.x;
    if (input < args.n_inputs) {
        dst[input] = __isnanf(args.inputs[input].tau) ? -1 : (int32_t) head_screen_key_row(args.best[input]);
    }
}

// The copy of a head: codes, scales and margins. The estimate reads whole batches, so the rows are padded.
struct head_screen_layout {
    int64_t n_rows_padded;
    size_t  offset_scales;
    size_t  offset_margins;
    size_t  nbytes;
};

static head_screen_layout head_screen_get_layout(const int64_t n_rows) {
    const int64_t n_rows_padded = GGML_PAD(n_rows, WARP_SIZE);
    const size_t  nbytes_codes  = n_rows_padded * SCREEN_ROW_WORDS * sizeof(uint32_t);
    const size_t  nbytes_floats = GGML_PAD(n_rows_padded * sizeof(float), 128);
    return { n_rows_padded, nbytes_codes, nbytes_codes + nbytes_floats, nbytes_codes + 2 * nbytes_floats };
}

bool ggml_cuda_head_screen_available(const int device) {
    return ggml_cuda_info().devices[device].cc >= GGML_CUDA_CC_TURING; // the first pass needs matrix units
}

struct ggml_cuda_head_copy {
    int                     device;
    const void *            root; // data of the stored head
    int64_t                 n_rows;
    size_t                  nbytes;
    ggml_cuda_write_counter n_writes;
    uint64_t                n_writes_before; // the copy was made
    void *                  data = nullptr;

    ggml_cuda_head_copy(const int device, const ggml_tensor * root, const ggml_cuda_write_counter & n_writes) :
        device(device), root(root->data), n_rows(root->ne[1]), nbytes(head_screen_get_layout(n_rows).nbytes), n_writes(n_writes),
        n_writes_before(n_writes->load()) {
        if (cudaMalloc(&data, nbytes) != cudaSuccess) {
            (void) cudaGetLastError();
            data = nullptr;
        }
    }

    ~ggml_cuda_head_copy() {
        if (data != nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaFree(data));
        }
    }

    bool is_copy_of(const ggml_tensor * tensor) const {
        return root == tensor->data && n_rows == tensor->ne[1];
    }

    bool is_stale() const {
        return n_writes->load() != n_writes_before;
    }

    ggml_cuda_head_copy(const ggml_cuda_head_copy &) = delete;
    ggml_cuda_head_copy & operator=(const ggml_cuda_head_copy &) = delete;
};

static const ggml_tensor * head_screen_root(const ggml_tensor * head) {
    return head->view_src != nullptr ? head->view_src : head;
}

// the kernels read the rows [first, first + n) of the copy, those of a view
static head_screen_args head_screen_args_of_rows(const ggml_cuda_head_copy & copy, const int64_t first, const int64_t n) {
    const head_screen_layout layout = head_screen_get_layout(copy.n_rows);
    head_screen_args args = {};
    args.codes   = (const uint4 *) copy.data + first * WARP_SIZE;
    args.scales  = (const float *) ((const char *) copy.data + layout.offset_scales)  + first;
    args.margins = (const float *) ((const char *) copy.data + layout.offset_margins) + first;
    args.n_rows  = n;
    return args;
}

static head_screen_args head_screen_args_of(const ggml_cuda_head_copy & copy, const ggml_tensor * head) {
    return head_screen_args_of_rows(copy, head->view_offs / head->nb[1], head->ne[1]);
}

static bool head_screen_type_supported(const ggml_tensor * head) {
    return (head->type == GGML_TYPE_Q8_0 || head->type == GGML_TYPE_Q6_K) && ggml_is_matrix(head) && ggml_is_contiguous(head) &&
        head->ne[0] == SCREEN_K && ggml_nelements(head) / ggml_blck_size(head->type) <= INT32_MAX;
}

bool ggml_cuda_head_screen_shape_supported(const ggml_tensor * head) {
    const ggml_tensor * root = head_screen_root(head);
    return head_screen_type_supported(head) && head->ne[1] >= SCREEN_MIN_ROWS && head_screen_type_supported(root) && head->type == root->type &&
        head->view_offs % head->nb[1] == 0;
}

size_t ggml_cuda_head_screen_nbytes(const ggml_tensor * head) {
    return head_screen_get_layout(head_screen_root(head)->ne[1]).nbytes;
}

size_t ggml_cuda_head_screen_nbytes_held(const ggml_backend_cuda_context & ctx) {
    return ctx.head_screen.copy != nullptr ? ctx.head_screen.copy->nbytes : 0;
}

static bool head_screen_rows_supported(const ggml_tensor * t, const ggml_type type) {
    return t->type == type && ggml_is_matrix(t) && ggml_is_contiguous(t);
}

bool ggml_cuda_head_estimate_supported(const ggml_tensor * logits) {
    return ggml_cuda_head_screen_shape_supported(logits->src[0]) && logits->ne[1] <= SCREEN_MAX_INPUTS &&
        head_screen_rows_supported(logits->src[1], GGML_TYPE_F32) && head_screen_rows_supported(logits, GGML_TYPE_F32);
}

bool ggml_cuda_head_screen_supported(const ggml_tensor * logits, const ggml_tensor * argmax) {
    return ggml_cuda_head_estimate_supported(logits) && head_screen_rows_supported(argmax, GGML_TYPE_I32);
}

static void head_screen_pack_rows(ggml_backend_cuda_context & ctx, const ggml_tensor * root, const ggml_cuda_head_copy & copy) {
    const head_screen_layout layout = head_screen_get_layout(copy.n_rows);
    uint32_t * codes   = (uint32_t *) copy.data;
    float *    scales  = (float *) ((char *) copy.data + layout.offset_scales);
    float *    margins = (float *) ((char *) copy.data + layout.offset_margins);
    const to_fp32_cuda_t        to_float = ggml_get_to_fp32_cuda(root->type);
    ggml_cuda_pool_alloc<float> rows(ctx.pool(), (size_t) SCREEN_PACK_ROWS * SCREEN_K);
    for (int64_t row = 0; row < root->ne[1]; row += SCREEN_PACK_ROWS) {
        const int64_t n_rows = std::min<int64_t>(SCREEN_PACK_ROWS, root->ne[1] - row);
        to_float((const char *) root->data + row * root->nb[1], rows.get(), n_rows * SCREEN_K, ctx.stream());
        head_screen_pack<<<n_rows, SCREEN_ROTATE_THREADS, 0, ctx.stream()>>>(
            rows.get(), codes + row * SCREEN_ROW_WORDS, scales + row, margins + row);
        CUDA_CHECK(cudaGetLastError());
    }
}

typedef std::shared_ptr<const ggml_cuda_head_copy> head_copy_ptr;

static head_copy_ptr head_screen_make_copy(ggml_backend_cuda_context & ctx, const ggml_tensor * root, const ggml_cuda_write_counter & n_writes) {
    const auto copy = std::make_shared<ggml_cuda_head_copy>(ctx.device, root, n_writes);
    if (copy->data == nullptr) {
        return nullptr;
    }
    CUDA_CHECK(cudaMemsetAsync(copy->data, 0, copy->nbytes, ctx.stream()));
    head_screen_pack_rows(ctx, root, *copy);
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream())); // other contexts read it on their own streams
    return copy;
}

// The contexts of a target and of its drafter read the same head: one copy per device and stored tensor
static head_copy_ptr head_screen_share_copy(ggml_backend_cuda_context & ctx, const ggml_tensor * root, const ggml_cuda_write_counter & n_writes) {
    static std::mutex mutex;
    static std::map<std::pair<int, const void *>, std::weak_ptr<const ggml_cuda_head_copy>> copies;

    std::lock_guard<std::mutex> lock(mutex);
    std::weak_ptr<const ggml_cuda_head_copy> & shared = copies[{ ctx.device, root->data }];
    head_copy_ptr                              copy   = shared.lock();
    if (copy == nullptr || copy->is_stale() || !copy->is_copy_of(root)) {
        copy   = head_screen_make_copy(ctx, root, n_writes);
        shared = copy;
    }
    return copy;
}

bool ggml_cuda_head_screen_prepare(ggml_backend_cuda_context & ctx, const ggml_tensor * head, const ggml_cuda_write_counter & n_writes) {
    const ggml_tensor * root = head_screen_root(head);
    head_copy_ptr &     copy = ctx.head_screen.copy;
    if (copy == nullptr) {
        copy = head_screen_share_copy(ctx, root, n_writes);
    }
    return copy != nullptr && copy->is_copy_of(root); // one head per context
}

bool ggml_cuda_head_screen_is_stale(const ggml_backend_cuda_context & ctx) {
    return ctx.head_screen.copy != nullptr && ctx.head_screen.copy->is_stale();
}

static void head_screen_launch_estimate(const head_screen_args & args, cudaStream_t stream) {
    const dim3 grid((args.n_rows + SCREEN_ROWS_PER_BLOCK - 1) / SCREEN_ROWS_PER_BLOCK);
    if (args.n_inputs <= 1 * SCREEN_TILE_INPUTS) {
        head_screen_estimate<1><<<grid, WARP_SIZE, 0, stream>>>(args);
    } else if (args.n_inputs <= 2 * SCREEN_TILE_INPUTS) {
        head_screen_estimate<2><<<grid, WARP_SIZE, 0, stream>>>(args);
    } else if (args.n_inputs <= 4 * SCREEN_TILE_INPUTS) {
        head_screen_estimate<4><<<grid, WARP_SIZE, 0, stream>>>(args);
    } else {
        head_screen_estimate<8><<<grid, WARP_SIZE, 0, stream>>>(args);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <ggml_type type>
static void head_screen_launch_exact(const void * head, const block_q8_1 * y, const head_screen_args & args, cudaStream_t stream) {
    const dim3 chunks((args.n_rows + SCREEN_ROWS_PER_CHUNK - 1) / SCREEN_ROWS_PER_CHUNK, args.n_inputs);
    head_screen_guess <type><<<args.n_inputs, SCREEN_SCORE_THREADS, 0, stream>>>(head, y, args);
    head_screen_refine<type><<<chunks,        SCREEN_SCORE_THREADS, 0, stream>>>(head, y, args);
    CUDA_CHECK(cudaGetLastError());
}

// the workspace of one launch and the first pass, which leaves the estimates in logits
struct head_screen_launch {
    ggml_cuda_pool_alloc<int4>               x8;
    ggml_cuda_pool_alloc<head_screen_input>  inputs;
    ggml_cuda_pool_alloc<unsigned long long> best;
    head_screen_args                         args;

    head_screen_launch(ggml_backend_cuda_context & ctx, ggml_tensor * logits) :
        x8(ctx.pool(), SCREEN_MAX_INPUTS * SCREEN_INPUT_WORDS / 4), inputs(ctx.pool(), logits->ne[1]), best(ctx.pool(), logits->ne[1]),
        args(head_screen_args_of(*ctx.head_screen.copy, logits->src[0])) {
        args.n_inputs = logits->ne[1];
        args.x8       = x8.get();
        args.inputs   = inputs.get();
        args.best     = best.get();
        args.scores   = (float *) logits->data;
        head_screen_rotate_inputs<<<args.n_inputs, SCREEN_ROTATE_THREADS, 0, ctx.stream()>>>((const float *) logits->src[1]->data, args);
        CUDA_CHECK(cudaGetLastError());
        head_screen_launch_estimate(args, ctx.stream());
    }
};

void ggml_cuda_op_head_estimate(ggml_backend_cuda_context & ctx, ggml_tensor * logits) {
    const head_screen_launch launch(ctx, logits);
}

void ggml_cuda_op_head_screen(ggml_backend_cuda_context & ctx, ggml_tensor * logits, ggml_tensor * argmax) {
    const ggml_tensor * head   = logits->src[0];
    const ggml_tensor * x      = logits->src[1];
    const int64_t       n      = x->ne[1];
    cudaStream_t        stream = ctx.stream();

    const head_screen_launch         launch(ctx, logits);
    ggml_cuda_pool_alloc<block_q8_1> y(ctx.pool(), n * (SCREEN_K / QK8_1));
    quantize_row_q8_1_cuda((const float *) x->data, y.get(), GGML_CUDA_Q8_1_AOS, SCREEN_K, SCREEN_K, SCREEN_K * n, SCREEN_K * n, SCREEN_K, n, 1, 1, stream);
    if (head->type == GGML_TYPE_Q8_0) {
        head_screen_launch_exact<GGML_TYPE_Q8_0>(head->data, y.get(), launch.args, stream);
    } else {
        head_screen_launch_exact<GGML_TYPE_Q6_K>(head->data, y.get(), launch.args, stream);
    }
    head_screen_pick<<<1, SCREEN_MAX_INPUTS, 0, stream>>>(launch.args, (int32_t *) argmax->data);
    CUDA_CHECK(cudaGetLastError());
}

#else

struct ggml_cuda_head_copy {};

bool ggml_cuda_head_screen_available(const int device) {
    GGML_UNUSED(device);
    return false;
}

bool ggml_cuda_head_screen_shape_supported(const ggml_tensor * head) {
    GGML_UNUSED(head);
    return false;
}

size_t ggml_cuda_head_screen_nbytes(const ggml_tensor * head) {
    GGML_UNUSED(head);
    return 0;
}

size_t ggml_cuda_head_screen_nbytes_held(const ggml_backend_cuda_context & ctx) {
    GGML_UNUSED(ctx);
    return 0;
}

bool ggml_cuda_head_estimate_supported(const ggml_tensor * logits) {
    GGML_UNUSED(logits);
    return false;
}

bool ggml_cuda_head_screen_supported(const ggml_tensor * logits, const ggml_tensor * argmax) {
    GGML_UNUSED_VARS(logits, argmax);
    return false;
}

bool ggml_cuda_head_screen_prepare(ggml_backend_cuda_context & ctx, const ggml_tensor * head, const ggml_cuda_write_counter & n_writes) {
    GGML_UNUSED_VARS(ctx, head, n_writes);
    return false;
}

bool ggml_cuda_head_screen_is_stale(const ggml_backend_cuda_context & ctx) {
    GGML_UNUSED(ctx);
    return false;
}

void ggml_cuda_op_head_estimate(ggml_backend_cuda_context & ctx, ggml_tensor * logits) {
    GGML_UNUSED_VARS(ctx, logits);
    GGML_ABORT("the estimate of an output head needs CUDA");
}

void ggml_cuda_op_head_screen(ggml_backend_cuda_context & ctx, ggml_tensor * logits, ggml_tensor * argmax) {
    GGML_UNUSED_VARS(ctx, logits, argmax);
    GGML_ABORT("the screened arg-max needs CUDA");
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

bool ggml_cuda_head_screen_enabled() {
    const char * env = getenv("GGML_CUDA_HEAD_SCREEN");
    return env == nullptr || atoi(env) != 0;
}
