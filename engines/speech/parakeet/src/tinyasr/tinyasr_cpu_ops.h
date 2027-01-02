#pragma once

// Fused ggml custom ops for the CPU encoder paths. Activations are channels-last: [channels, frames].
// Weights and rows are F32 unless noted. All ops split their rows over the graph threads.

#include "ggml.h"

#include <vector>

namespace parakeet::tinyasr::detail {

// The kernels are written for NEON. Other CPUs keep the plain ggml graph.
#if defined(__aarch64__) && defined(__ARM_NEON)
constexpr bool TINYASR_CPU_OPS = true;
#else
constexpr bool TINYASR_CPU_OPS = false;
#endif

enum class Act { None, SwooshL, SwooshR, Swash, Silu };

// act(W * x + b) + res. W can be quantized (then it runs as a ggml_mul_mat). b and res can be null.
ggml_tensor * cpu_linear(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b,
                         Act act = Act::None, ggml_tensor * res = nullptr);

// act(conv2d(x) + b): x [IC, W, H], w [KW, KH, IC, OC] -> [OC, OW, OH]. Zero padding along W only.
ggml_tensor * cpu_conv2d(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, Act act, int sw, int sh, int pw);

// Depthwise conv + b, stride 1: x [C, W, H], w [KW, KH, 1, C] -> [C, ow, oh]. pw and ph zeros go in front of W and H. b can be null.
ggml_tensor * cpu_dwconv(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, int pw, int ph, int64_t ow, int64_t oh);

// SwooshR of the causal + chunkwise depthwise convs of the Zipformer conv module. x [C, left + T] -> [C, T].
// Only the causal conv sees the `left` frames. scale [K, C, 2] holds the chunk edge scales and must outlive the graph.
ggml_tensor * cpu_zip_dwconv_swoosh(ggml_context * ctx, ggml_tensor * x, int T, ggml_tensor * causal_w, ggml_tensor * causal_b,
                                    ggml_tensor * chunk_w, ggml_tensor * chunk_b, const std::vector<float> & scale);

// x * sigmoid(g), or silu((x + y) * sigmoid(g)) with y
ggml_tensor * cpu_gate(ggml_context * ctx, ggml_tensor * x, ggml_tensor * g, ggml_tensor * y = nullptr);
// x [3 * C, T] -> tanh(x[:C]) * x[C:2C]
ggml_tensor * cpu_tanh_gate(ggml_context * ctx, ggml_tensor * x);

// softmax(q * k' + relative position scores + mask) -> [k_len, T, heads].
// q [heads * qd, T], k [heads * qd, k_len], p [heads * pd, T], pos [heads * pd, T + k_len - 1], mask [k_len, T] or null.
ggml_tensor * cpu_attn_weights(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * p, ggml_tensor * pos,
                               ggml_tensor * mask, int heads);
// Weighted sum of v [heads * vd, k_len] with aw [k_len, T, >= heads] -> [heads * vd, T]. With y and g: (sum + y) * sigmoid(g).
ggml_tensor * cpu_attn_apply(ggml_context * ctx, ggml_tensor * aw, ggml_tensor * v, int heads, ggml_tensor * y = nullptr, ggml_tensor * g = nullptr);

// x * scale / sqrt(mean((x - bias)^2) + eps^2). bias can be null.
ggml_tensor * cpu_rms_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * bias, float scale, float eps);
// Mean of x^2 over the channels -> [T]
ggml_tensor * cpu_mean_sq(ggml_context * ctx, ggml_tensor * x);
// x * s [T], clamped to -5 .. 5
ggml_tensor * cpu_scale_clamp(ggml_context * ctx, ggml_tensor * x, ggml_tensor * s);
// x [C, T, N] -> [T, C, N]
ggml_tensor * cpu_transpose(ggml_context * ctx, ggml_tensor * x);
// Running mean over time * weights [C]. With cached_sum [1, C], the sum starts there and row T of the result is the new sum.
ggml_tensor * cpu_weighted_mean(ggml_context * ctx, ggml_tensor * x, ggml_tensor * weights, ggml_tensor * cached_sum, int64_t cached_frames);

// orig + 0.25 * (x - orig)
ggml_tensor * cpu_mix(ggml_context * ctx, ggml_tensor * orig, ggml_tensor * x);
// orig + (x - orig) * scale. Each frame of x is used for `up` frames of orig.
ggml_tensor * cpu_bypass(ggml_context * ctx, ggml_tensor * orig, ggml_tensor * x, ggml_tensor * scale, int up = 1);
// Weighted sum of each group of weights.size() frames. Frames past the end repeat the last one. weights must outlive the graph.
ggml_tensor * cpu_downsample(ggml_context * ctx, ggml_tensor * x, const std::vector<float> & weights);

} // namespace parakeet::tinyasr::detail
