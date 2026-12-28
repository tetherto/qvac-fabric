# DFlow 2B v0.7

DFlow text-to-image runs through the normal C++ engine API and `sd-cli`. A DFlow GGUF selects the native pipeline automatically; there is no DFlow enable flag or Python runtime dependency. The implementation includes prompt tokenization, the 12-layer T5Gemma2 text encoder, adapter, two-layer text refiner, denoiser, path-drop guidance, Euler/Euler ancestral sampling, and tiled dinac3 decoding.

This targets data-archetype/dflow_2b v0.7, model revision `df87cbeabc1a1e16980614ab74746e4ab1b0e024`. Development is consolidated in [Fabric PR #762](https://github.com/tetherto/qvac-fabric/pull/762), under `engines/diffusion` on `temp-12429`, superseding [standalone PR #94](https://github.com/tetherto/qvac-ext-stable-diffusion.cpp/pull/94). The older Python CUDA example is replaced by the native path; its source and measurements remain in Git history.

## Build and run

Build Fabric with its integrated diffusion engine and a GPU backend. For CUDA:

```sh
cmake -S . -B build-dflow -DBUILD_LLAMA=OFF \
  -DFABRIC_BUILD_DIFFUSION=ON -DSD_BUILD_EXAMPLES=ON \
  -DSD_CUDA=ON -DGGML_CUDA=ON
cmake --build build-dflow --target sd-cli -j
```

For Vulkan, replace the CUDA build options with `-DSD_VULKAN=ON -DGGML_VULKAN=ON` and use `--backend vulkan` when generating images. For Metal, use `-DSD_METAL=ON -DGGML_METAL=ON` and `--backend metal`.

Use [dinac3_96 v1.51](https://huggingface.co/data-archetype/dinac3_96/tree/8f80cbfff730a12f3ad6d7fb47db565225aabe43) for the VAE. The retrained v2.0 decoder lacks the expected `decoder.conv_up_head.handoff_upsample.conv.weight` tensor.

To prepare a Q4_K GGUF from the v0.7 `model.safetensors`, quantize the four projections in each of the 30 denoiser blocks and keep the other tensors in their original types.

```sh
build-dflow/bin/sd-cli -M convert -m model.safetensors \
  --tensor-type-rules '^denoiser[.](prefix|middle|suffix)_layers[.][0-9]+[.](attn[.](qkv|proj_out)|mlp[.](up|down))[.]weight$=q4_K' \
  -o dflow-2b-v0.7-Q4_K.gguf
```

Run with the local v0.7 assets. Inference does not download assets.

```sh
build-dflow/bin/sd-cli \
  --diffusion-model dflow-2b-v0.7-Q4_K.gguf \
  --llm text_encoder/model.safetensors \
  --tokenizer text_encoder/tokenizer.json \
  --vae dinac3_96/model.safetensors \
  --backend cuda --rng cpu \
  --prompt-file prompt.txt --width 1120 --height 1664 \
  --steps 50 --sampling-method euler_a --cfg-scale 2.5 \
  --seed 7002 --output image.png
```

The GGUF must contain the original `denoiser.*` tensors and seven `text_adapter.*` tensors. The encoder and VAE use the original safetensors names. The C API uses the same paths in `sd_ctx_params_t.diffusion_model_path`, `llm_path`, `tokenizer`, and `vae_path`, then `generate_image_with_result`. An explicit `model_path` can also supply the GGUF. `txt_cfg` controls positive-text path-drop guidance here, rather than negative-prompt CFG. Supply 2.5 for the release setting; the shared API/CLI guidance default remains unchanged for other models.

The tokenizer accepts either a bare path or `main=FILE`. DFlow requires flash attention for the text encoder, denoiser and VAE; explicit `off` assignments for these modules fail initialization. `sd_fit_params` returns `SD_FIT_FAILURE` before loading stages or generating an image. Video generation returns an error. Cancellation through either `SD_CANCEL_ALL` or `sd_set_abort_callback` stops at a stage/pass boundary; `SD_CANCEL_NEW_LATENTS` finishes and returns the single current image.

## Core ML prefix on Metal

On Apple silicon with macOS 15 or later, build with `-DSD_COREML=ON -DSD_METAL=ON -DGGML_METAL=ON`. Keep the original GGUF and supply a directory containing `prefix_layers.0.mlmodelc` through `prefix_layers.5.mlmodelc`. Only the six prefix MLPs run through Core ML. Attention, the rest of the denoiser and the original GGUF weights stay on Metal.

From the Fabric root, export on the target Mac using the same GGUF you will load at runtime. Use a new output directory. Python and coremltools are only needed for export.

```sh
python3 -m pip install ./gguf-py coremltools==9.0
python3 engines/diffusion/script/coreml/export_dflow_prefix.py \
  dflow-2b-v0.7-Q4_K.gguf dflow-prefix --tokens 1024
```

Use the generation command above with `--backend metal --coreml-diffusion dflow-prefix`. In the C API, set `sd_ctx_params_t.coreml_diffusion_path` to the directory. The deprecated `coreml_unet_path` is used only when the primary path is empty. Omit both paths for the native implementation.

`--tokens` specifies rows per Core ML call (5 to 16382). For example, 1069 rows use a full 1024-row call and a second call with 45 valid rows. The MLP operates independently on each token, so the runtime pads only the final MLP input and discards the extra output rows. Attention sees the original sequence. One export works across prompts and resolutions. The pipeline reuses its six models across generations in the same context.

Core ML defaults to CPU and Neural Engine (`SD_COREML_COMPUTE_UNITS=cpu_ne`). FP16 math can change pixel values. If the hybrid pass produces non-finite values, DFlow retries that pass on Metal and keeps the rest of that generation on Metal.

## Execution and memory

Text encoding, denoising and decoding load sequentially on their assigned compute backends. Native stage weights and graph buffers are released before the next stage loads. The optional Core ML prefix stays loaded with the pipeline. The encoder reads only the needed embedding rows from disk instead of keeping the full vocabulary embedding table in host or GPU memory. Parameters stream one tensor at a time; a second complete CPU copy is not retained. Each parameter file stays open during stage loading and shares a reusable staging buffer. Prepared text, rotary matrices and the F16 register mask are uploaded once per generation and remain on the device across denoising calls. Metal caches a single bias row and expands it on the device only for passes that use the mask. The mask is created directly as F16, with no F32 host/device copies or per-step conversion, and is omitted when guidance is 1. Each denoiser call has one graph allocation, and the convolutional VAE head uses 24x24 latent tiles with a nine-token halo and decodes each distinct clipped input patch only once. The VAE transformer still attends over the entire latent grid.

Matrix, attention and convolution graphs execute on the selected backend. Unsupported operators fail explicitly; there is no automatic CPU fallback. Tokenization, embedding row reads, noise, guidance and solver state updates use C++. Noise follows the engine RNG selection (use `--rng cpu` for the release MT19937 seed convention). Initial and ancestral noise intentionally use separate generators seeded with the same seed, matching the release's `dflow/inference.py` (`_initial_noise` and the `solve` call) and `comfyui/sampling.py`. With matching RNG types, the first ancestral draw repeats the initial noise; this is the v0.7 reference contract. Noise and scalar/vector sampling run on CPU, and stage inputs/outputs pass through host memory. Backend workspaces and driver allocations can remain resident after graph buffers are freed.

The native path supports one text-to-image result, dimensions divisible by 16, up to 8192 latent tokens and 6144 prompt tokens. ASCII/curly quoted text and compiled JSON layout string spans receive character tokenization. Euler and Euler ancestral use the resolution-dependent shifted linear schedule; the default reference gain follows the release size rule, and register bias is -3 on the PDG branch for the inclusive first 30% step window. Explicit sampler settings outside this subset, negative prompts, LoRAs, image inputs, hires, circular axes and caching are rejected. Prompt emphasis, layout compilation from another format, other guidance policies, model hot-swapping, parameter offload and VRAM budgets are not implemented. An external compiled JSON prompt can be supplied as literal text.

## Numerical contract

The native path preserves stored parameter types, including 120 compressed Q4_K projection tensors. Arithmetic and accumulation use F32 with explicit rounding at BF16 storage boundaries. Q4_K describes the compressed weights, not entirely 4-bit arithmetic. K/V use the existing F16 flash-attention interface. This does not substitute a full BF16 denoiser or enable the experimental BF16 cuBLAS computation override.

The denoiser/refiner graph is in `src/model/diffusion/dflow.hpp`; native orchestration is in `src/runtime/dflow_pipeline.cpp`. GGML dimensions list the contiguous axis first:

| Value | Shape and type |
| --- | --- |
| Latents / velocity | F32 `[96, image_tokens]` |
| Prepared text | F32 `[2304, text_tokens]`, including three suffix tokens |
| Timestep features | F32 `[256, 1]`, sine before cosine |
| Joint rotary matrices | F32 `[2, 2, 64, image_tokens + text_tokens]` |
| Register attention mask | Optional F16 `[total_tokens, padded_queries]` |

The model uses six prefix, eighteen middle and six suffix blocks. Masks are contiguous additive key biases expanded across queries, with queries padded to a multiple of 32. The optional model backend pointer permits a supported Q4_K/BF16 activation-storage path; the native CUDA runner keeps the validated F32 activation interface.

## Regression tests

Build with `-DSD_BUILD_TESTS=ON`. `test-dflow-tiles` checks coverage, bounds and halo for all 512 supported axis lengths, including odd sizes. `test-dflow-inventory` uses only synthetic GGUF metadata and checks that the incomplete 100-tensor inventory fails before model construction or backend allocation. `test-dflow-tokenizer` includes the eight reference ID fixtures in `tests/dflow-tokenizer-cases.json`. `test-dflow-api` covers invalid requests, immediate and graceful cancellation, the abort callback, context reuse, seed reproducibility, one-step sampling, tokenizer slots, fit-params, video rejection and flash-attention overrides.

The tokenizer test reads `DFLOW_TEST_TOKENIZER`; the API test also needs `DFLOW_TEST_MODEL`, `DFLOW_TEST_TEXT_ENCODER` and `DFLOW_TEST_VAE`. Set `DFLOW_TEST_BACKEND` to select the compute backend. These model-gated tests return CTest skip code 77 when the required environment variables are absent; supplied invalid assets fail. Run `ctest --test-dir build-dflow -R 'test-dflow-' --output-on-failure` (through the host GPU scheduler when applicable).

The component RMSE measurements and eight strict denoiser fixtures below were external validation artifacts from 17 December, not CI tests. Their historical results do not imply that every configuration is covered by the committed tests.

### Vulkan preflight

The [DFlow Vulkan preflight](../../../.github/workflows/diffusion-dflow-vulkan-preflight.yml) builds the PR merge base and head on the same NVIDIA runner when a same-repository PR changes the workflow or its scripts. For other changes, select the candidate branch in **Run workflow** and enter a baseline branch or commit. Leave both 50-step options off for a short profile only.

The job verifies the pinned downloads, converts the denoiser once with the baseline CLI and uses the same Q4_K file for both builds. A three-step run measures GPU operations at 1120x1664, including denoiser attention, the V transpose and Q4_K matmuls. The separate 50-step run times each process from launch to exit with profiling off. Each comparison requires byte-identical PNGs. The job summary shows timings and hashes. The artifact includes raw logs, PNGs, per-operation timings in `profile.csv`, JSON results, revisions, input hashes and Vulkan device information.

CI runs each workload once per build to warm the caches, then measures five pairs, alternating which build runs first. Each render starts a fresh CLI process. All PNGs within a workload must match, including warmups. The reported change compares the two medians, excluding warmups. Each GPU metric is the median of the per-run totals. The JSON includes every sample and its order.

PR runs also enable `--profile-full`. This adds an unprofiled candidate with only `GGML_VK_FUSE_ROUND_GELU_ERF=0`, rotating its position among the two builds. That keeps the original BF16 round trips and the new ADD/MUL fusions enabled. A separate 50-step run profiles both builds and writes per-graph logs, `profile-50.csv` and `comparison-50-profile.json`. Every 50-step PNG must match across configurations. Use the unprofiled timings for latency because Vulkan timestamps add synchronization. Compare the combined ADD, MUL, CPY, GELU_ERF and rounding times to account for operations replaced by fusions.

Use the same scripts from the Fabric root on a Strix host with two release builds and a fresh results directory. The Strix-specific kernels require RADV on GFX1151. The command below measures one pair per workload. To match PR runs, add `--warmup --repeats 5 --profile-full` and increase the scheduler timeout to cover 42 renders.

```sh
python3 engines/diffusion/script/prepare_dflow_vulkan.py \
  --cli build-base/bin/sd-cli --assets dflow-inputs
gpu-run -n 1 --wait --timeout 1200 -- python3 engines/diffusion/script/bench_dflow_vulkan.py \
  --baseline build-base/bin/sd-cli --candidate build-head/bin/sd-cli \
  --assets dflow-inputs --results dflow-results --device 8060S --full
```

## Validation and measurements

Review validation on 21 December 2026: all five DFlow CTest targets passed on CUDA/RTX 5090, including 15 image API cases and the fit/video/flash-attention guards. The 1120x1664, 50-step seed-7002 render was pixel-identical to the retained baseline when given the same prompt bytes. The five Metal BF16 allocation-dependency cases passed with fusion both enabled and disabled in a metadata-only harness. Native Metal and Vulkan GPU regressions were not rerun in this review pass; the Mac Studio test link was blocked by insufficient disk space.

Native CUDA validation on 17 December 2026: all eight prompt-tokenization cases matched the reference IDs exactly, including quoted text, Unicode and compiled JSON. Text encoder plus adapter relative RMSE was 0.00894756 for the 46-token perfume prompt and 0.01145567 for a 422-token prompt exercising sliding attention. VAE RGB relative RMSE was 0.01443242 for 8x8 latents and 0.01134811 for 20x24 latents, below the 0.02 component gate. A 32x32 latent test spanning tile boundaries differed from the untiled reference decoder by 0.01121345 relative RMSE. A native public-API 256x256 two-step smoke test and 1120x1664 50-step seed-7002 render completed; the full image was visually inspected. These are component comparisons and one full prompt, not byte-identical end-to-end output or broad image-quality parity.

The retained denoiser tests passed eight strict Q4_K fixtures on CUDA, Metal and Vulkan, with maximum relative RMSE 0.01778305, 0.01699691 and 0.01750033. Repeated component outputs were identical. Metal and Vulkan exact BF16 cast-fusion tests passed eleven regression cases and 91 CPU-reference CPY cases per backend, with byte-identical full-render PNGs for fused versus unfused execution. Native Vulkan compilation, a 128x128 two-step smoke test and a 1120x1664 50-step render passed with every compute stage on Vulkan; the full image was visually inspected. Eight API cases covered invalid requests, cancellation, unconditional generation and context reuse. The normal CUDA CLI builds and saves PNG output with generation metadata.

Native Metal text encoder plus adapter relative RMSE was 0.00972158 for the 46-token prompt and 0.01182849 for the 422-token sliding-attention prompt. Its 32x32 tiled VAE comparison against the untiled reference was 0.01118454. Metal VAE upsampling preserves the rounded folded kernel and evaluates its four spatial phases with matrix convolutions, avoiding the slow scalar transposed-convolution kernel. The current 24x24 tiling was also checked on a larger 48x56 latent fixture against the original untiled reference decoder: relative RMSE was 0.01131332 on CUDA, 0.01093647 on Metal and 0.01372263 on Vulkan, all below the 0.02 gate. All 512 supported axis lengths passed output-coverage, patch-bounds and halo checks.

All rows below use v0.7 Q4_K, the perfume prompt, 1120x1664, 50 denoiser steps, seed 7002. These long runtimes include 50 full and 50 path-drop denoiser passes plus text refinement and decoding. All three rows measure the native C++ pipeline in a fresh process, including stage weight reads and text encoding, with no warmup generation. Native Metal completed the full render, which was visually inspected, and the normal CLI saved a PNG with generation metadata.

| System | Execution | Runtime | Sampled peak GPU allocation | Process peak RSS |
| --- | --- | ---: | ---: | ---: |
| CUDA / RTX 5090 | Native C++ | 51.382 s | 2.859 GiB | 0.787 GiB |
| Vulkan / Radeon 8060S | Native C++ | 313.853 s | 2.308 GiB | 0.485 GiB |
| Metal / M3 Ultra | Native C++ | 289.631 s | 2.130 GiB | 2.211 GiB |

Larger output tiles and reuse of identical border patches reduce convolution-head calls from 117 to 12 at this resolution, retaining the nine-token halo and the same weights and precision. Compared with the preceding native measurements, generation time fell 21.9% on CUDA, 27.8% on Metal and 5.3% on Vulkan; sampled process GPU peaks stayed unchanged. These are individual full-run measurements. Metal output is byte-identical to its prior native render. CUDA and Vulkan convolution kernels change accumulation order with tile shape: mean absolute pixel-channel differences from their prior renders were 0.120 and 0.123 on the 0..255 scale, with maxima of 4 and 8. All three full images were visually inspected. The denoiser and 50-step sampling settings are unchanged.

The CUDA validation build used FP32 accumulation with `GGML_CUDA_FORCE_CUBLAS=ON`, CUDA graphs disabled, and the BF16 computation override unset. Its GPU counter samples per-process NVML allocations at a target 0.1-second interval; actual intervals include query time and can miss brief peaks. RSS is the process OS high-water mark, separate from VRAM and excluding nonresident file cache. The GPU peak spans the full native process, including context creation and generation. Runtime excludes output-file writing.

Native Vulkan uses strict rounding and samples process DRM VRAM+GTT allocation at a target 0.1-second interval, deduplicating device/client counters; brief peaks can be missed. Its host RSS is the process OS high-water mark. Native Metal uses strict rounding and samples `MTLDevice.currentAllocatedSize` in the same process at a target 0.1-second interval. Its process RSS is the macOS high-water mark (`ru_maxrss`, in bytes). Brief allocation peaks can be missed. Unified-memory GPU allocations overlap host RSS, so do not add them. These measurements do not establish total physical RAM use or fit on a 3-4 GB phone.

### Hexagon NPU

Every compute stage also runs on the Snapdragon Hexagon NPU (`--backend HTP0`), with no stage left on the CPU. Measured on a Galaxy S25 (SM8750, Hexagon v79, 8 MB VTCM) on 17 December 2026 with v0.7 Q4_K, a 20-token prompt, PDG 2.5 and seed 7002, in a fresh process per run including stage weight reads:

| Resolution | Text encoder and adapter | Denoiser step | VAE decode | Four steps end to end | CPU denoiser step |
| --- | ---: | ---: | ---: | ---: | ---: |
| 256x256 | 1.1 s | 0.50 s | 0.7 s | 5.3 s | not measured |
| 512x512 | 1.0 s | 1.69 s | 1.6 s | 11.2 s | 25 s |
| 1024x1024 | 1.9 s | 7.85 s | 18.0 s | 53.4 s | not measured |

A 512x512 20-step render took 38.5 s with a steady 1.70 s per step; the same four-step 512x512 render on the phone's CPU took 121.7 s. Each step is one full and one path-drop denoiser pass. The 1024x1024 decode runs nine overlapping 42x42-latent head tiles, which is why it grows faster than the pixel count.

HMX matrix products accumulate in half precision, so the NPU does not reproduce the CPU bit for bit. Against CPU renders of the same request the PNGs measured 50.7 dB PSNR at 256x256 (four steps), 49.8 dB at 512x512 (four steps, phone CPU) and 49.3 dB at 512x512 (20 steps, x86 CPU), with a maximum channel difference of 16 on the 0..255 scale. These are single prompts, not a broad image-quality study, and peak memory on the phone was not measured.

## Backend work retained

For the denoiser MLP, Metal and Vulkan can read BF16 inputs, evaluate GELU_ERF in F32, round to BF16 and write F32 in one dispatch. The fusion requires contiguous casts, single-use intermediates that are not graph outputs, and disjoint input and output memory ranges. The preceding F32 to BF16 cast runs separately because the graph allocator can reuse part of its input for the final output.

Vulkan can also round the result of a contiguous F32 ADD or MUL through BF16 in the same dispatch. The second input must have the same shape or be a single row repeated across the first input.

On Strix Halo with RADV, the cooperative matrix attention kernel reads complete, aligned F16 key tiles directly and uses bounds-checked shared memory for the partial tile. For eligible 128-wide heads it transposes V once and zero-pads the final tile. Only the original keys participate in softmax. The Q4_K projections can use 256x256 tiles for wide inputs at shorter K, keeping the same dequantization and accumulation order. Set `GGML_VK_FA_VT=0` or `GGML_VK_MM_XL=0` to disable the transposed values or larger matmul tiles independently.

On Strix Halo (Radeon 8060S, RADV), the 1120x1664 Q4_K perfume prompt above used 50 Euler ancestral steps, guidance 2.5, seed 7002 and CPU RNG. Each row is one release CLI run measured from log creation to the final write after saving the PNG. The earlier Vulkan timing excludes file writing.

| Vulkan configuration | Elapsed time |
| --- | ---: |
| BF16 round-trip fusion only | 308.28 s |
| With GELU_ERF fusion | 298.37 s |
| With GELU_ERF fusion, direct key loads and ADD/MUL rounding fusion | 255.05 s |

All three PNGs were byte-identical. The combined changes reduced elapsed time by 17.3% from the first run and 14.5% from the GELU_ERF run. The two-step 512x512 PNG also matched the baseline.

A three-step profile at 1120x1664 measured 25.25 s of GPU operations with GELU_ERF fusion, 24.05 s after enabling direct key loads and 21.92 s after also fusing ADD and MUL. Fusing 1,050 adds and 1,648 multiplies reduced standalone BF16 round trips from 5,672 to 2,974. All three profiles produced identical PNGs.

The Strix preflight compared the last configuration above with a build that separates full and partial key loads, transposes V with padding and uses larger Q4_K tiles. The three-step PNGs matched byte for byte.

| Three-step GPU time | Previous build | With attention and Q4_K changes |
| --- | ---: | ---: |
| Denoiser attention including V transpose | 6.373 s | 3.498 s |
| Q4_K matmuls | 4.552 s | 4.303 s |
| All logged GPU operations | 22.073 s | 19.231 s |

With profiling off, the preflight timed one 50-step CLI process per build from launch to exit. The previous build took 255.48 s and the new build took 209.38 s, a reduction of 46.10 s (18.0%). The PNG matched both the previous build and the original baseline byte for byte. A separate two-step 512x512 comparison also matched.

Metal converts contiguous F32 and BF16 tensors with a flat dispatch. Strided tensors use the general copy kernel.

On an M3 Ultra, the 1120x1664 Q4_K perfume prompt above (50 Euler ancestral steps, guidance 2.5, seed 7002) took 289.24 s before the Metal changes, 280.42 s with the im2col and mask changes, and 231.78 s with the additional cast and GELU_ERF changes. These are single runs of the release CLI timed with `/usr/bin/time -l`, including startup and PNG writing. Peak RSS was 2.21, 1.81 and 1.81 GiB respectively. All three PNGs were byte-identical.

Set `GGML_METAL_FUSION_ROUND_BF16_DISABLE=1` or `GGML_VK_FUSE_ROUND_BF16=0` to disable BF16 round-trip fusion and all fusions that depend on it. Set `GGML_METAL_FUSION_ROUND_GELU_ERF_DISABLE=1` or `GGML_VK_FUSE_ROUND_GELU_ERF=0` to disable only GELU_ERF fusion. The backend regression tests run with each configuration and skip devices lacking either cast direction or the fusion inspection API. Metal allocation-dependency tests also cover ineligible cast pairs.

Exact eligible F32 -> BF16 -> F32 cast fusion remains in Fabric's normal Metal and Vulkan backends, preserving the original conversion and rejecting retained intermediates, extra readers, unsupported layouts and unsafe overlap. CUDA uses existing fused RoPE. The Hexagon backend adds F32/BF16 copy kernels with the same fused rounding pass, a fused RoPE kernel and `GGML_OP_MEAN`. On Hexagon the VAE head hands its channel-last activations to the direct convolution kernel as a permuted view and builds each 2x upsample from four phase convolutions interleaved in channel-last layout, which avoids both the im2col matrices and the transposed convolution. The earlier larger Metal Q4 matmul/epilogue/attention/RoPE patch remains a separate unported candidate; this update does not claim to include it.
