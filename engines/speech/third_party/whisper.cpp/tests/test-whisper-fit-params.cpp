// QVAC (see PATCHES.md): fit-projection parity tests for whisper_fit_params
// (include/whisper.h) -- assert that the metadata-only memory projection
// matches what a REAL load actually allocates, byte for byte, where the
// projection is exact by construction:
//
//   1. whisper_fit_params returns a projection (never Error) for a readable
//      model, with non-zero weight/kv/compute figures and a report;
//   2. byte parity -- a projection at n_decoders = 1 must equal
//      whisper_fit_actual's measurement of a real
//      whisper_init_from_file_with_params + whisper_init_state on every
//      component: weights (same buffer-type sizing loop), kv caches (same
//      from_buft sizing), the four schedulers' compute buffers
//      (ggml_backend_sched_reserve_size vs the buffers
//      ggml_backend_sched_alloc_graph committed), and the host-overflow
//      split;
//   3. n_decoders worst case -- a projection at the whisper_full default
//      (5 decoders) must price a strictly larger self-attention KV cache
//      (the (n+2)x recreation) and never a smaller decode graph, and its
//      kv_bytes must byte-match whisper_fit_actual, which reproduces the
//      runtime recreation for n_decoders > 1;
//   4. workload scaling -- longer audio grows ONLY host_bytes; the device
//      projection is init-time-fixed (whisper allocates its schedulers at
//      the model's full n_audio_ctx regardless of input length);
//   5. VAD -- with a VAD model the projection gains a non-zero vad component
//      that also matches the real VAD context byte for byte.
//
// On a GPU run the parity gates additionally check the classifier against
// the backend's memory counters (see check 2b below): parity alone compares two
// whisper_fit_charge walks, so a shared device/host misclassification would
// cancel out.
//
// Usage: test-whisper-fit-params [model.bin] [vad-model.bin] [gpu]
// CMake registers two forms against the committed for-tests fixtures (see
// tests/CMakeLists.txt): the CPU form under the `unit` label (runs
// model-download-free in CI) and the "gpu" form under the `gpu` label for
// the `ctest -L gpu` lanes. The "gpu" form exits 77 (ctest SKIP) when no
// GPU/IGPU device exists, so it never green-washes a CPU-only machine.
// Exit 0 on success; non-zero with a FAIL line per broken invariant.

#include "whisper.h"

#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>

namespace {

int g_failures = 0;

void fail(const std::string & what) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_failures;
}

void expect(bool cond, const std::string & what) {
    if (!cond) fail(what);
}

void expect_eq(uint64_t projected, uint64_t actual, const std::string & what) {
    if (projected != actual) {
        fail(what + ": projected " + std::to_string(projected) +
             " != actual " + std::to_string(actual));
    }
}

void log_callback_null(ggml_log_level, const char *, void *) {}

constexpr int      k_gpu_truth_attempts           = 3;
constexpr uint64_t k_missing_device_bytes_divisor = 8;
constexpr uint64_t k_missing_device_bytes_floor   = 32ull << 20;
constexpr uint64_t k_driver_bookkeeping_divisor   = 4;
constexpr uint64_t k_driver_bookkeeping_floor     = 256ull << 20;

struct gpu_truth_verdict {
    bool too_few  = false;
    bool too_many = false;

    bool passed() const { return !too_few && !too_many; }
};

struct gpu_truth_summary {
    bool load_failed    = false;
    bool invalid_sample = false;
    bool passed         = false;
    bool saw_too_few    = false;
    bool saw_too_many   = false;
};

gpu_truth_verdict judge_gpu_delta(uint64_t delta, uint64_t charged) {
    const uint64_t missing_slack     = std::max(charged / k_missing_device_bytes_divisor, k_missing_device_bytes_floor);
    const uint64_t bookkeeping_slack = std::max(charged / k_driver_bookkeeping_divisor, k_driver_bookkeeping_floor);
    gpu_truth_verdict verdict;
    verdict.too_few  = delta < charged && charged - delta > missing_slack;
    verdict.too_many = delta > charged && delta - charged > bookkeeping_slack;
    return verdict;
}

struct gpu_memory_sample {
    size_t   free_bytes = 0;
    uint64_t budget     = 0;
    uint64_t usage      = 0;
    uint64_t blocks     = 0;
    uint64_t live       = 0;
    bool     has_live   = false;
};

gpu_memory_sample sample_gpu_memory(ggml_backend_dev_t dev) {
    using memory_stats_fn = uint64_t (*)(ggml_backend_dev_t, size_t *, uint64_t *, uint64_t *, uint64_t *);
    const auto reg = ggml_backend_dev_backend_reg(dev);
    const auto stats = reg ? reinterpret_cast<memory_stats_fn>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_device_memory_stats_v1")) : nullptr;

    gpu_memory_sample sample;
    if (stats) {
        sample.live = stats(dev, &sample.free_bytes, &sample.budget, &sample.usage, &sample.blocks);
        sample.has_live = true;
    } else {
        size_t total = 0;
        ggml_backend_dev_memory(dev, &sample.free_bytes, &total);
    }
    return sample;
}

bool gpu_allocation_delta(const gpu_memory_sample & before, const gpu_memory_sample & after, uint64_t & delta) {
    if (before.has_live != after.has_live) {
        return false;
    }
    if (before.has_live) {
        // Free memory can move with the budget, and heapUsage can stay flat
        // when the Vulkan allocator reuses blocks from a previous load.
        if (before.live > before.blocks || after.live > after.blocks || after.live < before.live) {
            return false;
        }
        delta = after.live - before.live;
    } else {
        delta = before.free_bytes > after.free_bytes ? before.free_bytes - after.free_bytes : 0;
    }
    return true;
}

void check_gpu_delta_accounting() {
    constexpr size_t mib = 1u << 20;
    // A 192 MiB load into a retained 256 MiB block with 32 MiB already in use.
    const gpu_memory_sample before = { 768 * mib, 1024 * mib, 256 * mib, 256 * mib,  32 * mib, true };
    const gpu_memory_sample higher = { 832 * mib, 1088 * mib, 256 * mib, 256 * mib, 224 * mib, true };
    const gpu_memory_sample lower  = { 512 * mib,  768 * mib, 256 * mib, 256 * mib, 224 * mib, true };
    uint64_t delta = 0;
    expect(gpu_allocation_delta(before, higher, delta) && delta == 192 * mib,
           "a rising Vulkan budget hid part of the allocation");
    expect(gpu_allocation_delta(before, lower, delta) && delta == 192 * mib,
           "a falling Vulkan budget inflated the allocation");
    expect(judge_gpu_delta(delta, 192 * mib).passed(), "rejected the actual device charge");

    // Free fell by 256 MiB, enough to mask a 64 MiB host buffer charged to the device.
    expect(judge_gpu_delta(delta, 256 * mib).too_few, "accepted a host buffer as device memory");
    expect(gpu_allocation_delta({ before.free_bytes }, { lower.free_bytes }, delta) && delta == 256 * mib,
           "missing allocator statistics must fall back to the free-memory drop");
    expect(gpu_allocation_delta({ 1 }, { 2 }, delta) && delta == 0, "increasing free memory must not wrap");

    const gpu_memory_sample invalid = { 0, 0, 0, 0, 1, true };
    expect(!gpu_allocation_delta(before, {}, delta), "accepted missing final allocation count");
    expect(!gpu_allocation_delta({}, before, delta), "accepted missing initial allocation count");
    expect(!gpu_allocation_delta(before, invalid, delta), "accepted more live bytes than reserved");
    expect(!gpu_allocation_delta(lower, before, delta), "accepted decreasing live bytes");

    const auto check_bounds = [](uint64_t charged, uint64_t low, uint64_t high) {
        expect(judge_gpu_delta(low, charged).passed() && judge_gpu_delta(low - 1, charged).too_few,
               "incorrect lower bound for charge " + std::to_string(charged));
        expect(judge_gpu_delta(high, charged).passed() && judge_gpu_delta(high + 1, charged).too_many,
               "incorrect upper bound for charge " + std::to_string(charged));
    };
    check_bounds(192 * mib, 160 * mib, 448 * mib);     // 32 and 256 MiB floors
    check_bounds(2048 * mib, 1792 * mib, 2560 * mib); // 1/8 and 1/4 of the charge
}

bool sample_loaded_gpu(ggml_backend_dev_t dev, const std::string & model_path, bool flash_attn, gpu_memory_sample & after) {
    whisper_context_params cparams = whisper_context_default_params();
    cparams.use_gpu    = true;
    cparams.flash_attn = flash_attn;

    whisper_context * ctx   = whisper_init_from_file_with_params_no_state(model_path.c_str(), cparams);
    whisper_state *   state = ctx ? whisper_init_state(ctx) : nullptr;
    const bool loaded = state != nullptr;
    if (loaded) {
        after = sample_gpu_memory(dev);
    }
    if (state) whisper_free_state(state);
    if (ctx)   whisper_free(ctx);
    return loaded;
}

gpu_truth_summary run_gpu_truth_attempts(ggml_backend_dev_t dev, const std::string & model_path, bool flash_attn,
                                         uint64_t charged) {
    gpu_truth_summary summary;
    for (int attempt = 1; attempt <= k_gpu_truth_attempts; ++attempt) {
        const auto before = sample_gpu_memory(dev);
        gpu_memory_sample after;
        if (!sample_loaded_gpu(dev, model_path, flash_attn, after)) {
            summary.load_failed = true;
            return summary;
        }
        std::printf("gpu truth attempt %d/%d: free=%zu->%zu", attempt, k_gpu_truth_attempts,
                    before.free_bytes, after.free_bytes);
        if (before.has_live || after.has_live) {
            std::printf(" heapBudget=%" PRIu64 "->%" PRIu64 " heapUsage=%" PRIu64 "->%" PRIu64
                        " blocks=%" PRIu64 "->%" PRIu64 " live=%" PRIu64 "->%" PRIu64,
                        before.budget, after.budget, before.usage, after.usage,
                        before.blocks, after.blocks, before.live, after.live);
        }
        uint64_t delta = 0;
        if (!gpu_allocation_delta(before, after, delta)) {
            std::printf(" invalid memory samples\n");
            summary.invalid_sample = true;
            continue;
        }
        std::printf(" allocated=%" PRIu64 " (%s) charged=%" PRIu64 " bytes\n",
                    delta, before.has_live ? "VMA" : "free", charged);
        const gpu_truth_verdict verdict = judge_gpu_delta(delta, charged);
        summary.saw_too_few  = summary.saw_too_few || verdict.too_few;
        summary.saw_too_many = summary.saw_too_many || verdict.too_many;
        if (verdict.passed()) {
            summary.passed = true;
            return summary;
        }
    }
    return summary;
}

void check_gpu_truth(ggml_backend_dev_t dev, const std::string & model_path, bool flash_attn, uint64_t charged) {
    const gpu_truth_summary summary = run_gpu_truth_attempts(dev, model_path, flash_attn, charged);
    if (summary.load_failed) {
        fail("gpu truth: real GPU load failed");
        return;
    }
    if (summary.passed) {
        return;
    }
    expect(!summary.invalid_sample, "gpu truth: invalid memory samples");
    expect(!summary.saw_too_few, "gpu truth: measured fewer device bytes than charged");
    expect(!summary.saw_too_many, "gpu truth: measured far more device bytes than charged");
}

}  // namespace

int main(int argc, char ** argv) {
#ifndef WHISPER_FIT_TEST_MODEL
#define WHISPER_FIT_TEST_MODEL ""
#endif
#ifndef WHISPER_FIT_TEST_VAD_MODEL
#define WHISPER_FIT_TEST_VAD_MODEL ""
#endif
    std::string model_path     = WHISPER_FIT_TEST_MODEL;
    std::string vad_model_path = WHISPER_FIT_TEST_VAD_MODEL;
    bool        use_gpu        = false;

    if (argc > 1) model_path = argv[1];
    if (argc > 2) vad_model_path = argv[2];
    if (argc > 3 && std::strcmp(argv[3], "gpu") == 0) use_gpu = true;

    if (model_path.empty()) {
        std::fprintf(stderr, "usage: %s <model.bin> [vad-model.bin] [gpu]\n", argv[0]);
        return 2;
    }

    whisper_log_set(log_callback_null, nullptr);

    // the gpu form must test a real non-CPU pool or say so: skip (ctest
    // SKIP_RETURN_CODE 77) instead of degrading to a trivial CPU-vs-CPU pass
    ggml_backend_dev_t gpu_dev = nullptr;
    if (use_gpu) {
        ggml_backend_load_all(); // same dynamic-backend discovery whisper-cli performs
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            const enum ggml_backend_dev_type t = ggml_backend_dev_type(dev);
            if (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                gpu_dev = dev;
                break;
            }
        }
        if (gpu_dev == nullptr) {
            std::printf("test-whisper-fit-params: gpu requested but no GPU/IGPU device -- skipping\n");
            return 77;
        }
    }

    check_gpu_delta_accounting();

    whisper_fit_options opts = whisper_fit_default_options();
    opts.model_path    = model_path.c_str();
    opts.use_gpu       = use_gpu;
    opts.n_decoders    = 1; // match whisper_fit_actual's post-init resident set
    opts.audio_seconds = 30.0f;

    // 1. A readable model always yields a projection.
    whisper_fit_result fit;
    const int rc = whisper_fit_params(&opts, &fit);
    expect(rc == (int) fit.status, "return value == status (exit-code contract)");
    expect(fit.status != WHISPER_FIT_ERROR,
           std::string("whisper_fit_params returned Error (") + fit.reason + ") for a readable model");
    expect(fit.device.weights_bytes > 0, "projected weights_bytes == 0");
    expect(fit.device.kv_bytes > 0,      "projected kv_bytes == 0");
    expect(fit.device.compute_bytes > 0, "projected compute_bytes == 0");
    expect(fit.device.vad_bytes == 0,    "projected vad_bytes != 0 without a VAD model");
    expect(fit.device.total_bytes >= fit.device.weights_bytes + fit.device.kv_bytes,
           "projected total < weights + kv");
    expect(fit.host_bytes > 0,           "projected host_bytes == 0");
    expect(fit.report[0] != '\0',        "empty report");
    expect(fit.model_type[0] != '\0',    "empty model_type");
    expect(fit.device_total_bytes > 0,   "device_total_bytes == 0");
#ifdef WHISPER_USE_COREML
    {
        const auto scratch = std::filesystem::temp_directory_path() /
            ("whisper-fit-coreml-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directory(scratch);
        const auto copied_model = scratch / "tiny.bin";
        std::filesystem::copy_file(model_path, copied_model);
        auto dim_params = whisper_context_default_params();
        dim_params.use_gpu = false;
        whisper_context * dim_ctx = whisper_init_from_file_with_params_no_state(model_path.c_str(), dim_params);
        expect(dim_ctx != nullptr, "cannot read encoder dimensions from the test model");
        const uint64_t encoder_floor = dim_ctx
            ? 2ull * (uint64_t) whisper_model_n_audio_ctx(dim_ctx) * (uint64_t) whisper_model_n_audio_state(dim_ctx)
            : 0;
        whisper_free(dim_ctx);
        auto coreml_opts = opts;
        const std::string copied_path = copied_model.string();
        coreml_opts.model_path = copied_path.c_str();
        whisper_fit_result plain;
        expect(whisper_fit_params(&coreml_opts, &plain) != (int) WHISPER_FIT_ERROR,
               "fit refuses a model without a Core ML sidecar");
        std::filesystem::create_directory(scratch / "tiny-encoder.mlmodelc");
        whisper_fit_result routed;
        const int routed_status = whisper_fit_params(&coreml_opts, &routed);
        expect(routed_status == (int) WHISPER_FIT_ERROR &&
               std::strcmp(routed.reason, "coreml-memory-estimate-unavailable") == 0 &&
               routed.report[0] != '\0',
               "fit accepted a Core ML encoder without measurable weights");
        std::filesystem::create_directory(scratch / "tiny-encoder.mlmodelc" / "weights");
        std::ofstream(scratch / "tiny-encoder.mlmodelc" / "weights" / "weight.bin", std::ios::binary)
            << std::string(4096, 'w');
        const auto weight_path = scratch / "tiny-encoder.mlmodelc" / "weights" / "weight.bin";
        std::filesystem::permissions(weight_path, std::filesystem::perms::none);
        whisper_fit_result unreadable;
        expect(whisper_fit_params(&coreml_opts, &unreadable) == (int) WHISPER_FIT_ERROR &&
               std::strcmp(unreadable.reason, "coreml-memory-estimate-unavailable") == 0,
               "fit accepted an unreadable Core ML weight file");
        std::filesystem::permissions(weight_path, std::filesystem::perms::owner_all);
        whisper_fit_result estimated;
        const int estimated_status = whisper_fit_params(&coreml_opts, &estimated);
        if (plain.device_shares_host_memory) {
            expect(estimated_status != (int) WHISPER_FIT_ERROR &&
                   estimated.host_bytes > plain.host_bytes &&
                   std::strstr(estimated.report, "coreml:") != nullptr,
                   "fit omits measurable Core ML encoder memory");
            expect(encoder_floor > 4096 && estimated.host_bytes >= plain.host_bytes + encoder_floor,
                   "a 4 KiB sidecar does not charge the encoder FP16 floor");
            coreml_opts.margin_bytes = UINT64_MAX;
            whisper_fit_result exhausted;
            expect(whisper_fit_params(&coreml_opts, &exhausted) == (int) WHISPER_FIT_FAILURE && !exhausted.fits,
                   "Core ML fit accepted an exhausted memory budget");
        } else {
            expect(estimated_status == (int) WHISPER_FIT_ERROR &&
                   std::strcmp(estimated.reason, "coreml-memory-estimate-unavailable") == 0,
                   "fit combined separate Core ML and GPU memory pools");
        }
        std::filesystem::remove_all(scratch);
    }
#endif
    if (g_failures) {
        return g_failures; // nothing below is meaningful without a projection
    }
    std::printf("%s", fit.report);

    // 2. Byte parity against a real load + state init.
    whisper_fit_breakdown actual;
    if (whisper_fit_actual(&opts, &actual) != 0) {
        fail("whisper_fit_actual (real load) failed");
        return g_failures;
    }
    expect_eq(fit.device.weights_bytes, actual.weights_bytes, "weights parity");
    expect_eq(fit.device.kv_bytes,      actual.kv_bytes,      "kv parity");
    expect_eq(fit.device.compute_bytes, actual.compute_bytes, "compute parity");
    expect_eq(fit.device.total_bytes,   actual.total_bytes,   "total parity");
    expect_eq(fit.device.host_overflow_bytes, actual.host_overflow_bytes,
              "host-overflow parity");

    // 2b. GPU truth gate: check 2 compares two whisper_fit_charge walks, so a
    //     misclassification shared by projection and measurement (a wrongly
    //     bucketed buffer type) shifts bytes identically on both sides and
    //     parity still passes. Anchor the classifier to a raw figure it never
    //     touches: compare live Vulkan allocations before and during a real
    //     load. Other backends retain the free-memory check and its retries.
    if (use_gpu && gpu_dev != nullptr) {
        expect(!fit.device_is_cpu, "gpu run must resolve a non-CPU main device");
        std::printf("gpu truth %s bytes: weights=%" PRIu64 " kv=%" PRIu64 " compute=%" PRIu64
                    " device=%" PRIu64 " host_overflow=%" PRIu64 " projected_host=%" PRIu64 "\n",
                    ggml_backend_dev_name(gpu_dev), actual.weights_bytes, actual.kv_bytes, actual.compute_bytes,
                    actual.total_bytes, actual.host_overflow_bytes, fit.host_bytes);
        check_gpu_truth(gpu_dev, model_path, opts.flash_attn, actual.total_bytes);
    }

    // 3. Worst-case decoders: the (n+2)x KV recreation must be priced in --
    //    and byte-match whisper_fit_actual, which reproduces whisper_full's
    //    recreation (whisper_kv_cache_free + (n+2)x whisper_kv_cache_init)
    //    when asked for n_decoders > 1. compute_bytes is deliberately NOT
    //    byte-compared here: the real schedulers grow only on the first
    //    decode against the larger cache, so the projection may exceed the
    //    post-init measurement (see whisper_fit_actual in whisper.h).
    {
        whisper_fit_options wopts = opts;
        wopts.n_decoders = 5; // whisper_full default best_of/beam_size
        whisper_fit_result worst;
        whisper_fit_params(&wopts, &worst);
        expect(worst.status != WHISPER_FIT_ERROR, "n_decoders=5 projection is Error");
        expect(worst.device.kv_bytes > fit.device.kv_bytes,
               "n_decoders=5 must project a larger self-attention KV cache");
        expect(worst.device.compute_bytes >= fit.device.compute_bytes,
               "n_decoders=5 must never project a smaller decode graph");
        expect(worst.device.weights_bytes == fit.device.weights_bytes,
               "n_decoders must not change the weights projection");

        whisper_fit_breakdown wactual;
        if (whisper_fit_actual(&wopts, &wactual) != 0) {
            fail("whisper_fit_actual (n_decoders=5 real load) failed");
        } else {
            expect_eq(worst.device.kv_bytes, wactual.kv_bytes, "n_decoders=5 kv parity");
            expect_eq(worst.device.weights_bytes, wactual.weights_bytes,
                      "n_decoders=5 weights parity");
        }
    }

    // 4. Longer audio grows only the host side; the device set is fixed.
    {
        whisper_fit_options lopts = opts;
        lopts.audio_seconds = 3600.0f;
        whisper_fit_result longer;
        whisper_fit_params(&lopts, &longer);
        expect(longer.status != WHISPER_FIT_ERROR, "long-audio projection is Error");
        expect(longer.device.total_bytes == fit.device.total_bytes,
               "device projection must not grow with audio_seconds");
        expect(longer.host_bytes > fit.host_bytes,
               "host_bytes must grow with audio_seconds");
    }

    // 5. VAD component, with its own byte-parity gate.
    if (!vad_model_path.empty()) {
        whisper_fit_options vopts = opts;
        vopts.vad_model_path = vad_model_path.c_str();
        whisper_fit_result vfit;
        whisper_fit_params(&vopts, &vfit);
        expect(vfit.status != WHISPER_FIT_ERROR, "VAD projection is Error");
        expect(vfit.device.vad_bytes + vfit.device.host_overflow_bytes >
               fit.device.vad_bytes + fit.device.host_overflow_bytes,
               "VAD projection added no bytes anywhere");
        expect(vfit.device.weights_bytes == fit.device.weights_bytes,
               "VAD must not change the whisper weights projection");

        whisper_fit_breakdown vactual;
        if (whisper_fit_actual(&vopts, &vactual) != 0) {
            fail("whisper_fit_actual with VAD failed");
        } else {
            expect_eq(vfit.device.vad_bytes, vactual.vad_bytes, "vad parity");
            expect_eq(vfit.device.host_overflow_bytes, vactual.host_overflow_bytes,
                      "vad host-overflow parity");
        }

        // an unreadable VAD model must be Error, never a silent no-VAD fit
        whisper_fit_options bopts = opts;
        bopts.vad_model_path = "/nonexistent/vad.bin";
        whisper_fit_result bad;
        expect(whisper_fit_params(&bopts, &bad) == (int) WHISPER_FIT_ERROR &&
               std::strcmp(bad.reason, "vad-model-unreadable") == 0,
               "missing VAD model must be Error/vad-model-unreadable");
    }

    if (g_failures == 0) {
        std::printf("test-whisper-fit-params: all checks passed\n");
    }
    return g_failures;
}
