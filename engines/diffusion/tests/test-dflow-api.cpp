#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "stable-diffusion.h"

static void check(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
struct Cancellation {
    sd_ctx_t* ctx;
    sd_cancel_mode_t mode = SD_CANCEL_RESET;
    bool via_abort        = false;
    bool requested        = false;
    int last_step         = 0;
};
static void progress(int step, int, float, void* data) {
    auto& cancel     = *static_cast<Cancellation*>(data);
    cancel.last_step = step;
    if (step >= 1) {
        cancel.requested = true;
        if (!cancel.via_abort)
            sd_cancel_generation(cancel.ctx, cancel.mode);
    }
}
static bool abort_requested(void* data) {
    auto& cancel = *static_cast<Cancellation*>(data);
    return cancel.via_abort && cancel.requested;
}

int main() {
    const char* model     = std::getenv("DFLOW_TEST_MODEL");
    const char* encoder   = std::getenv("DFLOW_TEST_TEXT_ENCODER");
    const char* tokenizer = std::getenv("DFLOW_TEST_TOKENIZER");
    const char* vae       = std::getenv("DFLOW_TEST_VAE");
    if (!model || !encoder || !tokenizer || !vae)
        return 77;
    try {
        sd_ctx_params_t cp;
        sd_ctx_params_init(&cp);
        cp.diffusion_model_path = model;
        cp.llm_path             = encoder;
        cp.tokenizer            = tokenizer;
        cp.vae_path             = vae;
        cp.rng_type             = CPU_RNG;
        cp.n_threads            = 4;
        cp.backend              = std::getenv("DFLOW_TEST_BACKEND");
        sd_fit_workload_t workload;
        sd_fit_workload_init(&workload);
        sd_fit_result_t fit{};
        auto fit_params    = cp;
        fit_params.backend = nullptr;
        check(sd_fit_params(&fit_params, &workload, &fit) == SD_FIT_FAILURE, "DFlow fitting must fail without generation");
        check(!fit.devices && !fit.report, "unsupported fit must not measure graphs");
        sd_fit_result_free(&fit);
        for (const char* setting : {"off", "te=off", "diffusion=off", "vae=off"}) {
            cp.flash_attn_mode = setting;
            auto rejected      = new_sd_ctx(&cp);
            if (rejected)
                free_sd_ctx(rejected);
            check(!rejected, "explicit flash-attention off must be rejected");
        }
        cp.flash_attn_mode = "on";
        std::unique_ptr<sd_ctx_t, decltype(&free_sd_ctx)> ctx(new_sd_ctx(&cp), free_sd_ctx);
        check(bool(ctx), "DFlow context creation failed");
        check(!sd_ctx_supports_video_generation(ctx.get()), "DFlow must not advertise video");
        sd_vid_gen_params_t video;
        sd_vid_gen_params_init(&video);
        sd_video_generation_result_t* video_result = nullptr;
        check(!generate_video_with_result(ctx.get(), &video, &video_result) && !video_result, "DFlow video must fail cleanly");
        sd_img_gen_params_t p;
        sd_img_gen_params_init(&p);
        p.width                          = 80;
        p.height                         = 112;
        p.seed                           = 7002;
        p.prompt                         = "a red apple";
        p.sample_params.sample_steps     = 2;
        p.sample_params.guidance.txt_cfg = 2.5f;
        int passed                       = 0;
        auto run                         = [&](bool expected) {
            sd_image_generation_result_t* raw = nullptr;
            const bool ok                     = generate_image_with_result(ctx.get(), &p, &raw);
            std::unique_ptr<sd_image_generation_result_t, decltype(&free_sd_image_generation_result)> result(raw, free_sd_image_generation_result);
            check(ok == expected && (ok ? raw && raw->count == 1 : !raw), "unexpected image API outcome");
            std::vector<uint8_t> pixels;
            if (ok) {
                const auto& image = raw->items[0].image;
                check(image.width == unsigned(p.width) && image.height == unsigned(p.height) && image.channel == 3 && image.data, "invalid generated image");
                pixels.assign(image.data, image.data + size_t(image.width) * image.height * image.channel);
            }
            ++passed;
            return pixels;
        };
        p.width = 79;
        run(false);
        p.width           = 80;
        p.negative_prompt = "bad";
        run(false);
        p.negative_prompt = "";
        p.batch_count     = 2;
        run(false);
        p.batch_count       = 1;
        p.sample_params.eta = NAN;
        run(false);
        p.sample_params.eta           = INFINITY;
        p.sample_params.sample_method = HEUN_SAMPLE_METHOD;
        run(false);
        p.sample_params.sample_method = EULER_A_SAMPLE_METHOD;
        Cancellation cancel{ctx.get()};
        sd_set_progress_callback(progress, &cancel);
        sd_set_abort_callback(abort_requested, &cancel);
        cancel.via_abort = true;
        cancel.requested = true;
        run(false);
        cancel.requested = false;
        run(false);
        check(cancel.last_step == 1, "abort callback must stop before the second step");
        cancel = {ctx.get(), SD_CANCEL_ALL};
        run(false);
        check(cancel.last_step == 1, "immediate cancellation must stop before the second step");
        cancel              = {ctx.get(), SD_CANCEL_NEW_LATENTS};
        const auto graceful = run(true);
        check(cancel.last_step == p.sample_params.sample_steps, "graceful cancellation must finish the sample");
        sd_set_progress_callback(nullptr, nullptr);
        sd_set_abort_callback(nullptr, nullptr);
        check(graceful == run(true), "context reuse and graceful cancellation changed the seeded output");
        check(graceful == run(true), "same seed must reproduce the image");
        p.prompt = "";
        run(true);
        p.prompt                      = "a red apple";
        p.sample_params.sample_steps  = 1;
        const auto ancestral          = run(true);
        p.sample_params.sample_method = EULER_SAMPLE_METHOD;
        check(ancestral == run(true), "one-step Euler and Euler ancestral must agree");
        ctx.reset();
        const std::string assigned = std::string("main=") + tokenizer;
        cp.tokenizer               = assigned.c_str();
        ctx.reset(new_sd_ctx(&cp));
        check(bool(ctx), "main=FILE context creation failed");
        check(ancestral == run(true), "main=FILE changed tokenizer selection");
        std::cout << passed << " image API cases plus fit/video/flash-attention guards passed\n";
        return 0;
    } catch (const std::exception& error) {
        sd_set_progress_callback(nullptr, nullptr);
        sd_set_abort_callback(nullptr, nullptr);
        std::cerr << error.what() << '\n';
        return 1;
    }
}
