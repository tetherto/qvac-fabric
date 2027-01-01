#ifndef __SD_MODEL_DIFFUSION_DFLOW_NATIVE_HPP__
#define __SD_MODEL_DIFFUSION_DFLOW_NATIVE_HPP__
#include "model/common/dflow_native.hpp"
#include "model/diffusion/dflow.hpp"
#ifdef SD_USE_COREML
#include "dflow_coreml.h"
#endif

namespace DFlowNative {
    inline std::vector<float> position_matrices(int width, int height, int text_length) {
        require(text_length > 0 && text_length < rotary_text_limit && width >= 0 && height >= 0,
                "invalid rotary dimensions");
        const int64_t image = int64_t(width) * height;
        require(image <= max_image_tokens, "too many image tokens");
        std::vector<float> result(size_t(image + text_length) * 64 * 4);
        const int dimensions[] = {32, 48, 48};
        for (int64_t n = 0; n < image + text_length; ++n) {
            double positions[3] = {double(n < image ? text_length + 1 : n - image + 1), 0, 0};
            if (n < image) {
                positions[1] = double(n / width) - (height - 1) / 2.;
                positions[2] = double(n % width) - (width - 1) / 2.;
            }
            int offset = 0;
            for (int axis = 0; axis < 3; ++axis)
                for (int pair = 0; pair < dimensions[axis] / 2; ++pair) {
                    const float angle = float(positions[axis] / std::pow(10000., double(2 * pair) / dimensions[axis]));
                    auto r            = &result[(n * 64 + offset++) * 4];
                    r[0] = r[3] = std::cos(angle);
                    r[1]        = -std::sin(angle);
                    r[2]        = std::sin(angle);
                }
        }
        return result;
    }
    class Denoiser {
        Weights weights_;
        std::unique_ptr<DFlow::Model> model_;
        ggml_context* input_context_        = nullptr;
        ggml_backend_buffer_t input_buffer_ = nullptr;
        ggml_tensor *text_ = nullptr, *rotations_ = nullptr, *mask_ = nullptr;
        int64_t image_tokens_ = 0;
#ifdef SD_USE_COREML
        std::shared_ptr<CoreMLPrefix> prefix_;
#endif

    public:
        Denoiser(ggml_backend_t backend, const std::string& path) : weights_(backend) {
            weights_.load({{path, "", "denoiser."}}, [&](ggml_context* c, const String2TensorStorage& storage, std::map<std::string, ggml_tensor*>& parameters) {
                model_ = std::make_unique<DFlow::Model>(DFlow::DFlowConfig::detect_from_weights(storage, "denoiser"));
                model_->init(c, storage, "denoiser");
                model_->get_param_tensors(parameters, "denoiser"); }, denoiser_tensor_count);
        }
        ~Denoiser() {
            if (input_buffer_)
                ggml_backend_buffer_free(input_buffer_);
            if (input_context_)
                ggml_free(input_context_);
        }
#ifdef SD_USE_COREML
        void enable_coreml(const std::shared_ptr<CoreMLPrefix>& prefix) {
            prefix_ = prefix;
        }
#endif
        std::vector<float> prepare(const std::vector<float>& text) {
            require(text.size() % model_width == 0 && !text.empty() && text.size() / model_width < rotary_text_limit, "invalid conditioning dimensions");
            const int64_t length = text.size() / model_width;
            auto rotations       = position_matrices(0, 0, length);
            Graph graph;
            auto x  = graph.input({model_width, length}, text.data());
            auto pe = graph.input({2, 2, 64, length}, rotations.data());
            return graph.compute(weights_.backend, model_->prepare_text(graph.c, x, pe));
        }
        void set_conditioning(const std::vector<float>& text, const std::vector<float>& rotations, const std::vector<ggml_fp16_t>& mask) {
            require(!input_context_, "conditioning already set");
            require(text.size() % model_width == 0, "invalid conditioning dimensions");
            const int64_t length = text.size() / model_width;
            require(length > register_tokens && length < rotary_text_limit && rotations.size() % (64 * 4) == 0, "invalid conditioning");
            const int64_t total = rotations.size() / (64 * 4), padded = (total + 31) / 32 * 32;
            image_tokens_ = total - length;
            require(image_tokens_ > 0 && image_tokens_ <= max_image_tokens, "invalid image token count");
            const int64_t rows = mask.size() == size_t(total) ? 1 : padded;
            require(mask.empty() || mask.size() == size_t(total * rows), "invalid register mask");
            input_context_ = ggml_init({ggml_tensor_overhead() * 3, nullptr, true});
            require(input_context_, "conditioning context allocation failed");
            text_      = ggml_new_tensor_2d(input_context_, GGML_TYPE_F32, model_width, length);
            rotations_ = ggml_new_tensor_4d(input_context_, GGML_TYPE_F32, 2, 2, 64, total);
            if (!mask.empty())
                mask_ = ggml_new_tensor_2d(input_context_, GGML_TYPE_F16, total, rows);
            input_buffer_ = ggml_backend_alloc_ctx_tensors(input_context_, weights_.backend);
            require(input_buffer_, "conditioning buffer allocation failed");
            ggml_backend_tensor_set(text_, text.data(), 0, ggml_nbytes(text_));
            ggml_backend_tensor_set(rotations_, rotations.data(), 0, ggml_nbytes(rotations_));
            if (mask_)
                ggml_backend_tensor_set(mask_, mask.data(), 0, ggml_nbytes(mask_));
        }
        std::vector<float> forward(const std::vector<float>& latent, float time, bool drop, float query_scale, bool register_mask = false) {
#ifdef SD_USE_COREML
            if (prefix_) {
                try {
                    return forward_once(latent, time, drop, query_scale, register_mask);
                } catch (const std::overflow_error& e) {
                    LOG_WARN("%s. Retrying this pass and keeping the rest of the generation on Metal.", e.what());
                    prefix_.reset();
                }
            }
#endif
            return forward_once(latent, time, drop, query_scale, register_mask);
        }

    private:
        std::vector<float> forward_once(const std::vector<float>& latent, float time, bool drop, float query_scale, bool register_mask) {
            require(input_buffer_ && latent.size() == size_t(image_tokens_) * latent_channels, "invalid denoiser input dimensions");
            require(std::isfinite(time) && std::isfinite(query_scale), "invalid denoiser input");
            require(!register_mask || mask_, "missing register mask");
            std::array<float, 256> features;
            for (int i = 0; i < 128; ++i) {
                const float frequency = std::exp(float(-std::log(10000.)) * float(i) / 127.f);
                const float angle     = (time * 1000.f) * frequency;
                features[i]           = std::sin(angle);
                features[i + 128]     = std::cos(angle);
            }
            Graph graph;
            auto c    = graph.c;
            auto x    = graph.input({latent_channels, image_tokens_}, latent.data());
            auto t    = graph.input({256, 1}, features.data());
            auto mask = register_mask ? mask_ : nullptr;
            if (mask && mask->ne[1] == 1) {
                const int64_t padded = (mask->ne[0] + mask_row_alignment - 1) / mask_row_alignment * mask_row_alignment;
                mask = ggml_repeat_4d(c, mask, mask->ne[0], padded, 1, 1);
            }
            const auto path = drop ? DFlow::Path::Drop : DFlow::Path::Full;
#ifdef SD_USE_COREML
            if (prefix_) {
                std::vector<ggml_tensor*> mlps;
                auto out = model_->forward(c, x, text_, t, rotations_, path, query_scale, nullptr, mask, &mlps);
                return graph.compute(weights_.backend, out, [&](ggml_cgraph* g) {
                    compute_prefix(*prefix_, weights_.backend, g, mlps);
                });
            }
#endif
            return graph.compute(weights_.backend, model_->forward(c, x, text_, t, rotations_, path, query_scale, nullptr, mask));
        }
    };
}
#endif
