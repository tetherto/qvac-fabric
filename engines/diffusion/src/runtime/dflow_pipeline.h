#ifndef __SD_RUNTIME_DFLOW_PIPELINE_H__
#define __SD_RUNTIME_DFLOW_PIPELINE_H__

#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include "core/ggml_extend_backend.h"
#include "json.hpp"
#include "stable-diffusion.h"

class StableDiffusionGGML;

namespace DFlowNative {
    struct CoreMLPrefix;
    class Pipeline {
        std::string model_path_, encoder_path_, tokenizer_path_, vae_path_, coreml_path_;
#ifdef SD_USE_COREML
        std::once_flag prefix_once_;
        std::shared_ptr<CoreMLPrefix> prefix_;
#endif

    public:
        static bool matches(const sd_ctx_params_t& params);
        explicit Pipeline(const sd_ctx_params_t& params);
        bool uses_coreml() const { return !coreml_path_.empty(); }
        bool generate(StableDiffusionGGML& engine, const sd_img_gen_params_t& params, sd_image_t** images, int* count, std::vector<nlohmann::json>* infos);
    };
}
#endif
