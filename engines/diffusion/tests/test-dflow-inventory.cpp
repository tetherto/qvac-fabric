#include <chrono>
#include <iostream>
#include "gguf.h"
#include "model/diffusion/dflow_native.hpp"

int main() {
    const auto path = std::filesystem::temp_directory_path() /
                      ("dflow-incomplete-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".gguf");
    try {
        auto context = std::unique_ptr<ggml_context, decltype(&ggml_free)>(
            ggml_init({ggml_tensor_overhead() * 1024, nullptr, true}), ggml_free);
        DFlowNative::require(bool(context), "metadata context allocation failed");
        DFlow::Model model(DFlow::DFlowConfig{});
        model.init(context.get(), {}, "denoiser");
        std::map<std::string, ggml_tensor*> tensors;
        model.get_param_tensors(tensors, "denoiser");
        DFlowNative::require(tensors.size() == DFlowNative::denoiser_tensor_count, "architecture inventory changed");
        auto gguf       = std::unique_ptr<gguf_context, decltype(&gguf_free)>(gguf_init_empty(), gguf_free);
        size_t selected = 0;
        for (const auto& item : tensors) {
            const auto& name = item.first;
            if (name == "denoiser.patch_embed.weight" || name == "denoiser.time_embed.proj_in.weight" ||
                name == "denoiser.time_embed.proj_out.weight" || name == "denoiser.velocity_head.weight" ||
                name.find(".attn.qkv.weight") != std::string::npos || name.find(".attn.q_norm.weight") != std::string::npos ||
                name.find(".mlp.up.weight") != std::string::npos) {
                ggml_set_name(item.second, name.c_str());
                gguf_add_tensor(gguf.get(), item.second);
                ++selected;
            }
        }
        DFlowNative::require(selected == 100, "incomplete fixture must pass the old 100-weight detection");
        DFlowNative::require(gguf_write_to_file(gguf.get(), path.string().c_str(), true), "cannot write metadata fixture");
        bool rejected = false;
        {
            SDMetadataOnlyReadScope metadata_only;
            try {
                DFlowNative::Denoiser denoiser(nullptr, path.string());
            } catch (const std::runtime_error& error) {
                rejected = std::string(error.what()).find("parameter inventory") != std::string::npos;
            }
        }
        std::filesystem::remove(path);
        DFlowNative::require(rejected, "incomplete inventory must fail before parameter construction or allocation");
        std::cout << "incomplete DFlow inventory rejected without assertion or backend allocation\n";
        return 0;
    } catch (const std::exception& error) {
        std::filesystem::remove(path);
        std::cerr << error.what() << '\n';
        return 1;
    }
}
