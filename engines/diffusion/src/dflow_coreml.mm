#if !__has_feature(objc_arc)
#error "dflow_coreml.mm requires Objective-C ARC"
#endif

#include "dflow_coreml.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include "coreml_utils.h"
#include "ggml-impl.h"
#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif

namespace DFlowNative {
    constexpr int64_t kWidth      = 2304;
    constexpr size_t kPrefixDepth = 6;
    // DFlow accepts 1..8192 latent rows and 4..8190 prepared text rows.
    constexpr int64_t kMinRows = 1 + 4;
    constexpr int64_t kMaxRows = 8192 + 8190;

    struct CoreMLPrefix {
        std::mutex mutex;
        std::array<MLModel*, kPrefixDepth> models{};
        std::vector<int64_t> shape;
        std::vector<float> staging;
    };

    static std::string prefix_file(const std::string& path, size_t layer) {
        return path + "/prefix_layers." + std::to_string(layer) + ".mlmodelc";
    }

    void validate_prefix(const std::string& path) {
        for (size_t i = 0; i < kPrefixDepth; ++i) {
            auto file = prefix_file(path, i);
            if (!std::filesystem::is_directory(file))
                throw std::runtime_error("DFlow: missing Core ML model directory: " + file);
        }
    }

    std::shared_ptr<CoreMLPrefix> load_prefix(const std::string& path, ggml_backend_t backend) {
#ifdef GGML_USE_METAL
        if (!ggml_backend_is_metal(backend))
            throw std::runtime_error("DFlow Core ML prefix requires Metal");
#else
        throw std::runtime_error("DFlow Core ML prefix requires a Metal build");
#endif
        auto prefix = std::make_shared<CoreMLPrefix>();
        @autoreleasepool {
            auto units  = sd_coreml::compute_units_from_env();
            auto config = sd_coreml::model_config(units, "", "DFlow");
            for (size_t i = 0; i < prefix->models.size(); ++i) {
                auto file      = prefix_file(path, i);
                NSURL* url     = [NSURL fileURLWithPath:@(file.c_str())];
                NSError* error = nil;
                MLModel* model = [MLModel modelWithContentsOfURL:url configuration:config error:&error];
                if (!model)
                    throw std::runtime_error("DFlow: cannot load " + file + ": " + (error.localizedDescription.UTF8String ?: "unknown Core ML error"));
                auto input  = model.modelDescription.inputDescriptionsByName[@"x"];
                auto output = model.modelDescription.outputDescriptionsByName[@"y"];
                auto shape  = sd_coreml::declared_shape(input);
                if (shape.size() != 3 || shape[0] != 1 || shape[1] < kMinRows || shape[1] > kMaxRows || shape[2] != kWidth ||
                    (i && shape != prefix->shape) || sd_coreml::declared_shape(output) != shape ||
                    sd_coreml::declared_type(input) != MLMultiArrayDataTypeFloat32 ||
                    sd_coreml::declared_type(output) != MLMultiArrayDataTypeFloat32)
                    throw std::runtime_error("DFlow: incompatible prefix model " + file);
                prefix->shape     = shape;
                prefix->models[i] = model;
            }
            LOG_INFO("DFlow: six Core ML prefix MLPs, %lld tokens per chunk, %s", (long long)prefix->shape[1], sd_coreml::compute_units_name(units));
        }
        return prefix;
    }

    static void predict(CoreMLPrefix& prefix, size_t layer, ggml_tensor* out) {
        auto x = out->src[0];
        if (!x || x->type != GGML_TYPE_F32 || x->ne[0] != kWidth || x->ne[1] < kMinRows || x->ne[1] > kMaxRows ||
            !ggml_is_matrix(x) || !ggml_is_contiguous(x) || out->type != GGML_TYPE_F32 || !ggml_are_same_shape(x, out) || !ggml_is_contiguous(out))
            throw std::runtime_error("DFlow: unexpected prefix activation");
        // An MLP processes each token independently. Only the last chunk needs padding.
        const int64_t chunk = prefix.shape[1];
        std::lock_guard<std::mutex> lock(prefix.mutex);
        for (int64_t start = 0; start < x->ne[1]; start += chunk) {
            @autoreleasepool {
                const auto rows     = std::min(chunk, x->ne[1] - start);
                const size_t offset = start * kWidth * sizeof(float);
                const size_t bytes  = rows * kWidth * sizeof(float);
                const float* data   = nullptr;
#if defined(GGML_USE_METAL) && defined(GGML_METAL_CUSTOM_OPS)
                if (rows == chunk && ggml_backend_metal_tensor_is_shared(x))
                    data = static_cast<const float*>(x->data) + start * kWidth;
#endif
                if (!data) {
                    prefix.staging.resize(chunk * kWidth);
                    ggml_backend_tensor_get(x, prefix.staging.data(), offset, bytes);
                    std::fill(prefix.staging.begin() + rows * kWidth, prefix.staging.end(), 0.f);
                    data = prefix.staging.data();
                }
                NSError* error = nil;
                auto input     = sd_coreml::wrap(data, prefix.shape, &error);
                auto feed      = input ? [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x" : input} error:&error] : nil;
                auto result    = feed ? [prefix.models[layer] predictionFromFeatures:feed error:&error] : nil;
                if (!result)
                    throw std::runtime_error("DFlow: Core ML prediction failed at prefix layer " + std::to_string(layer) + ": " +
                                             (error.localizedDescription.UTF8String ?: "unknown Core ML error"));
                auto y = [result featureValueForName:@"y"].multiArrayValue;
                if (!y || y.dataType != MLMultiArrayDataTypeFloat32 || ![y.shape isEqual:input.shape] ||
                    y.strides[1].longLongValue != kWidth || y.strides[2].longLongValue != 1)
                    throw std::runtime_error("DFlow: invalid Core ML prefix output");
                const auto* values = static_cast<const float*>(y.dataPointer);
                if (!std::all_of(values, values + rows * kWidth, [](float value) { return std::isfinite(value); }))
                    throw std::overflow_error("DFlow: non-finite Core ML prefix output");
                ggml_backend_tensor_set(out, values, offset, bytes);
            }
        }
    }

    void compute_prefix(CoreMLPrefix& prefix, ggml_backend_t backend, ggml_cgraph* graph, const std::vector<ggml_tensor*>& mlps) {
        if (mlps.size() != prefix.models.size())
            throw std::runtime_error("DFlow: unexpected prefix depth");
        const int n = ggml_graph_n_nodes(graph);
        // Views preserve the original consumer counts used by Metal fusion checks.
        auto run_segment = [&](int begin, int end) {
            if (begin == end)
                return;
            auto segment = ggml_graph_view(graph, begin, end);
            if (ggml_backend_graph_compute(backend, &segment) != GGML_STATUS_SUCCESS)
                throw std::runtime_error("DFlow: Metal graph execution failed");
        };
        int begin = 0;
        size_t layer = 0;
        for (int i = 0; i < n && layer < mlps.size(); ++i) {
            if (ggml_graph_node(graph, i) != mlps[layer])
                continue;
            run_segment(begin, i);
            predict(prefix, layer, mlps[layer]);
            ++layer;
            begin = i + 1;
        }
        if (layer != mlps.size())
            throw std::runtime_error("DFlow: incomplete prefix graph");
        run_segment(begin, n);
    }
}
