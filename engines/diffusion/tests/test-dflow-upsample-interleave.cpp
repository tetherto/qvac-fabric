#include "model/vae/dinac3.hpp"

#include <cstdio>
#include <vector>

static constexpr int64_t kChannels    = 5;
static constexpr int64_t kPhaseWidth  = 3;
static constexpr int64_t kPhaseHeight = 4;
static constexpr int kPhaseCount      = 4;
static constexpr int kPhasesPerAxis   = 2;
static constexpr float kPhaseStep     = 1000.f;

static float phase_value(int phase, int64_t channel, int64_t x, int64_t y) {
    return kPhaseStep * float(phase + 1) + float(channel + kChannels * (x + kPhaseWidth * y));
}

static std::vector<float> phase_values(int phase) {
    std::vector<float> values(kChannels * kPhaseWidth * kPhaseHeight);
    for (int64_t y = 0; y < kPhaseHeight; ++y)
        for (int64_t x = 0; x < kPhaseWidth; ++x)
            for (int64_t channel = 0; channel < kChannels; ++channel)
                values[channel + kChannels * (x + kPhaseWidth * y)] = phase_value(phase, channel, x, y);
    return values;
}

static std::vector<std::vector<float>> all_phase_values() {
    std::vector<std::vector<float>> values;
    for (int phase = 0; phase < kPhaseCount; ++phase)
        values.push_back(phase_values(phase));
    return values;
}

static std::vector<float> interleave_on_cpu(const std::vector<std::vector<float>>& values) {
    auto backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    DFlowNative::require(backend, "CPU backend initialization failed");
    std::vector<float> result;
    {
        DFlowNative::Graph graph;
        const DFlowNative::ChannelLastPhases phases = {
            graph.input({kChannels, kPhaseWidth, kPhaseHeight}, values[0].data()),
            graph.input({kChannels, kPhaseWidth, kPhaseHeight}, values[1].data()),
            graph.input({kChannels, kPhaseWidth, kPhaseHeight}, values[2].data()),
            graph.input({kChannels, kPhaseWidth, kPhaseHeight}, values[3].data())};
        result = graph.compute(backend, DFlowNative::interleave_channel_last_phases(graph.c, phases));
    }
    ggml_backend_free(backend);
    return result;
}

static int count_misplaced(const std::vector<float>& upsampled) {
    const int64_t width = kPhasesPerAxis * kPhaseWidth, height = kPhasesPerAxis * kPhaseHeight;
    int misplaced = 0;
    for (int64_t y = 0; y < height; ++y)
        for (int64_t x = 0; x < width; ++x)
            for (int64_t channel = 0; channel < kChannels; ++channel) {
                const int phase      = int(x % kPhasesPerAxis + kPhasesPerAxis * (y % kPhasesPerAxis));
                const float expected = phase_value(phase, channel, x / kPhasesPerAxis, y / kPhasesPerAxis);
                misplaced += upsampled[channel + kChannels * (x + width * y)] != expected;
            }
    return misplaced;
}

static bool compare_upsample_paths(ggml_backend_t backend, int64_t channels, int64_t width, int64_t height) {
    std::vector<float> input(channels * width * height), bias(channels);
    std::vector<ggml_fp16_t> kernel(16 * channels * channels);
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = float(int(i % 23) - 11) / 16.f;
    for (size_t i = 0; i < bias.size(); ++i)
        bias[i] = float(int(i) - 2) / 32.f;
    for (size_t i = 0; i < kernel.size(); ++i)
        kernel[i] = ggml_fp32_to_fp16(float(int(i % 19) - 9) / 32.f);

    auto compute = [&](bool channel_last) {
        DFlowNative::Graph graph;
        auto x = graph.input({channels, width, height}, input.data());
        auto w = graph.input({4, 4, channels, channels}, kernel.data(), GGML_TYPE_F16);
        auto b = graph.input({channels}, bias.data());
        return graph.compute(backend, DFlowNative::upsample_phases(graph.c, x, w, b, channel_last));
    };
    const auto reference = compute(false);
    const auto actual    = compute(true);
    if (reference.size() != size_t(4 * channels * width * height) || actual.size() != reference.size())
        return false;
    for (size_t i = 0; i < actual.size(); ++i) {
        if (std::abs(reference[i] - actual[i]) > 1e-6f) {
            std::fprintf(stderr, "upsample mismatch channels=%lld width=%lld height=%lld index=%zu: %g != %g\n",
                         (long long)channels, (long long)width, (long long)height, i, actual[i], reference[i]);
            return false;
        }
    }
    return true;
}

int main() {
    const auto upsampled = interleave_on_cpu(all_phase_values());
    const size_t expected_size = size_t(kChannels * kPhasesPerAxis * kPhaseWidth * kPhasesPerAxis * kPhaseHeight);
    if (upsampled.size() != expected_size) {
        std::fprintf(stderr, "unexpected output size %zu\n", upsampled.size());
        return 1;
    }
    const int misplaced = count_misplaced(upsampled);
    if (misplaced != 0) {
        std::fprintf(stderr, "%d misplaced elements\n", misplaced);
        return 1;
    }
    auto backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    DFlowNative::require(backend, "CPU backend initialization failed");
    bool ok = true;
    for (int64_t channels : {1, 3, 5})
        for (const auto& size : {std::array<int64_t, 2>{1, 1}, {1, 4}, {3, 1}, {3, 4}, {4, 3}})
            ok = compare_upsample_paths(backend, channels, size[0], size[1]) && ok;
    ggml_backend_free(backend);
    if (!ok)
        return 1;
    std::printf("dflow upsample interleave and 15 convolution path comparisons ok\n");
    return 0;
}
