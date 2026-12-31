#include "voice_features.h"
#include "wav_decode.h"

#include <cstdio>

static bool check_format(drwav_container container) {
    const drwav_data_format format = {container, DR_WAVE_FORMAT_IEEE_FLOAT, 2, 24000, 32};
    drwav writer;
    void * bytes = nullptr;
    size_t size = 0;
    if (!drwav_init_memory_write(&writer, &bytes, &size, &format, nullptr)) return false;
    constexpr size_t frames = 8201; // includes a partial final block
    std::vector<float> stereo(2 * frames, 0.5f);
    stereo.back() = -0.5f;
    const auto written = drwav_write_pcm_frames(&writer, frames, stereo.data());
    drwav_uninit(&writer);
    drwav reader;
    if (written != frames || !drwav_init_memory(&reader, bytes, size, nullptr)) {
        drwav_free(bytes, nullptr);
        return false;
    }
    std::vector<float> out = {1.0f};
    reader.totalPCMFrameCount = std::numeric_limits<drwav_uint64>::max();
    bool ok = !tts_wav::decode_mono(reader, out);
    reader.totalPCMFrameCount = frames + 1;
    ok = ok && !tts_wav::decode_mono(reader, out) && out == std::vector<float>{1.0f};
    drwav_uninit(&reader);
    if (drwav_init_memory(&reader, bytes, size, nullptr)) {
        ok = ok && tts_wav::decode_mono(reader, out) && out.size() == frames &&
             out.front() == 0.5f && out.back() == 0.0f;
        drwav_uninit(&reader);
    } else {
        ok = false;
    }
    drwav_free(bytes, nullptr);
    return ok;
}

static bool check_file_recovery(const char * path) {
    // One mono IMA ADPCM block with a zero predictor and eight silent samples.
    const unsigned char clip[] = {
        'R','I','F','F', 60,0,0,0, 'W','A','V','E',
        'f','m','t',' ', 20,0,0,0, 17,0, 1,0, 0x40,0x1f,0,0,
        0xc7,0x1b,0,0, 8,0, 4,0, 2,0, 9,0,
        'f','a','c','t', 4,0,0,0, 9,0,0,0,
        'd','a','t','a', 8,0,0,0, 0,0,0,0, 0,0,0,0,
    };
    auto write_clip = [&](size_t bytes) {
        FILE * f = std::fopen(path, "wb");
        if (!f) return false;
        const bool written = std::fwrite(clip, 1, bytes, f) == bytes;
        return std::fclose(f) == 0 && written;
    };
    int rate = 123;
    std::vector<float> samples = {1.0f};
    const bool ok = write_clip(12) && !wav_load(path, samples, rate) &&
                    rate == 123 && samples == std::vector<float>{1.0f} &&
                    write_clip(sizeof(clip)) && wav_load(path, samples, rate) &&
                    rate == 8000 && samples == std::vector<float>(9, 0.0f);
    std::remove(path);
    return ok;
}

int main(int argc, char ** argv) {
    if (argc != 2 || !check_file_recovery(argv[1])) {
        std::fprintf(stderr, "WAV file recovery or IMA ADPCM decode failed\n");
        return 1;
    }
    // The frame bound must also apply to compressed formats before decoding.
    drwav compressed{};
    compressed.translatedFormatTag = DR_WAVE_FORMAT_DVI_ADPCM;
    compressed.sampleRate = 24000;
    compressed.bitsPerSample = 4;
    compressed.channels = 2;
    compressed.totalPCMFrameCount = std::numeric_limits<drwav_uint64>::max();
    std::vector<float> out;
    if (tts_wav::decode_mono(compressed, out)) return 1;
    if (!check_format(drwav_container_riff) || !check_format(drwav_container_rf64)) {
        std::fprintf(stderr, "WAV decode validation failed\n");
        return 1;
    }
    return 0;
}
