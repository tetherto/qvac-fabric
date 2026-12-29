#include "arg.h"
#include "ggml-cpp.h"
#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>

#undef NDEBUG
#include <cassert>

int main() {
    ggml_backend_load_all();
    auto * reg = ggml_backend_reg_by_name("HTP");
    if (!reg || !ggml_backend_reg_dev_count(reg)) {
        return 77;
    }
    auto get_arch = (int (*)()) ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_get_arch");
    if (!get_arch || get_arch() != 79) {
        return 77;
    }
    const std::string device = ggml_backend_dev_name(ggml_backend_reg_dev_get(reg, 0));
    const auto path = std::filesystem::temp_directory_path() /
        ("test-defaults-" + std::to_string(std::random_device{}()) + ".gguf");
    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_val_str(meta.get(), "general.architecture", "qwen35");
    gguf_set_val_u32(meta.get(), "general.file_type", LLAMA_FTYPE_MOSTLY_Q4_K_M);
    gguf_set_val_u32(meta.get(), "qwen35.block_count", 32);
    gguf_set_val_u32(meta.get(), "qwen35.embedding_length", 2560);
    assert(gguf_write_to_file(meta.get(), path.c_str(), true));

    auto parse = [&](const std::vector<std::string> & extra, const char * ctx = "1536") {
        std::vector<std::string> args = { "llama-server", "-m", path.string() };
        if (ctx) {
            args.insert(args.end(), {"-c", ctx});
        }
        args.insert(args.end(), extra.begin(), extra.end());
        std::vector<char *> argv;
        for (auto & s : args) {
            argv.push_back(s.data());
        }
        common_params p;
        assert(common_params_parse(argv.size(), argv.data(), p, LLAMA_EXAMPLE_SERVER));
        return p;
    };
    auto enabled = [](const common_params & p) {
        return std::find(p.speculative.types.begin(), p.speculative.types.end(),
                         COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE) != p.speculative.types.end();
    };
    const auto p = parse({"-dev", device});
    assert(enabled(p) && p.n_batch == 1024 && p.n_ubatch == 128 && p.n_parallel == 1);
    assert(p.speculative.ngram_simple.size_n == 2 && p.speculative.ngram_simple.size_m == 3);
    assert(p.n_ctx == 1536 && p.no_host && p.no_extra_bufts && !p.sampling.backend_sampling_auto);
    assert(!p.fit_params && p.n_gpu_layers == 99);

    setenv("LLAMA_ARG_NO_HOST", "0", 1);
    const auto with_host = parse({"-dev", device});
    assert(enabled(with_host) && !with_host.no_host);
    assert(parse({"-dev", device, "--no-host"}).no_host);
    unsetenv("LLAMA_ARG_NO_HOST");

    auto check_fit = [&](const common_params & fitted) {
        assert(enabled(fitted) && fitted.fit_params && fitted.n_gpu_layers == -1);
    };
    check_fit(parse({"-dev", device}, nullptr));
    check_fit(parse({"-dev", device}, "4609"));
    check_fit(parse({"-dev", device}, "8192"));
    check_fit(parse({"-dev", device, "--fit", "on"}));
    check_fit(parse({"-dev", device, "--fit-target", "1536"}));
    check_fit(parse({"-dev", device, "--fit-ctx", "1024"}));
    check_fit(parse({"-dev", device, "-ngl", "auto"}));
    assert(!parse({"-dev", device}, "4608").fit_params);
    assert(parse({"-dev", device, "--fit", "off"}, "8192").n_gpu_layers == 99);
    assert(parse({"-dev", device, "--fit", "on", "-ngl", "all"}).n_gpu_layers == -2);
    assert(!enabled(parse({"-dev", "none"})));
    assert(!enabled(parse({"-dev", device, "--spec-type", "none"})));
    assert(!enabled(parse({"-dev", device, "-np", "2"})));
    assert(!enabled(parse({"-dev", device, "-ngl", "0"})));

    for (const char * batch : {"1", "2", "3"}) {
        const auto small = parse({"-dev", device, "-b", batch});
        assert(!enabled(small) && small.n_batch == std::atoi(batch));
    }
    assert(enabled(parse({"-dev", device, "-b", "4"})));
    assert(!enabled(parse({"-dev", device, "-b", "5", "--spec-ngram-simple-size-m", "5"})));
    assert(enabled(parse({"-dev", device, "-b", "6", "--spec-ngram-simple-size-m", "5"})));
    assert(!enabled(parse({"-dev", device, "--spec-ngram-simple-size-m", "1024"})));
    assert(!enabled(parse({"-dev", device, "--spec-ngram-simple-size-m", "512"}, "512")));

    // A lookup longer than the draft can never match the minimum copy length.
    const auto ordinary = parse({"-dev", device, "--spec-type", "none"});
    const auto lookup = parse({"-dev", device, "--spec-ngram-simple-size-n", "4"});
    assert(!enabled(lookup) && lookup.speculative.ngram_simple.size_n == 4);
    assert(lookup.speculative.ngram_simple.size_m == ordinary.speculative.ngram_simple.size_m);
    assert(lookup.n_batch == ordinary.n_batch && lookup.n_ubatch == ordinary.n_ubatch);
    assert(lookup.n_parallel == ordinary.n_parallel && lookup.fit_params == ordinary.fit_params);
    assert(!enabled(parse({"-dev", device, "--spec-ngram-simple-size-m", "1"})));
    assert(enabled(parse({"-dev", device, "--spec-ngram-simple-size-n", "3"})));

    setenv("LLAMA_ARG_UBATCH", "256", 1);
    const auto custom = parse({"--device", device, "--batch-size", "2048", "--spec-ngram-simple-size-n", "4",
                               "--spec-ngram-simple-size-m", "5", "--repack", "--backend-sampling-auto"});
    assert(enabled(custom) && custom.n_batch == 2048 && custom.n_ubatch == 256);
    assert(custom.speculative.ngram_simple.size_n == 4 && custom.speculative.ngram_simple.size_m == 5);
    assert(!custom.no_extra_bufts && custom.sampling.backend_sampling_auto);
    unsetenv("LLAMA_ARG_UBATCH");
    gguf_set_val_u32(meta.get(), "qwen35.embedding_length", 4096);
    assert(gguf_write_to_file(meta.get(), path.c_str(), true));
    assert(!enabled(parse({"-dev", device})));
    std::filesystem::remove(path);
    return 0;
}
