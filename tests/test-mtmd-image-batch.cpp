// Tiny weighted projector adapted from the warmup fixture on temp-12429.
// Exercise the same tokenizer and batch API as the server, without model downloads.
#include "llama-cpp.h"
#include "mtmd-impl.h"
#include "mtmd-model.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

static const int N_EMBD = 32;
static const int N_FF   = 64;
static const int PATCH  = 16;
static const int TILE   = 768;
static const int MERGE  = 2;
static const int ALIGN  = PATCH * MERGE; // pixels per merged token side

static void set_hparams(gguf_context * ctx, const char * proj_type) {
    gguf_set_val_str(ctx, "general.architecture", "clip");
    gguf_set_val_str(ctx, KEY_NAME, "Qwen3VLNano");
    gguf_set_val_bool(ctx, KEY_HAS_VISION_ENC, true);
    gguf_set_val_str(ctx, KEY_PROJ_TYPE, proj_type);
    gguf_set_val_u32(ctx, "clip.vision.embedding_length", N_EMBD);
    gguf_set_val_u32(ctx, "clip.vision.projection_dim", N_EMBD);
    gguf_set_val_u32(ctx, "clip.vision.feed_forward_length", N_FF);
    gguf_set_val_u32(ctx, "clip.vision.block_count", 1);
    gguf_set_val_u32(ctx, "clip.vision.attention.head_count", 1);
    gguf_set_val_f32(ctx, "clip.vision.attention.layer_norm_epsilon", 1e-6f);
    gguf_set_val_u32(ctx, KEY_PATCH_SIZE, PATCH);
    gguf_set_val_u32(ctx, KEY_IMAGE_SIZE, TILE);
    gguf_set_val_u32(ctx, KEY_SPATIAL_MERGE_SIZE, MERGE);
    const float mean[3] = { 0.5f, 0.5f, 0.5f };
    gguf_set_arr_data(ctx, KEY_IMAGE_MEAN, GGUF_TYPE_FLOAT32, mean, 3);
    gguf_set_arr_data(ctx, KEY_IMAGE_STD, GGUF_TYPE_FLOAT32, mean, 3);
}

static void write_projector(const char * path, bool ling) {
    const int n_pos = (TILE / PATCH) * (TILE / PATCH);
    const int n_merged = N_EMBD * MERGE * MERGE;
    struct shape { std::string name; std::vector<int64_t> ne; };
    std::vector<shape> shapes = {
        { TN_PATCH_EMBD,                 { PATCH, PATCH, 3, N_EMBD } },
        { TN_PATCH_EMBD_1,               { PATCH, PATCH, 3, N_EMBD } },
        { TN_PATCH_BIAS,                 { N_EMBD } },
        { "v.position_embd.weight",      { N_EMBD, n_pos } },
        { "v.blk.0.ln1.weight",          { N_EMBD } },
        { "v.blk.0.ln1.bias",            { N_EMBD } },
        { "v.blk.0.attn_qkv.weight",     { N_EMBD, 3 * N_EMBD } },
        { "v.blk.0.attn_qkv.bias",       { 3 * N_EMBD } },
        { "v.blk.0.attn_out.weight",     { N_EMBD, N_EMBD } },
        { "v.blk.0.attn_out.bias",       { N_EMBD } },
        { "v.blk.0.ln2.weight",          { N_EMBD } },
        { "v.blk.0.ln2.bias",            { N_EMBD } },
        { "v.blk.0.ffn_up.weight",       { N_EMBD, N_FF } },
        { "v.blk.0.ffn_up.bias",         { N_FF } },
        { "v.blk.0.ffn_down.weight",     { N_FF, N_EMBD } },
        { "v.blk.0.ffn_down.bias",       { N_EMBD } },
        { "v.post_ln.weight",            { N_EMBD } },
        { "v.post_ln.bias",              { N_EMBD } },
        { "mm.0.weight",                 { n_merged, n_merged } },
        { "mm.0.bias",                   { n_merged } },
        { "mm.2.weight",                 { n_merged, N_EMBD } },
        { "mm.2.bias",                   { N_EMBD } },
    };

    if (ling) {
        shapes.push_back({ TN_MM_INP_NORM,   { N_EMBD } });
        shapes.push_back({ TN_MM_INP_NORM_B, { N_EMBD } });
    }

    size_t bytes = 0;
    for (const auto & t : shapes) {
        size_t n = 1;
        for (int64_t d : t.ne) {
            n *= (size_t) d;
        }
        bytes += n * sizeof(float) + ggml_tensor_overhead();
    }
    ggml_init_params params = { bytes, nullptr, false };
    ggml_context * data = ggml_init(params);
    gguf_context * ctx = gguf_init_empty();
    set_hparams(ctx, ling ? "ling3vl" : "qwen3vl_merger");
    for (const auto & t : shapes) {
        ggml_tensor * tensor = ggml_new_tensor(data, GGML_TYPE_F32, (int) t.ne.size(), t.ne.data());
        ggml_set_name(tensor, t.name.c_str());
        float * values = (float *) tensor->data;
        for (int64_t i = 0; i < ggml_nelements(tensor); i++) {
            values[i] = 0.01f * (float) ((i % 7) - 3);
        }
        gguf_add_tensor(ctx, tensor);
    }
    GGML_ASSERT(gguf_write_to_file(ctx, path, false));
    gguf_free(ctx);
    ggml_free(data);
}

static mtmd::input_chunks_ptr tokenize(mtmd_context * ctx, int width, int height, bool merge) {
    std::vector<unsigned char> pixels((size_t) width * height * 3, 32);
    mtmd::bitmap_ptr first(mtmd_bitmap_init(width, height, pixels.data()));
    std::fill(pixels.begin(), pixels.end(), 224);
    mtmd::bitmap_ptr second(mtmd_bitmap_init(width, height, pixels.data()));
    mtmd_bitmap_set_mergeable(first.get(), merge);
    mtmd_bitmap_set_mergeable(second.get(), merge);
    const mtmd_input_part a{ nullptr, first.get() };
    const mtmd_input_part b{ nullptr, second.get() };
    const mtmd_input_part * parts[] = { &a, &b };
    mtmd::input_chunks_ptr chunks(mtmd_input_chunks_init());
    GGML_ASSERT(mtmd_tokenize_from_parts(ctx, chunks.get(), parts, 2, false) == 0);
    return chunks;
}

static void check_batch(const llama_model * model, bool ling) {
    const char * path = "test-mtmd-image-batch.gguf";
    write_projector(path, ling);
    mtmd_context_params params = mtmd_context_params_default();
    params.use_gpu = false;
    params.warmup = false;
    params.n_threads = 1;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    params.batch_max_tokens = 1024;
    mtmd::context_ptr ctx(mtmd_init_from_file(path, model, params));
    GGML_ASSERT(ctx);

    // Two 429-token images fit. A third would exceed the batch limit.
    auto stills = tokenize(ctx.get(), 39 * ALIGN, 11 * ALIGN, false);
    GGML_ASSERT(mtmd_input_chunks_size(stills.get()) == 5);
    const auto * a = mtmd_input_chunks_get(stills.get(), 1);
    const auto * b = mtmd_input_chunks_get(stills.get(), 3);
    const size_t tokens = 39 * 11;
    GGML_ASSERT(mtmd_input_chunk_get_n_tokens(a) == tokens);
    GGML_ASSERT(mtmd_input_chunk_get_n_tokens(b) == tokens);
    mtmd::batch_ptr batch(mtmd_batch_init(ctx.get()));
    GGML_ASSERT(mtmd_batch_add_chunk(batch.get(), a) == 0);
    if (ling) {
        GGML_ASSERT(mtmd_batch_add_chunk(batch.get(), b) == 2);
        return;
    }
    GGML_ASSERT(mtmd_batch_add_chunk(batch.get(), b) == 0);
    GGML_ASSERT(mtmd_batch_add_chunk(batch.get(), a) == 2);
    GGML_ASSERT(mtmd_batch_encode(batch.get()) == 0);
    const float * first = mtmd_batch_get_output_embd(batch.get(), a);
    const float * second = mtmd_batch_get_output_embd(batch.get(), b);
    GGML_ASSERT(first && second == first + tokens * N_EMBD);
    GGML_ASSERT(!std::equal(first, first + tokens * N_EMBD, second));
    for (const auto * chunk : { a, b }) {
        GGML_ASSERT(mtmd_encode_chunk(ctx.get(), chunk) == 0);
        const float * actual = mtmd_batch_get_output_embd(batch.get(), chunk);
        GGML_ASSERT(std::equal(actual, actual + tokens * N_EMBD, mtmd_get_output_embd(ctx.get())));
    }

    // Mergeable bitmaps can form a frame pair without an explicit video flag.
    auto frames = tokenize(ctx.get(), 39 * ALIGN, 11 * ALIGN, true);
    GGML_ASSERT(mtmd_input_chunks_size(frames.get()) == 3);
    const auto * pair = mtmd_input_chunks_get(frames.get(), 1);
    GGML_ASSERT(mtmd_input_chunk_get_n_tokens(pair) == tokens);
    GGML_ASSERT(mtmd_encode_chunk(ctx.get(), pair) == 0);
    batch.reset(mtmd_batch_init(ctx.get()));
    GGML_ASSERT(mtmd_batch_add_chunk(batch.get(), a) == 0);
    GGML_ASSERT(mtmd_batch_add_chunk(batch.get(), pair) == 3);

    // In vocabulary-only mode, transposing the pixels preserves the flattened token count.
    auto portrait = tokenize(ctx.get(), 11 * ALIGN, 39 * ALIGN, false);
    const auto * rotated = mtmd_input_chunks_get(portrait.get(), 1);
    GGML_ASSERT(mtmd_input_chunk_get_n_tokens(rotated) == tokens);
    GGML_ASSERT(mtmd_batch_add_chunk(batch.get(), rotated) == 3);

    // These dimensions would split a still into tiles. A frame pair still emits one grid.
    auto wide = tokenize(ctx.get(), 2 * TILE, TILE, true);
    GGML_ASSERT(mtmd_input_chunks_size(wide.get()) == 3);
    GGML_ASSERT(mtmd_input_chunk_get_n_tokens(mtmd_input_chunks_get(wide.get(), 1)) == 2 * (TILE / ALIGN) * (TILE / ALIGN));
}

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 2);
    ggml_backend_load_all();
    llama_model_params params = llama_model_default_params();
    params.vocab_only = true;
    llama_model_ptr model(llama_model_load_from_file(argv[1], params));
    GGML_ASSERT(model);
    check_batch(model.get(), false);
    check_batch(model.get(), true);
    std::remove("test-mtmd-image-batch.gguf");
    return 0;
}
