#pragma once

#include "parakeet/tinyasr.h"
#include "tinyasr/tinyasr_model.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace parakeet::tinyasr::detail {

constexpr size_t joiner_batch_size(int beam_size) {
#if defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
    return beam_size >= 4 ? 4 : 1;
#else
    (void) beam_size;
    return 1;
#endif
}

// Worst-case host bytes held by one TransducerDecoder::decode_frames() call plus
// extract_result() for `out_frames` encoder frames (waiting hypotheses, predictor cache,
// joiner scratch, Result::tokens). Must follow decode_greedy()/decode_beam().
uint64_t decoder_host_bytes(const ModelConfig & cfg, uint64_t n_allowed, int beam_size,
                            int max_symbols_per_step, uint64_t out_frames);

struct Hypothesis {
    std::vector<int32_t> tokens;
    std::vector<int> frames;
    std::vector<float> token_log_probs;
    std::vector<int32_t> ctx; // length = context_size
    std::vector<float> lstm_h;
    std::vector<float> lstm_c;
    std::vector<float> dec_proj; // [joiner_dim], empty while the last token awaits prediction
    float log_prob = 0.0f;
    int skip_frames = 0; // TDT remaining frame skip across frames/chunks
    int hw_state = 0;    // active node in hotword prefix trie
    float hw_pending = 0.0f; // uncommitted partial hotword score
};

struct HotwordNode {
    std::vector<std::pair<int32_t, int>> next;
    bool is_end = false;
};

struct HotwordTrie {
    std::vector<HotwordNode> nodes;
    float score = 0.0f;

    bool empty() const noexcept { return nodes.size() <= 1 || score == 0.0f; }
    void build(const ModelConfig & cfg, const std::vector<int32_t> & allowed_ids,
               const std::vector<std::string> & hotwords, float score_bonus);
    int step(int state, int32_t token_id, float & pending, float & delta) const noexcept;
    // Exact hotword score delta for emitting `token_id` from `(state, pending)`,
    // including any pending-prefix rollback on mismatch.
    float preview_delta(int state, int32_t token_id, float pending) const noexcept;
    float lookup_bonus(int state, int32_t token_id) const noexcept;
};

// Predictor state after a token history; it depends only on the tokens.
struct PredictorState {
    std::vector<int32_t> ctx;
    std::vector<float> lstm_h;
    std::vector<float> lstm_c;
    std::vector<float> dec_proj;
};

struct TokenSeqHash {
    size_t operator()(const std::vector<int32_t> & v) const noexcept {
        uint64_t h = 1469598103934665603ull;
        for (int32_t x : v) h = (h ^ (uint32_t) x) * 1099511628211ull;
        return (size_t) h;
    }
};

// Small persistent pool for per-step decoder work; the caller runs tasks too.
class DecoderPool {
public:
    explicit DecoderPool(int n_workers);
    ~DecoderPool();
    DecoderPool(const DecoderPool &) = delete;
    DecoderPool & operator=(const DecoderPool &) = delete;

    int size() const noexcept { return (int) threads_.size() + 1; }
    // Run fn(i) for i in [0, n) and wait for all tasks.
    void run(int n, const std::function<void(int)> & fn);

private:
    void work();
    void drain();

    std::vector<std::thread> threads_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    const std::function<void(int)> * fn_ = nullptr;
    int n_tasks_ = 0;
    std::atomic<int> next_{0};
    int busy_ = 0;
    uint64_t gen_ = 0;
    bool stop_ = false;
};

class TransducerDecoder {
public:
    TransducerDecoder(const TinyAsrModel & model, int lang_id, int beam_size, int max_symbols_per_step,
                      const std::vector<std::string> & hotwords = {}, float hotword_score = 1.5f);

    void reset(int lang_id, int beam_size, int max_symbols_per_step,
               const std::vector<std::string> & hotwords = {}, float hotword_score = 1.5f);

    // Feed encoded frames: enc_out is row-major [n_frames, encoder_out_dim].
    // Returns false if interrupted by cancellation (`cancel_gen->load() != start_gen`).
    bool decode_frames(const float * enc_out, int n_frames,
                       const std::atomic<uint64_t> * cancel_gen = nullptr,
                       uint64_t start_gen = 0);

    // Format current best hypothesis into Result tokens + text.
    // When `finalized` is true, incomplete hotword prefixes have their provisional
    // pending bonus subtracted before selecting the winning hypothesis.
    void extract_result(Result & out, bool finalized = false) const;

    int total_frames() const noexcept { return global_frame_; }

    // Format token IDs to UTF-8 display text using language writing rules.
    static std::string format_tokens(const ModelConfig & cfg, int lang_id, const std::vector<int32_t> & ids);

private:
    void init_hypothesis(Hypothesis & hyp) const;
    void compute_decoder_proj(Hypothesis & hyp) const;
    void advance_hypothesis(Hypothesis & hyp, int32_t token_id, int frame, float tok_log_prob,
                            bool defer_prediction = false) const;
    void update_predictor(Hypothesis & hyp) const;
    // Fill deferred predictor outputs of `hyps`, reusing cached token histories.
    void ensure_predictor(std::vector<Hypothesis *> & hyps);
    void joiner_rows(const float * hidden, float * scores, size_t count);
    // Run fn(r0, r1) over row ranges of [0, rows), split across the pool for large matvecs.
    void for_rows(int rows, int cols, const std::function<void(int, int)> & fn) const;
    void project_encoder(const float * enc_out, int n_frames, std::vector<float> & enc_proj) const;
    bool decode_greedy(const std::vector<float> & enc_proj, int n_frames,
                       const std::atomic<uint64_t> * cancel_gen, uint64_t start_gen);
    bool decode_beam(const std::vector<float> & enc_proj, int n_frames,
                     const std::atomic<uint64_t> * cancel_gen, uint64_t start_gen);

    const TinyAsrModel & model_;
    int lang_id_ = 0;
    int beam_size_ = 1;
    int max_symbols_per_step_ = 10;
    std::vector<int32_t> allowed_ids_;
    std::vector<float> allowed_w_; // packed [allowed_ids_.size(), joiner_dim]
    std::vector<float> allowed_b_; // packed [allowed_ids_.size()]
    HotwordTrie hotwords_;
    std::vector<Hypothesis> hyps_;
    std::unordered_map<std::vector<int32_t>, PredictorState, TokenSeqHash> pred_cache_;
    std::unique_ptr<DecoderPool> pool_;
    int global_frame_ = 0;
};

} // namespace parakeet::tinyasr::detail
