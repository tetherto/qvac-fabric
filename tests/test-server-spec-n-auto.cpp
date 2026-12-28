#include "server-spec-n-auto.h"
#include "ngram-map.h"
#include "speculative.h"

#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include <vector>

// step seconds of a 27B Q4_0 verify on an M3 Ultra by row count (llama-bench, one forward of n tokens)
static double t_m3(int32_t rows) {
    if (rows <= 1)  { return 0.025; }
    if (rows <= 8)  { return 0.039; }
    if (rows <= 16) { return 0.063; }
    if (rows <= 32) { return 0.111; }
    if (rows <= 48) { return 0.159; }
    return 0.204;
}

static std::vector<int32_t> seqs_of(int32_t n_gen) {
    std::vector<int32_t> seqs;
    for (int32_t i = 0; i < n_gen; ++i) {
        seqs.push_back(i);
    }
    return seqs;
}

// the first sample of a row count is dropped (steps of one slot)
static void time_rows(server_spec_n_auto & sa, int32_t rows, double t) {
    sa.observe_step(rows, t, 1);
    if (sa.n_timed[rows] == 1) {
        sa.observe_step(rows, t, 1);
    }
}

// runs n_steps steps with the given cost model and per-position acceptance p, returns how often each k was picked
// over the last half. like the server, a draft shorter than n_min comes back empty, and such a step (fewer rows than
// planned) is not timed
static std::map<int32_t, int32_t> simulate(server_spec_n_auto & sa, int32_t n_gen, int32_t n_steps, double p, int32_t n_min = 0) {
    // raw mt19937 output is the same everywhere, unlike the standard distributions
    std::mt19937 rng(42);
    auto u = [&rng]() { return (double) rng() / 4294967296.0; };
    std::map<int32_t, int32_t> hist;
    const auto seqs = seqs_of(n_gen);
    for (int32_t step = 0; step < n_steps; ++step) {
        const int32_t k_pick = sa.pick(seqs);
        if (step >= n_steps / 2) {
            hist[k_pick]++;
        }
        const int32_t k = k_pick < n_min ? 0 : k_pick;
        if (k == k_pick) {
            sa.observe_step(n_gen * (k + 1), t_m3(n_gen * (k + 1)), n_gen);
        }
        for (const int32_t seq : seqs) {
            int32_t n_acc = 0;
            while (n_acc < k && u() < p) {
                ++n_acc;
            }
            if (k > 0) {
                sa.observe_verify(seq, k, n_acc);
            }
        }
    }
    return hist;
}

static int32_t mode_of(const std::map<int32_t, int32_t> & hist) {
    int32_t k_mode = -1;
    int32_t n_mode = -1;
    for (const auto & [k, n] : hist) {
        if (n > n_mode) {
            n_mode = n;
            k_mode = k;
        }
    }
    return k_mode;
}

// nothing measured: k = 0 is timed first, and its first sample does not count
static bool check_first_pick() {
    server_spec_n_auto sa;
    sa.init(1, 7, 0);
    const auto seqs = seqs_of(1);
    if (sa.pick(seqs) != 0) {
        return false;
    }
    sa.observe_step(1, 0.025, 1);
    if (sa.t_meas(1) != 0.0 || sa.pick(seqs) != 0) {
        return false;
    }
    sa.observe_step(1, 0.025, 1);
    return sa.t_meas(1) == 0.025;
}

// the row-count estimate is the minimum of the last t_window samples, also when fewer are kept
static bool check_window_min() {
    server_spec_n_auto sa;
    sa.init(1, 3, 0);
    sa.observe_step(4, 0.010); // dropped
    sa.observe_step(4, 0.050);
    sa.observe_step(4, 0.040);
    if (sa.t_meas(4) != 0.040) {
        return false;
    }
    sa.observe_step(4, 0.060);
    sa.observe_step(4, 0.070);
    sa.observe_step(4, 0.080);
    if (sa.t_meas(4) != 0.040) {
        return false;
    }
    sa.observe_step(4, 0.090); // the 0.040 sample leaves the window
    return sa.t_meas(4) == 0.060;
}

// the estimate per (generating slots, k) is the mean of its last t_window samples, also when fewer are kept, while the
// row-count estimate of the same steps stays their minimum
static bool check_window_mean_gk() {
    server_spec_n_auto sa;
    sa.init(1, 3, 0);
    const auto near = [](double a, double b) { return std::fabs(a - b) < 1e-12; };
    sa.observe_step(4, 0.010, 1); // dropped
    sa.observe_step(4, 0.050, 1);
    sa.observe_step(4, 0.030, 1);
    if (!near(sa.t_meas_gk(1, 3), 0.040) || !near(sa.t_meas(4), 0.030) || sa.n_meas_gk(1, 3) != 2) {
        return false;
    }
    sa.observe_step(4, 0.060, 1);
    sa.observe_step(4, 0.020, 1);
    if (!near(sa.t_meas_gk(1, 3), 0.040) || !near(sa.t_meas(4), 0.020)) {
        return false;
    }
    sa.observe_step(4, 0.090, 1); // the 0.050 sample leaves the window
    return near(sa.t_meas_gk(1, 3), 0.050) && near(sa.t_meas(4), 0.020) && sa.t_meas_gk(1, 2) == 0.0;
}

// an unmeasured row count takes the time of the nearest measured smaller one
static bool check_estimate() {
    server_spec_n_auto sa;
    sa.init(2, 7, 0);
    time_rows(sa, 2, 0.030);
    time_rows(sa, 8, 0.040);
    return sa.t_est(5) == 0.030 && sa.t_est(12) == 0.040 && sa.t_est(1) == 0.0;
}

// probes stay in range when the best k is 0 or n_max
static bool check_probe_bounds() {
    for (const int32_t n_gen : { 1, 8 }) {
        server_spec_n_auto sa;
        sa.init(8, 7, 0);
        const auto hist = simulate(sa, n_gen, 400, n_gen == 1 ? 0.9 : 0.05);
        for (const auto & [k, n] : hist) {
            if (k < 0 || k > 7) {
                return false;
            }
        }
        if (mode_of(hist) != (n_gen == 1 ? 7 : 0)) {
            return false;
        }
    }
    return true;
}

// with --spec-draft-n-min, drafts shorter than it come back empty, so they are never picked
static bool check_n_min() {
    server_spec_n_auto sa;
    sa.init(1, 7, 3);
    const auto hist = simulate(sa, 1, 300, 0.7, 3);
    return hist.count(1) == 0 && hist.count(2) == 0 && mode_of(hist) == 7;
}

// the last k stays unless another one is more than (1 - r_keep) better
static bool check_hysteresis() {
    server_spec_n_auto sa;
    sa.init(1, 2, 0);
    const auto seqs = seqs_of(1);
    // no verifies yet: every position accepts with the prior 0.5, len(0..2) = 1, 1.5, 1.75
    time_rows(sa, 1, 0.025);  // 40 tokens/s
    time_rows(sa, 2, 0.030);  // 50
    time_rows(sa, 3, 0.0345); // 50.7
    sa.k_last[0] = 1;
    if (sa.pick(seqs) != 1) {
        return false;
    }
    sa.observe_step(3, 0.033, 1); // 53.0
    return sa.pick(seqs) == 2;
}

// a new task on a slot drops the slot's acceptance, the all-slot rate stays as the prior
static bool check_reset_seq() {
    server_spec_n_auto sa;
    sa.init(2, 3, 0);
    for (int32_t i = 0; i < 20; ++i) {
        sa.observe_verify(0, 3, 0);
        sa.observe_verify(1, 3, 3);
    }
    const double p_all = (sa.n_hit[0] + 1.0) / (sa.n_reached[0] + 2.0);
    if (sa.p_accept(0, 0) >= p_all) {
        return false;
    }
    sa.reset_seq(0);
    return std::fabs(sa.p_accept(0, 0) - p_all) < 1e-12 && sa.p_accept(1, 0) > p_all;
}

// a slot left alone reads the times of its own shape: 8 rows of 4 slots with 1-token drafts (4 drafter blocks) are slower
// than 8 rows of one slot with a 7-token draft, and the row count alone would pick no draft
static bool check_shape() {
    server_spec_n_auto sa;
    sa.init(4, 7, 0);
    const auto seqs = seqs_of(1);
    for (int32_t k = 0; k <= 7; ++k) {
        for (int32_t i = 0; i < 2; ++i) {
            sa.observe_step(k + 1, k == 0 ? 0.010 : k == 7 ? 0.018 : 0.030, 1);
        }
    }
    for (int32_t i = 0; i < 5; ++i) {
        sa.observe_step(8, 0.050, 4);
    }
    // prior acceptance 0.5 per position: k = 7 gives 1.99 tokens in 18 ms against 1 in 10 ms
    return sa.t_meas(8) == 0.050 && sa.t_meas_gk(1, 7) == 0.018 && sa.pick(seqs) == 7;
}

// on the M3 cost model with p = 0.7 per position: 7 drafts for one slot, 1 for four, 0 or 1 for eight (within 5%)
static bool check_converges() {
    const struct {
        int32_t n_gen;
        int32_t k_lo;
        int32_t k_hi;
    } cases[] = { { 1, 7, 7 }, { 4, 1, 1 }, { 8, 0, 1 } };
    for (const auto & c : cases) {
        server_spec_n_auto sa;
        sa.init(8, 7, 0);
        const int32_t k = mode_of(simulate(sa, c.n_gen, 400, 0.7));
        if (k < c.k_lo || k > c.k_hi) {
            fprintf(stderr, "n_gen = %d: picked k = %d\n", c.n_gen, k);
            return false;
        }
    }
    return true;
}

// Fixed full-width outcomes and row times for one generating slot; the golden bytes are the merged n_auto stream.
static bool check_default_width_stream() {
    constexpr char expected[] =
        "00112233445566777777777777777777"
        "77777777777777777777777777777777"
        "77777777777777767777777777777777";
    constexpr int32_t matches[] = {7, 7, 0, 2, 7, 7, 7, 0};
    common_params_speculative_draft draft;
    draft.n_max = 7;
    draft.n_auto = true;
    common_params_sampling sampling;
    sampling.temp = 0;
    server_spec_width width;
    width.begin_request(0, draft, sampling, true);
    width.history.init(1, draft.n_max, 0);
    const std::vector<int32_t> seqs = {0};
    for (size_t i = 0; i < sizeof(expected) - 1; ++i) {
        auto * history = width.before_draft(draft.n_auto, {0});
        int32_t k;
        if (history) {
            k = history->pick(seqs);
            history->observe_step(k + 1, (k == 0 ? 20.0 : 23.0 + 2.0 * k) / 1000, 1);
            history->observe_verify(0, k, std::min(k, matches[i % 8]));
        } else if (auto * rate = width.rate_for(0)) {
            rate->probs.assign(draft.n_max, 0.8f);
            k = (int32_t) rate->choose(draft.widths);
            rate->probs.resize(k);
            rate->observe(std::min(k, matches[i % 8]));
        } else {
            k = draft.n_max;
        }
        if (k != expected[i] - '0') {
            fprintf(stderr, "default width at step %zu: expected %c, got %d\n", i, expected[i], k);
            return false;
        }
    }
    return true;
}

static bool check_request_width_modes() {
    common_params_speculative_draft draft;
    common_params_sampling sampling;
    sampling.temp = 0;
    server_spec_width width;
    width.begin_request(0, draft, sampling, true);
    if (width.rate_for(0) || width.before_draft(draft.n_auto, {0})) {
        return false; // fixed width
    }
    draft.n_auto = draft.n_auto_confidence = true;
    width.begin_request(0, draft, sampling, true);
    if (!width.rate_for(0) || width.before_draft(draft.n_auto, {0})) {
        return false;
    }
    width.begin_request(0, draft, sampling, false);
    if (width.rate_for(0) || !width.before_draft(draft.n_auto, {0})) {
        return false;
    }
    sampling.temp = 1;
    width.begin_request(0, draft, sampling, true);
    return !width.rate_for(0) && width.before_draft(draft.n_auto, {0});
}

static bool check_reserved_slots() {
    common_params_speculative_draft draft;
    draft.n_auto = draft.n_auto_confidence = true;
    common_params_sampling sampling;
    sampling.temp = 0;
    server_spec_width width(8);

    width.begin_request(6, draft, sampling, true);
    auto * rate = width.rate_for(6);
    if (!rate || width.before_draft(true, {6})) {
        return false;
    }
    rate->probs = {0.4f};
    width.begin_request(2, draft, sampling, true);
    if (!width.rate_for(2) || width.before_draft(true, {2, 6}) != &width.history ||
            width.before_draft(true, {2, 6}, true)) {
        return false;
    }
    sampling.temp = 1;
    width.begin_request(2, draft, sampling, true);
    if (width.rate_for(2) || !width.before_draft(true, {2}) || width.before_draft(true, {6}) ||
            width.before_draft(true, {2, 6}, true) != &width.history ||
            width.rate_for(6) != rate || rate->probs != std::vector<float>{0.4f}) {
        return false;
    }
    width.begin_request(6, draft, sampling, true);
    return !width.rate_for(6) && width.before_draft(true, {6});
}

static void check_mixed(const char * path) {
    constexpr int32_t model_max = 7, copy_max = 15, n_seq = 2;
    auto mp = llama_model_default_params();
    ggml_backend_dev_t cpu_only[] = { nullptr };
    mp.devices = cpu_only;
    mp.n_gpu_layers = 0;
    llama_model_ptr model(llama_model_load_from_file(path, mp));
    GGML_ASSERT(model);
    auto cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_batch = cp.n_ubatch = 64;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.n_seq_max = n_seq;
    llama_context_ptr target(llama_init_from_model(model.get(), cp));
    llama_context_ptr draft(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(target && draft);
    auto mem = llama_get_memory(draft.get());

    common_params_speculative params;
    params.types = { COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 };
    params.ngram_simple.size_n = 2;
    params.ngram_simple.size_m = copy_max;
    params.draft.n_max = model_max;
    params.draft.n_min = 1;
    params.draft.p_min = 0;

    // Both slots end in 8. The sampled 7 in slot 0 completes an earlier [8,7]; slot 1 samples 10 and misses.
    constexpr llama_pos anchor = 24;
    llama_tokens prompt(anchor, 9);
    prompt[1] = prompt.back() = 8;
    prompt[2] = 7;
    llama_tokens proposals[n_seq];
    common_speculative_ptr spec(common_speculative_init(params, n_seq));
    GGML_ASSERT(spec);
    auto propose = [&](int32_t k, int32_t limit0, int32_t limit1) {
        for (llama_seq_id seq = 0; seq < n_seq; ++seq) {
            GGML_ASSERT(llama_memory_seq_rm(mem, seq, anchor, -1));
            proposals[seq].clear();
            auto & dp = common_speculative_get_draft_params(spec.get(), seq);
            dp.n_max = seq == 0 ? limit0 : limit1;
            dp.drafting = dp.n_max > 0;
            dp.id_last = seq == 0 ? 7 : 10;
            dp.pos0 = anchor;
            dp.prompt = &prompt;
            dp.result = &proposals[seq];
        }
        common_speculative_draft(spec.get(), k);
    };
    server_spec_n_auto sa;
    auto planned = [&](llama_seq_id seq, int32_t k, bool replay = false) {
        return sa.planned_draft(spec.get(), seq, k, (int32_t) proposals[seq].size(), replay);
    };

    // A requested DFlash without a draft context is not an initialized model drafter.
    sa.init(n_seq, spec.get(), 1);
    GGML_ASSERT(sa.n_max == copy_max);
    propose(-1, 3, 0);
    GGML_ASSERT(proposals[0] == llama_tokens(3, 9) && planned(0, 3));
    sa.observe_verify(0, 3, 3, spec.get());
    GGML_ASSERT(sa.n_hit[2] == 1);

    params.types.back() = COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE;
    params.draft.ctx_tgt = target.get();
    params.draft.ctx_dft = draft.get();
    spec.reset(common_speculative_init(params, n_seq));
    GGML_ASSERT(spec);
    sa.init(n_seq, spec.get(), 1);
    GGML_ASSERT(sa.n_max == model_max && sa.allowed(model_max) && !sa.allowed(model_max + 1));

    common_batch batch(target.get());
    for (llama_seq_id seq = 0; seq < n_seq; ++seq) {
        common_speculative_begin(spec.get(), seq, prompt);
        for (llama_pos pos = 0; pos < anchor; ++pos) {
            batch.add(prompt[pos], pos, seq, false);
        }
    }
    GGML_ASSERT(common_speculative_process(spec.get(), batch));
    const int32_t first = sa.pick({0, 1});
    GGML_ASSERT(first == 0);
    propose(first, copy_max, copy_max);
    GGML_ASSERT(proposals[0] == llama_tokens(copy_max, 9) && proposals[1].empty());
    GGML_ASSERT(llama_memory_seq_pos_max(mem, 1) == anchor - 1);
    GGML_ASSERT(!planned(0, first) && planned(1, first));

    // A miss while slot 1 generates alone supplies the one-row bootstrap measurement.
    propose(0, 0, copy_max);
    GGML_ASSERT(proposals[1].empty() && planned(1, 0));
    time_rows(sa, 1, 0.01);
    const int32_t positive = sa.pick({0});
    GGML_ASSERT(positive > 0 && positive <= model_max);
    propose(positive, copy_max, 0);
    GGML_ASSERT(proposals[0] == llama_tokens(copy_max, 9));

    // Both slots fill the planned rows, but only slot 1 ran the model for those rows.
    constexpr int32_t k = 3;
    propose(k, k, copy_max);
    GGML_ASSERT(proposals[0] == llama_tokens(k, 9) && proposals[1].size() == k);
    GGML_ASSERT(!common_speculative_drafted_by_model(spec.get(), 0) && common_speculative_drafted_by_model(spec.get(), 1));
    GGML_ASSERT(llama_memory_seq_pos_max(mem, 0) == anchor - 1 && llama_memory_seq_pos_max(mem, 1) == anchor + k - 1);
    GGML_ASSERT(!planned(0, k) && planned(1, k) && !planned(1, k, true));

    sa.observe_verify(1, k, k - 1, spec.get());
    GGML_ASSERT(sa.n_reached[k - 1] == 1 && sa.n_hit[0] == 1 &&
                sa.n_reached_seq[model_max + k - 1] == 1 && sa.n_hit_seq[model_max] == 1);
    const auto reached = sa.n_reached, hit = sa.n_hit, reached_seq = sa.n_reached_seq, hit_seq = sa.n_hit_seq;
    sa.observe_verify(0, k, k, spec.get());
    GGML_ASSERT(sa.n_reached == reached && sa.n_hit == hit && sa.n_reached_seq == reached_seq && sa.n_hit_seq == hit_seq);

    // The long copy and short model still total exactly 2*(k+1) rows; neither slot ran the plan.
    propose(k, k + 1, k - 1);
    GGML_ASSERT(proposals[0] == llama_tokens(k + 1, 9) && proposals[1].size() == k - 1);
    GGML_ASSERT(!planned(0, k) && !planned(1, k));
    propose(k, 0, copy_max);
    GGML_ASSERT(planned(1, k) && !planned(1, k - 1));
    time_rows(sa, k + 1, 0.03);
    GGML_ASSERT(sa.t_meas(k + 1) == 0.03 && sa.t_meas(1) == 0.01);
    propose(0, 0, copy_max);
    GGML_ASSERT(proposals[1].empty() && planned(1, 0) && llama_memory_seq_pos_max(mem, 1) == anchor - 1);
}

// a table wider than the step's drafts (tree steps reach past the drafter's n_max by the lookup chain): a chain step's
// picks stay at most k_max, and once 0..k_max are timed it adapts instead of returning an untimed larger k
static bool check_k_max() {
    server_spec_n_auto sa;
    sa.init(1, 10, 0);
    const auto seqs = seqs_of(1);
    for (int32_t step = 0; step < 200; ++step) {
        const int32_t k = sa.pick(seqs, 7);
        if (k > 7) {
            fprintf(stderr, "step %d: picked k = %d > 7\n", step, k);
            return false;
        }
        sa.observe_step(k + 1, t_m3(k + 1), 1);
        if (k > 0) {
            sa.observe_verify(0, k, k);
        }
    }
    // every draft accepted: the longest allowed one
    return sa.pick(seqs, 7) == 7;
}

// the rate policy sizes trees only when it sizes every slot; one slot prices with its own rate, several share a row
// budget, and the caller's limit holds for both
static bool check_tree_nodes() {
    common_params_speculative_draft draft;
    draft.n_auto = draft.n_auto_confidence = true;
    common_params_sampling sampling;
    sampling.temp = 0;
    server_spec_width width(4);
    width.begin_request(1, draft, sampling, true);
    if (!width.all_rated({1}) || width.all_rated({1, 3}) || width.all_rated({})) {
        return false;
    }
    width.begin_request(3, draft, sampling, true);
    const std::vector<double> weak(4, 0.01);
    const std::vector<double> strong = { 0.9, 0.8 };
    return width.all_rated({1, 3}) && width.tree_nodes({1}, weak, 8) == 0 && width.tree_nodes({1, 3}, weak, 8) == 0 &&
           width.tree_nodes({1}, strong, 8) == 2 && width.tree_nodes({1, 3}, strong, 8) == 2 &&
           width.tree_nodes({1}, strong, 1) == 1 && width.tree_nodes({1, 3}, strong, 0) == 0;
}

// The members of server_slot that the choice between trees and chains reads.
struct tree_test_slot {
    bool busy = true, generating = true, sampled = false;
    bool spec_is_replay = false, spec_tree_root = false;
    llama_tokens spec_draft;
    std::vector<int32_t> spec_draft_parents, spec_i_batch;
    std::vector<std::vector<llama_token_data>> spec_draft_q;

    bool is_processing() const { return busy; }
    bool can_draft_tree() const { return generating; }
    bool use_spec_rejection() const { return sampled; }
};

static constexpr uint32_t tree_test_cap = 15; // rollback slots of a tree

static size_t n_tree_slots(std::vector<tree_test_slot> slots, size_t max_trees = 4) {
    return server_spec_tree_slots(slots, tree_test_cap, max_trees).size();
}

static bool check_tree_slots() {
    std::vector<tree_test_slot> slots(3);
    slots[1].busy = false;
    const auto trees = server_spec_tree_slots(slots, tree_test_cap, 2);
    auto prompt = slots;
    prompt[2].generating = false;
    return trees.size() == 2 && trees[0] == &slots[0] && trees[1] == &slots[2] && n_tree_slots(slots, 1) == 0 &&
           n_tree_slots(prompt) == 0 && n_tree_slots({}) == 0;
}

static bool check_root_after_reset() {
    tree_test_slot slot;
    slot.spec_draft     = { 7 };
    slot.spec_draft_q   = { { { 7, 1.0f, 0.8f }, { 8, 0.0f, 0.2f } } };
    slot.spec_i_batch   = { 0, 1 };
    slot.spec_tree_root = true;
    slot.spec_draft_parents = { -1 };
    server_spec_reset_draft(slot);
    // A greedy request with one token left verifies only its root, without asking for a new draft.
    return slot.spec_draft.empty() && slot.spec_draft_q.empty() && slot.spec_draft_parents.empty() && slot.spec_i_batch.empty() &&
           !slot.spec_tree_root;
}

static bool check_tree_replay() {
    // The sampled peer keeps the greedy slot on chains. It finishes as the greedy slot restores a checkpoint with one correction.
    std::vector<tree_test_slot> slots(2);
    slots[0].spec_draft = { 8 };
    slots[1].sampled = true;
    const bool chains_beside_sampled = n_tree_slots(slots) == 0;
    slots[1].busy = false;
    slots[0].spec_is_replay = true;
    const bool chain_replays = n_tree_slots(slots) == 0;
    slots[0].spec_is_replay = false;
    return chains_beside_sampled && chain_replays && n_tree_slots(slots) == 1;
}

static bool keeps_tree(size_t n_draft) {
    tree_test_slot slot;
    slot.spec_draft.assign(n_draft, 7);
    std::vector<tree_test_slot *> trees = { &slot };
    server_spec_chain_oversized(trees, tree_test_cap);
    return trees.size() == 1 && slot.spec_draft.size() == n_draft;
}

static bool check_lookup_trees() {
    tree_test_slot slot;
    slot.spec_draft = common_ngram_simple_draft({ 12, 64, true }, llama_tokens(12, 7), 7);
    std::vector<tree_test_slot *> trees = { &slot };
    server_spec_chain_oversized(trees, tree_test_cap);
    return trees.empty() && slot.spec_draft == llama_tokens(47, 7) && keeps_tree(7) && keeps_tree(tree_test_cap) && !keeps_tree(tree_test_cap + 1);
}

static bool check_lookup_peer() {
    std::vector<tree_test_slot> slots(2);
    auto & copy = slots[0];
    auto & peer = slots[1];
    copy.spec_draft.assign(27, 7);
    for (int32_t i = 0; i < (int32_t) copy.spec_draft.size(); ++i) {
        copy.spec_draft_parents.push_back(i - 1);
    }
    peer.spec_draft         = { 1, 2, 3, 4, 5 };
    peer.spec_draft_parents = { -1, -1, 0, 1, 2 };
    std::vector<tree_test_slot *> trees = { &copy, &peer };
    server_spec_chain_oversized(trees, tree_test_cap);
    return trees.empty() && copy.spec_draft_parents.empty() && copy.spec_draft == llama_tokens(27, 7) &&
           peer.spec_draft_parents.empty() && peer.spec_draft == llama_tokens({ 1, 3, 5 });
}

int main(int argc, char ** argv) {
    if (argc == 2) {
        llama_backend_init();
        check_mixed(argv[1]);
        llama_backend_free();
        return 0;
    }
    GGML_ASSERT(argc == 1);
    const struct {
        bool (*fn)();
        const char * name;
    } checks[] = {
        { check_default_width_stream, "confidence flags unset: byte-identical n_auto width stream" },
        { check_reserved_slots,       "confidence follows the only generating slot" },
        { check_request_width_modes,  "fixed, rate and history request routing" },
        { check_tree_nodes,   "the rate policy sizes trees" },
        { check_tree_slots,   "every busy slot drafts a tree, or none does" },
        { check_lookup_trees, "only lookup drafts within rollback capacity verify as trees" },
        { check_lookup_peer,  "a long lookup preserves its copy and one path of a peer's tree" },
        { check_tree_replay,  "a greedy replay stays a chain after its sampled peer finishes" },
        { check_root_after_reset, "a reused slot has no stale distribution for root-only verification" },
        { check_first_pick,   "nothing measured: k = 0 first, first sample dropped" },
        { check_window_min,   "estimate is the minimum of the last samples" },
        { check_window_mean_gk, "a (slots, k) estimate is the mean of the last samples" },
        { check_estimate,     "unmeasured rows take the nearest smaller measured time" },
        { check_probe_bounds, "probes stay in range at k = 0 and k = n_max" },
        { check_n_min,        "drafts shorter than n_min are never picked" },
        { check_hysteresis,   "the last k stays within r_keep of the best" },
        { check_reset_seq,    "a new task drops the slot's acceptance" },
        { check_shape,        "a (slots, k) time wins over the row count's" },
        { check_converges,    "converges on the M3 cost model" },
        { check_k_max,        "picks stay within the step's k_max" },
    };

    int failures = 0;
    for (const auto & check : checks) {
        if (!check.fn()) {
            fprintf(stderr, "FAIL: %s\n", check.name);
            ++failures;
        }
    }

    return failures == 0 ? 0 : 1;
}
