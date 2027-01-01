#pragma once

#include "server-common.h"
#include "spec-draft-rate.h"
#include "speculative.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

// The helpers over a Slot read and write the slot's own members. Slot: server_slot, or the stand-in of a test.
template<class Slot>
void server_spec_reset_draft(Slot & slot) {
    slot.spec_draft.clear();
    slot.spec_draft_q.clear();
    slot.spec_draft_parents.clear();
    slot.spec_i_batch.clear();
    slot.spec_tree_root = false;
}

template<class Slot>
bool server_spec_can_tree(const Slot & slot, uint32_t rollback_limit) {
    return !slot.use_spec_rejection() && !slot.spec_is_replay && slot.spec_draft.size() <= rollback_limit;
}

// A peer already drafted a tree. Keep one path, never verify siblings as consecutive tokens.
inline void server_spec_keep_chain(llama_tokens & draft, std::vector<int32_t> & parents) {
    if (parents.empty()) {
        return;
    }
    int32_t parent = -1;
    size_t n = 0;
    for (size_t i = 0; i < parents.size(); ++i) {
        if (parents[i] == parent) {
            draft[n++] = draft[i];
            parent = (int32_t) i;
        }
    }
    draft.resize(n);
    parents.clear();
}

// The slots that draft trees this step: every busy slot, or none, since their verify ubatch holds nothing but trees.
template<class Slot>
std::vector<Slot *> server_spec_tree_slots(std::vector<Slot> & slots, uint32_t rollback_limit, size_t max_trees) {
    std::vector<Slot *> trees;
    for (auto & slot : slots) {
        if (!slot.is_processing()) {
            continue;
        }
        if (!slot.can_draft_tree() || !server_spec_can_tree(slot, rollback_limit)) {
            return {};
        }
        trees.push_back(&slot);
    }
    return trees.size() <= max_trees ? trees : std::vector<Slot *>();
}

// A lookup can exceed the rollback slots of one tree. The whole batch must then use chains.
template<class Slot>
void server_spec_chain_oversized(std::vector<Slot *> & trees, uint32_t rollback_limit) {
    if (std::all_of(trees.begin(), trees.end(), [&](const Slot * slot) { return server_spec_can_tree(*slot, rollback_limit); })) {
        return;
    }
    for (auto * slot : trees) {
        server_spec_keep_chain(slot->spec_draft, slot->spec_draft_parents);
    }
    trees.clear();
}

// --spec-draft-n-auto
//
// one draft length k per step for all generating slots: the k with the most expected tokens per second,
// E[len(k)] / T(n_gen * (k + 1) rows), from measured step times and per-position acceptance
// once the verify batch is compute bound, more slots means each slot should draft less
struct server_spec_n_auto {
    bool model_only = false;
    int32_t n_seq      = 0;
    int32_t n_max      = 0;
    int32_t k_min      = 1; // shortest non-empty draft (--spec-draft-n-min), shorter ones come back empty
    int32_t n_rows_max = 0;

    // step times per batch row count: last t_window samples, the first one dropped (graph setup)
    // the row-count estimate (t_meas) is their minimum, since other server work only makes a step slower; the estimate
    // per (generating slots, k) below (t_meas_gk) is their median, see there
    static constexpr int32_t t_window    = 4;
    static constexpr int32_t t_window_gk = 16; // of t_samples_gk: a neighbor of the size in use differs by 1-2%
    std::vector<double>  t_samples; // [n_rows_max + 1][t_window]
    std::vector<int32_t> n_timed;   // [n_rows_max + 1]

    // the same per (generating slots, k), which the picks read first: a row count alone mixes steps of other shapes,
    // e.g. one slot with an 8-token draft and 4 slots with 1-token drafts (4 drafter blocks, other experts), so a slot
    // left alone at the end of a run read the 4-slot time for its long drafts and fell back to no draft
    std::vector<double>  t_samples_gk; // [n_seq][n_max + 1][t_window_gk]
    std::vector<int32_t> n_timed_gk;   // [n_seq][n_max + 1]

    // per n_gen: steps taken (for the probe) and the last k picked
    std::vector<int64_t> n_steps;
    std::vector<int32_t> k_last;

    // per draft position, all slots and per slot [n_seq][n_max]: decayed counts of verifies that reached / accepted it
    std::vector<double> n_reached;
    std::vector<double> n_hit;
    std::vector<double> n_reached_seq;
    std::vector<double> n_hit_seq;

    static constexpr double  p_decay     = 0.99; // count decay per verify, all slots
    static constexpr double  p_decay_seq = 0.95; // count decay per verify, own slot
    static constexpr double  p_prior     = 4.0;  // weight of the all-slot rate in a slot's rate, in verifies
    static constexpr double  r_keep      = 0.98; // keep the last k while it gives this fraction of the best rate
    static constexpr double  r_keep_tree = 0.99; // the same for the size of tree drafts
    static constexpr int64_t probe_every = 32;   // re-time a neighbor of the best k every this many steps

    void init(int32_t n_seq_, int32_t n_max_, int32_t n_min_) {
        model_only = false;
        n_seq      = std::max(1, n_seq_);
        n_max      = std::max(0, n_max_);
        k_min      = std::max(1, n_min_);
        n_rows_max = n_seq * (n_max + 1);
        t_samples    .assign((size_t) (n_rows_max + 1) * t_window, 0.0);
        n_timed      .assign((size_t) (n_rows_max + 1), 0);
        t_samples_gk .assign((size_t) n_seq * (n_max + 1) * t_window_gk, 0.0);
        n_timed_gk   .assign((size_t) n_seq * (n_max + 1), 0);
        n_steps      .assign(n_seq, 0);
        k_last       .assign(n_seq, -1);
        n_reached    .assign(n_max, 0.0);
        n_hit        .assign(n_max, 0.0);
        n_reached_seq.assign((size_t) n_seq * n_max, 0.0);
        n_hit_seq    .assign((size_t) n_seq * n_max, 0.0);
    }

    // n_extra: draft nodes past the drafter's n_max (the server's prompt-lookup chain in tree steps)
    void init(int32_t n_seq_, const common_speculative * spec, int32_t n_min_, int32_t n_extra = 0) {
        const int32_t model_max = common_speculative_n_max_mixed_model(spec);
        init(n_seq_, (model_max >= 0 ? model_max : common_speculative_n_max(spec, false)) + n_extra, n_min_);
        model_only = model_max >= 0;
    }

    bool ready() const {
        return !n_timed.empty();
    }

    bool allowed(int32_t k) const {
        return k == 0 || (k >= k_min && k <= n_max);
    }

    // 0 if not measured
    double t_meas(int32_t rows) const {
        if (rows < 1 || rows > n_rows_max) {
            return 0.0;
        }
        const int32_t n = std::min(n_timed[rows] - 1, t_window);
        double t = 0.0;
        for (int32_t s = 0; s < n; ++s) {
            const double ts = t_samples[(size_t) rows * t_window + s];
            t = t > 0.0 ? std::min(t, ts) : ts;
        }
        return t;
    }

    // 0 if not measured
    double t_meas_gk(int32_t n_gen, int32_t k) const {
        if (n_gen < 1 || n_gen > n_seq || k < 0 || k > n_max) {
            return 0.0;
        }
        const size_t  i = (size_t) (n_gen - 1) * (n_max + 1) + k;
        const int32_t n = std::min(n_timed_gk[i] - 1, t_window_gk);
        // the middle of the size's last samples. The minimum rated the size in use, timed every step, against neighbors
        // timed only by probes: the minimum of more samples is lower, so the size in use looked cheap. One request on an
        // M5 Ultra (Qwen4-35B-A3B + DFlash2, 12 prompts of 16K): it timed 6 nodes 0.45 ms above 5 where fixed sizes
        // differ by 0.24, sized the trees at 5.6-6.6 nodes, 233.5 t/s (5 runs); the mean 236.3 (2 runs; fixed 7 nodes 238.9)
        // later the median: a few slow steps among the samples of a probed size kept it out
        if (n < 1) {
            return 0.0;
        }
        const auto it = t_samples_gk.begin() + i * t_window_gk;
        std::vector<double> t(it, it + n);
        std::sort(t.begin(), t.end());
        return 0.5 * (t[(n - 1) / 2] + t[n / 2]);
    }

    // timed samples of k on n_gen slots (the first step of a shape is not timed)
    int32_t n_meas_gk(int32_t n_gen, int32_t k) const {
        if (n_gen < 1 || n_gen > n_seq || k < 0 || k > n_max) {
            return 0;
        }
        return std::max(0, n_timed_gk[(size_t) (n_gen - 1) * (n_max + 1) + k] - 1);
    }

    // the step time of k on n_gen slots, else the row-count estimate
    double t_est_gk(int32_t n_gen, int32_t k) const {
        const double t = t_meas_gk(n_gen, k);
        return t > 0.0 ? t : t_est(n_gen * (k + 1));
    }

    // unmeasured: the time of the nearest measured step with fewer rows (optimistic, so that it gets tried once)
    double t_est(int32_t rows) const {
        double t = t_meas(rows);
        for (int32_t r = std::min(rows, n_rows_max + 1) - 1; t <= 0.0 && r >= 1; --r) {
            t = t_meas(r);
        }
        return t;
    }

    // the slot's own rate, with the all-slot rate as prior
    double p_accept(int32_t seq, int32_t i) const {
        const double p_all = (n_hit[i] + 1.0) / (n_reached[i] + 2.0);
        const size_t j     = (size_t) seq * n_max + i;
        return (n_hit_seq[j] + p_prior * p_all) / (n_reached_seq[j] + p_prior);
    }

    // expected tokens per step: per slot 1 + sum_i prod_{j <= i} p_j
    double len(const std::vector<int32_t> & seqs, int32_t k) const {
        double e = 0.0;
        for (const int32_t seq : seqs) {
            double q = 1.0;
            e += 1.0;
            for (int32_t i = 0; i < k; ++i) {
                q *= p_accept(seq, i);
                e += q;
            }
        }
        return e;
    }

    // seqs: the generating slots; k_max: the longest draft of the step (n_max can be larger, for tree steps)
    int32_t pick(const std::vector<int32_t> & seqs, int32_t k_max = INT32_MAX) {
        const int32_t n_gen = std::min((int32_t) seqs.size(), n_seq);
        if (n_gen < 1) {
            return 0;
        }
        const auto allowed_pick = [&](int32_t k) { return allowed(k) && k <= k_max; };

        // a k not yet timed on this many slots is tried (twice: the first step of a shape is not timed)
        for (int32_t k = 0; k <= n_max; ++k) {
            if (allowed_pick(k) && t_meas_gk(n_gen, k) <= 0.0) {
                return k;
            }
        }

        int32_t k_best = 0;
        double  r_best = -1.0;
        for (int32_t k = 0; k <= n_max; ++k) {
            if (!allowed_pick(k)) {
                continue;
            }
            const double r = len(seqs, k) / t_est_gk(n_gen, k);
            if (r > r_best) {
                r_best = r;
                k_best = k;
            }
        }

        // steps in the same row tiles cost about the same, do not flip between them on noise
        int32_t & k_prev = k_last[n_gen - 1];
        if (k_prev >= 0 && k_prev != k_best && allowed_pick(k_prev) && len(seqs, k_prev) / t_est_gk(n_gen, k_prev) >= r_keep * r_best) {
            k_best = k_prev;
        }
        if (k_best != k_prev) {
            SRV_INF("draft length for %d generating slots: %d (%.2f tokens per step in %.1f ms)\n",
                    n_gen, k_best, len(seqs, k_best), 1e3 * t_est_gk(n_gen, k_best));
            k_prev = k_best;
        }

        // the other times go stale as the context grows: time the next allowed k above or below now and then
        const int64_t i = n_steps[n_gen - 1]++;
        if (i % probe_every == probe_every - 1) {
            const int32_t dir = (i / probe_every) % 2 == 0 ? 1 : -1;
            for (int32_t k = k_best + dir; k >= 0 && k <= n_max; k += dir) {
                if (allowed_pick(k)) {
                    return k;
                }
            }
        }

        return k_best;
    }

    // In a mixed step equal row totals can hide a copy in one slot and a short model draft in another.
    bool planned_draft(const common_speculative * spec, llama_seq_id seq, int32_t k, int32_t n_draft, bool replay) const {
        return !model_only || (!replay && n_draft == k && (k == 0 || common_speculative_drafted_by_model(spec, seq)));
    }

    // rows: the rows of a step that ran exactly the picked k on every generating slot, n_gen of them (0: unknown)
    void observe_step(int32_t rows, double t, int32_t n_gen = 0) {
        if (rows < 1 || rows > n_rows_max) {
            return;
        }
        if (n_gen >= 1 && n_gen <= n_seq && rows % n_gen == 0 && rows / n_gen - 1 <= n_max) {
            const size_t i = (size_t) (n_gen - 1) * (n_max + 1) + (rows / n_gen - 1);
            if (n_timed_gk[i]++ > 0) {
                t_samples_gk[i * t_window_gk + (n_timed_gk[i] - 2) % t_window_gk] = t;
            }
        }
        if (n_timed[rows]++ == 0) {
            return;
        }
        t_samples[(size_t) rows * t_window + (n_timed[rows] - 2) % t_window] = t;
    }

    // a new task on the slot: its acceptance starts over
    void reset_seq(int32_t seq) {
        if (seq < 0 || seq >= n_seq) {
            return;
        }
        std::fill(n_reached_seq.begin() + (size_t) seq * n_max, n_reached_seq.begin() + (size_t) (seq + 1) * n_max, 0.0);
        std::fill(n_hit_seq    .begin() + (size_t) seq * n_max, n_hit_seq    .begin() + (size_t) (seq + 1) * n_max, 0.0);
    }

    void observe_verify(int32_t seq, int32_t n_draft, int32_t n_accepted, const common_speculative * spec = nullptr) {
        if (seq < 0 || seq >= n_seq || (model_only && !common_speculative_drafted_by_model(spec, seq))) {
            return;
        }
        double * reached = n_reached_seq.data() + (size_t) seq * n_max;
        double * hit     = n_hit_seq    .data() + (size_t) seq * n_max;
        for (int32_t i = 0; i < n_draft && i < n_max && i <= n_accepted; ++i) {
            const double a = i < n_accepted ? 1.0 : 0.0;
            n_reached[i] = p_decay     * n_reached[i] + 1.0;
            n_hit[i]     = p_decay     * n_hit[i]     + a;
            reached[i]   = p_decay_seq * reached[i]   + 1.0;
            hit[i]       = p_decay_seq * hit[i]       + a;
        }
    }
};

struct server_spec_width {
    server_spec_n_auto history;
    // Each slot keeps its own calibration across steps with other active
    // requests. The server can reserve more slots than it is currently using.
    std::vector<std::optional<common_spec_draft_rate>> rates;

    explicit server_spec_width(size_t n_slots = 1) : rates(n_slots) {}

    common_spec_draft_rate * rate_for(int32_t seq) {
        auto & rate = rates.at(seq);
        return rate ? &*rate : nullptr;
    }

    // The rate policy sizes the drafts of all these slots.
    bool all_rated(const std::vector<int32_t> & seqs) {
        return !seqs.empty() && std::all_of(seqs.begin(), seqs.end(), [&](int32_t seq) { return rate_for(seq) != nullptr; });
    }

    // The nodes that the trees of a step keep in all, at most n_max: a prefix of values, the acceptance probabilities,
    // largest first.
    size_t tree_nodes(const std::vector<int32_t> & seqs, const std::vector<double> & values, size_t n_max) {
        const size_t n = seqs.size() == 1 ? rate_for(seqs[0])->choose_nodes(values) :
                                            common_spec_draft_rate::packed_rows(seqs.size(), values);
        return std::min(n, n_max);
    }

    void begin_request(int32_t seq, const common_params_speculative_draft & draft,
                       const common_params_sampling & sampling, bool eligible) {
        auto & rate = rates.at(seq);
        rate.reset();
        if (!draft.n_auto_confidence || !eligible || sampling.temp > 0 || sampling.dynatemp_range > 0 || sampling.mirostat != 0) {
            return;
        }
        const auto has = [&](common_sampler_type type) {
            return std::find(sampling.samplers.begin(), sampling.samplers.end(), type) != sampling.samplers.end();
        };
        if (has(COMMON_SAMPLER_TYPE_TEMPERATURE) && !has(COMMON_SAMPLER_TYPE_ADAPTIVE_P) &&
                !(sampling.xtc_probability > 0 && sampling.xtc_threshold <= 0.5f && has(COMMON_SAMPLER_TYPE_XTC))) {
            rate.emplace(false);
        }
    }

    // A rate-controlled proposal is priced after the lattice walk; history must not cap it beforehand.
    // A packed verifier can handle independent widths. With mixed sampling
    // modes or an equal-width verifier, choose a common model width up front.
    server_spec_n_auto * before_draft(bool n_auto, const std::vector<int32_t> & seqs, bool packed = false) {
        if (!n_auto) {
            return nullptr;
        }
        if ((seqs.size() == 1 || packed) && all_rated(seqs)) {
            return nullptr;
        }
        return &history;
    }
};
