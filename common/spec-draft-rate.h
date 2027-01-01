#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

// The longest draft of one request. A causal drafter can decode blocks past the trained size, with less reliable drafts
// at the end. They pay for some steps after one that accepted a whole trained block.
struct common_spec_draft_limit {
    static constexpr int32_t N_LONG_STEPS = 8;

    int32_t n_trained    = 0; // drafts of a trained block
    int32_t n_long       = 0; // drafts of the longest block, 0: trained blocks only
    int32_t n_long_steps = 0; // steps left with the longest block

    void observe(int32_t n_accepted) {
        n_long_steps = n_accepted >= n_trained ? N_LONG_STEPS : std::max(0, n_long_steps - 1);
    }

    void reset() {
        n_long_steps = 0;
    }

    // alone: no other request drafts in this step, all blocks of a step have the size of the longest one
    int32_t n_max(bool alone) const {
        return alone && n_long_steps > 0 ? std::max(n_long, n_trained) : n_trained;
    }
};

// Greedy DFlash2 width policy. Costs are fixed; only acceptance and the long-run rate learn.
struct common_spec_draft_rate {
    explicit common_spec_draft_rate(bool flat) {
        constexpr std::array<double, n_bins> prior = {
            0.05, 0.08, 0.08, 0.21, 0.26, 0.35, 0.46, 0.55, 0.66, 0.80, 0.84, 0.92, 0.97, 0.994,
        };
        for (std::size_t b = 0; b < n_bins; ++b) {
            seen[b] = 16.0;
            hits[b] = seen[b] * (flat ? 0.5 : prior[b]);
        }
    }

    // Full legal greedy proposal for choose(); truncate to the verified prefix before observe().
    std::vector<float> probs;

    std::size_t choose(const std::vector<int32_t> & widths) const {
        double survival = 1.0;
        double gain = 0.0;
        double best_gain = -std::numeric_limits<double>::infinity();
        std::size_t best = 0;
        std::size_t j = 0;
        double prev_ms = verify_ms(1);
        const std::size_t candidates = widths.empty() ? probs.size() : widths.size();
        for (std::size_t i = 0; i < candidates; ++i) {
            const std::size_t w = widths.empty() ? i + 1 : static_cast<std::size_t>(widths[i]);
            if (w > probs.size()) {
                break;
            }
            // Intermediate rows contribute survival and cost even when their width cannot win.
            for (; j < w; ++j) {
                const std::size_t b = bin(probs[j]);
                survival *= hits[b] / seen[b];
                const double ms = verify_ms(j + 2);
                gain += survival - rate * (ms - prev_ms);
                prev_ms = ms;
            }
            if (gain > best_gain) {
                best_gain = gain;
                best = w;
            }
        }
        return best;
    }

    // the probability of each draft that the whole prefix up to it is accepted
    std::vector<double> survivals() const {
        std::vector<double> result;
        result.reserve(probs.size());
        double survival = 1.0;
        for (float p : probs) {
            const std::size_t b = bin(p);
            survival *= hits[b] / seen[b];
            result.push_back(survival);
        }
        return result;
    }

    // Steps of this many sequences or more take their rows in multiples of it.
    static constexpr std::size_t PACKED_ROWS_STEP = 4;

    // A backend that replays graphs runs a step faster if an earlier one had as many rows. Brings a packed step to the
    // nearest multiple of PACKED_ROWS_STEP: with the most likely further drafts, or without the least likely ones.
    static void round_packed(const std::vector<common_spec_draft_rate *> & policies, std::vector<std::size_t> & widths) {
        if (policies.size() < PACKED_ROWS_STEP) {
            return;
        }
        std::vector<std::vector<double>> survival;
        for (const auto * policy : policies) {
            survival.push_back(policy->survivals());
        }
        const std::size_t n_rows = std::accumulate(widths.begin(), widths.end(), widths.size());
        const std::size_t n_over = n_rows % PACKED_ROWS_STEP;
        if (2 * n_over < PACKED_ROWS_STEP || !add_drafts(survival, PACKED_ROWS_STEP - n_over, widths)) {
            drop_drafts(survival, n_over, widths);
        }
    }

    // A packed verification step pays one fixed cost and a marginal cost
    // per row. The probability of keeping token j is the probability that
    // the entire prefix through j matches. These probabilities decrease
    // within a proposal, so a stable sort gives legal prefixes at every
    // budget, including ties. Every slot keeps its anchor; one with weak
    // proposals gets no draft, and its rows go to the others.
    static std::vector<std::size_t> choose_packed(const std::vector<common_spec_draft_rate *> & policies) {
        struct candidate {
            double probability;
            std::size_t seq;
        };
        const std::size_t n = policies.size();
        std::vector<candidate> candidates;
        std::vector<std::size_t> widths(n, 0);
        for (std::size_t seq = 0; seq < n; ++seq) {
            for (double survival : policies[seq]->survivals()) {
                candidates.push_back({survival, seq});
            }
        }
        std::stable_sort(candidates.begin(), candidates.end(), [](const candidate & a, const candidate & b) {
            return a.probability > b.probability;
        });

        std::vector<double> values(candidates.size());
        std::transform(candidates.begin(), candidates.end(), values.begin(), [](const candidate & c) { return c.probability; });
        const std::size_t best = packed_rows(n, values);
        for (std::size_t k = 0; k < best; ++k) {
            ++widths[candidates[k].seq];
        }
        return widths;
    }

    // The draft rows of a packed step of n sequences with the most expected tokens per millisecond: a prefix of values,
    // the acceptance probabilities of the rows, largest first.
    static std::size_t packed_rows(std::size_t n, const std::vector<double> & values) {
        double mass = double(n);
        double best_rate = mass / packed_step_ms(n, double(n));
        std::size_t best = 0;
        for (std::size_t k = 1; k <= values.size(); ++k) {
            mass += values[k - 1];
            // Prefer a small set of reusable graph sizes. Always consider the full batch.
            if ((n + k) % 2 && k != values.size()) {
                continue;
            }
            const double rate = mass / packed_step_ms(n, double(n + k));
            if (rate > best_rate) {
                best = k;
                best_rate = rate;
            }
        }
        return best;
    }

    // The nodes of one sequence's draft tree that pay for their rows at the learned rate: a prefix of values, the
    // acceptance probabilities of the nodes, largest first.
    std::size_t choose_nodes(const std::vector<double> & values) const {
        double gain = 0.0;
        double best_gain = 0.0;
        std::size_t best = 0;
        for (std::size_t k = 1; k <= values.size(); ++k) {
            gain += values[k - 1] - rate * (verify_ms(double(k + 1)) - verify_ms(double(k)));
            if (gain > best_gain) {
                best_gain = gain;
                best = k;
            }
        }
        return best;
    }

    void observe(std::size_t kept) {
        assert(kept <= probs.size());
        // Only the accepted prefix and the first mismatch have known labels.
        for (std::size_t j = 0; j < probs.size() && j <= kept; ++j) {
            const std::size_t b = bin(probs[j]);
            seen[b] += 1.0;
            hits[b] += j < kept ? 1.0 : 0.0;
            if (seen[b] > 1024.0) {
                seen[b] *= 0.5;
                hits[b] *= 0.5;
            }
        }
        observe_rate(probs.size(), kept);
        probs.clear();
    }

    void observe_rate(std::size_t drafted, std::size_t kept) {
        rate += 0.05 * ((1.0 + kept) / step_ms(drafted) - rate);
    }

private:
    // n more drafts, the most likely first; false without a change if there are not as many
    static bool add_drafts(const std::vector<std::vector<double>> & survival, std::size_t n, std::vector<std::size_t> & widths) {
        std::vector<std::size_t> longer = widths;
        for (; n > 0; --n) {
            std::size_t best = survival.size();
            for (std::size_t i = 0; i < survival.size(); ++i) {
                if (longer[i] < survival[i].size() && (best == survival.size() || survival[i][longer[i]] > survival[best][longer[best]])) {
                    best = i;
                }
            }
            if (best == survival.size()) {
                return false;
            }
            ++longer[best];
        }
        widths = longer;
        return true;
    }

    // n drafts less, the least likely first
    static void drop_drafts(const std::vector<std::vector<double>> & survival, std::size_t n, std::vector<std::size_t> & widths) {
        for (; n > 0; --n) {
            std::size_t worst = survival.size();
            for (std::size_t i = 0; i < survival.size(); ++i) {
                if (widths[i] > 0 && (worst == survival.size() || survival[i][widths[i] - 1] < survival[worst][widths[worst] - 1])) {
                    worst = i;
                }
            }
            if (worst == survival.size()) {
                return;
            }
            --widths[worst];
        }
    }

    static constexpr std::size_t n_bins = 14;

    static std::size_t bin(float p) {
        if (!(p > 0.0f)) { // includes NaN
            return 0;
        }
        constexpr std::array<float, n_bins - 1> edges = {
            0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f, 0.95f, 0.98f, 0.99f, 0.998f,
        };
        return std::upper_bound(edges.begin(), edges.end(), p) - edges.begin();
    }

public:
    struct packed_point {
        double rows;
        double ms;
    };

    // DFlash2 step time (ms) of a packed verification, measured with Qwen4-35B-A3B on Strix Halo for 2, 4 and 8 sequences.
    static constexpr double packed_fixed_ms   = 3.7;
    static constexpr double packed_per_seq_ms = 1.75;
    static constexpr std::array<packed_point, 12> packed_verify_ms = {{
        {4, 20.1}, {6, 23.1}, {8, 26.7}, {10, 28.8}, {12, 31.0}, {16, 35.8}, {20, 40.5}, {24, 43.9}, {32, 49.3}, {40, 55.6}, {48, 60.1}, {64, 70.7},
    }};

    // Joint packed pricing needs the fixed Strix Halo costs, a packed batch and unrestricted widths;
    // every other draft chooses its own width from the learned rate.
    static bool prices_jointly(bool radv_gfx1151, std::size_t n_seqs, const std::vector<int32_t> & widths) {
        return radv_gfx1151 && n_seqs > 1 && widths.empty();
    }

    // True once per owner: the first draft that priced its packed widths in more than one decode call.
    static bool note_split_draft(bool & warned, int chunks) {
        if (chunks <= 1 || warned) {
            return false;
        }
        warned = true;
        return true;
    }

    // linear between the measured points, the end segments extend
    static double packed_step_ms(std::size_t n_seqs, double rows) {
        std::size_t i = 1;
        while (i + 1 < packed_verify_ms.size() && rows > packed_verify_ms[i].rows) {
            ++i;
        }
        const packed_point & lo = packed_verify_ms[i - 1];
        const packed_point & hi = packed_verify_ms[i];
        const double verify = lo.ms + (rows - lo.rows) * (hi.ms - lo.ms) / (hi.rows - lo.rows);
        return packed_fixed_ms + packed_per_seq_ms * double(n_seqs) + verify;
    }

private:
    // Linear between the measured (rows, ms) points (3, 21.5), (5, 25.6), (7, 29.4); extrapolate at the ends.
    static double verify_ms(double rows) {
        return rows <= 5 ? 21.5 + (rows - 3) * ((25.6 - 21.5) / 2) : 25.6 + (rows - 5) * ((29.4 - 25.6) / 2);
    }

    static double step_ms(std::size_t width) {
        return 1.3 + 2.7 + verify_ms(width + 1); // idle + fixed draft + verify (including the anchor)
    }

    std::array<double, n_bins> seen, hits;
    double rate = 2.0 / step_ms(1);
};
