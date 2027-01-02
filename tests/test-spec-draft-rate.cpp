#include "arg.h"
#include "spec-draft-rate.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <vector>

#undef NDEBUG
#include <cassert>
#include <cmath>

static void test_stream(bool flat, const std::vector<int32_t> & widths, const std::array<std::size_t, 8> & expected) {
    common_spec_draft_rate policy(flat);
    // Seven .8 proposals each round. Outcomes are matching tokens in the full proposal, censored at the chosen width.
    constexpr std::array<std::size_t, 8> matches = {7, 7, 0, 2, 7, 7, 7, 0};
    for (std::size_t i = 0; i < matches.size(); ++i) {
        policy.probs.assign(7, 0.8f);
        const std::size_t width = policy.choose(widths);
        assert(width == expected[i]);
        policy.probs.resize(width);
        policy.observe(std::min(width, matches[i]));
        assert(policy.probs.empty());
    }
}

static void test_caps() {
    common_spec_draft_rate policy(false);
    const std::vector<int32_t> widths = {2, 4, 7};
    constexpr std::array<std::size_t, 8> expected = {0, 0, 2, 2, 4, 4, 4, 7};
    for (std::size_t cap = 0; cap < expected.size(); ++cap) {
        policy.probs.assign(cap, 0.999f);
        assert(policy.choose(widths) == expected[cap]);
        assert(policy.choose({}) == cap);
    }
    policy.probs.assign(7, 0.01f); // All gains are negative: choose the least costly legal width, not zero.
    assert(policy.choose(widths) == 2);
    assert(policy.choose({}) == 1);
    policy.probs.assign(7, std::numeric_limits<float>::quiet_NaN());
    assert(policy.choose(widths) == 2);
}

static void test_rate_learning() {
    common_spec_draft_rate policy(false);
    // These rejections change the rate without touching the probe's bins. Its second row survives with .66 * .21.
    for (int n = 0; n <= 11; ++n) {
        policy.probs = {0.8f, 0.3f};
        assert(policy.choose({}) == (n < 11 ? 1u : 2u));
        policy.probs = {0.999f};
        policy.observe(0);
    }
}

static bool parse(common_params & params, std::vector<std::string> args) {
    std::vector<char *> argv;
    for (auto & arg : args) {
        argv.push_back(arg.data());
    }
    return common_params_parse(argv.size(), argv.data(), params, LLAMA_EXAMPLE_SERVER);
}

static void test_width_args() {
    common_params p;
    assert(!parse(p, {"server", "--spec-draft-n-auto-confidence"}));
    for (const char * bad : {"0", "-1", "2,2", "4,2", "2,8", "1,", ",2", "2,,4", "2x", "2, 4",
                             "1.5", "+2", "3000000000"}) {
        assert(!parse(p, {"server", "--spec-draft-widths", bad, "--spec-draft-n-max", "7"}));
    }
    assert(parse(p, {"server", "--spec-draft-widths", "2,4,7", "--spec-draft-n-auto-confidence",
                     "--spec-draft-n-auto", "--spec-draft-n-max", "7"}));
    assert(p.speculative.draft.widths == std::vector<int32_t>({2, 4, 7}));
    assert(p.speculative.draft.n_auto_confidence);
    assert(parse(p, {"server", "--spec-draft-widths", ""}));
    assert(p.speculative.draft.widths.empty());
}

static void test_implicit_limit() {
    constexpr int32_t limit = common_params_speculative_draft::n_max_dflash;
    for (int32_t width : {limit, limit + 1}) {
        common_params p;
        assert(parse(p, {"server", "--offline", "--spec-type", "draft-dflash2", "--spec-draft-widths", std::to_string(width)}));
        auto handler = common_models_handler_init(p, LLAMA_EXAMPLE_SERVER);
        bool accepted = true;
        try {
            common_models_handler_apply(handler, p);
        } catch (const std::invalid_argument &) {
            accepted = false;
        }
        assert(accepted == (width == limit));
    }
}

static void test_packed() {
    common_spec_draft_rate a(false), b(false), c(false);
    a.probs.assign(6, 1.0f);
    b.probs.assign(7, 0.01f);
    const auto choose = common_spec_draft_rate::choose_packed;
    // weak drafts do not pay for their rows
    assert(choose({ &a, &b }) == std::vector<std::size_t>({6, 0}));
    assert(choose({ &b, &a }) == std::vector<std::size_t>({0, 6}));
    // steps have an even number of rows: a seventh sure draft takes one weak draft along
    a.probs.assign(7, 1.0f);
    assert(choose({ &a, &b }) == std::vector<std::size_t>({7, 1}));
    // A slot can run up against its remaining token budget.
    a.probs.resize(4);
    b.probs.assign(1, 1.0f);
    assert(choose({ &a, &b }) == std::vector<std::size_t>({4, 1}));
    assert(choose({ &a, &b, &c }) == std::vector<std::size_t>({4, 1, 0}));
    // A high-confidence suffix cannot bypass a low-confidence first token.
    c.probs.assign(7, 1.0f);
    c.probs.front() = 0;
    a.probs.assign(7, 1.0f);
    b.probs.assign(6, 1.0f);
    assert(choose({ &a, &b, &c }) == std::vector<std::size_t>({7, 6, 0}));
    assert(c.probs.size() == 7);
}

static void test_split_draft_warning_once() {
    using rate = common_spec_draft_rate;
    bool warned = false;
    assert(!rate::note_split_draft(warned, 0));
    assert(!rate::note_split_draft(warned, 1));
    assert(!warned);
    assert(rate::note_split_draft(warned, 2));
    for (int step = 0; step < 5; ++step) {
        assert(!rate::note_split_draft(warned, 3));
    }
}

static void test_joint_pricing_only_on_radv_gfx1151() {
    using rate = common_spec_draft_rate;
    const std::vector<int32_t> none, fixed = {2, 4};
    assert(rate::prices_jointly(true, 2, none));
    assert(rate::prices_jointly(true, 8, none));
    assert(!rate::prices_jointly(false, 2, none));
    assert(!rate::prices_jointly(false, 8, none));
    assert(!rate::prices_jointly(true, 1, none));
    assert(!rate::prices_jointly(true, 2, fixed));
}

static void test_other_devices_keep_the_learned_rate() {
    common_spec_draft_rate a(false), b(false);
    a.probs.assign(7, 0.9f);
    b.probs.assign(7, 0.9f);
    // off RADV gfx1151 each policy chooses alone from its learned rate; the fixed step costs would give 6 and 6
    assert(a.choose({}) == 7 && b.choose({}) == 7);
    assert(common_spec_draft_rate::choose_packed({ &a, &b }) == std::vector<std::size_t>({6, 6}));
}

static void test_packed_step_cost() {
    using rate = common_spec_draft_rate;
    const auto near = [](double a, double b) { return std::abs(a - b) < 1e-9; };
    // Worked example in docs/speculative.md: two sequences sharing four verification rows.
    assert(near(rate::packed_step_ms(2, 4), 27.3));
    const auto & points = rate::packed_verify_ms;
    const auto fixed = [](std::size_t n_seqs) { return rate::packed_fixed_ms + double(n_seqs) * rate::packed_per_seq_ms; };
    for (std::size_t i = 0; i < points.size(); ++i) {
        assert(near(rate::packed_step_ms(2, points[i].rows), fixed(2) + points[i].ms));
        assert(i == 0 || (points[i].rows > points[i - 1].rows && points[i].ms > points[i - 1].ms));
    }
    const double midway = (points[1].rows + points[2].rows) / 2;
    assert(near(rate::packed_step_ms(8, midway), fixed(8) + (points[1].ms + points[2].ms) / 2));
    // both ends extend their segment
    assert(rate::packed_step_ms(2, 2.0) < rate::packed_step_ms(2, 4.0));
    assert(rate::packed_step_ms(8, 72.0) > rate::packed_step_ms(8, 64.0));
}

// slots with weak proposals verify their anchor alone, and the rows go to the slots with strong ones
static void test_packed_skips_weak_drafts() {
    common_spec_draft_rate weak(false), strong(false);
    weak.probs.assign(7, 0.1f);
    strong.probs.assign(6, 0.985f); // an even number of rows with the four anchors
    const auto widths = common_spec_draft_rate::choose_packed({ &weak, &weak, &weak, &strong });
    assert(widths[0] == 0 && widths[1] == 0 && widths[2] == 0 && widths[3] >= 4);
    assert(common_spec_draft_rate::choose_packed({ &weak, &weak }) == std::vector<std::size_t>({0, 0}));
}

// rows are cheap in a wide step: eight uncertain drafts all get some
static void test_packed_widens_uncertain_drafts() {
    std::vector<common_spec_draft_rate> policies(8, common_spec_draft_rate(false));
    std::vector<common_spec_draft_rate *> refs;
    for (auto & policy : policies) {
        policy.probs.assign(7, 0.85f);
        refs.push_back(&policy);
    }
    std::size_t rows = refs.size();
    for (std::size_t width : common_spec_draft_rate::choose_packed(refs)) {
        rows += width;
    }
    assert(rows >= 24);
}

static std::vector<std::size_t> round_widths(std::vector<common_spec_draft_rate> & policies, std::vector<std::size_t> widths) {
    std::vector<common_spec_draft_rate *> refs;
    for (auto & policy : policies) {
        refs.push_back(&policy);
    }
    common_spec_draft_rate::round_packed(refs, widths);
    return widths;
}

// a packed step takes its rows, the anchors included, in multiples of four
static void test_round_packed() {
    using widths = std::vector<std::size_t>;
    std::vector<common_spec_draft_rate> policies(4, common_spec_draft_rate(false));
    for (auto & policy : policies) {
        policy.probs.assign(7, 0.85f);
    }
    policies[1].probs.assign(7, 0.995f);
    policies[2].probs.assign(7, 0.3f);
    assert(round_widths(policies, { 3, 3, 3, 3 }) == widths({ 3, 3, 3, 3 }));
    // one row over: without the least likely draft
    assert(round_widths(policies, { 3, 4, 3, 3 }) == widths({ 3, 4, 2, 3 }));
    // two or three rows over: with the most likely further drafts
    assert(round_widths(policies, { 3, 4, 3, 4 }) == widths({ 3, 6, 3, 4 }));
    assert(round_widths(policies, { 3, 5, 3, 4 }) == widths({ 3, 6, 3, 4 }));
    assert(round_widths(policies, { 7, 7, 6, 7 }) == widths({ 7, 7, 7, 7 }));
    assert(round_widths(policies, { 0, 0, 0, 0 }) == widths({ 0, 0, 0, 0 }));
    // no further drafts: without the three least likely ones
    policies[3].probs.resize(6);
    assert(round_widths(policies, { 7, 7, 7, 6 }) == widths({ 7, 7, 4, 6 }));
    // the probabilities stay, the caller cuts them to the widths
    assert(policies[2].probs.size() == 7);
    policies.pop_back();
    assert(round_widths(policies, { 3, 3, 4 }) == widths({ 3, 3, 4 }));
}

// a tree keeps the nodes that pay for their rows, and more of them once the learned rate is lower
static void test_choose_nodes() {
    common_spec_draft_rate policy(false);
    const std::vector<double> values = { 0.9, 0.5, 0.2, 0.17, 0.1 };
    assert(policy.choose_nodes(values) == 3);
    assert(policy.choose_nodes({}) == 0);
    assert(policy.choose_nodes({ 0.05, 0.05 }) == 0);
    assert(policy.choose_nodes(std::vector<double>(63, 1.0)) == 63);
    for (int i = 0; i < 100; ++i) {
        policy.observe_rate(1, 0);
    }
    assert(policy.choose_nodes(values) == values.size());
}

// the trees of a packed step share one row budget
static void test_packed_rows() {
    assert(common_spec_draft_rate::packed_rows(2, {}) == 0);
    assert(common_spec_draft_rate::packed_rows(2, std::vector<double>(4, 0.01)) == 0);
    assert(common_spec_draft_rate::packed_rows(2, std::vector<double>(6, 1.0)) == 6);
}

static void observe_steps(common_spec_draft_limit & limit, int32_t n_steps, int32_t n_accepted) {
    for (int32_t i = 0; i < n_steps; ++i) {
        limit.observe(n_accepted);
    }
}

// drafts past the trained block only for a request that drafts alone, some steps long after a whole accepted block
static void test_draft_limit() {
    const int32_t n_steps = common_spec_draft_limit::N_LONG_STEPS;
    common_spec_draft_limit limit{ /*n_trained =*/ 7, /*n_long =*/ 11 };
    observe_steps(limit, n_steps, 6);
    assert(limit.n_max(true) == 7);
    limit.observe(7);
    assert(limit.n_max(true) == 11 && limit.n_max(false) == 7);
    observe_steps(limit, n_steps - 1, 6);
    assert(limit.n_max(true) == 11);
    limit.observe(6);
    assert(limit.n_max(true) == 7);
    limit.observe(11);
    assert(limit.n_max(true) == 11);
    limit.reset();
    assert(limit.n_max(true) == 7);

    common_spec_draft_limit trained_only{ /*n_trained =*/ 5, /*n_long =*/ 0 };
    trained_only.observe(5);
    assert(trained_only.n_max(true) == 5);
}

int main() {
    test_draft_limit();
    test_packed();
    test_choose_nodes();
    test_packed_rows();
    test_packed_step_cost();
    test_packed_skips_weak_drafts();
    test_packed_widens_uncertain_drafts();
    test_round_packed();
    test_split_draft_warning_once();
    test_joint_pricing_only_on_radv_gfx1151();
    test_other_devices_keep_the_learned_rate();
    test_stream(false, {2, 4, 7}, {4, 4, 7, 7, 4, 7, 7, 7});
    test_stream(true,  {2, 4, 7}, {2, 2, 2, 2, 4, 4, 4, 4});
    test_stream(false, {},        {4, 5, 6, 6, 5, 6, 7, 7});
    test_stream(true,  {},        {2, 2, 3, 3, 3, 3, 4, 4});
    test_caps();
    test_rate_learning();
    test_width_args();
    test_implicit_limit();
}
