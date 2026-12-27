// lm_zero_predicted_cpu_test.cpp — hermetic host proof suite for the opt-in
// valid zero-predicted LM row handling (pod-nl1-fullcorpus-fix, lead assignment
// private/lead-nl1-fullcorpus-fix-v1/ASSIGNMENT.md, required fix 1). Host-only:
// no CUDA compiler, GPU, provider, pool, OD data, or PMC pack is used.
//
// Pins the exact semantics of lm_data::build_lm_positions' explicit opt-in
// `allow_zero_predicted` parameter (default false):
//   [Z1] default-off (allow=false) is byte-identical to the incumbent
//        fail-closed behavior: a mixed batch yields the exact incumbent
//        position list, a len=1 row contributes zero positions, and an
//        all-len<2 batch THROWS ("zero predicted positions").
//   [Z2] opt-in (allow=true): an all-len<2 batch (incl. B=1 len=1) is VALID
//        and returns an EMPTY list; a mixed batch yields a position list
//        byte-identical to the default-off call (len=1 rows still
//        contribute zero).
//   [Z3] every malformed input still fails closed with allow=true (len 0 /
//        negative / > T, token >= vocab in the valid region AND in the
//        padding region, non-PAD token in a len=1 row's padding region, PAD
//        label at a predicted position, UNK label at a predicted position,
//        B < 1, T < 1) — the opt-in widens ONLY the zero-predicted check.
//   [Z4] position order/count invariants: ascending (b, t) flat order and
//        out.size() == sum of lm_head::row_predicted_count(lens[b]).
//   [Z5] source compatibility: calling build_lm_positions WITHOUT the extra
//        argument behaves exactly as allow=false (default parameter pin).
//
// Build: g++ -std=c++17 -O1 -Wall -Wextra -Werror -I.
//          tools/lm_zero_predicted_cpu_test.cpp -o /tmp/lm_zero_predicted_cpu_test
// Run:   /tmp/lm_zero_predicted_cpu_test

#include "src/lm_data.h"
#include "src/lm_head.h"

#include <cstdint>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

static int checks = 0;

static void check(bool condition, const std::string& message) {
    checks++;
    if (!condition) {
        std::cerr << "CHECK FAILED: " << message << "\n";
        std::exit(1);
    }
}

static bool throws(std::function<void()> fn) {
    try {
        fn();
        return false;
    } catch (const std::exception&) {
        return true;
    }
}

namespace {

constexpr int V = 8;
constexpr int PAD = 0;
constexpr int UNK = 1;
constexpr int T = 4;

std::vector<int32_t> positions_of(const std::vector<uint16_t>& tokens,
                                   const std::vector<int32_t>& lens, int B,
                                   bool allow) {
    std::vector<int32_t> out;
    lm_data::build_lm_positions(tokens.data(), lens.data(), B, T, V, PAD, UNK,
                                out, allow);
    return out;
}

void test_z1_default_off_unchanged() {
    // Mixed batch: len=1 row contributes zero positions; exact incumbent list.
    {
        std::vector<uint16_t> tokens = {2, 0, 0, 0, 3, 4, 5, 6};
        std::vector<int32_t> lens = {1, 4};
        const std::vector<int32_t> out = positions_of(tokens, lens, 2, false);
        check(out == std::vector<int32_t>({4, 5, 6}),
              "Z1: mixed batch default-off position list == {4,5,6}");
    }
    // All-len<2 batch fails closed (incumbent behavior).
    {
        std::vector<uint16_t> tokens = {2, 0, 0, 0, 3, 0, 0, 0};
        std::vector<int32_t> lens = {1, 1};
        check(throws([&] { positions_of(tokens, lens, 2, false); }),
              "Z1: all-len1 batch default-off throws (fail closed)");
    }
    // B=1 len=1 row fails closed (incumbent behavior).
    {
        std::vector<uint16_t> tokens = {2, 0, 0, 0};
        std::vector<int32_t> lens = {1};
        check(throws([&] { positions_of(tokens, lens, 1, false); }),
              "Z1: B=1 len=1 row default-off throws (fail closed)");
    }
}

void test_z2_opt_in_accepts_valid_zero_predicted() {
    // All-len1 batch is valid and returns an empty list.
    {
        std::vector<uint16_t> tokens = {2, 0, 0, 0, 3, 0, 0, 0};
        std::vector<int32_t> lens = {1, 1};
        const std::vector<int32_t> out = positions_of(tokens, lens, 2, true);
        check(out.empty(), "Z2: all-len1 batch opt-in returns empty list");
    }
    // B=1 len=1 row is valid and returns an empty list.
    {
        std::vector<uint16_t> tokens = {2, 0, 0, 0};
        std::vector<int32_t> lens = {1};
        const std::vector<int32_t> out = positions_of(tokens, lens, 1, true);
        check(out.empty(), "Z2: B=1 len=1 row opt-in returns empty list");
    }
    // Mixed batch: opt-in list is byte-identical to the default-off list.
    {
        std::vector<uint16_t> tokens = {2, 0, 0, 0, 3, 4, 5, 6};
        std::vector<int32_t> lens = {1, 4};
        const std::vector<int32_t> off = positions_of(tokens, lens, 2, false);
        const std::vector<int32_t> on = positions_of(tokens, lens, 2, true);
        check(on == off, "Z2: mixed batch opt-in list == default-off list");
        check(on == std::vector<int32_t>({4, 5, 6}),
              "Z2: mixed batch opt-in list == {4,5,6}");
    }
    // All-len<2 with len==T truncation shape (T=1 edge): every row len 1.
    {
        std::vector<uint16_t> tokens = {2, 3};
        std::vector<int32_t> lens = {1, 1};
        std::vector<int32_t> out;
        lm_data::build_lm_positions(tokens.data(), lens.data(), 2, 1, V, PAD,
                                    UNK, out, true);
        check(out.empty(), "Z2: T=1 all-len1 batch opt-in returns empty list");
        check(throws([&] {
                  std::vector<int32_t> o2;
                  lm_data::build_lm_positions(tokens.data(), lens.data(), 2, 1,
                                              V, PAD, UNK, o2, false);
              }),
              "Z2: T=1 all-len1 batch default-off throws");
    }
}

void test_z3_malformed_still_fail_closed_under_opt_in() {
    const bool allow = true;
    // len = 0
    {
        std::vector<uint16_t> tokens = {2, 0, 0, 0};
        std::vector<int32_t> lens = {0};
        check(throws([&] { positions_of(tokens, lens, 1, allow); }),
              "Z3: len=0 throws under opt-in");
    }
    // len < 0
    {
        std::vector<uint16_t> tokens = {2, 0, 0, 0};
        std::vector<int32_t> lens = {-1};
        check(throws([&] { positions_of(tokens, lens, 1, allow); }),
              "Z3: len=-1 throws under opt-in");
    }
    // len > T
    {
        std::vector<uint16_t> tokens = {2, 3, 4, 5};
        std::vector<int32_t> lens = {5};
        check(throws([&] { positions_of(tokens, lens, 1, allow); }),
              "Z3: len>T throws under opt-in");
    }
    // token >= vocab in the valid region
    {
        std::vector<uint16_t> tokens = {2, 8, 0, 0};
        std::vector<int32_t> lens = {2};
        check(throws([&] { positions_of(tokens, lens, 1, allow); }),
              "Z3: token>=vocab in valid region throws under opt-in");
    }
    // token >= vocab in the padding region (full-batch range check)
    {
        std::vector<uint16_t> tokens = {2, 0, 0, 9};
        std::vector<int32_t> lens = {1};
        check(throws([&] { positions_of(tokens, lens, 1, allow); }),
              "Z3: token>=vocab in padding region throws under opt-in");
    }
    // non-PAD token in a len=1 row's padding region (len=1 rows are still
    // fully validated under the opt-in)
    {
        std::vector<uint16_t> tokens = {2, 4, 0, 0, 3, 5, 0, 0};
        std::vector<int32_t> lens = {1, 2};
        check(throws([&] { positions_of(tokens, lens, 2, allow); }),
              "Z3: non-PAD in len=1 row padding throws under opt-in");
    }
    // PAD label at a predicted position
    {
        std::vector<uint16_t> tokens = {2, 0, 0, 0};
        std::vector<int32_t> lens = {2};
        check(throws([&] { positions_of(tokens, lens, 1, allow); }),
              "Z3: PAD label at predicted position throws under opt-in");
    }
    // UNK label at a predicted position
    {
        std::vector<uint16_t> tokens = {2, 1, 0, 0};
        std::vector<int32_t> lens = {2};
        check(throws([&] { positions_of(tokens, lens, 1, allow); }),
              "Z3: UNK label at predicted position throws under opt-in");
    }
    // B < 1 and T < 1
    {
        std::vector<uint16_t> tokens = {2, 0, 0, 0};
        std::vector<int32_t> lens = {1};
        check(throws([&] {
                  std::vector<int32_t> out;
                  lm_data::build_lm_positions(tokens.data(), lens.data(), 0, T,
                                              V, PAD, UNK, out, allow);
              }),
              "Z3: B=0 throws under opt-in");
        check(throws([&] {
                  std::vector<int32_t> out;
                  lm_data::build_lm_positions(tokens.data(), lens.data(), 1, 0,
                                              V, PAD, UNK, out, allow);
              }),
              "Z3: T=0 throws under opt-in");
    }
}

void test_z4_order_and_count_invariants() {
    // Ascending (b, t) flat order + count == sum(row_predicted_count).
    {
        std::vector<uint16_t> tokens = {2, 0, 0, 0, 3, 4, 5, 6, 7, 2, 0, 0};
        std::vector<int32_t> lens = {1, 4, 2};
        const std::vector<int32_t> out = positions_of(tokens, lens, 3, true);
        check(out == std::vector<int32_t>({4, 5, 6, 8}),
              "Z4: ascending (b,t) flat order across rows");
        long long expected = 0;
        for (int b = 0; b < 3; b++) expected += lm_head::row_predicted_count(lens[b]);
        check((long long)out.size() == expected,
              "Z4: out.size() == sum(row_predicted_count(lens[b]))");
    }
    // Same invariant under default-off for a mixed batch.
    {
        std::vector<uint16_t> tokens = {2, 0, 0, 0, 3, 4, 5, 6, 7, 2, 0, 0};
        std::vector<int32_t> lens = {1, 4, 2};
        const std::vector<int32_t> out = positions_of(tokens, lens, 3, false);
        long long expected = 0;
        for (int b = 0; b < 3; b++) expected += lm_head::row_predicted_count(lens[b]);
        check((long long)out.size() == expected,
              "Z4: default-off count invariant holds");
    }
}

void test_z5_default_parameter_pin() {
    // Calling WITHOUT the extra argument behaves exactly as allow=false.
    {
        std::vector<uint16_t> tokens = {2, 0, 0, 0, 3, 0, 0, 0};
        std::vector<int32_t> lens = {1, 1};
        check(throws([&] {
                  std::vector<int32_t> out;
                  lm_data::build_lm_positions(tokens.data(), lens.data(), 2, T,
                                              V, PAD, UNK, out);
              }),
              "Z5: omitted argument == allow=false (all-len1 throws)");
    }
    {
        std::vector<uint16_t> tokens = {2, 0, 0, 0, 3, 4, 5, 6};
        std::vector<int32_t> lens = {1, 4};
        std::vector<int32_t> out;
        lm_data::build_lm_positions(tokens.data(), lens.data(), 2, T, V, PAD,
                                    UNK, out);
        check(out == std::vector<int32_t>({4, 5, 6}),
              "Z5: omitted argument == allow=false (mixed list unchanged)");
    }
}

}  // namespace

int main() {
    test_z1_default_off_unchanged();
    std::cout << "z1_default_off=PASS\n";
    test_z2_opt_in_accepts_valid_zero_predicted();
    std::cout << "z2_opt_in=PASS\n";
    test_z3_malformed_still_fail_closed_under_opt_in();
    std::cout << "z3_malformed_negatives=PASS\n";
    test_z4_order_and_count_invariants();
    std::cout << "z4_invariants=PASS\n";
    test_z5_default_parameter_pin();
    std::cout << "z5_default_param=PASS\n";

    std::cout << "LM_ZERO_PREDICTED_CPU_TEST_OK checks=" << checks << "\n";
    return 0;
}
