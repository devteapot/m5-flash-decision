#pragma once
// pod-throughput A/B packet (2026-12-28, WT pod-throughput-ab @ f3ee549):
// pure host logic for the reviewer-§8 same-binary interleaved ABAB plan and
// the compare gate. Header-only so the train binary, the compare tool, and
// the CPU test suite all share one definition.
//
// Method (reviewer-throughput review-verdict.md §8, PRE-REGISTERED, not yet
// authorized): ONE GPU, ONE process, ONE build; both arms via runtime flags
// in the same binary (arm A = all flags 0 = incumbent path, arm B = all
// three v1 flags 1). Blocks alternate A/B/A/B...; each arm-block re-seeds
// the data RNG to the fixed seed (101, lead jobs) so both arms draw the
// identical row sequence; per arm-block: `warmup` steps discarded from
// timing, then `measured` steps timed; >= 3 blocks per arm; per-block
// medians reported. Bit-counter gate per block pair: SHA256 of (a) all
// params after the block, (b) d_grads_ after one backward, (c) per-step
// loss_sum/predicted — A vs B must be bit-identical (0 finite diffs).

#include <algorithm>
#include <cstdint>
#include <vector>

namespace ab_plan {

struct Config {
    int blocks_per_arm = 3;  // >= 3 per reviewer §8
    int warmup = 20;         // discarded from timing per arm-block
    int measured = 50;       // timed steps per arm-block
    uint64_t rng_seed = 101; // re-seeded at every arm-block start
};

struct StepRef {
    int block;        // 0 .. 2*blocks_per_arm-1 (A/B alternating, A first)
    int arm;          // 0 = A (flags 0), 1 = B (flags 1)
    int step_in_block; // 0 .. warmup+measured-1
    bool measured;    // false during warmup (timing discarded)
};

// Arm of a block: even blocks are A, odd are B (ABAB..., A first).
inline int block_arm(int block) { return block % 2; }

inline int total_blocks(const Config& c) { return 2 * c.blocks_per_arm; }
inline int steps_per_block(const Config& c) { return c.warmup + c.measured; }

inline std::vector<StepRef> plan(const Config& c) {
    std::vector<StepRef> out;
    out.reserve((size_t)total_blocks(c) * steps_per_block(c));
    for (int b = 0; b < total_blocks(c); b++)
        for (int s = 0; s < steps_per_block(c); s++)
            out.push_back(StepRef{b, block_arm(b), s, s >= c.warmup});
    return out;
}

inline double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// Gate constants (reviewer §8): success = B median <= A median * 0.75 with
// bit-identity holding; any finite bit diff -> ISSUES, do not merge.
inline constexpr double kSpeedupThreshold = 0.75;

}  // namespace ab_plan
