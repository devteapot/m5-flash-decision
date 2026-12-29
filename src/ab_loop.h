#pragma once
// pod-throughput A/B packet (2026-12-28, WT pod-throughput-ab): the
// reviewer-§8 same-binary interleaved ABAB block loop, shared header-only
// between the GPU train binary (src/train.cpp) and the host test suite
// (tools/ab_packet_cpu_test.cpp) so the host proof exercises the EXACT loop
// code that runs on device — same order of arm-flag toggles, trainer-state
// snapshot/restore, RNG resets, dumps, and log lines — not a mirror.
//
// Method (reviewer-throughput review-verdict.md §8, PRE-REGISTERED): ONE
// GPU, ONE process, ONE build; arm A = all v1 flags 0 (incumbent path in the
// same binary), arm B = all three flags 1. Blocks alternate A/B/A/B...;
// per arm-block the data RNG re-seeds to the fixed stream so both arms draw
// the identical row sequence; warmup steps are discarded from timing, then
// measured steps are timed; >= 3 blocks per arm; per-block medians.
//
// Matched-control state discipline (fix for the defect proven in
// tools/ab_packet_cpu_test.cpp against commit 1bd6782): every arm-A block
// SNAPSHOTS the full trainer state that influences train/step outputs
// (params, Muon momentum / AdamW first moment, AdamW second moment, the
// AdamW step counter) and the paired arm-B block RESTORES it, so both blocks
// of a pair start from bit-identical trainer state. Without this, the §8 bit
// gate (params/grads/loss_sum bit-identity per block pair) compares blocks
// that start from different states and can never PASS, even with
// bit-identical arm kernel paths; real kernel diffs would also be
// indistinguishable from the artifact drift.
//
// Driver concept (production adapter: AbLoopDriver in src/train.cpp; host
// proof: MockAbDriver in tools/ab_packet_cpu_test.cpp). Required methods:
//   void set_arm(int arm);                 // toggle the runtime arm flags
//   void snapshot_state();                 // arm-A block start: save full trainer state
//   void restore_state();                  // arm-B block start: restore pair-start state
//   void reset_rng();                      // re-seed the data RNG to the fixed stream
//   void load_batch();                     // draw row indices + load rows into batch buffers
//   long long expected_predicted() const; // driver-side predicted-count expectation
//   void zero_grad();                      // (production also re-pins muon_lr here)
//   ab_loop::StepOutcome train_batch();    // forward+backward on the loaded batch
//   bool allow_zero_predicted() const;
//   void optimizer_step();                 // step(lr); called only when predicted > 0
//   bool has_late_error() const;           // true if optimizer_step detected an
//                                          // invariant violation (checked after the
//                                          // call; routes through AB_ABORT protocol)
//   double now_ms() const;                 // monotonic clock, milliseconds
//   double elapsed_sec() const;            // run timer, seconds (time-budget cap)
//   void dump_grads(int blk, int arm);     // AB_DUMP ... grads line
//   void dump_params(int blk, int arm);    // AB_DUMP ... params line
//   void log_block(int blk, int arm, const ab_plan::Config& cfg);
//   void log_step(int blk, int arm, int s, bool measured,
//                 const StepOutcome& r, double ms);
//   void log_block_end(int blk, int arm, double median_ms, int n);
//   void log_abort(int blk, const char* reason);
//   void log_pred_mismatch(long long model_predicted, long long driver_expected);
//   void log_done(int total_blocks);
//
// Returns the process exit code: 0 = all blocks done, 1 = predicted-count
// mismatch (fail closed), 3 = time budget exceeded (AB_ABORT).

#include <vector>

#include "ab_plan.h"

namespace ab_loop {

// Gate-relevant outcome of one training step (mirrors LmBatchResult fields).
// driver_error: when true, the driver detected a fail-closed condition
// (e.g. per-microbatch predicted-count mismatch in AB mode 3) and the loop
// must abort through the shared return-code path (return 1) rather than the
// driver calling std::exit() directly, which would bypass AB_ABORT logging
// and cleanup. Default false preserves aggregate-initialization compatibility
// for existing mock drivers.
struct StepOutcome {
    double loss_sum;
    long long predicted;
    bool driver_error = false;
};

template <typename Driver>
int run(Driver& d, const ab_plan::Config& cfg, double time_budget_sec) {
    for (int blk = 0; blk < ab_plan::total_blocks(cfg); blk++) {
        if (d.elapsed_sec() >= time_budget_sec) {
            d.log_abort(blk, "time_budget_exceeded");
            return 3;
        }
        const int arm = ab_plan::block_arm(blk);
        d.set_arm(arm);
        // Matched-control pair discipline: arm-A blocks snapshot the full
        // trainer state; the paired arm-B block restores it (see header).
        if (arm == 0)
            d.snapshot_state();
        else
            d.restore_state();
        d.reset_rng();  // identical row sequence per arm-block
        d.log_block(blk, arm, cfg);
        std::vector<double> measured_ms;
        for (int s = 0; s < ab_plan::steps_per_block(cfg); s++) {
            const bool measured = s >= cfg.warmup;
            const double t0 = d.now_ms();
            d.load_batch();
            const long long expected = d.expected_predicted();
            d.zero_grad();
            const StepOutcome r = d.train_batch();
            if (r.driver_error) {
                // Driver-detected fail-closed condition (e.g. AB mode 3
                // per-microbatch predicted-count mismatch). Abort through
                // the shared return-code path with AB_ABORT logging so
                // cleanup and comparator collection semantics are preserved
                // (lead review efe1c3b finding 1).
                d.log_pred_mismatch(r.predicted, expected);
                d.log_abort(blk, "driver_error");
                return 1;
            }
            if (d.allow_zero_predicted() && r.predicted != expected) {
                // Lead review 5773498: route through AB_ABORT protocol (same
                // class as driver_error — a stdout consumer watching for
                // terminal markers must see AB_ABORT, not just a stderr line).
                d.log_pred_mismatch(r.predicted, expected);
                d.log_abort(blk, "predicted_mismatch");
                return 1;
            }
            if (r.predicted > 0) {
                d.optimizer_step();
                // Lead review efe1c3b finding 1: route late driver-invariant
                // failures (e.g. optimizer_step called with zero window
                // predicted total) through the same AB_ABORT protocol instead
                // of a direct std::exit that truncates logs.
                if (d.has_late_error()) {
                    d.log_abort(blk, "optimizer_invariant");
                    return 1;
                }
            }
            const double t1 = d.now_ms();
            const double ms = t1 - t0;
            // d_grads_ after ONE backward (first measured step), dumped after
            // t1 so the copy + hash stay outside the step-timing window.
            if (r.predicted > 0 && measured && s == cfg.warmup) d.dump_grads(blk, arm);
            d.log_step(blk, arm, s, measured, r, ms);
            if (measured) measured_ms.push_back(ms);
        }
        d.dump_params(blk, arm);
        d.log_block_end(blk, arm, ab_plan::median(measured_ms),
                        (int)measured_ms.size());
    }
    d.log_done(ab_plan::total_blocks(cfg));
    return 0;
}

}  // namespace ab_loop
