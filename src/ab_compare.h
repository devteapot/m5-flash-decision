#pragma once
// pod-throughput A/B packet (2026-12-28, WT pod-throughput-ab): parser + gate
// evaluator for the same-binary ABAB run log (reviewer §8), hardened per lead
// 2026-12-28 16:00:52Z (M1/M2) to fail closed on any structural anomaly.
// Header-only; shared by tools/ab_compare.cpp and tools/ab_packet_cpu_test.cpp.
//
// Log format emitted by train.cpp --ab-mode 1 (one process, both arms):
//   AB_BLOCK <block> <arm> rng_seed=<u64> warmup=<int> measured=<int>
//   AB_STEP <block> <arm> <step> <measured:0|1> loss_sum=<%.17g> predicted=<i64> ms=<%.3f>
//   AB_DUMP <block> <arm> params <hex64>
//   AB_DUMP <block> <arm> grads <hex64>
//   AB_BLOCK_END <block> <arm> median_ms=<%.3f> n=<int>
//   AB_DONE blocks=<int> arms=2 note="..."
// Arm 0 = A (all v1 flags 0, incumbent), arm 1 = B (all flags 1).
// Blocks alternate A,B,A,B,... (block_arm). Gate per block pair (2i, 2i+1):
//   params SHA equal, grads SHA equal, every step's loss_sum bits + predicted
//   equal, rng_seed equal to config seed; timing: per-arm median of measured
//   step ms across blocks, success = B_median <= A_median * 0.75.
//
// M1 (lead 16:00:52Z) fail-closed structural checks — any anomaly makes the
// gate ISSUES, never a silent PASS:
//   - duplicate AB_BLOCK / AB_STEP / AB_DUMP / AB_BLOCK_END / AB_DONE lines
//   - arm parity: every AB_* line's arm must equal block % 2
//   - unknown / out-of-range block indices on any AB_* line
//   - exactly one AB_DONE naming the full block count (incomplete-run guard)
//   - per block: exactly warmup+measured AB_STEP lines covering step indices
//     0..n-1, exactly one AB_BLOCK_END with n == measured, params+grads dumps
//   - measured flag on every AB_STEP must equal (step >= warmup) so timing
//     medians cannot be gamed by mislabeling
// M2: blocks_per_arm < 3 (reviewer §8 requires >= 3) fails the gate, and the
//     compare tool rejects it at argv validation; train.cpp --ab-mode 1 also
//     rejects --ab-blocks < 3.
// Unparseable lines remain hard parse errors (tool exit 2).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "ab_plan.h"

namespace ab_compare {

struct StepRec {
    int block, arm, step;
    bool measured;
    double loss_sum;
    int64_t predicted;
    double ms;
};
struct DumpRec {
    int block, arm;
    std::string kind;  // "params" | "grads"
    std::string hex;
};
struct BlockRec {
    int block, arm;
    uint64_t rng_seed = 0;
    int warmup = -1, measured = -1;
    bool has_end = false;
    double median_ms = 0.0;
    int n = 0;
    bool has_params = false, has_grads = false;
    std::string params_hex, grads_hex;
};
struct Log {
    std::vector<StepRec> steps;
    std::vector<BlockRec> blocks;
    std::vector<std::string> structural_errors;  // M1: collected, gate fails on any
    int done_count = 0;
    int done_blocks = -1;
};

inline bool parse(const std::string& text, Log& out, std::string& err) {
    size_t pos = 0;
    int lineno = 0;
    auto structural = [&](const std::string& msg) {
        out.structural_errors.push_back("line " + std::to_string(lineno) + ": " + msg);
    };
    while (pos < text.size()) {
        const size_t eol = text.find('\n', pos);
        const std::string line = text.substr(pos, eol == std::string::npos
                                                    ? std::string::npos
                                                    : eol - pos);
        pos = (eol == std::string::npos) ? text.size() : eol + 1;
        lineno++;
        if (line.empty()) continue;
        if (line.rfind("AB_BLOCK ", 0) == 0) {
            BlockRec b;
            unsigned long long seed = 0;
            if (std::sscanf(line.c_str(), "AB_BLOCK %d %d rng_seed=%llu warmup=%d measured=%d",
                            &b.block, &b.arm, &seed, &b.warmup, &b.measured) != 5) {
                err = "line " + std::to_string(lineno) + ": bad AB_BLOCK";
                return false;
            }
            b.rng_seed = seed;
            if (b.block < 0) structural("AB_BLOCK negative block index");
            if (b.arm != ab_plan::block_arm(b.block))
                structural("AB_BLOCK arm parity (block " + std::to_string(b.block) +
                           " arm " + std::to_string(b.arm) + ")");
            for (const auto& x : out.blocks)
                if (x.block == b.block && x.arm == b.arm)
                    structural("duplicate AB_BLOCK " + std::to_string(b.block));
            out.blocks.push_back(b);
        } else if (line.rfind("AB_STEP ", 0) == 0) {
            StepRec s;
            int meas = 0;
            char lossbuf[64], msbuf[64];
            long long pred = 0;
            if (std::sscanf(line.c_str(),
                            "AB_STEP %d %d %d %d loss_sum=%63s predicted=%lld ms=%63s",
                            &s.block, &s.arm, &s.step, &meas, lossbuf, &pred, msbuf) != 7) {
                err = "line " + std::to_string(lineno) + ": bad AB_STEP";
                return false;
            }
            s.measured = meas != 0;
            s.loss_sum = std::strtod(lossbuf, nullptr);
            s.predicted = pred;
            s.ms = std::strtod(msbuf, nullptr);
            if (s.block < 0 || s.step < 0) structural("AB_STEP negative index");
            if (s.arm != ab_plan::block_arm(s.block))
                structural("AB_STEP arm parity (block " + std::to_string(s.block) + ")");
            for (const auto& x : out.steps)
                if (x.block == s.block && x.arm == s.arm && x.step == s.step)
                    structural("duplicate AB_STEP block " + std::to_string(s.block) +
                               " step " + std::to_string(s.step));
            out.steps.push_back(s);
        } else if (line.rfind("AB_DUMP ", 0) == 0) {
            int block = 0, arm = 0;
            char kind[32], hex[128];
            if (std::sscanf(line.c_str(), "AB_DUMP %d %d %31s %127s", &block, &arm, kind,
                            hex) != 4) {
                err = "line " + std::to_string(lineno) + ": bad AB_DUMP";
                return false;
            }
            if (arm != ab_plan::block_arm(block))
                structural("AB_DUMP arm parity (block " + std::to_string(block) + ")");
            bool found = false;
            for (auto& b : out.blocks) {
                if (b.block == block && b.arm == arm) {
                    found = true;
                    if (std::strcmp(kind, "params") == 0) {
                        if (b.has_params)
                            structural("duplicate AB_DUMP params block " +
                                       std::to_string(block));
                        b.has_params = true;
                        b.params_hex = hex;
                    } else if (std::strcmp(kind, "grads") == 0) {
                        if (b.has_grads)
                            structural("duplicate AB_DUMP grads block " +
                                       std::to_string(block));
                        b.has_grads = true;
                        b.grads_hex = hex;
                    } else {
                        structural("AB_DUMP unknown kind");
                    }
                }
            }
            if (!found) structural("AB_DUMP for unknown block " + std::to_string(block));
        } else if (line.rfind("AB_BLOCK_END ", 0) == 0) {
            int block = 0, arm = 0, n = 0;
            double med = 0.0;
            if (std::sscanf(line.c_str(), "AB_BLOCK_END %d %d median_ms=%lf n=%d", &block,
                            &arm, &med, &n) != 4) {
                err = "line " + std::to_string(lineno) + ": bad AB_BLOCK_END";
                return false;
            }
            if (arm != ab_plan::block_arm(block))
                structural("AB_BLOCK_END arm parity (block " + std::to_string(block) + ")");
            bool found = false;
            for (auto& b : out.blocks) {
                if (b.block == block && b.arm == arm) {
                    found = true;
                    if (b.has_end)
                        structural("duplicate AB_BLOCK_END block " + std::to_string(block));
                    b.has_end = true;
                    b.median_ms = med;
                    b.n = n;
                }
            }
            if (!found)
                structural("AB_BLOCK_END for unknown block " + std::to_string(block));
        } else if (line.rfind("AB_DONE ", 0) == 0) {
            int blocks = -1;
            if (std::sscanf(line.c_str(), "AB_DONE blocks=%d", &blocks) != 1) {
                err = "line " + std::to_string(lineno) + ": bad AB_DONE";
                return false;
            }
            out.done_count++;
            out.done_blocks = blocks;
        }
        // non-AB lines (normal training output) are ignored
    }
    return true;
}

struct Verdict {
    bool bit_ok = true;
    bool speed_ok = false;
    double a_median = 0.0, b_median = 0.0;
    std::vector<std::string> failures;
    std::vector<std::string> notes;
};

inline uint64_t double_bits(double d) {
    uint64_t u;
    std::memcpy(&u, &d, 8);
    return u;
}

inline Verdict evaluate(const Log& log, const ab_plan::Config& cfg) {
    Verdict v;
    auto fail = [&](const std::string& msg) {
        v.bit_ok = false;
        v.failures.push_back(msg);
    };
    // M2: reviewer §8 requires >= 3 blocks per arm; fail closed otherwise.
    if (cfg.blocks_per_arm < 3)
        fail("blocks_per_arm < 3 (reviewer §8 requires >= 3)");
    // M1: every structural anomaly collected by the parser fails the gate.
    for (const auto& e : log.structural_errors) fail(e);
    const int total = ab_plan::total_blocks(cfg);
    const int per_block = ab_plan::steps_per_block(cfg);
    // M1: exactly one AB_DONE naming the full block count (incomplete-run guard).
    if (log.done_count != 1)
        fail("AB_DONE count != 1 (incomplete or duplicated run)");
    else if (log.done_blocks != total)
        fail("AB_DONE blocks=" + std::to_string(log.done_blocks) + " != expected " +
             std::to_string(total));
    // M1: no out-of-range block indices anywhere.
    for (const auto& b : log.blocks)
        if (b.block < 0 || b.block >= total)
            fail("AB_BLOCK index " + std::to_string(b.block) + " out of range");
    for (const auto& s : log.steps)
        if (s.block < 0 || s.block >= total)
            fail("AB_STEP block " + std::to_string(s.block) + " out of range");
    // index blocks by (block, arm)
    auto find_block = [&](int block, int arm) -> const BlockRec* {
        for (const auto& b : log.blocks)
            if (b.block == block && b.arm == arm) return &b;
        return nullptr;
    };
    for (int b = 0; b < total; b++) {
        const int arm = ab_plan::block_arm(b);
        const BlockRec* rec = find_block(b, arm);
        if (!rec) {
            fail("missing AB_BLOCK for block " + std::to_string(b));
            continue;
        }
        if (rec->rng_seed != cfg.rng_seed)
            fail("block " + std::to_string(b) + " rng_seed mismatch");
        if (rec->warmup != cfg.warmup || rec->measured != cfg.measured)
            fail("block " + std::to_string(b) + " warmup/measured mismatch");
        if (!rec->has_params || !rec->has_grads)
            fail("block " + std::to_string(b) + " missing dump(s)");
        // M1: AB_BLOCK_END required, with n == measured.
        if (!rec->has_end)
            fail("block " + std::to_string(b) + " missing AB_BLOCK_END");
        else if (rec->n != cfg.measured)
            fail("block " + std::to_string(b) + " AB_BLOCK_END n mismatch");
        // M1: step count, index coverage, measured-flag consistency.
        int count = 0;
        std::vector<bool> seen((size_t)per_block, false);
        for (const auto& s : log.steps) {
            if (s.block != b) continue;
            count++;
            if (s.step < 0 || s.step >= per_block) {
                fail("block " + std::to_string(b) + " step index " +
                     std::to_string(s.step) + " out of range");
                continue;
            }
            seen[(size_t)s.step] = true;
            const bool expect_measured = s.step >= cfg.warmup;
            if (s.measured != expect_measured)
                fail("block " + std::to_string(b) + " step " + std::to_string(s.step) +
                     " measured flag mismatch");
        }
        if (count != per_block)
            fail("block " + std::to_string(b) + " step count " + std::to_string(count) +
                 " != " + std::to_string(per_block));
        for (int s = 0; s < per_block; s++)
            if (!seen[(size_t)s])
                fail("block " + std::to_string(b) + " missing step " + std::to_string(s));
    }
    // pair-wise bit gate: block 2i (A) vs 2i+1 (B)
    for (int i = 0; i < cfg.blocks_per_arm; i++) {
        const BlockRec* a = find_block(2 * i, 0);
        const BlockRec* b = find_block(2 * i + 1, 1);
        if (!a || !b) continue;
        const std::string pair = "pair " + std::to_string(i);
        if (a->has_params && b->has_params && a->params_hex != b->params_hex)
            fail(pair + " params_sha256 differ");
        if (a->has_grads && b->has_grads && a->grads_hex != b->grads_hex)
            fail(pair + " grads_sha256 differ");
        // per-step loss/predicted bit-identity across the whole block
        for (const auto& sa : log.steps) {
            if (sa.block != 2 * i) continue;
            const StepRec* sb = nullptr;
            for (const auto& x : log.steps)
                if (x.block == 2 * i + 1 && x.step == sa.step) {
                    sb = &x;
                    break;
                }
            if (!sb) {
                fail(pair + " missing B step " + std::to_string(sa.step));
                continue;
            }
            if (double_bits(sa.loss_sum) != double_bits(sb->loss_sum) ||
                sa.predicted != sb->predicted)
                fail(pair + " step " + std::to_string(sa.step) + " loss/predicted differ");
        }
    }
    // timing: per-arm median of measured step ms across all blocks
    std::vector<double> a_ms, b_ms;
    for (const auto& s : log.steps) {
        if (!s.measured) continue;
        (s.arm == 0 ? a_ms : b_ms).push_back(s.ms);
    }
    v.a_median = ab_plan::median(a_ms);
    v.b_median = ab_plan::median(b_ms);
    if (a_ms.empty() || b_ms.empty()) {
        v.failures.push_back("no measured steps for one arm");
    } else {
        v.speed_ok = v.b_median <= v.a_median * ab_plan::kSpeedupThreshold;
        char buf[128];
        std::snprintf(buf, sizeof(buf),
                      "timing A_median=%.3fms B_median=%.3fms ratio=%.3f threshold=%.2f",
                      v.a_median, v.b_median,
                      v.a_median > 0 ? v.b_median / v.a_median : 0.0,
                      ab_plan::kSpeedupThreshold);
        v.notes.push_back(buf);
        if (!v.speed_ok) v.failures.push_back("speed threshold not met");
    }
    return v;
}

}  // namespace ab_compare
