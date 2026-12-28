#pragma once
// pod-throughput A/B packet (2026-12-28, WT pod-throughput-ab): parser + gate
// evaluator for the same-binary ABAB run log (reviewer §8), hardened per lead
// 2026-12-28 16:00:52Z (M1/M2) and per reviewer-throughput-2 verdict b0557422
// 2026-12-28 16:09:59Z (B2) to fail closed on any structural anomaly.
// Header-only; shared by tools/ab_compare.cpp and tools/ab_packet_cpu_test.cpp.
//
// Log format emitted by train.cpp --ab-mode 1 (one process, both arms):
//   AB_BLOCK <block> <arm> rng_seed=<u64> warmup=<int> measured=<int>
//   AB_STEP <block> <arm> <step> <measured:0|1> loss_sum=<%.17g> predicted=<i64> ms=<%.3f>
//   AB_DUMP <block> <arm> grads <hex64>     (mid-block, before the first
//                                            measured step's AB_STEP line)
//   AB_DUMP <block> <arm> params <hex64>    (after the block's last AB_STEP)
//   AB_BLOCK_END <block> <arm> median_ms=<%.3f> n=<int>
//   AB_DONE blocks=<int> arms=2 note="..."   (note optional in parsing)
//   AB_ABORT block=<int> reason=<...>        (time-budget abort; rc=3)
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
//
// B2 (reviewer-throughput-2 verdict b0557422, lead 16:10:11Z) — the gate must
// not false-PASS adversarial logs; every anomaly below is a structural error
// (tool exit 1 ISSUES; exit 2 is reserved for argv/usage/IO errors):
//   - protocol order: AB_BLOCK indices must arrive 0,1,...,total-1 in order;
//     inside an open block AB_STEP indices must arrive strictly ascending
//     0..warmup+measured-1; AB_DUMP lines must fall inside the open block;
//     AB_BLOCK_END only after all steps AND both dumps of the block;
//     AB_DONE only after all blocks are closed; no AB_ line after AB_DONE.
//     (Dump placement inside a block is intentionally order-agnostic:
//     production emits grads mid-block and params after the steps, while
//     host fixtures may emit both after the steps — both are accepted.)
//   - every AB_ABORT line is rejected (an aborted run is incomplete).
//   - strict complete-token parsing: exact token counts per line kind; integer
//     tokens must be pure decimal; double tokens must consume the whole token
//     (no trailing junk); measured flag must be exactly "0" or "1".
//   - numeric validity: loss_sum must be finite (a NaN/inf loss means a
//     diverged run — the predeclared NaN-payload policy applies to the SHA
//     dump bit patterns, not to loss scalars); ms and median_ms must be
//     finite and strictly positive; predicted must be a non-negative integer.
//   - artifact validity: every AB_DUMP sha token must be exactly 64
//     hexadecimal characters.
//   - AB_DONE must carry arms=2 (and blocks==total, checked in evaluate).
// B2-CLI / B2-NARROWING (reviewer-throughput verdict 7aeddf0e 2026-12-28):
//   - the four required gate CLI numerics (blocks_per_arm, warmup, measured,
//     rng_seed) are parsed by parse_gate_numerics(): complete decimal tokens
//     only (no trailing junk/fractions), range-checked so ab_plan int
//     arithmetic cannot overflow; any violation is a usage error (exit 2)
//     BEFORE the log is opened.
//   - every parsed log integer (block/arm/step/warmup/measured/n/done
//     blocks/arms) is range-checked against its exact protocol field bounds
//     via in_field() BEFORE any narrowing cast or arithmetic (including the
//     warm+measured sum), so 64-bit values cannot alias to valid 32-bit
//     fields; out-of-bounds lines are structural errors (exit 1 ISSUES).
// Unknown uppercase "AB_" line kinds are structural errors (production emits
// exactly the six kinds above; anything else in a run log is foreign).

#include <cerrno>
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
    std::vector<std::string> structural_errors;  // M1/B2: collected, gate fails on any
    int done_count = 0;
    int done_blocks = -1;
    int done_arms = -1;
};

// ---- strict token helpers (B2) ----

inline void split_tokens(const std::string& line, std::vector<std::string>& toks) {
    toks.clear();
    size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() &&
               (line[i] == ' ' || line[i] == '\t' || line[i] == '\r'))
            i++;
        if (i >= line.size()) break;
        size_t j = i;
        while (j < line.size() && line[j] != ' ' && line[j] != '\t' && line[j] != '\r')
            j++;
        toks.push_back(line.substr(i, j - i));
        i = j;
    }
}

// Pure decimal integer token (optional sign), full-token consume.
inline bool parse_ll_tok(const std::string& t, long long& out) {
    if (t.empty()) return false;
    size_t i = (t[0] == '-' || t[0] == '+') ? 1 : 0;
    if (i >= t.size()) return false;
    for (size_t k = i; k < t.size(); k++)
        if (t[k] < '0' || t[k] > '9') return false;
    char* end = nullptr;
    errno = 0;
    const long long v = std::strtoll(t.c_str(), &end, 10);
    if (errno != 0 || end != t.c_str() + t.size()) return false;
    out = v;
    return true;
}

// Pure decimal unsigned token (digits only), full-token consume.
inline bool parse_u64_tok(const std::string& t, unsigned long long& out) {
    if (t.empty()) return false;
    for (char c : t)
        if (c < '0' || c > '9') return false;
    char* end = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(t.c_str(), &end, 10);
    if (errno != 0 || end != t.c_str() + t.size()) return false;
    out = v;
    return true;
}

// Double token that must consume the ENTIRE token (no trailing junk).
// Finiteness/positivity policy is applied by the caller.
inline bool parse_double_tok(const std::string& t, double& out) {
    if (t.empty()) return false;
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(t.c_str(), &end);
    if (end != t.c_str() + t.size()) return false;
    out = v;
    return true;
}

inline bool is_hex64(const std::string& t) {
    if (t.size() != 64) return false;
    for (char c : t)
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')))
            return false;
    return true;
}

// tok must be exactly "<prefix><value>"; value is returned in rest.
inline bool strip_prefix(const std::string& tok, const char* prefix, std::string& rest) {
    const size_t n = std::strlen(prefix);
    if (tok.size() <= n || tok.compare(0, n, prefix) != 0) return false;
    rest = tok.substr(n);
    return true;
}

// B2-NARROWING (reviewer-throughput verdict 7aeddf0e): range-check helper.
// Every parsed log integer is validated against its exact protocol field
// bounds BEFORE any narrowing cast or arithmetic, so 64-bit values can never
// alias to valid 32-bit fields (e.g. 2^32 + k narrowing to k).
inline bool in_field(long long v, long long lo, long long hi) {
    return v >= lo && v <= hi;
}

constexpr long long kInt32Max = 2147483647LL;

// B2-CLI (verdict 7aeddf0e): strict complete-token parsing of the four required
// gate CLI numerics. Every token must be pure decimal with NO trailing bytes,
// range-checked against exact protocol bounds so ab_plan's int arithmetic
// (total_blocks = 2*blocks, steps_per_block = warmup+measured) cannot overflow.
// On failure err explains why; cfg is written only on success.
inline bool parse_gate_numerics(const std::string& blocks_tok, const std::string& warmup_tok,
                                const std::string& measured_tok, const std::string& seed_tok,
                                ab_plan::Config& cfg, std::string& err) {
    long long blocks = 0, warmup = 0, measured = 0;
    unsigned long long seed = 0;
    if (!parse_ll_tok(blocks_tok, blocks)) {
        err = "blocks_per_arm is not a complete decimal token: '" + blocks_tok + "'";
        return false;
    }
    if (!parse_ll_tok(warmup_tok, warmup)) {
        err = "warmup is not a complete decimal token: '" + warmup_tok + "'";
        return false;
    }
    if (!parse_ll_tok(measured_tok, measured)) {
        err = "measured is not a complete decimal token: '" + measured_tok + "'";
        return false;
    }
    if (!parse_u64_tok(seed_tok, seed)) {
        err = "rng_seed is not a complete decimal token: '" + seed_tok + "'";
        return false;
    }
    if (blocks < 3) {
        err = "blocks_per_arm must be >= 3 (reviewer §8)";
        return false;
    }
    if (blocks > kInt32Max / 2) {
        err = "blocks_per_arm too large: 2*blocks must fit int32 (total_blocks)";
        return false;
    }
    if (!in_field(warmup, 0, kInt32Max)) {
        err = "warmup outside int32 protocol bounds";
        return false;
    }
    if (!in_field(measured, 1, kInt32Max)) {
        err = "measured outside int32 protocol bounds";
        return false;
    }
    if (warmup + measured > kInt32Max) {
        err = "warmup+measured overflows int32 (steps_per_block)";
        return false;
    }
    cfg.blocks_per_arm = (int)blocks;  // safe: bounds-checked
    cfg.warmup = (int)warmup;          // safe: bounds-checked
    cfg.measured = (int)measured;      // safe: bounds-checked
    cfg.rng_seed = seed;
    return true;
}

// Parse the run log. Every anomaly is collected into out.structural_errors
// (the gate then fails closed); this function itself never rejects a log.
// cfg is required for protocol-order validation (total block count).
inline void parse(const std::string& text, const ab_plan::Config& cfg, Log& out) {
    int expect_block = 0;   // next AB_BLOCK index the protocol expects
    int open_block = -1;    // block currently open (AB_BLOCK seen, no AB_BLOCK_END yet)
    int open_arm = -1;
    int next_step = 0;      // next AB_STEP index expected inside the open block
    int open_per_block = 0; // declared warmup+measured of the open block
    bool open_grads = false, open_params = false;
    bool done_seen = false;
    size_t pos = 0;
    int lineno = 0;
    auto structural = [&](const std::string& msg) {
        out.structural_errors.push_back("line " + std::to_string(lineno) + ": " + msg);
    };
    while (pos < text.size()) {
        const size_t eol = text.find('\n', pos);
        std::string line = text.substr(pos, eol == std::string::npos
                                                ? std::string::npos
                                                : eol - pos);
        pos = (eol == std::string::npos) ? text.size() : eol + 1;
        lineno++;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        std::vector<std::string> tok;
        split_tokens(line, tok);
        if (tok.empty()) continue;
        const std::string& kw = tok[0];
        if (kw.compare(0, 3, "AB_") != 0) continue;  // normal (non-AB) output line
        if (kw == "AB_ABORT") {
            structural("AB_ABORT present (run aborted; log incomplete)");
            continue;
        }
        if (kw == "AB_DONE") {
            // strict form: AB_DONE blocks=<int> arms=<int>[ note="..."]
            const char* p = line.c_str() + 7;  // skip "AB_DONE"
            long long blocks = -1, arms = -1;
            char* end = nullptr;
            bool ok = true;
            if (std::strncmp(p, " blocks=", 8) != 0) {
                ok = false;
            } else {
                p += 8;
                blocks = std::strtoll(p, &end, 10);
                if (end == p) {
                    ok = false;
                } else {
                    p = end;
                    if (std::strncmp(p, " arms=", 6) != 0) {
                        ok = false;
                    } else {
                        p += 6;
                        arms = std::strtoll(p, &end, 10);
                        if (end == p) {
                            ok = false;
                        } else {
                            p = end;
                            if (*p != '\0') {
                                const size_t rem = std::strlen(p);
                                if (rem < 8 || std::strncmp(p, " note=\"", 7) != 0 ||
                                    p[rem - 1] != '"')
                                    structural("AB_DONE malformed trailing note");
                            }
                        }
                    }
                }
            }
            if (!ok) {
                structural("AB_DONE bad format");
                continue;
            }
            const int total = ab_plan::total_blocks(cfg);
            if (!in_field(blocks, 0, total)) {
                structural("AB_DONE blocks outside protocol bounds [0," +
                           std::to_string(total) + "]");
                continue;
            }
            if (arms != 2) {
                structural("AB_DONE arms != 2");
                continue;
            }
            if (open_block != -1) structural("AB_DONE while a block is still open");
            if (expect_block != total)
                structural("AB_DONE before all blocks complete (have " +
                           std::to_string(expect_block) + " of " + std::to_string(total) + ")");
            out.done_count++;
            out.done_blocks = (int)blocks;  // safe: bounds-checked
            out.done_arms = (int)arms;      // safe: == 2
            done_seen = true;
            continue;
        }
        if (done_seen) {
            structural("AB_ line after AB_DONE");
            continue;
        }
        if (kw == "AB_BLOCK") {
            if (tok.size() != 6) {
                structural("AB_BLOCK wrong token count");
                continue;
            }
            long long blk = 0, arm = 0, warm = 0, meas = 0;
            unsigned long long seed = 0;
            std::string rest;
            const bool ok = parse_ll_tok(tok[1], blk) && parse_ll_tok(tok[2], arm) &&
                            strip_prefix(tok[3], "rng_seed=", rest) &&
                            parse_u64_tok(rest, seed) &&
                            strip_prefix(tok[4], "warmup=", rest) && parse_ll_tok(rest, warm) &&
                            strip_prefix(tok[5], "measured=", rest) && parse_ll_tok(rest, meas);
            if (!ok) {
                structural("AB_BLOCK bad token");
                continue;
            }
            const int total = ab_plan::total_blocks(cfg);
            if (!in_field(blk, 0, (long long)total - 1)) {
                structural("AB_BLOCK block index outside protocol bounds [0," +
                           std::to_string(total - 1) + "]");
                continue;
            }
            if (!in_field(arm, 0, 1)) {
                structural("AB_BLOCK arm outside protocol bounds {0,1}");
                continue;
            }
            if (!in_field(warm, 0, kInt32Max) || !in_field(meas, 1, kInt32Max)) {
                structural("AB_BLOCK warmup/measured outside int32 protocol bounds");
                continue;
            }
            const long long per = warm + meas;  // long long arithmetic: cannot overflow
            if (per > kInt32Max) {
                structural("AB_BLOCK warmup+measured overflows int32 (steps_per_block)");
                continue;
            }
            if (blk != expect_block)
                structural("AB_BLOCK out of protocol order (expected block " +
                           std::to_string(expect_block) + ")");
            if (arm != ab_plan::block_arm((int)blk))  // cast safe: bounds-checked
                structural("AB_BLOCK arm parity (block " + std::to_string(blk) + ")");
            for (const auto& x : out.blocks)
                if (x.block == (int)blk && x.arm == (int)arm)
                    structural("duplicate AB_BLOCK " + std::to_string(blk));
            if (open_block != -1)
                structural("AB_BLOCK while block " + std::to_string(open_block) +
                           " still open");
            BlockRec b;
            b.block = (int)blk;      // safe: bounds-checked above
            b.arm = (int)arm;        // safe: in {0,1}
            b.rng_seed = seed;
            b.warmup = (int)warm;    // safe: int32-bounded
            b.measured = (int)meas;  // safe: int32-bounded
            out.blocks.push_back(b);
            open_block = (int)blk;
            open_arm = (int)arm;
            next_step = 0;
            open_per_block = (int)per;  // safe: overflow-checked long long sum
            open_grads = false;
            open_params = false;
        } else if (kw == "AB_STEP") {
            if (tok.size() != 8) {
                structural("AB_STEP wrong token count (strict format)");
                continue;
            }
            long long blk = 0, arm = 0, step = 0, pred = 0;
            std::string rest;
            double loss = 0.0, ms = 0.0;
            if (!parse_ll_tok(tok[1], blk) || !parse_ll_tok(tok[2], arm) ||
                !parse_ll_tok(tok[3], step)) {
                structural("AB_STEP bad index token");
                continue;
            }
            const int total = ab_plan::total_blocks(cfg);
            if (!in_field(blk, 0, (long long)total - 1)) {
                structural("AB_STEP block index outside protocol bounds");
                continue;
            }
            if (!in_field(arm, 0, 1)) {
                structural("AB_STEP arm outside protocol bounds {0,1}");
                continue;
            }
            if (open_block != -1 && blk == open_block) {
                if (!in_field(step, 0, (long long)open_per_block - 1)) {
                    structural("AB_STEP step index outside protocol bounds [0," +
                               std::to_string(open_per_block - 1) + "]");
                    continue;
                }
            } else if (!in_field(step, 0, kInt32Max)) {
                structural("AB_STEP step index outside int32 bounds");
                continue;
            }
            if (tok[4] != "0" && tok[4] != "1")
                structural("AB_STEP measured flag not exactly 0|1");
            const bool meas = tok[4] == "1";
            if (!strip_prefix(tok[5], "loss_sum=", rest) || !parse_double_tok(rest, loss))
                structural("AB_STEP loss_sum not a complete number");
            else if (!std::isfinite(loss))
                structural("AB_STEP loss_sum not finite (NaN/inf loss = diverged run)");
            if (!strip_prefix(tok[6], "predicted=", rest) || !parse_ll_tok(rest, pred))
                structural("AB_STEP predicted not a complete integer");
            else if (pred < 0)
                structural("AB_STEP predicted negative");
            if (!strip_prefix(tok[7], "ms=", rest) || !parse_double_tok(rest, ms))
                structural("AB_STEP ms not a complete number");
            else if (!std::isfinite(ms) || ms <= 0.0)
                structural("AB_STEP ms not finite positive");
            if (arm != ab_plan::block_arm((int)blk))  // cast safe: bounds-checked
                structural("AB_STEP arm parity (block " + std::to_string(blk) + ")");
            if (open_block == -1 || blk != open_block || arm != open_arm) {
                structural("AB_STEP outside the open block");
            } else {
                if (step != (long long)next_step)  // no narrowing cast in comparison
                    structural("AB_STEP out of protocol order (expected step " +
                               std::to_string(next_step) + ")");
                else
                    next_step++;
            }
            for (const auto& x : out.steps)
                if (x.block == (int)blk && x.arm == (int)arm && x.step == (int)step)
                    structural("duplicate AB_STEP block " + std::to_string(blk) +
                               " step " + std::to_string(step));
            StepRec s;
            s.block = (int)blk;  // safe: bounds-checked above
            s.arm = (int)arm;    // safe: in {0,1}
            s.step = (int)step;  // safe: bounds-checked above
            s.measured = meas;
            s.loss_sum = loss;
            s.predicted = pred;
            s.ms = ms;
            out.steps.push_back(s);
        } else if (kw == "AB_DUMP") {
            if (tok.size() != 5) {
                structural("AB_DUMP wrong token count");
                continue;
            }
            long long blk = 0, arm = 0;
            if (!parse_ll_tok(tok[1], blk) || !parse_ll_tok(tok[2], arm)) {
                structural("AB_DUMP bad index token");
                continue;
            }
            const int total = ab_plan::total_blocks(cfg);
            if (!in_field(blk, 0, (long long)total - 1)) {
                structural("AB_DUMP block index outside protocol bounds");
                continue;
            }
            if (!in_field(arm, 0, 1)) {
                structural("AB_DUMP arm outside protocol bounds {0,1}");
                continue;
            }
            const std::string& kind = tok[3];
            const std::string& hex = tok[4];
            if (kind != "params" && kind != "grads") structural("AB_DUMP unknown kind");
            if (!is_hex64(hex))
                structural("AB_DUMP sha not exactly 64 hexadecimal characters");
            if (arm != ab_plan::block_arm((int)blk))
                structural("AB_DUMP arm parity (block " + std::to_string(blk) + ")");
            if (open_block == -1 || blk != open_block || arm != open_arm) {
                structural("AB_DUMP outside the open block");
            } else {
                if (kind == "grads") {
                    if (open_grads)
                        structural("duplicate AB_DUMP grads block " + std::to_string(blk));
                    open_grads = true;
                } else if (kind == "params") {
                    if (open_params)
                        structural("duplicate AB_DUMP params block " + std::to_string(blk));
                    open_params = true;
                }
            }
            bool found = false;
            for (auto& b : out.blocks) {
                if (b.block == (int)blk && b.arm == (int)arm) {
                    found = true;
                    if (kind == "params") {
                        if (b.has_params)
                            structural("duplicate AB_DUMP params block " +
                                       std::to_string(blk));
                        b.has_params = true;
                        b.params_hex = hex;
                    } else if (kind == "grads") {
                        if (b.has_grads)
                            structural("duplicate AB_DUMP grads block " +
                                       std::to_string(blk));
                        b.has_grads = true;
                        b.grads_hex = hex;
                    }
                }
            }
            if (!found) structural("AB_DUMP for unknown block " + std::to_string(blk));
        } else if (kw == "AB_BLOCK_END") {
            if (tok.size() != 5) {
                structural("AB_BLOCK_END wrong token count");
                continue;
            }
            long long blk = 0, arm = 0, n = 0;
            std::string rest;
            double med = 0.0;
            const bool ok = parse_ll_tok(tok[1], blk) && parse_ll_tok(tok[2], arm) &&
                            strip_prefix(tok[3], "median_ms=", rest) &&
                            parse_double_tok(rest, med) &&
                            strip_prefix(tok[4], "n=", rest) && parse_ll_tok(rest, n);
            if (!ok) {
                structural("AB_BLOCK_END bad token");
                continue;
            }
            const int total = ab_plan::total_blocks(cfg);
            if (!in_field(blk, 0, (long long)total - 1)) {
                structural("AB_BLOCK_END block index outside protocol bounds");
                continue;
            }
            if (!in_field(arm, 0, 1)) {
                structural("AB_BLOCK_END arm outside protocol bounds {0,1}");
                continue;
            }
            if (!in_field(n, 1, kInt32Max)) {
                structural("AB_BLOCK_END n outside int32 protocol bounds");
                continue;
            }
            if (!std::isfinite(med) || med <= 0.0)
                structural("AB_BLOCK_END median_ms not finite positive");
            if (arm != ab_plan::block_arm((int)blk))  // cast safe: bounds-checked
                structural("AB_BLOCK_END arm parity (block " + std::to_string(blk) + ")");
            if (open_block == -1 || blk != open_block || arm != open_arm) {
                structural("AB_BLOCK_END outside the open block");
            } else {
                if (next_step != open_per_block)
                    structural("AB_BLOCK_END before all steps (have " +
                               std::to_string(next_step) + " of " +
                               std::to_string(open_per_block) + ")");
                if (!open_grads || !open_params)
                    structural("AB_BLOCK_END before dumps complete");
                if (blk == expect_block) expect_block++;  // long long vs int: no narrowing cast
                open_block = -1;
            }
            bool found = false;
            for (auto& b : out.blocks) {
                if (b.block == (int)blk && b.arm == (int)arm) {
                    found = true;
                    if (b.has_end)
                        structural("duplicate AB_BLOCK_END block " + std::to_string(blk));
                    b.has_end = true;
                    b.median_ms = med;
                    b.n = (int)n;
                }
            }
            if (!found)
                structural("AB_BLOCK_END for unknown block " + std::to_string(blk));
        } else {
            structural("unknown AB_ line kind '" + kw + "'");
        }
    }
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
    // M1/B2: every structural anomaly collected by the parser fails the gate.
    for (const auto& e : log.structural_errors) fail(e);
    const int total = ab_plan::total_blocks(cfg);
    const int per_block = ab_plan::steps_per_block(cfg);
    // M1: exactly one AB_DONE naming the full block count (incomplete-run guard).
    if (log.done_count != 1)
        fail("AB_DONE count != 1 (incomplete or duplicated run)");
    else if (log.done_blocks != total)
        fail("AB_DONE blocks=" + std::to_string(log.done_blocks) + " != expected " +
             std::to_string(total));
    // B2: AB_DONE must declare arms=2.
    if (log.done_count == 1 && log.done_arms != 2)
        fail("AB_DONE arms=" + std::to_string(log.done_arms) + " != 2");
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
