// pod-throughput A/B packet: compare-gate tool (host-only).
// Usage: ab_compare <run.log> <blocks_per_arm> <warmup> <measured> <rng_seed>
// All four config values are REQUIRED (explicit gate configuration; the
// packet doc records the exact invocation). blocks_per_arm must be >= 3
// (reviewer §8; M2 fail-closed). Parses the same-binary ABAB log, applies the
// reviewer-§8 gate (bit-identity on params/grads/loss per block pair + timing
// threshold) with M1 structural fail-closed checks (duplicates, arm parity,
// AB_DONE, step counts, measured flags), B2 hardening per
// reviewer-throughput-2 verdict b0557422 (protocol order, AB_ABORT rejection,
// strict complete-token parsing, finite numerics, 64-hex dumps, AB_DONE
// arms=2, measured flags exactly 0|1), and B2-CLI/B2-NARROWING per
// reviewer-throughput verdict 7aeddf0e (strict complete-token CLI numerics
// with range checks; every parsed log integer range-checked before narrowing
// so 64-bit values cannot alias to valid 32-bit fields). Every log anomaly is
// a structural error -> AB_VERDICT ISSUES. Prints AB_GATE lines and
// AB_VERDICT PASS|ISSUES.
// Exit 0 = PASS, 1 = ISSUES (any log anomaly or gate failure),
// 2 = usage/argv/IO error only (including any malformed CLI numeric).

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#include "../src/ab_compare.h"

int main(int argc, char** argv) {
    if (argc != 6) {
        std::fprintf(stderr,
                     "usage: ab_compare <run.log> <blocks_per_arm> <warmup> "
                     "<measured> <rng_seed>\n");
        return 2;
    }
    ab_plan::Config cfg;
    std::string cli_err;
    if (!ab_compare::parse_gate_numerics(argv[2], argv[3], argv[4], argv[5], cfg, cli_err)) {
        std::fprintf(stderr, "ab_compare: %s\n", cli_err.c_str());
        std::fprintf(stderr,
                     "usage: ab_compare <run.log> <blocks_per_arm> <warmup> "
                     "<measured> <rng_seed>\n");
        return 2;
    }
    std::ifstream in(argv[1]);
    if (!in) {
        std::fprintf(stderr, "ab_compare: cannot open %s\n", argv[1]);
        return 2;
    }
    std::stringstream ss;
    ss << in.rdbuf();
    ab_compare::Log log;
    ab_compare::parse(ss.str(), cfg, log);  // anomalies -> structural_errors -> ISSUES
    const ab_compare::Verdict v = ab_compare::evaluate(log, cfg);
    for (const auto& n : v.notes) std::printf("AB_GATE note %s\n", n.c_str());
    std::printf("AB_GATE bit_identity %s\n", v.bit_ok ? "PASS" : "FAIL");
    std::printf("AB_GATE speed %s (B_median<=A_median*%.2f)\n",
                v.speed_ok ? "PASS" : "FAIL", ab_plan::kSpeedupThreshold);
    for (const auto& f : v.failures) std::printf("AB_GATE failure %s\n", f.c_str());
    const bool pass = v.bit_ok && v.speed_ok && v.failures.empty();
    std::printf("AB_VERDICT %s\n", pass ? "PASS" : "ISSUES");
    return pass ? 0 : 1;
}
