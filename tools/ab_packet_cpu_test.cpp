// pod-throughput A/B packet — CPU test suite for the host-side packet code
// (ab_plan.h, ab_compare.h, and the repo's own option_roles_detail::Sha256
// used by the bit-counter dumps). Host-only; no CUDA, no GPU.
// Build: g++ -O2 -std=c++17 -I . -I src tools/ab_packet_cpu_test.cpp -o /tmp/ab_packet_test
// Run:   /tmp/ab_packet_test   (exit 0 = PASS)

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "src/common.h"
#include "src/option_roles.h"
#include "ab_compare.h"
#include "ab_loop.h"
#include "ab_plan.h"

static int g_fail = 0;
#define CHECK(cond, msg)                                   \
    do {                                                   \
        if (!(cond)) {                                     \
            std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, msg); \
            g_fail++;                                      \
        }                                                  \
    } while (0)

static std::string sha_hex(const std::string& s) {
    return option_roles_detail::sha256_hex(
        reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

static void test_sha256() {
    // NIST FIPS 180-4 / RFC 4634 vectors
    CHECK(sha_hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "sha256 empty");
    CHECK(sha_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
          "sha256 abc");
    CHECK(sha_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
          "sha256 448-bit vector");
    // 1,000,000 x 'a'
    const std::string million_a(1000000, 'a');
    CHECK(sha_hex(million_a) ==
              "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
          "sha256 million a");
    CHECK(sha_hex("The quick brown fox jumps over the lazy dog") ==
              "d7a8fbb307d7809469ca9abcb0082e4f8d5651e46d3cdb762d02d0bf37c9e592",
          "sha256 fox");
    // streaming update must equal one-shot (repo Sha256 class)
    option_roles_detail::Sha256 c;
    const std::string s = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    for (size_t i = 0; i < s.size(); i += 7) {
        const size_t n = std::min<size_t>(7, s.size() - i);
        c.update(reinterpret_cast<const uint8_t*>(s.data() + i), n);
    }
    CHECK(c.finish_hex() == sha_hex(s), "sha256 streaming == one-shot");
    std::printf("PASS sha256 vectors (repo option_roles_detail::Sha256)\n");
}

static void test_plan() {
    ab_plan::Config cfg;
    cfg.blocks_per_arm = 3;
    cfg.warmup = 20;
    cfg.measured = 50;
    cfg.rng_seed = 101;
    const auto p = ab_plan::plan(cfg);
    CHECK(p.size() == (size_t)(6 * 70), "plan size");
    CHECK(ab_plan::total_blocks(cfg) == 6, "total blocks");
    CHECK(ab_plan::steps_per_block(cfg) == 70, "steps per block");
    // arms alternate A,B,A,B,A,B
    for (int b = 0; b < 6; b++) CHECK(ab_plan::block_arm(b) == b % 2, "block_arm");
    // first step of each block: arm matches, step 0, warmup (not measured)
    for (int b = 0; b < 6; b++) {
        const ab_plan::StepRef& s = p[(size_t)b * 70];
        CHECK(s.block == b && s.arm == b % 2 && s.step_in_block == 0 && !s.measured,
              "block start ref");
    }
    // warmup/measured boundary: step 19 warmup, step 20 measured
    const ab_plan::StepRef& s19 = p[19];
    const ab_plan::StepRef& s20 = p[20];
    CHECK(!s19.measured && s20.measured, "warmup boundary");
    CHECK(s20.step_in_block == 20, "measured step index");
    // median
    CHECK(ab_plan::median({3.0, 1.0, 2.0}) == 2.0, "median odd");
    CHECK(ab_plan::median({4.0, 1.0, 3.0, 2.0}) == 2.5, "median even");
    CHECK(ab_plan::median({}) == 0.0, "median empty");
    std::printf("PASS ab_plan\n");
}

static void replace_all(std::string& s, const std::string& from, const std::string& to) {
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
}

// Build a synthetic ABAB log for gate tests. bit_ok controls whether the B
// arm matches A bit-for-bit; b_fast controls the timing ratio.
static std::string make_log(bool bit_ok, double a_ms, double b_ms, int blocks = 3,
                            int warmup = 2, int measured = 3) {
    std::string log;
    char buf[256];
    const char* pa = "aaaa1111aaaa1111aaaa1111aaaa1111aaaa1111aaaa1111aaaa1111aaaa1111";
    const char* pb = bit_ok ? pa : "bbbb2222bbbb2222bbbb2222bbbb2222bbbb2222bbbb2222bbbb2222bbbb2222";
    const char* ga = "cccc3333cccc3333cccc3333cccc3333cccc3333cccc3333cccc3333cccc3333";
    const char* gb = bit_ok ? ga : "dddd4444dddd4444dddd4444dddd4444dddd4444dddd4444dddd4444dddd4444";
    for (int b = 0; b < 2 * blocks; b++) {
        const int arm = b % 2;
        std::snprintf(buf, sizeof(buf), "AB_BLOCK %d %d rng_seed=101 warmup=%d measured=%d\n",
                      b, arm, warmup, measured);
        log += buf;
        for (int s = 0; s < warmup + measured; s++) {
            const bool meas = s >= warmup;
            const double ms = arm == 0 ? a_ms : b_ms;
            // loss_sum identical across arms when bit_ok; B differs in last
            // ulp on step 1 when !bit_ok
            double loss = 1.5 + 0.25 * s;
            if (!bit_ok && arm == 1 && s == 1) loss = std::nextafter(loss, 2.0);
            std::snprintf(buf, sizeof(buf),
                          "AB_STEP %d %d %d %d loss_sum=%.17g predicted=%d ms=%.3f\n", b, arm,
                          s, meas ? 1 : 0, loss, 100 + s, ms);
            log += buf;
        }
        std::snprintf(buf, sizeof(buf), "AB_DUMP %d %d params %s\n", b, arm,
                      arm == 0 ? pa : pb);
        log += buf;
        std::snprintf(buf, sizeof(buf), "AB_DUMP %d %d grads %s\n", b, arm,
                      arm == 0 ? ga : gb);
        log += buf;
        std::snprintf(buf, sizeof(buf), "AB_BLOCK_END %d %d median_ms=%.3f n=%d\n", b, arm,
                      arm == 0 ? a_ms : b_ms, measured);
        log += buf;
    }
    std::snprintf(buf, sizeof(buf), "AB_DONE blocks=%d arms=2\n", 2 * blocks);
    log += buf;
    return log;
}

static ab_compare::Verdict eval_string(const std::string& log, ab_plan::Config cfg) {
    ab_compare::Log parsed;
    ab_compare::parse(log, cfg, parsed);  // anomalies -> structural_errors -> ISSUES
    return ab_compare::evaluate(parsed, cfg);
}

static void test_compare() {
    ab_plan::Config cfg;
    cfg.blocks_per_arm = 3;
    cfg.warmup = 2;
    cfg.measured = 3;
    cfg.rng_seed = 101;

    // 1) bit-identical + B 2x faster -> PASS
    {
        const auto v = eval_string(make_log(true, 10.0, 5.0), cfg);
        CHECK(v.bit_ok && v.speed_ok && v.failures.empty(), "gate PASS case");
        CHECK(v.a_median == 10.0 && v.b_median == 5.0, "medians");
    }
    // 2) params SHA differs -> bit FAIL
    {
        std::string log = make_log(true, 10.0, 5.0);
        // corrupt B's params dump of block 1
        const std::string needle = "AB_DUMP 1 1 params aaaa";
        const size_t pos = log.find(needle);
        CHECK(pos != std::string::npos, "needle found");
        log.replace(pos, needle.size(), "AB_DUMP 1 1 params bbbb");  // valid 64-hex, differs from A
        const auto v = eval_string(log, cfg);
        CHECK(!v.bit_ok, "params diff detected");
    }
    // 3) loss_sum 1-ulp diff on B step 1 -> bit FAIL
    {
        const auto v = eval_string(make_log(false, 10.0, 5.0), cfg);
        CHECK(!v.bit_ok, "loss ulp diff detected");
    }
    // 4) bit-ok but B not fast enough (ratio 0.9 > 0.75) -> speed FAIL
    {
        const auto v = eval_string(make_log(true, 10.0, 9.0), cfg);
        CHECK(v.bit_ok && !v.speed_ok, "speed threshold detected");
    }
    // 5) missing dump -> FAIL
    {
        std::string log = make_log(true, 10.0, 5.0);
        const std::string needle = "AB_DUMP 0 0 grads ";
        const size_t pos = log.find(needle);
        CHECK(pos != std::string::npos, "grads needle");
        const size_t eol = log.find('\n', pos);
        log.erase(pos, eol - pos + 1);
        const auto v = eval_string(log, cfg);
        CHECK(!v.bit_ok, "missing dump detected");
    }
    // 6) rng seed mismatch -> FAIL
    {
        std::string log = make_log(true, 10.0, 5.0);
        const size_t pos = log.find("rng_seed=101");
        log.replace(pos, 12, "rng_seed=999");
        const auto v = eval_string(log, cfg);
        CHECK(!v.bit_ok, "rng seed mismatch detected");
    }
    // 7) malformed AB_STEP line -> structural error -> gate ISSUES (B2: never a silent PASS)
    {
        const auto v = eval_string("AB_STEP x y z\n", cfg);
        CHECK(!v.bit_ok, "malformed AB_STEP rejected");
    }
    std::printf("PASS ab_compare gate\n");
}

// M1/M2 hardening scenarios (lead 2026-12-28 16:00:52Z): the gate must fail
// closed on incomplete/duplicate/mis-parited/mis-counted logs and on
// blocks_per_arm < 3 — never a silent PASS.
static void test_gate_hardening() {
    ab_plan::Config cfg;
    cfg.blocks_per_arm = 3;
    cfg.warmup = 2;
    cfg.measured = 3;
    cfg.rng_seed = 101;
    const std::string good = make_log(true, 10.0, 5.0);

    // baseline: the unmutated log still PASSes under the hardened gate
    {
        const auto v = eval_string(good, cfg);
        CHECK(v.bit_ok && v.speed_ok && v.failures.empty(), "hardened gate PASS baseline");
    }
    // M2: blocks_per_arm < 3 fails even on a perfect log
    {
        ab_plan::Config c2 = cfg;
        c2.blocks_per_arm = 2;
        const auto v = eval_string(make_log(true, 10.0, 5.0, 2), c2);
        CHECK(!v.bit_ok, "M2 blocks<3 rejected");
        bool found = false;
        for (const auto& f : v.failures)
            if (f.find("blocks_per_arm < 3") != std::string::npos) found = true;
        CHECK(found, "M2 failure message present");
    }
    // M1: missing AB_DONE -> ISSUES
    {
        std::string log = good;
        const size_t pos = log.find("AB_DONE ");
        CHECK(pos != std::string::npos, "AB_DONE present in baseline");
        const size_t eol = log.find('\n', pos);
        log.erase(pos, eol - pos + 1);
        CHECK(!eval_string(log, cfg).bit_ok, "M1 missing AB_DONE rejected");
    }
    // M1: AB_DONE blocks mismatch -> ISSUES
    {
        std::string log = good;
        const size_t pos = log.find("AB_DONE blocks=6");
        CHECK(pos != std::string::npos, "AB_DONE blocks=6 present");
        log.replace(pos, std::string("AB_DONE blocks=6").size(), "AB_DONE blocks=5");
        CHECK(!eval_string(log, cfg).bit_ok, "M1 AB_DONE blocks mismatch rejected");
    }
    // M1: duplicate AB_STEP -> ISSUES
    {
        std::string log = good;
        const size_t pos = log.find("AB_STEP 0 0 0 ");
        CHECK(pos != std::string::npos, "step line present");
        const size_t eol = log.find('\n', pos);
        log.insert(eol + 1, log.substr(pos, eol - pos + 1));
        CHECK(!eval_string(log, cfg).bit_ok, "M1 duplicate AB_STEP rejected");
    }
    // M1: arm parity violation -> ISSUES
    {
        std::string log = good;
        const size_t pos = log.find("AB_BLOCK 1 1 ");
        CHECK(pos != std::string::npos, "AB_BLOCK 1 1 present");
        log.replace(pos, std::string("AB_BLOCK 1 1 ").size(), "AB_BLOCK 1 0 ");
        CHECK(!eval_string(log, cfg).bit_ok, "M1 arm parity rejected");
    }
    // M1: missing AB_BLOCK_END -> ISSUES
    {
        std::string log = good;
        const size_t pos = log.find("AB_BLOCK_END 0 0 ");
        CHECK(pos != std::string::npos, "AB_BLOCK_END present");
        const size_t eol = log.find('\n', pos);
        log.erase(pos, eol - pos + 1);
        CHECK(!eval_string(log, cfg).bit_ok, "M1 missing AB_BLOCK_END rejected");
    }
    // M1: step count mismatch (delete one step) -> ISSUES
    {
        std::string log = good;
        const size_t pos = log.find("AB_STEP 0 0 1 ");
        CHECK(pos != std::string::npos, "step 1 present");
        const size_t eol = log.find('\n', pos);
        log.erase(pos, eol - pos + 1);
        CHECK(!eval_string(log, cfg).bit_ok, "M1 step count mismatch rejected");
    }
    // M1: measured-flag lie (warmup step claims measured) -> ISSUES
    {
        std::string log = good;
        const size_t pos = log.find("AB_STEP 0 0 0 0 ");
        CHECK(pos != std::string::npos, "warmup step line present");
        log.replace(pos, std::string("AB_STEP 0 0 0 0 ").size(), "AB_STEP 0 0 0 1 ");
        CHECK(!eval_string(log, cfg).bit_ok, "M1 measured-flag lie rejected");
    }
    std::printf("PASS ab_compare M1/M2 hardening\n");
}

// B2 hardening scenarios (reviewer-throughput-2 verdict b0557422 2026-12-28
// 16:09:59Z, lead 16:10:11Z): every adversarial fixture that previously
// false-PASSed (rc=0) must now fail closed, while valid logs in BOTH the
// production emission order (grads dump mid-block, AB_DONE with note) and the
// host-fixture order (dumps after steps, AB_DONE without note) still PASS.
static void test_gate_b2() {
    ab_plan::Config cfg;
    cfg.blocks_per_arm = 3;
    cfg.warmup = 2;
    cfg.measured = 3;
    cfg.rng_seed = 101;
    const std::string good = make_log(true, 10.0, 5.0);
    const char* pa = "aaaa1111aaaa1111aaaa1111aaaa1111aaaa1111aaaa1111aaaa1111aaaa1111";
    const char* ga = "cccc3333cccc3333cccc3333cccc3333cccc3333cccc3333cccc3333cccc3333";

    auto gate_pass = [](const ab_compare::Verdict& v) {
        return v.bit_ok && v.speed_ok && v.failures.empty();
    };
    auto expect_issues = [&](const std::string& log, const char* what) {
        CHECK(!gate_pass(eval_string(log, cfg)), what);
    };

    // baseline: the unmutated fixture-order log still PASSes
    CHECK(gate_pass(eval_string(good, cfg)), "B2 fixture-order baseline PASS");

    // production emission order (src/ab_loop.h): grads dump between the last
    // warmup step and the first measured step's AB_STEP line, params dump
    // after the last step, AB_DONE with the production note -> must PASS.
    {
        std::string log;
        char buf[512];
        for (int b = 0; b < 6; b++) {
            const int arm = b % 2;
            const double ms = arm == 0 ? 10.0 : 5.0;
            std::snprintf(buf, sizeof(buf), "AB_BLOCK %d %d rng_seed=101 warmup=2 measured=3\n",
                          b, arm);
            log += buf;
            for (int s = 0; s < 5; s++) {
                if (s == 2) {  // first measured step: grads dump precedes its AB_STEP line
                    std::snprintf(buf, sizeof(buf), "AB_DUMP %d %d grads %s\n", b, arm, ga);
                    log += buf;
                }
                std::snprintf(buf, sizeof(buf),
                              "AB_STEP %d %d %d %d loss_sum=%.17g predicted=%d ms=%.3f\n", b,
                              arm, s, s >= 2 ? 1 : 0, 1.5 + 0.25 * s, 100 + s, ms);
                log += buf;
            }
            std::snprintf(buf, sizeof(buf), "AB_DUMP %d %d params %s\n", b, arm, pa);
            log += buf;
            std::snprintf(buf, sizeof(buf), "AB_BLOCK_END %d %d median_ms=%.3f n=3\n", b, arm,
                          ms);
            log += buf;
        }
        log += "AB_DONE blocks=6 arms=2 note=\"final eval and checkpoint save skipped "
               "(reviewer §8 scope)\"\n";
        CHECK(gate_pass(eval_string(log, cfg)), "B2 production-order log PASS");
    }

    // ordering / completion false-PASSes
    {
        std::string log = good;  // misordered-blocks: swap block 0 and block 1
        const size_t p0 = log.find("AB_BLOCK 0 0 ");
        const size_t p1 = log.find("AB_BLOCK 1 1 ");
        const size_t p2 = log.find("AB_BLOCK 2 0 ");
        CHECK(p0 != std::string::npos && p1 != std::string::npos && p2 != std::string::npos,
              "B2 block anchors");
        const std::string b0 = log.substr(p0, p1 - p0);
        const std::string b1 = log.substr(p1, p2 - p1);
        log.replace(p0, p2 - p0, b1 + b0);
        expect_issues(log, "B2 misordered-blocks rejected");
    }
    {
        std::string log = good;  // misordered-steps: step 0 line moved after step 1
        const size_t s0 = log.find("AB_STEP 0 0 0 ");
        const size_t e0 = log.find('\n', s0);
        const std::string line0 = log.substr(s0, e0 - s0 + 1);
        log.erase(s0, e0 - s0 + 1);
        const size_t s1 = log.find("AB_STEP 0 0 1 ");
        const size_t e1 = log.find('\n', s1);
        log.insert(e1 + 1, line0);
        expect_issues(log, "B2 misordered-steps rejected");
    }
    {
        std::string log = good;  // done-first: AB_DONE moved to the top
        const size_t d = log.find("AB_DONE ");
        const size_t e = log.find('\n', d);
        const std::string done = log.substr(d, e - d + 1);
        log.erase(d, e - d + 1);
        log.insert(0, done);
        expect_issues(log, "B2 done-first rejected");
    }
    {
        std::string log = good;  // abort-appended: contradictory AB_ABORT after AB_DONE
        log += "AB_ABORT block=6 reason=time_budget_exceeded\n";
        expect_issues(log, "B2 abort-appended rejected");
    }

    // artifact validity
    {
        std::string log = good;  // junk-sha: identical non-hex dump tokens
        replace_all(log, pa, "junk");
        replace_all(log, ga, "junk");
        expect_issues(log, "B2 junk-sha rejected");
    }

    // numeric validity
    {
        std::string log = good;  // garbage-b-ms
        replace_all(log, " ms=5.000\n", " ms=garbage\n");
        expect_issues(log, "B2 garbage-b-ms rejected");
    }
    {
        std::string log = good;  // negative-b-ms
        replace_all(log, " ms=5.000\n", " ms=-5.000\n");
        expect_issues(log, "B2 negative-b-ms rejected");
    }
    {
        std::string log = good;  // inf-a-ms
        replace_all(log, " ms=10.000\n", " ms=inf\n");
        expect_issues(log, "B2 inf-a-ms rejected");
    }
    {
        std::string log = good;  // nan-b-ms
        replace_all(log, " ms=5.000\n", " ms=nan\n");
        expect_issues(log, "B2 nan-b-ms rejected");
    }
    {
        std::string log = good;  // garbage-loss-both
        replace_all(log, "loss_sum=2.25", "loss_sum=garbage");
        expect_issues(log, "B2 garbage-loss-both rejected");
    }
    {
        std::string log = good;  // nan-loss-both
        replace_all(log, "loss_sum=2.25", "loss_sum=nan");
        expect_issues(log, "B2 nan-loss-both rejected");
    }
    {
        std::string log = good;  // inf-loss-both
        replace_all(log, "loss_sum=2.25", "loss_sum=inf");
        expect_issues(log, "B2 inf-loss-both rejected");
    }

    // strict format
    {
        std::string log = good;  // bad-done-arms
        const size_t p = log.find("AB_DONE blocks=6 arms=2");
        CHECK(p != std::string::npos, "B2 done anchor");
        log.replace(p, std::string("AB_DONE blocks=6 arms=2").size(),
                    "AB_DONE blocks=6 arms=99");
        expect_issues(log, "B2 bad-done-arms rejected");
    }
    {
        std::string log = good;  // measured-flag-2
        const size_t p = log.find("AB_STEP 0 0 2 1 ");
        CHECK(p != std::string::npos, "B2 step anchor");
        log.replace(p, std::string("AB_STEP 0 0 2 1 ").size(), "AB_STEP 0 0 2 2 ");
        expect_issues(log, "B2 measured-flag-2 rejected");
    }
    {
        std::string log = good;  // trailing-junk: extra token after ms
        const size_t s = log.find("AB_STEP 0 0 0 ");
        const size_t e = log.find('\n', s);
        log.insert(e, " trailing");
        expect_issues(log, "B2 trailing-junk rejected");
    }
    std::printf("PASS ab_compare B2 hardening (14 adversarial fixtures rejected; "
                "production+fixture order PASS)\n");
}

// B2-CLI + B2-NARROWING scenarios (reviewer-throughput verdict 7aeddf0e
// 2026-12-28 on HEAD 2b79f36): the five malformed required CLI numerics must
// be rejected (usage error) and the four 64-bit->32-bit alias log integers
// must be ISSUES, never aliasing to valid fields; related cast/arithmetic
// overflow audits included. Valid controls must still pass.
static void test_gate_numeric() {
    ab_plan::Config cfg;
    cfg.blocks_per_arm = 3;
    cfg.warmup = 2;
    cfg.measured = 3;
    cfg.rng_seed = 101;
    const std::string good = make_log(true, 10.0, 5.0);
    auto gate_pass = [](const ab_compare::Verdict& v) {
        return v.bit_ok && v.speed_ok && v.failures.empty();
    };
    auto expect_issues = [&](const std::string& log, const char* what) {
        CHECK(!gate_pass(eval_string(log, cfg)), what);
    };

    // B2-CLI: malformed required CLI numerics -> parse_gate_numerics rejects
    {
        ab_plan::Config c;
        std::string err;
        CHECK(!ab_compare::parse_gate_numerics("3junk", "2", "3", "102", c, err) && !err.empty(),
              "B2-CLI blocks-trailing-junk rejected");
        CHECK(!ab_compare::parse_gate_numerics("3", "2junk", "3", "102", c, err),
              "B2-CLI warmup-trailing-junk rejected");
        CHECK(!ab_compare::parse_gate_numerics("3", "2", "3junk", "102", c, err),
              "B2-CLI measured-trailing-junk rejected");
        CHECK(!ab_compare::parse_gate_numerics("3", "2", "3", "102junk", c, err),
              "B2-CLI seed-trailing-junk rejected");
        CHECK(!ab_compare::parse_gate_numerics("3.5", "2", "3", "102", c, err),
              "B2-CLI blocks-fraction rejected");
        // valid control + range audits
        CHECK(ab_compare::parse_gate_numerics("3", "2", "3", "102", c, err) &&
                  c.blocks_per_arm == 3 && c.warmup == 2 && c.measured == 3 && c.rng_seed == 102,
              "B2-CLI valid numerics accepted");
        CHECK(!ab_compare::parse_gate_numerics("2", "2", "3", "102", c, err),
              "B2-CLI blocks<3 rejected (M2)");
        CHECK(!ab_compare::parse_gate_numerics("3", "-1", "3", "102", c, err),
              "B2-CLI negative warmup rejected");
        CHECK(!ab_compare::parse_gate_numerics("3", "2", "0", "102", c, err),
              "B2-CLI measured<1 rejected");
        CHECK(!ab_compare::parse_gate_numerics("3", "2", "3", "18446744073709551616", c, err),
              "B2-CLI seed u64 overflow rejected");
        CHECK(!ab_compare::parse_gate_numerics("3", "2147483647", "2", "102", c, err),
              "B2-CLI warmup+measured int32 overflow rejected");
        CHECK(!ab_compare::parse_gate_numerics("1073741824", "2", "3", "102", c, err),
              "B2-CLI 2*blocks int32 overflow rejected");
    }

    // B2-NARROWING: 64-bit log integers must not alias to valid 32-bit fields
    {
        std::string log = good;  // step-index-alias: 2^32 narrows to step 0
        const size_t p = log.find("AB_STEP 0 0 0 ");
        CHECK(p != std::string::npos, "B2-NARROWING step anchor");
        log.replace(p, std::string("AB_STEP 0 0 0 ").size(), "AB_STEP 0 0 4294967296 ");
        expect_issues(log, "B2-NARROWING step-index-alias rejected");
    }
    {
        std::string log = good;  // done-blocks-alias: 2^32+6 narrows to 6
        const size_t p = log.find("AB_DONE blocks=6");
        CHECK(p != std::string::npos, "B2-NARROWING done anchor");
        log.replace(p, std::string("AB_DONE blocks=6").size(), "AB_DONE blocks=4294967302");
        expect_issues(log, "B2-NARROWING done-blocks-alias rejected");
    }
    {
        std::string log = good;  // end-n-alias: 2^32+3 narrows to 3
        const size_t p = log.find("n=3");
        CHECK(p != std::string::npos, "B2-NARROWING n anchor");
        log.replace(p, 3, "n=4294967299");
        expect_issues(log, "B2-NARROWING end-n-alias rejected");
    }
    {
        std::string log = good;  // block-warmup-alias: 2^32+2 narrows to 2
        const size_t p = log.find("warmup=2");
        CHECK(p != std::string::npos, "B2-NARROWING warmup anchor");
        log.replace(p, std::string("warmup=2").size(), "warmup=4294967298");
        expect_issues(log, "B2-NARROWING block-warmup-alias rejected");
    }
    {
        std::string log = good;  // warm+measured arithmetic overflow audit
        const std::string needle = "AB_BLOCK 0 0 rng_seed=101 warmup=2 measured=3";
        const size_t p = log.find(needle);
        CHECK(p != std::string::npos, "B2-NARROWING block anchor");
        log.replace(p, needle.size(),
                    "AB_BLOCK 0 0 rng_seed=101 warmup=2147483647 measured=2147483647");
        expect_issues(log, "B2-NARROWING warm+measured overflow rejected");
    }
    {
        std::string log = good;  // negative step index audit
        const size_t p = log.find("AB_STEP 0 0 0 ");
        log.replace(p, std::string("AB_STEP 0 0 0 ").size(), "AB_STEP 0 0 -1 ");
        expect_issues(log, "B2-NARROWING negative step rejected");
    }
    // valid control still passes
    CHECK(gate_pass(eval_string(good, cfg)), "B2-NARROWING valid control PASS");
    std::printf("PASS ab_compare B2-CLI/B2-NARROWING (5 CLI + 4 alias + overflow audits "
                "rejected; valid controls PASS)\n");
}

// ---------------------------------------------------------------------------
// ab_loop shared-loop proof (mock driver). Runs the EXACT production block
// loop (src/ab_loop.h) with arm A and arm B numerics bit-identical by
// construction, and proves the matched-control trainer-state discipline:
//  (a) DEFECT PROOF (commit 1bd6782 behavior): snapshot/restore as no-ops —
//      only the data RNG resets per block, trainer state persists across
//      blocks — the §8 gate returns ISSUES on params/grads/loss despite
//      bit-identical arms (the gate compared mismatched trainer states, so
//      it could never PASS and real kernel diffs would be indistinguishable
//      from the artifact drift).
//  (b) FIX PROOF: working snapshot/restore — same loop, identical arms —
//      gate PASS (bit identity + speed threshold).
//  (c) CATCH PROOF: working snapshot/restore + a single 1-ulp loss_sum diff
//      injected on one arm-B step — gate ISSUES (real diffs still caught).
// The mock mirrors the CudaModel state that step() mutates (params, m, v,
// adam_step); grads are zeroed before every backward so they need no
// snapshot, exactly as in production.
// ---------------------------------------------------------------------------
struct MockAbDriver {
    std::vector<float> params, m, v, grads;
    int adam_step = 0;
    std::vector<float> snap_params, snap_m, snap_v;
    int snap_adam_step = -1;
    bool snap_valid = false;
    bool match_state = true;  // false = 1bd6782 behavior (no state matching)
    bool inject_ulp = false;  // true = 1-ulp loss_sum diff on one arm-B step
    int ulp_global_step = 7;  // block 1 (arm B), step 2 with the cfg below
    int arm = 0;
    int global_step = 0;
    int num_examples = 8;
    std::vector<int> row_lens = {5, 3, 8, 2, 6, 4, 7, 2};
    Rng rng{12345};
    uint64_t seed_value = 102;
    int B = 1;
    int T = 8;
    std::vector<uint16_t> batch_tokens;
    std::vector<int32_t> batch_lens;
    double fake_now_ms = 0.0;  // arm-A step 10 ms, arm-B step 5 ms (B 2x faster)
    std::string log;

    void init_state() {
        const size_t n = 64;
        params.resize(n);
        m.assign(n, 0.0f);
        v.assign(n, 0.0f);
        grads.assign(n, 0.0f);
        for (size_t i = 0; i < n; i++)
            params[i] = 0.001f * (float)((i * 2654435761u) % 977u) - 0.4f;
        batch_tokens.assign((size_t)B * T, 0);
        batch_lens.assign(B, 0);
    }
    static std::string sha_buf(const std::vector<float>& v) {
        return option_roles_detail::sha256_hex(
            reinterpret_cast<const uint8_t*>(v.data()), v.size() * sizeof(float));
    }
    void set_arm(int a) { arm = a; }
    void snapshot_state() {
        if (!match_state) return;  // 1bd6782 behavior: no trainer-state match
        snap_params = params;
        snap_m = m;
        snap_v = v;
        snap_adam_step = adam_step;
        snap_valid = true;
    }
    void restore_state() {
        if (!match_state) return;
        if (!snap_valid) {
            std::printf("FAIL mock restore without snapshot\n");
            g_fail++;
            return;
        }
        params = snap_params;
        m = snap_m;
        v = snap_v;
        adam_step = snap_adam_step;
    }
    void reset_rng() { rng = Rng(seed_value); }
    void load_batch() {
        const int idx = rng.next_int(num_examples);
        const int len = row_lens[(size_t)idx];
        batch_lens[0] = len;
        for (int t = 0; t < T; t++)
            batch_tokens[(size_t)t] =
                t < len ? (uint16_t)(idx * 31 + t * 7 + 3) : (uint16_t)0;
    }
    long long expected_predicted() const {
        return batch_lens[0] >= 2 ? batch_lens[0] - 1 : 0;
    }
    void zero_grad() { std::fill(grads.begin(), grads.end(), 0.0f); }
    ab_loop::StepOutcome train_batch() {
        // deterministic, param-sensitive forward+backward mock; arm-independent
        double loss = 0.0;
        for (size_t i = 0; i < params.size(); i++) {
            const double w = (double)(batch_tokens[i % batch_tokens.size()] + 1);
            loss += (double)params[i] * w;
            grads[i] = params[i] * (float)w;
        }
        loss /= (double)params.size();
        if (inject_ulp && arm == 1 && global_step == ulp_global_step)
            loss = std::nextafter(loss, 2.0);
        global_step++;
        fake_now_ms += arm == 0 ? 10.0 : 5.0;
        return ab_loop::StepOutcome{loss, expected_predicted()};
    }
    bool allow_zero_predicted() const { return true; }
    void optimizer_step() {
        // mirrors production step(): adam_step++ then m/v/param updates
        adam_step++;
        const float lr = 0.001f;
        for (size_t i = 0; i < params.size(); i++) {
            m[i] = 0.95f * m[i] + grads[i];
            v[i] = 0.99f * v[i] + grads[i] * grads[i];
            params[i] -= lr * m[i] / (1e-8f + std::sqrt(v[i]));
        }
    }
    // Lead review efe1c3b finding 1: mock never triggers late errors.
    bool has_late_error() const { return false; }
    double now_ms() const { return fake_now_ms; }
    double elapsed_sec() const { return fake_now_ms / 1000.0; }
    void dump_grads(int blk, int a) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "AB_DUMP %d %d grads %s\n", blk, a,
                      sha_buf(grads).c_str());
        log += buf;
    }
    void dump_params(int blk, int a) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "AB_DUMP %d %d params %s\n", blk, a,
                      sha_buf(params).c_str());
        log += buf;
    }
    void log_block(int blk, int a, const ab_plan::Config& cfg) {
        char buf[160];
        std::snprintf(buf, sizeof(buf),
                      "AB_BLOCK %d %d rng_seed=%llu warmup=%d measured=%d\n", blk, a,
                      (unsigned long long)cfg.rng_seed, cfg.warmup, cfg.measured);
        log += buf;
    }
    void log_step(int blk, int a, int s, bool measured,
                  const ab_loop::StepOutcome& r, double ms) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "AB_STEP %d %d %d %d loss_sum=%.17g predicted=%lld ms=%.3f\n",
                      blk, a, s, measured ? 1 : 0, r.loss_sum, r.predicted, ms);
        log += buf;
    }
    void log_block_end(int blk, int a, double median_ms, int n) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "AB_BLOCK_END %d %d median_ms=%.3f n=%d\n",
                      blk, a, median_ms, n);
        log += buf;
    }
    void log_abort(int blk, const char* reason) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "AB_ABORT block=%d reason=%s\n", blk, reason);
        log += buf;
    }
    void log_pred_mismatch(long long model_predicted, long long driver_expected) {
        std::printf("FAIL unexpected predicted-count mismatch model=%lld driver=%lld\n",
                    model_predicted, driver_expected);
        g_fail++;
    }
    void log_done(int total_blocks) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "AB_DONE blocks=%d arms=2\n", total_blocks);
        log += buf;
    }
};

static void test_ab_loop_state_matching() {
    ab_plan::Config cfg;
    cfg.blocks_per_arm = 3;
    cfg.warmup = 2;
    cfg.measured = 3;
    cfg.rng_seed = 102;

    // (a) DEFECT PROOF — 1bd6782 behavior: no trainer-state snapshot/restore.
    {
        MockAbDriver d;
        d.match_state = false;
        d.init_state();
        const int rc = ab_loop::run(d, cfg, 1e9);
        CHECK(rc == 0, "defect-proof rc");
        const ab_compare::Verdict v = eval_string(d.log, cfg);
        CHECK(!v.bit_ok,
              "DEFECT PROOF: unmatched trainer state -> gate ISSUES despite bit-identical arms");
        bool saw_params = false, saw_grads = false, saw_loss = false;
        for (const auto& f : v.failures) {
            if (f.find("params_sha256 differ") != std::string::npos) saw_params = true;
            if (f.find("grads_sha256 differ") != std::string::npos) saw_grads = true;
            if (f.find("loss/predicted differ") != std::string::npos) saw_loss = true;
        }
        CHECK(saw_params && saw_grads && saw_loss,
              "DEFECT PROOF: artifact diffs span params+grads+loss");
        std::printf("PASS ab_loop DEFECT proof (1bd6782 no-state-match -> ISSUES with "
                    "identical arms; failures=%zu)\n",
                    v.failures.size());
    }
    // (b) FIX PROOF — matched trainer state, identical arms -> gate PASS.
    {
        MockAbDriver d;
        d.match_state = true;
        d.init_state();
        const int rc = ab_loop::run(d, cfg, 1e9);
        CHECK(rc == 0, "fix-proof rc");
        const ab_compare::Verdict v = eval_string(d.log, cfg);
        CHECK(v.bit_ok && v.speed_ok && v.failures.empty(),
              "FIX PROOF: matched trainer state -> gate PASS with identical arms");
        std::printf("PASS ab_loop FIX proof (matched state -> PASS; A_median=%.3f "
                    "B_median=%.3f)\n",
                    v.a_median, v.b_median);
    }
    // (c) CATCH PROOF — matched state + one 1-ulp arm-B loss diff -> ISSUES.
    {
        MockAbDriver d;
        d.match_state = true;
        d.inject_ulp = true;
        d.init_state();
        const int rc = ab_loop::run(d, cfg, 1e9);
        CHECK(rc == 0, "catch-proof rc");
        const ab_compare::Verdict v = eval_string(d.log, cfg);
        CHECK(!v.bit_ok && v.speed_ok,
              "CATCH PROOF: single 1-ulp arm-B loss diff -> ISSUES (speed still PASS)");
        std::printf("PASS ab_loop CATCH proof (1-ulp diff still caught; failures=%zu)\n",
                    v.failures.size());
    }
}

int main() {
    test_sha256();
    test_plan();
    test_compare();
    test_gate_hardening();
    test_gate_b2();
    test_gate_numeric();
    test_ab_loop_state_matching();
    std::printf("AB_PACKET_CPU_TEST %s failures=%d\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
