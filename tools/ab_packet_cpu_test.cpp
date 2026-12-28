// pod-throughput A/B packet — CPU test suite for the host-side packet code
// (ab_plan.h, ab_compare.h, and the repo's own option_roles_detail::Sha256
// used by the bit-counter dumps). Host-only; no CUDA, no GPU.
// Build: g++ -O2 -std=c++17 -I . -I src tools/ab_packet_cpu_test.cpp -o /tmp/ab_packet_test
// Run:   /tmp/ab_packet_test   (exit 0 = PASS)

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "src/common.h"
#include "src/option_roles.h"
#include "ab_compare.h"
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

// Build a synthetic ABAB log for gate tests. bit_ok controls whether the B
// arm matches A bit-for-bit; b_fast controls the timing ratio.
static std::string make_log(bool bit_ok, double a_ms, double b_ms, int blocks = 2,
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
    return log;
}

static ab_compare::Verdict eval_string(const std::string& log, ab_plan::Config cfg,
                                       bool expect_parse_ok = true) {
    ab_compare::Log parsed;
    std::string err;
    const bool ok = ab_compare::parse(log, parsed, err);
    CHECK(ok == expect_parse_ok, "parse ok flag");
    if (!ok) {
        std::printf("  parse err: %s\n", err.c_str());
        return ab_compare::Verdict{};
    }
    return ab_compare::evaluate(parsed, cfg);
}

static void test_compare() {
    ab_plan::Config cfg;
    cfg.blocks_per_arm = 2;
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
        log.replace(pos, needle.size(), "AB_DUMP 1 1 params zzzz");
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
    // 7) garbage line -> parse error
    {
        ab_compare::Log parsed;
        std::string err;
        CHECK(!ab_compare::parse("AB_STEP x y z\n", parsed, err), "bad line rejected");
    }
    std::printf("PASS ab_compare gate\n");
}

int main() {
    test_sha256();
    test_plan();
    test_compare();
    std::printf("AB_PACKET_CPU_TEST %s failures=%d\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
