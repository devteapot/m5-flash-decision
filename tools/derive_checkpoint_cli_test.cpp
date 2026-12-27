// tools/derive_checkpoint_cli_test.cpp — hermetic CPU proofs for the Arm E
// derive_checkpoint CLI (seat pod-readout-derive, base ecadd1c).
//
// Proves, at BOTH the synthetic d128 geometry (V=49/H4/L4/F512/k_max=8) and
// the real D256/H8/L4/F1024 geometry (source soup
// private/lead-cross-ts-v1/soup-cross-u-w-50.bin, SHA
// 753a78c50b085cf82a17a237b9ff4ea48be1798bfaa1586624318b00abdc6c70):
//
//   P1  deterministic repeated derivation (byte-identical output, seed 42)
//   P2  incumbent-prefix byte copy (derived prefix == source params bit-exact)
//   P3  dedicated-stream tail init (tail == draw_iterative_params(Rng(42));
//       tail != from-scratch fill tail: distinct stream position)
//   P4  V2 re-encode/identity (derived decodes under target V2 ctx, fails
//       under source ctx; re-encode byte-identical; identities differ)
//   P5  geometry-specific parameter deltas (d128 R3 exactly +12672;
//       D256 R3 exactly +25344)
//   P6  fail-closed negatives: wrong geometry / layout / identity / mode,
//       truncated/corrupted source, O_EXCL output — all exit nonzero
//
// Part A proves P1–P5 in-process via src/iterative_readout.h directly.
// Part B proves the CLI binary end-to-end (subprocess): same outputs, plus
// the P6 fail-closed exit codes.
//
// Usage:
//   derive_checkpoint_cli_test <cli-binary> [soup-bin]
// If soup-bin is given, the D256/H8/L4/F1024 proofs run against it.
//
// Build: g++ -std=c++17 -O1 -g -Wall -Wextra -I. -o /tmp/derive_cli_test tools/derive_checkpoint_cli_test.cpp

#include "src/model.h"
#include "src/param_init.h"
#include "src/iterative_readout.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(cond, msg) do { \
    g_checks++; \
    if (!(cond)) { g_failures++; \
        std::printf("FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); } \
} while (0)

// ---- D256/H8/L4/F1024 pinned identity (private/lead-cross-ts-v1/WAVE.md) ----#
static const char* kD256VocabSha =
    "7622e1e37e30d1866d3b4536a9e6c6d796791856522789dac5a9407e5799bdac";
static const char* kD256RoleSha =
    "05480afe1612f4204386d5dae0e01135c4e5668c51a2c078413bc782725ec10a";
static const char* kD256SoupSha =
    "753a78c50b085cf82a17a237b9ff4ea48be1798bfaa1586624318b00abdc6c70";
static const char* kD256LayoutShaR0 =
    "9bb4e46913aff7e09b95a1c8f01bf39765079812405ec0c69135876d251733fa";
static const char* kD256IdentityR0 =
    "45219d24ce885299a3b7081e2e441832880925c5b5b93726b3e1ca9105fa6cfa";
static const uint64_t kDeriveSeed = 42;

struct Geometry {
    const char* tag;
    int vocab_size, d_model, n_heads, n_layers, d_ff, k_max;
    std::string vocab_sha, role_sha;
    int expected_delta;  // 3*d*ITER_RB + R*d at R=3
};

static ModelConfig make_cfg(const Geometry& g, int iterative_R) {
    ModelConfig cfg;
    cfg.vocab_size = g.vocab_size;
    cfg.d_model = g.d_model;
    cfg.n_heads = g.n_heads;
    cfg.n_layers = g.n_layers;
    cfg.d_ff = g.d_ff;
    cfg.k_max = g.k_max;
    cfg.max_seq_len = 256;
    cfg.pad_id = 0;
    cfg.sep_id = 1;
    cfg.decide_id = 2;
    cfg.vocab_sha256 = g.vocab_sha;
    cfg.option_roles.role_image_sha256 = g.role_sha;
    cfg.a1_pool = 1;
    cfg.a1_iterative = iterative_R;
    return cfg;
}

// ---- Part A: in-process property proofs via the production header ----#

struct DerivedFixture {
    Geometry geo;
    ModelConfig cfg0, cfg3;
    param_init::Layout lay0, lay3;
    option_roles_detail::CheckpointContext ctx0, ctx3;
    std::vector<uint8_t> src_bytes;
    std::vector<float> src_params;
    iterative_readout::DeriveResult res;
};

static DerivedFixture make_fixture(const Geometry& g,
                                   const std::vector<uint8_t>* real_source) {
    DerivedFixture f;
    f.geo = g;
    f.cfg0 = make_cfg(g, 0);
    f.cfg3 = make_cfg(g, 3);
    f.lay0 = param_init::compute_layout(f.cfg0);
    f.lay3 = param_init::compute_layout(f.cfg3);
    f.ctx0 = param_init::checkpoint_context_from_layout(f.cfg0, f.lay0);
    f.ctx3 = param_init::checkpoint_context_from_layout(f.cfg3, f.lay3);
    if (real_source) {
        f.src_bytes = *real_source;
        const auto payload = option_roles_detail::decode_checkpoint(f.src_bytes, f.ctx0);
        const float* p = (const float*)payload.data;
        f.src_params.assign(p, p + f.lay0.num_params);
    } else {
        param_init::fill_host_params(f.cfg0, f.lay0, 123, f.src_params);
        f.src_bytes = option_roles_detail::encode_checkpoint(
            f.ctx0, f.src_params.data(), (size_t)f.lay0.num_params * sizeof(float));
    }
    f.res = iterative_readout::derive_checkpoint(f.src_bytes, f.ctx0, f.cfg3, kDeriveSeed);
    return f;
}

static void prove_properties(const DerivedFixture& f) {
    const char* tag = f.geo.tag;
    char msg[256];

    // P5: geometry-specific parameter delta.
    std::snprintf(msg, sizeof msg, "%s P5 delta == expected", tag);
    CHECK(f.lay3.num_params - f.lay0.num_params == f.geo.expected_delta, msg);
    std::snprintf(msg, sizeof msg, "%s P5 result delta matches layout", tag);
    CHECK((int)(f.res.num_params_tgt - f.res.num_params_src) == f.geo.expected_delta, msg);
    std::snprintf(msg, sizeof msg, "%s P5 fresh_tail_floats == delta", tag);
    CHECK((int)f.res.fresh_tail_floats == f.geo.expected_delta, msg);
    std::snprintf(msg, sizeof msg, "%s P5 copied_prefix == src num_params", tag);
    CHECK(f.res.copied_prefix_floats == (uint64_t)f.lay0.num_params, msg);

    // P1: deterministic repeated derivation (byte-identical).
    const auto res2 = iterative_readout::derive_checkpoint(
        f.src_bytes, f.ctx0, f.cfg3, kDeriveSeed);
    std::snprintf(msg, sizeof msg, "%s P1 deterministic repeat byte-identical", tag);
    CHECK(f.res.bytes == res2.bytes, msg);

    // Decode the derived checkpoint under the target context.
    const auto payload = option_roles_detail::decode_checkpoint(f.res.bytes, f.ctx3);
    const float* tp = (const float*)payload.data;

    // P2: incumbent-prefix byte copy.
    std::snprintf(msg, sizeof msg, "%s P2 incumbent prefix bit-exact", tag);
    CHECK(std::memcmp(tp, f.src_params.data(),
                      (size_t)f.lay0.num_params * sizeof(float)) == 0, msg);

    // P3: dedicated-stream tail init == draw_iterative_params(Rng(42)).
    std::vector<float> tail_expect(f.geo.expected_delta);
    { Rng rng(kDeriveSeed);
      param_init::draw_iterative_params(rng, tail_expect.data(),
                                        f.geo.d_model, 3); }
    std::snprintf(msg, sizeof msg, "%s P3 tail == dedicated-stream Rng(42) draw", tag);
    CHECK(std::memcmp(tp + f.lay3.off_it_W1, tail_expect.data(),
                      tail_expect.size() * sizeof(float)) == 0, msg);
    // P3b: the derived tail is NOT the from-scratch fill tail (dedicated
    // stream position differs from the incumbent-continued stream).
    std::vector<float> scratch_fill;
    param_init::fill_host_params(f.cfg3, f.lay3, 123, scratch_fill);
    std::snprintf(msg, sizeof msg, "%s P3b tail != from-scratch fill tail", tag);
    CHECK(std::memcmp(tp + f.lay3.off_it_W1,
                      scratch_fill.data() + f.lay3.off_it_W1,
                      tail_expect.size() * sizeof(float)) != 0, msg);
    // P3c: tail is non-zero (fresh init actually happened).
    bool tail_nonzero = false;
    for (int i = f.lay3.off_it_W1; i < f.lay3.num_params; i++)
        if (tp[i] != 0.0f) tail_nonzero = true;
    std::snprintf(msg, sizeof msg, "%s P3c tail non-zero", tag);
    CHECK(tail_nonzero, msg);

    // P4: V2 re-encode/identity.
    std::snprintf(msg, sizeof msg, "%s P4 derived decodes under target V2 ctx", tag);
    CHECK(iterative_readout::derived_decode_status(f.res.bytes, f.ctx3), msg);
    std::snprintf(msg, sizeof msg, "%s P4 derived FAILS under source ctx", tag);
    CHECK(!iterative_readout::derived_decode_status(f.res.bytes, f.ctx0), msg);
    std::snprintf(msg, sizeof msg, "%s P4 source still decodes under source ctx", tag);
    CHECK(iterative_readout::derived_decode_status(f.src_bytes, f.ctx0), msg);
    std::snprintf(msg, sizeof msg, "%s P4 source FAILS under target ctx", tag);
    CHECK(!iterative_readout::derived_decode_status(f.src_bytes, f.ctx3), msg);
    std::snprintf(msg, sizeof msg, "%s P4 identities differ", tag);
    CHECK(f.res.source_identity != f.res.target_identity, msg);
    std::snprintf(msg, sizeof msg, "%s P4 layout SHAs differ", tag);
    CHECK(f.res.source_layout_sha != f.res.target_layout_sha, msg);
    // V2 re-encode byte-identity.
    const auto reenc = option_roles_detail::encode_checkpoint(
        f.ctx3, payload.data, payload.size);
    std::snprintf(msg, sizeof msg, "%s P4 V2 re-encode byte-identical", tag);
    CHECK(reenc == f.res.bytes, msg);
    // V2 magic check.
    std::snprintf(msg, sizeof msg, "%s P4 derived has M5CKPT2 magic", tag);
    CHECK(f.res.bytes.size() > 8 &&
          std::memcmp(f.res.bytes.data(), "M5CKPT2", 7) == 0, msg);
}

// ---- Part B: CLI subprocess proofs ----#

static std::string g_cli_binary;
static std::string g_workdir;

static int run_cli(const std::string& args, std::string* stdout_out,
                   std::string* stderr_out) {
    const std::string out_path = g_workdir + "/cli_stdout.txt";
    const std::string err_path = g_workdir + "/cli_stderr.txt";
    const std::string cmd = g_cli_binary + " " + args +
        " >" + out_path + " 2>" + err_path;
    const int rc = std::system(cmd.c_str());
    int exit_code = -1;
    if (WIFEXITED(rc)) exit_code = WEXITSTATUS(rc);
    if (stdout_out) {
        stdout_out->clear();
        FILE* f = std::fopen(out_path.c_str(), "rb");
        if (f) {
            char buf[4096];
            size_t n;
            while ((n = std::fread(buf, 1, sizeof buf, f)) > 0)
                stdout_out->append(buf, n);
            std::fclose(f);
        }
    }
    if (stderr_out) {
        stderr_out->clear();
        FILE* f = std::fopen(err_path.c_str(), "rb");
        if (f) {
            char buf[4096];
            size_t n;
            while ((n = std::fread(buf, 1, sizeof buf, f)) > 0)
                stderr_out->append(buf, n);
            std::fclose(f);
        }
    }
    return exit_code;
}

static std::string cli_args_for(const Geometry& g, const std::string& src,
                                const std::string& out) {
    return "--vocab-size " + std::to_string(g.vocab_size) +
           " --vocab-sha256 " + g.vocab_sha +
           " --role-image-sha256 " + g.role_sha +
           " --k-max " + std::to_string(g.k_max) +
           " --d-model " + std::to_string(g.d_model) +
           " --n-heads " + std::to_string(g.n_heads) +
           " --n-layers " + std::to_string(g.n_layers) +
           " --d-ff " + std::to_string(g.d_ff) +
           " --source " + src + " --out " + out;
}

static void write_file_secure(const std::string& path,
                              const std::vector<uint8_t>& bytes) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { std::perror("fopen"); std::exit(2); }
    if (!bytes.empty() &&
        std::fwrite(bytes.data(), 1, bytes.size(), f) != bytes.size()) {
        std::fclose(f); std::exit(2);
    }
    std::fclose(f);
    if (chmod(path.c_str(), 0600) != 0) { std::perror("chmod"); std::exit(2); }
}

static void prove_cli(const DerivedFixture& f, int case_idx) {
    const char* tag = f.geo.tag;
    char msg[256];
    const std::string src_path = g_workdir + "/src_" + tag + ".bin";
    write_file_secure(src_path, f.src_bytes);

    // CLI derive, run 1.
    const std::string out1 = g_workdir + "/cli_out1_" + tag + ".bin";
    std::string cli_stdout, cli_stderr;
    int rc = run_cli(cli_args_for(f.geo, src_path, out1), &cli_stdout, &cli_stderr);
    std::snprintf(msg, sizeof msg, "%s CLI exit 0 (stderr: %s)", tag, cli_stderr.c_str());
    CHECK(rc == 0, msg);
    std::snprintf(msg, sizeof msg, "%s CLI prints DERIVE_OK", tag);
    CHECK(cli_stdout.find("DERIVE_OK") != std::string::npos, msg);

    // CLI output must be byte-identical to the in-process derivation (P1+P4
    // through the CLI boundary).
    const auto cli_bytes = read_bytes(out1);
    std::snprintf(msg, sizeof msg, "%s CLI output == in-process derive bytes", tag);
    CHECK(cli_bytes == f.res.bytes, msg);

    // CLI deterministic repeat: run 2 to a different path, byte-identical.
    const std::string out2 = g_workdir + "/cli_out2_" + tag + ".bin";
    rc = run_cli(cli_args_for(f.geo, src_path, out2), &cli_stdout, &cli_stderr);
    std::snprintf(msg, sizeof msg, "%s CLI repeat exit 0", tag);
    CHECK(rc == 0, msg);
    std::snprintf(msg, sizeof msg, "%s CLI repeat byte-identical (P1 via CLI)", tag);
    CHECK(read_bytes(out2) == cli_bytes, msg);

    // CLI output file mode 0600.
    struct stat st {};
    std::snprintf(msg, sizeof msg, "%s CLI output mode 0600", tag);
    CHECK(lstat(out1.c_str(), &st) == 0 && S_ISREG(st.st_mode) &&
          (st.st_mode & 0777) == 0600, msg);

    // P6 fail-closed negatives through the CLI (each must exit nonzero).
    auto expect_cli_fail = [&](const char* what, const std::string& args) {
        std::string so, se;
        const int rc2 = run_cli(args, &so, &se);
        char m2[256];
        std::snprintf(m2, sizeof m2, "%s CLI fail-closed: %s (rc=%d)", tag, what, rc2);
        CHECK(rc2 != 0, m2);
        std::snprintf(m2, sizeof m2, "%s CLI fail-closed stderr: %s", tag, what);
        CHECK(se.find("DERIVE_FAIL") != std::string::npos, m2);
    };
    const std::string neg_out = g_workdir + "/cli_neg_" + tag + "_";
    int neg_i = 0;
    auto neg_path = [&]() { return neg_out + std::to_string(neg_i++) + ".bin"; };

    // wrong geometry: vocab SHA
    {
        Geometry bad = f.geo; bad.vocab_sha = std::string(64, 'z');
        expect_cli_fail("wrong vocab-sha", cli_args_for(bad, src_path, neg_path()));
    }
    // wrong geometry: role image SHA
    {
        Geometry bad = f.geo; bad.role_sha = std::string(64, 'y');
        expect_cli_fail("wrong role-image-sha", cli_args_for(bad, src_path, neg_path()));
    }
    // wrong geometry: d_model (different layout -> identity mismatch)
    {
        Geometry bad = f.geo; bad.d_model = f.geo.d_model * 2;
        bad.n_heads = f.geo.n_heads * 2; bad.d_ff = f.geo.d_ff * 2;
        expect_cli_fail("wrong d-model geometry", cli_args_for(bad, src_path, neg_path()));
    }
    // wrong geometry: vocab_size
    {
        Geometry bad = f.geo; bad.vocab_size = f.geo.vocab_size + 1;
        expect_cli_fail("wrong vocab-size", cli_args_for(bad, src_path, neg_path()));
    }
    // wrong identity: corrupted source bytes (flip a header byte)
    {
        auto corrupt = f.src_bytes;
        corrupt[20] ^= 0xFF;
        const std::string cpath = g_workdir + "/corrupt_" + tag + ".bin";
        write_file_secure(cpath, corrupt);
        expect_cli_fail("corrupted source identity",
                        cli_args_for(f.geo, cpath, neg_path()));
    }
    // wrong identity: truncated source
    {
        std::vector<uint8_t> trunc(f.src_bytes.begin(), f.src_bytes.end() - 64);
        const std::string tpath = g_workdir + "/trunc_" + tag + ".bin";
        write_file_secure(tpath, trunc);
        expect_cli_fail("truncated source",
                        cli_args_for(f.geo, tpath, neg_path()));
    }
    // wrong layout/mode: feed the DERIVED (R=3) checkpoint back as source
    // (already-iterative source must fail closed)
    {
        const std::string dpath = g_workdir + "/derived_as_src_" + tag + ".bin";
        write_file_secure(dpath, f.res.bytes);
        expect_cli_fail("already-iterative (R=3) source rejected",
                        cli_args_for(f.geo, dpath, neg_path()));
    }
    // O_EXCL: output already exists
    {
        std::string so, se;
        const int rc2 = run_cli(cli_args_for(f.geo, src_path, out1), &so, &se);
        std::snprintf(msg, sizeof msg, "%s CLI O_EXCL existing output rejected", tag);
        CHECK(rc2 != 0, msg);
    }
    (void)case_idx;
}

// ---- mode negatives in-process (wrong target mode must throw) ----#
static void prove_mode_negatives(const DerivedFixture& f) {
    const char* tag = f.geo.tag;
    char msg[256];
    auto expect_throw = [&](const char* what, ModelConfig bad_cfg) {
        bool threw = false;
        try {
            iterative_readout::derive_checkpoint(f.src_bytes, f.ctx0, bad_cfg, kDeriveSeed);
        } catch (const std::exception&) { threw = true; }
        char m2[256];
        std::snprintf(m2, sizeof m2, "%s mode neg: %s", tag, what);
        CHECK(threw, m2);
    };
    { ModelConfig bad = f.cfg3; bad.a1_iterative = 1;
      expect_throw("target R=1 rejected", bad); }
    { ModelConfig bad = f.cfg3; bad.a1_iterative = 2;
      expect_throw("target R=2 rejected", bad); }
    { ModelConfig bad = f.cfg3; bad.a1_iterative = 4;
      expect_throw("target R=4 rejected", bad); }
    { ModelConfig bad = f.cfg3; bad.a1_pool = 0;
      expect_throw("target R=3 without a1_pool rejected", bad); }
    // wrong source context: V1 identity version
    {
        bool threw = false;
        auto bad_ctx = f.ctx0; bad_ctx.identity_version = 1;
        try {
            iterative_readout::derive_checkpoint(f.src_bytes, bad_ctx, f.cfg3, kDeriveSeed);
        } catch (const std::exception&) { threw = true; }
        std::snprintf(msg, sizeof msg, "%s mode neg: V1 source ctx rejected", tag);
        CHECK(threw, msg);
    }
    // wrong source context: layout SHA of the R=3 layout (already-iterative)
    {
        bool threw = false;
        auto bad_ctx = f.ctx0;
        bad_ctx.layout_sha256 = param_init::layout_sha256(f.lay3);
        bad_ctx.num_params = (uint64_t)f.lay3.num_params;
        try {
            iterative_readout::derive_checkpoint(f.src_bytes, bad_ctx, f.cfg3, kDeriveSeed);
        } catch (const std::exception&) { threw = true; }
        std::snprintf(msg, sizeof msg, "%s mode neg: R=3 source layout rejected", tag);
        CHECK(threw, msg);
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <cli-binary> [soup-bin]\n", argv[0]);
        return 2;
    }
    g_cli_binary = argv[1];

    // Work dir must be 0700 for the CLI's secure-output check.
    char tmpl[] = "/tmp/derive-cli-test-XXXXXX";
    const char* wd = mkdtemp(tmpl);
    if (!wd) { std::perror("mkdtemp"); return 2; }
    g_workdir = wd;
    if (chmod(wd, 0700) != 0) { std::perror("chmod"); return 2; }

    // Geometry 1: synthetic d128 (V=49/H4/L4/F512/k_max=8), R=3 delta +12672.
    const Geometry g_d128{
        "d128", 49, 128, 4, 4, 512, 8,
        std::string(64, 'a'), std::string(64, 'b'),
        12672,
    };
    // Geometry 2: real D256/H8/L4/F1024 (soup source), R=3 delta +25344.
    const Geometry g_d256{
        "d256", 16384, 256, 8, 4, 1024, 8,
        kD256VocabSha, kD256RoleSha,
        25344,
    };

    // ---- Part A: in-process proofs at d128 ----
    {
        const DerivedFixture f = make_fixture(g_d128, nullptr);
        prove_properties(f);
        prove_mode_negatives(f);
        // d128 exact envelope pin.
        CHECK(f.lay3.num_params - f.lay0.num_params == 12672,
              "d128 R3 delta exactly +12672");
        prove_cli(f, 0);
    }

    // ---- Part A+B: D256 against the real soup (if provided) ----
    if (argc >= 3) {
        const std::vector<uint8_t> soup = read_bytes(argv[2]);
        CHECK(option_roles_detail::sha256_hex(soup) == kD256SoupSha,
              "d256 soup SHA pin");
        const DerivedFixture f = make_fixture(g_d256, &soup);
        // Pinned R=0 layout/identity from WAVE.md.
        CHECK(param_init::layout_sha256(f.lay0) == kD256LayoutShaR0,
              "d256 R=0 layout SHA pin");
        CHECK(option_roles_detail::checkpoint_identity_sha256(f.ctx0) == kD256IdentityR0,
              "d256 R=0 V2 identity pin");
        CHECK(f.lay0.num_params == 7837952, "d256 R=0 num_params pin");
        prove_properties(f);
        prove_mode_negatives(f);
        prove_cli(f, 1);
    } else {
        std::printf("SKIP d256 soup proofs (no soup path given)\n");
    }

    std::printf("DERIVE_CLI_TEST %s checks=%d failures=%d\n",
                g_failures == 0 ? "OK" : "FAIL", g_checks, g_failures);
    if (g_failures == 0) std::printf("DERIVE_CLI_TEST_OK checks=%d\n", g_checks);
    return g_failures == 0 ? 0 : 1;
}
