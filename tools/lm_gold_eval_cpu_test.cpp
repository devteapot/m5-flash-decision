// Hermetic CPU proof suite for the LM-path runtime integration (pod-lmpath-
// kernel, lead integration GO private/lead-lmpath-eval-v1/INTEGRATION-PACKET-
// GO-20261228.md SHA 8c083bf96e0ca561f1a0b26471e6588b515cf542ef6f8dd39696144e35d915e4,
// base 2619cac006a30f6b0e08ae890e5dfda66b8618df which is the R6-primitive PASS
// commit reviewed by reviewer-lmpath-2).
//
// Host-only: no CUDA compiler, GPU, provider, pool, or device execution. The
// dedicated driver (src/lm_gold_eval.cpp) cannot RUN here (no CPU fallback by
// design); this suite pins everything host-testable:
//   [A] lm_emit::EmissionBuffer: strictly-ascending (row,t) append contract,
//       fail-closed on duplicate/misordered/negative/non-finite records;
//       exact file-image format (magic "M5LPEMIT1" + u64 LE count + 12-byte
//       LE records row,t,lp) pinned byte-for-byte; count().
//   [B] Cross-language format pin: with --emit-sample PATH, writes a
//       deterministic sample emission file that the Python integration suite
//       parses and compares value-for-value (writer/reader agreement).
//   [C] Default-off identity vs base 2619cac: pinned SHA-256 constants
//       (re-computed at clean 2619cac BEFORE the integration change; identical
//       to the cef509c pins the R6 review verified 17/17) for parameter
//       layout, checkpoint bytes, host init draws, build_lm_positions list,
//       per-position CE values, and reference loss — plus ModelConfig
//       field-defaults (lm_emit_gold_logprobs == 0).
//   [D] The R6 primitive entry is untouched: base-class virtual still throws
//       on a decision-only stub; existing lm_emit helpers unchanged in
//       behavior (ce_to_gold_lp bit-exactness re-pinned).
//
// Build: g++ -std=c++17 -O1 -Wall -Wextra -Werror -I.
//          tools/lm_gold_eval_cpu_test.cpp -o /tmp/lm_gold_eval_cpu_test
// Run:   /tmp/lm_gold_eval_cpu_test [--emit-sample PATH]

#include "src/lm_head.h"
#include "src/lm_data.h"
#include "src/lm_emit.h"
#include "src/model.h"
#include "src/param_init.h"
#include "src/option_roles.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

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

static std::string sha_bytes(const void* data, size_t n) {
    return option_roles_detail::sha256_hex((const uint8_t*)data, n);
}

static void append_i32(std::vector<uint8_t>& out, int32_t v) {
    for (int i = 0; i < 4; i++) out.push_back((uint8_t)((v >> (8 * i)) & 0xff));
}

static std::string layout_sha(const param_init::Layout& lay) {
    std::vector<uint8_t> buf;
    append_i32(buf, lay.off_tok_emb);
    auto app_vec = [&](const std::vector<int>& v) {
        append_i32(buf, (int32_t)v.size());
        for (int x : v) append_i32(buf, x);
    };
    app_vec(lay.off_ln1); app_vec(lay.off_q); app_vec(lay.off_k); app_vec(lay.off_v);
    app_vec(lay.off_out); app_vec(lay.off_ln2); app_vec(lay.off_gate);
    app_vec(lay.off_up); app_vec(lay.off_down);
    append_i32(buf, lay.off_ln_final); append_i32(buf, lay.off_head);
    append_i32(buf, lay.off_mu); append_i32(buf, lay.off_tau);
    append_i32(buf, lay.off_ssm_wdown); append_i32(buf, lay.off_ssm_Ud);
    append_i32(buf, lay.off_ssm_Ub); append_i32(buf, lay.off_ssm_Uc);
    app_vec(lay.off_ssm_A); app_vec(lay.off_ssm_D);
    append_i32(buf, lay.off_lm_head);
    append_i32(buf, lay.num_params);
    return sha_bytes(buf.data(), buf.size());
}

// Base pins re-computed at clean 2619cac (== the cef509c pins verified 17/17
// by reviewer-lmpath-2; re-verified locally at 2619cac before this change).
static const char* kBaseLayoutLm0Sha =
    "4bfd7efc0b06ba47ae598dbd951f369c5bea6faf962c23d68fc2fa89406c7423";
static const char* kBaseCkptLm0Sha =
    "7d1ee8740d228e32dea58da2e03ae26c73e19998617fc0284231e427f5ad4ab3";
static const char* kBaseInitLm0Sha =
    "4db8202eee485228f1b90563b76306d81634aa75601c6694282f626c9586da95";
static const char* kBaseLayoutLm1Sha =
    "601b11778132b8c9212d329a2d0bfcf7e924358353a38e7822cf60fc817fa931";
static const char* kBaseCkptLm1Sha =
    "9ed61c072806ad5841627d8bac7096f3769ac560f6dc33f2e73f0ce9d4b8fe75";
static const char* kBaseInitLm1Sha =
    "d599e652b7cc50d2b642b6c75d109c52dd03e8680836a27e95726936f310173c";
static const char* kBasePositionsSha =
    "ecb2676a549c08682bafb40430cc2782e183f2f0cec402f13e39574a21b209fe";
static const char* kBaseCeSha =
    "fa124616869efff44c5ee47b7035974c820afc98d84e554d89490b6de2e0d2bb";
static const char* kBaseRefLossBitsSha =
    "6af36d06152bcfc1fc405d0f5bd7cf9b163e607cfcd07aa24feeb5d831547edb";

class StubModel : public Model {
public:
    void init(const ModelConfig&, uint64_t) override {}
    BatchResult train_batch(const uint16_t*, const int32_t*, const int32_t*,
                            const float*, int, int) override {
        return BatchResult{};
    }
    void eval_probs(const uint16_t*, const int32_t*, const int32_t*, int, int,
                    float*) override {}
    void zero_grad() override {}
    void step(float) override {}
    void save(const std::string&) const override {}
    void load(const std::string&) override {}
    std::string device_name() const override { return "stub"; }
    float peak_memory_mb() const override { return 0.0f; }
};

int main(int argc, char** argv) {
    std::string sample_path;
    for (int i = 1; i < argc; i++) {
        if (std::string(argv[i]) == "--emit-sample" && i + 1 < argc)
            sample_path = argv[++i];
    }

    // ------------------------------------------------------------------
    // [A] EmissionBuffer contract
    // ------------------------------------------------------------------
    {
        lm_emit::EmissionBuffer eb;
        check(eb.count() == 0, "A: empty buffer count 0");
        eb.append(0, 0, -1.5f);
        eb.append(0, 1, -0.25f);
        eb.append(0, 2, 0.0f);
        eb.append(1, 0, -3.25f);
        eb.append(2, 5, -7.0f);
        check(eb.count() == 5, "A: count after 5 appends");
        // duplicate (row,t)
        check(throws([&] { lm_emit::EmissionBuffer x; x.append(0, 0, -1.0f);
                           x.append(0, 0, -2.0f); }),
              "A: duplicate (row,t) fails closed");
        // misordered t within row
        check(throws([&] { lm_emit::EmissionBuffer x; x.append(0, 2, -1.0f);
                           x.append(0, 1, -2.0f); }),
              "A: descending t fails closed");
        // misordered row
        check(throws([&] { lm_emit::EmissionBuffer x; x.append(1, 0, -1.0f);
                           x.append(0, 0, -2.0f); }),
              "A: descending row fails closed");
        // negative row / t
        check(throws([&] { lm_emit::EmissionBuffer x; x.append(-1, 0, -1.0f); }),
              "A: negative row fails closed");
        check(throws([&] { lm_emit::EmissionBuffer x; x.append(0, -1, -1.0f); }),
              "A: negative t fails closed");
        // non-finite lp
        const float nan_v = std::nanf("");
        const float inf_v = INFINITY;
        check(throws([&] { lm_emit::EmissionBuffer x; x.append(0, 0, nan_v); }),
              "A: NaN lp fails closed");
        check(throws([&] { lm_emit::EmissionBuffer x; x.append(0, 0, inf_v); }),
              "A: +Inf lp fails closed");
        check(throws([&] { lm_emit::EmissionBuffer x; x.append(0, 0, -inf_v); }),
              "A: -Inf lp fails closed");

        // exact file image: magic + u64 LE count + LE records
        const std::vector<uint8_t> img = eb.bytes();
        check(img.size() == lm_emit::kEmissionHeaderBytes +
                               5 * lm_emit::kEmissionRecordBytes,
              "A: image size == header + 5 records");
        check(std::memcmp(img.data(), "M5LPEMIT1", 9) == 0, "A: magic bytes");
        uint64_t count = 0;
        std::memcpy(&count, img.data() + 9, 8);
        check(count == 5, "A: u64 LE count == 5");
        // record 0: row=0, t=0, lp=-1.5f
        int32_t r0, t0;
        float lp0;
        std::memcpy(&r0, img.data() + 17, 4);
        std::memcpy(&t0, img.data() + 21, 4);
        std::memcpy(&lp0, img.data() + 25, 4);
        check(r0 == 0 && t0 == 0 && lp0 == -1.5f, "A: record 0 layout/values");
        // record 4: row=2, t=5, lp=-7.0f (offset 17 + 4*12)
        int32_t r4, t4;
        float lp4;
        std::memcpy(&r4, img.data() + 17 + 4 * 12, 4);
        std::memcpy(&t4, img.data() + 21 + 4 * 12, 4);
        std::memcpy(&lp4, img.data() + 25 + 4 * 12, 4);
        check(r4 == 2 && t4 == 5 && lp4 == -7.0f, "A: record 4 layout/values");
        // lp bits are the exact fp32 bits (no reformatting)
        uint32_t bits;
        std::memcpy(&bits, img.data() + 25, 4);
        float expect = -1.5f;
        uint32_t ebits;
        std::memcpy(&ebits, &expect, 4);
        check(bits == ebits, "A: lp stored as exact fp32 bits");
    }

    // ------------------------------------------------------------------
    // [B] cross-language sample emission file
    // ------------------------------------------------------------------
    if (!sample_path.empty()) {
        // Deterministic sample: 3 rows with lens {4, 3, 5} -> positions
        // t in [0, len-2]; lp = -(0.5 + 0.25*t + 0.125*row) (exact fp32).
        const int lens[3] = {4, 3, 5};
        lm_emit::EmissionBuffer eb;
        for (int row = 0; row < 3; row++)
            for (int t = 0; t < lens[row] - 1; t++)
                eb.append(row, t, -(0.5f + 0.25f * (float)t + 0.125f * (float)row));
        const std::vector<uint8_t> img = eb.bytes();
        int fd = ::open(sample_path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
        check(fd >= 0, "B: sample file create (O_EXCL)");
        size_t off = 0;
        while (off < img.size()) {
            ssize_t n = ::write(fd, img.data() + off, img.size() - off);
            check(n > 0, "B: sample write");
            off += (size_t)n;
        }
        ::close(fd);
        ::chmod(sample_path.c_str(), 0600);
        std::printf("SAMPLE_EMIT_OK path=%s records=%llu sha256=%s\n",
                    sample_path.c_str(), (unsigned long long)eb.count(),
                    sha_bytes(img.data(), img.size()).c_str());
    }

    // ------------------------------------------------------------------
    // [C] default-off identity vs base 2619cac
    // ------------------------------------------------------------------
    {
        ModelConfig def_cfg;
        check(def_cfg.lm_emit_gold_logprobs == 0,
              "C: lm_emit_gold_logprobs field-default 0");
        check(def_cfg.lm_mode == 0 && def_cfg.lm_allow_zero_predicted == 0 &&
                  def_cfg.init_batch == 32,
              "C: incumbent field defaults unchanged");

        const int V = 64, d = 16, H = 4, L = 3, ff = 32, T = 32, k_max = 8;
        const std::string role_a = option_roles_detail::sha256_hex("armA-roles");
        const std::string vocab_a = option_roles_detail::sha256_hex("armA-vocab");
        const char* layout_shas[2] = {kBaseLayoutLm0Sha, kBaseLayoutLm1Sha};
        const char* ckpt_shas[2] = {kBaseCkptLm0Sha, kBaseCkptLm1Sha};
        const char* init_shas[2] = {kBaseInitLm0Sha, kBaseInitLm1Sha};
        for (int lm = 0; lm <= 1; lm++) {
            ModelConfig cfg;
            cfg.vocab_size = V; cfg.d_model = d; cfg.n_heads = H;
            cfg.n_layers = L; cfg.d_ff = ff; cfg.max_seq_len = T;
            cfg.k_max = k_max; cfg.pad_id = 0; cfg.unk_id = -1;
            cfg.sep_id = 3; cfg.decide_id = 4; cfg.lm_mode = lm;
            cfg.option_roles.role_image_sha256 = role_a;
            cfg.vocab_sha256 = vocab_a;
            check(cfg.lm_emit_gold_logprobs == 0, "C: opt-in flag stays 0");

            const param_init::Layout lay = param_init::compute_layout(cfg);
            check(layout_sha(lay) == layout_shas[lm],
                  "C: layout SHA identical to 2619cac base (lm_mode=" +
                      std::to_string(lm) + ")");
            const auto ctx = checkpoint_context_from_config(cfg, (uint64_t)lay.num_params);
            std::vector<float> payload((size_t)lay.num_params);
            Rng rng(77);
            for (auto& x : payload) x = rng.next_normal();
            const auto bytes = option_roles_detail::encode_checkpoint(
                ctx, payload.data(), payload.size() * sizeof(float));
            check(sha_bytes(bytes.data(), bytes.size()) == ckpt_shas[lm],
                  "C: checkpoint bytes identical to 2619cac base (lm_mode=" +
                      std::to_string(lm) + ")");
            std::vector<float> hp;
            param_init::fill_host_params(cfg, lay, 12345, hp);
            check(sha_bytes(hp.data(), hp.size() * sizeof(float)) == init_shas[lm],
                  "C: host init draws identical to 2619cac base (lm_mode=" +
                      std::to_string(lm) + ")");
        }

        const int B = 3, T2 = 8;
        const int32_t lens[B] = {8, 5, 3};
        std::vector<uint16_t> tokens((size_t)B * T2, 0);
        for (int b = 0; b < B; b++)
            for (int t = 0; t < T2; t++)
                tokens[(size_t)b * T2 + t] =
                    (t < lens[b]) ? (uint16_t)(5 + ((b * 7 + t * 3 + 1) % 50)) : 0;
        std::vector<float> Hh((size_t)B * T2 * d), W((size_t)d * V);
        Rng rh(999);
        for (auto& x : Hh) x = rh.next_normal() * 0.5f;
        Rng rw(777);
        for (auto& x : W) x = rw.next_normal() * 0.1f;

        std::vector<int32_t> positions;
        lm_data::build_lm_positions(tokens.data(), lens, B, T2, V, 0, -1, positions);
        check(sha_bytes(positions.data(), positions.size() * sizeof(int32_t)) ==
                  kBasePositionsSha,
              "C: build_lm_positions list identical to 2619cac base");

        std::vector<float> ces;
        std::vector<float> logits((size_t)V);
        for (size_t gi = 0; gi < positions.size(); gi++) {
            const int p = positions[gi];
            const int label = (int)tokens[(size_t)p + 1];
            const float* h = Hh.data() + (size_t)p * d;
            lm_head::logits_row(h, W.data(), d, V, logits.data());
            const float lse = lm_head::log_sum_exp(logits.data(), V);
            ces.push_back(lse - logits[label]);
        }
        check(sha_bytes(ces.data(), ces.size() * sizeof(float)) == kBaseCeSha,
              "C: per-position CE identical to 2619cac base");
        const auto ref = lm_head::reference(Hh.data(), B, T2, d, W.data(), V,
                                            tokens.data(), lens, 0, -1);
        check(sha_bytes(&ref.loss, sizeof(double)) == kBaseRefLossBitsSha,
              "C: reference loss bits identical to 2619cac base");
    }

    // ------------------------------------------------------------------
    // [D] R6 primitive untouched
    // ------------------------------------------------------------------
    {
        StubModel stub;
        const uint16_t tokens[4] = {5, 6, 7, 8};
        const int32_t lens[1] = {4};
        check(throws([&] { stub.eval_lm_gold_logprobs(tokens, lens, 1, 4); }),
              "D: base-class eval_lm_gold_logprobs still throws");
        check(throws([&] { stub.eval_lm_nll(tokens, lens, 1, 4); }),
              "D: base-class eval_lm_nll still throws");
        // existing helper behavior unchanged
        const float ce[3] = {1.5f, -0.25f, 2.0f};
        std::vector<float> lp;
        lm_emit::ce_to_gold_lp(ce, 3, lp);
        check(lp.size() == 3 && lp[0] == -1.5f && lp[1] == 0.25f && lp[2] == -2.0f,
              "D: ce_to_gold_lp behavior unchanged");
        const float nan_v = std::nanf("");
        check(throws([&] { std::vector<float> o; lm_emit::ce_to_gold_lp(&nan_v, 1, o); }),
              "D: ce_to_gold_lp non-finite fail-closed unchanged");
    }

    std::cout << "LM_GOLD_EVAL_CPU_TEST_OK checks=" << checks << "\n";
    return 0;
}
