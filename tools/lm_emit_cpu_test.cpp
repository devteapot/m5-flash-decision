// Hermetic CPU proof suite for the R6 minimal per-position gold-logprob
// emission (pod-lmpath-kernel, lead GO private/lead-lmpath-eval-v1/
// KERNEL-SEAT-GO-20261228.md SHA e592029cb4f1d4803bf4137609312e2577231c06367eaf1aececf851f2d28be3,
// PREREGISTRATION.md SHA e0197cd3…dba R6, reviewer PACKET-REVIEW-VERDICT.md
// SHA ee10ce3b…6daf observations O1/O2; base cef509c7dc0a0f60868e3e74164728e45a0b92b7).
//
// Host-only: no CUDA compiler, GPU, provider, pool, or device execution. The
// device path is UNCHANGED by R6 (emission reuses eval_lm_nll /
// forward_lm_head_chunks / build_lm_positions); this suite proves the host
// side of the emission contract and the default-off identity vs base.
//
// Covers:
//   [A] lm_emit::ce_to_gold_lp: bit-exact fp32 negation (lp = -CE), fixed
//       ascending order, fail-closed on NaN/+Inf/-Inf, empty input.
//   [B] lm_emit::validate_ascending_positions: strictly-ascending contract,
//       fail-closed on duplicate/descent/negative.
//   [C] lm_emit::decode_position: flat b*T+t <-> (b,t) round-trip, fail-closed.
//   [D] O2 lm_emit::assert_no_unk_gold_in_valid_region: per-arm gate
//       (unk_id=-1 incumbent inert; unk_id=1 nl1 rejects), context position 0
//       covered, self-validating lens fail-closed.
//   [E] build_lm_positions emission contract: strictly ascending flat list,
//       valid (b,t) decode, label boundary t < len-1, PAD/UNK/range label
//       gates, zero-predicted fail-closed unless opt-in.
//   [F] per-arm label-gate differential: identical batch, unk_id=-1 vs 1.
//   [G] DEFAULT-OFF IDENTITY vs base cef509c: pinned SHA-256 constants
//       (computed at the clean base BEFORE the R6 change) for the parameter
//       layout (lm_mode 0/1), checkpoint bytes (encode_checkpoint), host init
//       draws (fill_host_params), the build_lm_positions list, the per-position
//       CE values in kernel arithmetic order, and the lm_head reference loss.
//       Plus ModelConfig field-default lm_emit_gold_logprobs == 0.
//   [H] base-class fail-closed: a decision-only Model stub throws on
//       eval_lm_gold_logprobs (source compatibility preserved).
//   [I] emission-value consistency on a realistic synthetic batch: gold_lp
//       bits == sign-flipped per-position CE bits; double sum of CE ==
//       reference loss * predicted (token-weighted identity).
//
// Build: g++ -std=c++17 -O1 -Wall -Wextra -Werror -I.
//          tools/lm_emit_cpu_test.cpp -o /tmp/lm_emit_cpu_test
// Run:   /tmp/lm_emit_cpu_test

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

// ---------------------------------------------------------------------------
// [G] base-pinned constants (computed at clean base cef509c via the identical
// computation; see evidence base-pins log). Config: V=64 d=16 H=4 L=3 ff=32
// T=32 k_max=8 pad=0 unk=-1 sep=3 decide=4; role/vocab sha of "armA-roles"/
// "armA-vocab"; checkpoint payload Rng(77); init seed 12345; synthetic batch
// B=3 T=8 lens={8,5,3} tokens=5+((b*7+t*3+1)%50) PAD-right 0, H=Rng(999)*0.5,
// W=Rng(777)*0.1.
// ---------------------------------------------------------------------------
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

// Decision-only Model stub: proves the base-class defaults fail closed.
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

int main() {
    // ------------------------------------------------------------------
    // [A] ce_to_gold_lp
    // ------------------------------------------------------------------
    {
        const float ce[5] = {1.5f, -0.25f, 0.0f, 3.25f, -7.0f};
        std::vector<float> lp;
        lm_emit::ce_to_gold_lp(ce, 5, lp);
        check(lp.size() == 5, "A: output size");
        for (int i = 0; i < 5; i++) {
            uint32_t a, b;
            std::memcpy(&a, &lp[i], 4);
            float expect = -ce[i];
            std::memcpy(&b, &expect, 4);
            check(a == b, "A: bit-exact fp32 negation at " + std::to_string(i));
        }
        // fixed order: output[i] corresponds to input[i] (distinct magnitudes)
        check(lp[0] == -1.5f && lp[1] == 0.25f && lp[2] == 0.0f &&
                  lp[3] == -3.25f && lp[4] == 7.0f,
              "A: fixed ascending order preserved");
        // non-finite fail-closed
        const float nan_v = std::nanf("");
        const float pos_inf = INFINITY;
        const float neg_inf = -INFINITY;
        check(throws([&] { std::vector<float> o; lm_emit::ce_to_gold_lp(&nan_v, 1, o); }),
              "A: NaN fails closed");
        check(throws([&] { std::vector<float> o; lm_emit::ce_to_gold_lp(&pos_inf, 1, o); }),
              "A: +Inf fails closed");
        check(throws([&] { std::vector<float> o; lm_emit::ce_to_gold_lp(&neg_inf, 1, o); }),
              "A: -Inf fails closed");
        const float mixed[3] = {1.0f, pos_inf, 2.0f};
        check(throws([&] { std::vector<float> o; lm_emit::ce_to_gold_lp(mixed, 3, o); }),
              "A: non-finite mid-array fails closed");
        // empty input -> empty output (caller gates zero-P fail-closed)
        std::vector<float> empty_out;
        lm_emit::ce_to_gold_lp(nullptr, 0, empty_out);
        check(empty_out.empty(), "A: empty input yields empty output");
    }

    // ------------------------------------------------------------------
    // [B] validate_ascending_positions
    // ------------------------------------------------------------------
    {
        const int32_t ok1[4] = {0, 3, 7, 12};
        lm_emit::validate_ascending_positions(ok1, 4);  // must not throw
        const int32_t ok_single[1] = {5};
        lm_emit::validate_ascending_positions(ok_single, 1);
        lm_emit::validate_ascending_positions(nullptr, 0);
        const int32_t dup[3] = {1, 4, 4};
        check(throws([&] { lm_emit::validate_ascending_positions(dup, 3); }),
              "B: duplicate fails closed");
        const int32_t desc[3] = {1, 5, 3};
        check(throws([&] { lm_emit::validate_ascending_positions(desc, 3); }),
              "B: descent fails closed");
        const int32_t neg[2] = {2, -1};
        check(throws([&] { lm_emit::validate_ascending_positions(neg, 2); }),
              "B: negative fails closed");
    }

    // ------------------------------------------------------------------
    // [C] decode_position
    // ------------------------------------------------------------------
    {
        for (int b = 0; b < 4; b++)
            for (int t = 0; t < 8; t++) {
                int ob = -1, ot = -1;
                lm_emit::decode_position((int32_t)(b * 8 + t), 8, &ob, &ot);
                check(ob == b && ot == t, "C: round-trip b*T+t");
            }
        int ob, ot;
        check(throws([&] { lm_emit::decode_position(-1, 8, &ob, &ot); }),
              "C: negative flat fails closed");
        check(throws([&] { lm_emit::decode_position(0, 0, &ob, &ot); }),
              "C: T<1 fails closed");
    }

    // ------------------------------------------------------------------
    // [D] O2 assert_no_unk_gold_in_valid_region
    // ------------------------------------------------------------------
    {
        const int B = 2, T = 6;
        const int32_t lens[B] = {6, 4};
        // row 0: token 1 (UNK) at context-only position 0; row 1: clean
        uint16_t tokens[B * T] = {
            1, 5, 6, 7, 8, 9,
            5, 6, 7, 8, 0, 0,
        };
        // unk_id = -1 (incumbent arm): INERT even with UNK present
        lm_emit::assert_no_unk_gold_in_valid_region(tokens, lens, B, T, -1);
        check(true, "D: unk_id=-1 inert (incumbent arm design)");
        // unk_id = 1 (nl1 arm): rejects UNK anywhere in the valid region,
        // including the context-only position 0 (a superset of gold positions)
        check(throws([&] {
                  lm_emit::assert_no_unk_gold_in_valid_region(tokens, lens, B, T, 1);
              }),
              "D: unk_id=1 rejects valid-region UNK (context position 0)");
        // UNK at a label position also rejected
        uint16_t tokens2[B * T] = {
            5, 6, 7, 8, 9, 10,
            5, 1, 7, 8, 0, 0,
        };
        check(throws([&] {
                  lm_emit::assert_no_unk_gold_in_valid_region(tokens2, lens, B, T, 1);
              }),
              "D: unk_id=1 rejects UNK at a label position");
        // clean batch passes under the nl1 gate
        uint16_t tokens3[B * T] = {
            5, 6, 7, 8, 9, 10,
            5, 6, 7, 8, 0, 0,
        };
        lm_emit::assert_no_unk_gold_in_valid_region(tokens3, lens, B, T, 1);
        check(true, "D: clean batch passes under unk_id=1");
        // PAD (0) in the valid region is NOT the UNK gate's concern
        uint16_t tokens4[B * T] = {
            5, 0, 7, 8, 9, 10,
            5, 6, 7, 8, 0, 0,
        };
        lm_emit::assert_no_unk_gold_in_valid_region(tokens4, lens, B, T, 1);
        check(true, "D: PAD token is not UNK (gate is unk_id-specific)");
        // self-validating lens fail-closed
        const int32_t bad_lens0[B] = {0, 4};
        check(throws([&] {
                  lm_emit::assert_no_unk_gold_in_valid_region(tokens3, bad_lens0, B, T, 1);
              }),
              "D: lens 0 fails closed");
        const int32_t bad_lens1[B] = {6, 7};
        check(throws([&] {
                  lm_emit::assert_no_unk_gold_in_valid_region(tokens3, bad_lens1, B, T, 1);
              }),
              "D: lens > T fails closed");
        check(throws([&] {
                  lm_emit::assert_no_unk_gold_in_valid_region(tokens3, lens, 0, T, 1);
              }),
              "D: B<1 fails closed");
        // padding region is never scanned (token 1 in PAD region is inert)
        uint16_t tokens5[B * T] = {
            5, 6, 7, 8, 9, 10,
            5, 6, 7, 8, 1, 1,
        };
        lm_emit::assert_no_unk_gold_in_valid_region(tokens5, lens, B, T, 1);
        check(true, "D: padding region never scanned");
    }

    // ------------------------------------------------------------------
    // [E] build_lm_positions emission contract
    // ------------------------------------------------------------------
    {
        const int B = 3, T = 8, V = 64;
        const int32_t lens[B] = {8, 5, 3};
        std::vector<uint16_t> tokens((size_t)B * T, 0);
        for (int b = 0; b < B; b++)
            for (int t = 0; t < T; t++)
                tokens[(size_t)b * T + t] =
                    (t < lens[b]) ? (uint16_t)(5 + ((b * 7 + t * 3 + 1) % 50)) : 0;
        std::vector<int32_t> pos;
        lm_data::build_lm_positions(tokens.data(), lens, B, T, V, 0, -1, pos);
        check(pos.size() == 13, "E: predicted count == sum(len-1)");
        lm_emit::validate_ascending_positions(pos.data(), pos.size());
        check(true, "E: position list strictly ascending");
        int expect_idx = 0;
        for (int b = 0; b < B; b++)
            for (int t = 0; t < lens[b] - 1; t++) {
                int ob, ot;
                lm_emit::decode_position(pos[expect_idx], T, &ob, &ot);
                check(ob == b && ot == t, "E: ascending (b,t) order");
                check((int)tokens[(size_t)b * T + t + 1] != 0,
                      "E: label inside valid region");
                expect_idx++;
            }
        // per-arm label gates on the SAME batch
        std::vector<int32_t> pos_inc, pos_nl1;
        lm_data::build_lm_positions(tokens.data(), lens, B, T, V, 0, -1, pos_inc);
        check(pos_inc == pos, "E: unk_id=-1 arm accepts (inert gate)");
        // nl1 arm (unk_id=1): inject a UNK label -> fail closed
        std::vector<uint16_t> tokens_unk = tokens;
        tokens_unk[(size_t)1 * T + 2] = 1;  // label at t=1 of row 1
        check(throws([&] {
                  lm_data::build_lm_positions(tokens_unk.data(), lens, B, T, V, 0, 1,
                                              pos_nl1);
              }),
              "E: unk_id=1 arm rejects UNK label fail-closed");
        // incumbent arm (unk_id=-1) accepts the same batch (gate inert)
        lm_data::build_lm_positions(tokens_unk.data(), lens, B, T, V, 0, -1, pos_nl1);
        check(true, "E: unk_id=-1 arm inert on UNK label (per-arm differential)");
        // PAD label rejected under both arms
        std::vector<uint16_t> tokens_pad = tokens;
        tokens_pad[(size_t)0 * T + 1] = 0;
        check(throws([&] {
                  std::vector<int32_t> o;
                  lm_data::build_lm_positions(tokens_pad.data(), lens, B, T, V, 0, -1, o);
              }),
              "E: PAD label rejected (incumbent arm)");
        check(throws([&] {
                  std::vector<int32_t> o;
                  lm_data::build_lm_positions(tokens_pad.data(), lens, B, T, V, 0, 1, o);
              }),
              "E: PAD label rejected (nl1 arm)");
        // out-of-range token rejected
        std::vector<uint16_t> tokens_oor = tokens;
        tokens_oor[(size_t)2 * T + 1] = 200;
        check(throws([&] {
                  std::vector<int32_t> o;
                  lm_data::build_lm_positions(tokens_oor.data(), lens, B, T, V, 0, -1, o);
              }),
              "E: out-of-range token rejected");
        // zero-predicted fail-closed unless opt-in (proper PAD-right
        // all-len-1 batch: position 0 valid, the rest PAD)
        const int32_t ones[B] = {1, 1, 1};
        std::vector<uint16_t> tokens_zp((size_t)B * T, 0);
        for (int b = 0; b < B; b++) tokens_zp[(size_t)b * T] = 5;
        check(throws([&] {
                  std::vector<int32_t> o;
                  lm_data::build_lm_positions(tokens_zp.data(), ones, B, T, V, 0, -1, o);
              }),
              "E: zero-predicted fails closed by default");
        std::vector<int32_t> o_zp;
        lm_data::build_lm_positions(tokens_zp.data(), ones, B, T, V, 0, -1, o_zp,
                                    /*allow_zero_predicted=*/true);
        check(o_zp.empty(), "E: opt-in zero-predicted yields empty list");
    }

    // ------------------------------------------------------------------
    // [F] per-arm label-gate differential (explicit side-by-side pin)
    // ------------------------------------------------------------------
    {
        const int B = 1, T = 4, V = 64;
        const int32_t lens[B] = {4};
        uint16_t tokens[B * T] = {5, 1, 7, 8};  // UNK (1) at label position t=1
        std::vector<int32_t> o;
        lm_data::build_lm_positions(tokens, lens, B, T, V, 0, -1, o);
        check(o.size() == 3, "F: incumbent arm (unk=-1) emits 3 positions");
        check(throws([&] {
                  std::vector<int32_t> o2;
                  lm_data::build_lm_positions(tokens, lens, B, T, V, 0, 1, o2);
              }),
              "F: nl1 arm (unk=1) fails closed on the same batch");
    }

    // ------------------------------------------------------------------
    // [G] default-off identity vs base cef509c (pinned SHA-256 constants)
    // ------------------------------------------------------------------
    {
        ModelConfig def_cfg;
        check(def_cfg.lm_emit_gold_logprobs == 0,
              "G: lm_emit_gold_logprobs field-default is 0 (default-off)");
        check(def_cfg.lm_mode == 0 && def_cfg.lm_allow_zero_predicted == 0,
              "G: incumbent field defaults unchanged");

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
            check(cfg.lm_emit_gold_logprobs == 0,
                  "G: opt-in flag stays 0 unless explicitly set");

            const param_init::Layout lay = param_init::compute_layout(cfg);
            check(layout_sha(lay) == layout_shas[lm],
                  "G: layout SHA identical to base (lm_mode=" + std::to_string(lm) + ")");

            const auto ctx = checkpoint_context_from_config(cfg, (uint64_t)lay.num_params);
            std::vector<float> payload((size_t)lay.num_params);
            Rng rng(77);
            for (auto& x : payload) x = rng.next_normal();
            const auto bytes = option_roles_detail::encode_checkpoint(
                ctx, payload.data(), payload.size() * sizeof(float));
            check(sha_bytes(bytes.data(), bytes.size()) == ckpt_shas[lm],
                  "G: checkpoint bytes identical to base (lm_mode=" +
                      std::to_string(lm) + ")");

            std::vector<float> hp;
            param_init::fill_host_params(cfg, lay, 12345, hp);
            check(sha_bytes(hp.data(), hp.size() * sizeof(float)) == init_shas[lm],
                  "G: host init draws identical to base (lm_mode=" +
                      std::to_string(lm) + ")");
        }

        // synthetic batch pins: position list, per-position CE (kernel
        // arithmetic order), reference loss bits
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
        check(positions.size() == 13, "G: base predicted count 13");
        check(sha_bytes(positions.data(), positions.size() * sizeof(int32_t)) ==
                  kBasePositionsSha,
              "G: build_lm_positions list identical to base");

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
              "G: per-position CE values identical to base (emission source)");

        const auto ref = lm_head::reference(Hh.data(), B, T2, d, W.data(), V,
                                            tokens.data(), lens, 0, -1);
        check(ref.predicted == 13, "G: reference predicted count 13");
        check(sha_bytes(&ref.loss, sizeof(double)) == kBaseRefLossBitsSha,
              "G: reference loss bits identical to base");

        // [I] emission-value consistency on this batch
        std::vector<float> gold_lp;
        lm_emit::ce_to_gold_lp(ces.data(), ces.size(), gold_lp);
        for (size_t i = 0; i < ces.size(); i++) {
            uint32_t a, b;
            std::memcpy(&a, &gold_lp[i], 4);
            float neg = -ces[i];
            std::memcpy(&b, &neg, 4);
            check(a == b, "I: gold_lp bits == sign-flipped CE bits");
        }
        double ce_sum = 0.0;
        for (float c : ces) ce_sum += (double)c;
        const double expect = ref.loss * (double)ref.predicted;
        check(std::fabs(ce_sum - expect) <= 1e-4 * std::fabs(expect),
              "I: double CE sum == reference loss * predicted (token-weighted)");
    }

    // ------------------------------------------------------------------
    // [H] base-class fail-closed (source compatibility)
    // ------------------------------------------------------------------
    {
        StubModel stub;
        const uint16_t tokens[4] = {5, 6, 7, 8};
        const int32_t lens[1] = {4};
        check(throws([&] { stub.eval_lm_gold_logprobs(tokens, lens, 1, 4); }),
              "H: decision-only Model throws on eval_lm_gold_logprobs");
        check(throws([&] { stub.eval_lm_nll(tokens, lens, 1, 4); }),
              "H: decision-only Model still throws on eval_lm_nll");
        check(throws([&] { stub.train_lm_batch(tokens, lens, 1, 4); }),
              "H: decision-only Model still throws on train_lm_batch");
    }

    std::cout << "LM_EMIT_CPU_TEST_OK checks=" << checks << "\n";
    return 0;
}
