// Hermetic CPU proof suite for the Option A LM DEVICE/DRIVER path helpers
// (pod-nl1-lm-device, base 6ea4ce66869c361a5ad7c8e8c0e238faa60629a3).
// Host-only: no CUDA compiler, GPU, provider, pool, OD data, or PMC pack.
// All fixtures are deterministic synthetic packs built from the production
// role/vocab code (tools/lm_fixture_builder.h).
//
// Covers the assignment's required host proofs for the new device/driver
// logic and reduction-order helpers:
//   [A] lm_head::logit_one == logits_row per element (bit-exact) and vs the
//       double-precision dot reference (the device kernels compute each
//       logit element with this primitive, block-parallel over v).
//   [B] Mode gates (model.h): decision_entry_allowed / lm_entry_allowed
//       accept only their own mode and reject the cross mode and any
//       lm_mode outside {0,1} (fail closed both directions).
//   [C] lm_data::model_config_from_lm_meta: field mapping, lm_mode=1, and
//       the checkpoint context binds the layout-derived num_params (LM
//       context differs from the decision context -> cross-mode load
//       rejection preserved; same-arm identity fields equal).
//   [D] lm_data::build_lm_positions: exact predicted-position list
//       (ascending b,t; t in [0, len-1); len=1 rows contribute 0; padding
//       never read as a label) and every fail-closed rejection (lens range,
//       token range incl. padding, PAD-right, PAD/UNK/out-of-range labels,
//       zero-predicted batch).
//   [E] Reduction-order helpers (lm_head::host_sim): determinism, exact
//       order replication, and a FULL host simulation of the device
//       forward+backward orders (per-element logit dots, serial lse/CE,
//       256-thread tree loss reduce, chunk-sequential ascending dW
//       accumulation, v-ascending dH, float inv_m folded into g) compared
//       against the host float reference (lm_head::reference) and the
//       double-precision reference within the PREDECLARED probe tolerances.
//   [F] End-to-end LM meta: load_lm_meta on a synthetic LM pack populates
//       sep_id/decide_id/unk_id; model_config_from_lm_meta -> production
//       layout places off_lm_head exactly at the tail
//       (off_lm_head == decision num_params, num_params == base + d*V).
//
// Predeclared device-probe tolerances (recorded in the seat evidence; the
// probe compares the device run against the host float reference):
//   kProbeLossRelTol = 1e-4  (token-weighted loss, relative)
//   kProbeGradRelTol  = 1e-3 (per-element gradients, rel err vs max(1,|ref|))
// The host simulation below must land far inside these (it replicates the
// device order exactly; the probe tolerance additionally covers
// --use_fast_math expf and GPU float contraction).
//
// Build: g++ -std=c++17 -O1 -Wall -Wextra -Werror -I.
//          tools/lm_device_cpu_test.cpp -o /tmp/lm_device_cpu_test
// Run:   /tmp/lm_device_cpu_test

#include "src/lm_head.h"
#include "src/lm_data.h"
#include "src/lm_bridge.h"  // decode_status self-check helper
#include "src/model.h"
#include "src/param_init.h"
#include "tools/lm_fixture_builder.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include <sys/stat.h>
#include <sys/types.h>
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

static double rel_err(double a, double b) {
    return std::fabs(a - b) / std::max(1.0, std::max(std::fabs(a), std::fabs(b)));
}

// Predeclared device-probe tolerances (see header comment).
static constexpr double kProbeLossRelTol = 1e-4;
static constexpr double kProbeGradRelTol = 1e-3;
// Host-simulation assertions (far inside the probe tolerances).
static constexpr double kSimLossRelTol = 1e-5;
static constexpr double kSimGradRelTol = 1e-4;

// ---------------------------------------------------------------------------
// Double-precision reference (loss + dW + dH), mirroring the dmref namespace
// in tools/lm_entry_cpu_test.cpp.
// ---------------------------------------------------------------------------
namespace dmref {
struct Result {
    double loss = 0.0;
    int64_t predicted = 0;
    std::vector<double> dW, dH;
};
inline Result loss(const std::vector<double>& H, int B, int T, int d,
                   const std::vector<double>& W, int V,
                   const std::vector<uint16_t>& tokens,
                   const std::vector<int>& lens, int pad_id, int unk_id) {
    Result res;
    res.dW.assign((size_t)d * V, 0.0);
    res.dH.assign(H.size(), 0.0);
    double numerator = 0.0;
    int64_t count = 0;
    std::vector<double> logits((size_t)V), probs((size_t)V);
    for (int b = 0; b < B; b++) {
        const int len = lens[b];
        for (int t = 0; t < len - 1; t++) {
            const int label = tokens[b * T + t + 1];
            if (label < 0 || label >= V) throw std::runtime_error("range");
            if (label == pad_id) throw std::runtime_error("pad");
            if (unk_id >= 0 && label == unk_id) throw std::runtime_error("unk");
            const double* h = &H[(size_t)(b * T + t) * d];
            double mx = -INFINITY;
            for (int v = 0; v < V; v++) {
                double s = 0.0;
                for (int i = 0; i < d; i++) s += h[i] * W[(size_t)i * V + v];
                logits[v] = s;
                if (s > mx) mx = s;
            }
            double lse = 0.0;
            for (int v = 0; v < V; v++) lse += std::exp(logits[v] - mx);
            lse = mx + std::log(lse);
            numerator += lse - logits[label];
            count++;
            for (int v = 0; v < V; v++) probs[v] = std::exp(logits[v] - lse);
            for (int v = 0; v < V; v++) {
                const double g = probs[v] - (v == label ? 1.0 : 0.0);
                if (g == 0.0) continue;
                for (int i = 0; i < d; i++) {
                    res.dW[(size_t)i * V + v] += g * h[i];
                    res.dH[(size_t)(b * T + t) * d + i] += g * W[(size_t)i * V + v];
                }
            }
        }
    }
    if (count == 0) throw std::runtime_error("no predicted positions");
    const double inv_m = 1.0 / (double)count;
    res.loss = numerator * inv_m;
    res.predicted = count;
    for (auto& x : res.dW) x *= inv_m;
    for (auto& x : res.dH) x *= inv_m;
    return res;
}
}  // namespace dmref

// ---------------------------------------------------------------------------
// [A] logit_one primitive.
// ---------------------------------------------------------------------------
static void test_logit_one() {
    const int d = 16, V = 64;
    std::vector<float> h(d), W((size_t)d * V), row(V);
    Rng rng(11);
    for (auto& x : h) x = rng.next_normal();
    for (auto& x : W) x = rng.next_normal() * 0.05f;
    lm_head::logits_row(h.data(), W.data(), d, V, row.data());
    for (int v = 0; v < V; v++)
        check(row[v] == lm_head::logit_one(h.data(), W.data(), d, V, v),
              "A: logit_one bit-exact vs logits_row element " + std::to_string(v));
    // vs double dot reference
    for (int v = 0; v < V; v += 7) {
        double s = 0.0;
        for (int i = 0; i < d; i++) s += (double)h[i] * (double)W[(size_t)i * V + v];
        check(rel_err(lm_head::logit_one(h.data(), W.data(), d, V, v), s) < 1e-5,
              "A: logit_one vs double dot reference");
    }
}

// ---------------------------------------------------------------------------
// [B] Mode gates.
// ---------------------------------------------------------------------------
static void test_mode_gates() {
    std::string err;
    check(decision_entry_allowed(0, &err), "B: decision entry allowed at lm_mode=0");
    check(!decision_entry_allowed(1, &err) && !err.empty(),
          "B: decision entry rejected at lm_mode=1 with error");
    check(!decision_entry_allowed(2, &err),
          "B: decision entry rejected at invalid lm_mode=2");
    check(lm_entry_allowed(1, &err), "B: LM entry allowed at lm_mode=1");
    check(!lm_entry_allowed(0, &err) && !err.empty(),
          "B: LM entry rejected at lm_mode=0 with error");
    check(!lm_entry_allowed(2, &err), "B: LM entry rejected at invalid lm_mode=2");
    check(!lm_entry_allowed(-1, &err), "B: LM entry rejected at lm_mode=-1");
    // null error pointer must not crash
    check(decision_entry_allowed(0, nullptr), "B: gate with null error ptr (allow)");
    check(!lm_entry_allowed(0, nullptr), "B: gate with null error ptr (reject)");
}

// ---------------------------------------------------------------------------
// [C] model_config_from_lm_meta + checkpoint context cross-mode binding.
// ---------------------------------------------------------------------------
static void test_lm_config() {
    // Real role image via production derive_roles (checkpoint identity
    // validates the role image SHA256, so a default-constructed OptionRoles
    // cannot be used here).
    std::map<std::string, int> vocab;
    vocab["[PAD]"] = 0; vocab["[UNK]"] = 1; vocab["[SEP]"] = 2;
    vocab["[DECIDE]"] = 3; vocab["option"] = 4; vocab[":"] = 5;
    vocab["1"] = 6; vocab["2"] = 7; vocab["3"] = 8; vocab["4"] = 9;
    for (int i = 10; i < 32; i++) vocab["tok" + std::to_string(i)] = i;
    const OptionRoles roles = option_roles_detail::derive_roles(vocab, 4);

    lm_data::LmMetaInfo m;
    m.vocab_size = 32;
    m.max_seq_len = 16;
    m.k_max = 4;
    m.pad_id = 0;
    m.unk_id = 1;
    m.sep_id = 2;
    m.decide_id = 3;
    m.lm_mode_required = 1;
    m.option_roles = roles;
    m.vocab_sha256 = std::string(64, 'a');
    m.role_image_sha256 = roles.role_image_sha256;

    ModelConfig cfg = lm_data::model_config_from_lm_meta(m);
    check(cfg.lm_mode == 1, "C: config lm_mode=1");
    check(cfg.vocab_size == 32 && cfg.max_seq_len == 16 && cfg.k_max == 4,
          "C: config vocab/max_seq_len/k_max mapping");
    check(cfg.pad_id == 0 && cfg.unk_id == 1 && cfg.sep_id == 2 && cfg.decide_id == 3,
          "C: config special-token mapping incl. unk_id");
    check(cfg.vocab_sha256 == m.vocab_sha256, "C: config vocab_sha256 mapping");

    // Layout-derived num_params binding: LM context differs from the
    // decision context only via num_params (same-arm identity equal).
    ModelConfig dec = cfg;
    dec.lm_mode = 0;
    const param_init::Layout lay_lm = param_init::compute_layout(cfg);
    const param_init::Layout lay_dec = param_init::compute_layout(dec);
    check(lay_lm.off_lm_head == lay_dec.num_params,
          "C: off_lm_head exactly at the tail (== decision num_params)");
    check(lay_lm.num_params == lay_dec.num_params + 32 * cfg.d_model,
          "C: lm num_params == decision num_params + d*V");
    const auto ctx_lm = checkpoint_context_from_config(cfg, (uint64_t)lay_lm.num_params);
    const auto ctx_dec = checkpoint_context_from_config(dec, (uint64_t)lay_dec.num_params);
    check(ctx_lm.num_params != ctx_dec.num_params,
          "C: cross-mode contexts differ in num_params (load rejection)");
    check(ctx_lm.vocab_sha256 == ctx_dec.vocab_sha256 &&
              ctx_lm.vocab_size == ctx_dec.vocab_size,
          "C: same-arm identity fields equal across modes");
    // The identity fingerprint formula is UNCHANGED (role image + vocab
    // only; no header field added) — the mode is pinned via num_params
    // alone, and decode_checkpoint fails closed on the num_params/payload
    // mismatch. Pin both halves here.
    check(option_roles_detail::checkpoint_identity_sha256(ctx_lm) ==
              option_roles_detail::checkpoint_identity_sha256(ctx_dec),
          "C: identity fingerprint unchanged across modes (same arm; mode "
          "pinned via num_params alone)");
    {
        // Cross-mode load rejection through the production encode/decode:
        // an LM-mode checkpoint must not decode under the decision context.
        std::vector<float> params((size_t)lay_lm.num_params, 0.25f);
        const auto bytes = option_roles_detail::encode_checkpoint(
            ctx_lm, params.data(), params.size() * sizeof(float));
        check(lm_bridge::decode_status(bytes, ctx_lm),
              "C: LM checkpoint decodes under the LM context");
        check(!lm_bridge::decode_status(bytes, ctx_dec),
              "C: LM checkpoint rejected under the decision context "
              "(num_params fail-closed)");
        std::vector<float> dparams((size_t)lay_dec.num_params, 0.25f);
        const auto dbytes = option_roles_detail::encode_checkpoint(
            ctx_dec, dparams.data(), dparams.size() * sizeof(float));
        check(!lm_bridge::decode_status(dbytes, ctx_lm),
              "C: decision checkpoint rejected under the LM context");
    }
}

// ---------------------------------------------------------------------------
// [D] build_lm_positions.
// ---------------------------------------------------------------------------
static void test_build_positions() {
    const int V = 16, pad = 0, unk = 1, T = 6;
    // Happy path: rows of len 4, 1, 6 -> positions (0,0),(0,1),(0,2),
    // (2,0..4); the len=1 row contributes 0.
    {
        std::vector<uint16_t> tokens((size_t)2 * T, pad);
        std::vector<int32_t> lens = {4, 1};
        // row 0: tokens 5,6,7,8 then pad; row 1: token 9 then pad
        tokens[0] = 5; tokens[1] = 6; tokens[2] = 7; tokens[3] = 8;
        tokens[T + 0] = 9;
        std::vector<int32_t> pos;
        lm_data::build_lm_positions(tokens.data(), lens.data(), 2, T, V, pad, unk, pos);
        check(pos.size() == 3, "D: predicted count == sum(len-1) = 3");
        check(pos[0] == 0 && pos[1] == 1 && pos[2] == 2,
              "D: positions ascending (b,t), t in [0, len-1)");
        // labels are tokens[pos+1] = 6,7,8 — all valid; padding (pad) at
        // positions >= len is never read as a label.
    }
    // Full-batch happy path with 3 rows incl. a full-length row.
    {
        std::vector<uint16_t> tokens((size_t)3 * T, pad);
        std::vector<int32_t> lens = {4, 1, 6};
        for (int t = 0; t < 4; t++) tokens[t] = (uint16_t)(5 + t);
        tokens[T] = 9;
        for (int t = 0; t < 6; t++) tokens[2 * T + t] = (uint16_t)(2 + t);
        std::vector<int32_t> pos;
        lm_data::build_lm_positions(tokens.data(), lens.data(), 3, T, V, pad, unk, pos);
        check(pos.size() == 3 + 0 + 5, "D: count == 3+0+5");
        check(pos[3] == 2 * T && pos[7] == 2 * T + 4,
              "D: third row positions start at 2T and end at 2T+4");
    }
    // Fail-closed rejections.
    auto expect_throw = [&](std::vector<uint16_t> tokens, std::vector<int32_t> lens,
                            int B, const std::string& name) {
        std::vector<int32_t> pos;
        check(throws([&]() {
                  lm_data::build_lm_positions(tokens.data(), lens.data(), B, T, V,
                                              pad, unk, pos);
              }),
              "D: fail-closed rejection: " + name);
    };
    {  // lens out of range (0 and > T)
        std::vector<uint16_t> tokens((size_t)1 * T, pad);
        tokens[0] = 5;
        expect_throw(tokens, {0}, 1, "lens=0");
        expect_throw(tokens, {T + 1}, 1, "lens>T");
    }
    {  // token >= V anywhere (incl. padding region)
        std::vector<uint16_t> tokens((size_t)1 * T, pad);
        tokens[0] = 5; tokens[1] = 6;
        tokens[4] = (uint16_t)V;  // padding-region out-of-range token
        expect_throw(tokens, {2}, 1, "token >= V in padding region");
    }
    {  // PAD-right violation
        std::vector<uint16_t> tokens((size_t)1 * T, pad);
        tokens[0] = 5; tokens[1] = 6; tokens[3] = 7;  // non-pad beyond len=2
        expect_throw(tokens, {2}, 1, "PAD-right violation");
    }
    {  // PAD label at a predicted position (label = tokens[t+1] == pad)
        std::vector<uint16_t> tokens((size_t)1 * T, pad);
        tokens[0] = 5; tokens[1] = pad;  // len=3 -> t=1 predicts tokens[2]...
        tokens[2] = 7;
        // len=2: t=0 predicts tokens[1]=pad -> invalid label
        expect_throw(tokens, {2}, 1, "PAD label at predicted position");
    }
    {  // UNK label at a predicted position
        std::vector<uint16_t> tokens((size_t)1 * T, pad);
        tokens[0] = 5; tokens[1] = unk; tokens[2] = 7;
        expect_throw(tokens, {3}, 1, "UNK label at predicted position");
    }
    {  // out-of-range label (== V) at a predicted position
        std::vector<uint16_t> tokens((size_t)1 * T, pad);
        tokens[0] = 5; tokens[1] = (uint16_t)V;
        expect_throw(tokens, {2}, 1, "out-of-range label");
    }
    {  // zero-predicted batch (all rows len=1)
        std::vector<uint16_t> tokens((size_t)2 * T, pad);
        tokens[0] = 5; tokens[T] = 6;
        expect_throw(tokens, {1, 1}, 2, "zero-predicted batch");
    }
    {  // unk_id = -1: id 1 valid label (real call)
        std::vector<uint16_t> tokens((size_t)1 * T, pad);
        tokens[0] = 5; tokens[1] = 1; tokens[2] = 7;
        std::vector<int32_t> lens = {3};
        std::vector<int32_t> pos;
        lm_data::build_lm_positions(tokens.data(), lens.data(), 1, T, V, pad,
                                    /*unk_id=*/-1, pos);
        check(pos.size() == 2, "D: unk_id=-1 makes id 1 a valid label");
    }
}

// ---------------------------------------------------------------------------
// [E] Reduction-order helpers + full device-order host simulation.
// ---------------------------------------------------------------------------
static void test_reduction_orders() {
    const int B = 2, T = 5, d = 8, V = 32;
    const int pad = 0, unk = 1;
    std::vector<float> Hf((size_t)B * T * d), Wf((size_t)d * V);
    std::vector<double> Hd((size_t)B * T * d), Wd((size_t)d * V);
    Rng rng(21);
    for (auto& x : Hf) x = rng.next_normal();
    for (auto& x : Wf) x = rng.next_normal() * 0.05f;
    for (size_t i = 0; i < Hf.size(); i++) Hd[i] = (double)Hf[i];
    for (size_t i = 0; i < Wf.size(); i++) Wd[i] = (double)Wf[i];
    std::vector<uint16_t> tokens((size_t)B * T, pad);
    std::vector<int32_t> lens = {5, 3};
    std::vector<int> lens_d = {5, 3};
    for (int b = 0; b < B; b++)
        for (int t = 0; t < lens[b]; t++)
            tokens[(size_t)b * T + t] = (uint16_t)(2 + rng.next_int(V - 2));

    // References.
    const lm_head::ReferenceResult fref =
        lm_head::reference(Hf.data(), B, T, d, Wf.data(), V, tokens.data(),
                           lens.data(), pad, unk);
    const dmref::Result dref =
        dmref::loss(Hd, B, T, d, Wd, V, tokens, lens_d, pad, unk);
    check(fref.predicted == dref.predicted, "E: predicted count matches");

    // --- Full host simulation of the DEVICE orders ---
    std::vector<int32_t> positions;
    lm_data::build_lm_positions(tokens.data(), lens.data(), B, T, V, pad, unk,
                                positions);
    const int P = (int)positions.size();
    check(P == (int)fref.predicted, "E: sim position count == reference");
    const float inv_m = 1.0f / (float)P;  // device folds float inv_m into g

    std::vector<float> ce(P), lse(P);
    std::vector<std::vector<float>> g_rows((size_t)P, std::vector<float>((size_t)V));
    std::vector<float> logits((size_t)V);
    for (int p = 0; p < P; p++) {
        const int pos = positions[p];
        const int label = (int)tokens[pos + 1];
        const float* h = Hf.data() + (size_t)pos * d;
        // device phase 1: per-element logit dots (logit_one), block-parallel
        for (int v = 0; v < V; v++)
            logits[v] = lm_head::logit_one(h, Wf.data(), d, V, v);
        // device phase 2 (thread 0): serial log_sum_exp + CE
        lse[p] = lm_head::log_sum_exp(logits.data(), V);
        ce[p] = lse[p] - logits[label];
        // device backward: g in place, float inv_m folded in
        for (int v = 0; v < V; v++)
            g_rows[p][v] = (expf(logits[v] - lse[p]) -
                            (v == label ? 1.0f : 0.0f)) * inv_m;
    }
    // device loss reduce: 256-thread tree over ce[0..P)
    const float sim_sum = lm_head::host_sim::tree_reduce_sum_256(ce.data(), P);
    const double sim_loss = (double)sim_sum / (double)P;
    check(rel_err(sim_loss, fref.loss) < kSimLossRelTol,
          "E: sim loss (device order) vs host float reference");
    check(rel_err(sim_loss, dref.loss) < kSimLossRelTol,
          "E: sim loss (device order) vs double reference");
    check(rel_err(sim_loss, fref.loss) < kProbeLossRelTol,
          "E: sim loss inside the PREDECLARED probe loss tolerance");

    // tree reduce determinism + order replication
    check(lm_head::host_sim::tree_reduce_sum_256(ce.data(), P) == sim_sum,
          "E: tree reduce deterministic across calls");
    {
        // manual replication of the declared order
        float partial[256];
        for (int t = 0; t < 256; t++) {
            float acc = 0.0f;
            for (int i = t; i < P; i += 256) acc += ce[i];
            partial[t] = acc;
        }
        for (int s = 128; s > 0; s >>= 1)
            for (int t = 0; t < s; t++) partial[t] += partial[t + s];
        check(partial[0] == sim_sum, "E: tree reduce matches manual order replication");
    }

    // dW simulation: chunk-sequential ascending positions, per element
    {
        const int chunk = 3;  // exercise multi-chunk accumulation order
        double max_rel = 0.0;
        for (int i = 0; i < d; i++) {
            for (int v = 0; v < V; v++) {
                float acc = 0.0f;
                for (int base = 0; base < P; base += chunk) {
                    const int len = std::min(chunk, P - base);
                    for (int c = 0; c < len; c++) {
                        const int p = base + c;
                        const int pos = positions[p];
                        acc += g_rows[p][v] * Hf[(size_t)pos * d + i];
                    }
                }
                const double ref = fref.dW[(size_t)i * V + v];
                max_rel = std::max(max_rel, rel_err(acc, ref));
            }
        }
        check(max_rel < kSimGradRelTol,
              "E: sim dW (device chunk order) vs host float reference, max rel " +
                  std::to_string(max_rel));
        check(max_rel < kProbeGradRelTol,
              "E: sim dW inside the PREDECLARED probe grad tolerance");
    }
    // flat g_rows for the host_sim helper exact-order check
    {
        std::vector<float> g_flat((size_t)P * V);
        for (int p = 0; p < P; p++)
            std::memcpy(&g_flat[(size_t)p * V], g_rows[p].data(),
                        (size_t)V * sizeof(float));
        // hidden rows in predicted-position order (device reads lnfinal at pos)
        std::vector<float> h_flat((size_t)P * d);
        for (int p = 0; p < P; p++)
            std::memcpy(&h_flat[(size_t)p * d], Hf.data() + (size_t)positions[p] * d,
                        (size_t)d * sizeof(float));
        for (int i = 0; i < d; i += 3) {
            for (int v = 0; v < V; v += 5) {
                const float acc = lm_head::host_sim::dw_element_accum_sim(
                    g_flat.data(), h_flat.data(), P, d, V, i, v, 0.0f);
                const double ref = fref.dW[(size_t)i * V + v];
                check(rel_err(acc, ref) < kSimGradRelTol,
                      "E: host_sim::dw_element_accum_sim vs float reference");
            }
        }
        // dH simulation: v-ascending per element
        for (int p = 0; p < P; p++) {
            for (int i = 0; i < d; i += 3) {
                const float acc = lm_head::host_sim::dh_element_accum_sim(
                    g_rows[p].data(), Wf.data(), V, i);
                const double ref = fref.dH[(size_t)positions[p] * d + i];
                check(rel_err(acc, ref) < kSimGradRelTol,
                      "E: host_sim::dh_element_accum_sim vs float reference");
                check(rel_err(acc, ref) < kProbeGradRelTol,
                      "E: sim dH inside the PREDECLARED probe grad tolerance");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// [F] End-to-end LM meta on a synthetic pack.
// ---------------------------------------------------------------------------
static std::string g_tmpdir;

static void test_lm_meta_end_to_end() {
    const int V = 64, k_max = 4, T = 8;
    g_tmpdir = "/tmp/lm_device_cpu_test_XXXXXX";
    std::vector<char> tmpl(g_tmpdir.begin(), g_tmpdir.end());
    tmpl.push_back('\0');
    check(mkdtemp(tmpl.data()) != nullptr, "F: mkdtemp");
    g_tmpdir = tmpl.data();
    const std::string dir = g_tmpdir + "/pack";
    lm_fixture::build_arm(dir, V, k_max, T, /*lm_mode_required=*/1);
    // LM split files (tokens+len only)
    std::vector<std::vector<uint16_t>> rows = {
        {5, 6, 7, 8}, {9, 10}, {11, 12, 13, 14, 15, 16}};
    lm_fixture::write_lm_split(dir, "train", rows, T, 0);
    lm_fixture::write_lm_split(dir, "val", rows, T, 0);

    const lm_data::LmMetaInfo m = lm_data::load_lm_meta(dir);
    check(m.lm_mode_required == 1, "F: lm_mode_required=1 loaded");
    check(m.sep_id == 2 && m.decide_id == 3, "F: sep_id/decide_id populated");
    check(m.pad_id == 0 && m.unk_id == 1, "F: pad_id/unk_id populated");
    check(m.vocab_size == V && m.max_seq_len == T && m.k_max == k_max,
          "F: vocab/max_seq_len/k_max populated");
    check(m.vocab_sha256.size() == 64 && m.role_image_sha256.size() == 64,
          "F: identity hashes populated");

    // Reciprocal gate building block
    check(lm_data::lm_mode_required_of(dir) == 1,
          "F: lm_mode_required_of reads 1 on an LM pack");

    // Config -> production layout tail pin
    ModelConfig cfg = lm_data::model_config_from_lm_meta(m);
    cfg.d_model = 16; cfg.n_heads = 4; cfg.n_layers = 2; cfg.d_ff = 32;
    const param_init::Layout lay_lm = param_init::compute_layout(cfg);
    ModelConfig dec = cfg; dec.lm_mode = 0;
    const param_init::Layout lay_dec = param_init::compute_layout(dec);
    check(lay_lm.off_lm_head == lay_dec.num_params,
          "F: off_lm_head at the tail end-to-end");
    check(lay_lm.num_params == lay_dec.num_params + 16 * V,
          "F: num_params == base + d*V end-to-end");

    // LmDataset loads the split and cross-rejects decision files
    lm_data::LmDataset ds;
    ds.load(dir, "train", m);
    check(ds.num_examples == 3 && ds.max_seq_len == T,
          "F: LmDataset loads tokens+len only");
    check(ds.seq_len(0) == 4 && ds.seq_len(1) == 2 && ds.seq_len(2) == 6,
          "F: LmDataset lengths");
    lm_fixture::write_i32(dir + "/train_k.bin", {1, 1, 1});
    check(throws([&]() { ds.load(dir, "train", m); }),
          "F: LmDataset cross-rejects a decision file (_k.bin present)");

    // cleanup
    std::string cmd = "rm -rf " + g_tmpdir;
    std::system(cmd.c_str());
}

int main() {
    test_logit_one();
    test_mode_gates();
    test_lm_config();
    test_build_positions();
    test_reduction_orders();
    test_lm_meta_end_to_end();
    std::cout << "LM_DEVICE_CPU_TEST_OK checks=" << checks << "\n";
    std::cout << "sections: logit_one=PASS mode_gates=PASS lm_config=PASS "
                 "build_positions=PASS reduction_orders=PASS lm_meta_e2e=PASS\n";
    std::cout << "predeclared_probe_tolerances: loss_rel=" << kProbeLossRelTol
              << " grad_rel=" << kProbeGradRelTol << "\n";
    return 0;
}
