// tools/capacity_layout_cpu_test.cpp — host-only param-layout proof for the
// pod-arch capacity arm (C2-deep et al.) after the 2026-12-22 PRIORITY RESET.
// Replicates every pinned capacity config from
// logs/od-readout-probe-params.json (probe "params", code d09565e) against the
// CURRENT src/param_init.h compute_layout, on rig/main 426d12b + pod-arch
// b956468. No CUDA compiler or device used.
//
// Verifies per config (V=16384, k_max=8, SSM_R=32, layer_window full iff
// l%3==2 — all pinned in the probe JSON):
//   1. num_params matches the pinned probe value EXACTLY (re-validates the
//      probe on current code; baseline was already proven at k_max=8 by
//      tools/kmax16_layout_cpu_test.cpp).
//   2. tok_emb / non-embedding split matches the pinned values.
//   3. fill_host_params init-valid + deterministic (two seed-42 fills
//      bit-identical) at every config.
//   4. Init structure vs baseline: encoder prefix through layer 3 is
//      bit-identical between L=4 and L=8 fills (per-layer RNG draw order
//      depends only on l) — deeper/wider configs are FROM-SCRATCH arms with
//      new checkpoint identity (num_params changes), not eval-only changes.
//   5. Host-checkable init guards hold: d/H <= 380 (attn_dprobs tile smem,
//      src/model.cu:1856) and readout smem formulas < 48 KiB at each config.
//   6. FP32/BF16 compute_dtype leaves the parameter layout, seed-42 host init,
//      checkpoint identity, and encoded checkpoint bytes bit-identical.
//
// Item 6 is parameter/storage capacity evidence only. It makes no activation,
// VRAM, timing, quality, scaling, or device-execution claim.

#include "src/model.h"
#include "src/param_init.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static int checks = 0;

static void check(bool condition, const std::string& message) {
    checks++;
    if (!condition) {
        std::fprintf(stderr, "CHECK FAILED: %s\n", message.c_str());
        std::exit(1);
    }
}

struct ProbeConfig {
    const char* name;
    int d, H, L, ff;
    int64_t num_params;       // pinned logs/od-readout-probe-params.json
    int64_t tok_emb_params;
    int64_t non_embedding;
};

static ModelConfig make_config(const ProbeConfig& c) {
    ModelConfig cfg;
    cfg.vocab_size = 16384;
    cfg.d_model = c.d;
    cfg.n_heads = c.H;
    cfg.n_layers = c.L;
    cfg.d_ff = c.ff;
    cfg.max_seq_len = 1024;   // activations only; no param effect
    cfg.k_max = 8;
    cfg.option_roles.role_image_sha256 = std::string(64, 'a');
    cfg.vocab_sha256 = std::string(64, 'b');
    return cfg;
}

static bool layout_equal(const param_init::Layout& a,
                         const param_init::Layout& b) {
    return a.off_tok_emb == b.off_tok_emb &&
           a.off_ln1 == b.off_ln1 && a.off_q == b.off_q &&
           a.off_k == b.off_k && a.off_v == b.off_v &&
           a.off_out == b.off_out && a.off_ln2 == b.off_ln2 &&
           a.off_gate == b.off_gate && a.off_up == b.off_up &&
           a.off_down == b.off_down && a.off_ln_final == b.off_ln_final &&
           a.off_head == b.off_head && a.off_mu == b.off_mu &&
           a.off_tau == b.off_tau && a.off_ssm_wdown == b.off_ssm_wdown &&
           a.off_ssm_Ud == b.off_ssm_Ud && a.off_ssm_Ub == b.off_ssm_Ub &&
           a.off_ssm_Uc == b.off_ssm_Uc && a.off_ssm_A == b.off_ssm_A &&
           a.off_ssm_D == b.off_ssm_D && a.num_params == b.num_params;
}

int main() {
    // Pinned values from logs/od-readout-probe-params.json (aggregate_only).
    const ProbeConfig configs[] = {
        {"baseline",      128, 4, 4,  512,  3017856, 2097152,  920704},
        {"C1-wide",       256, 8, 4, 1024,  7837952, 4194304, 3643648},
        {"C2-deep",       128, 4, 8,  512,  3920768, 2097152, 1823616},
        {"C3-wide-deep",  256, 8, 8, 1024, 11446016, 4194304, 7251712},
        {"C4-ff",         128, 4, 4, 2048,  5377152, 2097152, 3280000},
    };

    std::vector<float> baseline_fill;
    param_init::Layout baseline_lay;

    for (const ProbeConfig& c : configs) {
        const ModelConfig cfg = make_config(c);
        const param_init::Layout lay = param_init::compute_layout(cfg);
        const std::string tag = c.name;

        check(lay.num_params == c.num_params,
              tag + ": num_params " + std::to_string(lay.num_params) +
                  " != pinned probe " + std::to_string(c.num_params));
        const int64_t tok_emb = (int64_t)cfg.vocab_size * cfg.d_model;
        check(tok_emb == c.tok_emb_params,
              tag + ": tok_emb mismatch vs pinned probe");
        check((int64_t)lay.num_params - tok_emb == c.non_embedding,
              tag + ": non-embedding " +
                  std::to_string((int64_t)lay.num_params - tok_emb) +
                  " != pinned " + std::to_string(c.non_embedding));

        // Init-valid + deterministic at this config.
        std::vector<float> a, b;
        param_init::fill_host_params(cfg, lay, /*seed=*/42, a);
        param_init::fill_host_params(cfg, lay, /*seed=*/42, b);
        check(a.size() == (size_t)lay.num_params && a.size() == b.size(),
              tag + ": fill size != num_params");
        check(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0,
              tag + ": seed-42 fills not bit-identical");

        // IC-17 storage-capacity controls: compute dtype changes arithmetic,
        // not parameter layout, host initialization, identity, or FP32 bytes.
        ModelConfig bf16_cfg = cfg;
        bf16_cfg.compute_dtype = ComputeDtype::BF16;
        const param_init::Layout bf16_lay = param_init::compute_layout(bf16_cfg);
        check(layout_equal(lay, bf16_lay),
              tag + ": FP32/BF16 parameter layouts differ");
        std::vector<float> bf16_fill;
        param_init::fill_host_params(bf16_cfg, bf16_lay, /*seed=*/42, bf16_fill);
        check(bf16_fill.size() == a.size() &&
                  std::memcmp(a.data(), bf16_fill.data(),
                              a.size() * sizeof(float)) == 0,
              tag + ": FP32/BF16 seed-42 host fills differ");
        const auto fp32_context = checkpoint_context_from_config(cfg, lay.num_params);
        const auto bf16_context = checkpoint_context_from_config(bf16_cfg,
                                                                  lay.num_params);
        check(option_roles_detail::checkpoint_identity_sha256(fp32_context) ==
                  option_roles_detail::checkpoint_identity_sha256(bf16_context),
              tag + ": FP32/BF16 checkpoint identities differ");
        const auto encoded_fp32 = option_roles_detail::encode_checkpoint(
            fp32_context, a.data(), a.size() * sizeof(float));
        const auto encoded_bf16 = option_roles_detail::encode_checkpoint(
            bf16_context, bf16_fill.data(), bf16_fill.size() * sizeof(float));
        check(encoded_fp32 == encoded_bf16,
              tag + ": FP32/BF16 encoded checkpoints differ");

        // IC-18 runtime-capacity controls: init_batch changes reservation only,
        // not parameter layout, host initialization, identity, or FP32 bytes.
        ModelConfig infer_cfg = cfg;
        check(infer_cfg.init_batch == 32,
              tag + ": incumbent init_batch default changed");
        infer_cfg.init_batch = 1;
        const param_init::Layout infer_lay = param_init::compute_layout(infer_cfg);
        check(layout_equal(lay, infer_lay),
              tag + ": init_batch parameter layouts differ");
        std::vector<float> infer_fill;
        param_init::fill_host_params(infer_cfg, infer_lay, /*seed=*/42, infer_fill);
        check(infer_fill.size() == a.size() &&
                  std::memcmp(a.data(), infer_fill.data(),
                              a.size() * sizeof(float)) == 0,
              tag + ": init_batch seed-42 host fills differ");
        const auto infer_context = checkpoint_context_from_config(infer_cfg,
                                                                  lay.num_params);
        check(option_roles_detail::checkpoint_identity_sha256(fp32_context) ==
                  option_roles_detail::checkpoint_identity_sha256(infer_context),
              tag + ": init_batch checkpoint identities differ");
        const auto encoded_infer = option_roles_detail::encode_checkpoint(
            infer_context, infer_fill.data(), infer_fill.size() * sizeof(float));
        check(encoded_fp32 == encoded_infer,
              tag + ": init_batch encoded checkpoints differ");
        const size_t checkpoint_bytes = encoded_fp32.size();
        check(checkpoint_bytes == 92 + a.size() * sizeof(float),
              tag + ": checkpoint header/payload size mismatch");

        // Host-checkable guards (src/model.cu init): head dim tile + smem.
        check(cfg.d_model / cfg.n_heads <= 380,
              tag + ": d/H exceeds the 380 attn_dprobs tile guard");
        const size_t G = 256;  // PROBIT_G, src/model.cu:519
        const size_t d = (size_t)cfg.d_model;
        const size_t k_max = 8;
        const size_t fwd = (d + 6 * k_max + k_max * (G + 1)) * sizeof(float);
        const size_t bwd = (6 * k_max + 2 * k_max * (G + 1) + (G + 1))
                           * sizeof(float);
        check(fwd < 48u * 1024u && bwd < 48u * 1024u,
              tag + ": readout smem exceeds 48 KiB static limit");

        std::printf("%s: num_params=%d (pinned match), tok_emb=%lld, "
                    "non_emb=%lld, init deterministic, smem fwd=%zu bwd=%zu, "
                    "checkpoint_bytes=%zu dtype_storage=invariant\n",
                    c.name, lay.num_params, (long long)tok_emb,
                    (long long)(lay.num_params - tok_emb), fwd, bwd,
                    checkpoint_bytes);

        if (std::strcmp(c.name, "baseline") == 0) {
            baseline_fill = std::move(a);
            baseline_lay = lay;
        }
        if (std::strcmp(c.name, "C2-deep") == 0) {
            // Encoder prefix through layer 3 must be bit-identical to the
            // L=4 baseline fill (per-layer draws depend only on l).
            check(baseline_fill.size() >= (size_t)baseline_lay.off_ln_final,
                  "baseline fill too small for prefix check");
            check(std::memcmp(baseline_fill.data(), a.data(),
                              (size_t)baseline_lay.off_ln_final *
                                  sizeof(float)) == 0,
                  "C2-deep: encoder prefix through layer 3 differs from baseline");
            std::printf("C2-deep: encoder prefix [0,%d) bit-identical to "
                        "baseline (from-scratch arm, new checkpoint identity)\n",
                        baseline_lay.off_ln_final);
        }
    }

    std::printf("CAPACITY_LAYOUT_OK checks=%d configs=5 compute_dtype_storage=invariant\n",
                checks);
    return 0;
}
