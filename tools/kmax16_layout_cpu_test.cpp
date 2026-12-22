// tools/kmax16_layout_cpu_test.cpp — host-only param-layout proof for the
// pod-arch k_max16 readout-head arm (arm B, pre-registered 2026-12-22).
// No CUDA compiler or device is used; exercises src/param_init.h (the host
// single source of truth shared with CudaModel::init) exactly as the
// hermetic CPU controls do (tools/gem4_ssm_init_cpu_test.cpp pattern).
//
// Verifies:
//   1. kOptionPoolMaxK == 16 (src/model.h) — the model init cap for k_max
//      (src/model.cu init guard: "k_max > 16 exceeds the option-pool
//      shared-span capacity").
//   2. O1 baseline config (V=16384, d=128, H=4, L=4, ff=512):
//        num_params(k_max=8)  == 3,017,856  (pinned probe baseline,
//          logs/od-readout-probe-params.json baseline_num_params_pinned)
//        num_params(k_max=16) == 3,018,880  (delta = d*(16-8) = 1024 from
//          the head [d, k_max] block; mu/tau maps are shared [d] and do not
//          scale with k_max)
//   3. fill_host_params determinism at k_max=16: two fills bit-identical.
//   4. Init bit-identity structure between k_max=8 and k_max=16 fills
//      (fixed RNG draw order): everything before off_head (tok_emb, all
//      encoder layers, ln_final) AND the first d*8 head floats are
//      bit-identical; the mu/tau/SSM tail is re-drawn because the head
//      block consumes d*(16-8) more RNG draws. Consequence: k_max16 is a
//      FROM-SCRATCH training arm with a new checkpoint identity
//      (num_params changes); existing k_max=8 checkpoints cannot score
//      K>8 rows — this is not an eval-only change.
//   5. Readout shared-memory formulas (src/model.cu head launch ~line 2380
//      and probit backward ~line 2421, PROBIT_G=256) stay under the 48 KiB
//      static shared-memory limit at k_max=16:
//        fwd = (d + 6*k_max + k_max*(G+1)) * 4   = 17,344 B
//        bwd = (6*k_max + 2*k_max*(G+1) + (G+1)) * 4 = 34,308 B

#include "src/model.h"
#include "src/param_init.h"

#include <cmath>
#include <cstdint>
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

static ModelConfig o1_baseline_config(int k_max) {
    ModelConfig cfg;
    cfg.vocab_size = 16384;   // pinned O1 training vocab (sha 7622e1e3...)
    cfg.d_model = 128;
    cfg.n_heads = 4;
    cfg.n_layers = 4;
    cfg.d_ff = 512;
    cfg.max_seq_len = 1024;   // activations only; does not change param count
    cfg.k_max = k_max;
    return cfg;
}

int main() {
    // 1. Model-side cap.
    check(kOptionPoolMaxK == 16, "kOptionPoolMaxK must be 16 (src/model.h)");

    // 2. Param counts at k_max=8 vs 16 on the O1 baseline config.
    const ModelConfig cfg8 = o1_baseline_config(8);
    const ModelConfig cfg16 = o1_baseline_config(16);
    const param_init::Layout lay8 = param_init::compute_layout(cfg8);
    const param_init::Layout lay16 = param_init::compute_layout(cfg16);

    check(lay8.num_params == 3017856,
          "k_max=8 num_params must equal the pinned probe baseline 3,017,856, got "
              + std::to_string(lay8.num_params));
    const int expected_delta = cfg8.d_model * (16 - 8);  // head [d, k_max] only
    check(lay16.num_params - lay8.num_params == expected_delta,
          "k_max=16 delta must be d*8 = 1024 (head block only), got "
              + std::to_string(lay16.num_params - lay8.num_params));
    check(lay16.num_params == 3018880,
          "k_max=16 num_params must be 3,018,880, got "
              + std::to_string(lay16.num_params));
    std::printf("num_params: k_max=8 -> %d, k_max=16 -> %d (delta %d)\n",
                lay8.num_params, lay16.num_params,
                lay16.num_params - lay8.num_params);

    // Layout up to off_head must not depend on k_max.
    check(lay8.off_head == lay16.off_head,
          "off_head must be k_max-independent (encoder prefix identical)");
    check(lay8.off_mu == lay8.off_head + 128 * 8 && lay16.off_mu == lay16.off_head + 128 * 16,
          "mu map must directly follow the head block in both layouts");

    // 3. Determinism at k_max=16: two fills bit-identical.
    std::vector<float> fill16a, fill16b;
    param_init::fill_host_params(cfg16, lay16, /*seed=*/42, fill16a);
    param_init::fill_host_params(cfg16, lay16, /*seed=*/42, fill16b);
    check(fill16a.size() == (size_t)lay16.num_params && fill16b.size() == fill16a.size(),
          "fill sizes must equal num_params");
    check(std::memcmp(fill16a.data(), fill16b.data(),
                      fill16a.size() * sizeof(float)) == 0,
          "k_max=16 fills must be bit-identical for the same seed");

    // 4. Init bit-identity structure vs k_max=8.
    std::vector<float> fill8;
    param_init::fill_host_params(cfg8, lay8, /*seed=*/42, fill8);
    check(std::memcmp(fill8.data(), fill16a.data(),
                      (size_t)lay8.off_head * sizeof(float)) == 0,
          "encoder prefix [0, off_head) must be bit-identical between k_max=8 and 16");
    check(std::memcmp(fill8.data() + lay8.off_head, fill16a.data() + lay16.off_head,
                      (size_t)(128 * 8) * sizeof(float)) == 0,
          "first d*8 head floats must be bit-identical (flat RNG draw loop)");
    bool tail_differs = std::memcmp(fill8.data() + lay8.off_mu,
                                    fill16a.data() + lay16.off_mu,
                                    (size_t)128 * sizeof(float)) != 0;
    check(tail_differs,
          "mu/tau/SSM tail must be re-drawn at k_max=16 (new checkpoint identity)");
    std::printf("init structure: encoder prefix + first %d head floats bit-identical; "
                "mu/tau/SSM tail re-drawn (from-scratch arm)\n", 128 * 8);

    // 5. Shared-memory formulas at k_max=16 (PROBIT_G = 256, src/model.cu:519).
    const int G = 256;
    const size_t kib48 = 48u * 1024u;
    for (int k_max : {8, 16}) {
        const size_t d = 128;
        const size_t fwd = (d + 6u * k_max + (size_t)k_max * (G + 1)) * sizeof(float);
        const size_t bwd = (6u * k_max + 2u * (size_t)k_max * (G + 1) + (G + 1))
                           * sizeof(float);
        std::printf("smem k_max=%d: fwd=%zu B, bwd=%zu B (limit %zu B)\n",
                    k_max, fwd, bwd, kib48);
        check(fwd < kib48 && bwd < kib48,
              "readout shared memory must stay under the 48 KiB static limit at k_max="
                  + std::to_string(k_max));
    }
    check((128u + 6u * 16u + 16u * (G + 1)) * 4u == 17344u,
          "k_max=16 fwd smem must be 17,344 B");
    check((6u * 16u + 2u * 16u * (G + 1) + (G + 1)) * 4u == 34308u,
          "k_max=16 bwd smem must be 34,308 B");

    std::printf("KMAX16_LAYOUT_OK checks=%d\n", checks);
    return 0;
}
