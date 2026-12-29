#pragma once
// param_init.h — host-only parameter layout + initialization for the Jev v2
// model. Single source of truth shared by src/model.cu (which uploads the
// host buffer to the device) and the hermetic CPU controls
// (tools/gem4_ssm_init_cpu_test.cpp). No CUDA includes: everything here runs
// on the host exactly as CudaModel::init() did before the extraction.
//
// Layout (offsets in floats, computed with checked arithmetic):
//   tok_emb [V, d]
//   per layer l: ln1 [d], q/k/v/out [d, d] each, ln2 [d],
//                gate/up [d, ff], down [ff, d]
//   ln_final [d]
//   head [d, k_max]
//   mu [d], tau [d]        (loop14 combo: shared probit maps)
//   Gem 4 SSM, appended after ALL incumbent parameters:
//     W_down [d, SSM_R] and U_D/U_B/U_C [SSM_R, d] (shared across scan
//     layers), then per scan layer l: A_l [d], D_l [d]
//   Option A auxiliary LM head (pod-nl1-lm-design, lm_mode=1 only), appended
//     after ALL of the above at the very END:
//     off_lm_head [d, V] — drawn LAST in fill_host_params so every incumbent
//     parameter keeps its bit-identical offset and init draw. off_lm_head is
//     the -1 sentinel when lm_mode=0 (default; byte-identical incumbent
//     layout/init/checkpoints).
//
// Gem 4 frontier (rig/gem4-port): scan layers (layer_window(l) != -1) drop
// the q/k/v projections (offsets are -1 sentinels) and replace the whole
// attention sublayer with a causal selective diagonal SSM scan. Incumbent
// RNG draws are preserved exactly: scan layers consume-and-discard their
// q/k/v draws in the same interleaved order as off_out_, and the SSM
// parameters are drawn last in fixed order (W_down, U_D/U_B/U_C, then
// per-scan-layer A/D ascending in l).

#include "model.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace param_init {

// Architecture constants shared with the src/model.cu kernels.
inline constexpr int SLIDING_WINDOW = 128;  // local attention: |t1-t2| <= 128
inline constexpr int SSM_R = 32;            // Gem 4: low-rank bottleneck r

// Per-layer attention window: -1 = full bidirectional attention.
// Every 3rd layer (0-indexed l % 3 == 2, i.e. the 3rd/6th/9th... layer) is
// full; all others are sliding-window. Gem 4 scan layers are exactly the
// layers with layer_window(l) != -1.
inline int layer_window(int l) {
    return (l % 3 == 2) ? -1 : SLIDING_WINDOW;
}

struct Layout {
    int off_tok_emb = 0;
    std::vector<int> off_ln1, off_q, off_k, off_v, off_out;
    std::vector<int> off_ln2, off_gate, off_up, off_down;
    int off_ln_final = 0, off_head = 0;
    int off_mu = 0, off_tau = 0;  // loop14 combo: shared probit maps [d]
    // Gem 4 SSM offsets; off_ssm_A/off_ssm_D are -1 on full-attention layers.
    int off_ssm_wdown = 0, off_ssm_Ud = 0, off_ssm_Ub = 0, off_ssm_Uc = 0;
    std::vector<int> off_ssm_A, off_ssm_D;
    // Option A: auxiliary LM head [d, V] at the very END; -1 sentinel when
    // cfg.lm_mode == 0 (incumbent layout unchanged).
    int off_lm_head = -1;
    int num_params = 0;
};

[[noreturn]] inline void fail(const std::string& msg) {
    std::fprintf(stderr, "model init error: %s\n", msg.c_str());
    std::exit(1);
}

inline Layout compute_layout(const ModelConfig& cfg) {
    if (cfg.lm_mode != 0 && cfg.lm_mode != 1)
        fail("lm_mode must be exactly 0 or 1");
    const int d = cfg.d_model, ff = cfg.d_ff, V = cfg.vocab_size;
    const int L = cfg.n_layers, k_max = cfg.k_max;
    auto checked_int_mul = [](int a, int b) {
        const int64_t n = (int64_t)a * (int64_t)b;
        if (n < 0 || n > std::numeric_limits<int>::max())
            fail("integer overflow in parameter layout");
        return (int)n;
    };
    Layout lay;
    int off = 0;
    auto add_off = [&off](int n) {
        if (n < 0 || off > std::numeric_limits<int>::max() - n)
            fail("parameter count exceeds int interface");
        off += n;
    };
    lay.off_tok_emb = off; add_off(checked_int_mul(V, d));
    lay.off_ln1.resize(L); lay.off_q.resize(L); lay.off_k.resize(L); lay.off_v.resize(L);
    lay.off_out.resize(L); lay.off_ln2.resize(L); lay.off_gate.resize(L);
    lay.off_up.resize(L); lay.off_down.resize(L);
    for (int l = 0; l < L; l++) {
        lay.off_ln1[l] = off; add_off(d);
        if (layer_window(l) == -1) {
            lay.off_q[l] = off; add_off(checked_int_mul(d, d));
            lay.off_k[l] = off; add_off(checked_int_mul(d, d));
            lay.off_v[l] = off; add_off(checked_int_mul(d, d));
        } else {
            // Gem 4: scan layers drop the q/k/v projections (the SSM consumes
            // ln1 directly). -1 sentinel; step()/forward()/backward() guard.
            lay.off_q[l] = lay.off_k[l] = lay.off_v[l] = -1;
        }
        lay.off_out[l] = off; add_off(checked_int_mul(d, d));
        lay.off_ln2[l] = off; add_off(d);
        lay.off_gate[l] = off; add_off(checked_int_mul(d, ff));
        lay.off_up[l] = off; add_off(checked_int_mul(d, ff));
        lay.off_down[l] = off; add_off(checked_int_mul(ff, d));
    }
    lay.off_ln_final = off; add_off(d);
    lay.off_head = off; add_off(checked_int_mul(d, k_max));
    lay.off_mu = off; add_off(d);    // loop14 combo: shared mu map [d]
    lay.off_tau = off; add_off(d);   // loop14 combo: shared tau map [d]
    // Gem 4 frontier: SSM params APPENDED at the end so every incumbent
    // parameter keeps its bit-identical init draw (see fill_host_params:
    // q/k/v draws are consumed-and-discarded on scan layers). Shared across
    // the scan layers: W_down [d, r], U_D/U_B/U_C [r, d].
    lay.off_ssm_wdown = off; add_off(checked_int_mul(d, SSM_R));
    lay.off_ssm_Ud = off; add_off(checked_int_mul(SSM_R, d));
    lay.off_ssm_Ub = off; add_off(checked_int_mul(SSM_R, d));
    lay.off_ssm_Uc = off; add_off(checked_int_mul(SSM_R, d));
    lay.off_ssm_A.assign(L, -1); lay.off_ssm_D.assign(L, -1);
    for (int l = 0; l < L; l++) {
        if (layer_window(l) == -1) continue;
        lay.off_ssm_A[l] = off; add_off(d);
        lay.off_ssm_D[l] = off; add_off(d);
    }
    // Option A (pod-nl1-lm-design): auxiliary LM head APPENDED at the very END
    // so every incumbent parameter keeps its bit-identical offset. With
    // lm_mode=0 (default) off_lm_head stays the -1 sentinel and num_params is
    // byte-identical to the incumbent layout.
    if (cfg.lm_mode == 1) {
        lay.off_lm_head = off; add_off(checked_int_mul(d, V));
    }
    lay.num_params = off;
    return lay;
}

// Host-side initialization, fixed RNG draw order (deterministic). Fills
// host_params with exactly num_params floats.
inline void fill_host_params(const ModelConfig& cfg, const Layout& lay,
                             uint64_t seed, std::vector<float>& host_params) {
    if (cfg.lm_mode != 0 && cfg.lm_mode != 1)
        fail("lm_mode must be exactly 0 or 1");
    // Fail closed on a layout/config lm_mode mismatch: with lm_mode=1 the
    // off_lm_head -1 sentinel would otherwise index out of bounds.
    if ((cfg.lm_mode == 1) != (lay.off_lm_head >= 0))
        fail("layout off_lm_head sentinel disagrees with cfg.lm_mode");
    const int d = cfg.d_model, ff = cfg.d_ff, V = cfg.vocab_size;
    const int L = cfg.n_layers, k_max = cfg.k_max;
    host_params.assign((size_t)lay.num_params, 0.0f);
    Rng rng(seed);
    const float emb_std = 0.02f;
    const float proj_std = 1.0f / std::sqrt((float)d);
    for (int i = 0; i < V * d; i++)
        host_params[lay.off_tok_emb + i] = rng.next_normal() * emb_std;
    for (int l = 0; l < L; l++) {
        for (int i = 0; i < d; i++) host_params[lay.off_ln1[l] + i] = 1.0f;
        if (layer_window(l) == -1) {
            for (int i = 0; i < d * d; i++) {
                host_params[lay.off_q[l] + i] = rng.next_normal() * proj_std;
                host_params[lay.off_k[l] + i] = rng.next_normal() * proj_std;
                host_params[lay.off_v[l] + i] = rng.next_normal() * proj_std;
                host_params[lay.off_out[l] + i] = rng.next_normal() * proj_std;
            }
        } else {
            // Gem 4: scan layers have no q/k/v params. Consume-and-discard
            // their draws IN THE SAME INTERLEAVED ORDER so every incumbent
            // parameter keeps its bit-identical init value (single-change
            // isolation for the quality probe).
            for (int i = 0; i < d * d; i++) {
                rng.next_normal();  // q draw (discarded)
                rng.next_normal();  // k draw (discarded)
                rng.next_normal();  // v draw (discarded)
                host_params[lay.off_out[l] + i] = rng.next_normal() * proj_std;
            }
        }
        for (int i = 0; i < d; i++) host_params[lay.off_ln2[l] + i] = 1.0f;
        for (int i = 0; i < d * ff; i++) {
            host_params[lay.off_gate[l] + i] = rng.next_normal() * proj_std;
            host_params[lay.off_up[l] + i] = rng.next_normal() * proj_std;
        }
        for (int i = 0; i < ff * d; i++)
            host_params[lay.off_down[l] + i] = rng.next_normal() * proj_std;
    }
    for (int i = 0; i < d; i++) host_params[lay.off_ln_final + i] = 1.0f;
    for (int i = 0; i < d * k_max; i++)
        host_params[lay.off_head + i] = rng.next_normal() * proj_std;
    for (int i = 0; i < d; i++)  // loop14 combo: shared mu map takes the
        host_params[lay.off_mu + i] = rng.next_normal() * proj_std;  // loop13-A util draw sequence (bit-identical slots)
    for (int i = 0; i < d; i++)  // loop14 combo: shared tau map, appended in fixed RNG order
        host_params[lay.off_tau + i] = rng.next_normal() * proj_std;
    // Gem 4 frontier: SSM params, drawn LAST in fixed order (all incumbent
    // draws above are untouched). W_down [d, r] at proj_std (z = x @ W_down
    // stays unit-scale for unit-scale ln1); U_D/U_B/U_C [r, d] at 1/sqrt(r)
    // (coeff = z @ U stays unit-scale for unit z); A_l log-init
    // A_i = -exp(u * log(16)) in (-16, -1] (Mamba-style); D_l init 1.0
    // (Mamba default).
    {
        const float ssm_std = 1.0f / std::sqrt((float)SSM_R);
        for (int i = 0; i < d * SSM_R; i++)
            host_params[lay.off_ssm_wdown + i] = rng.next_normal() * proj_std;
        for (int i = 0; i < SSM_R * d; i++) {
            host_params[lay.off_ssm_Ud + i] = rng.next_normal() * ssm_std;
            host_params[lay.off_ssm_Ub + i] = rng.next_normal() * ssm_std;
            host_params[lay.off_ssm_Uc + i] = rng.next_normal() * ssm_std;
        }
        for (int l = 0; l < L; l++) {
            if (layer_window(l) == -1) continue;
            for (int i = 0; i < d; i++) {
                const float u = rng.next_f32();
                host_params[lay.off_ssm_A[l] + i] = -expf(u * 2.772588722f);  // log(16)
                host_params[lay.off_ssm_D[l] + i] = 1.0f;
            }
        }
    }
    // Option A (pod-nl1-lm-design): LM head drawn LAST, after every incumbent
    // draw including the SSM A/D draws, so lm_mode=1 keeps all incumbent init
    // values bit-identical to lm_mode=0 at the same seed (draw-last init).
    // Scale matches the incumbent readout head (proj_std = 1/sqrt(d)): with
    // unit-RMS post-ln_final hidden states, logits = h @ W_lm stay unit-scale.
    if (cfg.lm_mode == 1) {
        for (int i = 0; i < d * V; i++)
            host_params[lay.off_lm_head + i] = rng.next_normal() * proj_std;
    }
}

}  // namespace param_init
