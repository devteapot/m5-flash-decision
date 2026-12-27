#pragma once
// param_init.h — host-only parameter layout + initialization for the Jev v2
// model. Single source of truth shared by src/model.cu (which uploads the
// host buffer to the device) and the hermetic CPU controls
// (tools/gem4_ssm_init_cpu_test.cpp). No CUDA includes: everything here runs
// on the host exactly as CudaModel::init() did before the extraction.
//
// Layout (offsets in floats, computed with checked arithmetic):
//   tok_emb [V, d]
//   per layer l: ln1 [d], q/out [d, d], k/v [d, d_kv], ln2 [d],
//                gate/up [d, ff], down [ff, d]
//   ln_final [d]
//   head [d, k_max]
//   mu [d], tau [d]        (loop14 combo: shared probit maps)
//   Gem 4 SSM, appended after ALL incumbent parameters:
//     W_down [d, SSM_R] and U_D/U_B/U_C [SSM_R, d] (shared across scan
//     layers), then per scan layer l: A_l [d], D_l [d]
//
// Arm E iterative pooled readout (lead WAVE-1011, pod-readout-e), appended
// after ALL incumbent parameters (including the Gem 4 SSM tail) so every
// incumbent offset and RNG draw stays bit-identical; present ONLY when
// cfg.a1_iterative > 0 (designed value 3, requires a1_pool=1):
//   W1 [d, ITER_RB], W2 [d, ITER_RB], W3 [ITER_RB, d] (shared across the R
//   fixed iterations and across options), then the step embedding [R, d].
//   New params at d=128, R=3: 3*128*32 + 3*128 = 12,672 (~12.7k Arm E
//   envelope). R=0 leaves the layout and the v1 identity payload
//   byte-identical to the incumbent; R>0 emits the versioned
//   m5-host-parameter-layout-v2 payload (new layout SHA -> new V2 checkpoint
//   identity, so old checkpoints fail closed instead of silently loading).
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
inline constexpr int ITER_RB = 32;          // Arm E: iterative readout rank rb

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
    // Arm E iterative readout tail; -1 sentinels and iterative_R=0 when the
    // mode is off (incumbent layout, byte-identical).
    int off_it_W1 = -1, off_it_W2 = -1, off_it_W3 = -1, off_it_step = -1;
    int iterative_R = 0;
    int num_params = 0;
};

[[noreturn]] inline void fail(const std::string& msg) {
    std::fprintf(stderr, "model init error: %s\n", msg.c_str());
    std::exit(1);
}

inline Layout compute_layout(const ModelConfig& cfg) {
    validate_gqa_config(cfg);
    validate_a1_iterative_config(cfg);
    const int d = cfg.d_model, ff = cfg.d_ff, V = cfg.vocab_size;
    const int L = cfg.n_layers, k_max = cfg.k_max;
    const int d_kv = cfg.d_kv();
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
            lay.off_k[l] = off; add_off(checked_int_mul(d, d_kv));
            lay.off_v[l] = off; add_off(checked_int_mul(d, d_kv));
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
    // Arm E iterative readout tail: appended AFTER all incumbent parameters
    // so every incumbent offset and init draw stays bit-identical. Only when
    // the mode is enabled (R = cfg.a1_iterative, designed value 3).
    lay.iterative_R = cfg.a1_iterative;
    if (cfg.a1_iterative > 0) {
        const int R = cfg.a1_iterative;
        lay.off_it_W1 = off; add_off(checked_int_mul(d, ITER_RB));
        lay.off_it_W2 = off; add_off(checked_int_mul(d, ITER_RB));
        lay.off_it_W3 = off; add_off(checked_int_mul(ITER_RB, d));
        lay.off_it_step = off; add_off(checked_int_mul(R, d));
    }
    lay.num_params = off;
    return lay;
}

// Canonical versioned serialization of every parameter offset. This is the
// layout identity used by checkpoint format v2; runtime-only flags are
// deliberately absent because they do not change parameter storage.
inline void append_layout_offset(std::string& out, const char* name, int value) {
    out += name;
    out += "=";
    out += std::to_string(value);
    out += "\n";
}

inline void append_layout_offsets(std::string& out, const char* name,
                                  const std::vector<int>& values) {
    out += name;
    out += "=";
    for (size_t i = 0; i < values.size(); i++) {
        if (i) out += ",";
        out += std::to_string(values[i]);
    }
    out += "\n";
}

// Incumbent offset lines, shared verbatim by the v1 (R=0) and v2 (R>0)
// payloads so the R=0 payload stays byte-identical to the incumbent.
inline void append_incumbent_layout_lines(std::string& out, const Layout& layout) {
    append_layout_offset(out, "off_tok_emb", layout.off_tok_emb);
    append_layout_offsets(out, "off_ln1", layout.off_ln1);
    append_layout_offsets(out, "off_q", layout.off_q);
    append_layout_offsets(out, "off_k", layout.off_k);
    append_layout_offsets(out, "off_v", layout.off_v);
    append_layout_offsets(out, "off_out", layout.off_out);
    append_layout_offsets(out, "off_ln2", layout.off_ln2);
    append_layout_offsets(out, "off_gate", layout.off_gate);
    append_layout_offsets(out, "off_up", layout.off_up);
    append_layout_offsets(out, "off_down", layout.off_down);
    append_layout_offset(out, "off_ln_final", layout.off_ln_final);
    append_layout_offset(out, "off_head", layout.off_head);
    append_layout_offset(out, "off_mu", layout.off_mu);
    append_layout_offset(out, "off_tau", layout.off_tau);
    append_layout_offset(out, "off_ssm_wdown", layout.off_ssm_wdown);
    append_layout_offset(out, "off_ssm_Ud", layout.off_ssm_Ud);
    append_layout_offset(out, "off_ssm_Ub", layout.off_ssm_Ub);
    append_layout_offset(out, "off_ssm_Uc", layout.off_ssm_Uc);
    append_layout_offsets(out, "off_ssm_A", layout.off_ssm_A);
    append_layout_offsets(out, "off_ssm_D", layout.off_ssm_D);
}

// Canonical layout payload version string for a layout. Single source of
// truth shared by layout_identity_payload and the train/infer startup
// markers, so the printed marker can never diverge from the payload.
inline std::string layout_payload_version(const Layout& layout) {
    return layout.iterative_R == 0 ? "m5-host-parameter-layout-v1"
                                   : "m5-host-parameter-layout-v2";
}

inline std::string layout_identity_payload(const Layout& layout) {
    if (layout.iterative_R == 0) {
        // Incumbent v1 payload, byte-identical (default-off identity).
        std::string out = layout_payload_version(layout) + "\n";
        append_incumbent_layout_lines(out, layout);
        append_layout_offset(out, "num_params", layout.num_params);
        return out;
    }
    // Arm E enabled layout: explicitly versioned v2 payload binding the
    // iterative readout tail. The layout SHA (and therefore the V2
    // checkpoint identity) differs from every R=0 layout, so an incumbent
    // checkpoint fails closed instead of silently loading into this layout.
    std::string out = layout_payload_version(layout) + "\n";
    append_incumbent_layout_lines(out, layout);
    append_layout_offset(out, "off_it_W1", layout.off_it_W1);
    append_layout_offset(out, "off_it_W2", layout.off_it_W2);
    append_layout_offset(out, "off_it_W3", layout.off_it_W3);
    append_layout_offset(out, "off_it_step", layout.off_it_step);
    append_layout_offset(out, "it_R", layout.iterative_R);
    append_layout_offset(out, "num_params", layout.num_params);
    return out;
}

inline std::string layout_sha256(const Layout& layout) {
    return option_roles_detail::sha256_hex(layout_identity_payload(layout));
}

inline option_roles_detail::CheckpointContext checkpoint_context_from_layout(
    const ModelConfig& cfg, const Layout& layout, bool allow_pinned_v162_raw = false) {
    return checkpoint_context_from_layout_sha(
        cfg, layout.num_params, param_init::layout_sha256(layout),
        allow_pinned_v162_raw);
}

// Arm E iterative-readout tail init, fixed draw order: W1 [d,rb] and
// W2 [d,rb] at proj_std (projection convention), W3 [rb,d] at 1/sqrt(rb)
// (low-rank map convention, like the Gem 4 U_* maps), step embedding [R,d]
// at emb_std (embedding convention). `out` must point at the contiguous
// tail starting at off_it_W1 (W1 | W2 | W3 | step). The caller chooses the
// RNG stream: the from-scratch fill continues the incumbent stream (drawn
// last, so all incumbent draws are untouched); the warm-start-style
// derivation uses a dedicated fresh stream (documented non-goal: the
// derived tail values are NOT the from-scratch draws, same precedent as
// src/warm_start.h appended-row init).
inline void draw_iterative_params(Rng& rng, float* out, int d, int R) {
    const float proj_std = 1.0f / std::sqrt((float)d);
    const float rb_std = 1.0f / std::sqrt((float)ITER_RB);
    const float emb_std = 0.02f;
    float* w1 = out;
    float* w2 = w1 + d * ITER_RB;
    float* w3 = w2 + d * ITER_RB;
    float* step = w3 + ITER_RB * d;
    for (int i = 0; i < d * ITER_RB; i++) w1[i] = rng.next_normal() * proj_std;
    for (int i = 0; i < d * ITER_RB; i++) w2[i] = rng.next_normal() * proj_std;
    for (int i = 0; i < ITER_RB * d; i++) w3[i] = rng.next_normal() * rb_std;
    for (int i = 0; i < R * d; i++) step[i] = rng.next_normal() * emb_std;
}

// Host-side initialization, fixed RNG draw order (deterministic). Fills
// host_params with exactly num_params floats.
inline void fill_host_params(const ModelConfig& cfg, const Layout& lay,
                             uint64_t seed, std::vector<float>& host_params) {
    const int d = cfg.d_model, ff = cfg.d_ff, V = cfg.vocab_size;
    const int L = cfg.n_layers, k_max = cfg.k_max;
    const int d_kv = cfg.d_kv();
    host_params.assign((size_t)lay.num_params, 0.0f);
    Rng rng(seed);
    const float emb_std = 0.02f;
    const float proj_std = 1.0f / std::sqrt((float)d);
    for (int i = 0; i < V * d; i++)
        host_params[lay.off_tok_emb + i] = rng.next_normal() * emb_std;
    for (int l = 0; l < L; l++) {
        for (int i = 0; i < d; i++) host_params[lay.off_ln1[l] + i] = 1.0f;
        if (layer_window(l) == -1) {
            // Consume the incumbent Q/K/V/O draw sequence in full. GQA keeps
            // the required K/V columns, so default MHA is byte-identical and
            // later parameter draws keep their incumbent values at KV2 too.
            for (int i = 0; i < d * d; i++) {
                const float q = rng.next_normal();
                const float k = rng.next_normal();
                const float v = rng.next_normal();
                const float out = rng.next_normal();
                host_params[lay.off_q[l] + i] = q * proj_std;
                const int row = i / d, col = i % d;
                if (col < d_kv) {
                    host_params[lay.off_k[l] + row * d_kv + col] = k * proj_std;
                    host_params[lay.off_v[l] + row * d_kv + col] = v * proj_std;
                }
                host_params[lay.off_out[l] + i] = out * proj_std;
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
    // Arm E iterative readout tail: drawn LAST from the same stream so every
    // incumbent draw keeps its bit-identical value (single-change isolation).
    if (lay.iterative_R > 0) {
        draw_iterative_params(rng, &host_params[lay.off_it_W1], d, lay.iterative_R);
    }
}

}  // namespace param_init
