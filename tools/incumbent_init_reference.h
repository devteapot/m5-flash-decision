#pragma once
// incumbent_init_reference.h — GENERATED REFERENCE, do not edit.
//
// Verbatim transcription of the parameter-layout + host-init blocks of
// CudaModel::init() at rig/main commit
// 49c7ed2c428b18b745d6fff9a00ca91dbefcb820 (the incumbent algorithm this
// Gem4 port must preserve bit-identically). Only mechanical renames were
// applied (member off_xxx_ -> lay.off_xxx; the fail() lambda captures -> a
// namespace-level fail). The RNG draw sequence, order, and arithmetic are
// unchanged. Used only by tools/gem4_ssm_init_cpu_test.cpp.

#include "src/model.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace incumbent_reference {

struct Layout {
    int off_tok_emb = 0;
    std::vector<int> off_ln1, off_q, off_k, off_v, off_out;
    std::vector<int> off_ln2, off_gate, off_up, off_down;
    int off_ln_final = 0, off_head = 0;
    int off_mu = 0, off_tau = 0;
    int num_params = 0;
};

[[noreturn]] inline void fail(const std::string& msg) {
    std::fprintf(stderr, "model init error: %s\n", msg.c_str());
    std::exit(1);
}

inline void compute(const ModelConfig& cfg, uint64_t seed, Layout& lay,
                    std::vector<float>& host_params) {
    const int d = cfg.d_model, ff = cfg.d_ff, V = cfg.vocab_size;
    const int L = cfg.n_layers, k_max = cfg.k_max;

    // --- begin verbatim transcription of 49c7ed2 CudaModel::init() ---
    auto checked_int_mul = [](int a, int b) {
        const int64_t n = (int64_t)a * (int64_t)b;
        if (n < 0 || n > std::numeric_limits<int>::max())
            fail("integer overflow in parameter layout");
        return (int)n;
    };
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
        lay.off_q[l] = off; add_off(checked_int_mul(d, d));
        lay.off_k[l] = off; add_off(checked_int_mul(d, d));
        lay.off_v[l] = off; add_off(checked_int_mul(d, d));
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
    lay.num_params = off;

    // Host-side initialization, fixed RNG draw order (deterministic).
    host_params.assign((size_t)lay.num_params, 0.0f);
    Rng rng(seed);
    float emb_std = 0.02f;
    float proj_std = 1.0f / std::sqrt((float)d);
    for (int i = 0; i < V * d; i++)
        host_params[lay.off_tok_emb + i] = rng.next_normal() * emb_std;
    for (int l = 0; l < L; l++) {
        for (int i = 0; i < d; i++) host_params[lay.off_ln1[l] + i] = 1.0f;
        for (int i = 0; i < d * d; i++) {
            host_params[lay.off_q[l] + i] = rng.next_normal() * proj_std;
            host_params[lay.off_k[l] + i] = rng.next_normal() * proj_std;
            host_params[lay.off_v[l] + i] = rng.next_normal() * proj_std;
            host_params[lay.off_out[l] + i] = rng.next_normal() * proj_std;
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
    // --- end verbatim transcription ---
}

}  // namespace incumbent_reference
