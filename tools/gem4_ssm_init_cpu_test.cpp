// Hermetic CPU control for the Gem4 SSM port (rig/gem4-port): proves that at
// the same seed every INCUMBENT parameter init value is bit-identical to
// current rig/main (49c7ed2c428b18b745d6fff9a00ca91dbefcb820) and reports the
// exact parameter-count delta.
//
// The ported side is the REAL shipping code (src/param_init.h, the single
// source of truth used by CudaModel::init()); the incumbent side is the
// verbatim transcription of main's init in tools/incumbent_init_reference.h.
// No CUDA compiler, GPU, provider, pool, or dataset is used.
//
// Build: g++ -std=c++17 -O1 -Wall -Wextra -Werror -I.
//          tools/gem4_ssm_init_cpu_test.cpp -o /tmp/gem4_ssm_init_cpu_test
// Run:   /tmp/gem4_ssm_init_cpu_test

#include "src/param_init.h"
#include "tools/incumbent_init_reference.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

static int checks = 0;

static void check(bool condition, const std::string& message) {
    checks++;
    if (!condition) {
        std::cerr << "CHECK FAILED: " << message << "\n";
        std::exit(1);
    }
}

static bool bit_identical(const std::vector<float>& a, size_t off_a,
                          const std::vector<float>& b, size_t off_b, size_t n) {
    return std::memcmp(a.data() + off_a, b.data() + off_b, n * sizeof(float)) == 0;
}

struct Config {
    int V, d, H, L, ff, T, k_max;
    const char* name;
};

static void run_config(const Config& c, uint64_t seed) {
    ModelConfig cfg;
    cfg.vocab_size = c.V;
    cfg.d_model = c.d;
    cfg.n_heads = c.H;
    cfg.n_layers = c.L;
    cfg.d_ff = c.ff;
    cfg.max_seq_len = c.T;
    cfg.k_max = c.k_max;

    const std::string tag = std::string(c.name) + " seed=" + std::to_string(seed);

    // Incumbent reference (verbatim main 49c7ed2 init).
    incumbent_reference::Layout inc;
    std::vector<float> inc_params;
    incumbent_reference::compute(cfg, seed, inc, inc_params);

    // Ported side (real src/param_init.h code).
    const param_init::Layout port = param_init::compute_layout(cfg);
    std::vector<float> port_params;
    param_init::fill_host_params(cfg, port, seed, port_params);

    const int d = c.d, ff = c.ff, V = c.V, L = c.L, k_max = c.k_max;
    int n_scan = 0;
    for (int l = 0; l < L; l++) if (param_init::layer_window(l) != -1) n_scan++;

    // [1] incumbent closed-form param count (guards the reference itself)
    const int64_t inc_formula = (int64_t)V * d + (int64_t)L * (2LL * d + 4LL * d * d + 3LL * d * ff)
        + d + (int64_t)d * k_max + 2LL * d;
    check(inc.num_params == (int)inc_formula,
          tag + ": incumbent num_params matches closed form");
    check((int)inc_params.size() == inc.num_params, tag + ": incumbent buffer size");

    // [2] sentinels: q/k/v -1 exactly on scan layers; A/D -1 exactly on full layers
    for (int l = 0; l < L; l++) {
        const bool scan = param_init::layer_window(l) != -1;
        check((port.off_q[l] == -1) == scan && (port.off_k[l] == -1) == scan &&
              (port.off_v[l] == -1) == scan,
              tag + ": q/k/v -1 sentinel on layer " + std::to_string(l));
        check((port.off_ssm_A[l] == -1) == !scan && (port.off_ssm_D[l] == -1) == !scan,
              tag + ": A/D -1 sentinel on layer " + std::to_string(l));
        check(port.off_out[l] >= 0, tag + ": off_out present on layer " + std::to_string(l));
    }

    // [3] every incumbent parameter slot bit-identical to main at the same seed
    check(bit_identical(port_params, port.off_tok_emb, inc_params, inc.off_tok_emb, (size_t)V * d),
          tag + ": tok_emb bit-identical");
    for (int l = 0; l < L; l++) {
        const std::string lt = tag + " layer " + std::to_string(l);
        check(bit_identical(port_params, port.off_ln1[l], inc_params, inc.off_ln1[l], d),
              lt + ": ln1 bit-identical");
        if (param_init::layer_window(l) == -1) {
            check(bit_identical(port_params, port.off_q[l], inc_params, inc.off_q[l], (size_t)d * d),
                  lt + ": q bit-identical");
            check(bit_identical(port_params, port.off_k[l], inc_params, inc.off_k[l], (size_t)d * d),
                  lt + ": k bit-identical");
            check(bit_identical(port_params, port.off_v[l], inc_params, inc.off_v[l], (size_t)d * d),
                  lt + ": v bit-identical");
        }
        check(bit_identical(port_params, port.off_out[l], inc_params, inc.off_out[l], (size_t)d * d),
              lt + ": out bit-identical");
        check(bit_identical(port_params, port.off_ln2[l], inc_params, inc.off_ln2[l], d),
              lt + ": ln2 bit-identical");
        check(bit_identical(port_params, port.off_gate[l], inc_params, inc.off_gate[l], (size_t)d * ff),
              lt + ": gate bit-identical");
        check(bit_identical(port_params, port.off_up[l], inc_params, inc.off_up[l], (size_t)d * ff),
              lt + ": up bit-identical");
        check(bit_identical(port_params, port.off_down[l], inc_params, inc.off_down[l], (size_t)ff * d),
              lt + ": down bit-identical");
    }
    check(bit_identical(port_params, port.off_ln_final, inc_params, inc.off_ln_final, d),
          tag + ": ln_final bit-identical");
    check(bit_identical(port_params, port.off_head, inc_params, inc.off_head, (size_t)d * k_max),
          tag + ": head bit-identical");
    check(bit_identical(port_params, port.off_mu, inc_params, inc.off_mu, d),
          tag + ": mu bit-identical");
    check(bit_identical(port_params, port.off_tau, inc_params, inc.off_tau, d),
          tag + ": tau bit-identical");

    // [4] exact parameter-count delta vs closed form
    const int64_t delta_formula = -(int64_t)n_scan * 3 * d * d
        + (int64_t)d * param_init::SSM_R + 3LL * param_init::SSM_R * d
        + (int64_t)n_scan * 2 * d;
    const int delta = port.num_params - inc.num_params;
    check(delta == (int)delta_formula, tag + ": param-count delta matches closed form");
    check((int)port_params.size() == port.num_params, tag + ": ported buffer size");

    // [5] SSM params appended immediately after the incumbent tail (tau)
    check(port.off_ssm_wdown == port.off_tau + d, tag + ": SSM appended after tau");
    check(port.off_ssm_Ud == port.off_ssm_wdown + d * param_init::SSM_R, tag + ": U_D after W_down");
    check(port.off_ssm_Ub == port.off_ssm_Ud + param_init::SSM_R * d, tag + ": U_B after U_D");
    check(port.off_ssm_Uc == port.off_ssm_Ub + param_init::SSM_R * d, tag + ": U_C after U_B");

    // [6] layout contiguity: all segments tile [0, num_params) exactly
    std::vector<std::pair<int, int>> segs;  // (offset, size)
    segs.push_back({port.off_tok_emb, V * d});
    for (int l = 0; l < L; l++) {
        segs.push_back({port.off_ln1[l], d});
        if (param_init::layer_window(l) == -1) {
            segs.push_back({port.off_q[l], d * d});
            segs.push_back({port.off_k[l], d * d});
            segs.push_back({port.off_v[l], d * d});
        }
        segs.push_back({port.off_out[l], d * d});
        segs.push_back({port.off_ln2[l], d});
        segs.push_back({port.off_gate[l], d * ff});
        segs.push_back({port.off_up[l], d * ff});
        segs.push_back({port.off_down[l], ff * d});
    }
    segs.push_back({port.off_ln_final, d});
    segs.push_back({port.off_head, d * k_max});
    segs.push_back({port.off_mu, d});
    segs.push_back({port.off_tau, d});
    segs.push_back({port.off_ssm_wdown, d * param_init::SSM_R});
    segs.push_back({port.off_ssm_Ud, param_init::SSM_R * d});
    segs.push_back({port.off_ssm_Ub, param_init::SSM_R * d});
    segs.push_back({port.off_ssm_Uc, param_init::SSM_R * d});
    for (int l = 0; l < L; l++) {
        if (param_init::layer_window(l) == -1) continue;
        segs.push_back({port.off_ssm_A[l], d});
        segs.push_back({port.off_ssm_D[l], d});
    }
    std::sort(segs.begin(), segs.end());
    int cursor = 0;
    for (const auto& s : segs) {
        check(s.first == cursor, tag + ": layout contiguous at offset " + std::to_string(cursor));
        cursor += s.second;
    }
    check(cursor == port.num_params, tag + ": layout tiles [0, num_params)");

    // [7] SSM init value ranges: A in (-16,-1], D == 1.0, all finite
    for (int l = 0; l < L; l++) {
        if (param_init::layer_window(l) == -1) continue;
        for (int i = 0; i < d; i++) {
            const float a = port_params[port.off_ssm_A[l] + i];
            const float dd = port_params[port.off_ssm_D[l] + i];
            check(std::isfinite(a) && a > -16.0f && a <= -1.0f,
                  tag + ": A init in (-16,-1]");
            check(dd == 1.0f, tag + ": D init == 1.0");
        }
    }
    for (int i = 0; i < d * param_init::SSM_R; i++)
        check(std::isfinite(port_params[port.off_ssm_wdown + i]), tag + ": W_down finite");
    for (int base : {port.off_ssm_Ud, port.off_ssm_Ub, port.off_ssm_Uc})
        for (int i = 0; i < param_init::SSM_R * d; i++)
            check(std::isfinite(port_params[base + i]), tag + ": U_* finite");

    // [8] determinism: repeated fill is bit-identical
    std::vector<float> again;
    param_init::fill_host_params(cfg, port, seed, again);
    check(again == port_params, tag + ": repeated fill bit-identical");

    std::cout << "config " << c.name << " seed=" << seed
              << ": incumbent=" << inc.num_params
              << " ported=" << port.num_params
              << " delta=" << delta
              << " (scan_layers=" << n_scan << ") incumbent-bit-identical=PASS\n";
}

int main() {
    const Config configs[] = {
        // Real V162 training config (data/meta.json + train.cpp defaults)
        {162, 128, 4, 4, 512, 256, 8, "v162-real"},
        // Role-ready V180 configs (K8 and K16)
        {180, 128, 4, 4, 512, 256, 8, "v180-k8"},
        {180, 128, 4, 4, 512, 256, 16, "v180-k16"},
        // Layer-count edges (scan/full mixes)
        {162, 128, 4, 1, 512, 256, 8, "L1"},
        {162, 128, 4, 2, 512, 256, 8, "L2"},
        {162, 128, 4, 3, 512, 256, 8, "L3"},
        {162, 128, 4, 6, 512, 256, 8, "L6"},
        {162, 128, 4, 7, 512, 256, 8, "L7"},
        // Dim edges: d == SSM_R, small d, k_max edges
        {162, 32, 4, 4, 128, 256, 8, "d32"},
        {162, 64, 2, 5, 256, 128, 1, "d64-k1"},
        {96, 128, 4, 4, 512, 64, 16, "v96-k16"},
    };
    const uint64_t seeds[] = {0, 1, 42, 295059983, 0xFFFFFFFFFFFFFFFFULL};
    for (const auto& c : configs)
        for (uint64_t seed : seeds)
            run_config(c, seed);
    std::cout << "GEM4_SSM_INIT_CPU_TEST_OK checks=" << checks << "\n";
    return 0;
}
