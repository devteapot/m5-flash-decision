// Hermetic CPU control for the Option A lm_mode gate (pod-nl1-lm-design,
// lead Stage-1 ruling 2026-12-27; design+host proofs only).
//
// Proves, against the REAL shipping code (src/param_init.h + src/model.h):
//   [1] default-off byte identity: a field-default config (every field
//       assigned EXCEPT lm_mode, so the default member initializer applies),
//       an explicit lm_mode=0 config, and a genuinely default-constructed
//       ModelConfig (run_fully_default; lead ruling R5.2) each reproduce the
//       incumbent layout offsets and init values bit-identically vs the
//       verbatim pre-edit reference (tools/lm_mode_incumbent_reference.h,
//       generated from src/param_init.h at base commit
//       28a8ab1e8b3bdf73d0ed782546d87a06c637c5ad).
//   [2] lm_mode=1 appends off_lm_head [d, V] exactly at the END
//       (off_lm_head == base num_params, num_params == base + d*V) and the
//       first base floats are bit-identical to the lm_mode=0 init at the same
//       seed (draw-last init prefix equality).
//   [3] exact pins for the ruled config D256/H8/L4/F1024/V16543/k8:
//       base num_params 7878656 -> lm_mode num_params 12113664,
//       off_lm_head = 7878656, tail = 4235008 floats.
//   [4] invalid lm_mode values fail closed (exit 1, checked via fork).
//   [5] layout contiguity: all segments tile [0, num_params) exactly.
//
// No CUDA compiler, GPU, provider, pool, or dataset is used.
//
// Build: g++ -std=c++17 -O1 -Wall -Wextra -Werror -I.
//          tools/lm_layout_cpu_test.cpp -o /tmp/lm_layout_cpu_test
// Run:   /tmp/lm_layout_cpu_test

#include "src/param_init.h"
#include "tools/lm_mode_incumbent_reference.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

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

static ModelConfig make_cfg(const Config& c, int lm_mode) {
    ModelConfig cfg;
    cfg.vocab_size = c.V;
    cfg.d_model = c.d;
    cfg.n_heads = c.H;
    cfg.n_layers = c.L;
    cfg.d_ff = c.ff;
    cfg.max_seq_len = c.T;
    cfg.k_max = c.k_max;
    cfg.lm_mode = lm_mode;
    return cfg;
}

// Builds a config assigning every field EXCEPT lm_mode, so the default member
// initializer (lm_mode = 0) applies — the genuinely-default lm_mode path
// (lead ruling R5.2: the previous variant still assigned lm_mode via
// make_cfg, overstating default coverage).
static ModelConfig make_cfg_field_default(const Config& c) {
    ModelConfig cfg;
    cfg.vocab_size = c.V;
    cfg.d_model = c.d;
    cfg.n_heads = c.H;
    cfg.n_layers = c.L;
    cfg.d_ff = c.ff;
    cfg.max_seq_len = c.T;
    cfg.k_max = c.k_max;
    return cfg;  // lm_mode never assigned
}

static void check_contiguous(const param_init::Layout& lay, const Config& c,
                             const std::string& tag) {
    const int d = c.d, ff = c.ff, V = c.V, L = c.L, k_max = c.k_max;
    std::vector<std::pair<int, int>> segs;  // (offset, size)
    segs.push_back({lay.off_tok_emb, V * d});
    for (int l = 0; l < L; l++) {
        segs.push_back({lay.off_ln1[l], d});
        if (param_init::layer_window(l) == -1) {
            segs.push_back({lay.off_q[l], d * d});
            segs.push_back({lay.off_k[l], d * d});
            segs.push_back({lay.off_v[l], d * d});
        }
        segs.push_back({lay.off_out[l], d * d});
        segs.push_back({lay.off_ln2[l], d});
        segs.push_back({lay.off_gate[l], d * ff});
        segs.push_back({lay.off_up[l], d * ff});
        segs.push_back({lay.off_down[l], ff * d});
    }
    segs.push_back({lay.off_ln_final, d});
    segs.push_back({lay.off_head, d * k_max});
    segs.push_back({lay.off_mu, d});
    segs.push_back({lay.off_tau, d});
    segs.push_back({lay.off_ssm_wdown, d * param_init::SSM_R});
    segs.push_back({lay.off_ssm_Ud, param_init::SSM_R * d});
    segs.push_back({lay.off_ssm_Ub, param_init::SSM_R * d});
    segs.push_back({lay.off_ssm_Uc, param_init::SSM_R * d});
    for (int l = 0; l < L; l++) {
        if (param_init::layer_window(l) == -1) continue;
        segs.push_back({lay.off_ssm_A[l], d});
        segs.push_back({lay.off_ssm_D[l], d});
    }
    if (lay.off_lm_head >= 0) segs.push_back({lay.off_lm_head, d * V});
    std::sort(segs.begin(), segs.end());
    int cursor = 0;
    for (const auto& s : segs) {
        check(s.first == cursor,
              tag + ": layout contiguous at offset " + std::to_string(cursor));
        cursor += s.second;
    }
    check(cursor == lay.num_params, tag + ": layout tiles [0, num_params)");
}

static void run_config(const Config& c, uint64_t seed) {
    const std::string tag = std::string(c.name) + " seed=" + std::to_string(seed);
    const int d = c.d, V = c.V;

    // Incumbent reference (verbatim pre-edit param_init.h at 28a8ab1).
    ModelConfig cfg_ref = make_cfg(c, 0);
    const lm_incumbent_reference::Layout inc =
        lm_incumbent_reference::compute_layout(cfg_ref);
    std::vector<float> inc_params;
    lm_incumbent_reference::fill_host_params(cfg_ref, inc, seed, inc_params);

    // [1] default-off byte identity across two construction variants:
    //   "field-default": every field assigned EXCEPT lm_mode (default member
    //     initializer applies; lead ruling R5.2);
    //   "explicit0": lm_mode assigned 0 explicitly.
    // A genuinely default-constructed ModelConfig is covered separately in
    // run_fully_default (once per seed).
    for (int variant = 0; variant < 2; variant++) {
        ModelConfig cfg =
            (variant == 0) ? make_cfg_field_default(c) : make_cfg(c, 0);
        const param_init::Layout lay = param_init::compute_layout(cfg);
        std::vector<float> params;
        param_init::fill_host_params(cfg, lay, seed, params);
        const std::string vt =
            tag + (variant == 0 ? " field-default" : " explicit0");
        check(lay.num_params == inc.num_params, vt + ": num_params identical");
        check((int)params.size() == inc.num_params, vt + ": buffer size");
        check(lay.off_lm_head == -1, vt + ": off_lm_head -1 sentinel");
        check(lay.off_tok_emb == inc.off_tok_emb &&
              lay.off_ln_final == inc.off_ln_final &&
              lay.off_head == inc.off_head && lay.off_mu == inc.off_mu &&
              lay.off_tau == inc.off_tau &&
              lay.off_ssm_wdown == inc.off_ssm_wdown &&
              lay.off_ssm_Ud == inc.off_ssm_Ud &&
              lay.off_ssm_Ub == inc.off_ssm_Ub &&
              lay.off_ssm_Uc == inc.off_ssm_Uc,
              vt + ": scalar offsets identical");
        for (int l = 0; l < c.L; l++) {
            check(lay.off_ln1[l] == inc.off_ln1[l] &&
                  lay.off_q[l] == inc.off_q[l] && lay.off_k[l] == inc.off_k[l] &&
                  lay.off_v[l] == inc.off_v[l] && lay.off_out[l] == inc.off_out[l] &&
                  lay.off_ln2[l] == inc.off_ln2[l] &&
                  lay.off_gate[l] == inc.off_gate[l] &&
                  lay.off_up[l] == inc.off_up[l] &&
                  lay.off_down[l] == inc.off_down[l] &&
                  lay.off_ssm_A[l] == inc.off_ssm_A[l] &&
                  lay.off_ssm_D[l] == inc.off_ssm_D[l],
                  vt + ": layer " + std::to_string(l) + " offsets identical");
        }
        check(bit_identical(params, 0, inc_params, 0, (size_t)inc.num_params),
              vt + ": init values bit-identical to incumbent reference");
        check_contiguous(lay, c, vt);
    }

    // [2] lm_mode=1: tail append + draw-last prefix equality.
    const ModelConfig cfg_dec = make_cfg(c, 0);
    const ModelConfig cfg_lm = make_cfg(c, 1);
    const param_init::Layout lay_dec = param_init::compute_layout(cfg_dec);
    const param_init::Layout lay_lm = param_init::compute_layout(cfg_lm);
    std::vector<float> params_dec, params_lm;
    param_init::fill_host_params(cfg_dec, lay_dec, seed, params_dec);
    param_init::fill_host_params(cfg_lm, lay_lm, seed, params_lm);

    const int64_t head = (int64_t)d * (int64_t)V;
    check(lay_lm.off_lm_head == lay_dec.num_params, tag + ": off_lm_head at tail");
    check(lay_lm.num_params == lay_dec.num_params + (int)head,
          tag + ": lm num_params == base + d*V");
    check((int)params_lm.size() == lay_lm.num_params, tag + ": lm buffer size");
    check(bit_identical(params_lm, 0, params_dec, 0, (size_t)lay_dec.num_params),
          tag + ": lm init prefix bit-identical to decision init (draw-last)");
    for (int i = 0; i < d * V; i++)
        check(std::isfinite(params_lm[lay_lm.off_lm_head + i]),
              tag + ": lm head init finite");
    check_contiguous(lay_lm, c, tag + " lm");

    // determinism: repeated fill is bit-identical
    std::vector<float> again;
    param_init::fill_host_params(cfg_lm, lay_lm, seed, again);
    check(again == params_lm, tag + ": repeated lm fill bit-identical");

    // [3] exact pins for the ruled target config.
    if (c.V == 16543 && c.d == 256 && c.H == 8 && c.L == 4 && c.ff == 1024 &&
        c.k_max == 8) {
        check(lay_dec.num_params == 7878656, tag + ": PIN base num_params 7878656");
        check(lay_lm.num_params == 12113664, tag + ": PIN lm num_params 12113664");
        check(lay_lm.off_lm_head == 7878656, tag + ": PIN off_lm_head 7878656");
        check(lay_lm.num_params - lay_lm.off_lm_head == 4235008,
              tag + ": PIN lm tail 4235008");
        std::cout << "PIN target-d256 base=" << lay_dec.num_params
                  << " lm=" << lay_lm.num_params
                  << " off_lm_head=" << lay_lm.off_lm_head
                  << " tail=" << (lay_lm.num_params - lay_lm.off_lm_head) << "\n";
    }

    std::cout << "config " << c.name << " seed=" << seed
              << ": base=" << lay_dec.num_params << " lm=" << lay_lm.num_params
              << " variants=field-default+explicit0"
              << " default-off-byte-identity=PASS prefix-equality=PASS\n";
}

// [1c] Genuinely default-constructed ModelConfig (lead ruling R5.2): every
// field at its default, lm_mode included (never assigned anywhere). The
// shipping code must reproduce the incumbent reference bit-identically on
// this config too.
static void run_fully_default(uint64_t seed) {
    const std::string tag = "fully-default seed=" + std::to_string(seed);
    ModelConfig cfg;  // genuinely default-constructed; lm_mode never assigned
    const lm_incumbent_reference::Layout inc =
        lm_incumbent_reference::compute_layout(cfg);
    std::vector<float> inc_params;
    lm_incumbent_reference::fill_host_params(cfg, inc, seed, inc_params);

    const param_init::Layout lay = param_init::compute_layout(cfg);
    std::vector<float> params;
    param_init::fill_host_params(cfg, lay, seed, params);

    check(lay.num_params == inc.num_params, tag + ": num_params identical");
    check((int)params.size() == inc.num_params, tag + ": buffer size");
    check(lay.off_lm_head == -1, tag + ": off_lm_head -1 sentinel");
    check(lay.off_tok_emb == inc.off_tok_emb &&
          lay.off_ln_final == inc.off_ln_final &&
          lay.off_head == inc.off_head && lay.off_mu == inc.off_mu &&
          lay.off_tau == inc.off_tau &&
          lay.off_ssm_wdown == inc.off_ssm_wdown &&
          lay.off_ssm_Ud == inc.off_ssm_Ud &&
          lay.off_ssm_Ub == inc.off_ssm_Ub &&
          lay.off_ssm_Uc == inc.off_ssm_Uc,
          tag + ": scalar offsets identical");
    for (size_t l = 0; l < inc.off_ln1.size(); l++) {
        check(lay.off_ln1[l] == inc.off_ln1[l] &&
              lay.off_q[l] == inc.off_q[l] && lay.off_k[l] == inc.off_k[l] &&
              lay.off_v[l] == inc.off_v[l] && lay.off_out[l] == inc.off_out[l] &&
              lay.off_ln2[l] == inc.off_ln2[l] &&
              lay.off_gate[l] == inc.off_gate[l] &&
              lay.off_up[l] == inc.off_up[l] &&
              lay.off_down[l] == inc.off_down[l] &&
              lay.off_ssm_A[l] == inc.off_ssm_A[l] &&
              lay.off_ssm_D[l] == inc.off_ssm_D[l],
              tag + ": layer " + std::to_string(l) + " offsets identical");
    }
    check(bit_identical(params, 0, inc_params, 0, (size_t)inc.num_params),
          tag + ": init values bit-identical to incumbent reference");
    std::cout << "fully-default ModelConfig seed=" << seed
              << ": num_params=" << lay.num_params
              << " default-off-byte-identity=PASS\n";
}

// [4] invalid lm_mode must fail closed (param_init::fail exits with code 1).
static void run_invalid_lm_mode() {
    for (int bad : {-1, 2, 7}) {
        const pid_t pid = fork();
        if (pid == 0) {
            // Child: silence stderr and trigger the fail-closed exit.
            freopen("/dev/null", "w", stderr);
            ModelConfig cfg = make_cfg({96, 32, 2, 4, 64, 128, 4, "bad"}, bad);
            const param_init::Layout lay = param_init::compute_layout(cfg);
            std::vector<float> params;
            param_init::fill_host_params(cfg, lay, 0, params);
            _exit(0);  // must not reach here
        }
        int status = 0;
        check(waitpid(pid, &status, 0) == pid, "fork/waitpid failed");
        check(WIFEXITED(status) && WEXITSTATUS(status) == 1,
              "invalid lm_mode=" + std::to_string(bad) + " must exit(1)");
    }
    // layout/config sentinel mismatch must also fail closed
    {
        const pid_t pid = fork();
        if (pid == 0) {
            freopen("/dev/null", "w", stderr);
            ModelConfig cfg = make_cfg({96, 32, 2, 4, 64, 128, 4, "bad"}, 1);
            const param_init::Layout lay_dec =
                param_init::compute_layout(make_cfg({96, 32, 2, 4, 64, 128, 4, "bad"}, 0));
            std::vector<float> params;
            param_init::fill_host_params(cfg, lay_dec, 0, params);  // mismatched lay
            _exit(0);
        }
        int status = 0;
        check(waitpid(pid, &status, 0) == pid, "fork/waitpid failed");
        check(WIFEXITED(status) && WEXITSTATUS(status) == 1,
              "layout/config lm_mode mismatch must exit(1)");
    }
    std::cout << "invalid lm_mode fail-closed=PASS\n";
}

int main() {
    const Config configs[] = {
        // The ruled Stage-1 target: D256/H8/L4/F1024/V16543/k8 (T=4096).
        {16543, 256, 8, 4, 1024, 4096, 8, "target-d256"},
        // Small fast config (all-scan layers at L=2).
        {96, 32, 2, 2, 64, 128, 4, "small"},
        // Mixed scan/full layers (L=4: layers 0,1,3 scan; layer 2 full).
        {180, 128, 4, 4, 512, 256, 8, "v180-k8"},
        // Layer-count edges.
        {162, 128, 4, 1, 512, 256, 8, "L1"},
        {162, 64, 2, 3, 256, 128, 16, "L3-k16"},
        {162, 128, 4, 6, 512, 256, 8, "L6"},
        // Dim edges: d == V, k_max = 1.
        {64, 64, 4, 2, 128, 64, 1, "d64-v64-k1"},
    };
    const uint64_t seeds[] = {0, 1, 42, 295059983, 0xFFFFFFFFFFFFFFFFULL};
    for (const auto& c : configs)
        for (uint64_t seed : seeds)
            run_config(c, seed);
    for (uint64_t seed : seeds)
        run_fully_default(seed);
    run_invalid_lm_mode();
    std::cout << "LM_LAYOUT_CPU_TEST_OK checks=" << checks << "\n";
    return 0;
}
