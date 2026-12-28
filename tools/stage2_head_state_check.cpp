// stage2_head_state_check.cpp — host-only measurement of what a stripped
// Stage-2 init checkpoint actually contains (seat pod-stage2-prep).
//
// Compares a stripped decision-context checkpoint against the production
// fresh-init draws (param_init::fill_host_params at the Stage-1 seed) region
// by region, to characterize honestly which parameters Stage-1 LM training
// actually updated:
//   - trunk regions (in the LM forward path) -> trained, deviate from init;
//   - the decision readout head (NOT in the LM forward/backward path,
//     src/model.cu:2880/2894) -> no task gradient; only decoupled weight
//     decay (wd=0.1, AdamW segment) applies, so ratios cluster near
//     (1 - lr*wd)^steps rather than 1.0.
//
// Usage: stage2_head_state_check <r3_pack_shard_dir> <stripped.bin> <seed>
//        [d_model n_heads n_layers d_ff]
// Prints aggregate-only stats (no raw parameter values).

#include "src/lm_bridge.h"
#include "src/lm_data.h"
#include "src/model.h"
#include "src/param_init.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

struct Arch {
    int d_model = 256, n_heads = 8, n_layers = 4, d_ff = 1024;
};

ModelConfig dec_config_for(const lm_data::LmMetaInfo& meta, const Arch& arch) {
    ModelConfig cfg = lm_data::model_config_from_lm_meta(meta);
    cfg.d_model = arch.d_model;
    cfg.n_heads = arch.n_heads;
    cfg.n_layers = arch.n_layers;
    cfg.d_ff = arch.d_ff;
    cfg.lm_mode = 0;
    return cfg;
}

struct RegionStats {
    const char* name;
    size_t begin, end;
    size_t n = 0, n_equal = 0, n_init_zero = 0;
    double ratio_min = 0, ratio_max = 0, ratio_sum = 0;
    double max_abs_diff = 0;
};

void accumulate(RegionStats& r, const float* a, const float* b) {
    for (size_t i = r.begin; i < r.end; i++) {
        r.n++;
        if (a[i] == b[i]) r.n_equal++;
        if (b[i] == 0.0f) { r.n_init_zero++; continue; }
        const double ratio = (double)a[i] / (double)b[i];
        if (r.n - r.n_init_zero == 1 || ratio < r.ratio_min) r.ratio_min = ratio;
        if (r.n - r.n_init_zero == 1 || ratio > r.ratio_max) r.ratio_max = ratio;
        r.ratio_sum += ratio;
        const double d = std::fabs((double)a[i] - (double)b[i]);
        if (d > r.max_abs_diff) r.max_abs_diff = d;
    }
}

void report(const RegionStats& r) {
    const size_t denom = r.n - r.n_init_zero;
    std::printf("REGION name=%s range=[%zu,%zu) n=%zu equal=%zu init_zero=%zu "
                "ratio_min=%.6f ratio_max=%.6f ratio_mean=%.6f max_abs_diff=%.6e\n",
                r.name, r.begin, r.end, r.n, r.n_equal, r.n_init_zero,
                r.ratio_min, r.ratio_max,
                denom ? r.ratio_sum / (double)denom : 0.0, r.max_abs_diff);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::printf("usage: %s <r3_pack_shard_dir> <stripped.bin> <seed> "
                    "[d n_h n_l n_ff]\n", argv[0]);
        return 2;
    }
    const std::string shard_dir = argv[1];
    const std::string stripped_path = argv[2];
    const uint64_t seed = std::stoull(argv[3]);
    Arch arch;
    if (argc >= 8) {
        arch.d_model = std::stoi(argv[4]);
        arch.n_heads = std::stoi(argv[5]);
        arch.n_layers = std::stoi(argv[6]);
        arch.d_ff = std::stoi(argv[7]);
    }
    try {
        const lm_data::LmMetaInfo meta = lm_data::load_lm_meta(shard_dir);
        const ModelConfig cfg = dec_config_for(meta, arch);
        const param_init::Layout lay = param_init::compute_layout(cfg);
        const auto ctx = checkpoint_context_from_config(
            cfg, (uint64_t)lay.num_params, cfg.vocab_size == 162);

        std::vector<float> init;
        param_init::fill_host_params(cfg, lay, seed, init);

        const std::vector<uint8_t> bytes = read_bytes(stripped_path);
        const auto payload = option_roles_detail::decode_checkpoint(bytes, ctx);
        if (payload.size != init.size() * sizeof(float)) {
            std::printf("SIZE_MISMATCH payload=%zu init=%zu\n",
                        payload.size, init.size() * sizeof(float));
            return 1;
        }
        const float* got = (const float*)payload.data;

        std::printf("LAYOUT num_params=%d off_tok_emb=%d off_ln_final=%d "
                    "off_head=%d off_mu=%d off_tau=%d off_lm_head=%d "
                    "vocab_size=%d role=%s vocab_sha=%s\n",
                    lay.num_params, lay.off_tok_emb, lay.off_ln_final,
                    lay.off_head, lay.off_mu, lay.off_tau, lay.off_lm_head,
                    cfg.vocab_size, cfg.option_roles.role_image_sha256.c_str(),
                    cfg.vocab_sha256.c_str());

        // Regions from consecutive layout offsets (decision layout).
        std::vector<std::pair<const char*, std::pair<size_t, size_t>>> regions;
        regions.push_back({"tok_emb", {0, (size_t)lay.off_ln1[0]}});
        regions.push_back({"trunk_layers", {(size_t)lay.off_ln1[0],
                                            (size_t)lay.off_ln_final}});
        regions.push_back({"ln_final", {(size_t)lay.off_ln_final,
                                        (size_t)lay.off_head}});
        // decision head runs from off_head to the next offset after it
        size_t head_end = lay.num_params;
        for (int off : {lay.off_mu, lay.off_tau, lay.off_ssm_wdown}) {
            if (off > lay.off_head && (size_t)off < head_end) head_end = (size_t)off;
        }
        regions.push_back({"decision_head", {(size_t)lay.off_head, head_end}});
        if (lay.off_mu > lay.off_head) {
            regions.push_back({"mu_tau_maps", {(size_t)lay.off_mu,
                                               (size_t)lay.num_params}});
        }

        for (auto& [name, range] : regions) {
            RegionStats r{name, range.first, range.second};
            accumulate(r, got, init.data());
            report(r);
        }
        // whole-vector summary
        RegionStats all{"ALL", 0, init.size()};
        accumulate(all, got, init.data());
        report(all);
        std::printf("HEAD_STATE_CHECK_DONE\n");
        return 0;
    } catch (const std::exception& e) {
        std::printf("CHECK_THROW %s\n", e.what());
        return 1;
    }
}
