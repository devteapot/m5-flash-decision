// CPU-only production-layout pins for the D256 Stage-2 transfer track.
// Build: g++ -std=c++17 -O2 -Wall -Wextra -Werror -I . tools/d256_stage2_layout_cpu_test.cpp -o d256_stage2_layout_cpu_test
#include "src/model.h"
#include "src/param_init.h"

#include <cstdio>
#include <string>

namespace {

struct Summary {
    int d_model;
    int n_heads;
    int n_layers;
    int d_ff;
    int num_params;
    std::string layout_sha256;
    std::string v1_identity;
    std::string v2_identity;
};

Summary summarize(const MetaInfo& meta, int d_model, int n_heads, int n_layers, int d_ff) {
    ModelConfig cfg = model_config_from_meta(meta);
    cfg.d_model = d_model;
    cfg.n_heads = n_heads;
    cfg.n_kv_heads = 0;
    cfg.native_tc_attn = 0;
    cfg.native_bwd_splitk = 0;
    cfg.n_layers = n_layers;
    cfg.d_ff = d_ff;
    cfg.compute_dtype = ComputeDtype::FP32;
    cfg.a1_pool = 1;
    const auto layout = param_init::compute_layout(cfg);
    const auto v1 = checkpoint_context_from_config(cfg, layout.num_params);
    const auto v2 = param_init::checkpoint_context_from_layout(cfg, layout);
    return {d_model, n_heads, n_layers, d_ff, layout.num_params,
            param_init::layout_sha256(layout),
            option_roles_detail::checkpoint_identity_sha256(v1),
            option_roles_detail::checkpoint_identity_sha256(v2)};
}

void print_summary(const Summary& s) {
    std::printf("LAYOUT_PIN D%d/H%d/L%d/F%d num_params=%d checkpoint_bytes=%d "
                "layout_sha256=%s v1_identity=%s v2_identity=%s\n",
                s.d_model, s.n_heads, s.n_layers, s.d_ff, s.num_params,
                92 + s.num_params * 4, s.layout_sha256.c_str(),
                s.v1_identity.c_str(), s.v2_identity.c_str());
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s TARGET_DATA_DIR\n", argv[0]);
        return 2;
    }
    try {
        const MetaInfo meta = load_meta(argv[1]);
        const Summary d128 = summarize(meta, 128, 4, 4, 512);
        const Summary d256 = summarize(meta, 256, 8, 4, 1024);
        const Summary l8 = summarize(meta, 256, 8, 8, 341);
        print_summary(d128);
        print_summary(d256);
        print_summary(l8);

        // Legacy regression pins from tools/test_checkpoint_v1_to_v2_migrate.py.
        if (d128.num_params != 3017856 ||
            d128.layout_sha256 != "d1a7250e4fcae2913c24a2fd2e600509eaf882c80e10edf7f9b2d165ae82f504" ||
            d128.v1_identity != "50008313ed6640bd7ccd3d195cd81014d2a9f38b24856f2071bb16100303f874" ||
            d128.v2_identity != "559c9c36ca1658a41cf16c27959a00c89f7188769844dbe62cb29ebf83d6c1d4") {
            std::fprintf(stderr, "D128 legacy layout regression\n");
            return 1;
        }
        // V1 is only role+vocab and therefore collides across these layouts.
        // V2 must bind the distinct parameter layouts for safe Stage-2 init.
        if (d256.v1_identity != d128.v1_identity ||
            d256.v2_identity == d128.v2_identity ||
            d256.layout_sha256 == d128.layout_sha256 ||
            d256.num_params == d128.num_params) {
            std::fprintf(stderr, "D256/V2 layout separation regression\n");
            return 1;
        }
        if (l8.num_params != 7249664 ||
            l8.layout_sha256 != "9d4864bde686bfa73de2233aa6fc70aa95eea2a2937492300bc7f85f3342aa4c" ||
            l8.v1_identity != "50008313ed6640bd7ccd3d195cd81014d2a9f38b24856f2071bb16100303f874" ||
            l8.v2_identity != "4880e9aa0969c3388cfd53890e21ef3775afb82c9f3f87829e99090a533c2546" ||
            l8.v1_identity != d256.v1_identity || l8.v2_identity == d256.v2_identity ||
            l8.v2_identity == d128.v2_identity || l8.layout_sha256 == d256.layout_sha256 ||
            l8.num_params == d256.num_params) {
            std::fprintf(stderr, "L8 layout/identity regression\n");
            return 1;
        }
        std::puts("D256_STAGE2_LAYOUT_CPU_PASS");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "D256_STAGE2_LAYOUT_ERROR: %s\n", error.what());
        return 1;
    }
}
