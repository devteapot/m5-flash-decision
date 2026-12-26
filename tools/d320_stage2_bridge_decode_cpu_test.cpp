// CPU-only decode negative controls for the F1280 -> D320 Stage-2 bridge init.
// Proves round-trip decode PASS under the new D320 V2 context and FAIL under
// the old D256 V2 context, old init under new V2 rejected, V1/V2 cross
// rejected, raw-under-decision rejected, and truncated/trailing/nonfinite
// rejected on the exact production decode/parse paths.
// Build: g++ -std=c++17 -O2 -Wall -Wextra -Werror -I . tools/d320_stage2_bridge_decode_cpu_test.cpp -o d320_stage2_bridge_decode_cpu_test
#include "src/model.h"
#include "src/param_init.h"
#include "tools/rawlm_decision_adapter.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

const char kD320LayoutSha[] = "1c4fd456e959caebe34b7152cd554cec0d178692f9a62a81f9effeead711f043";
const char kD320IdentitySha[] = "18e48d4949653bebfce6c77cae7d7af219fa4295922231c6bfe3087da4a8fee0";
const char kD256LayoutSha[] = "9bb4e46913aff7e09b95a1c8f01bf39765079812405ec0c69135876d251733fa";
const char kD256IdentitySha[] = "45219d24ce885299a3b7081e2e441832880925c5b5b93726b3e1ca9105fa6cfa";
const char kV1IdentitySha[] = "50008313ed6640bd7ccd3d195cd81014d2a9f38b24856f2071bb16100303f874";
constexpr uint64_t kD320Params = 19531840;
constexpr uint64_t kD256Params = 7837952;

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(in),
                                std::istreambuf_iterator<char>());
}

ModelConfig bridge_config(const MetaInfo& meta, int d_model, int n_heads,
                         int n_layers, int d_ff) {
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
    return cfg;
}

bool decode_rejected(const std::vector<uint8_t>& data,
                     const option_roles_detail::CheckpointContext& ctx) {
    try {
        (void)option_roles_detail::decode_checkpoint(data, ctx);
        return false;
    } catch (const std::exception&) {
        return true;
    }
}

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 6) {
        std::fprintf(stderr,
                     "usage: %s TARGET_DATA_DIR NEW_D320_V2_INIT OLD_D256_V2_INIT RAW_SOURCE LEGACY_V1_INIT\n",
                     argv[0]);
        return 2;
    }
    try {
        const MetaInfo meta = load_meta(argv[1]);
        const ModelConfig d320_cfg = bridge_config(meta, 320, 10, 10, 1280);
        const ModelConfig d256_cfg = bridge_config(meta, 256, 8, 4, 1024);
        const auto d320_layout = param_init::compute_layout(d320_cfg);
        const auto d256_layout = param_init::compute_layout(d256_cfg);
        require(static_cast<uint64_t>(d320_layout.num_params) == kD320Params, "d320 num_params pin");
        require(static_cast<uint64_t>(d256_layout.num_params) == kD256Params, "d256 num_params pin");
        require(param_init::layout_sha256(d320_layout) == kD320LayoutSha, "d320 layout pin");
        require(param_init::layout_sha256(d256_layout) == kD256LayoutSha, "d256 layout pin");
        const auto d320_ctx = param_init::checkpoint_context_from_layout(d320_cfg, d320_layout);
        const auto d256_ctx = param_init::checkpoint_context_from_layout(d256_cfg, d256_layout);
        require(option_roles_detail::checkpoint_identity_sha256(d320_ctx) == kD320IdentitySha,
                "d320 v2 identity pin");
        require(option_roles_detail::checkpoint_identity_sha256(d256_ctx) == kD256IdentitySha,
                "d256 v2 identity pin");
        const auto d320_v1_ctx = checkpoint_context_from_config(d320_cfg, kD320Params);
        require(option_roles_detail::checkpoint_identity_sha256(d320_v1_ctx) == kV1IdentitySha,
                "v1 identity pin");

        const auto new_init = read_file(argv[2]);
        const auto old_init = read_file(argv[3]);
        const auto raw_source = read_file(argv[4]);
        const auto legacy_v1 = read_file(argv[5]);
        require(new_init.size() == 92 + kD320Params * 4, "new init byte count");
        require(old_init.size() == 92 + kD256Params * 4, "old init byte count");

        // Round-trip decode PASS under the new D320 V2 context.
        const auto decoded = option_roles_detail::decode_checkpoint(new_init, d320_ctx);
        require(!decoded.legacy_raw && !decoded.legacy_role_only, "new init legacy flags");
        require(decoded.size == kD320Params * 4, "new init decoded size");
        require(std::memcmp(decoded.data, new_init.data() + 92, decoded.size) == 0,
                "new init decoded payload");
        const float* values = reinterpret_cast<const float*>(decoded.data);
        for (size_t i = 0; i < decoded.size / sizeof(float); i++)
            require(std::isfinite(values[i]), "new init nonfinite payload");

        // New output under the old D256 V2 context must be rejected.
        require(decode_rejected(new_init, d256_ctx), "new output accepted under old D256 context");
        // Old D256 init under the new D320 V2 context must be rejected.
        require(decode_rejected(old_init, d320_ctx), "old init accepted under new D320 context");
        // Sanity: the old init still decodes under its own D256 context.
        require(!decode_rejected(old_init, d256_ctx), "old init rejected under its own context");
        // V1/V2 cross: V2 output under the V1 context, and a legacy V1
        // checkpoint under the V2 context, must both be rejected.
        require(decode_rejected(new_init, d320_v1_ctx), "V2 output accepted under V1 context");
        require(decode_rejected(legacy_v1, d320_ctx), "legacy V1 accepted under V2 context");
        // Raw M5RAWLM1 source under the decision V2 context must be rejected.
        require(decode_rejected(raw_source, d320_ctx), "raw source accepted under decision context");
        // Truncated and trailing payloads must be rejected.
        auto truncated = new_init;
        truncated.pop_back();
        require(decode_rejected(truncated, d320_ctx), "truncated output accepted");
        auto trailing = new_init;
        trailing.push_back(0);
        require(decode_rejected(trailing, d320_ctx), "trailing-byte output accepted");
        // Nonfinite source parameters must be rejected on the production raw
        // parse path (decode_raw_checkpoint), independent of SHA pins.
        auto nonfinite_raw = raw_source;
        const uint32_t nan_bits = 0x7fc00000u;
        std::memcpy(nonfinite_raw.data() + 80, &nan_bits, sizeof(nan_bits));
        bool nonfinite_rejected = false;
        try {
            (void)rawlm_decision_adapter::decode_raw_checkpoint(nonfinite_raw);
        } catch (const std::exception&) {
            nonfinite_rejected = true;
        }
        require(nonfinite_rejected, "nonfinite raw source accepted");

        std::printf("D320_STAGE2_BRIDGE_DECODE_CPU_PASS roundtrip_v2=PASS "
                    "new_under_old_d256=REJECTED old_under_new_d320=REJECTED "
                    "v1_v2_cross=REJECTED raw_under_decision=REJECTED "
                    "truncated=REJECTED trailing=REJECTED nonfinite=REJECTED "
                    "d320_layout=%s d320_identity=%s num_params=%llu\n",
                    kD320LayoutSha, kD320IdentitySha,
                    static_cast<unsigned long long>(kD320Params));
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "D320_STAGE2_BRIDGE_DECODE_CPU_ERROR: %s\n", error.what());
        return 1;
    }
}
