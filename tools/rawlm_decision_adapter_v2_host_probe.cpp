// Current-HEAD CPU-only Raw-LM host interface probe; no dataset rows or CUDA.
#include "tools/rawlm_decision_adapter.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace {

const char kSourceMetaSha[] = "e4ec9733b42d7fbdd6da86db1db48374e3d1bf904bc3e027766083ae92014cd5";
const char kSourceVocabSha[] = "fb4e0399e85d833d01b53d5d59fb107fedb8e49a6b1b33704929082e6557c565";
const char kTargetMetaSha[] = "b8e9df065ba56655579f4e7cc3bd392b0d1fcbea651c8aef3d87cbaf5191e748";
const char kTargetVocabSha[] = "7622e1e37e30d1866d3b4536a9e6c6d796791856522789dac5a9407e5799bdac";
const char kTargetRoleSha[] = "05480afe1612f4204386d5dae0e01135c4e5668c51a2c078413bc782725ec10a";
const char kTargetIdentity[] = "50008313ed6640bd7ccd3d195cd81014d2a9f38b24856f2071bb16100303f874";

int checks = 0;
void check(bool condition, const std::string& message) {
    checks++;
    if (!condition) throw std::runtime_error("RAWLM HOST PROBE FAILED: " + message);
}

std::string parent_path(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? "." : (slash == 0 ? "/" : path.substr(0, slash));
}

std::vector<uint8_t> read_private(const std::string& path) {
    struct stat st {}, parent {};
    check(::lstat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && !S_ISLNK(st.st_mode) &&
          (st.st_mode & 0777) == 0600, "private mode-0600 input " + path);
    const std::string parent_name = parent_path(path);
    check(::lstat(parent_name.c_str(), &parent) == 0 && S_ISDIR(parent.st_mode) &&
          !S_ISLNK(parent.st_mode) && (parent.st_mode & 0777) == 0700,
          "private mode-0700 parent " + parent_name);
    return read_bytes(path);
}

struct SourcePin {
    uint64_t step;
    const char* sha256;
    const char* path;
};

}  // namespace

int main(int argc, char** argv) {
    try {
        check(argc == 6, "usage: host_probe SOURCE_META SOURCE_VOCAB TARGET_DIR SOURCE45056 SOURCE65536");
        const std::string source_meta_path = argv[1], source_vocab_path = argv[2], target_dir = argv[3];
        const SourcePin pins[] = {
            {45056, "09692a3e558aeafc3360d825c744251e7eb1336dad2f3f686b4e464bd8e15128", argv[4]},
            {65536, "b79f9cd5bc113841c3167c0d257e0295f4dd3c0f2906a05242486c33616d36ea", argv[5]},
        };
        const auto source_meta_bytes = read_private(source_meta_path);
        const auto source_vocab_bytes = read_private(source_vocab_path);
        const auto target_meta_bytes = read_private(target_dir + "/meta.json");
        const auto target_vocab_bytes = read_private(target_dir + "/vocab.json");
        check(option_roles_detail::sha256_hex(source_meta_bytes) == kSourceMetaSha, "source meta SHA pin");
        check(option_roles_detail::sha256_hex(target_meta_bytes) == kTargetMetaSha, "target meta SHA pin");
        const auto source_meta = rawlm_decision_adapter::parse_source_meta(source_meta_bytes);
        const auto source_vocab = rawlm_decision_adapter::parse_vocab_bytes(source_vocab_bytes);
        const auto target_vocab = rawlm_decision_adapter::parse_vocab_bytes(target_vocab_bytes);
        check(source_vocab.sha256 == kSourceVocabSha && target_vocab.sha256 == kTargetVocabSha,
              "source/target vocab SHA pins");
        check(source_meta.vocab_sha256 == source_vocab.sha256 &&
              source_meta.vocab_size == 16374 && source_vocab.tokens.size() == 16374 &&
              target_vocab.tokens.size() == 16384 && source_meta.max_seq_len == 1024 &&
              source_meta.payload_capacity == 1022 && source_meta.pad_id == 0 &&
              source_meta.unk_id == 1 && source_meta.bos_id == 2 && source_meta.eos_id == 3 &&
              source_meta.rejected_decide_id == 4,
              "source meta/vocab cross-identity");

        const JsonValue target_meta_json = parse_json(
            std::string(target_meta_bytes.begin(), target_meta_bytes.end()));
        option_roles_detail::validate_unique_keys(target_meta_json);
        check(rawlm_decision_adapter::json_string(target_meta_json, "checkpoint_identity_sha256") ==
              kTargetIdentity, "target meta identity cross-check");
        const MetaInfo meta = load_meta(target_dir);
        check(read_private(target_dir + "/meta.json") == target_meta_bytes &&
              read_private(target_dir + "/vocab.json") == target_vocab_bytes,
              "target files stable during production load_meta");
        ModelConfig target = model_config_from_meta(meta);
        target.d_model = 128; target.n_heads = 4; target.n_layers = 4; target.d_ff = 512;
        check(target.vocab_size == 16384 && target.d_model == 128 && target.n_heads == 4 &&
              target.n_layers == 4 && target.d_ff == 512 && target.max_seq_len == 1024 &&
              target.k_max == 8 && target.pad_id == 0 && meta.unk_id == 1 && meta.cls_id == 2 &&
              target.sep_id == 3 && target.decide_id == 4 && target.vocab_sha256 == kTargetVocabSha &&
              target.option_roles.role_image_sha256 == kTargetRoleSha,
              "production target shape/vocab/role");
        const uint64_t target_num_params = param_init::compute_layout(target).num_params;
        check(target_num_params == 3017856, "production target parameter count");
        const auto target_ctx = checkpoint_context_from_config(target, target_num_params);
        check(option_roles_detail::checkpoint_identity_sha256(target_ctx) == kTargetIdentity,
              "production target checkpoint identity");

        uint64_t finite_values = 0;
        for (const auto& pin : pins) {
            const auto bytes = read_private(pin.path);
            check(option_roles_detail::sha256_hex(bytes) == pin.sha256, "source checkpoint SHA pin");
            const auto raw = rawlm_decision_adapter::decode_raw_checkpoint(bytes);
            rawlm_decision_adapter::RawConfig expected;
            expected.vocab_size = 16374; expected.d_model = 128; expected.n_heads = 4;
            expected.n_layers = 4; expected.d_ff = 512; expected.max_seq_len = 1024;
            expected.pad_id = 0; expected.unk_id = 1; expected.bos_id = 2; expected.eos_id = 3;
            expected.rejected_decide_id = 4; expected.seed = 44; expected.step = pin.step;
            check(raw.config == expected && raw.layout.num_params == 5241472 &&
                  raw.params.size() == 5241472 && bytes.size() == 20965968,
                  "Raw-LM header/architecture/parameter count");
            check(source_meta.vocab_size == raw.config.vocab_size &&
                  source_meta.max_seq_len == raw.config.max_seq_len &&
                  source_meta.payload_capacity == raw.config.max_seq_len - 2 &&
                  source_meta.pad_id == raw.config.pad_id && source_meta.unk_id == raw.config.unk_id &&
                  source_meta.bos_id == raw.config.bos_id && source_meta.eos_id == raw.config.eos_id &&
                  source_meta.rejected_decide_id == raw.config.rejected_decide_id,
                  "source meta/checkpoint cross-identity");
            bool finite = true;
            for (float value : raw.params) finite = finite && std::isfinite(value);
            check(finite, "all Raw-LM source values finite");
            finite_values += raw.params.size();
            bool decision_rejected = false;
            try {
                (void)option_roles_detail::decode_checkpoint(bytes, target_ctx);
            } catch (const std::exception&) {
                decision_rejected = true;
            }
            check(decision_rejected, "production decision decoder rejects Raw-LM domain");
            check(read_private(pin.path) == bytes, "source remains byte-identical");
            std::cout << "RAWLM_HOST_PROBE_PASS step=" << pin.step << " sha256=" << pin.sha256
                      << " finite_values=" << raw.params.size()
                      << " decision_domain_rejected=true\n";
        }
        check(finite_values == 10482944, "aggregate finite-value count");
        std::cout << "RAWLM_HOST_PROBE_SUITE_PASS checks=" << checks << " checkpoints=2"
                  << " finite_values=" << finite_values << " target_identity=" << kTargetIdentity << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
