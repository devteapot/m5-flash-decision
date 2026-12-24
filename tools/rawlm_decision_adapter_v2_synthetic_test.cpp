// Full-shape host-only synthetic tests for the reviewed mapping at step 10240.
// No trained checkpoint, OD row, CUDA device, network, or real-driver SHA bypass is used.
#include "tools/rawlm_decision_adapter.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace {

using rawlm_decision_adapter::AdaptOptions;
using rawlm_decision_adapter::RawConfig;
using rawlm_decision_adapter::SourceMeta;
using rawlm_decision_adapter::VocabInfo;

const char kSourceMetaSha[] = "e4ec9733b42d7fbdd6da86db1db48374e3d1bf904bc3e027766083ae92014cd5";
const char kSourceVocabSha[] = "fb4e0399e85d833d01b53d5d59fb107fedb8e49a6b1b33704929082e6557c565";
const char kTargetMetaSha[] = "b8e9df065ba56655579f4e7cc3bd392b0d1fcbea651c8aef3d87cbaf5191e748";
const char kTargetVocabSha[] = "7622e1e37e30d1866d3b4536a9e6c6d796791856522789dac5a9407e5799bdac";
const char kTargetRoleSha[] = "05480afe1612f4204386d5dae0e01135c4e5668c51a2c078413bc782725ec10a";
const char kTargetIdentity[] = "50008313ed6640bd7ccd3d195cd81014d2a9f38b24856f2071bb16100303f874";

int checks = 0;
void check(bool condition, const std::string& message) {
    checks++;
    if (!condition) throw std::runtime_error("V2 SYNTHETIC FAILED: " + message);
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

void append_u32(std::vector<uint8_t>& out, uint32_t value) {
    for (int i = 0; i < 4; i++) out.push_back(static_cast<uint8_t>(value >> (8 * i)));
}
void append_u64(std::vector<uint8_t>& out, uint64_t value) {
    for (int i = 0; i < 8; i++) out.push_back(static_cast<uint8_t>(value >> (8 * i)));
}
void append_float(std::vector<uint8_t>& out, float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    append_u32(out, bits);
}

struct RawRep {
    int64_t ln_final = 0, head = 0, num = 0;
    std::vector<int64_t> ln1, q, k, v, out, ln2, gate, up, down;
};

RawRep raw_rep_independent(const RawConfig& c) {
    RawRep r;
    const int64_t d = c.d_model, ff = c.d_ff;
    int64_t pos = static_cast<int64_t>(c.vocab_size) * d;
    for (int l = 0; l < c.n_layers; l++) {
        r.ln1.push_back(pos); pos += d;
        r.q.push_back(pos); pos += d * d;
        r.k.push_back(pos); pos += d * d;
        r.v.push_back(pos); pos += d * d;
        r.out.push_back(pos); pos += d * d;
        r.ln2.push_back(pos); pos += d;
        r.gate.push_back(pos); pos += d * ff;
        r.up.push_back(pos); pos += d * ff;
        r.down.push_back(pos); pos += ff * d;
    }
    r.ln_final = pos; pos += d;
    r.head = pos; pos += d * c.vocab_size;
    r.num = pos;
    return r;
}

std::vector<uint8_t> make_raw_bytes(const RawConfig& c, const std::vector<float>& params,
                                    const RawRep& rep) {
    check(params.size() == static_cast<size_t>(rep.num) && rep.num == 5241472,
          "full-shape synthetic Raw-LM parameter count");
    std::vector<uint8_t> out = {'M','5','R','A','W','L','M','1'};
    append_u32(out, 1);
    append_u32(out, static_cast<uint32_t>(c.vocab_size));
    append_u32(out, static_cast<uint32_t>(c.d_model));
    append_u32(out, static_cast<uint32_t>(c.n_heads));
    append_u32(out, static_cast<uint32_t>(c.n_layers));
    append_u32(out, static_cast<uint32_t>(c.d_ff));
    append_u32(out, static_cast<uint32_t>(c.max_seq_len));
    append_u32(out, static_cast<uint32_t>(c.pad_id));
    append_u32(out, static_cast<uint32_t>(c.unk_id));
    append_u32(out, static_cast<uint32_t>(c.bos_id));
    append_u32(out, static_cast<uint32_t>(c.eos_id));
    append_u32(out, static_cast<uint32_t>(c.rejected_decide_id));
    append_u64(out, c.seed);
    append_u64(out, c.step);
    append_u64(out, static_cast<uint64_t>(rep.num));
    check(out.size() == 80, "synthetic Raw-LM 80-byte header");
    out.reserve(80 + params.size() * sizeof(float));
    for (float value : params) append_float(out, value);
    return out;
}

struct Fixture {
    RawConfig raw;
    SourceMeta source_meta;
    ModelConfig target;
    param_init::Layout target_layout;
    VocabInfo source_vocab;
    VocabInfo target_vocab;
    std::vector<uint8_t> source_meta_bytes;
    std::vector<float> control;
    AdaptOptions options;
};

Fixture make_fixture(const std::string& source_meta_path, const std::string& source_vocab_path,
                     const std::string& target_dir) {
    Fixture f;
    f.source_meta_bytes = read_private(source_meta_path);
    const auto source_vocab_bytes = read_private(source_vocab_path);
    const auto target_meta_bytes = read_private(target_dir + "/meta.json");
    const auto target_vocab_bytes = read_private(target_dir + "/vocab.json");
    check(option_roles_detail::sha256_hex(f.source_meta_bytes) == kSourceMetaSha,
          "synthetic source meta pin");
    check(option_roles_detail::sha256_hex(target_meta_bytes) == kTargetMetaSha,
          "synthetic target meta pin");
    f.source_meta = rawlm_decision_adapter::parse_source_meta(f.source_meta_bytes);
    f.source_vocab = rawlm_decision_adapter::parse_vocab_bytes(source_vocab_bytes);
    f.target_vocab = rawlm_decision_adapter::parse_vocab_bytes(target_vocab_bytes);
    check(f.source_vocab.sha256 == kSourceVocabSha && f.target_vocab.sha256 == kTargetVocabSha,
          "synthetic vocab pins");
    check(f.source_vocab.tokens.size() == 16374 && f.target_vocab.tokens.size() == 16384,
          "full-shape vocab sizes");

    const MetaInfo meta = load_meta(target_dir);
    check(read_private(target_dir + "/meta.json") == target_meta_bytes &&
          read_private(target_dir + "/vocab.json") == target_vocab_bytes,
          "target stable during production load_meta");
    f.target = model_config_from_meta(meta);
    f.target.d_model = 128; f.target.n_heads = 4; f.target.n_layers = 4; f.target.d_ff = 512;
    check(f.target.vocab_size == 16384 && f.target.max_seq_len == 1024 && f.target.k_max == 8 &&
          f.target.pad_id == 0 && meta.unk_id == 1 && meta.cls_id == 2 &&
          f.target.sep_id == 3 && f.target.decide_id == 4 &&
          f.target.option_roles.role_image_sha256 == kTargetRoleSha,
          "production target shape/role");
    f.target_layout = param_init::compute_layout(f.target);
    check(f.target_layout.num_params == 3017856, "production target parameter count");
    const auto ctx = checkpoint_context_from_config(f.target, f.target_layout.num_params);
    check(option_roles_detail::checkpoint_identity_sha256(ctx) == kTargetIdentity,
          "production target checkpoint identity");
    param_init::fill_host_params(f.target, f.target_layout, 42, f.control);
    check(f.control.size() == 3017856, "seed-42 control vector size");

    f.raw.vocab_size = 16374; f.raw.d_model = 128; f.raw.n_heads = 4;
    f.raw.n_layers = 4; f.raw.d_ff = 512; f.raw.max_seq_len = 1024;
    f.raw.pad_id = 0; f.raw.unk_id = 1; f.raw.bos_id = 2; f.raw.eos_id = 3;
    f.raw.rejected_decide_id = 4; f.raw.seed = 44; f.raw.step = 0;
    f.options.source_meta = f.source_meta;
    f.options.source_meta_sha256 = kSourceMetaSha;
    f.options.source_vocab_sha256 = kSourceVocabSha;
    f.options.target_config = f.target;
    f.options.target_num_params = 3017856;
    f.options.init_seed = 42;
    f.options.target_vocab_sha256 = kTargetVocabSha;
    f.options.target_role_image_sha256 = kTargetRoleSha;
    f.options.target_checkpoint_identity_sha256 = kTargetIdentity;
    return f;
}

struct SyntheticSource {
    RawConfig config;
    RawRep rep;
    std::vector<float> params;
    std::vector<uint8_t> bytes;
};

SyntheticSource make_source(const Fixture& f, uint64_t step) {
    SyntheticSource source;
    source.config = f.raw;
    source.config.step = step;
    source.rep = raw_rep_independent(source.config);
    source.params.resize(source.rep.num);
    for (size_t i = 0; i < source.params.size(); i++) {
        const int base = static_cast<int>(i % 19) - 9;
        const int step_bias = static_cast<int>((i / 19 + step) % 7);
        source.params[i] = static_cast<float>(base + step_bias) + 0.125f * static_cast<float>(i % 4);
    }
    source.bytes = make_raw_bytes(source.config, source.params, source.rep);
    return source;
}

void verify_positive(Fixture& f, uint64_t step) {
    SyntheticSource source = make_source(f, step);
    f.options.source_config = source.config;
    f.options.source_checkpoint_sha256 = option_roles_detail::sha256_hex(source.bytes);
    const std::string source_sha_before = f.options.source_checkpoint_sha256;
    const auto result = rawlm_decision_adapter::adapt(
        source.bytes, f.source_meta_bytes, f.source_vocab, f.target_vocab, f.options);

    std::vector<float> expected = f.control;
    std::vector<int> row_source(f.target_vocab.by_id.size(), -1);
    std::vector<char> row_action(f.target_vocab.by_id.size(), 'F');
    std::vector<bool> source_copied(source.config.vocab_size, false);
    const int64_t d = source.config.d_model;
    for (int target_id = 0; target_id < static_cast<int>(f.target_vocab.by_id.size()); target_id++) {
        const std::string& token = f.target_vocab.by_id[target_id];
        const auto it = f.source_vocab.tokens.find(token);
        const int source_id = target_id == 4 || it == f.source_vocab.tokens.end() ? -1 : it->second;
        row_source[target_id] = source_id;
        row_action[target_id] = source_id < 0 ? 'F' : 'C';
        if (source_id >= 0) {
            std::memcpy(expected.data() + static_cast<int64_t>(target_id) * d,
                        source.params.data() + static_cast<int64_t>(source_id) * d, d * sizeof(float));
            source_copied[source_id] = true;
        }
    }
    std::vector<int> unused_rows;
    for (int source_id = 0; source_id < source.config.vocab_size; source_id++)
        if (!source_copied[source_id]) unused_rows.push_back(source_id);
    uint64_t shared_strings = 0;
    for (const auto& item : f.source_vocab.tokens)
        if (f.target_vocab.tokens.count(item.first)) shared_strings++;
    const uint64_t copied_rows = std::count(row_action.begin(), row_action.end(), 'C');
    check(shared_strings == 7444 && copied_rows == 7443 && unused_rows.size() == 8931 &&
          row_action.size() - copied_rows == 8941, "independent full-shape embedding accounting");

    auto copy = [&](int64_t src, int64_t tgt, int64_t count) {
        std::memcpy(expected.data() + tgt, source.params.data() + src, count * sizeof(float));
    };
    for (int l = 0; l < source.config.n_layers; l++) {
        copy(source.rep.ln1[l], f.target_layout.off_ln1[l], d);
        copy(source.rep.ln2[l], f.target_layout.off_ln2[l], d);
        copy(source.rep.gate[l], f.target_layout.off_gate[l], d * source.config.d_ff);
        copy(source.rep.up[l], f.target_layout.off_up[l], d * source.config.d_ff);
        copy(source.rep.down[l], f.target_layout.off_down[l], d * source.config.d_ff);
    }
    copy(source.rep.ln_final, f.target_layout.off_ln_final, d);

    check(result.target_params.size() == expected.size() &&
          std::memcmp(result.target_params.data(), expected.data(), expected.size() * sizeof(float)) == 0,
          "ALL 3017856 target floats match independent synthetic expectation");
    bool finite = true;
    for (float value : result.target_params) finite = finite && std::isfinite(value);
    check(finite, "all synthetic target floats finite");
    for (int target_id = 0; target_id < static_cast<int>(row_source.size()); target_id++) {
        const int source_id = row_source[target_id];
        const float* actual = result.target_params.data() + static_cast<int64_t>(target_id) * d;
        const float* wanted = source_id < 0
            ? f.control.data() + static_cast<int64_t>(target_id) * d
            : source.params.data() + static_cast<int64_t>(source_id) * d;
        check(std::memcmp(actual, wanted, d * sizeof(float)) == 0,
              "synthetic embedding row interface ID " + std::to_string(target_id));
    }
    check(std::memcmp(result.target_params.data() + 4 * d, f.control.data() + 4 * d,
                      d * sizeof(float)) == 0 &&
          std::memcmp(result.target_params.data() + 4 * d, source.params.data() + 4 * d,
                      d * sizeof(float)) != 0,
          "Raw-LM ID 4 stays fresh at target ID 4");
    for (int l = 0; l < source.config.n_layers; l++) {
        if (param_init::layer_window(l) == -1) {
            check(f.target_layout.off_q[l] >= 0 && f.target_layout.off_k[l] >= 0 &&
                  f.target_layout.off_v[l] >= 0 &&
                  std::memcmp(result.target_params.data() + f.target_layout.off_q[l],
                              f.control.data() + f.target_layout.off_q[l], d * d * sizeof(float)) == 0 &&
                  std::memcmp(result.target_params.data() + f.target_layout.off_k[l],
                              f.control.data() + f.target_layout.off_k[l], d * d * sizeof(float)) == 0 &&
                  std::memcmp(result.target_params.data() + f.target_layout.off_v[l],
                              f.control.data() + f.target_layout.off_v[l], d * d * sizeof(float)) == 0,
                  "allocated Q/K/V stay fresh at layer " + std::to_string(l));
        } else {
            check(f.target_layout.off_q[l] == -1 && f.target_layout.off_k[l] == -1 &&
                  f.target_layout.off_v[l] == -1,
                  "unallocated Q/K/V sentinels at layer " + std::to_string(l));
        }
        check(f.target_layout.off_out[l] >= 0 &&
              std::memcmp(result.target_params.data() + f.target_layout.off_out[l],
                          f.control.data() + f.target_layout.off_out[l],
                          d * d * sizeof(float)) == 0,
              "output projection stays fresh at layer " + std::to_string(l));
    }
    check(std::memcmp(result.target_params.data() + f.target_layout.off_head,
                      f.control.data() + f.target_layout.off_head,
                      d * f.target.k_max * sizeof(float)) == 0,
          "decision readout head stays fresh");
    check(result.bytes.size() == 12071516 && result.blocks.size() == 61 &&
          result.aliases.size() == 5 && result.copied_floats == 1740288 &&
          result.fresh_floats == 1277568 && result.unused_source_floats == 3501184,
          "synthetic output size, 61 blocks, aliases, and float accounting");
    for (int i = 0; i < 5; i++) {
        const auto& alias = result.aliases[i];
        check(alias.id == i && alias.source_id == i && alias.target_id == i,
              "numeric special alias interface ID " + std::to_string(i));
    }
    check(result.aliases[4].action == "fresh_seed42_rawlm_rejected_decide",
          "fifth numeric alias records fresh rejected ID");
    const auto ctx = checkpoint_context_from_config(f.target, f.target_layout.num_params);
    const auto decoded = option_roles_detail::decode_checkpoint(result.bytes, ctx);
    check(!decoded.legacy_raw && !decoded.legacy_role_only && decoded.size == expected.size() * 4 &&
          std::memcmp(decoded.data, expected.data(), decoded.size) == 0,
          "synthetic production decode matches every target float");
    check(option_roles_detail::encode_checkpoint(ctx, decoded.data, decoded.size) == result.bytes,
          "synthetic production re-encode roundtrip");
    check(option_roles_detail::sha256_hex(source.bytes) == source_sha_before,
          "synthetic source remains byte-identical");
    std::cout << "RAWLM_DECISION_ADAPTER_V2_SYNTHETIC_PASS step=" << step
              << " output_sha256=" << result.output_sha256
              << " shared_strings=" << shared_strings << " copied_rows=" << copied_rows
              << " fresh_rows=" << (row_action.size() - copied_rows)
              << " unused_source_rows=" << unused_rows.size()
              << " target_floats=" << result.target_params.size()
              << " embedding_rows=" << row_source.size() << " blocks=" << result.blocks.size() << "\n";
}

void expect_rejection(Fixture& f, const SyntheticSource& source, AdaptOptions options,
                      const std::string& name) {
    bool rejected = false;
    try {
        (void)rawlm_decision_adapter::adapt(source.bytes, f.source_meta_bytes,
                                            f.source_vocab, f.target_vocab, options);
    } catch (const std::exception&) {
        rejected = true;
    }
    check(rejected, "expected full-shape rejection: " + name);
}

void expect_raw_decode_rejection(const std::vector<uint8_t>& bytes,
                                 const std::string& name) {
    bool rejected = false;
    try {
        (void)rawlm_decision_adapter::decode_raw_checkpoint(bytes);
    } catch (const std::exception&) {
        rejected = true;
    }
    check(rejected, "expected malformed Raw-LM rejection: " + name);
}

void expect_read_rejection(const std::vector<uint8_t>& bytes, bool wide,
                           const std::string& name) {
    bool rejected = false;
    try {
        if (wide) (void)rawlm_decision_adapter::read_u64(bytes, 0);
        else (void)rawlm_decision_adapter::read_u32(bytes, 0);
    } catch (const std::exception&) {
        rejected = true;
    }
    check(rejected, "expected bounded-read rejection: " + name);
}

void verify_rejections(Fixture& f) {
    const SyntheticSource source = make_source(f, 10240);
    f.options.source_config = source.config;
    f.options.source_checkpoint_sha256 = option_roles_detail::sha256_hex(source.bytes);
    auto options = f.options;
    // External global step 141312 must never substitute for header/local step 10240.
    options.source_config.step = 141312;
    expect_rejection(f, source, options, "global step substituted for header step");
    options = f.options;
    options.source_config.step = 10241;
    expect_rejection(f, source, options, "wrong local step");
    options = f.options;
    options.source_checkpoint_sha256[0] = options.source_checkpoint_sha256[0] == '0' ? '1' : '0';
    expect_rejection(f, source, options, "wrong source SHA");
    options = f.options;
    options.source_config.seed = 45;
    expect_rejection(f, source, options, "wrong source seed");
    options = f.options;
    options.init_seed = 41;
    expect_rejection(f, source, options, "wrong target init seed");
    options = f.options;
    options.source_vocab_sha256 = kTargetVocabSha;
    expect_rejection(f, source, options, "cross-vocab identity");
    options = f.options;
    options.target_config.option_roles.role_image_sha256[0] =
        options.target_config.option_roles.role_image_sha256[0] == '0' ? '1' : '0';
    expect_rejection(f, source, options, "cross-role identity");
    options = f.options;
    options.target_config.d_model = 64;
    expect_rejection(f, source, options, "wrong architecture");
    options = f.options;
    options.target_num_params++;
    expect_rejection(f, source, options, "wrong parameter count");
    options = f.options;
    options.source_config.rejected_decide_id = 3;
    expect_rejection(f, source, options, "wrong Raw-LM special ID");
    options = f.options;
    options.target_config.decide_id = 3;
    expect_rejection(f, source, options, "wrong target special ID");

    // Isolate format failures from the CLI's hard source-SHA pins, which
    // reject changed files before decoding. Positive controls above prove
    // these same decoder paths accept a valid full-shape checkpoint.
    auto malformed = source.bytes;
    malformed.resize(79);
    expect_raw_decode_rejection(malformed, "truncated header");
    malformed = source.bytes;
    malformed.pop_back();
    expect_raw_decode_rejection(malformed, "truncated payload");
    malformed = source.bytes;
    malformed.push_back(0);
    expect_raw_decode_rejection(malformed, "trailing byte");
    malformed = source.bytes;
    {
        // Header parameter-count field (u64 at offset 72) no longer matches layout.
        const uint64_t wrong_count = 5241473;
        for (int i = 0; i < 8; i++) malformed[72 + i] = static_cast<uint8_t>(wrong_count >> (8 * i));
    }
    expect_raw_decode_rejection(malformed, "header count mismatch");
    malformed = source.bytes;
    {
        // First payload float (offset 80) replaced with a quiet NaN bit pattern.
        const uint32_t nan_bits = 0x7fc00000u;
        for (int i = 0; i < 4; i++) malformed[80 + i] = static_cast<uint8_t>(nan_bits >> (8 * i));
    }
    expect_raw_decode_rejection(malformed, "nonfinite payload");
    expect_read_rejection(std::vector<uint8_t>(3, 0), false, "truncated u32");
    expect_read_rejection(std::vector<uint8_t>(7, 0), true, "truncated u64");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        check(argc == 4, "usage: synthetic_test SOURCE_META SOURCE_VOCAB TARGET_DIR");
        Fixture f = make_fixture(argv[1], argv[2], argv[3]);
        verify_positive(f, 10240);
        verify_rejections(f);
        std::cout << "RAWLM_DECISION_ADAPTER_V2_SYNTHETIC_SUITE_PASS checks=" << checks
                  << " steps=1 full_shape=true rejections=18 malformed=7 no_real_driver_sha_bypass=true\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
