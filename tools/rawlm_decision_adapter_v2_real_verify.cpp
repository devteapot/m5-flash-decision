// Independent verifier for versioned real steps 45056 and 65536.
// Deliberately includes neither the reviewed adapter header nor the v2 driver.
#include "src/common.h"
#include "src/model.h"
#include "src/param_init.h"
#include "src/option_roles.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace {

void check(bool condition, const std::string& message);

const char kSourceMetaSha[] = "e4ec9733b42d7fbdd6da86db1db48374e3d1bf904bc3e027766083ae92014cd5";
const char kSourceVocabSha[] = "fb4e0399e85d833d01b53d5d59fb107fedb8e49a6b1b33704929082e6557c565";
const char kTargetMetaSha[] = "b8e9df065ba56655579f4e7cc3bd392b0d1fcbea651c8aef3d87cbaf5191e748";
const char kTargetVocabSha[] = "7622e1e37e30d1866d3b4536a9e6c6d796791856522789dac5a9407e5799bdac";
const char kTargetRoleSha[] = "05480afe1612f4204386d5dae0e01135c4e5668c51a2c078413bc782725ec10a";
const char kTargetIdentity[] = "50008313ed6640bd7ccd3d195cd81014d2a9f38b24856f2071bb16100303f874";

struct SourcePin {
    uint64_t step;
    const char* source_sha;
    const char* output_sha;
    const char* report_sha;
};

// Actual exclusive-run input/output/report SHA-256 pins; mismatch fails closed.
const SourcePin kSourcePins[] = {
    {45056,
     "09692a3e558aeafc3360d825c744251e7eb1336dad2f3f686b4e464bd8e15128",
     "ecd84bdc4a18f72441be8c45c69f05479ae47fd5c12973b9236701b126aa95e0",
     "ecd6aa16d2eec98963638f5061ea9253e836d5eb455dec3dc590bcb967d7081f"},
    {65536,
     "b79f9cd5bc113841c3167c0d257e0295f4dd3c0f2906a05242486c33616d36ea",
     "c99e3c52d2546455cc964401340bf11f67083fcd9ff9bac2cdf2955c4203d6cc",
     "f6a62f0a03c4ddc695ad42331c43601c60786b8c7622461bec9c34422bc211fd"},
};

uint64_t parse_source_step(const std::string& text) {
    check(!text.empty(), "expected source step is empty");
    uint64_t value = 0;
    for (char c : text) {
        check(c >= '0' && c <= '9', "expected source step is unsigned decimal");
        const unsigned digit = static_cast<unsigned>(c - '0');
        check(value <= (std::numeric_limits<uint64_t>::max() - digit) / 10,
              "expected source step overflows uint64");
        value = value * 10 + digit;
    }
    return value;
}

const SourcePin& source_pin_for(uint64_t step) {
    for (const auto& pin : kSourcePins) if (pin.step == step) return pin;
    throw std::runtime_error("REAL VERIFY FAILED: unlisted expected source step");
}

int checks = 0;
void check(bool condition, const std::string& message) {
    checks++;
    if (!condition) throw std::runtime_error("REAL VERIFY FAILED: " + message);
}

std::string parent_path(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? "." : (slash == 0 ? "/" : path.substr(0, slash));
}

std::vector<uint8_t> read_private(const std::string& path) {
    struct stat st {}, parent {};
    check(::lstat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && !S_ISLNK(st.st_mode) &&
          (st.st_mode & 0777) == 0600, "private regular mode-0600 input " + path);
    const std::string parent_name = parent_path(path);
    check(::lstat(parent_name.c_str(), &parent) == 0 && S_ISDIR(parent.st_mode) &&
          !S_ISLNK(parent.st_mode) && (parent.st_mode & 0777) == 0700,
          "private mode-0700 parent " + parent_name);
    return read_bytes(path);
}

uint32_t u32(const std::vector<uint8_t>& b, size_t off) {
    check(off + 4 <= b.size(), "Raw-LM u32 range");
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) v |= uint32_t(b[off + i]) << (8 * i);
    return v;
}
uint64_t u64(const std::vector<uint8_t>& b, size_t off) {
    check(off + 8 <= b.size(), "Raw-LM u64 range");
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= uint64_t(b[off + i]) << (8 * i);
    return v;
}

struct RawConfig {
    int V, D, H, L, F, T, pad, unk, bos, eos, decide;
    uint64_t seed, step;
};
struct RawRep {
    int64_t num = 0, ln_final = 0, head = 0;
    std::vector<int64_t> ln1, q, k, v, out, ln2, gate, up, down;
};
struct RawImage {
    RawConfig cfg;
    RawRep rep;
    std::vector<float> params;
};

RawImage decode_raw_independent(const std::vector<uint8_t>& b, uint64_t expected_step) {
    const char magic[8] = {'M','5','R','A','W','L','M','1'};
    check(b.size() > 80 && std::memcmp(b.data(), magic, 8) == 0 && u32(b, 8) == 1,
          "independent Raw-LM domain header");
    RawImage image;
    size_t off = 12;
    auto next = [&]() { const uint32_t v = u32(b, off); off += 4; return static_cast<int32_t>(v); };
    image.cfg.V = next(); image.cfg.D = next(); image.cfg.H = next(); image.cfg.L = next();
    image.cfg.F = next(); image.cfg.T = next(); image.cfg.pad = next(); image.cfg.unk = next();
    image.cfg.bos = next(); image.cfg.eos = next(); image.cfg.decide = next();
    image.cfg.seed = u64(b, off); off += 8;
    image.cfg.step = u64(b, off); off += 8;
    const uint64_t count = u64(b, off); off += 8;
    check(off == 80, "independent Raw-LM 80-byte header");
    check(image.cfg.V == 16374 && image.cfg.D == 128 && image.cfg.H == 4 && image.cfg.L == 4 &&
          image.cfg.F == 512 && image.cfg.T == 1024 && image.cfg.pad == 0 && image.cfg.unk == 1 &&
          image.cfg.bos == 2 && image.cfg.eos == 3 && image.cfg.decide == 4 &&
          image.cfg.seed == 44 && image.cfg.step == expected_step, "real Raw-LM config identity");
    auto& r = image.rep;
    const int64_t d = image.cfg.D, ff = image.cfg.F;
    int64_t pos = int64_t(image.cfg.V) * d;
    for (int l = 0; l < image.cfg.L; l++) {
        r.ln1.push_back(pos); pos += d;
        r.q.push_back(pos); pos += d * d;
        r.k.push_back(pos); pos += d * d;
        r.v.push_back(pos); pos += d * d;
        r.out.push_back(pos); pos += d * d;
        r.ln2.push_back(pos); pos += d;
        r.gate.push_back(pos); pos += d * ff;
        r.up.push_back(pos); pos += d * ff;
        r.down.push_back(pos); pos += d * ff;
    }
    r.ln_final = pos; pos += d;
    r.head = pos; pos += d * image.cfg.V;
    r.num = pos;
    check(r.num == 5241472 && count == uint64_t(r.num) && b.size() == 80 + size_t(r.num) * 4,
          "independent Raw-LM layout and payload size");
    image.params.resize(r.num);
    std::memcpy(image.params.data(), b.data() + 80, size_t(r.num) * 4);
    for (size_t i = 0; i < image.params.size(); i++) {
        checks++;
        if (!std::isfinite(image.params[i]))
            throw std::runtime_error("REAL VERIFY FAILED: nonfinite Raw-LM parameter interface index " +
                                     std::to_string(i));
    }
    return image;
}

struct Vocab {
    std::map<std::string, int> ids;
    std::vector<std::string> by_id;
};
Vocab parse_vocab_independent(const std::vector<uint8_t>& bytes) {
    const JsonValue root = parse_json(std::string(bytes.begin(), bytes.end()));
    option_roles_detail::validate_unique_keys(root);
    Vocab out;
    out.ids = option_roles_detail::parse_vocab(root);
    out.by_id.resize(out.ids.size());
    for (const auto& item : out.ids) {
        check(item.second >= 0 && item.second < int(out.by_id.size()), "vocab ID range");
        out.by_id[item.second] = item.first;
    }
    for (const auto& token : out.by_id) check(!token.empty(), "contiguous nonempty vocab IDs");
    return out;
}

const JsonValue& member(const JsonValue& root, const char* key) {
    const JsonValue* value = option_roles_detail::member(root, key);
    check(value != nullptr, std::string("report/member missing ") + key);
    return *value;
}
int64_t signed_integer(const JsonValue& value) {
    check(value.type == JsonValue::NUM && std::isfinite(value.num) && std::trunc(value.num) == value.num &&
          value.num >= -1 && value.num <= 9.0e15, "signed report integer");
    return static_cast<int64_t>(value.num);
}
int64_t integer(const JsonValue& value) {
    check(value.type == JsonValue::NUM && std::isfinite(value.num) && std::trunc(value.num) == value.num &&
          value.num >= 0 && value.num <= 9.0e15, "nonnegative exact report integer");
    return static_cast<int64_t>(value.num);
}
std::string string_value(const JsonValue& value) {
    check(value.type == JsonValue::STR, "report string type");
    return value.str;
}

struct Block {
    std::string action, name;
    int64_t source = -1, target = -1, floats = 0;
};
struct Expected {
    std::vector<float> params;
    std::vector<int> row_source;
    std::vector<char> row_action;
    std::vector<int> unused_rows;
    std::map<std::string, Block> blocks;
    uint64_t copied = 0, fresh = 0, unused = 0;
};

void add_block(Expected& e, const std::string& action, const std::string& name,
               int64_t source, int64_t target, int64_t floats) {
    const std::string key = action + "/" + name;
    check(!e.blocks.count(key), "unique expected block " + key);
    e.blocks[key] = {action, name, source, target, floats};
    if (action == "copy") e.copied += floats;
    else if (action == "fresh_seed42") e.fresh += floats;
    else if (action == "unused_source") e.unused += floats;
    else check(false, "unknown expected block action");
}

void exact_keys(const JsonValue& value, const std::set<std::string>& expected,
                const std::string& name) {
    check(value.type == JsonValue::OBJ, name + " object type");
    std::set<std::string> actual;
    for (const auto& item : value.obj) actual.insert(item.first);
    check(actual == expected, name + " exact aggregate-only keys");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        check(argc == 9, "usage: real_verify_v2 --expected-source-step STEP SOURCE_CKPT SOURCE_META SOURCE_VOCAB TARGET_DIR ADAPTED REPORT");
        check(std::string(argv[1]) == "--expected-source-step", "explicit expected-source-step flag");
        const uint64_t expected_step = parse_source_step(argv[2]);
        const SourcePin& pin = source_pin_for(expected_step);
        const std::string source_path = argv[3], source_meta_path = argv[4], source_vocab_path = argv[5];
        const std::string target_dir = argv[6], output_path = argv[7], report_path = argv[8];
        const auto source_bytes = read_private(source_path);
        const auto source_meta_bytes = read_private(source_meta_path);
        const auto source_vocab_bytes = read_private(source_vocab_path);
        const auto target_meta_bytes = read_private(target_dir + "/meta.json");
        const auto target_vocab_bytes = read_private(target_dir + "/vocab.json");
        const auto output_bytes = read_private(output_path);
        const auto report_bytes = read_private(report_path);
        check(option_roles_detail::sha256_hex(source_bytes) == pin.source_sha, "source SHA pin");
        check(option_roles_detail::sha256_hex(source_meta_bytes) == kSourceMetaSha, "source meta SHA pin");
        check(option_roles_detail::sha256_hex(source_vocab_bytes) == kSourceVocabSha, "source vocab SHA pin");
        check(option_roles_detail::sha256_hex(target_meta_bytes) == kTargetMetaSha, "target meta SHA pin");
        check(option_roles_detail::sha256_hex(target_vocab_bytes) == kTargetVocabSha, "target vocab SHA pin");
        check(option_roles_detail::sha256_hex(output_bytes) == pin.output_sha, "adapted output SHA pin");
        check(option_roles_detail::sha256_hex(report_bytes) == pin.report_sha, "adapted report SHA pin");

        const RawImage raw = decode_raw_independent(source_bytes, expected_step);
        const Vocab source_vocab = parse_vocab_independent(source_vocab_bytes);
        const Vocab target_vocab = parse_vocab_independent(target_vocab_bytes);
        check(source_vocab.ids.size() == 16374 && target_vocab.ids.size() == 16384, "real vocab sizes");
        for (int i = 0; i < 5; i++)
            check(source_vocab.by_id[i] == target_vocab.by_id[i],
                  "numeric special-ID exact-string alias " + std::to_string(i));
        const JsonValue source_meta = parse_json(std::string(source_meta_bytes.begin(), source_meta_bytes.end()));
        option_roles_detail::validate_unique_keys(source_meta);
        check(string_value(member(source_meta, "schema")) == "pod-oov-stage1-rawlm-pack-v1" &&
              string_value(member(source_meta, "model_interface")) == "MODEL_INTERFACE_RAWLM_V1" &&
              string_value(member(source_meta, "data_class")) == "pmc-derived" &&
              integer(member(source_meta, "vocab_size")) == 16374 &&
              integer(member(source_meta, "max_seq_len")) == 1024 &&
              integer(member(source_meta, "payload_capacity")) == 1022, "source meta identity and shape");
        const auto& tokenizer = member(source_meta, "tokenizer_identity");
        const auto& special = member(source_meta, "special_ids");
        check(string_value(member(tokenizer, "vocab_sha256")) == kSourceVocabSha &&
              string_value(member(tokenizer, "apply_rule")) == "arm2-greedy-longest-match-v1" &&
              string_value(member(tokenizer, "identity_class")) == "accepted-candidate" &&
              integer(member(special, "pad_id")) == 0 && integer(member(special, "unk_id")) == 1 &&
              integer(member(special, "bos_id")) == 2 && integer(member(special, "eos_id")) == 3 &&
              integer(member(special, "rejected_decide_id")) == 4, "source meta cross-identity");

        const JsonValue target_meta_json = parse_json(
            std::string(target_meta_bytes.begin(), target_meta_bytes.end()));
        option_roles_detail::validate_unique_keys(target_meta_json);
        check(string_value(member(target_meta_json, "checkpoint_identity_sha256")) == kTargetIdentity,
              "target meta checkpoint identity cross-check");
        const MetaInfo meta = load_meta(target_dir);
        check(read_private(target_dir + "/meta.json") == target_meta_bytes &&
              read_private(target_dir + "/vocab.json") == target_vocab_bytes,
              "target files stable during production load_meta");
        ModelConfig cfg = model_config_from_meta(meta);
        cfg.d_model = 128; cfg.n_heads = 4; cfg.n_layers = 4; cfg.d_ff = 512;
        check(cfg.vocab_size == 16384 && cfg.d_model == 128 && cfg.n_heads == 4 &&
              cfg.n_layers == 4 && cfg.d_ff == 512 && cfg.max_seq_len == 1024 && cfg.k_max == 8 &&
              cfg.pad_id == 0 && meta.unk_id == 1 && meta.cls_id == 2 &&
              cfg.sep_id == 3 && cfg.decide_id == 4 &&
              cfg.vocab_sha256 == kTargetVocabSha && cfg.option_roles.role_image_sha256 == kTargetRoleSha,
              "production target config and role identity");
        const auto layout = param_init::compute_layout(cfg);
        check(layout.num_params == 3017856, "production target parameter count");
        const auto ctx = checkpoint_context_from_config(cfg, layout.num_params);
        check(option_roles_detail::checkpoint_identity_sha256(ctx) == kTargetIdentity,
              "production target checkpoint identity");

        Expected expected;
        param_init::fill_host_params(cfg, layout, 42, expected.params);
        expected.row_source.resize(target_vocab.by_id.size());
        expected.row_action.resize(target_vocab.by_id.size());
        std::vector<bool> source_copied(raw.cfg.V, false);
        const int64_t d = raw.cfg.D;
        for (int target_id = 0; target_id < int(target_vocab.by_id.size()); target_id++) {
            const std::string& token = target_vocab.by_id[target_id];
            auto it = source_vocab.ids.find(token);
            const int source_id = target_id == 4 || it == source_vocab.ids.end() ? -1 : it->second;
            expected.row_source[target_id] = source_id;
            expected.row_action[target_id] = source_id < 0 ? 'F' : 'C';
            if (source_id >= 0) {
                std::memcpy(expected.params.data() + int64_t(target_id) * d,
                            raw.params.data() + int64_t(source_id) * d, d * 4);
                source_copied[source_id] = true;
            }
        }
        for (int source_id = 0; source_id < raw.cfg.V; source_id++)
            if (!source_copied[source_id]) expected.unused_rows.push_back(source_id);
        uint64_t shared_strings = 0;
        for (const auto& item : source_vocab.ids)
            if (target_vocab.ids.count(item.first)) shared_strings++;
        const uint64_t copied_rows = std::count(expected.row_action.begin(), expected.row_action.end(), 'C');
        check(shared_strings == 7444 && copied_rows == 7443 && expected.unused_rows.size() == 8931 &&
              expected.row_action.size() - copied_rows == 8941, "independent real embedding counts");
        add_block(expected, "copy", "tok_emb.exact_token_and_approved_aliases", 0, 0, copied_rows * d);
        add_block(expected, "fresh_seed42", "tok_emb.target_only_and_rejected_decide", -1, 0,
                  (target_vocab.by_id.size() - copied_rows) * d);
        add_block(expected, "unused_source", "tok_emb.source_only_and_rejected_decide", 0, -1,
                  expected.unused_rows.size() * d);

        auto copy = [&](const std::string& name, int64_t source, int64_t target, int64_t count) {
            std::memcpy(expected.params.data() + target, raw.params.data() + source, count * 4);
            add_block(expected, "copy", name, source, target, count);
        };
        auto unused = [&](const std::string& name, int64_t source, int64_t count) {
            add_block(expected, "unused_source", name, source, -1, count);
        };
        auto fresh = [&](const std::string& name, int64_t target, int64_t count) {
            if (target >= 0) add_block(expected, "fresh_seed42", name, -1, target, count);
        };
        for (int l = 0; l < raw.cfg.L; l++) {
            const std::string p = "layer" + std::to_string(l) + ".";
            copy(p+"ln1", raw.rep.ln1[l], layout.off_ln1[l], d);
            copy(p+"ln2", raw.rep.ln2[l], layout.off_ln2[l], d);
            copy(p+"gate", raw.rep.gate[l], layout.off_gate[l], d*raw.cfg.F);
            copy(p+"up", raw.rep.up[l], layout.off_up[l], d*raw.cfg.F);
            copy(p+"down", raw.rep.down[l], layout.off_down[l], d*raw.cfg.F);
            unused(p+"q", raw.rep.q[l], d*d); unused(p+"k", raw.rep.k[l], d*d);
            unused(p+"v", raw.rep.v[l], d*d); unused(p+"out", raw.rep.out[l], d*d);
            fresh(p+"q", layout.off_q[l], d*d); fresh(p+"k", layout.off_k[l], d*d);
            fresh(p+"v", layout.off_v[l], d*d); fresh(p+"out", layout.off_out[l], d*d);
            fresh(p+"ssm_A", layout.off_ssm_A[l], d); fresh(p+"ssm_D", layout.off_ssm_D[l], d);
        }
        copy("ln_final", raw.rep.ln_final, layout.off_ln_final, d);
        unused("lm_head", raw.rep.head, d*raw.cfg.V);
        fresh("head", layout.off_head, d*cfg.k_max);
        fresh("mu", layout.off_mu, d); fresh("tau", layout.off_tau, d);
        fresh("ssm_wdown", layout.off_ssm_wdown, d*param_init::SSM_R);
        fresh("ssm_Ud", layout.off_ssm_Ud, param_init::SSM_R*d);
        fresh("ssm_Ub", layout.off_ssm_Ub, param_init::SSM_R*d);
        fresh("ssm_Uc", layout.off_ssm_Uc, param_init::SSM_R*d);
        check(expected.copied == 1740288 && expected.fresh == 1277568 && expected.unused == 3501184 &&
              expected.copied + expected.fresh == uint64_t(layout.num_params) &&
              expected.copied + expected.unused == uint64_t(raw.rep.num) &&
              expected.blocks.size() == 61,
              "independent full block accounting and 61 records");

        check(output_bytes.size() == 12071516, "adapted checkpoint exact byte size");
        const auto decoded = option_roles_detail::decode_checkpoint(output_bytes, ctx);
        check(!decoded.legacy_raw && !decoded.legacy_role_only && decoded.size == expected.params.size()*4 &&
              std::memcmp(decoded.data, expected.params.data(), decoded.size) == 0,
              "ALL 3017856 target parameters match independent expected vector bit-for-bit");
        for (size_t i = 0; i < expected.params.size(); i++) {
            float actual = 0.0f;
            std::memcpy(&actual, decoded.data + i * sizeof(float), sizeof(float));
            checks++;
            if (!std::isfinite(actual) ||
                std::memcmp(&actual, &expected.params[i], sizeof(float)) != 0)
                throw std::runtime_error("REAL VERIFY FAILED: target float interface index " +
                                         std::to_string(i));
        }
        check(option_roles_detail::encode_checkpoint(ctx, decoded.data, decoded.size) == output_bytes,
              "independent production encode/decode roundtrip");
        for (int target_id = 0; target_id < int(expected.row_source.size()); target_id++) {
            const int source_id = expected.row_source[target_id];
            const uint8_t* actual = decoded.data + int64_t(target_id) * d * sizeof(float);
            const float* wanted = source_id < 0
                ? expected.params.data() + int64_t(target_id) * d
                : raw.params.data() + int64_t(source_id) * d;
            check(std::memcmp(actual, wanted, d * sizeof(float)) == 0,
                  "independent embedding row interface ID " + std::to_string(target_id));
        }
        check(std::memcmp(decoded.data + 4 * d * sizeof(float),
                          expected.params.data() + 4 * d, d * sizeof(float)) == 0 &&
              std::memcmp(decoded.data + 4 * d * sizeof(float),
                          raw.params.data() + 4 * d, d * sizeof(float)) != 0,
              "Raw-LM ID 4 remains fresh at target ID 4");
        std::string mapping;
        for (size_t i = 0; i < expected.row_source.size(); i++) {
            mapping += "T" + std::to_string(i) + "," + std::to_string(expected.row_source[i]) + "," +
                       expected.row_action[i] + "\n";
        }
        for (int source_id : expected.unused_rows) mapping += "U" + std::to_string(source_id) + "\n";
        const std::string mapping_sha = option_roles_detail::sha256_hex(mapping);

        auto wrong_ctx = ctx;
        wrong_ctx.role_image_sha256[0] = wrong_ctx.role_image_sha256[0] == '0' ? '1' : '0';
        bool wrong_rejected = false;
        try { (void)option_roles_detail::decode_checkpoint(output_bytes, wrong_ctx); }
        catch (const std::exception&) { wrong_rejected = true; }
        check(wrong_rejected, "wrong target identity rejected");
        bool cross_rejected = false;
        try { (void)option_roles_detail::decode_checkpoint(source_bytes, ctx); }
        catch (const std::exception&) { cross_rejected = true; }
        check(cross_rejected, "Raw-LM source rejected by decision decoder");

        const JsonValue report = parse_json(std::string(report_bytes.begin(), report_bytes.end()));
        option_roles_detail::validate_unique_keys(report);
        exact_keys(report, {"schema","adapter_version","source","target","output","accounting",
                            "embedding_map_sha256","aliases","blocks"}, "report root");
        check(string_value(member(report, "schema")) == "pod-oov-rawlm-decision-adapter-report-v2" &&
              string_value(member(report, "adapter_version")) == "reviewed-mapping-v1-strict-source-pins-v2",
              "versioned aggregate-only report schema");
        const auto& source = member(report, "source");
        exact_keys(source, {"checkpoint_path","checkpoint_sha256","meta_path","meta_sha256",
                            "vocab_path","vocab_sha256","config","num_params","meta_identity"}, "report source");
        check(string_value(member(source, "checkpoint_path")) == source_path &&
              string_value(member(source, "checkpoint_sha256")) == pin.source_sha &&
              string_value(member(source, "meta_path")) == source_meta_path &&
              string_value(member(source, "meta_sha256")) == kSourceMetaSha &&
              string_value(member(source, "vocab_path")) == source_vocab_path &&
              string_value(member(source, "vocab_sha256")) == kSourceVocabSha &&
              integer(member(source, "num_params")) == 5241472,
              "report actual source paths and SHA pins");
        const auto& source_config = member(source, "config");
        exact_keys(source_config, {"vocab_size","d_model","n_heads","n_layers","d_ff","max_seq_len",
                                   "pad_id","unk_id","bos_id","eos_id","rejected_decide_id","seed","step"},
                   "report source config");
        check(integer(member(source_config, "vocab_size")) == 16374 &&
              integer(member(source_config, "d_model")) == 128 &&
              integer(member(source_config, "n_heads")) == 4 &&
              integer(member(source_config, "n_layers")) == 4 &&
              integer(member(source_config, "d_ff")) == 512 &&
              integer(member(source_config, "max_seq_len")) == 1024 &&
              integer(member(source_config, "pad_id")) == 0 &&
              integer(member(source_config, "unk_id")) == 1 &&
              integer(member(source_config, "bos_id")) == 2 &&
              integer(member(source_config, "eos_id")) == 3 &&
              integer(member(source_config, "rejected_decide_id")) == 4 &&
              integer(member(source_config, "seed")) == 44 &&
              integer(member(source_config, "step")) == int64_t(expected_step),
              "report source step/seed/architecture/special IDs");
        const auto& meta_identity = member(source, "meta_identity");
        exact_keys(meta_identity, {"schema","model_interface","data_class","apply_rule","identity_class"},
                   "report source meta identity");
        check(string_value(member(meta_identity, "schema")) == "pod-oov-stage1-rawlm-pack-v1" &&
              string_value(member(meta_identity, "model_interface")) == "MODEL_INTERFACE_RAWLM_V1" &&
              string_value(member(meta_identity, "data_class")) == "pmc-derived" &&
              string_value(member(meta_identity, "apply_rule")) == "arm2-greedy-longest-match-v1" &&
              string_value(member(meta_identity, "identity_class")) == "accepted-candidate",
              "report source meta identity values");

        const auto& target = member(report, "target");
        exact_keys(target, {"data_dir","meta_sha256","vocab_sha256","role_image_sha256",
                            "checkpoint_identity_sha256","vocab_size","d_model","n_heads","n_layers",
                            "d_ff","max_seq_len","k_max","pad_id","unk_id","cls_id","sep_id","decide_id",
                            "num_params","init_seed","optimizer_state"}, "report target");
        check(string_value(member(target, "data_dir")) == target_dir &&
              string_value(member(target, "meta_sha256")) == kTargetMetaSha &&
              string_value(member(target, "vocab_sha256")) == kTargetVocabSha &&
              string_value(member(target, "role_image_sha256")) == kTargetRoleSha &&
              string_value(member(target, "checkpoint_identity_sha256")) == kTargetIdentity &&
              integer(member(target, "vocab_size")) == 16384 &&
              integer(member(target, "d_model")) == 128 && integer(member(target, "n_heads")) == 4 &&
              integer(member(target, "n_layers")) == 4 && integer(member(target, "d_ff")) == 512 &&
              integer(member(target, "max_seq_len")) == 1024 && integer(member(target, "k_max")) == 8 &&
              integer(member(target, "pad_id")) == 0 && integer(member(target, "unk_id")) == 1 &&
              integer(member(target, "cls_id")) == 2 && integer(member(target, "sep_id")) == 3 &&
              integer(member(target, "decide_id")) == 4 &&
              integer(member(target, "num_params")) == 3017856 &&
              integer(member(target, "init_seed")) == 42 &&
              string_value(member(target, "optimizer_state")) == "fresh_adamw_checkpoint_contains_parameters_only",
              "report target production identities and fresh AdamW contract");
        const auto& output = member(report, "output");
        exact_keys(output, {"path","sha256","bytes","payload_bytes","mode"}, "report output");
        check(string_value(member(output, "path")) == output_path &&
              string_value(member(output, "sha256")) == pin.output_sha &&
              integer(member(output, "bytes")) == 12071516 &&
              integer(member(output, "payload_bytes")) == 3017856 * 4 &&
              string_value(member(output, "mode")) == "0600",
              "report actual output path/SHA/size/mode");
        const auto& accounting = member(report, "accounting");
        exact_keys(accounting, {"shared_token_strings","copied_floats","fresh_floats","unused_source_floats",
                                "copied_embedding_rows","fresh_embedding_rows","unused_source_embedding_rows",
                                "target_embedding_rows","block_records","alias_records"}, "report accounting");
        check(integer(member(accounting, "shared_token_strings")) == 7444 &&
              integer(member(accounting, "copied_floats")) == int64_t(expected.copied) &&
              integer(member(accounting, "fresh_floats")) == int64_t(expected.fresh) &&
              integer(member(accounting, "unused_source_floats")) == int64_t(expected.unused) &&
              integer(member(accounting, "copied_embedding_rows")) == 7443 &&
              integer(member(accounting, "fresh_embedding_rows")) == 8941 &&
              integer(member(accounting, "unused_source_embedding_rows")) == 8931 &&
              integer(member(accounting, "target_embedding_rows")) == 16384 &&
              integer(member(accounting, "block_records")) == 61 &&
              integer(member(accounting, "alias_records")) == 5,
              "report aggregate accounting matches independent counts");
        check(string_value(member(report, "embedding_map_sha256")) == mapping_sha,
              "report mapping SHA commits to all 16384 rows and unused source rows");

        const char* alias_actions[5] = {"copy_exact_pad_alias", "copy_exact_unk_alias",
            "copy_rawlm_bos_to_decision_cls", "copy_rawlm_eos_to_decision_sep",
            "fresh_seed42_rawlm_rejected_decide"};
        const auto& aliases = member(report, "aliases");
        check(aliases.type == JsonValue::ARR && aliases.arr.size() == 5, "five numeric special aliases");
        for (int i = 0; i < 5; i++) {
            exact_keys(aliases.arr[i], {"id","source_id","target_id","action"}, "numeric alias record");
            check(integer(member(aliases.arr[i], "id")) == i &&
                  integer(member(aliases.arr[i], "source_id")) == i &&
                  integer(member(aliases.arr[i], "target_id")) == i &&
                  string_value(member(aliases.arr[i], "action")) == alias_actions[i],
                  "numeric special alias action " + std::to_string(i));
        }

        const auto& blocks = member(report, "blocks");
        check(blocks.type == JsonValue::ARR && blocks.arr.size() == 61 && expected.blocks.size() == 61,
              "report exact 61 block count");
        std::set<std::string> seen;
        for (const auto& value : blocks.arr) {
            exact_keys(value, {"name","action","source_offset","target_offset","floats"}, "block record");
            const std::string action = string_value(member(value, "action"));
            const std::string name = string_value(member(value, "name"));
            const std::string key = action + "/" + name;
            check(expected.blocks.count(key) && seen.insert(key).second,
                  "report block expected and unique " + key);
            const Block& e = expected.blocks.at(key);
            check(signed_integer(member(value, "source_offset")) == e.source &&
                  signed_integer(member(value, "target_offset")) == e.target &&
                  integer(member(value, "floats")) == e.floats,
                  "report block offsets/count " + key);
        }
        check(seen.size() == expected.blocks.size(), "report no missing blocks");

        // Fresh AdamW: source-level proof that init zeroes state and load changes parameters only.
        const auto model_bytes = read_bytes("src/model.cu");
        const auto train_bytes = read_bytes("src/train.cpp");
        const std::string model_src(model_bytes.begin(), model_bytes.end());
        const std::string train_src(train_bytes.begin(), train_bytes.end());
        check(model_src.find("cudaMemset(d_grads_, 0") != std::string::npos &&
              model_src.find("cudaMemset(d_m_, 0") != std::string::npos &&
              model_src.find("cudaMemset(d_v_, 0") != std::string::npos,
              "init zeroes gradients and AdamW m/v");
        const size_t load_pos = model_src.find("void load(const std::string& path)");
        check(load_pos != std::string::npos, "decision load method present");
        const std::string load_body = model_src.substr(load_pos);
        check(load_body.find("cudaMemcpy(d_params_") != std::string::npos &&
              load_body.find("d_m_") == std::string::npos && load_body.find("d_v_") == std::string::npos &&
              load_body.find("d_grads_") == std::string::npos, "load changes parameters only");
        const size_t init_pos = train_src.find("model->init(cfg, args.seed)");
        const size_t warm_pos = train_src.find("model->load(args.init_from)");
        check(init_pos != std::string::npos && warm_pos != std::string::npos && init_pos < warm_pos,
              "fresh init precedes warm-start parameter load");

        check(read_private(source_path) == source_bytes &&
              read_private(source_meta_path) == source_meta_bytes &&
              read_private(source_vocab_path) == source_vocab_bytes &&
              read_private(target_dir + "/meta.json") == target_meta_bytes &&
              read_private(target_dir + "/vocab.json") == target_vocab_bytes &&
              read_private(output_path) == output_bytes && read_private(report_path) == report_bytes,
              "all sources, target inputs, output, and report remain byte-identical");
        check(option_roles_detail::sha256_hex(read_private(source_path)) == pin.source_sha,
              "source remains byte-identical after all verification");

        std::cout << "RAWLM_DECISION_ADAPTER_V2_REAL_VERIFY_PASS step=" << expected_step
                  << " checks=" << checks << " output_sha256=" << pin.output_sha
                  << " report_sha256=" << pin.report_sha << " params=3017856"
                  << " embedding_rows=16384 blocks=61 shared_strings=" << shared_strings
                  << " copied_rows=" << copied_rows << " fresh_rows=" << (expected.row_action.size() - copied_rows)
                  << " unused_source_rows=" << expected.unused_rows.size()
                  << " copied_floats=" << expected.copied << " fresh_floats=" << expected.fresh
                  << " unused_source_floats=" << expected.unused
                  << " fresh_adamw_parameter_only_source_check=true\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
