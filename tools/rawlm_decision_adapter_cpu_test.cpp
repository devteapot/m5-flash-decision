// Host-only tests for tools/rawlm_decision_adapter.h. No CUDA or network.
#include "tools/rawlm_decision_adapter.h"
#include "tools/rawlm_decision_transfer_accounting.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using rawlm_decision_adapter::AdaptOptions;
using rawlm_decision_adapter::RawConfig;
using rawlm_decision_adapter::SourceMeta;
using rawlm_decision_adapter::VocabInfo;

int checks = 0;

void check(bool condition, const std::string& message) {
    checks++;
    if (!condition) throw std::runtime_error("CHECK FAILED: " + message);
}

template <typename T>
void append_pod(std::vector<uint8_t>& out, const T& value) {
    const auto* bytes = reinterpret_cast<const uint8_t*>(&value);
    out.insert(out.end(), bytes, bytes + sizeof(T));
}

struct RawRep {
    int64_t tok = 0, ln_final = 0, head = 0, num = 0;
    std::vector<int64_t> ln1, q, k, v, out, ln2, gate, up, down;
};

RawRep raw_rep(const RawConfig& c) {
    RawRep r;
    const int64_t d = c.d_model, ff = c.d_ff, V = c.vocab_size;
    int64_t off = V * d;
    r.tok = 0;
    for (int l = 0; l < c.n_layers; l++) {
        r.ln1.push_back(off); off += d;
        r.q.push_back(off); off += d * d;
        r.k.push_back(off); off += d * d;
        r.v.push_back(off); off += d * d;
        r.out.push_back(off); off += d * d;
        r.ln2.push_back(off); off += d;
        r.gate.push_back(off); off += d * ff;
        r.up.push_back(off); off += d * ff;
        r.down.push_back(off); off += ff * d;
    }
    r.ln_final = off; off += d;
    r.head = off; off += d * V;
    r.num = off;
    return r;
}

std::vector<uint8_t> raw_bytes(const RawConfig& c, const std::vector<float>& params) {
    const RawRep rep = raw_rep(c);
    check(static_cast<int64_t>(params.size()) == rep.num, "fixture Raw-LM parameter count");
    std::vector<uint8_t> out = {'M','5','R','A','W','L','M','1'};
    append_pod<uint32_t>(out, 1);
    append_pod<int32_t>(out, c.vocab_size);
    append_pod<int32_t>(out, c.d_model);
    append_pod<int32_t>(out, c.n_heads);
    append_pod<int32_t>(out, c.n_layers);
    append_pod<int32_t>(out, c.d_ff);
    append_pod<int32_t>(out, c.max_seq_len);
    append_pod<int32_t>(out, c.pad_id);
    append_pod<int32_t>(out, c.unk_id);
    append_pod<int32_t>(out, c.bos_id);
    append_pod<int32_t>(out, c.eos_id);
    append_pod<int32_t>(out, c.rejected_decide_id);
    append_pod<uint64_t>(out, c.seed);
    append_pod<uint64_t>(out, c.step);
    append_pod<uint64_t>(out, rep.num);
    for (float value : params) append_pod<float>(out, value);
    return out;
}

std::vector<uint8_t> vocab_bytes(const std::map<std::string, int>& vocab) {
    std::vector<std::pair<int, std::string>> ordered;
    for (const auto& item : vocab) ordered.push_back({item.second, item.first});
    std::sort(ordered.begin(), ordered.end());
    std::string text = "{";
    for (size_t i = 0; i < ordered.size(); i++) {
        if (i) text += ",";
        text += "\"" + ordered[i].second + "\":" + std::to_string(ordered[i].first);
    }
    text += "}";
    return std::vector<uint8_t>(text.begin(), text.end());
}

std::vector<uint8_t> meta_bytes(const SourceMeta& m) {
    const std::string text =
        "{\"schema\":\"" + m.schema + "\",\"model_interface\":\"" + m.model_interface +
        "\",\"data_class\":\"" + m.data_class + "\",\"vocab_size\":" +
        std::to_string(m.vocab_size) + ",\"max_seq_len\":" + std::to_string(m.max_seq_len) +
        ",\"payload_capacity\":" + std::to_string(m.payload_capacity) +
        ",\"special_ids\":{\"pad_id\":" + std::to_string(m.pad_id) +
        ",\"unk_id\":" + std::to_string(m.unk_id) + ",\"bos_id\":" + std::to_string(m.bos_id) +
        ",\"eos_id\":" + std::to_string(m.eos_id) + ",\"rejected_decide_id\":" +
        std::to_string(m.rejected_decide_id) + "},\"tokenizer_identity\":{\"vocab_sha256\":\"" +
        m.vocab_sha256 + "\",\"apply_rule\":\"" + m.apply_rule + "\",\"identity_class\":\"" +
        m.identity_class + "\"}}";
    return std::vector<uint8_t>(text.begin(), text.end());
}

struct Fixture {
    RawConfig raw;
    RawRep rep;
    SourceMeta meta;
    ModelConfig target;
    VocabInfo source_vocab;
    VocabInfo target_vocab;
    std::vector<uint8_t> source_bytes;
    std::vector<uint8_t> source_meta_bytes;
    std::vector<float> source_params;
    AdaptOptions options;
};

Fixture make_fixture() {
    Fixture f;
    f.raw = {7, 2, 1, 4, 3, 8, 0, 1, 2, 3, 4, 44, 32768};
    f.rep = raw_rep(f.raw);
    f.source_params.resize(f.rep.num);
    for (size_t i = 0; i < f.source_params.size(); i++)
        f.source_params[i] = static_cast<float>(static_cast<int>(i % 19) - 9) + 0.125f * (i % 4);
    f.source_bytes = raw_bytes(f.raw, f.source_params);

    const std::map<std::string, int> source_tokens = {
        {"[PAD]",0},{"[UNK]",1},{"[CLS]",2},{"[SEP]",3},{"[DECIDE]",4},
        {"shared",5},{"source_only",6}};
    const std::map<std::string, int> target_tokens = {
        {"[PAD]",0},{"[UNK]",1},{"[CLS]",2},{"[SEP]",3},{"[DECIDE]",4},
        {"target_only",5},{"shared",6},{"extra",7}};
    f.source_vocab = rawlm_decision_adapter::parse_vocab_bytes(vocab_bytes(source_tokens));
    f.target_vocab = rawlm_decision_adapter::parse_vocab_bytes(vocab_bytes(target_tokens));

    f.meta.schema = "synthetic-rawlm-v1";
    f.meta.model_interface = "MODEL_INTERFACE_RAWLM_V1";
    f.meta.data_class = "synthetic-fixture";
    f.meta.apply_rule = "synthetic-apply-v1";
    f.meta.identity_class = "synthetic-identity";
    f.meta.vocab_sha256 = f.source_vocab.sha256;
    f.meta.vocab_size = f.raw.vocab_size;
    f.meta.max_seq_len = f.raw.max_seq_len;
    f.meta.payload_capacity = f.raw.max_seq_len - 2;
    f.meta.pad_id = 0; f.meta.unk_id = 1; f.meta.bos_id = 2; f.meta.eos_id = 3;
    f.meta.rejected_decide_id = 4;
    f.source_meta_bytes = meta_bytes(f.meta);

    f.target.vocab_size = 8;
    f.target.d_model = 2; f.target.n_heads = 1; f.target.n_layers = 4; f.target.d_ff = 3;
    f.target.max_seq_len = 8; f.target.k_max = 2;
    f.target.pad_id = 0; f.target.sep_id = 3; f.target.decide_id = 4;
    f.target.option_roles.role_image_sha256 = std::string(64, '1');
    f.target.vocab_sha256 = f.target_vocab.sha256;

    f.options.source_config = f.raw;
    f.options.source_meta = f.meta;
    f.options.source_checkpoint_sha256 = option_roles_detail::sha256_hex(f.source_bytes);
    f.options.source_meta_sha256 = option_roles_detail::sha256_hex(f.source_meta_bytes);
    f.options.source_vocab_sha256 = f.source_vocab.sha256;
    f.options.target_config = f.target;
    f.options.target_num_params = param_init::compute_layout(f.target).num_params;
    f.options.init_seed = 42;
    f.options.target_vocab_sha256 = f.target_vocab.sha256;
    f.options.target_role_image_sha256 = f.target.option_roles.role_image_sha256;
    f.options.target_checkpoint_identity_sha256 = option_roles_detail::checkpoint_identity_sha256(
        f.target.option_roles.role_image_sha256, f.target.vocab_sha256);
    return f;
}

bool same_floats(const float* a, const float* b, size_t count) {
    return std::memcmp(a, b, count * sizeof(float)) == 0;
}

void verify_success(const Fixture& f, const rawlm_decision_adapter::AdaptResult& result) {
    const auto target_layout = param_init::compute_layout(f.target);
    const auto derived = rawlm_decision_transfer_accounting::derive(
        f.raw, f.target, f.source_vocab, f.target_vocab);
    rawlm_decision_transfer_accounting::require_match(derived, result);
    check(derived.source_num_params == f.source_params.size() &&
          derived.target_num_params == result.target_params.size() &&
          derived.blocks.size() == result.blocks.size(),
          "payload-derived synthetic accounting");
    std::vector<float> control;
    param_init::fill_host_params(f.target, target_layout, 42, control);
    std::vector<float> expected = control;
    const int64_t d = f.raw.d_model;

    // Independent expected embedding map: target 6/shared copies source 5/shared,
    // not source 6/source_only. IDs 4, 5, and 7 stay at control values.
    const std::map<int, int> expected_rows = {{0,0},{1,1},{2,2},{3,3},{6,5}};
    for (int target_id = 0; target_id < f.target.vocab_size; target_id++) {
        const auto it = expected_rows.find(target_id);
        if (it != expected_rows.end()) {
            std::memcpy(expected.data() + target_id * d,
                        f.source_params.data() + it->second * d, d * sizeof(float));
        }
        const float* actual = result.target_params.data() + target_id * d;
        if (it != expected_rows.end()) {
            check(same_floats(actual, f.source_params.data() + it->second * d, d),
                  "embedding bit identity at target row " + std::to_string(target_id));
        } else {
            check(same_floats(actual, control.data() + target_id * d, d),
                  "embedding fresh seed42 at target row " + std::to_string(target_id));
        }
    }
    check(!same_floats(result.target_params.data() + 4 * d,
                       f.source_params.data() + 4 * d, d),
          "rejected Raw-LM ID 4 must not be copied");

    for (int l = 0; l < f.raw.n_layers; l++) {
        const std::string prefix = "layer" + std::to_string(l) + ".";
        auto copied = [&](int64_t src, int64_t tgt, int64_t count, const std::string& name) {
            std::memcpy(expected.data() + tgt, f.source_params.data() + src, count * sizeof(float));
            check(same_floats(result.target_params.data() + tgt,
                              f.source_params.data() + src, count), prefix + name + " bit identity");
        };
        copied(f.rep.ln1[l], target_layout.off_ln1[l], d, "ln1");
        copied(f.rep.ln2[l], target_layout.off_ln2[l], d, "ln2");
        copied(f.rep.gate[l], target_layout.off_gate[l], d * f.raw.d_ff, "gate");
        copied(f.rep.up[l], target_layout.off_up[l], d * f.raw.d_ff, "up");
        copied(f.rep.down[l], target_layout.off_down[l], d * f.raw.d_ff, "down");
        auto fresh = [&](int64_t offset, int64_t count, const std::string& name) {
            if (offset >= 0)
                check(same_floats(result.target_params.data() + offset,
                                  control.data() + offset, count), prefix + name + " fresh seed42");
        };
        fresh(target_layout.off_q[l], d * d, "q");
        fresh(target_layout.off_k[l], d * d, "k");
        fresh(target_layout.off_v[l], d * d, "v");
        fresh(target_layout.off_out[l], d * d, "out");
        fresh(target_layout.off_ssm_A[l], d, "ssm_A");
        fresh(target_layout.off_ssm_D[l], d, "ssm_D");
    }
    std::memcpy(expected.data() + target_layout.off_ln_final,
                f.source_params.data() + f.rep.ln_final, d * sizeof(float));
    check(same_floats(result.target_params.data() + target_layout.off_ln_final,
                      f.source_params.data() + f.rep.ln_final, d), "ln_final bit identity");
    check(same_floats(result.target_params.data() + target_layout.off_head,
                      control.data() + target_layout.off_head, d * f.target.k_max), "head fresh seed42");
    check(same_floats(result.target_params.data() + target_layout.off_mu,
                      control.data() + target_layout.off_mu, d), "mu fresh seed42");
    check(same_floats(result.target_params.data() + target_layout.off_tau,
                      control.data() + target_layout.off_tau, d), "tau fresh seed42");
    check(same_floats(result.target_params.data() + target_layout.off_ssm_wdown,
                      control.data() + target_layout.off_ssm_wdown, d * param_init::SSM_R),
          "ssm_wdown fresh seed42");
    check(same_floats(result.target_params.data() + target_layout.off_ssm_Ud,
                      control.data() + target_layout.off_ssm_Ud, param_init::SSM_R * d),
          "ssm_Ud fresh seed42");
    check(same_floats(result.target_params.data() + target_layout.off_ssm_Ub,
                      control.data() + target_layout.off_ssm_Ub, param_init::SSM_R * d),
          "ssm_Ub fresh seed42");
    check(same_floats(result.target_params.data() + target_layout.off_ssm_Uc,
                      control.data() + target_layout.off_ssm_Uc, param_init::SSM_R * d),
          "ssm_Uc fresh seed42");

    check(same_floats(result.target_params.data(), expected.data(), expected.size()),
          "every target parameter matches independent expected vector");
    check(result.bytes.size() == 92 + expected.size() * sizeof(float), "target checkpoint byte count");
    const auto ctx = f.options.emit_v2
        ? param_init::checkpoint_context_from_layout(f.target, target_layout)
        : checkpoint_context_from_config(f.target, target_layout.num_params);
    const auto decoded = option_roles_detail::decode_checkpoint(result.bytes, ctx);
    check(decoded.size == expected.size() * sizeof(float) &&
          same_floats(reinterpret_cast<const float*>(decoded.data), expected.data(), expected.size()),
          "target production decode roundtrip");
    check(option_roles_detail::encode_checkpoint(ctx, decoded.data, decoded.size) == result.bytes,
          "target production re-encode roundtrip");
    check(result.copied_embedding_rows == 5 && result.fresh_embedding_rows == 3 &&
          result.unused_source_embedding_rows == 2, "embedding row accounting");
    check(result.embedding_rows.size() == 8 && result.source_unused_embedding_rows.size() == 2,
          "embedding map coverage");
    check(result.aliases.size() == 5 && result.aliases[4].action == "fresh_seed42_rawlm_rejected_decide",
          "explicit special alias records");
    check(result.copied_floats + result.fresh_floats == result.target_params.size(),
          "target float accounting");
    check(result.copied_floats + result.unused_source_floats == f.source_params.size(),
          "source float accounting");
    check(result.embedding_map_sha256.size() == 64 && result.output_sha256.size() == 64,
          "report hashes");
}

void expect_failure(Fixture f, const std::string& name) {
    bool rejected = false;
    try {
        (void)rawlm_decision_adapter::adapt(f.source_bytes, f.source_meta_bytes,
                                            f.source_vocab, f.target_vocab, f.options);
    } catch (const std::exception&) {
        rejected = true;
    }
    check(rejected, "expected rejection: " + name);
}

void expect_accounting_failure(const rawlm_decision_transfer_accounting::Derived& expected,
                               const rawlm_decision_adapter::AdaptResult& actual,
                               const std::string& name) {
    bool rejected = false;
    try {
        rawlm_decision_transfer_accounting::require_match(expected, actual);
    } catch (const std::exception&) {
        rejected = true;
    }
    check(rejected, "expected accounting rejection: " + name);
}

}  // namespace

int main() {
    try {
        const Fixture f = make_fixture();
        check(rawlm_decision_adapter::compute_raw_layout(f.raw).num_params == f.rep.num,
              "independent Raw-LM layout replica");
        const auto source_before = f.source_bytes;
        const auto result = rawlm_decision_adapter::adapt(
            f.source_bytes, f.source_meta_bytes, f.source_vocab, f.target_vocab, f.options);
        verify_success(f, result);
        check(f.source_bytes == source_before, "source artifact remains byte-identical");
        bool negative_offset_rejected = false;
        try {
            rawlm_decision_transfer_accounting::require_range(-1, 1, 10, "negative-test");
        } catch (const std::exception&) {
            negative_offset_rejected = true;
        }
        check(negative_offset_rejected, "negative offset guard");

        const auto derived = rawlm_decision_transfer_accounting::derive(
            f.raw, f.target, f.source_vocab, f.target_vocab);
        auto dropped_block = result;
        dropped_block.blocks.erase(dropped_block.blocks.begin());
        expect_accounting_failure(derived, dropped_block, "dropped block");
        auto shifted_offset = result;
        shifted_offset.blocks[0].target_offset++;
        expect_accounting_failure(derived, shifted_offset, "shifted block offset");
        auto wrong_total = result;
        wrong_total.copied_floats++;
        expect_accounting_failure(derived, wrong_total, "wrong float total");

        Fixture v2 = make_fixture();
        v2.options.emit_v2 = true;
        const auto v2_layout = param_init::compute_layout(v2.options.target_config);
        v2.options.target_layout_sha256 = param_init::layout_sha256(v2_layout);
        const auto v2_ctx = param_init::checkpoint_context_from_layout(
            v2.options.target_config, v2_layout);
        v2.options.target_checkpoint_identity_sha256 =
            option_roles_detail::checkpoint_identity_sha256(v2_ctx);
        const auto v2_result = rawlm_decision_adapter::adapt(
            v2.source_bytes, v2.source_meta_bytes, v2.source_vocab, v2.target_vocab, v2.options);
        verify_success(v2, v2_result);
        check(v2_result.target_layout_sha256 == v2.options.target_layout_sha256 &&
              v2_result.target_identity == v2.options.target_checkpoint_identity_sha256,
              "synthetic emit_v2 layout and identity");
        expect_failure([&] { auto x=v2; x.options.target_layout_sha256[0]^=1; return x; }(),
                       "V2 layout pin");

        expect_failure([&] { auto x=f; x.options.source_checkpoint_sha256[0]^=1; return x; }(), "source checkpoint SHA");
        expect_failure([&] { auto x=f; x.options.source_meta_sha256[0]^=1; return x; }(), "source meta SHA");
        expect_failure([&] { auto x=f; x.options.source_vocab_sha256[0]^=1; return x; }(), "source vocab SHA");
        expect_failure([&] { auto x=f; x.options.target_vocab_sha256[0]^=1; return x; }(), "target vocab SHA");
        expect_failure([&] { auto x=f; x.options.target_role_image_sha256[0]^=1; return x; }(), "target role SHA");
        expect_failure([&] { auto x=f; x.options.target_checkpoint_identity_sha256[0]^=1; return x; }(), "target identity SHA");
        expect_failure([&] { auto x=f; x.options.source_config.step++; return x; }(), "source step");
        expect_failure([&] { auto x=f; x.options.source_config.seed++; return x; }(), "source seed");
        expect_failure([&] { auto x=f; x.options.source_meta.rejected_decide_id=3; return x; }(), "source meta alias");
        expect_failure([&] { auto x=f; x.options.target_config.decide_id=3; return x; }(), "target decide ID");
        expect_failure([&] { auto x=f; x.options.target_num_params++; return x; }(), "target parameter count");
        expect_failure([&] { auto x=f; x.options.init_seed=41; return x; }(), "init seed");
        expect_failure([&] { auto x=f; x.options.target_config.d_model=4; return x; }(), "architecture mismatch");
        expect_failure([&] { auto x=f; x.source_vocab.by_id[2]="[BOS]"; return x; }(), "CLS alias spelling");
        expect_failure([&] { auto x=f; x.source_vocab.by_id[3]="[EOS]"; return x; }(), "SEP alias spelling");
        expect_failure([&] { auto x=f; x.source_bytes[0]^=1; return x; }(), "Raw-LM magic");
        expect_failure([&] { auto x=f; x.source_bytes[80]=0xff; x.source_bytes[81]=0xff;
                              x.source_bytes[82]=0xff; x.source_bytes[83]=0xff; return x; }(), "nonfinite source");

        std::cout << "RAWLM_DECISION_ADAPTER_CPU_PASS checks=" << checks << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
