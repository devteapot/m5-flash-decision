#pragma once
// Host-only Raw-LM M5RAWLM1 to decision M5CKPT1 adapter.
//
// The target starts as the exact param_init seed-42 control. Only exact-token
// embedding rows, RMSNorm weights, and the identical SwiGLU MLP blocks are
// overwritten. Causal attention projections and the LM vocabulary head are
// never copied into the bidirectional/SSM decision encoder or option readout.

#include "src/common.h"
#include "src/model.h"
#include "src/param_init.h"
#include "src/option_roles.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace rawlm_decision_adapter {

[[noreturn]] inline void fail(const std::string& message) {
    throw std::runtime_error("rawlm_decision_adapter: " + message);
}

struct RawConfig {
    int vocab_size = 0;
    int d_model = 0;
    int n_heads = 0;
    int n_layers = 0;
    int d_ff = 0;
    int max_seq_len = 0;
    int pad_id = -1;
    int unk_id = -1;
    int bos_id = -1;
    int eos_id = -1;
    int rejected_decide_id = -1;
    uint64_t seed = 0;
    uint64_t step = 0;
};

inline bool operator==(const RawConfig& a, const RawConfig& b) {
    return a.vocab_size == b.vocab_size && a.d_model == b.d_model &&
           a.n_heads == b.n_heads && a.n_layers == b.n_layers &&
           a.d_ff == b.d_ff && a.max_seq_len == b.max_seq_len &&
           a.pad_id == b.pad_id && a.unk_id == b.unk_id &&
           a.bos_id == b.bos_id && a.eos_id == b.eos_id &&
           a.rejected_decide_id == b.rejected_decide_id &&
           a.seed == b.seed && a.step == b.step;
}

struct RawLayout {
    int64_t off_tok_emb = 0;
    std::vector<int64_t> off_ln1, off_q, off_k, off_v, off_out;
    std::vector<int64_t> off_ln2, off_gate, off_up, off_down;
    int64_t off_ln_final = 0, off_head = 0;
    int64_t num_params = 0;
};

inline int64_t checked_mul(int64_t a, int64_t b) {
    if (a < 0 || b < 0 || (a != 0 && b > std::numeric_limits<int64_t>::max() / a))
        fail("Raw-LM layout overflow");
    return a * b;
}

inline RawLayout compute_raw_layout(const RawConfig& cfg) {
    if (cfg.vocab_size <= 0 || cfg.d_model <= 0 || cfg.n_layers <= 0 || cfg.d_ff <= 0)
        fail("invalid Raw-LM architecture");
    RawLayout lay;
    int64_t off = 0;
    auto add = [&off](int64_t n) {
        if (n < 0 || off > std::numeric_limits<int64_t>::max() - n)
            fail("Raw-LM layout overflow");
        off += n;
    };
    const int64_t d = cfg.d_model, ff = cfg.d_ff, V = cfg.vocab_size;
    lay.off_tok_emb = off;
    add(checked_mul(V, d));
    const int L = cfg.n_layers;
    lay.off_ln1.resize(L); lay.off_q.resize(L); lay.off_k.resize(L);
    lay.off_v.resize(L); lay.off_out.resize(L); lay.off_ln2.resize(L);
    lay.off_gate.resize(L); lay.off_up.resize(L); lay.off_down.resize(L);
    for (int l = 0; l < L; l++) {
        lay.off_ln1[l] = off; add(d);
        lay.off_q[l] = off; add(checked_mul(d, d));
        lay.off_k[l] = off; add(checked_mul(d, d));
        lay.off_v[l] = off; add(checked_mul(d, d));
        lay.off_out[l] = off; add(checked_mul(d, d));
        lay.off_ln2[l] = off; add(d);
        lay.off_gate[l] = off; add(checked_mul(d, ff));
        lay.off_up[l] = off; add(checked_mul(d, ff));
        lay.off_down[l] = off; add(checked_mul(ff, d));
    }
    lay.off_ln_final = off; add(d);
    lay.off_head = off; add(checked_mul(d, V));
    lay.num_params = off;
    return lay;
}

inline uint32_t read_u32(const std::vector<uint8_t>& data, size_t offset) {
    if (offset > data.size() || data.size() - offset < 4) fail("truncated Raw-LM u32");
    uint32_t value = 0;
    for (int i = 0; i < 4; i++) value |= uint32_t(data[offset + i]) << (8 * i);
    return value;
}

inline uint64_t read_u64(const std::vector<uint8_t>& data, size_t offset) {
    if (offset > data.size() || data.size() - offset < 8) fail("truncated Raw-LM u64");
    uint64_t value = 0;
    for (int i = 0; i < 8; i++) value |= uint64_t(data[offset + i]) << (8 * i);
    return value;
}

struct RawCheckpoint {
    RawConfig config;
    RawLayout layout;
    std::vector<float> params;
};

inline RawCheckpoint decode_raw_checkpoint(const std::vector<uint8_t>& data) {
    static constexpr char kMagic[8] = {'M','5','R','A','W','L','M','1'};
    if (data.size() < 80 || !std::equal(kMagic, kMagic + 8, data.begin()))
        fail("Raw-LM checkpoint magic/header mismatch");
    if (read_u32(data, 8) != 1) fail("Raw-LM checkpoint version mismatch");
    RawCheckpoint out;
    auto& c = out.config;
    size_t off = 12;
    auto next_int = [&]() {
        const uint32_t value = read_u32(data, off);
        off += 4;
        return static_cast<int32_t>(value);
    };
    c.vocab_size = next_int(); c.d_model = next_int(); c.n_heads = next_int();
    c.n_layers = next_int(); c.d_ff = next_int(); c.max_seq_len = next_int();
    c.pad_id = next_int(); c.unk_id = next_int(); c.bos_id = next_int();
    c.eos_id = next_int(); c.rejected_decide_id = next_int();
    c.seed = read_u64(data, off); off += 8;
    c.step = read_u64(data, off); off += 8;
    const uint64_t num_params = read_u64(data, off); off += 8;
    if (off != 80) fail("internal Raw-LM header offset error");
    out.layout = compute_raw_layout(c);
    if (num_params != static_cast<uint64_t>(out.layout.num_params))
        fail("Raw-LM parameter count mismatch");
    const uint64_t payload_bytes = checked_mul(out.layout.num_params, sizeof(float));
    if (payload_bytes > data.size() || data.size() - off != payload_bytes)
        fail("Raw-LM payload size mismatch or trailing bytes");
    out.params.resize(out.layout.num_params);
    std::memcpy(out.params.data(), data.data() + off, payload_bytes);
    for (float value : out.params) if (!std::isfinite(value)) fail("nonfinite Raw-LM parameter");
    return out;
}

inline const JsonValue& required_json(const JsonValue& root, const std::string& key) {
    const JsonValue* value = option_roles_detail::member(root, key);
    if (!value) fail("missing JSON field " + key);
    return *value;
}

inline std::string json_string(const JsonValue& root, const std::string& key) {
    const auto& value = required_json(root, key);
    if (value.type != JsonValue::STR) fail("JSON field is not a string: " + key);
    return value.str;
}

inline int json_int(const JsonValue& root, const std::string& key) {
    const auto& value = required_json(root, key);
    if (value.type != JsonValue::NUM || !std::isfinite(value.num) ||
        std::trunc(value.num) != value.num ||
        value.num < std::numeric_limits<int>::min() ||
        value.num > std::numeric_limits<int>::max())
        fail("JSON field is not an int32: " + key);
    return static_cast<int>(value.num);
}

struct SourceMeta {
    std::string schema;
    std::string model_interface;
    std::string data_class;
    std::string apply_rule;
    std::string identity_class;
    std::string vocab_sha256;
    int vocab_size = 0;
    int max_seq_len = 0;
    int payload_capacity = 0;
    int pad_id = -1;
    int unk_id = -1;
    int bos_id = -1;
    int eos_id = -1;
    int rejected_decide_id = -1;
};

inline bool operator==(const SourceMeta& a, const SourceMeta& b) {
    return a.schema == b.schema && a.model_interface == b.model_interface &&
           a.data_class == b.data_class && a.apply_rule == b.apply_rule &&
           a.identity_class == b.identity_class && a.vocab_sha256 == b.vocab_sha256 &&
           a.vocab_size == b.vocab_size && a.max_seq_len == b.max_seq_len &&
           a.payload_capacity == b.payload_capacity && a.pad_id == b.pad_id &&
           a.unk_id == b.unk_id && a.bos_id == b.bos_id && a.eos_id == b.eos_id &&
           a.rejected_decide_id == b.rejected_decide_id;
}

inline SourceMeta parse_source_meta(const std::vector<uint8_t>& bytes) {
    const std::string text(bytes.begin(), bytes.end());
    const JsonValue root = parse_json(text);
    option_roles_detail::validate_unique_keys(root);
    SourceMeta out;
    out.schema = json_string(root, "schema");
    out.model_interface = json_string(root, "model_interface");
    out.data_class = json_string(root, "data_class");
    out.vocab_size = json_int(root, "vocab_size");
    out.max_seq_len = json_int(root, "max_seq_len");
    out.payload_capacity = json_int(root, "payload_capacity");
    const JsonValue* special = option_roles_detail::member(root, "special_ids");
    const JsonValue* tokenizer = option_roles_detail::member(root, "tokenizer_identity");
    if (!special || !tokenizer) fail("missing special_ids or tokenizer_identity");
    out.pad_id = json_int(*special, "pad_id");
    out.unk_id = json_int(*special, "unk_id");
    out.bos_id = json_int(*special, "bos_id");
    out.eos_id = json_int(*special, "eos_id");
    out.rejected_decide_id = json_int(*special, "rejected_decide_id");
    out.vocab_sha256 = json_string(*tokenizer, "vocab_sha256");
    out.apply_rule = json_string(*tokenizer, "apply_rule");
    out.identity_class = json_string(*tokenizer, "identity_class");
    return out;
}

struct VocabInfo {
    std::map<std::string, int> tokens;
    std::vector<std::string> by_id;
    std::string sha256;
};

inline VocabInfo parse_vocab_bytes(const std::vector<uint8_t>& bytes) {
    const std::string text(bytes.begin(), bytes.end());
    const JsonValue root = parse_json(text);
    option_roles_detail::validate_unique_keys(root);
    VocabInfo out;
    out.tokens = option_roles_detail::parse_vocab(root);
    out.by_id.resize(out.tokens.size());
    for (const auto& item : out.tokens) out.by_id[item.second] = item.first;
    out.sha256 = option_roles_detail::sha256_hex(bytes);
    return out;
}

struct BlockRecord {
    std::string name;
    std::string action;
    int64_t source_offset = -1;
    int64_t target_offset = -1;
    uint64_t floats = 0;
};

struct AliasRecord {
    int id = -1;
    int source_id = -1;
    int target_id = -1;
    std::string source_token;
    std::string target_token;
    std::string action;
};

struct EmbeddingRow {
    int target_id = -1;
    int source_id = -1;
    char action = 'F';
};

struct AdaptOptions {
    RawConfig source_config;
    SourceMeta source_meta;
    std::string source_checkpoint_sha256;
    std::string source_meta_sha256;
    std::string source_vocab_sha256;
    ModelConfig target_config;
    uint64_t target_num_params = 0;
    uint64_t init_seed = 42;
    std::string target_vocab_sha256;
    std::string target_role_image_sha256;
    std::string target_checkpoint_identity_sha256;
    // Default-off preserves every legacy V1 caller byte-for-byte. New transfer
    // tracks opt in to the layout-bound V2 context and pin its canonical SHA.
    bool emit_v2 = false;
    std::string target_layout_sha256;
};

struct AdaptResult {
    std::vector<uint8_t> bytes;
    std::vector<float> target_params;
    std::vector<BlockRecord> blocks;
    std::vector<AliasRecord> aliases;
    std::vector<EmbeddingRow> embedding_rows;
    std::vector<int> source_unused_embedding_rows;
    uint64_t copied_floats = 0;
    uint64_t fresh_floats = 0;
    uint64_t unused_source_floats = 0;
    uint64_t copied_embedding_rows = 0;
    uint64_t fresh_embedding_rows = 0;
    uint64_t unused_source_embedding_rows = 0;
    std::string embedding_map_sha256;
    std::string source_sha256;
    std::string target_identity;
    std::string target_layout_sha256;
    std::string output_sha256;
};

inline void require_sha_pin(const std::string& value, const std::string& name) {
    if (!option_roles_detail::lowercase_sha256(value)) fail("invalid SHA-256 pin for " + name);
}

inline void require_range(int64_t offset, uint64_t count, size_t size, const std::string& name) {
    if (offset < 0 || static_cast<uint64_t>(offset) > size ||
        count > size - static_cast<size_t>(offset))
        fail("parameter range mismatch for " + name);
}

inline AdaptResult adapt(const std::vector<uint8_t>& source_bytes,
                         const std::vector<uint8_t>& source_meta_bytes,
                         const VocabInfo& source_vocab,
                         const VocabInfo& target_vocab,
                         const AdaptOptions& options) {
    require_sha_pin(options.source_checkpoint_sha256, "source checkpoint");
    require_sha_pin(options.source_meta_sha256, "source meta");
    require_sha_pin(options.source_vocab_sha256, "source vocab");
    require_sha_pin(options.target_vocab_sha256, "target vocab");
    require_sha_pin(options.target_role_image_sha256, "target role image");
    require_sha_pin(options.target_checkpoint_identity_sha256, "target checkpoint identity");
    if (options.emit_v2) require_sha_pin(options.target_layout_sha256, "target layout");
    if (!options.emit_v2 && !options.target_layout_sha256.empty())
        fail("legacy V1 adapter unexpectedly carries a layout pin");
    if (options.init_seed != 42) fail("adapter requires param_init seed 42");

    AdaptResult result;
    result.source_sha256 = option_roles_detail::sha256_hex(source_bytes);
    if (result.source_sha256 != options.source_checkpoint_sha256)
        fail("source checkpoint SHA-256 mismatch");
    if (option_roles_detail::sha256_hex(source_meta_bytes) != options.source_meta_sha256)
        fail("source meta SHA-256 mismatch");
    if (source_vocab.sha256 != options.source_vocab_sha256)
        fail("source vocab SHA-256 mismatch");
    if (target_vocab.sha256 != options.target_vocab_sha256 ||
        options.target_config.vocab_sha256 != options.target_vocab_sha256)
        fail("target vocab SHA-256 mismatch");
    if (options.target_config.option_roles.role_image_sha256 != options.target_role_image_sha256)
        fail("target role image mismatch");

    const RawCheckpoint source = decode_raw_checkpoint(source_bytes);
    if (!(source.config == options.source_config)) fail("source checkpoint identity mismatch");
    const SourceMeta source_meta = parse_source_meta(source_meta_bytes);
    if (!(source_meta == options.source_meta)) fail("source meta identity mismatch");
    if (source_meta.vocab_sha256 != source_vocab.sha256 ||
        source_meta.vocab_size != static_cast<int>(source_vocab.tokens.size()) ||
        source_meta.vocab_size != source.config.vocab_size ||
        source_meta.max_seq_len != source.config.max_seq_len ||
        source_meta.payload_capacity != source.config.max_seq_len - 2 ||
        source_meta.pad_id != source.config.pad_id ||
        source_meta.unk_id != source.config.unk_id ||
        source_meta.bos_id != source.config.bos_id ||
        source_meta.eos_id != source.config.eos_id ||
        source_meta.rejected_decide_id != source.config.rejected_decide_id)
        fail("source meta/checkpoint/vocab cross-identity mismatch");

    const std::vector<std::string> kSpecial = {"[PAD]","[UNK]","[CLS]","[SEP]","[DECIDE]"};
    const int source_special_ids[5] = {source.config.pad_id, source.config.unk_id,
        source.config.bos_id, source.config.eos_id, source.config.rejected_decide_id};
    for (int i = 0; i < 5; i++) {
        if (source_special_ids[i] != i || source_vocab.by_id[i] != kSpecial[i] ||
            target_vocab.by_id[i] != kSpecial[i])
            fail("special-token identity/alias mismatch at ID " + std::to_string(i));
    }
    if (options.target_config.pad_id != 0 || options.target_config.sep_id != 3 ||
        options.target_config.decide_id != 4)
        fail("decision special-ID contract mismatch");
    if (options.target_config.vocab_size != static_cast<int>(target_vocab.tokens.size()) ||
        options.target_config.d_model != source.config.d_model ||
        options.target_config.n_heads != source.config.n_heads ||
        options.target_config.n_layers != source.config.n_layers ||
        options.target_config.d_ff != source.config.d_ff)
        fail("source/target architecture mismatch");

    const param_init::Layout target_layout = param_init::compute_layout(options.target_config);
    if (target_layout.num_params < 0 ||
        static_cast<uint64_t>(target_layout.num_params) != options.target_num_params)
        fail("target parameter count mismatch");
    const std::string target_layout_sha = param_init::layout_sha256(target_layout);
    const auto target_ctx = options.emit_v2
        ? param_init::checkpoint_context_from_layout(options.target_config, target_layout)
        : checkpoint_context_from_config(options.target_config, options.target_num_params);
    if (options.emit_v2 && target_layout_sha != options.target_layout_sha256)
        fail("target layout SHA-256 mismatch");
    result.target_layout_sha256 = options.emit_v2 ? target_layout_sha : "";
    result.target_identity = option_roles_detail::checkpoint_identity_sha256(target_ctx);
    if (result.target_identity != options.target_checkpoint_identity_sha256)
        fail("target checkpoint identity mismatch");

    std::vector<float> control;
    param_init::fill_host_params(options.target_config, target_layout, options.init_seed, control);
    result.target_params = control;
    result.copied_floats = 0;
    result.fresh_floats = options.target_num_params;
    result.unused_source_floats = source.layout.num_params;
    std::set<std::string> copied_names;

    auto copy_block = [&](const std::string& name, int64_t source_offset,
                          int64_t target_offset, uint64_t count) {
        require_range(source_offset, count, source.params.size(), name + " source");
        require_range(target_offset, count, result.target_params.size(), name + " target");
        if (count > result.fresh_floats || count > result.unused_source_floats)
            fail("parameter accounting underflow for " + name);
        std::memcpy(result.target_params.data() + target_offset,
                    source.params.data() + source_offset, count * sizeof(float));
        result.copied_floats += count;
        result.fresh_floats -= count;
        result.unused_source_floats -= count;
        result.blocks.push_back({name, "copy", source_offset, target_offset, count});
        copied_names.insert(name);
    };

    // Exact token-string mapping, never numeric-ID mapping. IDs 0..3 have
    // explicit aliases below. Raw-LM ID 4 was rejected and stays seed-42 fresh.
    std::vector<bool> source_row_copied(source.config.vocab_size, false);
    const int64_t d = source.config.d_model;
    for (int target_id = 0; target_id < static_cast<int>(target_vocab.by_id.size()); target_id++) {
        const std::string& token = target_vocab.by_id[target_id];
        int source_id = -1;
        char action = 'F';
        if (target_id != source.config.rejected_decide_id) {
            const auto it = source_vocab.tokens.find(token);
            if (it != source_vocab.tokens.end()) {
                source_id = it->second;
                action = 'C';
            }
        }
        if (action == 'C') {
            require_range(static_cast<int64_t>(source_id) * d, d, source.params.size(), "embedding source");
            require_range(static_cast<int64_t>(target_id) * d, d, result.target_params.size(), "embedding target");
            std::memcpy(result.target_params.data() + static_cast<int64_t>(target_id) * d,
                        source.params.data() + static_cast<int64_t>(source_id) * d,
                        d * sizeof(float));
            source_row_copied[source_id] = true;
            result.copied_embedding_rows++;
            result.copied_floats += d;
            result.fresh_floats -= d;
            result.unused_source_floats -= d;
        } else {
            result.fresh_embedding_rows++;
        }
        result.embedding_rows.push_back({target_id, source_id, action});
    }
    for (int source_id = 0; source_id < static_cast<int>(source_row_copied.size()); source_id++) {
        if (!source_row_copied[source_id]) {
            result.source_unused_embedding_rows.push_back(source_id);
            result.unused_source_embedding_rows++;
        }
    }
    copied_names.insert("tok_emb");
    result.blocks.push_back({"tok_emb.exact_token_and_approved_aliases", "copy", 0, 0,
                             result.copied_embedding_rows * d});
    result.blocks.push_back({"tok_emb.target_only_and_rejected_decide", "fresh_seed42", -1, 0,
                             result.fresh_embedding_rows * d});
    result.blocks.push_back({"tok_emb.source_only_and_rejected_decide", "unused_source", 0, -1,
                             result.unused_source_embedding_rows * d});

    const char* alias_actions[5] = {
        "copy_exact_pad_alias", "copy_exact_unk_alias",
        "copy_rawlm_bos_to_decision_cls", "copy_rawlm_eos_to_decision_sep",
        "fresh_seed42_rawlm_rejected_decide"};
    for (int i = 0; i < 5; i++) {
        result.aliases.push_back({i, i, i, kSpecial[i], kSpecial[i], alias_actions[i]});
    }

    // RMSNorm primitives and the identical pre-RMSNorm SwiGLU MLP are copied.
    // Q/K/V/out are deliberately excluded: decision attention is bidirectional
    // or SSM-based, while Raw-LM attention is causal.
    for (int l = 0; l < source.config.n_layers; l++) {
        const std::string prefix = "layer" + std::to_string(l) + ".";
        copy_block(prefix + "ln1", source.layout.off_ln1[l], target_layout.off_ln1[l], d);
        copy_block(prefix + "ln2", source.layout.off_ln2[l], target_layout.off_ln2[l], d);
        copy_block(prefix + "gate", source.layout.off_gate[l], target_layout.off_gate[l], d * source.config.d_ff);
        copy_block(prefix + "up", source.layout.off_up[l], target_layout.off_up[l], d * source.config.d_ff);
        copy_block(prefix + "down", source.layout.off_down[l], target_layout.off_down[l], d * source.config.d_ff);
    }
    copy_block("ln_final", source.layout.off_ln_final, target_layout.off_ln_final, d);

    auto record_unused_source = [&](const std::string& name, int64_t offset, uint64_t count) {
        if (!copied_names.count(name))
            result.blocks.push_back({name, "unused_source", offset, -1, count});
    };
    auto record_fresh_target = [&](const std::string& name, int64_t offset, uint64_t count) {
        if (offset >= 0 && !copied_names.count(name))
            result.blocks.push_back({name, "fresh_seed42", -1, offset, count});
    };
    for (int l = 0; l < source.config.n_layers; l++) {
        const std::string prefix = "layer" + std::to_string(l) + ".";
        record_unused_source(prefix + "ln1", source.layout.off_ln1[l], d);
        record_unused_source(prefix + "q", source.layout.off_q[l], d * d);
        record_unused_source(prefix + "k", source.layout.off_k[l], d * d);
        record_unused_source(prefix + "v", source.layout.off_v[l], d * d);
        record_unused_source(prefix + "out", source.layout.off_out[l], d * d);
        record_unused_source(prefix + "ln2", source.layout.off_ln2[l], d);
        record_unused_source(prefix + "gate", source.layout.off_gate[l], d * source.config.d_ff);
        record_unused_source(prefix + "up", source.layout.off_up[l], d * source.config.d_ff);
        record_unused_source(prefix + "down", source.layout.off_down[l], d * source.config.d_ff);
        record_fresh_target(prefix + "ln1", target_layout.off_ln1[l], d);
        record_fresh_target(prefix + "q", target_layout.off_q[l], d * d);
        record_fresh_target(prefix + "k", target_layout.off_k[l], d * d);
        record_fresh_target(prefix + "v", target_layout.off_v[l], d * d);
        record_fresh_target(prefix + "out", target_layout.off_out[l], d * d);
        record_fresh_target(prefix + "ln2", target_layout.off_ln2[l], d);
        record_fresh_target(prefix + "gate", target_layout.off_gate[l], d * source.config.d_ff);
        record_fresh_target(prefix + "up", target_layout.off_up[l], d * source.config.d_ff);
        record_fresh_target(prefix + "down", target_layout.off_down[l], d * source.config.d_ff);
    }
    record_unused_source("ln_final", source.layout.off_ln_final, d);
    record_unused_source("lm_head", source.layout.off_head, d * source.config.vocab_size);
    record_fresh_target("ln_final", target_layout.off_ln_final, d);
    record_fresh_target("head", target_layout.off_head, d * options.target_config.k_max);
    record_fresh_target("mu", target_layout.off_mu, d);
    record_fresh_target("tau", target_layout.off_tau, d);
    record_fresh_target("ssm_wdown", target_layout.off_ssm_wdown, d * param_init::SSM_R);
    record_fresh_target("ssm_Ud", target_layout.off_ssm_Ud, param_init::SSM_R * d);
    record_fresh_target("ssm_Ub", target_layout.off_ssm_Ub, param_init::SSM_R * d);
    record_fresh_target("ssm_Uc", target_layout.off_ssm_Uc, param_init::SSM_R * d);
    for (int l = 0; l < source.config.n_layers; l++) {
        const std::string prefix = "layer" + std::to_string(l) + ".";
        record_fresh_target(prefix + "ssm_A", target_layout.off_ssm_A[l], d);
        record_fresh_target(prefix + "ssm_D", target_layout.off_ssm_D[l], d);
    }

    uint64_t copied_accounting = 0, fresh_accounting = 0, unused_accounting = 0;
    for (const auto& block : result.blocks) {
        if (block.action == "copy") copied_accounting += block.floats;
        else if (block.action == "fresh_seed42") fresh_accounting += block.floats;
        else if (block.action == "unused_source") unused_accounting += block.floats;
        else fail("unknown block action " + block.action);
    }
    if (copied_accounting != result.copied_floats ||
        fresh_accounting != result.fresh_floats ||
        unused_accounting != result.unused_source_floats ||
        result.copied_floats + result.fresh_floats != options.target_num_params ||
        result.copied_floats + result.unused_source_floats !=
            static_cast<uint64_t>(source.layout.num_params))
        fail("block accounting does not cover every parameter exactly once");

    std::string mapping;
    for (const auto& row : result.embedding_rows) {
        mapping += "T" + std::to_string(row.target_id) + "," +
                   std::to_string(row.source_id) + "," + row.action + "\n";
    }
    for (int source_id : result.source_unused_embedding_rows)
        mapping += "U" + std::to_string(source_id) + "\n";
    result.embedding_map_sha256 = option_roles_detail::sha256_hex(mapping);

    result.bytes = option_roles_detail::encode_checkpoint(
        target_ctx, result.target_params.data(), options.target_num_params * sizeof(float));
    const auto decoded = option_roles_detail::decode_checkpoint(result.bytes, target_ctx);
    if (decoded.legacy_raw || decoded.legacy_role_only ||
        decoded.size != options.target_num_params * sizeof(float) ||
        std::memcmp(decoded.data, result.target_params.data(), decoded.size) != 0)
        fail("target checkpoint decode roundtrip mismatch");
    for (size_t i = 0; i < result.target_params.size(); i++)
        if (!std::isfinite(result.target_params[i])) fail("nonfinite target parameter");
    const auto encoded = option_roles_detail::encode_checkpoint(
        target_ctx, decoded.data, decoded.size);
    if (encoded != result.bytes) fail("target checkpoint re-encode mismatch");

    auto wrong_ctx = target_ctx;
    wrong_ctx.role_image_sha256[0] = wrong_ctx.role_image_sha256[0] == '0' ? '1' : '0';
    bool wrong_identity_rejected = false;
    try {
        (void)option_roles_detail::decode_checkpoint(result.bytes, wrong_ctx);
    } catch (const std::exception&) {
        wrong_identity_rejected = true;
    }
    if (!wrong_identity_rejected) fail("target output decoded under wrong identity");
    bool source_cross_rejected = false;
    try {
        (void)option_roles_detail::decode_checkpoint(source_bytes, target_ctx);
    } catch (const std::exception&) {
        source_cross_rejected = true;
    }
    if (!source_cross_rejected) fail("decision loader accepted Raw-LM source domain");

    result.output_sha256 = option_roles_detail::sha256_hex(result.bytes);
    return result;
}

}  // namespace rawlm_decision_adapter
