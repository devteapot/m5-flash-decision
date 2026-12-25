#pragma once
// Independent payload-derived accounting for the strict Raw-LM transfer CLI.
// This does not participate in parameter mapping; it re-derives the expected
// records from source/target geometry and vocabularies and checks the result.

#include "tools/rawlm_decision_adapter.h"

#include <cstdint>
#include <limits>
#include <set>
#include <string>
#include <vector>

namespace rawlm_decision_transfer_accounting {

using rawlm_decision_adapter::AdaptResult;
using rawlm_decision_adapter::AliasRecord;
using rawlm_decision_adapter::BlockRecord;
using rawlm_decision_adapter::EmbeddingRow;
using rawlm_decision_adapter::RawConfig;
using rawlm_decision_adapter::RawLayout;
using rawlm_decision_adapter::VocabInfo;

[[noreturn]] inline void fail(const std::string& message) {
    throw std::runtime_error("rawlm_decision_transfer_accounting: " + message);
}

struct Derived {
    RawLayout source_layout;
    param_init::Layout target_layout;
    uint64_t source_num_params = 0;
    uint64_t target_num_params = 0;
    uint64_t shared_token_strings = 0;
    uint64_t copied_floats = 0;
    uint64_t fresh_floats = 0;
    uint64_t unused_source_floats = 0;
    uint64_t copied_embedding_rows = 0;
    uint64_t fresh_embedding_rows = 0;
    uint64_t unused_source_embedding_rows = 0;
    std::vector<BlockRecord> blocks;
    std::vector<AliasRecord> aliases;
    std::vector<EmbeddingRow> embedding_rows;
    std::vector<int> source_unused_embedding_rows;
    std::string embedding_map_sha256;
};

inline void add_total(uint64_t& total, uint64_t count, const std::string& name) {
    if (count > std::numeric_limits<uint64_t>::max() - total)
        fail("accounting overflow for " + name);
    total += count;
}

inline void require_range(int64_t offset, uint64_t count, uint64_t size,
                          const std::string& name) {
    if (offset < 0 || static_cast<uint64_t>(offset) > size ||
        count > size - static_cast<uint64_t>(offset))
        fail("negative or out-of-range offset for " + name);
}

inline Derived derive(const RawConfig& source, const ModelConfig& target,
                      const VocabInfo& source_vocab, const VocabInfo& target_vocab) {
    Derived out;
    out.source_layout = rawlm_decision_adapter::compute_raw_layout(source);
    out.target_layout = param_init::compute_layout(target);
    out.source_num_params = static_cast<uint64_t>(out.source_layout.num_params);
    out.target_num_params = static_cast<uint64_t>(out.target_layout.num_params);
    const int64_t d = source.d_model;
    const int64_t ff = source.d_ff;
    if (d <= 0 || ff <= 0 || source.n_heads <= 0 || target.d_kv() != d ||
        source.d_model != target.d_model || source.n_heads != target.n_heads ||
        source.n_layers != target.n_layers || source.d_ff != target.d_ff)
        fail("unsupported or mismatched source/target attention geometry");
    if (target.vocab_size != static_cast<int>(target_vocab.tokens.size()) ||
        source.vocab_size != static_cast<int>(source_vocab.tokens.size()))
        fail("config/vocab size mismatch");

    for (const auto& item : source_vocab.tokens)
        if (target_vocab.tokens.count(item.first)) out.shared_token_strings++;

    std::vector<bool> source_row_copied(source_vocab.tokens.size(), false);
    for (int target_id = 0; target_id < static_cast<int>(target_vocab.by_id.size()); target_id++) {
        const std::string& token = target_vocab.by_id[target_id];
        int source_id = -1;
        char action = 'F';
        if (target_id != source.rejected_decide_id) {
            const auto it = source_vocab.tokens.find(token);
            if (it != source_vocab.tokens.end()) {
                source_id = it->second;
                action = 'C';
            }
        }
        if (action == 'C') {
            if (source_id < 0 || static_cast<size_t>(source_id) >= source_row_copied.size())
                fail("embedding source ID out of range");
            source_row_copied[source_id] = true;
            out.copied_embedding_rows++;
        } else {
            out.fresh_embedding_rows++;
        }
        out.embedding_rows.push_back({target_id, source_id, action});
    }
    for (int source_id = 0; source_id < static_cast<int>(source_row_copied.size()); source_id++) {
        if (!source_row_copied[source_id]) {
            out.source_unused_embedding_rows.push_back(source_id);
            out.unused_source_embedding_rows++;
        }
    }
    if (out.copied_embedding_rows + out.fresh_embedding_rows != target_vocab.by_id.size() ||
        out.copied_embedding_rows + out.unused_source_embedding_rows != source_vocab.tokens.size())
        fail("embedding row accounting does not cover both vocabularies");

    auto add = [&](const std::string& name, const std::string& action,
                   int64_t source_offset, int64_t target_offset, uint64_t count) {
        if (action == "copy") {
            require_range(source_offset, count, out.source_num_params, name + " source");
            require_range(target_offset, count, out.target_num_params, name + " target");
            add_total(out.copied_floats, count, name);
        } else if (action == "fresh_seed42") {
            if (source_offset != -1) fail("fresh record has a source offset: " + name);
            require_range(target_offset, count, out.target_num_params, name + " target");
            add_total(out.fresh_floats, count, name);
        } else if (action == "unused_source") {
            require_range(source_offset, count, out.source_num_params, name + " source");
            if (target_offset != -1) fail("unused record has a target offset: " + name);
            add_total(out.unused_source_floats, count, name);
        } else {
            fail("unknown derived action " + action);
        }
        out.blocks.push_back({name, action, source_offset, target_offset, count});
    };
    std::set<std::string> copied_names;
    auto copy = [&](const std::string& name, int64_t source_offset,
                    int64_t target_offset, uint64_t count) {
        add(name, "copy", source_offset, target_offset, count);
        copied_names.insert(name);
    };
    auto unused = [&](const std::string& name, int64_t source_offset, uint64_t count) {
        if (!copied_names.count(name)) {
            if (source_offset < 0) fail("unused source offset is negative: " + name);
            add(name, "unused_source", source_offset, -1, count);
        }
    };
    auto fresh = [&](const std::string& name, int64_t target_offset, uint64_t count) {
        if (target_offset >= 0 && !copied_names.count(name))
            add(name, "fresh_seed42", -1, target_offset, count);
    };

    add("tok_emb.exact_token_and_approved_aliases", "copy",
        out.source_layout.off_tok_emb, out.target_layout.off_tok_emb,
        out.copied_embedding_rows * d);
    copied_names.insert("tok_emb");
    add("tok_emb.target_only_and_rejected_decide", "fresh_seed42", -1,
        out.target_layout.off_tok_emb, out.fresh_embedding_rows * d);
    add("tok_emb.source_only_and_rejected_decide", "unused_source",
        out.source_layout.off_tok_emb, -1, out.unused_source_embedding_rows * d);

    for (int l = 0; l < source.n_layers; l++) {
        const std::string prefix = "layer" + std::to_string(l) + ".";
        copy(prefix + "ln1", out.source_layout.off_ln1[l], out.target_layout.off_ln1[l], d);
        copy(prefix + "ln2", out.source_layout.off_ln2[l], out.target_layout.off_ln2[l], d);
        copy(prefix + "gate", out.source_layout.off_gate[l], out.target_layout.off_gate[l], d * ff);
        copy(prefix + "up", out.source_layout.off_up[l], out.target_layout.off_up[l], d * ff);
        copy(prefix + "down", out.source_layout.off_down[l], out.target_layout.off_down[l], d * ff);
    }
    copy("ln_final", out.source_layout.off_ln_final, out.target_layout.off_ln_final, d);

    for (int l = 0; l < source.n_layers; l++) {
        const std::string prefix = "layer" + std::to_string(l) + ".";
        unused(prefix + "ln1", out.source_layout.off_ln1[l], d);
        unused(prefix + "q", out.source_layout.off_q[l], d * d);
        unused(prefix + "k", out.source_layout.off_k[l], d * d);
        unused(prefix + "v", out.source_layout.off_v[l], d * d);
        unused(prefix + "out", out.source_layout.off_out[l], d * d);
        unused(prefix + "ln2", out.source_layout.off_ln2[l], d);
        unused(prefix + "gate", out.source_layout.off_gate[l], d * ff);
        unused(prefix + "up", out.source_layout.off_up[l], d * ff);
        unused(prefix + "down", out.source_layout.off_down[l], d * ff);
        fresh(prefix + "ln1", out.target_layout.off_ln1[l], d);
        fresh(prefix + "q", out.target_layout.off_q[l], d * d);
        fresh(prefix + "k", out.target_layout.off_k[l], d * d);
        fresh(prefix + "v", out.target_layout.off_v[l], d * d);
        fresh(prefix + "out", out.target_layout.off_out[l], d * d);
        fresh(prefix + "ln2", out.target_layout.off_ln2[l], d);
        fresh(prefix + "gate", out.target_layout.off_gate[l], d * ff);
        fresh(prefix + "up", out.target_layout.off_up[l], d * ff);
        fresh(prefix + "down", out.target_layout.off_down[l], d * ff);
    }
    unused("ln_final", out.source_layout.off_ln_final, d);
    unused("lm_head", out.source_layout.off_head, d * source.vocab_size);
    fresh("ln_final", out.target_layout.off_ln_final, d);
    fresh("head", out.target_layout.off_head, d * target.k_max);
    fresh("mu", out.target_layout.off_mu, d);
    fresh("tau", out.target_layout.off_tau, d);
    fresh("ssm_wdown", out.target_layout.off_ssm_wdown, d * param_init::SSM_R);
    fresh("ssm_Ud", out.target_layout.off_ssm_Ud, param_init::SSM_R * d);
    fresh("ssm_Ub", out.target_layout.off_ssm_Ub, param_init::SSM_R * d);
    fresh("ssm_Uc", out.target_layout.off_ssm_Uc, param_init::SSM_R * d);
    for (int l = 0; l < source.n_layers; l++) {
        const std::string prefix = "layer" + std::to_string(l) + ".";
        fresh(prefix + "ssm_A", out.target_layout.off_ssm_A[l], d);
        fresh(prefix + "ssm_D", out.target_layout.off_ssm_D[l], d);
    }

    const std::vector<int> source_special_ids = {source.pad_id, source.unk_id,
        source.bos_id, source.eos_id, source.rejected_decide_id};
    const std::vector<std::string> special_tokens = {
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[DECIDE]"};
    const std::vector<std::string> actions = {"copy_exact_pad_alias", "copy_exact_unk_alias",
        "copy_rawlm_bos_to_decision_cls", "copy_rawlm_eos_to_decision_sep",
        "fresh_seed42_rawlm_rejected_decide"};
    if (target.pad_id != 0 || target.sep_id != 3 || target.decide_id != 4)
        fail("target special-ID contract mismatch");
    for (size_t i = 0; i < source_special_ids.size(); i++) {
        const int source_id = source_special_ids[i];
        if (source_id != static_cast<int>(i) ||
            static_cast<size_t>(source_id) >= source_vocab.by_id.size() ||
            i >= target_vocab.by_id.size() ||
            source_vocab.by_id[source_id] != special_tokens[i] ||
            target_vocab.by_id[i] != special_tokens[i])
            fail("special-token identity mismatch at ID " + std::to_string(i));
        out.aliases.push_back({static_cast<int>(i), source_id, static_cast<int>(i),
                               source_vocab.by_id[source_id], target_vocab.by_id[i], actions[i]});
    }

    std::string mapping;
    for (const auto& row : out.embedding_rows) {
        mapping += "T" + std::to_string(row.target_id) + "," +
                   std::to_string(row.source_id) + "," + row.action + "\n";
    }
    for (int source_id : out.source_unused_embedding_rows)
        mapping += "U" + std::to_string(source_id) + "\n";
    out.embedding_map_sha256 = option_roles_detail::sha256_hex(mapping);

    if (out.fresh_floats > out.target_num_params ||
        out.copied_floats != out.target_num_params - out.fresh_floats ||
        out.unused_source_floats > out.source_num_params ||
        out.copied_floats != out.source_num_params - out.unused_source_floats)
        fail("derived floats do not cover source and target exactly once");
    return out;
}

inline void require_match(const Derived& expected, const AdaptResult& actual) {
    if (actual.target_params.size() != expected.target_num_params ||
        actual.copied_floats != expected.copied_floats ||
        actual.fresh_floats != expected.fresh_floats ||
        actual.unused_source_floats != expected.unused_source_floats ||
        actual.copied_embedding_rows != expected.copied_embedding_rows ||
        actual.fresh_embedding_rows != expected.fresh_embedding_rows ||
        actual.unused_source_embedding_rows != expected.unused_source_embedding_rows ||
        actual.embedding_map_sha256 != expected.embedding_map_sha256 ||
        actual.source_unused_embedding_rows != expected.source_unused_embedding_rows)
        fail("aggregate or embedding accounting mismatch");
    if (actual.blocks.size() != expected.blocks.size())
        fail("derived block-count mismatch");
    for (size_t i = 0; i < expected.blocks.size(); i++) {
        const auto& want = expected.blocks[i];
        const auto& got = actual.blocks[i];
        if (want.name != got.name || want.action != got.action ||
            want.source_offset != got.source_offset ||
            want.target_offset != got.target_offset || want.floats != got.floats)
            fail("derived block mismatch at index " + std::to_string(i) + " " + want.name);
    }
    if (actual.embedding_rows.size() != expected.embedding_rows.size())
        fail("derived embedding-row count mismatch");
    for (size_t i = 0; i < expected.embedding_rows.size(); i++) {
        const auto& want = expected.embedding_rows[i];
        const auto& got = actual.embedding_rows[i];
        if (want.target_id != got.target_id || want.source_id != got.source_id ||
            want.action != got.action)
            fail("derived embedding-row mismatch at index " + std::to_string(i));
    }
    if (actual.aliases.size() != expected.aliases.size())
        fail("derived alias-count mismatch");
    for (size_t i = 0; i < expected.aliases.size(); i++) {
        const auto& want = expected.aliases[i];
        const auto& got = actual.aliases[i];
        if (want.id != got.id || want.source_id != got.source_id ||
            want.target_id != got.target_id || want.source_token != got.source_token ||
            want.target_token != got.target_token || want.action != got.action)
            fail("derived alias mismatch at index " + std::to_string(i));
    }
}

}  // namespace rawlm_decision_transfer_accounting
