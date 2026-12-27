#pragma once
// lm_fixture_builder.h — shared deterministic synthetic pack builder for the
// pod-nl1-lm-device host proof suites (tools/lm_device_cpu_test.cpp,
// tools/lm_pack_fixture_gen.cpp). Host-only; no CUDA. Builds packs from the
// PRODUCTION role/vocab code (option_roles_detail::derive_roles +
// canonical_role_json), the same pattern tools/lm_entry_cpu_test.cpp uses
// inline; extracted here so the new suites share one builder. All fixtures
// are deterministic synthetic data derived from the approved NL1 vocab
// shape (specials + option numbers + prose filler); no OD, PMC, external,
// or pretrained data.

#include "src/common.h"
#include "src/option_roles.h"

#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include <sys/stat.h>
#include <sys/types.h>

namespace lm_fixture {

inline void write_text(const std::string& path, const std::string& text) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { std::perror("fopen"); std::exit(1); }
    std::fwrite(text.data(), 1, text.size(), f);
    std::fclose(f);
}

inline void write_u16(const std::string& path, const std::vector<uint16_t>& v) {
    write_text(path, std::string((const char*)v.data(), v.size() * sizeof(uint16_t)));
}
inline void write_i32(const std::string& path, const std::vector<int32_t>& v) {
    write_text(path, std::string((const char*)v.data(), v.size() * sizeof(int32_t)));
}
inline void write_f32(const std::string& path, const std::vector<float>& v) {
    write_text(path, std::string((const char*)v.data(), v.size() * sizeof(float)));
}

// Build a contiguous vocab [0,V) with the decision specials + option numbers
// + numeric tokens + prose filler, derive roles via production code, and
// write vocab.json + meta.json (with the option_roles block and, when
// lm_mode_required >= 0, the lm_mode_required field).
inline void build_arm(const std::string& dir, int V, int k_max, int max_seq_len,
                      int lm_mode_required) {
    mkdir(dir.c_str(), 0700);
    std::map<std::string, int> vocab;
    vocab["[PAD]"] = 0;
    vocab["[UNK]"] = 1;
    vocab["[SEP]"] = 2;
    vocab["[DECIDE]"] = 3;
    vocab["option"] = 4;
    vocab[":"] = 5;
    int next = 6;
    for (int k = 1; k <= k_max; k++) vocab[std::to_string(k)] = next++;
    vocab["0"] = next++;  // extra numeric token
    for (int i = next; i < V; i++) vocab["tok" + std::to_string(i)] = i;
    if ((int)vocab.size() != V) {
        std::fprintf(stderr, "fixture vocab not contiguous\n");
        std::exit(1);
    }

    std::string vj = "{";
    bool first = true;
    for (const auto& kv : vocab) {
        if (!first) vj += ",";
        first = false;
        vj += option_roles_detail::json_string(kv.first) + ":" +
              std::to_string(kv.second);
    }
    vj += "}";
    write_text(dir + "/vocab.json", vj);

    const OptionRoles roles = option_roles_detail::derive_roles(vocab, k_max);
    std::string roles_json = option_roles_detail::canonical_role_json(roles);
    roles_json.insert(roles_json.size() - 1,
                      ",\"role_image_sha256\":" +
                          option_roles_detail::json_string(roles.role_image_sha256));

    std::string meta = "{";
    meta += "\"vocab_size\":" + std::to_string(V);
    meta += ",\"max_seq_len\":" + std::to_string(max_seq_len);
    meta += ",\"k_max\":" + std::to_string(k_max);
    meta += ",\"pad_token\":0";
    meta += ",\"unk_token\":1";
    meta += ",\"sep_token\":2";
    meta += ",\"decide_token\":3";
    if (lm_mode_required >= 0)
        meta += ",\"lm_mode_required\":" + std::to_string(lm_mode_required);
    meta += ",\"option_roles\":" + roles_json;
    meta += "}";
    write_text(dir + "/meta.json", meta);
}

// Write an LM split: tokens (PAD-right) + len only.
inline void write_lm_split(const std::string& dir, const std::string& split,
                           const std::vector<std::vector<uint16_t>>& rows,
                           int T, uint16_t pad_id) {
    std::vector<uint16_t> tokens;
    std::vector<int32_t> lens;
    for (const auto& r : rows) {
        lens.push_back((int32_t)r.size());
        for (int t = 0; t < T; t++)
            tokens.push_back(t < (int)r.size() ? r[t] : pad_id);
    }
    write_u16(dir + "/" + split + "_tokens.bin", tokens);
    write_i32(dir + "/" + split + "_len.bin", lens);
}

// Write a decision split: tokens + len + k + target + outcome.
inline void write_decision_split(const std::string& dir, const std::string& split,
                                 const std::vector<std::vector<uint16_t>>& rows,
                                 int T, uint16_t pad_id, int k_max) {
    std::vector<uint16_t> tokens;
    std::vector<int32_t> lens, ks, outcomes;
    std::vector<float> targets;
    for (size_t i = 0; i < rows.size(); i++) {
        const auto& r = rows[i];
        lens.push_back((int32_t)r.size());
        for (int t = 0; t < T; t++)
            tokens.push_back(t < (int)r.size() ? r[t] : pad_id);
        const int k = 1 + (int)(i % (size_t)k_max);
        ks.push_back(k);
        outcomes.push_back((int32_t)(i % (size_t)k));
        for (int j = 0; j < k_max; j++)
            targets.push_back(j < k ? 1.0f / (float)k : 0.0f);
    }
    write_u16(dir + "/" + split + "_tokens.bin", tokens);
    write_i32(dir + "/" + split + "_len.bin", lens);
    write_i32(dir + "/" + split + "_k.bin", ks);
    write_f32(dir + "/" + split + "_target.bin", targets);
    write_i32(dir + "/" + split + "_outcome.bin", outcomes);
}

}  // namespace lm_fixture
