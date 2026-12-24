#pragma once
// Span-scoped Gem4 option/value roles.
//
// This file is included by common.h after the JSON/file utilities. The plain
// OptionRoleView and option_role_* functions are shared by host tests and CUDA
// kernels. Role tables stay separate: numeric_value_mask is used only in value
// spans, while option/colon/number tables are used only at header positions.
// Cross-table token-ID overlap is valid and intentional.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace option_roles_detail {

static constexpr const char* kLegacyV162VocabSha256 =
    "6694770a6dc46ea67fb407b25598acbf9bf65e2e48755c7da209eda9d036ab9a";
static constexpr const char* kLegacyV162RoleImageSha256 =
    "95b408ac11581e3bce3416ae2b1f02c5f29ce1d3ef87d9073e809e9bbd4066e4";

[[noreturn]] inline void fail(const std::string& message) {
    throw std::runtime_error("option_roles: " + message);
}

inline size_t checked_add_size(size_t a, size_t b, const char* what) {
    if (a > std::numeric_limits<size_t>::max() - b)
        fail(std::string("size overflow in ") + what);
    return a + b;
}

inline size_t checked_mul_size(size_t a, size_t b, const char* what) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a)
        fail(std::string("size overflow in ") + what);
    return a * b;
}

inline size_t checked_array_bytes(size_t count, size_t element_size,
                                  const char* what) {
    return checked_mul_size(count, element_size, what);
}

// ---------------------------------------------------------------------------
// SHA-256 (used for the generator-compatible canonical role image and for
// checkpoint/vocab provenance; no external crypto dependency).
// ---------------------------------------------------------------------------

class Sha256 {
public:
    Sha256() : state_{0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
                      0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U} {}

    void update(const uint8_t* data, size_t size) {
        total_bytes_ += size;
        while (size > 0) {
            size_t take = std::min(size, buffer_.size() - buffered_);
            std::memcpy(buffer_.data() + buffered_, data, take);
            buffered_ += take;
            data += take;
            size -= take;
            if (buffered_ == buffer_.size()) {
                transform(buffer_.data());
                buffered_ = 0;
            }
        }
    }

    std::string finish_hex() {
        const uint64_t bit_size = total_bytes_ * 8ULL;
        buffer_[buffered_++] = 0x80U;
        if (buffered_ > 56) {
            while (buffered_ < 64) buffer_[buffered_++] = 0;
            transform(buffer_.data());
            buffered_ = 0;
        }
        while (buffered_ < 56) buffer_[buffered_++] = 0;
        for (int i = 0; i < 8; i++)
            buffer_[63 - i] = (uint8_t)(bit_size >> (8 * i));
        transform(buffer_.data());
        std::ostringstream out;
        out << std::hex << std::setfill('0');
        for (uint32_t word : state_) out << std::setw(8) << word;
        return out.str();
    }

private:
    static uint32_t rotate_right(uint32_t x, int n) {
        return (x >> n) | (x << (32 - n));
    }

    void transform(const uint8_t* block) {
        static constexpr std::array<uint32_t, 64> K = {
            0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,
            0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
            0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,
            0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
            0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,
            0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
            0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,
            0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
            0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,
            0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
            0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,
            0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
            0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,
            0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
            0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,
            0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U
        };
        uint32_t w[64];
        for (int i = 0; i < 16; i++) {
            w[i] = ((uint32_t)block[4 * i] << 24) |
                   ((uint32_t)block[4 * i + 1] << 16) |
                   ((uint32_t)block[4 * i + 2] << 8) |
                   (uint32_t)block[4 * i + 3];
        }
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = rotate_right(w[i - 15], 7) ^
                          rotate_right(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotate_right(w[i - 2], 17) ^
                          rotate_right(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (int i = 0; i < 64; i++) {
            uint32_t s1 = rotate_right(e, 6) ^ rotate_right(e, 11) ^
                          rotate_right(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + s1 + ch + K[i] + w[i];
            uint32_t s0 = rotate_right(a, 2) ^ rotate_right(a, 13) ^
                          rotate_right(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = s0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
        state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
    }

    std::array<uint32_t, 8> state_;
    std::array<uint8_t, 64> buffer_{};
    size_t buffered_ = 0;
    uint64_t total_bytes_ = 0;
};

inline std::string sha256_hex(const uint8_t* data, size_t size) {
    Sha256 hash;
    hash.update(data, size);
    return hash.finish_hex();
}

inline std::string sha256_hex(const std::string& text) {
    return sha256_hex((const uint8_t*)text.data(), text.size());
}

inline std::string sha256_hex(const std::vector<uint8_t>& bytes) {
    return sha256_hex(bytes.data(), bytes.size());
}

// ---------------------------------------------------------------------------
// Strict JSON helpers. JsonValue and parse_json are defined by common.h before
// including this file.
// ---------------------------------------------------------------------------

inline void validate_unique_keys(const JsonValue& value) {
    if (value.type != JsonValue::OBJ) {
        for (const auto& item : value.arr) validate_unique_keys(item);
        return;
    }
    std::set<std::string> keys;
    for (const auto& item : value.obj) {
        if (!keys.insert(item.first).second)
            fail("duplicate JSON key '" + item.first + "'");
        validate_unique_keys(item.second);
    }
}

inline const JsonValue* member(const JsonValue& object, const std::string& key) {
    if (object.type != JsonValue::OBJ) fail("expected JSON object for '" + key + "'");
    const JsonValue* result = nullptr;
    for (const auto& item : object.obj) {
        if (item.first == key) {
            if (result) fail("duplicate key '" + key + "'");
            result = &item.second;
        }
    }
    return result;
}

inline const JsonValue& required_member(const JsonValue& object,
                                        const std::string& key) {
    const JsonValue* value = member(object, key);
    if (!value) fail("missing required field '" + key + "'");
    return *value;
}

inline int strict_int(const JsonValue& value, const std::string& field) {
    if (value.type != JsonValue::NUM || !std::isfinite(value.num) ||
        std::trunc(value.num) != value.num ||
        value.num < (double)std::numeric_limits<int>::min() ||
        value.num > (double)std::numeric_limits<int>::max())
        fail("field '" + field + "' must be a 32-bit integer");
    return (int)value.num;
}

inline std::vector<int> strict_int_list(const JsonValue& value,
                                        const std::string& field) {
    if (value.type != JsonValue::ARR) fail("field '" + field + "' must be an array");
    std::vector<int> out;
    out.reserve(value.arr.size());
    for (size_t i = 0; i < value.arr.size(); i++)
        out.push_back(strict_int(value.arr[i], field + "[" + std::to_string(i) + "]"));
    return out;
}

inline std::map<std::string, int> strict_int_map(const JsonValue& value,
                                                 const std::string& field) {
    if (value.type != JsonValue::OBJ) fail("field '" + field + "' must be an object");
    std::map<std::string, int> out;
    for (const auto& item : value.obj) {
        if (!out.emplace(item.first, strict_int(item.second, field + "." + item.first)).second)
            fail("duplicate key in '" + field + "'");
    }
    return out;
}

inline std::map<std::string, int> parse_vocab(const JsonValue& value) {
    if (value.type != JsonValue::OBJ) fail("vocab.json root must be an object");
    std::map<std::string, int> vocab;
    std::set<int> ids;
    for (const auto& item : value.obj) {
        int id = strict_int(item.second, "vocab." + item.first);
        if (id < 0) fail("negative token ID for '" + item.first + "'");
        if (!ids.insert(id).second) fail("duplicate token ID " + std::to_string(id));
        vocab.emplace(item.first, id);
    }
    if (vocab.empty()) fail("vocab.json is empty");
    if ((int)vocab.size() > 65536) fail("vocab_size exceeds uint16 token interface");
    for (size_t id = 0; id < vocab.size(); id++) {
        if (!ids.count((int)id)) fail("token IDs are not contiguous at " + std::to_string(id));
    }
    return vocab;
}

inline bool numeric_spelling(const std::string& token) {
    if (token == "-" || token == ".") return true;
    if (token.empty()) return false;
    for (char c : token) if (c < '0' || c > '9') return false;
    return true;
}

}  // namespace option_roles_detail

// ---------------------------------------------------------------------------
// Public host contract and plain host/device view.
// ---------------------------------------------------------------------------

struct OptionRoles {
    int version = 0;
    int vocab_size = 0;
    int sep_id = -1;
    int decide_id = -1;
    std::vector<int> option_keyword_ids;
    std::vector<int> colon_ids;
    std::map<std::string, int> option_number_ids;
    std::map<std::string, int> option_number_values;
    std::vector<int> numeric_value_ids;
    std::string role_image_sha256;
    bool legacy_pinned = false;  // host provenance only; not in canonical JSON
};

struct OptionRoleView {
    const uint64_t* numeric_value_mask = nullptr;
    int vocab_size = 0;
    int mask_words = 0;
    int sep_id = -1;
    const int* option_keyword_ids = nullptr;
    int option_keyword_count = 0;
    const int* colon_ids = nullptr;
    int colon_count = 0;
    const int* option_number_ids = nullptr;
    const int* option_number_values = nullptr;
    int option_number_count = 0;
};

#if defined(__CUDACC__)
#define GEM4_HOST_DEVICE __host__ __device__ inline
#else
#define GEM4_HOST_DEVICE inline
#endif

GEM4_HOST_DEVICE bool option_role_contains(const int* ids, int count, int token) {
    if (!ids || count <= 0) return false;
    for (int i = 0; i < count; i++) if (ids[i] == token) return true;
    return false;
}

GEM4_HOST_DEVICE int option_role_number_value(const OptionRoleView& roles, int token) {
    if (!roles.option_number_ids || !roles.option_number_values) return 0;
    for (int i = 0; i < roles.option_number_count; i++) {
        if (roles.option_number_ids[i] == token) return roles.option_number_values[i];
    }
    return 0;
}

// Numeric-only mask access. Every access checks token and word bounds. Invalid
// input sets valid=false and returns false without reading mask memory.
GEM4_HOST_DEVICE bool option_role_numeric_token(const OptionRoleView& roles,
                                                int token, bool* valid = nullptr) {
    if (valid) *valid = true;
    if (token < 0 || token >= roles.vocab_size || roles.mask_words <= 0 ||
        !roles.numeric_value_mask) {
        if (valid) *valid = false;
        return false;
    }
    int word = token >> 6;
    if (word < 0 || word >= roles.mask_words) {
        if (valid) *valid = false;
        return false;
    }
    return ((roles.numeric_value_mask[word] >> (token & 63)) & 1ULL) != 0ULL;
}

GEM4_HOST_DEVICE int option_role_find_sep(const OptionRoleView& roles,
                                          const uint16_t* tokens, int len) {
    for (int t = 1; t < len; t++) if ((int)tokens[t] == roles.sep_id) return t;
    return -1;
}

// Return the canonical option number for option(t) -> number(t+1) -> colon(t+2),
// or zero when the complete header grammar is not present at t.
GEM4_HOST_DEVICE int option_role_header_number(const OptionRoleView& roles,
                                               const uint16_t* tokens,
                                               int t, int sep) {
    if (t < 0 || t + 2 >= sep) return 0;
    if (!option_role_contains(roles.option_keyword_ids,
                              roles.option_keyword_count, (int)tokens[t])) return 0;
    int value = option_role_number_value(roles, (int)tokens[t + 1]);
    if (value <= 0) return 0;
    if (!option_role_contains(roles.colon_ids, roles.colon_count,
                              (int)tokens[t + 2])) return 0;
    return value;
}

#undef GEM4_HOST_DEVICE

namespace option_roles_detail {

inline std::string json_string(const std::string& text) {
    std::ostringstream out;
    out << '"';
    for (unsigned char c : text) {
        switch (c) {
            case '"': out << "\\\""; break;
            case '\\': out << "\\\\"; break;
            case '\b': out << "\\b"; break;
            case '\f': out << "\\f"; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default:
                if (c < 0x20) {
                    out << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                        << (int)c << std::dec;
                } else {
                    out << (char)c;
                }
        }
    }
    out << '"';
    return out.str();
}

inline std::string canonical_int_list(const std::vector<int>& values) {
    std::ostringstream out;
    out << '[';
    for (size_t i = 0; i < values.size(); i++) {
        if (i) out << ',';
        out << values[i];
    }
    out << ']';
    return out.str();
}

inline std::string canonical_int_map(const std::map<std::string, int>& values) {
    std::ostringstream out;
    out << '{';
    bool first = true;
    for (const auto& item : values) {
        if (!first) out << ',';
        first = false;
        out << json_string(item.first) << ':' << item.second;
    }
    out << '}';
    return out.str();
}

// Byte-compatible with Python json.dumps(payload, sort_keys=True,
// separators=(",", ":" )) for the version-1 integer-only contract.
inline std::string canonical_role_json(const OptionRoles& roles) {
    std::ostringstream out;
    out << "{\"colon_ids\":" << canonical_int_list(roles.colon_ids)
        << ",\"decide_id\":" << roles.decide_id
        << ",\"numeric_value_ids\":" << canonical_int_list(roles.numeric_value_ids)
        << ",\"option_keyword_ids\":" << canonical_int_list(roles.option_keyword_ids)
        << ",\"option_number_ids\":" << canonical_int_map(roles.option_number_ids)
        << ",\"option_number_values\":" << canonical_int_map(roles.option_number_values)
        << ",\"sep_id\":" << roles.sep_id
        << ",\"version\":" << roles.version
        << ",\"vocab_size\":" << roles.vocab_size << '}';
    return out.str();
}

inline bool lowercase_sha256(const std::string& fingerprint) {
    if (fingerprint.size() != 64) return false;
    for (char c : fingerprint) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

inline void validate_id(int id, int vocab_size, const std::string& field) {
    if (id < 0 || id >= vocab_size)
        fail(field + "=" + std::to_string(id) + " out of range [0, " +
             std::to_string(vocab_size) + ")");
}

inline void validate_roles(const OptionRoles& roles, int expected_vocab = 0,
                           int expected_k_max = 0, int expected_sep = -2,
                           int expected_decide = -2) {
    const int vocab_size = expected_vocab > 0 ? expected_vocab : roles.vocab_size;
    if (vocab_size < 1 || vocab_size > 65536)
        fail("vocab_size outside uint16 interface [1, 65536]");
    if (roles.version != 1) fail("unsupported or missing version (expected 1)");
    if (roles.vocab_size != vocab_size) fail("vocab_size mismatch");
    validate_id(roles.sep_id, vocab_size, "sep_id");
    validate_id(roles.decide_id, vocab_size, "decide_id");
    if (expected_sep >= 0 && roles.sep_id != expected_sep) fail("sep_id/root mismatch");
    if (expected_decide >= 0 && roles.decide_id != expected_decide)
        fail("decide_id/root mismatch");

    // Version 1 currently emits one canonical spelling per keyword/colon role.
    // The arrays remain separate and runtime-sized at the device boundary.
    if (roles.option_keyword_ids.size() != 1)
        fail("option_keyword_ids must contain exactly one ID in contract v1");
    if (roles.colon_ids.size() != 1)
        fail("colon_ids must contain exactly one ID in contract v1");
    validate_id(roles.option_keyword_ids[0], vocab_size, "option_keyword_ids[0]");
    validate_id(roles.colon_ids[0], vocab_size, "colon_ids[0]");

    const int k_max = expected_k_max > 0 ? expected_k_max : (int)roles.option_number_ids.size();
    if (k_max < 1 || k_max > 4096) fail("invalid option-number count");
    if ((int)roles.option_number_ids.size() != k_max ||
        (int)roles.option_number_values.size() != k_max)
        fail("option-number count does not match k_max=" + std::to_string(k_max));
    std::set<int> number_ids;
    std::set<int> number_values;
    for (int k = 1; k <= k_max; k++) {
        const std::string key = std::to_string(k);
        auto id_it = roles.option_number_ids.find(key);
        if (id_it == roles.option_number_ids.end())
            fail("missing or noncanonical option_number_ids key '" + key + "'");
        const int id = id_it->second;
        validate_id(id, vocab_size, "option_number_ids." + key);
        if (!number_ids.insert(id).second) fail("duplicate option-number token ID");
        auto value_it = roles.option_number_values.find(std::to_string(id));
        if (value_it == roles.option_number_values.end() || value_it->second != k)
            fail("option_number_values is not the exact inverse for option " + key);
        if (!number_values.insert(value_it->second).second)
            fail("duplicate option-number numeric value");
    }

    if (roles.numeric_value_ids.empty()) fail("numeric_value_ids is empty");
    int previous = -1;
    for (size_t i = 0; i < roles.numeric_value_ids.size(); i++) {
        const int id = roles.numeric_value_ids[i];
        validate_id(id, vocab_size, "numeric_value_ids[" + std::to_string(i) + "]");
        if (id <= previous) fail("numeric_value_ids must be sorted and duplicate-free");
        previous = id;
    }
    // Deliberately no cross-table disjointness check: header/value overlap is
    // required for V=162 and V=180 and is resolved by span position.

    if (!lowercase_sha256(roles.role_image_sha256))
        fail("role_image_sha256 missing or malformed");
    const std::string computed = sha256_hex(canonical_role_json(roles));
    if (computed != roles.role_image_sha256)
        fail("role_image_sha256 mismatch: expected " + computed);
    if (roles.legacy_pinned &&
        (vocab_size != 162 || roles.role_image_sha256 != kLegacyV162RoleImageSha256))
        fail("legacy_pinned requires the exact pinned V=162 role image");
}

inline int vocab_id(const std::map<std::string, int>& vocab,
                    const std::string& token, const std::string& role) {
    auto it = vocab.find(token);
    if (it == vocab.end()) fail("required token '" + token + "' missing for " + role);
    return it->second;
}

inline OptionRoles derive_roles(const std::map<std::string, int>& vocab, int k_max) {
    if (k_max < 1 || k_max > 4096) fail("invalid k_max for role derivation");
    OptionRoles roles;
    roles.version = 1;
    roles.vocab_size = (int)vocab.size();
    roles.sep_id = vocab_id(vocab, "[SEP]", "sep_id");
    roles.decide_id = vocab_id(vocab, "[DECIDE]", "decide_id");
    roles.option_keyword_ids = {vocab_id(vocab, "option", "option_keyword_ids")};
    roles.colon_ids = {vocab_id(vocab, ":", "colon_ids")};
    for (int k = 1; k <= k_max; k++) {
        const std::string token = std::to_string(k);
        const int id = vocab_id(vocab, token, "option_number_ids." + token);
        roles.option_number_ids[token] = id;
        roles.option_number_values[std::to_string(id)] = k;
    }
    for (const auto& item : vocab)
        if (numeric_spelling(item.first)) roles.numeric_value_ids.push_back(item.second);
    std::sort(roles.numeric_value_ids.begin(), roles.numeric_value_ids.end());
    roles.role_image_sha256 = sha256_hex(canonical_role_json(roles));
    return roles;
}

inline OptionRoles parse_roles(const JsonValue& value) {
    if (value.type != JsonValue::OBJ) fail("option_roles must be an object");
    static const std::set<std::string> allowed = {
        "version", "vocab_size", "sep_id", "decide_id", "option_keyword_ids",
        "colon_ids", "option_number_ids", "option_number_values",
        "numeric_value_ids", "role_image_sha256"};
    for (const auto& item : value.obj)
        if (!allowed.count(item.first)) fail("unknown field '" + item.first + "'");

    OptionRoles roles;
    roles.version = strict_int(required_member(value, "version"), "version");
    roles.vocab_size = strict_int(required_member(value, "vocab_size"), "vocab_size");
    roles.sep_id = strict_int(required_member(value, "sep_id"), "sep_id");
    roles.decide_id = strict_int(required_member(value, "decide_id"), "decide_id");
    roles.option_keyword_ids = strict_int_list(
        required_member(value, "option_keyword_ids"), "option_keyword_ids");
    roles.colon_ids = strict_int_list(required_member(value, "colon_ids"), "colon_ids");
    roles.option_number_ids = strict_int_map(
        required_member(value, "option_number_ids"), "option_number_ids");
    roles.option_number_values = strict_int_map(
        required_member(value, "option_number_values"), "option_number_values");
    roles.numeric_value_ids = strict_int_list(
        required_member(value, "numeric_value_ids"), "numeric_value_ids");
    const JsonValue* fingerprint = member(value, "role_image_sha256");
    if (!fingerprint) fail("missing required field 'role_image_sha256'");
    if (fingerprint->type != JsonValue::STR) fail("role_image_sha256 must be a string");
    roles.role_image_sha256 = fingerprint->str;
    return roles;
}

template <typename T>
inline void expect_same(const T& actual, const T& expected, const std::string& field) {
    if (!(actual == expected)) fail(field + " does not match vocab.json-derived contract");
}

inline OptionRoles load_roles(const JsonValue& meta_root, const JsonValue& vocab_root,
                              int root_vocab_size, int root_k_max, int root_sep,
                              int root_decide, const std::string& vocab_sha256) {
    const auto vocab = parse_vocab(vocab_root);
    if ((int)vocab.size() != root_vocab_size) fail("vocab.json/root vocab_size mismatch");
    const OptionRoles expected = derive_roles(vocab, root_k_max);
    const JsonValue* roles_value = member(meta_root, "option_roles");
    if (!roles_value) {
        // Explicit, pinned legacy path only. Any other metadata without roles
        // fails closed; there is no hardcoded-ID silent fallback.
        if (vocab_sha256 != kLegacyV162VocabSha256 ||
            expected.role_image_sha256 != kLegacyV162RoleImageSha256)
            fail("missing option_roles and vocab is not the pinned V=162 legacy image");
        OptionRoles legacy = expected;
        legacy.legacy_pinned = true;
        validate_roles(legacy, root_vocab_size, root_k_max, root_sep, root_decide);
        return legacy;
    }

    OptionRoles actual = parse_roles(*roles_value);
    validate_roles(actual, root_vocab_size, root_k_max, root_sep, root_decide);
    expect_same(actual.version, expected.version, "version");
    expect_same(actual.vocab_size, expected.vocab_size, "vocab_size");
    expect_same(actual.sep_id, expected.sep_id, "sep_id");
    expect_same(actual.decide_id, expected.decide_id, "decide_id");
    expect_same(actual.option_keyword_ids, expected.option_keyword_ids, "option_keyword_ids");
    expect_same(actual.colon_ids, expected.colon_ids, "colon_ids");
    expect_same(actual.option_number_ids, expected.option_number_ids, "option_number_ids");
    expect_same(actual.option_number_values, expected.option_number_values,
                "option_number_values");
    expect_same(actual.numeric_value_ids, expected.numeric_value_ids, "numeric_value_ids");
    expect_same(actual.role_image_sha256, expected.role_image_sha256, "role_image_sha256");
    return actual;
}

// Host-owned immutable role image. Copying is disabled so view pointers cannot
// dangle. CUDA init uploads these separate tables and builds a device view.
struct OptionRoleImage {
    OptionRoles roles;
    std::vector<uint64_t> numeric_value_mask;
    std::vector<int> option_keyword_ids;
    std::vector<int> colon_ids;
    std::vector<int> option_number_ids;
    std::vector<int> option_number_values;
    OptionRoleView view;

    explicit OptionRoleImage(const OptionRoles& input, int expected_vocab = 0,
                             int expected_k_max = 0, int expected_sep = -2,
                             int expected_decide = -2)
        : roles(input) {
        validate_roles(roles, expected_vocab, expected_k_max, expected_sep, expected_decide);
        const int vocab_size = expected_vocab > 0 ? expected_vocab : roles.vocab_size;
        const int k_max = expected_k_max > 0 ? expected_k_max : (int)roles.option_number_ids.size();
        option_keyword_ids = roles.option_keyword_ids;
        colon_ids = roles.colon_ids;
        option_number_ids.reserve(k_max);
        option_number_values.reserve(k_max);
        for (int k = 1; k <= k_max; k++) {
            const int id = roles.option_number_ids.at(std::to_string(k));
            option_number_ids.push_back(id);
            option_number_values.push_back(k);
        }
        const size_t words = ((size_t)vocab_size + 63U) / 64U;
        numeric_value_mask.assign(words, 0ULL);
        for (int id : roles.numeric_value_ids) {
            const size_t word = (size_t)id >> 6;
            if (word >= words) fail("numeric mask word out of range during init");
            numeric_value_mask[word] |= 1ULL << (id & 63);
        }
        view.numeric_value_mask = numeric_value_mask.data();
        view.vocab_size = vocab_size;
        view.mask_words = (int)numeric_value_mask.size();
        view.sep_id = roles.sep_id;
        view.option_keyword_ids = option_keyword_ids.data();
        view.option_keyword_count = (int)option_keyword_ids.size();
        view.colon_ids = colon_ids.data();
        view.colon_count = (int)colon_ids.size();
        view.option_number_ids = option_number_ids.data();
        view.option_number_values = option_number_values.data();
        view.option_number_count = (int)option_number_ids.size();
    }

    OptionRoleImage(const OptionRoleImage&) = delete;
    OptionRoleImage& operator=(const OptionRoleImage&) = delete;
};

// Reject malformed/truncated/noncanonical header candidates before launch.
// Plain non-option sequences, K mismatches, and empty value spans retain the
// incumbent pool_ok=0 fallback behavior. Returns false and sets error on a
// malformed header; legitimate cross-table ID overlap is never rejected.
inline bool validate_sequence_spans(const OptionRoleView& roles,
                                    const uint16_t* tokens, int len, int k,
                                    std::string* error) {
    (void)k;  // Count mismatch remains a device-side fallback, as in the control.
    const int sep = option_role_find_sep(roles, tokens, len);
    if (sep < 0) return true;
    int header_count = 0;
    for (int t = 1; t < sep; t++) {
        if (!option_role_contains(roles.option_keyword_ids,
                                  roles.option_keyword_count, (int)tokens[t])) continue;
        const bool has_number = t + 1 < sep;
        const bool has_colon = t + 2 < sep;
        bool candidate = has_number &&
            (option_role_contains(roles.colon_ids, roles.colon_count, (int)tokens[t + 1]) ||
             option_role_number_value(roles, (int)tokens[t + 1]) > 0);
        // Header validation uses header tables only. A colon in either header
        // slot also marks a candidate, so noncanonical numbers such as 9 or 01
        // fail closed without consulting the numeric value mask out of span.
        if (has_colon && option_role_contains(roles.colon_ids, roles.colon_count,
                                              (int)tokens[t + 2])) candidate = true;
        if (!candidate) continue;  // ordinary prose use of the word "option"
        if (!has_colon) {
            *error = "truncated option header at token " + std::to_string(t);
            return false;
        }
        const int value = option_role_header_number(roles, tokens, t, sep);
        if (value <= 0) {
            *error = "malformed or noncanonical option header at token " + std::to_string(t);
            return false;
        }
        header_count++;
        if (value != header_count) {
            *error = "nonsequential option header at token " + std::to_string(t) +
                     ": expected " + std::to_string(header_count) + ", got " +
                     std::to_string(value);
            return false;
        }
    }
    return true;
}

// Host-side span-guard decision shared by CudaModel::validate_inputs
// (src/model.cu) and the CPU no-UB gate harness (tools/role_row_fallback_cpu_test.cpp)
// so the gate exercises the exact production guard code path rather than a
// re-implementation. Implements the od-review-2 (2026-12-22) design ruling:
// the infer-only role-row opt-in may bypass ONLY this malformed-header exit,
// and only when the caller has already verified the split allowlist.
//
// Returns true when the row may proceed to launch. On a malformed header:
//   - opt-in off (incumbent): returns false, sets *error, *bypassed=false.
//   - opt-in on: returns true, sets *error (for diagnostics), *bypassed=true.
// A row that passes validate_sequence_spans is never marked bypassed, so the
// opt-in is a no-op for well-formed rows (default-off bit-identity).
inline bool span_guard_row_allowed(const OptionRoleView& roles,
                                   const uint16_t* tokens, int len, int k,
                                   bool role_row_opt_in, std::string* error,
                                   bool* bypassed) {
    *bypassed = false;
    if (validate_sequence_spans(roles, tokens, len, k, error)) return true;
    if (role_row_opt_in) {
        *bypassed = true;
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Checkpoint provenance. V1 binds role image and vocab bytes; V2 additionally
// binds the canonical parameter-layout offset SHA. Role-only headers and raw
// float payloads remain readable only for the explicitly pinned legacy V162 V1 identity.
// ---------------------------------------------------------------------------

static constexpr std::array<uint8_t, 8> kCheckpointMagic =
    {'M', '5', 'C', 'K', 'P', 'T', '1', 0};
static constexpr std::array<uint8_t, 8> kCheckpointMagicV2 =
    {'M', '5', 'C', 'K', 'P', 'T', '2', 0};

struct CheckpointContext {
    int vocab_size = 0;
    uint64_t num_params = 0;
    std::string role_image_sha256;
    std::string vocab_sha256;
    bool allow_pinned_v162_raw = false;
    // Version 1 is the legacy role/vocab identity. Version 2 additionally
    // binds the canonical parameter-layout offset SHA and uses M5CKPT2 magic.
    int identity_version = 1;
    std::string layout_sha256;
};

inline void append_u32(std::vector<uint8_t>& out, uint32_t value) {
    for (int i = 0; i < 4; i++) out.push_back((uint8_t)(value >> (8 * i)));
}

inline void append_u64(std::vector<uint8_t>& out, uint64_t value) {
    for (int i = 0; i < 8; i++) out.push_back((uint8_t)(value >> (8 * i)));
}

inline uint32_t read_u32(const std::vector<uint8_t>& data, size_t offset) {
    if (offset > data.size() || data.size() - offset < 4) fail("truncated checkpoint u32");
    uint32_t value = 0;
    for (int i = 0; i < 4; i++) value |= (uint32_t)data[offset + i] << (8 * i);
    return value;
}

inline uint64_t read_u64(const std::vector<uint8_t>& data, size_t offset) {
    if (offset > data.size() || data.size() - offset < 8) fail("truncated checkpoint u64");
    uint64_t value = 0;
    for (int i = 0; i < 8; i++) value |= (uint64_t)data[offset + i] << (8 * i);
    return value;
}

inline size_t checked_checkpoint_payload_size(uint64_t num_params) {
    if (num_params > (uint64_t)std::numeric_limits<size_t>::max())
        fail("checkpoint parameter count exceeds host size_t");
    return checked_array_bytes((size_t)num_params, sizeof(float), "checkpoint payload");
}

inline std::string checkpoint_identity_sha256(const std::string& role_image_sha256,
                                              const std::string& vocab_sha256) {
    if (!lowercase_sha256(role_image_sha256)) fail("invalid checkpoint role image SHA256");
    if (!lowercase_sha256(vocab_sha256)) fail("invalid checkpoint vocab SHA256");
    return sha256_hex(std::string("m5-checkpoint-identity-v1\n") +
                      role_image_sha256 + "\n" + vocab_sha256);
}

inline std::string checkpoint_identity_sha256_v2(
        const std::string& role_image_sha256,
        const std::string& vocab_sha256,
        const std::string& layout_sha256) {
    if (!lowercase_sha256(role_image_sha256)) fail("invalid checkpoint role image SHA256");
    if (!lowercase_sha256(vocab_sha256)) fail("invalid checkpoint vocab SHA256");
    if (!lowercase_sha256(layout_sha256)) fail("invalid checkpoint layout SHA256");
    return sha256_hex(std::string("m5-checkpoint-identity-v2\n") +
                      role_image_sha256 + "\n" + vocab_sha256 + "\n" +
                      layout_sha256);
}

inline std::string checkpoint_identity_sha256(const CheckpointContext& ctx) {
    if (ctx.vocab_size <= 0 || ctx.vocab_size > 65536)
        fail("checkpoint vocab size outside uint16 contract");
    if (ctx.identity_version == 1) {
        if (!ctx.layout_sha256.empty())
            fail("legacy v1 checkpoint context must not carry a layout identity");
        return checkpoint_identity_sha256(ctx.role_image_sha256, ctx.vocab_sha256);
    }
    if (ctx.identity_version == 2) {
        return checkpoint_identity_sha256_v2(
            ctx.role_image_sha256, ctx.vocab_sha256, ctx.layout_sha256);
    }
    fail("unsupported checkpoint identity version");
}

inline bool pinned_legacy_role_checkpoint(const CheckpointContext& ctx) {
    return ctx.identity_version == 1 && ctx.vocab_size == 162 &&
           ctx.vocab_sha256 == kLegacyV162VocabSha256 &&
           ctx.role_image_sha256 == kLegacyV162RoleImageSha256;
}

inline bool pinned_v162_raw_checkpoint(const CheckpointContext& ctx) {
    return ctx.identity_version == 1 && ctx.allow_pinned_v162_raw &&
           ctx.vocab_size == 162 &&
           ctx.vocab_sha256 == kLegacyV162VocabSha256 &&
           ctx.role_image_sha256 == kLegacyV162RoleImageSha256;
}

inline std::vector<uint8_t> encode_checkpoint(const CheckpointContext& ctx,
                                              const void* payload,
                                              size_t payload_bytes) {
    const std::string identity = checkpoint_identity_sha256(ctx);
    const size_t expected = checked_checkpoint_payload_size(ctx.num_params);
    if (expected != payload_bytes) fail("checkpoint parameter/payload size mismatch");
    if (payload_bytes && !payload) fail("null checkpoint payload");
    std::vector<uint8_t> out;
    const size_t header = 8 + 4 + 64 + 8 + 8;
    out.reserve(checked_add_size(header, payload_bytes, "checkpoint"));
    if (ctx.identity_version == 2) {
        out.insert(out.end(), kCheckpointMagicV2.begin(), kCheckpointMagicV2.end());
    } else {
        out.insert(out.end(), kCheckpointMagic.begin(), kCheckpointMagic.end());
    }
    append_u32(out, 64);
    out.insert(out.end(), identity.begin(), identity.end());
    append_u64(out, ctx.num_params);
    append_u64(out, payload_bytes);
    const uint8_t* bytes = (const uint8_t*)payload;
    if (payload_bytes) out.insert(out.end(), bytes, bytes + payload_bytes);
    return out;
}

struct CheckpointPayload {
    const uint8_t* data = nullptr;
    size_t size = 0;
    bool legacy_raw = false;
    bool legacy_role_only = false;
};

inline CheckpointPayload decode_checkpoint(const std::vector<uint8_t>& data,
                                           const CheckpointContext& ctx) {
    const size_t expected_payload = checked_checkpoint_payload_size(ctx.num_params);
    int header_version = 0;
    if (data.size() >= kCheckpointMagic.size() &&
        std::equal(kCheckpointMagic.begin(), kCheckpointMagic.end(), data.begin())) {
        header_version = 1;
    } else if (data.size() >= kCheckpointMagicV2.size() &&
               std::equal(kCheckpointMagicV2.begin(), kCheckpointMagicV2.end(), data.begin())) {
        header_version = 2;
    }
    if (header_version == 0) {
        if (data.size() == expected_payload && pinned_v162_raw_checkpoint(ctx))
            return {data.data(), data.size(), true, false};
        if (data.size() == expected_payload)
            fail("checkpoint lacks bound identity (raw load is exact pinned-V162 only)");
        fail("checkpoint size mismatch or invalid header");
    }
    if (header_version != ctx.identity_version)
        fail("checkpoint identity version mismatch: checkpoint=" +
             std::to_string(header_version) + " current=" +
             std::to_string(ctx.identity_version));
    const std::string expected_identity = checkpoint_identity_sha256(ctx);
    size_t offset = 8;
    const uint32_t fingerprint_size = read_u32(data, offset); offset += 4;
    if (fingerprint_size != 64 || offset > data.size() || data.size() - offset < 64)
        fail("malformed checkpoint fingerprint header");
    const std::string fingerprint((const char*)data.data() + offset, 64);
    offset += 64;
    const uint64_t num_params = read_u64(data, offset); offset += 8;
    const uint64_t payload_size = read_u64(data, offset); offset += 8;
    if (!lowercase_sha256(fingerprint)) fail("malformed checkpoint identity fingerprint");
    const bool current_identity = fingerprint == expected_identity;
    const bool legacy_role_only = !current_identity && pinned_legacy_role_checkpoint(ctx) &&
        fingerprint == ctx.role_image_sha256;
    if (!current_identity && !legacy_role_only)
        fail("checkpoint role/vocab/layout identity mismatch: checkpoint=" + fingerprint +
             " current=" + expected_identity);
    if (num_params != ctx.num_params) fail("checkpoint parameter count mismatch");
    if (payload_size != expected_payload || payload_size > std::numeric_limits<size_t>::max())
        fail("checkpoint payload size mismatch");
    if (offset > data.size() || data.size() - offset != (size_t)payload_size)
        fail("checkpoint truncated or trailing payload bytes");
    return {data.data() + offset, (size_t)payload_size, false, legacy_role_only};
}

}  // namespace option_roles_detail

using OptionRoleImage = option_roles_detail::OptionRoleImage;
