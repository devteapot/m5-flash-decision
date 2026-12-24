#pragma once
// common.h — shared utilities: timing, random numbers, file I/O, math helpers,
// meta.json parsing, and the Jev-style Dataset loader.
//
// Owned by impl-train per docs/implementation-spec.md sections 5-6.
// Dataset format follows spec section 1 (uint16 tokens, float32 soft targets,
// int32 lengths/K/outcomes). impl-model must not change this file.

#include <chrono>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cctype>
#include <string>
#include <vector>
#include <utility>
#include <initializer_list>
#include <stdexcept>
#include <algorithm>
#include <limits>

#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && \
    __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
#error "data files are little-endian; big-endian hosts are not supported"
#endif

// ---------------------------------------------------------------------------
// Timing
// ---------------------------------------------------------------------------

struct Timer {
    std::chrono::high_resolution_clock::time_point start_time;
    Timer() { reset(); }
    void reset() { start_time = std::chrono::high_resolution_clock::now(); }
    double elapsed() const {
        auto now = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double>(now - start_time).count();
    }
};

// ---------------------------------------------------------------------------
// Random numbers (xorshift64*, fast and good enough for init/shuffling)
// ---------------------------------------------------------------------------

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    uint64_t next_u64() {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        return state * 0x2545F4914F6CDD1DULL;
    }
    uint32_t next_u32() { return (uint32_t)(next_u64() >> 32); }
    // Uniform float in [0, 1)
    float next_f32() { return (next_u32() >> 8) * (1.0f / 16777216.0f); }
    // Standard normal via Box-Muller
    float next_normal() {
        float u1 = next_f32();
        float u2 = next_f32();
        if (u1 < 1e-7f) u1 = 1e-7f;
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307179586f * u2);
    }
    // Integer in [0, n)
    int next_int(int n) { return (int)(next_u64() % (uint64_t)n); }
};

// ---------------------------------------------------------------------------
// Math helpers
// ---------------------------------------------------------------------------

inline float silu(float x) { return x / (1.0f + std::exp(-x)); }
inline float silu_grad(float x) {
    float s = 1.0f / (1.0f + std::exp(-x));
    return s * (1.0f + x * (1.0f - s));
}
inline float rms(const float* x, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    return std::sqrt(ss / n + 1e-6f);
}

// ---------------------------------------------------------------------------
// File I/O (all multi-byte files are little-endian, per spec section 1)
// ---------------------------------------------------------------------------

inline std::vector<uint8_t> read_bytes(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    std::fseek(f, 0, SEEK_END);
    long size = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> data(size);
    if (size > 0 && std::fread(data.data(), 1, size, f) != (size_t)size) {
        std::fclose(f);
        throw std::runtime_error("cannot read " + path);
    }
    std::fclose(f);
    return data;
}

inline bool file_exists(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fclose(f);
    return true;
}

inline std::vector<int32_t> read_int32s(const std::string& path) {
    auto bytes = read_bytes(path);
    if (bytes.size() % 4 != 0)
        throw std::runtime_error("int32 file size not a multiple of 4: " + path);
    std::vector<int32_t> out(bytes.size() / 4);
    std::memcpy(out.data(), bytes.data(), bytes.size());
    return out;
}

inline std::vector<uint16_t> read_uint16s(const std::string& path) {
    auto bytes = read_bytes(path);
    if (bytes.size() % 2 != 0)
        throw std::runtime_error("uint16 file size not a multiple of 2: " + path);
    std::vector<uint16_t> out(bytes.size() / 2);
    std::memcpy(out.data(), bytes.data(), bytes.size());
    return out;
}

inline std::vector<float> read_float32s(const std::string& path) {
    auto bytes = read_bytes(path);
    if (bytes.size() % 4 != 0)
        throw std::runtime_error("float32 file size not a multiple of 4: " + path);
    std::vector<float> out(bytes.size() / 4);
    std::memcpy(out.data(), bytes.data(), bytes.size());
    return out;
}

inline void write_bytes(const std::string& path, const void* data, size_t size) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    if (size > 0 && std::fwrite(data, 1, size, f) != size) {
        const int write_errno = errno;
        std::fclose(f);  // Preserve the partial artifact for diagnosis; never retry.
        const std::string detail = write_errno ? std::strerror(write_errno) : "short write";
        throw std::runtime_error("cannot write " + path + ": " + detail);
    }
    if (std::fclose(f) != 0) {
        const int close_errno = errno;
        const std::string detail = close_errno ? std::strerror(close_errno) : "close failed";
        throw std::runtime_error("cannot close " + path + ": " + detail);
    }
}

// ---------------------------------------------------------------------------
// Minimal JSON parser (sufficient for data/meta.json; no external deps)
// ---------------------------------------------------------------------------

struct JsonValue {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    bool boolean = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonValue> arr;
    std::vector<std::pair<std::string, JsonValue>> obj;
};

namespace json_detail {

struct Parser {
    const char* s;
    size_t i = 0;
    size_t n;
    explicit Parser(const std::string& text) : s(text.c_str()), n(text.size()) {}

    [[noreturn]] void fail(const std::string& msg) const {
        throw std::runtime_error("json parse error at byte " + std::to_string(i) +
                                 ": " + msg);
    }
    void ws() {
        while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) i++;
    }
    char peek() {
        ws();
        if (i >= n) fail("unexpected end of input");
        return s[i];
    }
    bool consume(char c) {
        ws();
        if (i < n && s[i] == c) { i++; return true; }
        return false;
    }
    void expect(char c) {
        if (!consume(c)) fail(std::string("expected '") + c + "'");
    }
    void literal(const char* lit) {
        size_t len = std::strlen(lit);
        if (i + len > n || std::strncmp(s + i, lit, len) != 0) fail("invalid literal");
        i += len;
    }

    JsonValue value() {
        char c = peek();
        if (c == '{') return object();
        if (c == '[') return array();
        if (c == '"') {
            JsonValue v; v.type = JsonValue::STR; v.str = string(); return v;
        }
        if (c == 't') {
            literal("true");
            JsonValue v; v.type = JsonValue::BOOL; v.boolean = true; return v;
        }
        if (c == 'f') {
            literal("false");
            JsonValue v; v.type = JsonValue::BOOL; v.boolean = false; return v;
        }
        if (c == 'n') { literal("null"); return JsonValue(); }
        return number();
    }

    JsonValue object() {
        JsonValue v; v.type = JsonValue::OBJ;
        expect('{');
        if (consume('}')) return v;
        while (true) {
            ws();
            if (i >= n || s[i] != '"') fail("expected object key");
            std::string key = string();
            expect(':');
            v.obj.emplace_back(std::move(key), value());
            if (consume('}')) break;
            expect(',');
        }
        return v;
    }

    JsonValue array() {
        JsonValue v; v.type = JsonValue::ARR;
        expect('[');
        if (consume(']')) return v;
        while (true) {
            v.arr.push_back(value());
            if (consume(']')) break;
            expect(',');
        }
        return v;
    }

    std::string string() {
        expect('"');
        std::string out;
        while (true) {
            if (i >= n) fail("unterminated string");
            char c = s[i++];
            if (c == '"') break;
            if (c == '\\') {
                if (i >= n) fail("unterminated escape");
                char e = s[i++];
                switch (e) {
                    case '"': out += '"'; break;
                    case '\\': out += '\\'; break;
                    case '/': out += '/'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case 'n': out += '\n'; break;
                    case 'r': out += '\r'; break;
                    case 't': out += '\t'; break;
                    case 'u': {
                        if (i + 4 > n) fail("bad \\u escape");
                        int code = (int)std::strtol(std::string(s + i, 4).c_str(), nullptr, 16);
                        i += 4;
                        out += (code >= 0 && code < 128) ? (char)code : '?';
                        break;
                    }
                    default: fail("bad escape");
                }
            } else {
                out += c;
            }
        }
        return out;
    }

    JsonValue number() {
        ws();
        const char* start = s + i;
        char* end = nullptr;
        double val = std::strtod(start, &end);
        if (end == start) fail("expected a value");
        i += (size_t)(end - start);
        JsonValue v; v.type = JsonValue::NUM; v.num = val;
        return v;
    }
};

}  // namespace json_detail

inline JsonValue parse_json(const std::string& text) {
    json_detail::Parser p(text);
    JsonValue v = p.value();
    p.ws();
    if (p.i < p.n) p.fail("trailing characters after top-level value");
    return v;
}

inline std::string to_lower(std::string s) {
    for (auto& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

// Depth-first search for a key matching any alias (case-insensitive, so
// "MAX_SEQ_LEN" and "max_seq_len" both match). Keys at shallower nesting
// levels win over deeper ones.
inline const JsonValue* json_find(const JsonValue& v,
                                  const std::vector<std::string>& lower_aliases) {
    if (v.type != JsonValue::OBJ) return nullptr;
    for (const auto& kv : v.obj) {
        std::string k = to_lower(kv.first);
        for (const auto& a : lower_aliases)
            if (k == a) return &kv.second;
    }
    for (const auto& kv : v.obj) {
        const JsonValue* r = json_find(kv.second, lower_aliases);
        if (r) return r;
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// meta.json (written by prepare.py / tasks/phase1/gen.py; contract in
// docs/interface-changes.md and the generator-owned option_roles v1 table).
// ---------------------------------------------------------------------------

#include "option_roles.h"

struct MetaInfo {
    int vocab_size = 0;    // required
    int max_seq_len = 0;   // required (MAX_SEQ_LEN)
    int k_max = 0;         // required (K_MAX)
    int num_train = 0;     // optional, informational
    int num_val = 0;       // optional, informational
    int cls_id = -1;       // optional
    int sep_id = -1;       // required by the span-scoped readout
    int decide_id = -1;    // required: readout position token
    int pad_id = -1;       // required: padding token
    int unk_id = -1;       // optional
    OptionRoles option_roles;  // validated against meta.json + vocab.json
    std::string vocab_sha256;
};

namespace meta_detail {

inline int get_int(const JsonValue& root,
                   std::initializer_list<const char*> aliases,
                   const char* name, bool required, int dflt) {
    // Root metadata fields must be root fields. In particular, never satisfy a
    // missing root vocab_size/sep_id from the nested option_roles object.
    const JsonValue* v = nullptr;
    for (const auto& kv : root.obj) {
        std::string key = to_lower(kv.first);
        for (auto a : aliases) {
            if (key == to_lower(a)) {
                if (v) throw std::runtime_error(std::string("meta.json: duplicate key '") +
                                                name + "'");
                v = &kv.second;
            }
        }
    }
    if (!v) {
        if (required)
            throw std::runtime_error(std::string("meta.json: missing required key '") +
                                     name + "'");
        return dflt;
    }
    if (v->type != JsonValue::NUM || !std::isfinite(v->num) ||
        std::trunc(v->num) != v->num ||
        v->num < (double)std::numeric_limits<int>::min() ||
        v->num > (double)std::numeric_limits<int>::max())
        throw std::runtime_error(std::string("meta.json: key '") + name +
                                 "' is not a 32-bit integer");
    return (int)v->num;
}

}  // namespace meta_detail

inline MetaInfo load_meta(const std::string& dir) {
    auto bytes = read_bytes(dir + "/meta.json");
    std::string text(bytes.begin(), bytes.end());
    JsonValue root = parse_json(text);
    option_roles_detail::validate_unique_keys(root);

    MetaInfo m;
    m.vocab_size  = meta_detail::get_int(root, {"vocab_size"}, "vocab_size", true, 0);
    m.max_seq_len = meta_detail::get_int(root, {"max_seq_len"}, "max_seq_len", true, 0);
    m.k_max       = meta_detail::get_int(root, {"k_max"}, "k_max", true, 0);
    m.num_train   = meta_detail::get_int(root, {"num_train"}, "num_train", false, 0);
    m.num_val     = meta_detail::get_int(root, {"num_val"}, "num_val", false, 0);
    m.cls_id      = meta_detail::get_int(root, {"cls_token", "cls_id", "cls"},
                                         "cls_token", false, -1);
    m.sep_id      = meta_detail::get_int(root, {"sep_token", "sep_id", "sep"},
                                         "sep_token", true, -1);
    m.decide_id   = meta_detail::get_int(root, {"decide_token", "decide_id", "decide"},
                                         "decide_token", true, -1);
    m.pad_id      = meta_detail::get_int(root, {"pad_token", "pad_id", "pad"},
                                         "pad_token", true, -1);
    m.unk_id      = meta_detail::get_int(root, {"unk_token", "unk_id", "unk"},
                                         "unk_token", false, -1);

    if (m.vocab_size < 1 || m.vocab_size > 65536)
        throw std::runtime_error("meta.json: vocab_size out of range [1, 65536]: " +
                                 std::to_string(m.vocab_size));
    if (m.max_seq_len < 1 || m.max_seq_len > 65535)
        throw std::runtime_error("meta.json: max_seq_len out of range [1, 65535]: " +
                                 std::to_string(m.max_seq_len));
    if (m.k_max < 1 || m.k_max > 4096)
        throw std::runtime_error("meta.json: k_max out of range: " +
                                 std::to_string(m.k_max));
    if (m.pad_id < 0 || m.pad_id >= m.vocab_size)
        throw std::runtime_error("meta.json: pad token id out of range [0, vocab_size): " +
                                 std::to_string(m.pad_id));
    if (m.sep_id < 0 || m.sep_id >= m.vocab_size)
        throw std::runtime_error("meta.json: sep token id out of range [0, vocab_size): " +
                                 std::to_string(m.sep_id));
    if (m.decide_id < 0 || m.decide_id >= m.vocab_size)
        throw std::runtime_error("meta.json: decide token id out of range [0, vocab_size): " +
                                 std::to_string(m.decide_id));
    if (m.cls_id >= m.vocab_size || m.unk_id >= m.vocab_size ||
        m.cls_id < -1 || m.unk_id < -1)
        throw std::runtime_error("meta.json: optional cls/unk token id out of range");

    auto vocab_bytes = read_bytes(dir + "/vocab.json");
    std::string vocab_text(vocab_bytes.begin(), vocab_bytes.end());
    JsonValue vocab_root = parse_json(vocab_text);
    option_roles_detail::validate_unique_keys(vocab_root);
    m.vocab_sha256 = option_roles_detail::sha256_hex(vocab_bytes);
    m.option_roles = option_roles_detail::load_roles(
        root, vocab_root, m.vocab_size, m.k_max, m.sep_id, m.decide_id,
        m.vocab_sha256);
    return m;
}

// ---------------------------------------------------------------------------
// Dataset (Jev-style format, spec section 1; loaded from data/ by prepare.py)
//
//   {split}_tokens.bin   uint16 LE [N * MAX_SEQ_LEN] token ids (PAD beyond len)
//   {split}_len.bin      int32  LE [N] valid sequence length per example
//   {split}_target.bin   float32 LE [N * K_MAX] soft target rows; entries beyond
//                        the example's K are zero, first K entries sum to 1
//   {split}_k.bin        int32  LE [N] option count K per example
//   {split}_outcome.bin  int32  LE [N] sampled outcome index in [0, K)
// ---------------------------------------------------------------------------

struct Dataset {
    int num_examples = 0;
    int max_seq_len = 0;
    int k_max = 0;
    bool eval_only = false;
    std::vector<uint16_t> tokens;   // [num_examples * max_seq_len]
    std::vector<int32_t> lens;      // [num_examples]
    std::vector<float> targets;     // standard mode: [num_examples * k_max]
    std::vector<int32_t> ks;        // [num_examples]
    std::vector<int32_t> outcomes;  // standard mode: [num_examples]

    // Standard mode (default) requires and validates target/outcome files.
    // Explicit eval-only mode requires them to be absent, takes k_max from
    // meta.json, and exposes tokens/lens/K for predictions-only inference.
    void load(const std::string& dir, const std::string& split, int expected_k_max = 0,
              bool eval_only_mode = false) {
        const std::string base = dir + "/" + split;
        auto err = [&](const std::string& msg) {
            throw std::runtime_error("dataset '" + split + "': " + msg);
        };
        eval_only = eval_only_mode;
        tokens = read_uint16s(base + "_tokens.bin");
        lens = read_int32s(base + "_len.bin");
        if (!eval_only) targets = read_float32s(base + "_target.bin");
        ks = read_int32s(base + "_k.bin");
        if (!eval_only) outcomes = read_int32s(base + "_outcome.bin");

        num_examples = (int)lens.size();
        if (num_examples == 0) err("empty length file");
        if (tokens.size() % (size_t)num_examples != 0)
            err("token file size " + std::to_string(tokens.size()) +
                " not divisible by num_examples " + std::to_string(num_examples));
        max_seq_len = (int)(tokens.size() / (size_t)num_examples);
        if (max_seq_len < 1) err("derived max_seq_len < 1");
        if ((int)ks.size() != num_examples) err("k file length mismatch");

        const bool has_target = file_exists(base + "_target.bin");
        const bool has_outcome = file_exists(base + "_outcome.bin");
        if (eval_only) {
            if (has_target || has_outcome)
                err("eval-only split must omit target/outcome files; use standard load for scored data");
            if (expected_k_max < 1) err("eval-only load requires meta.json k_max >= 1");
            k_max = expected_k_max;
        } else {
            if (targets.size() % (size_t)num_examples != 0)
                err("target file size not divisible by num_examples");
            int derived_k_max = (int)(targets.size() / (size_t)num_examples);
            if (expected_k_max > 0 && derived_k_max != expected_k_max)
                err("target row width " + std::to_string(derived_k_max) +
                    " != meta.json k_max " + std::to_string(expected_k_max));
            k_max = derived_k_max;
            if ((int)outcomes.size() != num_examples) err("outcome file length mismatch");
        }
        if (k_max < 1) err("derived k_max < 1");

        // Full validation pass so format bugs fail loudly instead of silently
        // corrupting training or predictions.
        for (int i = 0; i < num_examples; i++) {
            int len = lens[i];
            int K = ks[i];
            if (len < 1 || len > max_seq_len)
                err("example " + std::to_string(i) + ": len " + std::to_string(len) +
                    " out of range [1, " + std::to_string(max_seq_len) + "]");
            if (K < 1 || K > k_max)
                err("example " + std::to_string(i) + ": K " + std::to_string(K) +
                    " out of range [1, " + std::to_string(k_max) + "]");
            if (eval_only) continue;
            if (outcomes[i] < 0 || outcomes[i] >= K)
                err("example " + std::to_string(i) + ": outcome " +
                    std::to_string(outcomes[i]) + " out of range [0, K=" +
                    std::to_string(K) + ")");
            const float* row = &targets[(size_t)i * k_max];
            double sum = 0.0;
            for (int k = 0; k < k_max; k++) {
                if (row[k] < -1e-6f)
                    err("example " + std::to_string(i) + ": negative target entry");
                if (k < K) sum += row[k];
                else if (std::fabs(row[k]) > 1e-6f)
                    err("example " + std::to_string(i) +
                        ": non-zero target entry beyond K");
            }
            if (std::fabs(sum - 1.0) > 1e-3)
                err("example " + std::to_string(i) + ": target row sums to " +
                    std::to_string(sum) + " over first K=" + std::to_string(K) +
                    " entries (expected 1)");
        }
    }

    const uint16_t* seq_tokens(int i) const { return &tokens[(size_t)i * max_seq_len]; }
    const float* seq_target(int i) const {
        if (eval_only) throw std::runtime_error("eval-only dataset has no targets");
        return &targets[(size_t)i * k_max];
    }
    int seq_len(int i) const { return lens[i]; }
    int seq_k(int i) const { return ks[i]; }
    int seq_outcome(int i) const {
        if (eval_only) throw std::runtime_error("eval-only dataset has no outcomes");
        return outcomes[i];
    }
};

// Host-only sequence-length pre-flight used by the runners and CPU tests.
// Dataset::load has already validated every lens entry before these helpers
// are called on file-backed data.
inline void validate_dataset_meta_seq_len(const Dataset& data, const MetaInfo& meta) {
    if (data.max_seq_len != meta.max_seq_len) {
        throw std::runtime_error(
            "dataset/meta max_seq_len mismatch: dataset=" +
            std::to_string(data.max_seq_len) + " meta=" +
            std::to_string(meta.max_seq_len));
    }
}

inline int count_overlong_examples(const Dataset& data, int T) {
    if (T < 1) throw std::runtime_error("sequence-length pre-flight requires T >= 1");
    int count = 0;
    for (int i = 0; i < data.num_examples; i++)
        if (data.seq_len(i) > T) count++;
    return count;
}

inline int count_missing_decide(const Dataset& data, int decide_id) {
    if (decide_id < 0 || decide_id > 65535)
        throw std::runtime_error("[DECIDE] pre-flight ID outside uint16 range");
    int count = 0;
    for (int i = 0; i < data.num_examples; i++) {
        const int len = data.seq_len(i);
        if (len < 1 || len > data.max_seq_len)
            throw std::runtime_error("invalid lens entry during [DECIDE] pre-flight");
        if (data.seq_tokens(i)[len - 1] != (uint16_t)decide_id) count++;
    }
    return count;
}
