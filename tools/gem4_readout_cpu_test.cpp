// Hermetic CPU control tests for the span-scoped Gem4 readout role image.
// Build via tools/test_gem4_readout.py; no CUDA compiler/device is used.

#include "src/model.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using option_roles_detail::kLegacyV162RoleImageSha256;

static int checks = 0;

static void check(bool condition, const std::string& message) {
    checks++;
    if (!condition) throw std::runtime_error("CHECK FAILED: " + message);
}

template <typename F>
static void expect_throw(F&& fn, const std::string& message) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, message + " (expected fail-closed exception)");
}

static bool contains(const std::vector<int>& values, int id) {
    return std::find(values.begin(), values.end(), id) != values.end();
}

static int nonnumeric_id(const MetaInfo& meta) {
    const auto& roles = meta.option_roles;
    for (int id = 0; id < meta.vocab_size; id++) {
        if (contains(roles.numeric_value_ids, id) || id == roles.sep_id ||
            id == roles.decide_id || contains(roles.option_keyword_ids, id) ||
            contains(roles.colon_ids, id)) continue;
        bool number = false;
        for (const auto& item : roles.option_number_ids)
            if (item.second == id) number = true;
        if (!number) return id;
    }
    throw std::runtime_error("no nonnumeric fixture token available");
}

struct Sequence {
    std::vector<uint16_t> tokens;
};

// mode 0: canonical lines with three numeric tokens per value span, including
// an option-number ID in the value span (legitimate header/value overlap).
// mode 1: first line has no numeric values (incumbent fallback control).
// mode 2: no option headers (incumbent fallback control).
// mode 3: V=180 '+' and ',' IDs are inserted but must not be counted.
static Sequence make_sequence(const MetaInfo& meta, int K, int mode = 0) {
    const auto& roles = meta.option_roles;
    Sequence out;
    const int other = nonnumeric_id(meta);
    out.tokens.push_back((uint16_t)(meta.cls_id >= 0 ? meta.cls_id : 2));
    if (mode == 2) {
        out.tokens.push_back((uint16_t)other);
        out.tokens.push_back((uint16_t)roles.sep_id);
        out.tokens.push_back((uint16_t)roles.decide_id);
        return out;
    }
    for (int k = 1; k <= K; k++) {
        out.tokens.push_back((uint16_t)roles.option_keyword_ids.at(0));
        out.tokens.push_back((uint16_t)roles.option_number_ids.at(std::to_string(k)));
        out.tokens.push_back((uint16_t)roles.colon_ids.at(0));
        if (mode == 3 && meta.vocab_size == 180) {
            out.tokens.push_back(5);  // '+'
            out.tokens.push_back(6);  // ','
        }
        out.tokens.push_back((uint16_t)other);
        if (!(mode == 1 && k == 1)) {
            const auto& numeric = roles.numeric_value_ids;
            out.tokens.push_back((uint16_t)numeric[(k * 7) % numeric.size()]);
            // The same ID is a header role at t+1 and a numeric value here.
            out.tokens.push_back((uint16_t)roles.option_number_ids.at(std::to_string(k)));
            out.tokens.push_back((uint16_t)numeric[(k * 11 + 3) % numeric.size()]);
        }
        out.tokens.push_back((uint16_t)other);
    }
    out.tokens.push_back((uint16_t)roles.sep_id);
    out.tokens.push_back((uint16_t)roles.decide_id);
    return out;
}

struct PoolResult {
    int ok = 0;
    int nlines = 0;
    std::vector<std::array<int32_t, 3>> info;
    std::vector<float> values;
    std::vector<std::vector<int>> positions;
};

static PoolResult empty_pool(int d, int k) {
    PoolResult result;
    result.info.resize(k);
    result.values.assign((size_t)k * d, 0.0f);
    result.positions.resize(k);
    return result;
}

static constexpr uint64_t kLegacyMask[3] = {
    0xffffffffffffffe0ULL, 0x001fffffffffffffULL, 0x0000000000000000ULL
};

static bool legacy_numeric(int token) {
    return ((kLegacyMask[token >> 6] >> (token & 63)) & 1ULL) != 0ULL;
}

static bool legacy_digit(int token) {
    return token == 7 || token == 18 || token == 29 || token == 40 || token == 51 ||
           token == 62 || token == 73 || token == 84 || token == 95 || token == 106;
}

// Single-thread port of the pinned blob 8b8b3e6 option_pool_kernel.
static PoolResult legacy_pool(const std::vector<uint16_t>& tokens, int K, int d) {
    PoolResult result = empty_pool(d, 8);  // pinned legacy control remains K<=8
    const int T = (int)tokens.size();
    int sep = -1;
    for (int t = 1; t < T; t++) if (tokens[t] == 3) { sep = t; break; }
    int n = 0;
    int ok = sep >= 0 ? 1 : 0;
    std::array<int, 8> starts{}, ends{}, counts{};
    if (sep >= 0) {
        int prev = -1;
        for (int t = 1; t + 2 < sep; t++) {
            if (tokens[t] == 145 && legacy_digit(tokens[t + 1]) && tokens[t + 2] == 117) {
                if (n >= 8) { ok = 0; continue; }
                starts[n] = t + 3;
                if (prev >= 0) ends[prev] = t;
                prev = n;
                n++;
            }
        }
        if (prev >= 0) ends[prev] = sep;
        for (int j = 0; j < n; j++) {
            int count = 0;
            for (int t = starts[j]; t < ends[j]; t++) {
                if (legacy_numeric(tokens[t])) {
                    count++;
                    result.positions[j].push_back(t);
                }
            }
            counts[j] = count;
            if (count == 0) ok = 0;
        }
        if (n != K) ok = 0;
    }
    result.ok = ok;
    result.nlines = n;
    for (int j = 0; j < 8; j++) {
        if (j < n) result.info[j] = {starts[j], ends[j], counts[j]};
        else result.info[j] = {0, 0, 0};
    }
    return result;
}

// Detection/count portion shared by the control comparison. Hidden-state
// pooling is filled by pooled_values using the recorded numeric positions.
static PoolResult generalized_pool(const OptionRoleView& roles,
                                   const std::vector<uint16_t>& tokens, int K, int d,
                                   int capacity) {
    // K is the example's detected-option target; capacity is config.k_max.
    PoolResult result = empty_pool(d, capacity);
    const int T = (int)tokens.size();
    const int sep = option_role_find_sep(roles, tokens.data(), T);
    int n = 0;
    int ok = sep >= 0 ? 1 : 0;
    std::vector<int> starts(capacity), ends(capacity), counts(capacity);
    if (sep >= 0) {
        int prev = -1;
        for (int t = 1; t + 2 < sep; t++) {
            const int number = option_role_header_number(roles, tokens.data(), t, sep);
            if (number > 0) {
                if (number != n + 1) { ok = 0; continue; }
                if (n >= capacity || n >= kOptionPoolMaxK) { ok = 0; continue; }
                starts[n] = t + 3;
                if (prev >= 0) ends[prev] = t;
                prev = n;
                n++;
            }
        }
        if (prev >= 0) ends[prev] = sep;
        for (int j = 0; j < n; j++) {
            int count = 0;
            for (int t = starts[j]; t < ends[j]; t++) {
                bool valid = true;
                if (option_role_numeric_token(roles, tokens[t], &valid)) {
                    count++;
                    result.positions[j].push_back(t);
                }
                if (!valid) ok = 0;
            }
            counts[j] = count;
            if (count == 0) ok = 0;
        }
        if (n != K) ok = 0;
    }
    result.ok = ok;
    result.nlines = n;
    for (int j = 0; j < capacity; j++) {
        if (j < n) result.info[j] = {starts[j], ends[j], counts[j]};
        else result.info[j] = {0, 0, 0};
    }
    return result;
}

static void pooled_values(PoolResult& result, const std::vector<uint16_t>& tokens,
                          const std::vector<float>& lnfinal, int d, bool legacy,
                          const OptionRoleView* roles) {
    for (int j = 0; j < (int)result.info.size(); j++) {
        const int start = result.info[j][0], end = result.info[j][1], count = result.info[j][2];
        for (int i = 0; i < d; i++) {
            float* out = &result.values[j * d + i];
            if (j < result.nlines && count > 0) {
                float acc = 0.0f;
                for (int t = start; t < end; t++) {
                    const bool numeric = legacy ? legacy_numeric(tokens[t])
                                                : option_role_numeric_token(*roles, tokens[t]);
                    if (numeric) acc += lnfinal[(size_t)t * d + i];
                }
                *out = acc / (float)count;
            } else {
                *out = 0.0f;
            }
        }
    }
}

static void compare_pools(const PoolResult& a, const PoolResult& b,
                          const std::string& label) {
    check(a.info.size() == b.info.size() && a.values.size() == b.values.size(),
          label + ": pool shapes match");
    check(a.ok == b.ok && a.nlines == b.nlines, label + ": ok/nlines bit match");
    check(std::memcmp(a.info.data(), b.info.data(),
                      a.info.size() * sizeof(a.info[0])) == 0,
          label + ": pool_info bit match");
    check(a.positions == b.positions, label + ": numeric positions match");
    check(std::memcmp(a.values.data(), b.values.data(),
                      a.values.size() * sizeof(float)) == 0,
          label + ": forward option_pool bit match");
}

static std::vector<float> backward_scatter(const PoolResult& pool,
                                           const std::vector<uint16_t>& tokens,
                                           int K, int d, bool legacy,
                                           const OptionRoleView* roles) {
    const int T = (int)tokens.size();
    std::vector<float> grad((size_t)T * d, 0.0f);
    const int capacity = (int)pool.info.size();
    std::vector<float> dmu(capacity), draw(capacity);
    std::vector<float> w_mu(d), w_tau(d);
    for (int k = 0; k < capacity; k++) {
        dmu[k] = 0.07f * (k + 1);
        draw[k] = -0.03f * (k + 2);
    }
    for (int i = 0; i < d; i++) {
        w_mu[i] = 0.11f * (i + 1);
        w_tau[i] = -0.05f * (i + 2);
    }
    if (!pool.ok) return grad;
    for (int k = 0; k < K && k < capacity; k++) {
        const int start = pool.info[k][0], end = pool.info[k][1], count = pool.info[k][2];
        if (count <= 0) continue;
        for (int i = 0; i < d; i++) {
            const float g = (dmu[k] * w_mu[i] + draw[k] * w_tau[i]) / (float)count;
            for (int t = start; t < end; t++) {
                const bool numeric = legacy ? legacy_numeric(tokens[t])
                                            : option_role_numeric_token(*roles, tokens[t]);
                if (numeric) grad[(size_t)t * d + i] += g;
            }
        }
    }
    return grad;
}

// ---------------------------------------------------------------------------
// O-arm (od-readout): CPU ports of option_pool_kernel's a1_mode branches.
// A1 layout: [CLS] state [SEP] instr [SEP] (optline [SEP])*K [DECIDE].
// Option lines are SEP-delimited spans AFTER the second SEP, position-indexed
// (span j -> option j); every span token is pooled (no numeric-mask gate).
// ---------------------------------------------------------------------------

static std::vector<float> hidden_states(size_t tokens, int d);  // defined below

static PoolResult a1_pool_detect(const OptionRoleView& roles, int decide_id,
                                 const std::vector<uint16_t>& tokens, int K,
                                 int capacity) {
    PoolResult result = empty_pool(1, capacity);
    const int T = (int)tokens.size();
    int n = 0;
    int ok = 1;
    std::vector<int> starts(capacity), ends(capacity), counts(capacity);
    int sep1 = option_role_find_sep(roles, tokens.data(), T);
    int sep2 = -1;
    if (sep1 >= 0) {
        for (int t = sep1 + 1; t < T; t++) {
            if ((int)tokens[t] == roles.sep_id) { sep2 = t; break; }
        }
    }
    if (sep2 < 0 || T < 1 || (int)tokens[T - 1] != decide_id) {
        ok = 0;
    } else {
        int start = sep2 + 1;
        for (int t = sep2 + 1; t < T; t++) {
            if ((int)tokens[t] != roles.sep_id) continue;
            if (n >= capacity || n >= kOptionPoolMaxK) { ok = 0; break; }
            if (t <= start) { ok = 0; break; }  // empty span
            starts[n] = start;
            ends[n] = t;
            counts[n] = t - start;
            n++;
            start = t + 1;
        }
        if (ok && start < T - 1) ok = 0;  // tokens between last SEP and [DECIDE]
        if (ok && n != K) ok = 0;
        if (ok && n < 1) ok = 0;
    }
    result.ok = ok;
    result.nlines = n;
    for (int j = 0; j < capacity; j++) {
        if (j < n) {
            result.info[j] = {starts[j], ends[j], counts[j]};
            for (int t = starts[j]; t < ends[j]; t++) result.positions[j].push_back(t);
        } else {
            result.info[j] = {0, 0, 0};
        }
    }
    return result;
}

// CPU port of the a1_mode forward pooling loop: mean over EVERY span token.
static void a1_pooled_values(PoolResult& result, const std::vector<float>& lnfinal,
                             int d) {
    for (int j = 0; j < (int)result.info.size(); j++) {
        const int start = result.info[j][0], end = result.info[j][1];
        const int count = result.info[j][2];
        for (int i = 0; i < d; i++) {
            float* out = &result.values[j * d + i];
            if (j < result.nlines && count > 0) {
                float acc = 0.0f;
                for (int t = start; t < end; t++) acc += lnfinal[(size_t)t * d + i];
                *out = acc / (float)count;
            } else {
                *out = 0.0f;
            }
        }
    }
}

// CPU port of the a1_mode option_pool_backward_dh_kernel scatter: gradient
// reaches EVERY span token (matching the forward pool), divisor = span length.
static std::vector<float> a1_backward_scatter(const PoolResult& pool, int T, int K,
                                              int d) {
    std::vector<float> grad((size_t)T * d, 0.0f);
    const int capacity = (int)pool.info.size();
    std::vector<float> dmu(capacity), draw(capacity);
    std::vector<float> w_mu(d), w_tau(d);
    for (int k = 0; k < capacity; k++) {
        dmu[k] = 0.07f * (k + 1);
        draw[k] = -0.03f * (k + 2);
    }
    for (int i = 0; i < d; i++) {
        w_mu[i] = 0.11f * (i + 1);
        w_tau[i] = -0.05f * (i + 2);
    }
    if (!pool.ok) return grad;
    for (int k = 0; k < K && k < capacity; k++) {
        const int start = pool.info[k][0], end = pool.info[k][1];
        const int count = pool.info[k][2];
        if (count <= 0) continue;
        for (int i = 0; i < d; i++) {
            const float g = (dmu[k] * w_mu[i] + draw[k] * w_tau[i]) / (float)count;
            for (int t = start; t < end; t++) grad[(size_t)t * d + i] += g;
        }
    }
    return grad;
}

// First `count` token ids that play no role in the span-scoped contract.
static std::vector<int> content_ids(const MetaInfo& meta, int count) {
    std::set<int> excluded = {meta.pad_id, meta.unk_id, meta.cls_id,
                              meta.sep_id, meta.decide_id};
    const auto& roles = meta.option_roles;
    for (int id : roles.numeric_value_ids) excluded.insert(id);
    for (int id : roles.option_keyword_ids) excluded.insert(id);
    for (int id : roles.colon_ids) excluded.insert(id);
    for (const auto& item : roles.option_number_ids) excluded.insert(item.second);
    std::vector<int> ids;
    for (int id = 0; id < meta.vocab_size && (int)ids.size() < count; id++) {
        if (!excluded.count(id)) ids.push_back(id);
    }
    check((int)ids.size() == count, "enough content ids for A1 fixtures");
    return ids;
}

static void test_a1_mode(const fs::path& root) {
    const MetaInfo meta = load_meta((root / "v180").string());
    const OptionRoleImage image(meta.option_roles, meta.vocab_size, meta.k_max,
                                meta.sep_id, meta.decide_id);
    const OptionRoleView& roles = image.view;
    const int cap = meta.k_max;
    check(cap == 8, "v180 fixture k_max is 8");
    const std::vector<int> c = content_ids(meta, 8);
    const int CLS = meta.cls_id >= 0 ? meta.cls_id : c[0];
    const int SEP = meta.sep_id, DEC = meta.decide_id;
    const int d = 3;

    // Well-formed A1 row, K=2: [CLS] s s [SEP] i [SEP] a b [SEP] c [SEP] [DECIDE]
    const std::vector<uint16_t> seq = {
        (uint16_t)CLS, (uint16_t)c[0], (uint16_t)c[1], (uint16_t)SEP,
        (uint16_t)c[2], (uint16_t)SEP,
        (uint16_t)c[3], (uint16_t)c[4], (uint16_t)SEP,
        (uint16_t)c[5], (uint16_t)SEP,
        (uint16_t)DEC,
    };
    const int T = (int)seq.size();
    auto pool = a1_pool_detect(roles, DEC, seq, 2, cap);
    check(pool.ok == 1, "A1 well-formed row activates pooled readout");
    check(pool.nlines == 2, "A1 span count equals K");
    check(pool.info[0][0] == 6 && pool.info[0][1] == 8 && pool.info[0][2] == 2,
          "A1 span 0 is position-indexed [6,8)");
    check(pool.info[1][0] == 9 && pool.info[1][1] == 10 && pool.info[1][2] == 1,
          "A1 span 1 is position-indexed [9,10)");
    check(pool.positions[0] == std::vector<int>({6, 7}) &&
          pool.positions[1] == std::vector<int>({9}),
          "A1 positions cover every span token");

    // Forward pool: mean over ALL span tokens (no numeric gate).
    const std::vector<float> hidden = hidden_states(T, d);
    auto with_values = pool;
    with_values.values.assign((size_t)cap * d, 0.0f);
    a1_pooled_values(with_values, hidden, d);
    for (int i = 0; i < d; i++) {
        const float expect0 = (hidden[6 * d + i] + hidden[7 * d + i]) / 2.0f;
        const float expect1 = hidden[9 * d + i];
        check(std::fabs(with_values.values[0 * d + i] - expect0) < 1e-6f,
              "A1 pool 0 means every span token");
        check(std::fabs(with_values.values[1 * d + i] - expect1) < 1e-6f,
              "A1 pool 1 means every span token");
    }

    // Backward scatter reaches every span token with divisor = span length.
    const std::vector<float> grad = a1_backward_scatter(pool, T, 2, d);
    for (int i = 0; i < d; i++) {
        const float g0 = (0.07f * 1 * (0.11f * (i + 1)) + -0.03f * 2 * (-0.05f * (i + 2))) / 2.0f;
        const float g1 = (0.07f * 2 * (0.11f * (i + 1)) + -0.03f * 3 * (-0.05f * (i + 2))) / 1.0f;
        check(std::fabs(grad[6 * d + i] - g0) < 1e-6f &&
              std::fabs(grad[7 * d + i] - g0) < 1e-6f,
              "A1 backward scatters to every span-0 token");
        check(std::fabs(grad[9 * d + i] - g1) < 1e-6f,
              "A1 backward scatters to every span-1 token");
        check(grad[0 * d + i] == 0.0f && grad[4 * d + i] == 0.0f &&
              grad[11 * d + i] == 0.0f,
              "A1 backward leaves non-span positions untouched");
    }

    // Fail-closed cases (each keeps the incumbent pool_ok=0 fallback).
    auto expect_fallback = [&](const std::vector<uint16_t>& s, int K,
                               const std::string& label) {
        auto p = a1_pool_detect(roles, DEC, s, K, cap);
        check(p.ok == 0, label);
    };
    expect_fallback(seq, 3, "A1 K mismatch falls back");  // K=3 vs 2 spans
    {  // empty span: two consecutive SEPs after sep2
        std::vector<uint16_t> s = seq;
        s.insert(s.begin() + 9, (uint16_t)SEP);
        expect_fallback(s, 2, "A1 empty span falls back");
    }
    {  // missing final [DECIDE]
        std::vector<uint16_t> s = seq;
        s.back() = (uint16_t)c[6];
        expect_fallback(s, 2, "A1 missing [DECIDE] falls back");
    }
    {  // only one SEP (no second SEP)
        std::vector<uint16_t> s = {(uint16_t)CLS, (uint16_t)c[0], (uint16_t)SEP,
                                   (uint16_t)c[1], (uint16_t)DEC};
        expect_fallback(s, 1, "A1 missing second SEP falls back");
    }
    {  // trailing tokens between last SEP and [DECIDE]
        std::vector<uint16_t> s = seq;
        s.insert(s.end() - 1, (uint16_t)c[7]);
        expect_fallback(s, 2, "A1 trailing tokens before [DECIDE] fall back");
    }
    {  // more spans than capacity (k_max=8)
        std::vector<uint16_t> s = {(uint16_t)CLS, (uint16_t)c[0], (uint16_t)SEP,
                                   (uint16_t)c[1], (uint16_t)SEP};
        for (int k = 0; k < 9; k++) {
            s.push_back((uint16_t)c[2]);
            s.push_back((uint16_t)SEP);
        }
        s.push_back((uint16_t)DEC);
        expect_fallback(s, 9, "A1 over-capacity spans fall back");
    }
    {  // canonical pre-SEP header grammar is NOT scanned in A1 mode
        const int kw = roles.option_keyword_ids[0];
        const int colon = roles.colon_ids[0];
        int num = -1;
        for (const auto& item : meta.option_roles.option_number_ids)
            if (item.first == "1") num = item.second;
        check(num >= 0, "role number token available");
        check(!meta.option_roles.numeric_value_ids.empty(), "numeric token available");
        const int numeric = meta.option_roles.numeric_value_ids[0];
        // Canonical row: pre-SEP "option 1 :" header + numeric value span,
        // single SEP, no second SEP -> canonical activates, A1 must not.
        std::vector<uint16_t> canon = {(uint16_t)CLS, (uint16_t)kw, (uint16_t)num,
                                       (uint16_t)colon, (uint16_t)numeric,
                                       (uint16_t)SEP, (uint16_t)DEC};
        auto p = a1_pool_detect(roles, DEC, canon, 1, cap);
        check(p.ok == 0, "A1 mode does not scan pre-SEP canonical headers");
        auto canon_pool = generalized_pool(roles, canon, 1, d, cap);
        check(canon_pool.ok == 1, "canonical mode activates on its own grammar");
    }

    // Mode isolation on the well-formed A1 row: the incumbent canonical scan
    // must NOT activate on A1 layout (documents the measured pool_ok=0 baseline).
    auto canon = generalized_pool(roles, seq, 2, d, cap);
    check(canon.ok == 0, "canonical mode stays pool_ok=0 on A1 layout");

    // Backward scatter with ok=0 returns zero gradients (fallback path).
    auto fallback_pool = a1_pool_detect(roles, DEC, seq, 3, cap);
    const std::vector<float> zero_grad = a1_backward_scatter(fallback_pool, T, 3, d);
    for (float g : zero_grad) check(g == 0.0f, "A1 fallback backward is zero");
}

static std::vector<float> hidden_states(size_t tokens, int d) {
    std::vector<float> values(tokens * d);
    for (size_t i = 0; i < values.size(); i++)
        values[i] = (float)((int)(i % 19) - 9) * 0.125f;
    return values;
}

static void test_v162(const fs::path& root) {
    const MetaInfo meta = load_meta((root / "v162").string());
    const auto& roles = meta.option_roles;
    check(meta.vocab_size == 162 && roles.legacy_pinned, "V162 pinned legacy load");
    check(roles.role_image_sha256 == kLegacyV162RoleImageSha256, "V162 fingerprint");
    check(roles.numeric_value_ids.size() == 112 && roles.numeric_value_ids.front() == 5 &&
          roles.numeric_value_ids.back() == 116, "V162 numeric IDs exactly 5..116");
    check(roles.option_keyword_ids == std::vector<int>{145} &&
          roles.colon_ids == std::vector<int>{117}, "V162 header roles");
    const std::vector<int> expected_numbers = {18, 29, 40, 51, 62, 73, 84, 95};
    for (int k = 1; k <= 8; k++)
        check(roles.option_number_ids.at(std::to_string(k)) == expected_numbers[k - 1],
              "V162 canonical option number " + std::to_string(k));
    for (int id : {7, 18, 29, 40, 51, 62, 73, 84, 95, 106})
        check(contains(roles.numeric_value_ids, id), "V162 old header digit overlap retained");

    const ModelConfig defaults;
    check(defaults.sep_id == -1, "ModelConfig sep_id default is invalid sentinel");
    const ModelConfig cfg = model_config_from_meta(meta);
    check(cfg.option_roles.role_image_sha256 == roles.role_image_sha256 &&
          cfg.sep_id == meta.sep_id && cfg.decide_id == meta.decide_id,
          "MetaInfo -> ModelConfig role wiring");
    OptionRoleImage image(cfg.option_roles, cfg.vocab_size, cfg.k_max, cfg.sep_id, cfg.decide_id);
    check(image.view.mask_words == 3 && image.numeric_value_mask[0] == kLegacyMask[0] &&
          image.numeric_value_mask[1] == kLegacyMask[1] &&
          image.numeric_value_mask[2] == kLegacyMask[2],
          "V162 dynamic mask is bit-identical to legacy words");

    for (int K = 1; K <= 8; K++) {
        const auto seq = make_sequence(meta, K).tokens;
        std::string error;
        check(option_roles_detail::validate_sequence_spans(
                  image.view, seq.data(), (int)seq.size(), K, &error),
              "V162 canonical span accepted K=" + std::to_string(K));
        const auto hidden = hidden_states(seq.size(), 3);
        auto old = legacy_pool(seq, K, 3);
        auto general = generalized_pool(image.view, seq, K, 3, meta.k_max);
        pooled_values(old, seq, hidden, 3, true, nullptr);
        pooled_values(general, seq, hidden, 3, false, &image.view);
        compare_pools(old, general, "V162 K=" + std::to_string(K));
        check(old.ok == 1, "V162 pooled branch active K=" + std::to_string(K));
        const auto old_grad = backward_scatter(old, seq, K, 3, true, nullptr);
        const auto new_grad = backward_scatter(general, seq, K, 3, false, &image.view);
        check(std::memcmp(old_grad.data(), new_grad.data(),
                          old_grad.size() * sizeof(float)) == 0,
              "V162 backward scatter bit match K=" + std::to_string(K));
    }

    // Fallback behavior remains bit-identical for no headers, empty value
    // spans, and detected-count/K mismatch.
    for (int mode : {1, 2}) {
        const auto seq = make_sequence(meta, 2, mode).tokens;
        const auto hidden = hidden_states(seq.size(), 3);
        auto old = legacy_pool(seq, 2, 3);
        auto general = generalized_pool(image.view, seq, 2, 3, meta.k_max);
        pooled_values(old, seq, hidden, 3, true, nullptr);
        pooled_values(general, seq, hidden, 3, false, &image.view);
        compare_pools(old, general, "V162 fallback mode " + std::to_string(mode));
        check(old.ok == 0, "V162 fallback mode remains pool_ok=0");
    }
    {
        const auto seq = make_sequence(meta, 2).tokens;
        const auto hidden = hidden_states(seq.size(), 3);
        auto old = legacy_pool(seq, 3, 3);
        auto general = generalized_pool(image.view, seq, 3, 3, meta.k_max);
        pooled_values(old, seq, hidden, 3, true, nullptr);
        pooled_values(general, seq, hidden, 3, false, &image.view);
        compare_pools(old, general, "V162 count-mismatch fallback");
        check(old.ok == 0 && general.ok == 0, "V162 count mismatch remains fallback");
    }
}

static void test_v180_and_bounds(const fs::path& root) {
    const MetaInfo meta = load_meta((root / "v180").string());
    const auto& roles = meta.option_roles;
    check(meta.vocab_size == 180 && !roles.legacy_pinned, "V180 explicit role load");
    check(roles.role_image_sha256 ==
          "c37cc58c197fb514d0b9d0527e0c4a6afc3d0435327a984a56b36399ebadf03b",
          "V180 generator-compatible fingerprint");
    check(roles.numeric_value_ids.size() == 112, "V180 numeric count 112");
    for (int id = 7; id <= 118; id++)
        check(roles.numeric_value_ids[id - 7] == id, "V180 numeric IDs exactly 7..118");
    check(!contains(roles.numeric_value_ids, 5) && !contains(roles.numeric_value_ids, 6),
          "V180 '+' and ',' are not numeric");
    check(roles.option_keyword_ids == std::vector<int>{153} &&
          roles.colon_ids == std::vector<int>{119}, "V180 option/colon roles");
    const std::vector<int> expected = {20, 31, 42, 53, 64, 75, 86, 97};
    std::set<int> overlap;
    for (int k = 1; k <= 8; k++) {
        const int id = roles.option_number_ids.at(std::to_string(k));
        check(id == expected[k - 1], "V180 option-number ID " + std::to_string(k));
        if (contains(roles.numeric_value_ids, id)) overlap.insert(id);
    }
    check(overlap.size() == 8, "V180 all eight option/numeric overlaps accepted");

    OptionRoleImage image(roles, 180, 8, roles.sep_id, roles.decide_id);
    check(image.view.mask_words == 3, "V180 runtime mask word count");
    for (int id = 0; id < 180; id++) {
        bool valid = false;
        const bool numeric = option_role_numeric_token(image.view, id, &valid);
        check(valid && numeric == contains(roles.numeric_value_ids, id),
              "V180 mask roundtrip ID " + std::to_string(id));
    }
    for (int id : {-1, 180, 181, 1000}) {
        bool valid = true;
        check(!option_role_numeric_token(image.view, id, &valid) && !valid,
              "out-of-range mask access fails closed ID " + std::to_string(id));
    }
    for (int id : {63, 64, 65, 127, 128, 129}) {
        bool valid = false;
        option_role_numeric_token(image.view, id, &valid);
        check(valid, "64-bit mask word edge remains in bounds");
    }

    const auto seq = make_sequence(meta, 3, 3).tokens;
    std::string error;
    check(option_roles_detail::validate_sequence_spans(
              image.view, seq.data(), (int)seq.size(), 3, &error),
          "V180 overlap and '+'/',' span accepted");
    auto pool = generalized_pool(image.view, seq, 3, 3, meta.k_max);
    check(pool.ok == 1 && pool.nlines == 3, "V180 generalized pooled branch active");
    for (int k = 0; k < 3; k++) {
        check(pool.info[k][2] == 3 && pool.positions[k].size() == 3,
              "V180 value count excludes header and '+'/',' IDs");
        for (int t : pool.positions[k])
            check(option_role_header_number(image.view, seq.data(), t,
                                            option_role_find_sep(image.view, seq.data(),
                                                                 (int)seq.size())) == 0,
                  "numeric mask applied only at value positions");
    }
    const auto hidden = hidden_states(seq.size(), 3);
    pooled_values(pool, seq, hidden, 3, false, &image.view);
    const auto grad = backward_scatter(pool, seq, 3, 3, false, &image.view);
    for (int k = 0; k < 3; k++) {
        for (int t = pool.info[k][0]; t < pool.info[k][1]; t++) {
            const bool expected_numeric = contains(pool.positions[k], t);
            for (int i = 0; i < 3; i++) {
                if (!expected_numeric)
                    check(grad[(size_t)t * 3 + i] == 0.0f,
                          "backward scatter excludes nonnumeric/header positions");
            }
        }
    }

    // Malformed header candidates fail closed; ordinary prose and no-header
    // fallback controls remain valid.
    std::vector<uint16_t> truncated = {
        (uint16_t)meta.cls_id, (uint16_t)roles.option_keyword_ids[0],
        (uint16_t)roles.option_number_ids.at("1"), (uint16_t)roles.sep_id,
        (uint16_t)roles.decide_id};
    check(!option_roles_detail::validate_sequence_spans(
              image.view, truncated.data(), (int)truncated.size(), 1, &error),
          "truncated header rejected");
    auto noncanonical = make_sequence(meta, 1).tokens;
    noncanonical[2] = (uint16_t)roles.numeric_value_ids.back();  // numeric but not option 1
    check(!option_roles_detail::validate_sequence_spans(
              image.view, noncanonical.data(), (int)noncanonical.size(), 1, &error),
          "noncanonical option number rejected");
    auto wrong_colon = make_sequence(meta, 1).tokens;
    wrong_colon[3] = (uint16_t)nonnumeric_id(meta);
    check(!option_roles_detail::validate_sequence_spans(
              image.view, wrong_colon.data(), (int)wrong_colon.size(), 1, &error),
          "wrong header colon rejected");
    auto nonsequential = make_sequence(meta, 2).tokens;
    std::swap(nonsequential[2], nonsequential[10]);
    check(!option_roles_detail::validate_sequence_spans(
              image.view, nonsequential.data(), (int)nonsequential.size(), 2, &error),
          "nonsequential canonical numbers rejected");
    const std::vector<uint16_t> prose = {
        (uint16_t)meta.cls_id, (uint16_t)roles.option_keyword_ids[0],
        (uint16_t)nonnumeric_id(meta), (uint16_t)nonnumeric_id(meta),
        (uint16_t)roles.sep_id, (uint16_t)roles.decide_id};
    check(option_roles_detail::validate_sequence_spans(
              image.view, prose.data(), (int)prose.size(), 1, &error),
          "ordinary prose use of option is not a malformed header");

    const MetaInfo reordered = load_meta((root / "v180_reordered").string());
    check(reordered.option_roles.role_image_sha256 == roles.role_image_sha256,
          "fingerprint stable across JSON key order and whitespace");
}

static OptionRoles custom_roles(int vocab_size, int k_max) {
    OptionRoles roles;
    roles.version = 1;
    roles.vocab_size = vocab_size;
    roles.sep_id = 3;
    roles.decide_id = 4;
    roles.option_keyword_ids = {1};
    roles.colon_ids = {2};
    for (int k = 1; k <= k_max; k++) {
        const int id = 10 + k;
        roles.option_number_ids[std::to_string(k)] = id;
        roles.option_number_values[std::to_string(id)] = k;
    }
    std::set<int> numeric = {0, 5, 63, 64, 65, 127, 128, 129, vocab_size - 1};
    for (int id : numeric)
        if (id >= 0 && id < vocab_size) roles.numeric_value_ids.push_back(id);
    roles.role_image_sha256 = option_roles_detail::sha256_hex(
        option_roles_detail::canonical_role_json(roles));
    return roles;
}

static void test_large_vocab_and_checked_arithmetic() {
    const auto roles = custom_roles(65536, 1);
    OptionRoleImage image(roles, 65536, 1, 3, 4);
    check(image.view.mask_words == 1024, "V=65536 dynamic mask has 1024 words");
    bool valid = false;
    check(option_role_numeric_token(image.view, 65535, &valid) && valid,
          "uint16 maximum token ID valid at last mask bit");
    check(!option_role_numeric_token(image.view, 65536, &valid) && !valid,
          "V boundary rejected at V=65536");
    check(!option_role_numeric_token(image.view, 65537, &valid) && !valid,
          "V+1 boundary rejected at V=65536");
    expect_throw([&] { OptionRoleImage bad(roles, 65536, 2, 3, 4); },
                 "option-number/k_max count mismatch rejected");
    expect_throw([] {
        option_roles_detail::checked_array_bytes(
            std::numeric_limits<size_t>::max(), 2, "test overflow");
    }, "allocation multiplication overflow rejected");
    expect_throw([] {
        option_roles_detail::checked_add_size(
            std::numeric_limits<size_t>::max(), 1, "test overflow");
    }, "allocation addition overflow rejected");
}

static std::vector<int> read_permutation(const fs::path& path) {
    std::ifstream input(path);
    std::vector<int> permutation;
    int value;
    while (input >> value) permutation.push_back(value);
    check(permutation.size() == 180, "permutation fixture width");
    return permutation;
}

static void test_permutation(const fs::path& root) {
    const MetaInfo original = load_meta((root / "v180").string());
    const MetaInfo permuted = load_meta((root / "v180_permuted").string());
    check(original.option_roles.role_image_sha256 !=
          permuted.option_roles.role_image_sha256,
          "role fingerprint binds remapped token IDs");
    OptionRoleImage a(original.option_roles, 180, 8,
                      original.sep_id, original.decide_id);
    OptionRoleImage b(permuted.option_roles, 180, 8,
                      permuted.sep_id, permuted.decide_id);
    const auto permutation = read_permutation(root / "permutation.txt");
    auto seq = make_sequence(original, 4, 3).tokens;
    auto remapped = seq;
    for (auto& token : remapped) token = (uint16_t)permutation[token];
    const auto hidden = hidden_states(seq.size(), 3);
    auto pool_a = generalized_pool(a.view, seq, 4, 3, original.k_max);
    auto pool_b = generalized_pool(b.view, remapped, 4, 3, permuted.k_max);
    pooled_values(pool_a, seq, hidden, 3, false, &a.view);
    pooled_values(pool_b, remapped, hidden, 3, false, &b.view);
    compare_pools(pool_a, pool_b, "consistent permuted-vocab correctness");
    check(pool_a.ok == 1 && pool_b.ok == 1, "permuted pooled branches both active");
}

static void test_bad_metadata(const fs::path& root) {
    std::ifstream manifest(root / "bad_manifest.txt");
    std::string name;
    int count = 0;
    while (std::getline(manifest, name)) {
        if (name.empty()) continue;
        count++;
        expect_throw([&] { (void)load_meta((root / "bad" / name).string()); },
                     "malformed metadata fixture " + name);
    }
    check(count >= 12, "malformed metadata fixture panel executed");
}

static void test_k16(const fs::path& root) {
    const MetaInfo meta = load_meta((root / "v180_k16").string());
    check(meta.k_max == 16, "K16 root k_max");
    check(meta.option_roles.option_number_ids.size() == 16, "K16 option-number table");
    OptionRoleImage image(meta.option_roles, 180, 16, meta.sep_id, meta.decide_id);
    check(image.view.option_number_count == 16, "K16 device-view option count");
    const int d = 3;
    Sequence seq = make_sequence(meta, 16);
    PoolResult pool = generalized_pool(image.view, seq.tokens, 16, d, meta.k_max);
    check(pool.ok == 1 && pool.nlines == 16 && pool.info.size() == 16,
          "K16 generalized pooled branch active");
    pooled_values(pool, seq.tokens, hidden_states(seq.tokens.size(), d), d, false, &image.view);
    check(pool.values.size() == (size_t)16 * d, "K16 pooled value width");
    for (int k = 0; k < 16; k++)
        check(pool.info[k][2] == 3, "K16 value-span numeric count " + std::to_string(k));
    std::string error;
    check(option_roles_detail::validate_sequence_spans(
              image.view, seq.tokens.data(), (int)seq.tokens.size(), 16, &error),
          "K16 sequential spans accepted: " + error);
    Sequence bad = seq;
    std::swap(bad.tokens[2], bad.tokens[10]);  // option 2 before option 1
    check(!option_roles_detail::validate_sequence_spans(
              image.view, bad.tokens.data(), (int)bad.tokens.size(), 16, &error),
          "K16 nonsequential header rejected");
    const MetaInfo meta17 = load_meta((root / "v180_k17").string());
    check(meta17.k_max == 17 && meta17.option_roles.option_number_ids.size() == 17,
          "K17 metadata remains valid for the runtime bound test");
    OptionRoleImage image17(meta17.option_roles, 180, 17, meta17.sep_id, meta17.decide_id);
    Sequence seq17 = make_sequence(meta17, 17);
    PoolResult pool17 = generalized_pool(image17.view, seq17.tokens, 17, d, meta17.k_max);
    check(pool17.ok == 0 && pool17.nlines == kOptionPoolMaxK,
          "K17 kernel capacity rejects excess spans");
    check(pool17.info.size() == 17 && pool17.values.size() == (size_t)17 * d,
          "K17 fallback shapes remain bounded by metadata K");
    const auto grad17 = backward_scatter(pool17, seq17.tokens, 17, d, false, &image17.view);
    check(std::all_of(grad17.begin(), grad17.end(), [](float value) { return value == 0.0f; }),
          "K17 pooled-scatter backward remains zero after capacity rejection");
}

static void test_checkpoints(const fs::path& root) {
    const MetaInfo v180 = load_meta((root / "v180").string());
    const MetaInfo v162 = load_meta((root / "v162").string());
    const std::vector<float> params = {1.0f, -2.5f, 3.25f, 8.0f};
    const auto ctx180 = checkpoint_context_from_meta(v180, params.size());
    const auto encoded = option_roles_detail::encode_checkpoint(
        ctx180, params.data(), params.size() * sizeof(float));
    const auto encoded_again = option_roles_detail::encode_checkpoint(
        ctx180, params.data(), params.size() * sizeof(float));
    check(encoded == encoded_again, "checkpoint encoding/identity stability");
    const auto payload = option_roles_detail::decode_checkpoint(encoded, ctx180);
    check(!payload.legacy_raw && !payload.legacy_role_only &&
          payload.size == params.size() * sizeof(float) &&
          std::memcmp(payload.data, params.data(), payload.size) == 0,
          "checkpoint roundtrip payload");
    expect_throw([&] {
        option_roles_detail::decode_checkpoint(
            encoded, checkpoint_context_from_meta(v162, params.size(), true));
    }, "checkpoint role/vocab identity mismatch rejected");
    auto cross_vocab = ctx180;
    cross_vocab.vocab_sha256[0] = cross_vocab.vocab_sha256[0] == '0' ? '1' : '0';
    expect_throw([&] {
        option_roles_detail::decode_checkpoint(encoded, cross_vocab);
    }, "same-role cross-vocab checkpoint rejected");
    auto tampered = encoded;
    tampered[12] ^= 1;
    expect_throw([&] {
        option_roles_detail::decode_checkpoint(tampered, ctx180);
    }, "tampered checkpoint identity rejected");
    auto truncated = encoded;
    truncated.pop_back();
    expect_throw([&] {
        option_roles_detail::decode_checkpoint(truncated, ctx180);
    }, "truncated checkpoint rejected");

    std::vector<uint8_t> raw(params.size() * sizeof(float));
    std::memcpy(raw.data(), params.data(), raw.size());
    expect_throw([&] {
        option_roles_detail::decode_checkpoint(raw, ctx180);
    }, "raw non-pinned checkpoint rejected");
    const auto legacy = option_roles_detail::decode_checkpoint(
        raw, checkpoint_context_from_meta(v162, params.size(), true));
    check(legacy.legacy_raw && legacy.size == raw.size(),
          "raw checkpoint allowed only by exact pinned V162 identity");
    expect_throw([&] {
        option_roles_detail::decode_checkpoint(
            raw, checkpoint_context_from_meta(v162, params.size(), false));
    }, "raw V162 checkpoint rejected without explicit pinned allowance");

    auto overflow = ctx180;
    overflow.num_params = std::numeric_limits<uint64_t>::max();
    expect_throw([&] {
        option_roles_detail::encode_checkpoint(
            overflow, params.data(), params.size() * sizeof(float));
    }, "checkpoint parameter-count overflow rejected");

    ModelConfig cfg = model_config_from_meta(v180);
    cfg.option_roles.role_image_sha256.assign(64, '0');
    expect_throw([&] { OptionRoleImage bad(cfg.option_roles, cfg.vocab_size,
                                          cfg.k_max, cfg.sep_id, cfg.decide_id); },
                 "init fingerprint mismatch rejected");
}

int main(int argc, char** argv) {
    try {
        check(argc == 2, "usage: gem4_readout_cpu_test FIXTURE_ROOT");
        const fs::path root = argv[1];
        check(option_roles_detail::sha256_hex(std::string("abc")) ==
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
              "SHA-256 known answer");
        test_v162(root);
        test_v180_and_bounds(root);
        test_k16(root);
        test_a1_mode(root);
        test_large_vocab_and_checked_arithmetic();
        test_permutation(root);
        test_bad_metadata(root);
        test_checkpoints(root);
        std::cout << "GEM4_CPU_TEST_OK checks=" << checks << "\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
