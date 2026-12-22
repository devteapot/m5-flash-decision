// role_row_fallback_cpu_test.cpp — hermetic CPU no-UB gate for the infer-only
// role-row runtime fallback (od-review-2 verdict 2026-12-22, design ruling
// conditions 3/4/5/6). Build via evals/od-perf/test_role_row_fallback.py
// (ASan/UBSan) or evals/od-perf/odperf_role_row_cpu_gate.py (pre-GPU gate on
// the recovery private dir). No CUDA compiler/device is used.
//
// What this harness exercises:
//   1. The PRODUCTION host span-guard decision
//      (option_roles_detail::span_guard_row_allowed, shared with
//      CudaModel::validate_inputs in src/model.cu — not a re-implementation)
//      plus a line-by-line mirror of the remaining validate_inputs checks,
//      proving the opt-in bypass is span-guard-only (lens/ks/token/role-image
//      checks still fire) and split-allowlist-scoped.
//   2. A single-thread port of the exact device detect+fallback path on the
//      row's actual padded token sequence: option_pool_kernel thread-0 scan +
//      pooling loop, and head_forward_kernel's [DECIDE] scan + incumbent
//      fallback readout (pool_ok=0 branch) + masked softmax — under
//      ASan/UBSan, proving no UB and pool_ok=0 before any GPU submit.
//   3. The eval_probs MODE-AWARE per-row pool_ok enforcement predicate
//      (od-role-a1; live in both directions and both modes): canonical
//      a1_mode=0 passes on pool_ok=0 rows and fires on a pooled row;
//      a1_mode=1 allows the complete-A1-grammar pooled readout (pool_ok=1)
//      and never exits on pool_ok=0 (the designed fail-closed [DECIDE]
//      fallback, proven well-defined).
//   4. The A1 grammar port (option_pool_kernel a1_mode branch) on the
//      actual rows plus a programmatic suite covering the complete grammar
//      and every A1 fail class (missing second SEP / final [DECIDE], empty
//      span, too many spans, trailing tokens, K mismatch, no spans), with
//      bit-exact pooled-value recomputation.
//   5. Flag-OFF vs flag-ON bit-identity on the same control rows (default-off
//      proof at the detect+fallback-path level, canonical AND A1 ports; the
//      device kernels themselves are flag-independent — the opt-in only
//      gates host-side exits).
//
// Output is aggregate-only: no token values, no row IDs, no prose, no token
// positions. Modes:
//   role_row_fallback_cpu_test synthetic <fixtures_dir>
//   role_row_fallback_cpu_test gate <rga_dir> <rga_split> <rgb_dir> <rgb_split>
//                                   <overt_dir> <overt_split> <control_count>

#include "src/model.h"

#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

static int checks = 0;

static void check(bool condition, const std::string& message) {
    checks++;
    if (!condition) throw std::runtime_error("CHECK FAILED: " + message);
}

// ---------------------------------------------------------------------------
// Mirror of CudaModel::validate_inputs (src/model.cu) for B=1: identical
// check order, returns the fail class instead of exit(1) so tests can assert
// each guard. The span-guard decision itself is the SHARED production
// function option_roles_detail::span_guard_row_allowed (option_roles.h).
// ---------------------------------------------------------------------------

enum FailClass {
    FAIL_NONE = 0,
    FAIL_ALLOWLIST,   // opt-in with a non-allowlisted split
    FAIL_LENS,        // lens[b] out of [1, T]
    FAIL_KS,          // ks[b] out of [1, k_max]
    FAIL_TOKEN,       // token id >= vocab_size
    FAIL_ROLE_IMAGE,  // missing initialized role image
    FAIL_SPAN_GUARD,  // validate_sequence_spans malformed-header reject
};

struct ValidateOutcome {
    int fail = FAIL_NONE;
    bool bypassed = false;
};

static ValidateOutcome ported_validate_inputs(const OptionRoleView* view,
                                               const uint16_t* tokens, int len,
                                               int K, int T, int V, int k_max,
                                               bool opt_in,
                                               const std::string& split) {
    ValidateOutcome out;
    if (opt_in && !role_row_fallback_split_allowed(split)) {
        out.fail = FAIL_ALLOWLIST;
        return out;
    }
    if (len < 1 || len > T) { out.fail = FAIL_LENS; return out; }
    if (K < 1 || K > k_max) { out.fail = FAIL_KS; return out; }
    for (int i = 0; i < T; i++) {
        if ((int)tokens[i] >= V) { out.fail = FAIL_TOKEN; return out; }
    }
    if (!view) { out.fail = FAIL_ROLE_IMAGE; return out; }
    std::string error;
    bool bypassed = false;
    if (!option_roles_detail::span_guard_row_allowed(*view, tokens, len, K,
                                                     opt_in, &error, &bypassed)) {
        out.fail = FAIL_SPAN_GUARD;
        return out;
    }
    out.bypassed = bypassed;
    return out;
}

// ---------------------------------------------------------------------------
// Single-thread port of option_pool_kernel (src/model.cu) for B=1, b=0:
// thread-0 detect scan + the per-element pooling loop with identical bounds
// and fixed accumulation order. lnfinal is [T * d] (synthetic deterministic
// hidden states; index safety is what the no-UB gate proves).
// ---------------------------------------------------------------------------

struct PoolDetect {
    int ok = 0;
    int nlines = 0;
    std::vector<std::array<int32_t, 3>> info;  // [k_max] {start, end, count}
    std::vector<float> values;                 // [k_max * d]
};

static PoolDetect ported_option_pool_kernel(const OptionRoleView& roles,
                                            const uint16_t* tokens, int len,
                                            int T, int K, int k_max,
                                            const float* lnfinal, int d) {
    // b = 0, so the kernel's tokens[b * T + t] and lnfinal[(b * T + t) * d + i]
    // reduce to tokens[t] and lnfinal[t * d + i]; T stays in the signature to
    // mirror the kernel shape (validate_inputs guarantees len <= T).
    (void)T;
    PoolDetect result;
    result.info.resize((size_t)k_max);
    result.values.assign((size_t)k_max * (size_t)d, 0.0f);
    const uint16_t* tok = tokens;  // b = 0
    const int cap = std::max(k_max, kOptionPoolMaxK);
    std::vector<int> s_start((size_t)cap, 0), s_end((size_t)cap, 0),
        s_count((size_t)cap, 0);
    const int sep = option_role_find_sep(roles, tok, len);
    int n = 0;
    int ok = (sep >= 0) ? 1 : 0;
    if (sep >= 0) {
        int prev = -1;
        for (int t = 1; t + 2 < sep; t++) {
            const int number = option_role_header_number(roles, tok, t, sep);
            if (number > 0) {
                if (number != n + 1) { ok = 0; continue; }
                if (n >= k_max || n >= kOptionPoolMaxK) { ok = 0; continue; }
                s_start[(size_t)n] = t + 3;
                if (prev >= 0) s_end[(size_t)prev] = t;
                prev = n;
                n++;
            }
        }
        if (prev >= 0) s_end[(size_t)prev] = sep;
        for (int j = 0; j < n; j++) {
            int c = 0;
            for (int t = s_start[(size_t)j]; t < s_end[(size_t)j]; t++) {
                bool valid = true;
                if (option_role_numeric_token(roles, (int)tok[t], &valid)) c++;
                if (!valid) ok = 0;
            }
            s_count[(size_t)j] = c;
            if (c == 0) ok = 0;
        }
        if (n != K) ok = 0;
    }
    result.ok = ok;
    result.nlines = n;
    for (int j = 0; j < k_max; j++) {
        if (j < n) {
            result.info[(size_t)j] = {s_start[(size_t)j], s_end[(size_t)j],
                                      s_count[(size_t)j]};
        } else {
            result.info[(size_t)j] = {0, 0, 0};
        }
    }
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < k_max; j++) {
            float* out = &result.values[(size_t)j * (size_t)d + (size_t)i];
            if (j < n && s_count[(size_t)j] > 0) {
                float acc = 0.0f;
                for (int t = s_start[(size_t)j]; t < s_end[(size_t)j]; t++) {
                    if (option_role_numeric_token(roles, (int)tok[t]))
                        acc += lnfinal[(size_t)t * (size_t)d + (size_t)i];
                }
                *out = acc / (float)s_count[(size_t)j];
            } else {
                *out = 0.0f;
            }
        }
    }
    return result;
}

// ---------------------------------------------------------------------------
// Single-thread port of head_forward_kernel (src/model.cu) for B=1, b=0,
// pool_ok=0: thread-0 [DECIDE] scan + h gather + the incumbent
// [DECIDE] -> W_head fallback logits + the thread-0 masked softmax block.
// ---------------------------------------------------------------------------

struct FallbackReadout {
    int decide_pos = -1;
    int found = 0;
    std::vector<float> logits;  // [k_max]
    std::vector<float> probs;   // [k_max]
};

static FallbackReadout ported_head_forward_fallback(const uint16_t* tokens,
                                                    int len, int decide_id,
                                                    const float* lnfinal, int d,
                                                    const float* W_head,
                                                    int k_max, int K) {
    FallbackReadout result;
    result.logits.assign((size_t)k_max, 0.0f);
    result.probs.assign((size_t)k_max, 0.0f);
    int p = -1;
    for (int t = 0; t < len; t++) {
        if ((int)tokens[t] == decide_id) { p = t; break; }
    }
    int f = 1;
    if (p < 0) { p = len - 1; f = 0; }
    result.decide_pos = p;
    result.found = f;
    std::vector<float> h((size_t)d);
    for (int i = 0; i < d; i++) h[(size_t)i] = lnfinal[(size_t)p * (size_t)d + (size_t)i];
    // pool_ok == 0 branch: incumbent [DECIDE] -> W_head readout.
    for (int k = 0; k < k_max; k++) {
        float acc = 0.0f;
        for (int i = 0; i < d; i++)
            acc += h[(size_t)i] * W_head[(size_t)i * (size_t)k_max + (size_t)k];
        result.logits[(size_t)k] = acc;
    }
    // Thread-0 masked softmax (train_mode=0): probs over the first K only.
    float maxv = -INFINITY;
    for (int k = 0; k < K; k++) maxv = fmaxf(maxv, result.logits[(size_t)k]);
    float sum = 0.0f;
    for (int k = 0; k < K; k++) sum += expf(result.logits[(size_t)k] - maxv);
    const float log_sum = logf(sum);
    for (int k = 0; k < k_max; k++) {
        float p_k = 0.0f;
        if (k < K) {
            const float logp = (result.logits[(size_t)k] - maxv) - log_sum;
            p_k = expf(logp);
        }
        result.probs[(size_t)k] = p_k;
    }
    return result;
}

// Mirror of the eval_probs MODE-AWARE per-row pool_ok enforcement
// (src/model.cu, od-role-a1): under the opt-in, canonical a1_mode=0
// hard-requires pool_ok=0 for every row (a bypassed row that the canonical
// device grammar nevertheless pools has an ill-defined readout and exits);
// a1_mode=1 allows the complete-A1-grammar pooled readout (pool_ok=1) and
// keeps the designed fail-closed per-row [DECIDE] fallback (pool_ok=0), so
// the enforcement never fires. Returns true when the run would hard-exit(1).
static bool pool_ok_enforcement_fires(const int32_t* h_pool_ok, int B,
                                      int a1_mode) {
    if (a1_mode) return false;
    for (int b = 0; b < B; b++) if (h_pool_ok[b] != 0) return true;
    return false;
}

// ---------------------------------------------------------------------------
// Single-thread port of option_pool_kernel's a1_mode branch (src/model.cu)
// for B=1, b=0: thread-0 A1 detect scan (second SEP, final [DECIDE],
// SEP-delimited non-empty post-SEP spans, span count == K, no trailing
// tokens before [DECIDE]) + the per-element pooling loop, which under
// a1_mode pools EVERY span token (the numeric-mask gate is a
// canonical-grammar concept). Identical bounds and fixed accumulation
// order; lnfinal is [T * d].
// ---------------------------------------------------------------------------

static PoolDetect ported_option_pool_kernel_a1(const OptionRoleView& roles,
                                               const uint16_t* tokens, int len,
                                               int T, int K, int k_max,
                                               int decide_id,
                                               const float* lnfinal, int d) {
    (void)T;
    PoolDetect result;
    result.info.resize((size_t)k_max);
    result.values.assign((size_t)k_max * (size_t)d, 0.0f);
    const uint16_t* tok = tokens;  // b = 0
    const int cap = std::max(k_max, kOptionPoolMaxK);
    std::vector<int> s_start((size_t)cap, 0), s_end((size_t)cap, 0),
        s_count((size_t)cap, 0);
    int n = 0;
    int ok = 1;
    const int sep1 = option_role_find_sep(roles, tok, len);
    int sep2 = -1;
    if (sep1 >= 0) {
        for (int t = sep1 + 1; t < len; t++) {
            if ((int)tok[t] == roles.sep_id) { sep2 = t; break; }
        }
    }
    if (sep2 < 0 || len < 1 || (int)tok[len - 1] != decide_id) {
        ok = 0;
    } else {
        int start = sep2 + 1;
        for (int t = sep2 + 1; t < len; t++) {
            if ((int)tok[t] != roles.sep_id) continue;
            if (n >= k_max || n >= kOptionPoolMaxK) { ok = 0; break; }
            if (t <= start) { ok = 0; break; }  // empty span
            s_start[(size_t)n] = start;
            s_end[(size_t)n] = t;
            s_count[(size_t)n] = t - start;  // A1 mode pools every span token
            n++;
            start = t + 1;
        }
        if (ok && start < len - 1) ok = 0;  // tokens between last SEP and [DECIDE]
        if (ok && n != K) ok = 0;
        if (ok && n < 1) ok = 0;
    }
    result.ok = ok;
    result.nlines = n;
    for (int j = 0; j < k_max; j++) {
        if (j < n) {
            result.info[(size_t)j] = {s_start[(size_t)j], s_end[(size_t)j],
                                      s_count[(size_t)j]};
        } else {
            result.info[(size_t)j] = {0, 0, 0};
        }
    }
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < k_max; j++) {
            float* out = &result.values[(size_t)j * (size_t)d + (size_t)i];
            if (j < n && s_count[(size_t)j] > 0) {
                float acc = 0.0f;
                for (int t = s_start[(size_t)j]; t < s_end[(size_t)j]; t++) {
                    // A1 mode pools every span token (no numeric-mask gate).
                    acc += lnfinal[(size_t)t * (size_t)d + (size_t)i];
                }
                *out = acc / (float)s_count[(size_t)j];
            } else {
                *out = 0.0f;
            }
        }
    }
    return result;
}

// ---------------------------------------------------------------------------
// Deterministic synthetic hidden states / head weights (index safety is
// independent of values; fixed order keeps runs reproducible).
// ---------------------------------------------------------------------------

static std::vector<float> synthetic_lnfinal(int T, int d) {
    std::vector<float> values((size_t)T * (size_t)d);
    for (size_t i = 0; i < values.size(); i++)
        values[i] = (float)((int)(i % 19) - 9) * 0.125f;
    return values;
}

static std::vector<float> synthetic_w_head(int d, int k_max) {
    std::vector<float> values((size_t)d * (size_t)k_max);
    for (size_t i = 0; i < values.size(); i++)
        values[i] = (float)((int)((i * 7 + 3) % 11) - 5) * 0.05f;
    return values;
}

// ---------------------------------------------------------------------------
// Check suites
// ---------------------------------------------------------------------------

struct RowHooks {
    MetaInfo meta;
    OptionRoleImage image;
    Dataset data;
    int T = 0;
    int d = 16;
    std::vector<float> lnfinal;
    std::vector<float> w_head;

    RowHooks(const std::string& dir, const std::string& split)
        : meta(load_meta(dir)),
          image(meta.option_roles, meta.vocab_size, meta.k_max, meta.sep_id,
                meta.decide_id),
          data() {
        data.load(dir, split, meta.k_max);
        validate_dataset_meta_seq_len(data, meta);
        T = data.max_seq_len;
        lnfinal = synthetic_lnfinal(T, d);
        w_head = synthetic_w_head(d, meta.k_max);
    }
};

static void check_allowlist_predicate() {
    check(role_row_fallback_split_allowed("odrec_rg_a"), "allowlist odrec_rg_a");
    check(role_row_fallback_split_allowed("odrec_rg_b"), "allowlist odrec_rg_b");
    for (const char* bad : {"odrec", "val", "train", "", "odrec_rg_c",
                            "ODREC_RG_A", "odrec_rg_a ", " odrec_rg_a"}) {
        check(!role_row_fallback_split_allowed(bad),
              std::string("allowlist rejects '") + bad + "'");
    }
}

// Full per-row suite for one role-row split (malformed-header row):
// host guard off rejects; opt-in on allowlisted split bypasses ONLY the span
// guard; every other validate_inputs check still fires under the opt-in;
// device detect port gives pool_ok=0; fallback readout is sane; enforcement
// passes. Returns the detect result for cross-checks.
static PoolDetect check_role_row(const RowHooks& h, const std::string& split,
                                 const std::string& label) {
    const int V = h.meta.vocab_size, k_max = h.meta.k_max;
    const uint16_t* tokens = h.data.seq_tokens(0);
    const int len = h.data.seq_len(0);
    const int K = h.data.seq_k(0);
    check(h.data.num_examples == 1, label + ": one-row split");

    // Host guard OFF (incumbent): the malformed row must still be rejected —
    // the guard is not weakened globally.
    ValidateOutcome off = ported_validate_inputs(&h.image.view, tokens, len, K,
                                                 h.T, V, k_max, false, split);
    check(off.fail == FAIL_SPAN_GUARD && !off.bypassed,
          label + ": host guard off rejects the malformed row");

    // Opt-in ON + allowlisted split: only the span-guard exit is bypassed.
    ValidateOutcome on = ported_validate_inputs(&h.image.view, tokens, len, K,
                                                h.T, V, k_max, true, split);
    check(on.fail == FAIL_NONE && on.bypassed,
          label + ": opt-in bypasses only the span guard");

    // Opt-in ON + any other split: hard allowlist reject.
    for (const char* bad : {"odrec", "val", "train"}) {
        ValidateOutcome bad_split = ported_validate_inputs(
            &h.image.view, tokens, len, K, h.T, V, k_max, true, bad);
        check(bad_split.fail == FAIL_ALLOWLIST,
              label + ": opt-in + non-allowlisted split exits");
    }

    // Narrow-bypass proof: every OTHER validate_inputs check still fires
    // under the opt-in on mutated copies of the row.
    {
        ValidateOutcome r = ported_validate_inputs(&h.image.view, tokens, 0, K,
                                                   h.T, V, k_max, true, split);
        check(r.fail == FAIL_LENS, label + ": lens=0 still rejected under opt-in");
        r = ported_validate_inputs(&h.image.view, tokens, h.T + 1, K, h.T, V,
                                   k_max, true, split);
        check(r.fail == FAIL_LENS, label + ": lens>T still rejected under opt-in");
        r = ported_validate_inputs(&h.image.view, tokens, len, 0, h.T, V, k_max,
                                   true, split);
        check(r.fail == FAIL_KS, label + ": K=0 still rejected under opt-in");
        r = ported_validate_inputs(&h.image.view, tokens, len, k_max + 1, h.T,
                                   V, k_max, true, split);
        check(r.fail == FAIL_KS, label + ": K>k_max still rejected under opt-in");
        std::vector<uint16_t> mutated(tokens, tokens + h.T);
        check(V <= 65535, label + ": vocab fits uint16 for mutation test");
        mutated[0] = (uint16_t)V;
        r = ported_validate_inputs(&h.image.view, mutated.data(), len, K, h.T,
                                   V, k_max, true, split);
        check(r.fail == FAIL_TOKEN,
              label + ": token>=vocab still rejected under opt-in");
        r = ported_validate_inputs(nullptr, tokens, len, K, h.T, V, k_max,
                                   true, split);
        check(r.fail == FAIL_ROLE_IMAGE,
              label + ": missing role image still rejected under opt-in");
    }

    // Device detect port on the actual padded sequence (T wide, PAD beyond
    // len — exactly what option_pool_kernel sees).
    PoolDetect det = ported_option_pool_kernel(h.image.view, tokens, len, h.T,
                                               K, k_max, h.lnfinal.data(),
                                               h.d);
    check(det.ok == 0, label + ": device detect port pool_ok=0");
    check(det.nlines == 0, label + ": device detect port headers_found=0");

    // Fallback readout port (the live path for pool_ok=0 rows).
    FallbackReadout fb = ported_head_forward_fallback(
        tokens, len, h.meta.decide_id, h.lnfinal.data(), h.d,
        h.w_head.data(), k_max, K);
    check(fb.found == 1, label + ": [DECIDE] found in the row");
    check(fb.decide_pos >= 0 && fb.decide_pos < len,
          label + ": decide position in range");
    double prob_sum = 0.0;
    for (int k = 0; k < K; k++) prob_sum += fb.probs[(size_t)k];
    check(std::fabs(prob_sum - 1.0) < 1e-5, label + ": fallback probs sum to 1");
    for (int k = K; k < k_max; k++)
        check(fb.probs[(size_t)k] == 0.0f,
              label + ": fallback probs zero beyond K");

    // Hard per-row pool_ok=0 enforcement (canonical a1_mode=0): passes on
    // this row.
    int32_t row_pool_ok = det.ok;
    check(!pool_ok_enforcement_fires(&row_pool_ok, 1, 0),
          label + ": canonical enforcement passes on pool_ok=0 row");

    // --- A1 mode (od-role-a1 mode-aware fix) ---
    // A1 detect port on the same actual row: under a1_pool=1 the complete
    // post-SEP A1 grammar decides the readout, independent of the bypassed
    // pre-SEP header.
    PoolDetect a1 = ported_option_pool_kernel_a1(h.image.view, tokens, len,
                                                 h.T, K, k_max,
                                                 h.meta.decide_id,
                                                 h.lnfinal.data(), h.d);
    int32_t a1_pool_ok = a1.ok;
    // Mode-aware enforcement mirror on this row's pool states: canonical
    // a1_mode=0 fires iff pool_ok!=0 (pool_ok=0-only preserved);
    // a1_mode=1 never fires — pool_ok=1 (complete A1 grammar) takes the
    // pooled readout and pool_ok=0 keeps the fail-closed [DECIDE] fallback.
    check(pool_ok_enforcement_fires(&row_pool_ok, 1, 0) == (det.ok != 0),
          label + ": canonical enforcement fires iff pool_ok!=0");
    check(!pool_ok_enforcement_fires(&a1_pool_ok, 1, 1),
          label + ": a1_mode=1 enforcement allows the A1 pool state");
    if (a1.ok == 0) {
        // Explicit safe-behavior proof for a1_mode=1 pool_ok=0: the run does
        // NOT exit; the readout is the designed fail-closed [DECIDE]
        // fallback, which must be well-defined (same incumbent fallback port
        // as the canonical pool_ok=0 path).
        FallbackReadout fb_a1 = ported_head_forward_fallback(
            tokens, len, h.meta.decide_id, h.lnfinal.data(), h.d,
            h.w_head.data(), k_max, K);
        check(fb_a1.decide_pos >= 0 && fb_a1.decide_pos < len,
              label + ": a1_mode=1 pool_ok=0 fallback decide position in range");
        double a1_sum = 0.0;
        for (int k = 0; k < K; k++) a1_sum += fb_a1.probs[(size_t)k];
        check(std::fabs(a1_sum - 1.0) < 1e-5,
              label + ": a1_mode=1 pool_ok=0 fallback probs sum to 1");
        for (int k = K; k < k_max; k++)
            check(fb_a1.probs[(size_t)k] == 0.0f,
                  label + ": a1_mode=1 pool_ok=0 fallback probs zero beyond K");
    }

    std::printf("row %s: host_guard_off=reject host_guard_on=bypass pool_ok=%d "
                "headers_found=%d decide_found=%d enforcement=pass\n",
                split.c_str(), det.ok, det.nlines, fb.found);
    std::printf("row_a1 %s: a1_pool_ok=%d a1_spans=%d a1_enforcement=%s "
                "canon_enforcement=%s\n",
                split.c_str(), a1.ok, a1.nlines,
                pool_ok_enforcement_fires(&a1_pool_ok, 1, 1) ? "fires" : "allow",
                pool_ok_enforcement_fires(&row_pool_ok, 1, 0) ? "fires" : "pass");
    return det;
}

// Off-vs-on identity on one well-formed control row. Condition 2 makes
// flag-ON impossible on the row's own (non-allowlisted) split — that hard
// exit is itself asserted — so the row-level identity is proven with an
// allowlisted split name: a well-formed row must see no bypass, and the
// detect+fallback ports take no flag parameter at all (the production
// kernels never read config.role_row_fallback; the opt-in only gates
// host-side exits), so their outputs must be bit-identical off vs on.
static void check_control_row_off_on_identity(const RowHooks& h, int idx,
                                              const std::string& split,
                                              const std::string& allowlisted_split,
                                              const std::string& label) {
    const int V = h.meta.vocab_size, k_max = h.meta.k_max;
    const uint16_t* tokens = h.data.seq_tokens(idx);
    const int len = h.data.seq_len(idx);
    const int K = h.data.seq_k(idx);

    ValidateOutcome off = ported_validate_inputs(&h.image.view, tokens, len, K,
                                                 h.T, V, k_max, false, split);
    check(off.fail == FAIL_NONE && !off.bypassed,
          label + ": control row passes the host guard with the flag off");

    ValidateOutcome on_own = ported_validate_inputs(&h.image.view, tokens, len,
                                                    K, h.T, V, k_max, true,
                                                    split);
    if (!role_row_fallback_split_allowed(split)) {
        check(on_own.fail == FAIL_ALLOWLIST,
              label + ": flag on the row's own non-allowlisted split exits");
    }

    ValidateOutcome on = ported_validate_inputs(&h.image.view, tokens, len, K,
                                                h.T, V, k_max, true,
                                                allowlisted_split);
    check(on.fail == FAIL_NONE && !on.bypassed,
          label + ": opt-in is a no-op for well-formed rows");

    PoolDetect det_off = ported_option_pool_kernel(h.image.view, tokens, len,
                                                   h.T, K, k_max,
                                                   h.lnfinal.data(), h.d);
    PoolDetect det_on = ported_option_pool_kernel(h.image.view, tokens, len,
                                                  h.T, K, k_max,
                                                  h.lnfinal.data(), h.d);
    FallbackReadout fb_off = ported_head_forward_fallback(
        tokens, len, h.meta.decide_id, h.lnfinal.data(), h.d, h.w_head.data(),
        k_max, K);
    FallbackReadout fb_on = ported_head_forward_fallback(
        tokens, len, h.meta.decide_id, h.lnfinal.data(), h.d, h.w_head.data(),
        k_max, K);
    check(det_off.ok == det_on.ok && det_off.nlines == det_on.nlines &&
              std::memcmp(det_off.info.data(), det_on.info.data(),
                          det_off.info.size() * sizeof(det_off.info[0])) == 0 &&
              std::memcmp(det_off.values.data(), det_on.values.data(),
                          det_off.values.size() * sizeof(float)) == 0,
          label + ": detect port bit-identical off vs on");
    check(fb_off.decide_pos == fb_on.decide_pos &&
              fb_off.found == fb_on.found &&
              std::memcmp(fb_off.logits.data(), fb_on.logits.data(),
                          fb_off.logits.size() * sizeof(float)) == 0 &&
              std::memcmp(fb_off.probs.data(), fb_on.probs.data(),
                          fb_off.probs.size() * sizeof(float)) == 0,
          label + ": fallback readout bit-identical off vs on");
    // The A1 detect port likewise takes no flag parameter (the opt-in only
    // gates host-side exits), so its output is bit-identical off vs on.
    PoolDetect a1_off = ported_option_pool_kernel_a1(
        h.image.view, tokens, len, h.T, K, k_max, h.meta.decide_id,
        h.lnfinal.data(), h.d);
    PoolDetect a1_on = ported_option_pool_kernel_a1(
        h.image.view, tokens, len, h.T, K, k_max, h.meta.decide_id,
        h.lnfinal.data(), h.d);
    check(a1_off.ok == a1_on.ok && a1_off.nlines == a1_on.nlines &&
              std::memcmp(a1_off.info.data(), a1_on.info.data(),
                          a1_off.info.size() * sizeof(a1_off.info[0])) == 0 &&
              std::memcmp(a1_off.values.data(), a1_on.values.data(),
                          a1_off.values.size() * sizeof(float)) == 0,
          label + ": a1 detect port bit-identical off vs on");
    check(det_off.ok == 0, label + ": control row is a pool_ok=0 fallback row");
}

// Positive control built programmatically from the loaded role image (no raw
// data): a canonical header sequence that the device detect port must pool
// (pool_ok=1), proving the port and the enforcement predicate are live.
static void check_pooled_positive_control(const OptionRoleView& view,
                                          const MetaInfo& meta,
                                          const std::string& label) {
    const int k_max = meta.k_max;
    check(k_max >= 2, label + ": k_max >= 2 for the pooled control");
    const int kw = view.option_keyword_ids[0];
    const int colon = view.colon_ids[0];
    const int num1 = view.option_number_ids[0];
    const int num2 = view.option_number_ids[1];
    int numeric = -1, prose = -1;
    for (int id = 0; id < meta.vocab_size; id++) {
        bool is_numeric = option_role_numeric_token(view, id);
        bool special = id == meta.sep_id || id == meta.decide_id ||
                       id == meta.pad_id || id == kw || id == colon ||
                       id == num1 || id == num2 ||
                       option_role_number_value(view, id) > 0;
        if (is_numeric && !special && numeric < 0) numeric = id;
        if (!is_numeric && !special && prose < 0) prose = id;
    }
    check(numeric >= 0 && prose >= 0, label + ": fixture tokens available");
    // [CLS?] prose-free canonical layout:
    //   OPTION NUM1 COLON numeric prose OPTION NUM2 COLON numeric SEP prose DECIDE
    std::vector<uint16_t> tokens = {
        (uint16_t)prose, (uint16_t)kw, (uint16_t)num1, (uint16_t)colon,
        (uint16_t)numeric, (uint16_t)prose, (uint16_t)kw, (uint16_t)num2,
        (uint16_t)colon, (uint16_t)numeric, (uint16_t)meta.sep_id,
        (uint16_t)prose, (uint16_t)meta.decide_id,
    };
    const int len = (int)tokens.size();
    const int T = len;
    const int K = 2;
    const int d = 16;
    std::vector<float> lnfinal = synthetic_lnfinal(T, d);
    std::vector<float> w_head = synthetic_w_head(d, k_max);

    // Host guard passes (canonical headers) — with the opt-in on there is
    // nothing to bypass.
    ValidateOutcome on = ported_validate_inputs(&view, tokens.data(), len, K,
                                                 T, meta.vocab_size, k_max,
                                                 true, "odrec_rg_a");
    check(on.fail == FAIL_NONE && !on.bypassed,
          label + ": canonical row passes host guard, no bypass");

    PoolDetect det = ported_option_pool_kernel(view, tokens.data(), len, T, K,
                                               k_max, lnfinal.data(), d);
    check(det.ok == 1, label + ": detect port pools the canonical row");
    check(det.nlines == 2, label + ": detect port finds both headers");

    // The hard per-row pool_ok=0 enforcement is live in canonical mode: it
    // fires on pool_ok=1.
    int32_t row_pool_ok = det.ok;
    check(pool_ok_enforcement_fires(&row_pool_ok, 1, 0),
          label + ": canonical enforcement fires on a pooled row");
    // ...and is mode-aware: the same pooled row under a1_mode=1 is allowed
    // (complete-grammar pooled readout), while canonical a1_mode=0 keeps
    // the pool_ok=0-only hard exit.
    check(!pool_ok_enforcement_fires(&row_pool_ok, 1, 1),
          label + ": a1_mode=1 enforcement allows a pooled row");
    std::printf("pooled_positive_control: pool_ok=%d headers_found=%d "
                "enforcement=fires\n", det.ok, det.nlines);
}

// Find a plain prose token (not numeric, not any special/role token) for
// programmatic A1-row construction. No raw data involved.
static int find_prose_token(const OptionRoleView& view, const MetaInfo& meta) {
    const int kw = view.option_keyword_ids[0];
    const int colon = view.colon_ids[0];
    for (int id = 0; id < meta.vocab_size; id++) {
        const bool special = id == meta.sep_id || id == meta.decide_id ||
            id == meta.pad_id || id == kw || id == colon ||
            option_role_number_value(view, id) > 0 ||
            option_role_numeric_token(view, id);
        if (!special) return id;
    }
    return -1;
}

// A1 grammar suite (od-role-a1 mode-aware fix): programmatic A1-contract
// rows ([CLS] state [SEP] instr [SEP] (optline [SEP])*K [DECIDE]) built
// from the loaded role image — no raw data. Proves, under ASan/UBSan:
//   - the complete A1 grammar pools (pool_ok=1); the mode-aware enforcement
//     ALLOWS it at a1_mode=1 while canonical a1_mode=0 still hard-exits on
//     a pooled row (wrong pool state stays fail-closed);
//   - every A1 fail class keeps pool_ok=0 (fail-closed) and the a1_mode=1
//     enforcement does not exit — the readout is the designed [DECIDE]
//     fallback, proven well-defined (explicit safe-behavior proof for
//     a1_mode=1 pool_ok=0);
//   - the A1 pooling loop averages EVERY span token in fixed order
//     (bit-exact recomputation cross-check).
static void check_a1_grammar_suite(const OptionRoleView& view,
                                   const MetaInfo& meta,
                                   const std::string& label) {
    const int k_max = meta.k_max;
    const int d = 16;
    const int prose = find_prose_token(view, meta);
    check(prose >= 0, label + ": A1 suite prose token available");
    const uint16_t P = (uint16_t)prose, S = (uint16_t)meta.sep_id,
                   D = (uint16_t)meta.decide_id;

    struct A1Case {
        const char* name;
        std::vector<uint16_t> tokens;
        int K;
        int expect_ok;
        int expect_spans;
        bool expect_decide_found;
    };
    std::vector<A1Case> cases;
    // Complete A1 grammar, K=2: pools.
    cases.push_back({"complete", {P, S, P, S, P, P, S, P, S, D}, 2, 1, 2, true});
    // missing_sep2_or_final_decide (no second SEP).
    cases.push_back({"missing_sep2", {P, S, P, P, D}, 1, 0, 0, true});
    // missing_sep2_or_final_decide (final token not [DECIDE]).
    cases.push_back({"missing_final_decide", {P, S, P, S, P, S, P}, 1, 0, 0, false});
    // empty_span (SEP immediately after the second SEP).
    cases.push_back({"empty_span", {P, S, P, S, S, P, S, D}, 2, 0, 0, true});
    // too_many_spans (one more span separator than the pool capacity;
    // K=k_max keeps the fallback port in bounds — production also rejects
    // K>k_max at validate_inputs).
    {
        const int stop = std::min(k_max, kOptionPoolMaxK);
        std::vector<uint16_t> t = {P, S, P, S};
        for (int i = 0; i < stop + 1; i++) { t.push_back(P); t.push_back(S); }
        t.push_back(D);
        cases.push_back({"too_many_spans", t, k_max, 0, stop, true});
    }
    // trailing_tokens_before_decide (prose between last SEP and [DECIDE]).
    cases.push_back({"trailing_tokens", {P, S, P, S, P, S, P, P, D}, 1, 0, 1, true});
    // k_mismatch (span count != K).
    cases.push_back({"k_mismatch", {P, S, P, S, P, S, D}, 2, 0, 1, true});
    // no_spans (zero spans; only reachable with K=0, which production
    // rejects at validate_inputs — asserted below as fail-closed).
    cases.push_back({"no_spans", {P, S, P, S, D}, 0, 0, 0, true});

    int fail_rows = 0, fallback_safe = 0;
    for (const A1Case& c : cases) {
        const int len = (int)c.tokens.size();
        const int T = len;
        std::vector<float> lnfinal = synthetic_lnfinal(T, d);
        std::vector<float> w_head = synthetic_w_head(d, k_max);
        PoolDetect a1 = ported_option_pool_kernel_a1(view, c.tokens.data(),
                                                     len, T, c.K, k_max,
                                                     meta.decide_id,
                                                     lnfinal.data(), d);
        check(a1.ok == c.expect_ok,
              label + ": A1 case " + c.name + " pool_ok");
        check(a1.nlines == c.expect_spans,
              label + ": A1 case " + c.name + " span count");
        int32_t pool_ok = a1.ok;
        // Mode-aware enforcement: a1_mode=1 never exits (pooled readout when
        // the grammar completes, fail-closed [DECIDE] fallback otherwise);
        // canonical a1_mode=0 still hard-exits on any pooled row.
        check(!pool_ok_enforcement_fires(&pool_ok, 1, 1),
              label + ": A1 case " + c.name + " a1_mode=1 enforcement allows");
        check(pool_ok_enforcement_fires(&pool_ok, 1, 0) == (a1.ok != 0),
              label + ": A1 case " + c.name + " canonical enforcement iff pooled");
        if (a1.ok == 0) {
            fail_rows++;
            // Safe behavior for a1_mode=1 pool_ok=0: no exit; the fallback
            // readout is well-defined (for 1 <= K <= k_max).
            if (c.K >= 1 && c.K <= k_max) {
                FallbackReadout fb = ported_head_forward_fallback(
                    c.tokens.data(), len, meta.decide_id, lnfinal.data(), d,
                    w_head.data(), k_max, c.K);
                check(fb.found == (c.expect_decide_found ? 1 : 0),
                      label + ": A1 case " + c.name + " decide found flag");
                check(fb.decide_pos >= 0 && fb.decide_pos < len,
                      label + ": A1 case " + c.name + " decide position in range");
                double s = 0.0;
                for (int k = 0; k < c.K; k++) s += fb.probs[(size_t)k];
                check(std::fabs(s - 1.0) < 1e-5,
                      label + ": A1 case " + c.name + " fallback probs sum to 1");
                for (int k = c.K; k < k_max; k++)
                    check(fb.probs[(size_t)k] == 0.0f,
                          label + ": A1 case " + c.name + " fallback zero beyond K");
                fallback_safe++;
            }
        } else {
            // Complete grammar: clean pre-SEP prose needs no bypass, and the
            // pooling loop must average EVERY span token in fixed order
            // (bit-exact recomputation).
            ValidateOutcome v = ported_validate_inputs(
                &view, c.tokens.data(), len, c.K, T, meta.vocab_size, k_max,
                false, "odrec");
            check(v.fail == FAIL_NONE && !v.bypassed,
                  label + ": A1 complete row passes host guard without opt-in");
            for (int j = 0; j < a1.nlines; j++) {
                const int start = a1.info[(size_t)j][0];
                const int end = a1.info[(size_t)j][1];
                const int count = a1.info[(size_t)j][2];
                check(count == end - start && count > 0,
                      label + ": A1 complete span bounds");
                for (int i = 0; i < d; i++) {
                    float acc = 0.0f;
                    for (int t = start; t < end; t++)
                        acc += lnfinal[(size_t)t * (size_t)d + (size_t)i];
                    check(a1.values[(size_t)j * (size_t)d + (size_t)i] ==
                              acc / (float)count,
                          label + ": A1 complete pooled value bit-exact");
                }
            }
        }
    }
    // no_spans is only reachable with K=0; production fail-closed rejects
    // K=0 at validate_inputs before any launch.
    {
        const std::vector<uint16_t> t = {P, S, P, S, D};
        ValidateOutcome r = ported_validate_inputs(&view, t.data(), (int)t.size(),
                                                   0, (int)t.size(),
                                                   meta.vocab_size, k_max,
                                                   true, "odrec_rg_a");
        check(r.fail == FAIL_KS,
              label + ": K=0 rejected at validate_inputs (no_spans unreachable)");
    }
    check(fail_rows == (int)cases.size() - 1,
          label + ": exactly the complete case pools");
    std::printf("a1_grammar_suite: complete_pool_ok=1 fail_class_rows=%d "
                "all_fail_pool_ok_zero=1 a1_mode1_enforcement=allow_all "
                "fallback_readout_safe=%d canonical_enforcement_on_pooled=fires\n",
                fail_rows, fallback_safe);
}

static void run_role_row_suite(const std::string& dir, const std::string& split,
                               const std::string& label) {
    RowHooks h(dir, split);
    check_role_row(h, split, label);
}

static void run_control_suite(const std::string& dir, const std::string& split,
                              const std::string& allowlisted_split,
                              int control_count, const std::string& label) {
    RowHooks h(dir, split);
    check(h.data.num_examples >= control_count,
          label + ": control rows present");
    for (int i = 0; i < control_count; i++) {
        check_control_row_off_on_identity(h, i, split, allowlisted_split,
                                          label + " control " +
                                              std::to_string(i));
    }
    check_pooled_positive_control(h.image.view, h.meta, label);
    check_a1_grammar_suite(h.image.view, h.meta, label);
    std::printf("controls=%d off_on_identity=bit-identical pool_ok_all_zero=1\n",
                control_count);
}

int main(int argc, char** argv) {
    try {
        std::string mode = argc > 1 ? argv[1] : "";
        if (mode == "synthetic" && argc == 3) {
            const std::string dir = argv[2];
            check_allowlist_predicate();
            run_role_row_suite(dir, "odrec_rg_a", "synthetic-A");
            run_role_row_suite(dir, "odrec_rg_b", "synthetic-B");
            run_control_suite(dir, "odrec", "odrec_rg_a", 3, "synthetic");
            std::printf("ROLE_ROW_CPU_TEST_OK checks=%d\n", checks);
            return 0;
        }
        if (mode == "gate" && argc == 9) {
            // gate <rga_dir> <rga_split> <rgb_dir> <rgb_split>
            //      <overt_dir> <overt_split> <control_count>
            const std::string rga_dir = argv[2], rga_split = argv[3];
            const std::string rgb_dir = argv[4], rgb_split = argv[5];
            const std::string overt_dir = argv[6], overt_split = argv[7];
            const int control_count = std::atoi(argv[8]);
            check(control_count >= 1, "gate: control_count >= 1");
            check_allowlist_predicate();
            check(role_row_fallback_split_allowed(rga_split),
                  "gate: rga split allowlisted");
            check(role_row_fallback_split_allowed(rgb_split),
                  "gate: rgb split allowlisted");
            check(!role_row_fallback_split_allowed(overt_split),
                  "gate: overt split NOT allowlisted");
            run_role_row_suite(rga_dir, rga_split, "gate-A");
            run_role_row_suite(rgb_dir, rgb_split, "gate-B");
            run_control_suite(overt_dir, overt_split, rga_split, control_count,
                              "gate");
            std::printf("ROLE_ROW_CPU_GATE_OK checks=%d\n", checks);
            return 0;
        }
        std::fprintf(stderr,
                     "usage: %s synthetic <fixtures_dir>\n"
                     "       %s gate <rga_dir> <rga_split> <rgb_dir> <rgb_split>\n"
                     "                 <overt_dir> <overt_split> <control_count>\n",
                     argv[0], argv[0]);
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ROLE_ROW_CPU_TEST_FAIL: %s\n", e.what());
        return 1;
    }
}
