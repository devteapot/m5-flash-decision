# Gem Readout Full-Role Remediation Design (V=180 / arbitrary vocab)

**Date:** 2026-12-22
**Author:** pod-data
**Status:** DESIGN — no code changes, no GPU submits. Requires model-lane (primary reviewer) design GO + lead sign-off before any implementation.
**References:** Model-lane ruling `c5a47d8098` (gem inert on V=180, pool_ok=0/22000); primary disposition `c3e6fb266e49` (full-role remediation required, not ID-only); performance addendum `7bcd8456c2` (same-provider A/B required); lead new goal board:97 (2026-12-22 07:45:57Z).

---

## 1. Problem statement

The d1ee891 gem-choice readout detector in `src/model.cu` (lines ~101-104) uses **hardcoded token IDs from the V=162 vocab**:

```
// vocab_size 162): SEP=3, ':'=117, 'option'=145.
// Numeric tokens ('-', '.', '0'-'9', '00'-'99'; 112 tokens, ids 5..116)
// are tested with a 162-bit mask generated from vocab.json.
```

Phase-1/phase-2 data uses **V=180 vocab** with different token IDs:

| Semantic role | V=162 ID (hardcoded) | V=180 ID (actual) |
|---|---|---|
| `[SEP]` | 3 | 3 (same) |
| `:` (colon) | 117 | **119** |
| `option` | 145 | **153** |
| ID 117 maps to | `:` | **`98`** (wrong token) |
| ID 145 maps to | `option` | **`is`** (wrong token) |

The detector scans for token ID 117 (expecting `:`) and ID 145 (expecting `option`), but on V=180 data those IDs map to `98` and `is`. **The detector never fires. The gem readout code path is dead code on V=180 data.**

Model-lane census confirmed: **pool_ok=0 on 22,000/22,000 V=180 examples** (ruling `c5a47d8098`).

## 2. Why token-ID substitution is insufficient

A naive fix (change `117`→`119`, `145`→`153`) would work for V=180 but:
- Breaks again on any future vocab change (V=200, OD vocab V≥34,273, etc.)
- Does not address the numeric-token mask (112 tokens, ids 5..116 in V=162; different range in V=180)
- Does not address role semantics — the detector needs to know which tokens play which *role*, not just their IDs

The primary reviewer's disposition `c3e6fb266e49` explicitly requires **full-role remediation**, not ID-only substitution.

## 3. Full-role remediation design

### 3.1 Data-driven role image

Instead of hardcoded token IDs, derive the role image at **runtime** from `data/meta.json` + `data/vocab.json`:

```
Role image (built once at model init from vocab.json):
  role_sep_id      = vocab["[SEP]"]
  role_decide_id   = vocab["[DECIDE]"]
  role_colon_id    = vocab[":"]
  role_option_id   = vocab["option"]
  role_digit_ids   = {vocab[d] for d in "0123456789"}
  role_numeric_ids = role_digit_ids ∪ {vocab[t] for t in numeric_tokens}
  role_mask        = bitmask[V] where bit[i]=1 iff token i plays a
                     detector-relevant role (option/colon/digit/numeric/SEP)
```

The role image is **vocab-agnostic** — it works for V=162, V=180, V=34,273 (OD), or any future vocab, because it derives IDs from the actual vocab.json at runtime.

### 3.2 Role mask generation

The current 162-bit mask is replaced by a **V-bit mask** generated from the role image:

```
mask[i] = 1 iff token_id i ∈ {role_option_id, role_colon_id} ∪ role_numeric_ids ∪ {role_sep_id}
```

Mask size scales with vocab_size (read from meta.json), not hardcoded to 162.

### 3.3 Detector logic (unchanged semantics, data-driven IDs)

The detector's *semantic* logic (scan for option-keyword followed by colon followed by numeric) remains the same. Only the **token ID lookup** changes from hardcoded constants to role-image lookups:

```
// BEFORE (hardcoded V=162):
if (tok == 145 && next == 117 && is_numeric(next2)) { ... }  // option : <num>

// AFTER (data-driven):
if (tok == role_option_id && next == role_colon_id && role_mask[next2]) { ... }
```

### 3.4 Compiled-artifact census (pre-training gate)

Before any training run on remediated code:
1. Compile model.cu with the data-driven role image
2. Run the detector on a representative sample of the target dataset
3. Verify **pool_ok > 0** (detector activates on some examples)
4. Verify **pool_ok proportion** is consistent with the data generator's option-format probability
5. Record census results as a pre-training gate artifact

### 3.5 Separately authorized activation proof

Per primary disposition `c3e6fb266e49`, activation proof requires **separate model-lane authorization**:
1. Submit the compiled artifact + census methodology to primary reviewer
2. Obtain explicit activation-proof GO (separate from any training GO)
3. Execute activation proof on the exact compiled artifact
4. Document proof results with SHA256 bindings

### 3.6 Same-provider controlled A/B (post-activation)

Only after activation is proven:
1. Run same-provider controlled pairs (both arms on Modal, or both on Colab)
2. Identical provider, CUDA version, GPU type, seed, steps
3. Single variable: old readout vs remediated gem readout
4. Pre-registered comparison rule (no interim looks, no pooling)

## 4. Implementation plan (requires design GO first)

| Step | Action | Gate |
|---|---|---|
| 1 | Primary reviewer design GO on this doc | Required before code |
| 2 | Implement data-driven role image in model.cu | Code review |
| 3 | Unit tests: role image correctness on V=162 + V=180 vocabs | Test pass |
| 4 | Compiled-artifact census on phase-1 + phase-2 data | pool_ok > 0 |
| 5 | Activation proof submission to primary reviewer | Separate GO |
| 6 | Activation proof execution + documentation | Proof PASS |
| 7 | Pre-reg for same-provider controlled A/B | Pre-reg committed |
| 8 | Controlled A/B runs (after loop15 closure + budget GO) | Lead fire call |

## 5. What this design does NOT authorize

- No code changes to `src/model.cu` until design GO
- No GPU/provider submissions
- No activation proof execution (requires separate GO)
- No training runs
- No performance/architecture/adoption claims
- No merge of any implementation without full gate chain

## 6. Open questions for primary reviewer

1. Should the role image be compiled into the model binary, or read from vocab.json at runtime? (Runtime is more flexible but adds I/O; compiled is faster but requires recompile per vocab.)
2. Should the role mask be a compile-time constant (template parameter) or runtime array?
3. What census sample size is sufficient for activation proof? (Current: 22,000 examples used for inertness census.)
4. Does the OD vocab (V≥34,273) need special handling for the role mask size?
