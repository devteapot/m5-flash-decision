# Gem Readout Full-Role Remediation Design v3 (Corrected per c9b8063b + bb5a3a31)

**Date:** 2026-12-22
**Author:** pod-data
**Status:** DESIGN v3 — supersedes v1 (62a5937, NO-GO 50adda8c) and v2 (5425ffb, factual blockers c9b8063b). No code changes, no GPU submits. Requires primary design GO + lead sign-off.
**Inputs:** Lead factual check `/tmp/lead-design-v2-factual-check-20261222.md` (sha c9b8063b); pod-model spec v2 `/tmp/pod-model-gem4-model-lane-spec-v2-20261222T080936Z.md` (sha bb5a3a31); pod-model memo `4dc49d2a`; lead overlap evidence `/tmp/lead-role-overlap-check-20261222.md` (sha 92a9fade).
**References:** ruling `c5a47d8098`; disposition `c3e6fb266e49`; addendum `7bcd8456c2`; NO-GO `50adda8c`; plan `de656203`.

---

## 1. Problem (unchanged)

Gem-choice readout detector hardcodes V=162 token IDs. On V=180 data: pool_ok=0/22,000 (ruling c5a47d8098). Code path is dead on V=180.

## 2. Blocker 1 fix: Corrected grammar + span-scoped role separation

### 2.1 Actual header grammar (verified from source)

Target blob `8b8b3e689bc6a3620335a45ba31567c8abc2164d` at `d1ee891`, `src/model.cu:718-720`:

```
TOK_OPTION_ID -> is_digit_token(tok[t+1]) -> TOK_COLON_ID
```

**option keyword -> canonical option-number -> colon**. Generators agree: `prepare.py:314`, `tasks/phase1/gen.py:410` format `option <k> : <values>`.

### 2.2 Separate role tables with SPAN-SCOPED semantics (incorporating bb5a3a31)

| Role table | Contents | Span |
|---|---|---|
| `option_keyword_ids` | Token ID(s) for "option" | Header position t |
| `option_number_ids` | Token IDs for canonical option numbers + their numeric values | Header position t+1 |
| `colon_ids` | Token ID(s) for ":" | Header position t+2 |
| `sep_ids` | Token ID(s) for "[SEP]" | Boundary marker |
| `decide_ids` | Token ID(s) for "[DECIDE]" | Readout position |
| `numeric_value_ids` | Token IDs for numeric value tokens | **Only inside value spans** (t+3 through next header or SEP) |

### 2.3 Span-scoped overlap: separate tables do NOT mean disjoint IDs

**Explicit statement (per lead evidence 92a9fade and pod-model spec bb5a3a31):**

Cross-table ID overlap is **valid and required** for semantics preservation. The same token ID may legitimately play a header role (option number) inside a header span and a numeric-value role inside a value span. Role is determined by **span position**, not by globally exclusive token IDs.

- **V=162 verified overlap**: 10/10 header digits are also numeric tokens (pod-model first-hand recomputation, matches lead evidence 92a9fade)
- **V=180 verified overlap**: 8/8 option-number IDs {20,31,42,53,64,75,86,97} are also numeric tokens

**Validation rejects inconsistent span usage, NOT overlap itself:**
- Numeric mask applied in header spans -> reject
- Header roles used as value markers outside header positions -> reject
- Same ID in header position = option number; same ID in value span = numeric value -> **accept**

**Negative fixtures** (not overlap itself): inconsistent span usage, missing/malformed/out-of-range roles, truncated headers, malformed/noncanonical numbers.

**Old-V=162 bit-identical positive control must retain this overlap** — a disjointness rule would change pooling/gradients and fail that control.

### 2.4 Correct V=180 role ID examples (verified first-hand from vocab.json SHA 50ac3558)

| Role | Token | V=180 ID |
|---|---|---|
| option keyword | `option` | 153 |
| colon | `:` | 119 |
| SEP | `[SEP]` | 3 |
| DECIDE | `[DECIDE]` | 4 |
| option number "1" | `1` | 20 |
| option number "2" | `2` | 31 |
| option number "3" | `3` | 42 |
| option number "4" | `4` | 53 |
| option number "5" | `5` | 64 |
| option number "6" | `6` | 75 |
| option number "7" | `7` | 86 |
| option number "8" | `8` | 97 |

Note: IDs 5-12 in V=180 map to `+`, `,`, `-`, `.`, `0`, `00`, `01`, `02` — these are NOT option numbers. The v2 example was factually wrong; corrected above with first-hand verified mappings.

### 2.5 Span boundaries and fail-closed behavior

- **Header span**: `option_keyword(t) -> option_number(t+1) -> colon(t+2)` must appear consecutively. Truncated header -> fail-closed error.
- **Value span**: starts at t+3 (after colon), ends at next `option_keyword` or `sep_id`. Numeric mask applies ONLY within value spans.
- **Malformed/noncanonical number**: option number token not in `option_number_ids` or value not in {1..k_max} -> fail-closed error.
- **No silent fallback**: legacy hardcoded-ID path requires exact pinned role-image fingerprint match or fails closed.

## 3. Blocker 2 fix: Generator-owned `option_roles` metadata contract

### 3.1 The gap (verified first-hand)

Current `meta.json` + `vocab.json` lack `option_roles`, `numeric_token_ids`, `number_tokens`, `number_token_values`. Generators emit no `option_roles`.

### 3.2 Required contract (with CORRECT V=180 example)

The **data generator owns and emits** a versioned `option_roles` object in `meta.json`:

```json
"option_roles": {
  "version": 1,
  "vocab_size": 180,
  "sep_id": 3,
  "decide_id": 4,
  "option_keyword_ids": [153],
  "colon_ids": [119],
  "option_number_ids": {"1": 20, "2": 31, "3": 42, "4": 53, "5": 64, "6": 75, "7": 86, "8": 97},
  "option_number_values": {"20": 1, "31": 2, "42": 3, "53": 4, "64": 5, "75": 6, "86": 7, "97": 8},
  "numeric_value_ids": [5, 6, 7, 8, 9, 10, 11, 12, 20, 31, 42, 53, 64, 75, 86, 97, ...],
  "role_image_sha256": "<fingerprint>"
}
```

Note: `numeric_value_ids` includes option-number IDs (20, 31, ...) because of span-scoped overlap (§2.3). The same ID appears in both `option_number_ids` and `numeric_value_ids` — this is expected, not an error.

### 3.3 Fail-closed validation at load_meta

- Cross-check root SEP/DECIDE/vocab_size against option_roles
- Fail loudly on: missing roles, duplicate IDs within a table, wrong-type values, out-of-range IDs, inconsistent number->value mapping, inconsistent span usage
- Do NOT reject legitimate cross-table ID overlap (§2.3)
- Legacy path: exact pinned role-image fingerprint or fail closed. **No silent fallback.**

### 3.4 Generator fix status (corrected per c9b8063b)

**v2 §3.5 falsely claimed the generator was fixed at v2 commit time.** Corrected status:

- **Manual package fix**: COMPLETE — vocab.json manually added to tasks/phase2/data/ (SHA 50ac3558, matches P1 manifest)
- **Generator source fix**: COMPLETE as of commit `e62c175` (2026-12-22 08:11Z) — phase2/gen.py now writes vocab.json after generate_split calls. Verified: smoke generation produces vocab.json with SHA 50ac3558. All 32 tests pass (18 P1 + 14 P2).
- **option_roles contract**: NOT YET IMPLEMENTED — requires design GO before generator source changes

### 3.5 Model-lane consumption

Host-side validated role image built once during `load_meta`/init, uploaded to device. Never compiled into binary. Immutable for run. Fingerprinted in run/checkpoint metadata. Generator owns semantic roles.

## 4. Blocker 3 fix: Census + separate activation protocol

### 4.1 Compiled-artifact census — CPU scope clarified (per c9b8063b)

**§4.1 CPU census = host-side role-image/fixture validation ONLY.** This does NOT execute the CUDA artifact. Specifically:

- Role-image construction from meta.json + vocab.json (host-side JSON parsing)
- Role-table consistency validation (missing/duplicate/out-of-range/span-usage checks)
- Fixture validation on host-built role images (permuted-vocab, malformed-role, truncated-header)
- Data manifest SHA verification

**§4.1 does NOT include**: CUDA kernel execution, pooled-branch execution, forward sensitivity measurement. Those remain in §4.2 as a separately authorized GPU diagnostic.

### 4.2 Separate activation proof (GPU diagnostic, separate GO required)

Requires **new hash-scoped reviewer GO + lead/budget** — not authorized by this design.

Must demonstrate on the exact corrected CUDA artifact:
- Direct evidence of **pooled-branch execution**
- **Forward sensitivity to w_mu/w_tau**: shared-map perturbation changes pooled output while fallback control unchanged
- Old-V=162 positive controls (bit-identical, retaining span overlap)
- V=180 activation controls
- Permuted-vocab correctness fixtures
- Missing/duplicate/malformed-role + truncated-header negative fixtures
- Quality/determinism evidence separate from latency evidence

`pool_ok > 0` or census proportion alone is **not** activation proof.

### 4.3 Census panel scope

Census the **full target data panel** (train/val/cal) when tractable. If sampling: pre-register strata, coverage, acceptance thresholds, statistical justification before any look. 22,000 examples is a baseline, not a sample-size justification.

## 5. Blocker 4 fix: Dynamic width/type/bounds + checkpoint provenance

### 5.1 Current limits

- `uint16_t` tokens (`src/model.cu:695`)
- Fixed `kNumericMask[3]` (`:108-110`)
- IC-14 fixed four-word/V<=256 design

### 5.2 Required dynamic handling

- Dynamic mask-word allocation + count propagation
- Token-index type/range checks on every access
- Allocation-overflow handling
- `tok < vocab_size` + `word_index < mask_words` checks on every access
- Boundary tests at V and V+1
- Memory-capacity tests

### 5.3 Checkpoint provenance

Bind role-image fingerprint at **init AND checkpoint load**. Mismatch -> fail closed.

### 5.4 OD scope

OD V>=34,273 requires §5.2-5.3 plus **explicit vocab/license/Gate-C approval**. Dense bit mask at 34,273 bits is ~4.3 KB — size is not the blocker; fixed arrays, index types, count propagation, unchecked accesses are. **OD remains unauthorized.**

## 6. Required item 5: Later same-provider A/B pre-registration

- Identical provider/CUDA/driver/GPU/data/seed/argv across arms
- Quality endpoints separate from latency
- Raw per-repetition timing evidence
- No interim looks, no pooling
- Fresh PRE-REG + reviewer-accepted analysis + lead fire call
- Exploratory default: no quality/performance/efficacy/promotion/merge claim

## 7. Summary of changes from v2

| Issue | v2 (wrong) | v3 (corrected) |
|---|---|---|
| Option-number IDs | {1:5, 2:6, ...} (false) | {1:20, 2:31, 3:42, 4:53, 5:64, 6:75, 7:86, 8:97} (verified) |
| Generator fix claim | "Fixed" (false at v2 time) | Manual fix complete + generator fix e62c175 + option_roles pending GO |
| Cross-table overlap | Not stated | Explicit: span-scoped, overlap valid, validation rejects inconsistent span usage not overlap |
| CPU census scope | Ambiguous | Host-side role-image/fixture validation only; CUDA execution in §4.2 separate GO |
| Disjointness clause | Implicit | Omitted per pod-model spec bb5a3a31 |

## 8. What this design does NOT authorize

No code changes, no GPU/provider submissions, no activation proof execution, no training runs, no performance/architecture/adoption claims, no OD data use, no merge, no data staging, no deletions.

## 9. Ownership

- **pod-data** (author): vocab/meta/data/census/eval — this design, option_roles generator contract, data staging, manifest SHA
- **pod-model**: model.cu role image / model commit / tests / checkpoint / Phase1-2 config (after GO)
- **pod-perf**: CUDA/performance (after GO)
- **reviewer**: design GO, activation-proof GO, confirmatory/pre-reg gates
- **lead**: lane GO, budget allocation, rig/main merge
