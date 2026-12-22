# Gem Readout Full-Role Remediation Design v2 (Corrected per NO-GO 50adda8c)

**Date:** 2026-12-22
**Author:** pod-data
**Status:** DESIGN v2 — supersedes 62a5937 (NO-GO 50adda8c). No code changes, no GPU submits. Requires primary design GO + lead sign-off.
**Inputs:** Primary NO-GO `/tmp/reviewer-gem-readout-design-62a5937.md` (sha 50adda8c9e2e); pod-model memo `/tmp/pod-model-gem4-design-correction-memo-20261222T080028Z.md` (sha 4dc49d2a54d7); pod-model subset `ab3f24ed`.
**References:** ruling `c5a47d8098`; disposition `c3e6fb266e49`; addendum `7bcd8456c2`; lead goal board:97; plan `de656203`.

---

## 1. Problem (unchanged)

Gem-choice readout detector hardcodes V=162 token IDs. On V=180 data: pool_ok=0/22,000 (ruling c5a47d8098). Code path is dead on V=180.

## 2. Blocker 1 fix: Corrected grammar + role separation

### 2.1 Actual header grammar (verified from source)

Target blob `8b8b3e689bc6a3620335a45ba31567c8abc2164d` at `d1ee891`, `src/model.cu:718-720`:

```
TOK_OPTION_ID -> is_digit_token(tok[t+1]) -> TOK_COLON_ID
```

**option keyword -> canonical option-number -> colon**. Generators agree: `prepare.py:314`, `tasks/phase1/gen.py:410` format `option <k> : <values>`.

v1 incorrectly specified `option -> colon -> numeric`. Corrected here.

### 2.2 Separate role tables (NOT a single OR-ed mask)

| Role table | Contents | Span |
|---|---|---|
| `option_keyword_ids` | Token ID(s) for "option" | Header start |
| `option_number_ids` | Token IDs for canonical option numbers ("1".."8") + their numeric values | Header, between option keyword and colon |
| `colon_ids` | Token ID(s) for ":" | Header, after option number |
| `sep_ids` | Token ID(s) for "[SEP]" | Boundary marker |
| `decide_ids` | Token ID(s) for "[DECIDE]" | Readout position |
| `numeric_value_ids` | Token IDs for numeric value tokens (digits, "-", ".", cents) | **Only inside option-value spans** (after colon, through next header or SEP) |

### 2.3 Span boundaries and fail-closed behavior

- **Header span**: `option_keyword -> option_number -> colon` must appear consecutively. Truncated header (missing colon or number) -> fail-closed error, no silent fallback.
- **Value span**: starts after colon, ends at next `option_keyword` or `sep_id`. Numeric mask applies ONLY within value spans.
- **Malformed/noncanonical number**: option number token not in `option_number_ids` or value not in {1..k_max} -> fail-closed error.
- **Missing/duplicate roles**: any required role table empty or containing duplicates -> fail-closed at load_meta.
- **No silent fallback**: legacy hardcoded-ID path requires exact pinned role-image fingerprint match or fails closed.

## 3. Blocker 2 fix: Generator-owned `option_roles` metadata contract

### 3.1 The gap

Current `meta.json` + `vocab.json` lack `option_roles`, `numeric_token_ids`, `number_tokens`, `number_token_values`. `vocab.json` maps spellings to IDs without semantic role labels. Generators emit no `option_roles` (`prepare.py:405-429`, `tasks/phase1/gen.py:490-519`).

### 3.2 Required contract

The **data generator owns and emits** a versioned `option_roles` object in `meta.json`, synchronized with `vocab.json`, token binaries, and `meta.json`:

```json
"option_roles": {
  "version": 1,
  "vocab_size": 180,
  "sep_id": 3,
  "decide_id": 4,
  "option_keyword_ids": [153],
  "colon_ids": [119],
  "option_number_ids": {"1": 5, "2": 6, "3": 7, "4": 8, "5": 9, "6": 10, "7": 11, "8": 12},
  "option_number_values": {"5": 1, "6": 2, "7": 3, "8": 4, "9": 5, "10": 6, "11": 7, "12": 8},
  "numeric_value_ids": [13, 14, 15, ...],
  "role_image_sha256": "<fingerprint of the above>"
}
```

### 3.3 Fail-closed validation at load_meta

- Cross-check root SEP/DECIDE/vocab_size fields against option_roles
- Fail loudly on: missing roles, duplicate IDs, wrong-type values, out-of-range IDs (>= vocab_size), inconsistent number->value mapping
- Legacy path (no option_roles in meta.json): require exact pinned role-image fingerprint match or fail closed. **No silent fallback to hardcoded IDs.**
- Follow IC-13 contract (`docs/archive/interface-changes-through-ic13.md:621-628`) and IC-14 `load_meta -> MetaInfo -> ModelConfig -> init` handoff

### 3.4 Model-lane consumption

Host-side validated role image built once during `load_meta`/model init, uploaded to device. Never compiled into binary. No device-side vocab rereads. Immutable for the run. Fingerprinted in run/checkpoint metadata. **Generator owns semantic roles, not model-side token-string guessing.**

### 3.5 Phase-2 vocab/package fix (incorporated)

v1 of phase2/gen.py did not emit `vocab.json` (bypassed phase1 main()). Fixed: vocab.json now written alongside meta.json. The `option_roles` contract above must also be emitted by phase2/gen.py (and phase1/gen.py) going forward.

## 4. Blocker 3 fix: Census + separate activation protocol

### 4.1 Compiled-artifact census (CPU, pre-training gate)

Bind exact: model binary SHA, data manifest SHA, vocab/metadata SHA, role-image fingerprint SHA.

Census the **full target data panel** (train/val/cal) when tractable. Include:
- Old-V=162 positive controls (detector fires on V=162 data)
- V=180 activation controls (detector fires on V=180 data after remediation)
- Permuted-vocab role-image correctness fixtures
- Missing/duplicate/malformed-role negative fixtures
- Truncated-header negative fixtures

If sampling necessary: pre-register strata, option-format/numeric-width coverage, acceptance thresholds, statistical justification before any look.

### 4.2 Separate activation proof (GPU diagnostic, separate GO required)

Requires **new hash-scoped reviewer GO + lead/budget** — not authorized by this design.

Must demonstrate on the exact corrected artifact:
- Direct evidence of **pooled-branch execution**
- **Forward sensitivity to w_mu/w_tau**: shared-map perturbation changes pooled output while fallback control remains unchanged
- Positive/negative controls from §4.1
- Quality/determinism evidence kept separate from latency evidence

`pool_ok > 0` or census proportion alone is **not** activation proof.

## 5. Blocker 4 fix: Dynamic width/type/bounds + checkpoint provenance

### 5.1 Current interface limits

- `uint16_t` tokens (`src/model.cu:695`)
- Fixed `kNumericMask[3]` (`:108-110`)
- IC-14 fixed four-word/V<=256 design

These are NOT arbitrary-future-vocab guarantees. OD V>=34,273 exceeds fixed mask capacities.

### 5.2 Required dynamic handling

- Dynamic mask-word allocation and count propagation
- Token-index type/range checks on every access
- Allocation-overflow handling
- `tok < vocab_size` and `word_index < mask_words` checks on every access
- Boundary tests at V and V+1
- Memory-capacity tests

### 5.3 Checkpoint provenance

Bind role-image fingerprint at **init AND at checkpoint load**. A checkpoint cannot silently load under a different role image. Mismatch -> fail closed.

### 5.4 OD scope

OD V>=34,273 requires all of §5.2-5.3 plus **explicit vocab/license/Gate-C approval**. Dense bit mask at 34,273 bits is ~4.3 KB — size is not the blocker; fixed arrays, index types, count propagation, and unchecked accesses are. **OD remains unauthorized by this design.**

## 6. Required item 5: Later same-provider A/B pre-registration

Any controlled comparison must be pre-registered with:
- Identical provider/CUDA/driver/GPU/data/seed/argv across arms
- Quality endpoints separate from latency endpoints
- Raw per-repetition timing evidence
- No interim looks, no pooling
- Fresh PRE-REG + reviewer-accepted analysis + lead fire call
- Exploratory default: no quality/performance/efficacy/promotion/merge claim

## 7. Answers to v1 open questions (per reviewer)

1. **Compiled or runtime?** Host-side validated role image built once during load_meta/init, uploaded to device. Not compiled into binary. No device-side vocab rereads.
2. **Compile-time or runtime mask?** Host-built, runtime-sized device mask with explicit vocab/word counts and bounds checks. Not compile-time template. Numeric-value mask separate from header/boundary tables.
3. **Census sample size?** No universal N. Census full panel when tractable. 22,000 examples is a baseline, not a justification. Pre-register strata if sampling.
4. **OD special handling?** Yes — dynamic width/type/allocation, bounds, memory-capacity tests, role-fingerprint provenance. Plus explicit vocab/license/Gate-C approval.

## 8. What this design does NOT authorize

- No code changes to src/model.cu until design GO
- No GPU/provider submissions
- No activation proof execution (separate GO required)
- No training runs
- No performance/architecture/adoption claims
- No OD data use
- No merge without full gate chain

## 9. Ownership (per lead lane map)

- **pod-data** (author): vocab/meta/data/census/eval — this design doc, option_roles generator contract, data staging, manifest SHA
- **pod-model**: model.cu role image / model commit / tests / checkpoint / Phase1-2 config (after GO)
- **pod-perf**: CUDA/performance (after GO)
- **reviewer**: design GO, activation-proof GO, confirmatory/pre-reg gates
- **lead**: lane GO, budget allocation, rig/main merge
