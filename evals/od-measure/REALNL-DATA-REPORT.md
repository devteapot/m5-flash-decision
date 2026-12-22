# realnl-data: DecisionBank filter + OD-disjointness + T1024 feasibility

**Seat:** realnl-data | **Base:** fafdbaadb3730fc7b40211c0bf05bab5f46b0f70 | **Date:** 2026-12-22
**Verdict:** ISSUES (REVIEW_REQUIRED — 54 fail-closed insufficient-evidence rows need reviewer disposition)
**Pipeline:** v4 (unified converter + fail-closed validation + format.options() proof)

## Unified Converter Fix (v3, lead-reported issues)

Single `convert_row()` function is now the single source of truth for ALL pipeline
stages (filter, length, vocab, binaries, disjointness keys, splits).

### Issue 1: JSON state canonicalization (428 rows)

`state_is_json=true` rows have state as JSON-encoded strings. Now parsed and
canonically re-serialized (sorted keys, compact separators) matching
`measure.state_text()`. **0 parse failures** — all 428 parsed cleanly.

### Issue 2: Pinned "id: desc" format (60,695 id==desc rows)

Options where `id==desc` (noul yes/no, choice neutral/neutral) now always use
pinned `"id: desc"` format (e.g., `"yes: yes"`), matching OD's
`measure.options()` which always produces `f"{key}: {text}"`. Previously
collapsed to just the description.

### Issue 3: score/noul external-verbatim mapping

- **score** (8,077 rows): descriptions already carry `"id:"` prefix; detected
  via `desc.startswith(f"{id}:")` and used as-is (no double-prefixing).
- **noul** (15,254 rows): external id/desc values used verbatim with pinned
  `"id: desc"` format applied.
- **choice** (49,178 rows): pinned `"id: desc"` format applied uniformly.

### Converter diagnostics (72,509 allowlist rows)

| Diagnostic | Count |
|---|---|
| JSON state rows | 428 |
| JSON parse failures | 0 |
| id==desc rows (pinned format applied) | 60,695 |
| score verbatim prefix rows | 10,702 |
| qtype: choice / noul / score | 49,178 / 15,254 / 8,077 |

### Impact vs v2

| Metric | v2 | v3 | Delta |
|---|---|---|---|
| OD insufficient_evidence | 115 | 54 | -61 |
| OD quarantined | 2,133 | 2,117 | -16 |
| T1024 feasible | 62,068 | 62,081 | +13 |
| T1024 over_T | 1,701 | 1,678 | -23 |
| K8 initial subset | 61,111 | 61,121 | +10 |
| Dedup unique / duplicates | 71,481 / 1,028 | 71,481 / 1,028 | 0 |
| Split train/val/test | 57,191/7,281/7,009 | 57,191/7,281/7,009 | 0 |
| OD blocking matches | 0 | 0 | 0 |

The pinned `"id: desc"` format adds alpha tokens to option lines, reducing
insufficient-evidence rows. Canonical JSON states are more compact, reducing
over-T1024 rows. Dedup and splits unchanged (dedup uses punctuation-insensitive
keys; splits are group_id-based).

## Lead Addendum (v4): prefix-exactly-once, format.options() proof, fail-closed validation

### Option-level "id: " prefix counts (prefix exactly once)

| qtype | Already prefixed | Total options |
|---|---|---|
| choice | 13,848 | 262,752 |
| noul | 0 | 30,508 |
| score | 42,821 | 42,821 |
| **Total** | **56,669** | **336,081** |

All 56,669 pre-prefixed options use `"id: "` (with space). Converter detects
and uses as-is — zero double-prefixing. Matches lead's count exactly.

### format.options() == option_lines proof

`to_model_item()` constructs an OD-schema-compatible item (all qtypes map to
`choice` with dict criteria, prefix stripped from values). Running
`format.options()` on this item reproduces the converter's `option_lines`
exactly:

| Metric | Value |
|---|---|
| Total rows | 72,509 |
| Valid rows | 72,509 |
| **format.options() matches** | **72,509 (100.0%)** |
| Mismatches | 0 |

### Fail-closed validation (raw-on-parse-failure prohibited)

Invalid JSON states or invalid options now set `valid=false` and the row is
excluded from all downstream processing. Raw-on-parse-failure (previous
behavior) was fail-open and is now prohibited.

| Metric | Value |
|---|---|
| Total allowlist rows | 72,509 |
| Valid rows | 72,509 |
| Invalid rows excluded | 0 |
| Invalid reasons | (none — all allowlist rows are valid) |

### id==desc count correction

v3 reported 60,695; v4 reports **60,696** — now matches lead's count exactly.
The v3 count used row-level detection with a `break` on first match; v4 uses
the same row-level logic but with updated option iteration order.

## Verified inputs (independent recomputation)

| Input | Pin | SHA256 | Status |
|---|---|---|---|
| DecisionBank shard 0 | fbeee677… | cc114a02…37fc | VERIFIED |
| DecisionBank shard 1 | fbeee677… | 58d1cbd0…51a3 | VERIFIED |
| DecisionBank shard 2 | fbeee677… | f2e73a85…7179 | VERIFIED |
| DecisionBank shard 3 | fbeee677… | 81f52d0e…1fde | VERIFIED |
| DecisionBank shard 4 | fbeee677… | 1a694f38…236e | VERIFIED |
| DecisionBank shard 5 | fbeee677… | f4802401…fa91 | VERIFIED |
| OpenDecisions JSONL | ff0b640b… | 78614972…2bfcda6 | VERIFIED |

Full hashes in `REALNL-DATA-RESULTS.json` (committed aggregate manifest).

## License filter (direct-GO allowlist, EXACT labels only)

Allowlist: `apache-2.0`, `mit`, `cc0-1.0`, `cc-by-4.0`, `cc-by-3.0`

| Metric | Count |
|---|---|
| Total rows scanned (6 shards) | 261,561 |
| **Allowed rows** | **72,509** (matches expected exactly) |
| apache-2.0 | 43,193 |
| mit | 12,564 |
| cc-by-4.0 | 12,564 |
| cc0-1.0 | 2,094 |
| cc-by-3.0 | 2,094 |
| Excluded labels | 23 distinct (all variants/unknown/NC/SA/research-only/other) |

## MED1 fix (external_disjoint.py v2)

Three-part fix, each proven load-bearing by regression tests that FAIL on unfixed code:

1. **Punctuation-insensitive secondary keys** (`_norm_no_punct`): strips non-alphanumeric
   non-whitespace before key hashing. Catches punctuation-only variants that
   punctuation-retaining `norm` keys miss.
2. **Concatenated guard-stream shingles**: A1 content parts (state + instructions +
   option_lines) concatenated in serialization order before shingle computation.
   Short individual texts collectively produce shingles. Schema metadata keys
   deliberately excluded to avoid cross-row pollution.
3. **Fail-closed insufficient-evidence quarantine**: rows with <12 isalpha tokens
   in the concatenated A1 content stream are quarantined (REVIEW_REQUIRED) instead
   of silently passing.

Regression verification (unfixed code → fixed code):
- Punctuation variant of short OD row: PASS (0 matches) → BLOCKED ✓
- Cross-text 12-alpha run (per-text shingles empty): PASS → BLOCKED via stream_shingle ✓
- Insufficient-evidence row: PASS (0 quarantined) → REVIEW_REQUIRED (quarantined) ✓

## OD-disjointness results (72,509 filtered rows vs 2,352 pinned OD rows)

| Channel | Matches |
|---|---|
| exact / exact_np | 0 / 0 |
| group / group_np | 0 / 0 |
| template / template_np | 0 / 0 |
| nongeneric_optionset / _np | 0 / 0 |
| generic_optionset / _np | 0 / 0 |
| shingle / stream_shingle | 0 / 0 |
| **Total blocking matches** | **0** |

- **Zero OD overlap detected** across all 12 channels.
- 54 rows quarantined fail-closed (insufficient short-text evidence, <12 isalpha
  tokens in A1 content stream). 2,063 additional rows co-quarantined via shared
  components. Total quarantined: 2,117. Unquarantined: 70,392.
- 35 generic optionsets in external data; 0 match OD (OD has 0 generic optionsets).
- Largest component: 27,085 rows (expected — shared templates within source
  datasets; cap=1.0 used for initial audit).
- Status: REVIEW_REQUIRED (due to fail-closed insufficient-evidence quarantine).

## T1024 training conversion feasibility (72,509 allowlist rows)

Layout: `[CLS] state [SEP] instructions [SEP] (option [SEP])*K [DECIDE]`
Tokenizer: prepare regex (`measure.tokenize`)

| Metric | Value |
|---|---|
| Rows evaluated | 72,509 |
| **Feasible (T≤1024, K≤8, target present)** | **62,081 (85.618%)** |
| Infeasible | 10,428 (14.382%) |
| — over T1024 | 1,678 |
| — over K_MAX=8 | 8,963 |
| — missing/invalid targets | 0 / 0 |
| Length: min / p50 / p95 / p99 / max / mean | 18 / 111 / 715 / 1,373 / 4,075 / 207.5 |

K distribution (allowlist rows): K=2: 28,827 | K=3: 3,013 | K=4: 11,809 | K=5: 8,684 |
K=6: 4,771 | K=7: 2,592 | K=8: 3,850 | K=9: 407 | K=10: 6,063 | K=11: 287 |
K=12: 223 | K=13: 163 | K=14: 84 | K=15: 35 | K=16: 1,701

**K>8 blocker:** 8,963 rows (12.4% of allowlist) exceed current K_MAX=8. Initial
training enforces K≤8 unless K16 is explicitly integrated (per lead ruling).
The 1,678 rows over T1024 need P1 truncation or exclusion (MED3 traceability).

## Conversion Report Additions (lead request, pipeline v4)

### target_origin Aggregates (72,509 allowlist rows)

| target_origin | Rows |
|---|---|
| 50% decider label (dataset, code or decider's teacher) + 50% Qwen3.8-27B | 66,227 |
| 50% Jeff 1.0 teachers (Qwen3.6-27B, Qwen3.5-122B-A10B) + 50% Qwen3.8-27B | 2,094 |
| 50% annotator distribution + 50% Qwen3.8-27B | 2,094 |
| 50% annotator fractions + 50% Qwen3.8-27B | 2,094 |
| **Distinct origins** | **4** |

### Exact Normalized Dedup

Punctuation-insensitive `exact_np` key dedup on 72,509 allowlist rows:

| Metric | Value |
|---|---|
| Input rows | 72,509 |
| Unique rows | 71,481 |
| Duplicates removed | 1,028 (1.418%) |

### Deterministic group_id-Disjoint Split (71,481 deduped rows)

No random row split. All rows sharing a `group_id` assigned to the same split.
Method: `BLAKE2b(pin:group_id) mod 10000` → train/val/test thresholds.

| Split | Rows | Groups | Row % |
|---|---|---|---|
| train | 57,191 | 45,218 | 80.009% |
| val | 7,281 | 5,689 | 10.186% |
| test | 7,009 | 5,578 | 9.805% |
| **Total** | **71,481** | **56,485** | **100%** |

### K≤8 Initial Training Subset (71,481 deduped rows)

| Step | Rows | Excluded | Reason |
|---|---|---|---|
| Allowlist (deduped) | 71,481 | — | — |
| K≤8 subset | 62,518 | 8,963 | K>8 pending K16 integration |
| K≤8 AND T≤1024 | **61,121** | 1,397 | sequence length > T1024 |
| **Initial training subset** | **61,121** | **10,360** | **85.507% of deduped allowlist** |

### Vocab Policy

- **External-only**: training vocab must be built from the approved external source.
- **OD-derived vocabs prohibited for training**: V34282 (from OD census) must never be used for training.

## Proven defects

1. **MED1** (fixed in this SHA): external disjointness fail-open on
   punctuation-variant near-duplicates of short rows. Three-part fix with
   regression tests proven load-bearing against unfixed code.
2. **K>8 rows in allowlist** (8,963 rows): exceed current model K_MAX=8.
   Not a code defect — architectural constraint. Requires K16 integration
   or row exclusion.
3. **54 insufficient-evidence rows**: too short for shingle-channel vetting.
   Fail-closed quarantined. Need reviewer disposition.

## Files

| Path | SHA256 | Description |
|---|---|---|
| `evals/od-measure/external_disjoint.py` | `ce11ea20…4d0be` | MED1-fixed disjointness audit v2 |
| `evals/od-measure/test_external_disjoint.py` | `5bb6824e…a0be` | 20 tests incl. 7 MED1 regression |
| `evals/od-measure/decisionbank_pipeline.py` | `3767245a…d747` | Unified converter + fail-closed validation + format.options() proof + full pipeline v4 |
| `evals/od-measure/test_decisionbank_pipeline.py` | `00e59b44…6e39` | 37 pipeline tests incl. converter/proof/validation tests |
| `evals/od-measure/REALNL-DATA-RESULTS.json` | `06c72843…b0c7a` | Aggregate results manifest v4 |
| `evals/phase0/.cache/realnl-data/pipeline-report-v4.json` | `9bf5595c…53ae` | Full pipeline v4 output (ignored cache) |

## Constraints honored

- No GPU used.
- No OD rows trained on. OD used only as disjointness reference (in memory).
- No raw OD/external data, row IDs/text, or converted datasets committed.
- Aggregate manifests and code only.
- All 180 tests pass (87 od-measure + 93 od-adapter, 11 cache-absent skips).
