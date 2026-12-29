# READINESS-REPORT — Line-3 V16645 official score.py eval runner (CPU prep)

**Seat:** `pod-eval-line3` · **Branch:** `rig/pod-eval-line3` · **Date:** 2026-12-29
**Assignment:** lead brief `private/lead-parallel-prep-20261229/EVAL-RUNNER-BRIEF.md` SHA `ed3710e11c60ec11c229f30b71698bffb1b102f9f7f5eb6a675881f678c7d9e7`
**Verdict: PASS (CPU prep complete) — GPU_EVAL_PENDING.** No model-forward eval is claimed from host tests; the CUDA forward pass, real checkpoint eval, and pad probes remain GPU-only gates requiring a separate exact lead GO after job `927bd63f` completes.

## 1. Fresh aggregate OD census (brief item 1) — PASS

Tool: `tools/line3_od_census.py` (aggregate-only outputs; score.py rehashed before/after; no raw OD text/IDs in reports).

| Result | Value |
|---|---|
| Canonical scored set | 2,311 items — `real_items.jsonl` SHA `f2882f26…` (brief pin verified), id-list SHA `8476c2a6…`, subset+order proven vs the SHA-pinned 2,352-row source `78614972…` |
| Max valid len (strict longest-row) | **1752** at original row index **825** (unique) |
| Length stats (canonical) | min 46 / p50 266 / mean 368.5 / p90 817 / p99 1265 / max 1752 |
| Predicted positions | **849,255** (description 137,421 / full-line 168,214) |
| UNK (valid region + description gold) | **0 / 0** (byte fallback confirmed empirically) |
| Rows over trained T=1024 | **84** (16,138 positions beyond) → extrapolation disclosure **LINE3_T1752_EXTRAPOLATION_DISCLOSED** |
| Capacity ceiling (T²·H·B < INT_MAX, H=16 B=1) | **T ≤ 11,585** (11585²·16 = 2,147,395,600 < 2³¹−1; 11586²·16 exceeds) |
| **Candidate eval-T ruling** | **T = 1752** (strict longest-row, within ceiling; lead confirms at GO) |
| Full-source picture (2,352 rows) | max 2,232; 124 rows over T1024; 2 rows fail A1 guards (aggregate counts only) |
| Census report SHA | `d3a836a6276f001ebe130be3d1708d66f28e986aa55c8326044a43828736b1d6` |

All 2,311 canonical rows pass every fail-closed A1 guard under the final V16645 tokenizer (state guard, reference mask, intersection mask, piece spans, option spans, span scorability).

## 2. Actual pack + aggregator (brief item 2) — PASS

- **Real 4-file eval pack built at the censused T=1752** from the canonical 2,311 items (real mode, all pins verified: vocab `2bdb3d88…` byte-verbatim, arm meta `6fa38c6d…`, tokenizer `27f45e0d…`, formatter pins, items SHA `f2882f26…` enforced via `--items-sha256`, source cross-check vs `78614972…`):
  - `meta.json` `3e83e015e976a8c89e82e602c8320a22e2b309105baedc7f203b467f7e1ca1e4b`
  - `odreal_tokens.bin` `7388ed4df1b512353c1811757dc4bb456123e1546a5dc341af0e190537d68f55` (8,097,744 B = 2311·1752·2, uint16-LE PAD-right)
  - `odreal_len.bin` `f0cc18ffe4e4f451b45ba623e0aaa87ac93b831e85d857fe3ff2413709876ddd`
  - `vocab.json` `2bdb3d88…` (byte-verbatim)
  - pack report SHA `31cb18b40261a236cf9bf23d6e29067edd38ebd7ffdc9061e9c5c4c9e6cc4818`; exactly 4 files, dir 0700, files 0600 O_EXCL
- **Real-pack aggregation scale proof**: synthetic emission (10,191,077 B = 17+12·849,255, SHA `232d8c4e…`) over the real pack → aggregator with pins enforced + `--source` cross-check + `--expect-rows 2311 --expect-positions 849255 --expect-emission-bytes 10191077` → **AGGREGATE_OK** (2,311 rows / 849,255 positions, `non_official_synthetic`, NOT scored). Predictions SHAs: official `3dabce85…`, sensitivities `3787a2e6…` / `93052aaa…`.
- Contract tests (brief item 2 list): U+2028/U+2029 physical-newline JSONL, PAD-right padding, pack row order == item order, K-scaled probability-sum tolerance vs unmodified score.py (K=2..8 pass; out-of-tolerance rejected), missing rows / extra emission rows / magic-marker mismatch / count-marker mismatch all fail closed — `tools/test_line3_eval_contract.py` 8/8 PASS.

## 3. Actual runner port (brief item 3) — PASS (host-proven; CUDA forward = GPU_EVAL_PENDING)

**Port:** eval HEAD = `src/` taken verbatim from the **e014d34 training HEAD** (the checkpoint producer of job 927bd63f — NOT the diverged runner lineage, whose model.h/model.cu removed FP16 and slimmed model.cu; that incompatibility was identified and avoided) + preserved `src/lm_emit.h` + `src/lm_gold_eval.cpp` (2106308f, verbatim) + the R6 primitive additions (`lm_emit_gold_logprobs` default-0 field, `LmGoldLogprobResult`, `eval_lm_gold_logprobs` virtual + CudaModel override) 3-way-merged onto e014d34's model.h/model.cu (model.h diff vs e014d34 = exactly the 3 R6 additions) + Colab/Modal emission-collection path merged onto e014d34's colab_run.py/modal_run.py (0-conflict 3-way merge for colab; 3 conflicts resolved keeping both lineages' features for modal) + CMakeLists `lm_gold_eval` target.

**Proofs (all host, plain g++):**
- Preserved host suites PASS against the ported src/: `lm_emit_cpu_test` **128 checks**, `lm_gold_eval_cpu_test` **33**, `lm_layout_cpu_test` **21,589,898**, `lm_bridge_cpu_test` **36** — including their original default-off base-identity SHA pins.
- NEW `tools/lm_line3_v16645_cpu_test.cpp` **50 checks**: LAYOUT-PROOF pins reproduced exactly (decision **23,018,496** / LM **31,540,736** / off_lm_head **23,018,496** / head floats **8,522,240**); production checkpoint encode→decode round-trip for **both** contexts (header magic/len/identity/num_params/payload/total-size; fail-closed on num_params mismatch, payload-size mismatch, cross-context); `lm_emit_gold_logprobs` default-off == 0.
- **Default-off byte identity vs clean e014d34 PROVEN**: the same probe built against a git-archive of clean e014d34 src/ and against the ported src/ prints **byte-identical DIGEST lines** (layout_lm `b6e67f91…`, layout_dec `a126fdd8…`, init_lm `6572b139…`, init_dec `1dd9be0d…`, ckpt_lm `2fd0da60…`, ckpt_dec `ed5ee398…`, identity `db2c8b7d…`).
- Cross-language emission pin: probe `--emit-sample` M5LPEMIT1 file parses in Python value-for-value (fp32-exact).
- Production checkpoint cross-language pin: probe `--write-checkpoint` (production `encode_checkpoint`, LM V16645 context, 126,163,036 B = 92+31,540,736·4, mode 0600) → independent Python header decode verifies identity `db2c8b7d…` == `checkpoint_identity(87aad0be…, 2bdb3d88…)`, num_params 31,540,736.
- Colab render suite **45/45 PASS** with **e014d34 as the byte-identity base** (suite BASE adapted from 9700b8d to e014d34 for this port); default train run-command and RUNNER_TEMPLATE byte-identical to e014d34 (direct check in `test_lm_line3_host_proofs.py`).
- Automated driver: `tools/test_lm_line3_host_proofs.py` **6/6 PASS** (runs all of the above reproducibly).

**Deviation (recorded, not a defect):** `src/model.cu`'s R6 `eval_lm_gold_logprobs` CUDA override is ported but **not compiled here** (no nvcc on this host) — it is coherent with the ported model.h and the preserved driver, but device compilation/execution remains a GPU-only gate. No mock is substituted: every host-provable claim above is genuinely executed.

## 4. Synthetic end-to-end fixture (brief item 4) — PASS

`tools/test_line3_realvocab_e2e.py` **4/4 PASS**: synthetic OD-format items (syn3-*, zero real OD) → pack built with the **real pinned V16645 vocab/arm meta/tokenizer** (guards pass under the real char-BPE tokenizer, 0 UNK via byte fallback) → production checkpoint encode/decode cross-language pin → deterministic synthetic emission → aggregation with **pins enforced** (aggregator loads+verifies the pinned arm itself; `arm_pin_mode="SHA-pinned line3 arm pack (read-only)"`) → unmodified score.py on **synthetic** predictions+data (path smoke; intelligence > 0 with gold bonus). Evidence classes: `non_official_synthetic` everywhere; `official_eval_authorized=false`.

**Exact remote eval argv + pad-probe plan filed (DO NOT SUBMIT)** — `test_04_exact_remote_argv_and_pad_probe_plan` writes `remote_argv_plan.json`: argv with `--d-model 512 --n-heads 16 --n-layers 4 --d-ff 2048 --compute-dtype fp32 --batch-size 1 --expect-vocab-sha 2bdb3d88… --expect-role-sha 87aad0be… --expect-unk 1 --expect-rows 2311`, expected markers (params=31,540,736, emission bytes 10,191,077), and the pad-invariance probe plan (T_low=1024, T_high=1752, selection = 84 over-T1024 rows + first 32 + longest row 825 if absent — census-derived count, Line-2 pattern was 107; pass condition = shared valid-position bit identity after row-index remapping).

## 5. Test totals

- Python suites: **131 tests PASS** (eval_pack 20, lm_gold_aggregate 21, synthetic_fixture 18, e2e 9, eval_contract 8, realvocab_e2e 4, host_proofs 6, colab render 45)
- C++ host suites: **128 + 33 + 21,589,898 + 36 + 50 checks PASS**
- Census + real pack + real-pack aggregation: executed, evidence filed

## 6. Remaining GPU-only gates (GPU_EVAL_PENDING)

1. Job `927bd63f` completion + checkpoint collection (lead-owned)
2. Lead confirms exact eval T (candidate 1752) + seed + caps in an exact eval-only GO
3. Device build of `lm_gold_eval` (nvcc) + pad-invariance probe at T_low=1024 / T_high=1752 (bit-identity condition)
4. Official emission → aggregator → unmodified score.py on the real canonical set (this report claims none of these)

## 7. Invariants

score.py unmodified (`478d14ae…` rehashed before/after every run) · OD strictly eval-only (census/pack read the SHA-pinned source; reports aggregate-only; score.py never invoked on real OD items in this prep) · no GPU/Modal ($0.00)/submit/promotion · evidence `private/pod-eval-line3-evidence/line3-eval-prep/` 0700/0600 O_EXCL · no GO-JSON/SHA-manifest wrapper frameworks · `wt/lead-line3-baseline-v1` and active-job artifacts untouched.

**Evidence root:** `private/pod-eval-line3-evidence/line3-eval-prep/` — `PREP-SUMMARY.json` (SHA `53c1b10d…`), `census_report.json` (`d3a836a6…`), `pack_report_T1752.json` (`31cb18b4…`), `pack-T1752/` (4 files), `realpack_*` (scale proof), plus per-suite logs under `private/pod-eval-line3-evidence/`.
