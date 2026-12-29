# Line-3 V16645 Official score.py Eval Runner — CPU-Only Build & Test Status

**Seat:** `pod-eval-line3` · **Branch:** `rig/pod-eval-line3` · **Date:** 2026-12-29
**Authority:** seat mission (lead spawn 05:15:42Z) + `LINE3-EVAL-HARNESS-PREP.md` (sha `5c00124a…`, pod-scaling-ladder). **CPU-only prep. NO submit / GPU / Modal / promotion authority.**

## 1. What was built (all in this worktree, all CPU-tested)

The complete official eval path, adapted from the proven Line-2 official eval
(runner `2106308f…`, eval HEAD `b7456f4…`, ruling `a730b5af…`, canonical argv
`14063416…`) to the Line-3 arm. The mathematical path (A1 row format, emission
format, aggregation math, adapter mapping, scorer) is **verbatim identical** to
Line-2 — only identity pins and architecture context change.

| File | Role |
|---|---|
| `tools/line3_eval_common.py` | Single source of truth for Line-3 pins (vocab `2bdb3d88…` V=16645, role `87aad0be…`, arm meta `6fa38c6d…`, tokenizer `27f45e0d…`, formatter pins, score.py `478d14ae…`, emission format `M5LPEMIT1`) |
| `evals/od-adapter/format_nl1.py` | NL1/A1 formatter, byte-exact at pinned SHA `5c6c70fe…` (same file the Line-2 official eval used; was absent from rig/main) |
| `tools/line3_eval_pack.py` | Eval pack builder: fail-closed row math verbatim from Line-2; exact 4-file pack (`meta.json`, byte-verbatim `vocab.json`, `{split}_tokens.bin` uint16-LE PAD-right, `{split}_len.bin` int32-LE); probe pack + row map outside pack dir; aggregate-only 0600/O_EXCL reports; derived disclosure label |
| `tools/line3_lm_gold_aggregate.py` | Emission → predictions aggregator: `M5LPEMIT1` parser + float64 fixed-order MEAN/SUM + subtract-max softmax + verbatim adapter mapping (noul `[true,false]`→`["no","yes"]` swap); pack SHAs via argv enforced in every mode; pack-dir purity gate (exactly 4 files); valid-region UNK count enforced 0; 3 prediction files (official MEAN/description + 2 labeled sensitivities) |
| `tools/line3_synthetic_fixture.py` | Synthetic fixture: OD-format items (choice/noul/score × easy/standard/judge/hard, `syn3-*` ids, **no real OD content**), 0-UNK word-level vocab + arm meta + tokenizer module, and a deterministic synthetic `M5LPEMIT1` emission writer (hash-derived fp32 log-probs, optional gold bonus) that stands in for the CUDA runner on CPU |
| `tools/line3_score_driver.py` | The **only** invoker of unmodified `score.py` (`478d14ae…` SHA-verified fail-closed before every run); aggregate-only report |
| `tools/test_line3_*.py` (4 suites) | 68 CPU tests, all PASS (see §4) |

## 2. Line-3 identity (verified on disk by `test_line3_eval_pack.py::Line3PinTest`)

| Artifact | SHA-256 | Status |
|---|---|---|
| Line-3 vocab (V=16645) | `2bdb3d883edcf047974ef3081678ca983a14327c6a3a5770ff80c5703698679c` | RECEIVED, pin verifies |
| Line-3 role image | `87aad0be8a3be488e8333f13ec080a2eaf4350ae6e4a7d21dd7c823c91571b57` | RECEIVED, pin verifies |
| Line-3 arm meta (train pack, T=1024) | `6fa38c6deb13d0c7114476c4c3f93f85eab9c77705dc59507ec3b04ecde1eb79` | RECEIVED, pin verifies |
| Tokenizer module | `27f45e0d171a3bc4d7de115dc02edefc885ccd035357b217725a767bc6d7f7d8` | same module as Line-2, pin verifies |
| format.py / format_nl1.py / adapter.py | `f043c57c…` / `5c6c70fe…` / `d132442d…` | byte-identical to Line-2 eval HEAD |
| score.py (unmodified) | `478d14ae7a779c72e0dcd6c3225a3462e24faa8d7e8092afb0d6422ff84e4377` | pin verifies; hashed, never modified |
| Architecture context | d512/H16/L4/ff2048, params 31,540,736 (canary `b67d768b`), eval FP32 B=1 lm_mode 1 | recorded; dims arrive via runner argv (runner `2106308f` is dimension-agnostic) |

**Deliberately NOT hardcoded (fail-closed argv inputs — no invented pins):** eval T
(OD census on the Line-3 vocab pending, PREP §2), eval item list (census output;
real mode requires `--items`), full-population expectations (real mode reports
*derived* aggregates), Line-3 checkpoint (baseline job `927bd63f` running),
lead ruling/GO. Strict no-truncation is enforced structurally: over-T rows abort
before any write; argv T, pack meta T, token-array T, and max valid len must agree.

## 3. Draft device-run argv (NOT submitted; for the future lead GO)

Adapted from the Line-2 canonical argv (`14063416…`) per PREP §3; eval T and seed
remain TBD (census + lead):

```
--lm-gold-eval --split odreal --checkpoint <line3-checkpoint> \
  --d-model 512 --n-heads 16 --n-layers 4 --d-ff 2048 \
  --seed <TBD> --compute-dtype fp32 --batch-size 1 \
  --max-rows 0 --max-seconds <TBD> \
  --emit-out emission.bin --emit-out-local <line3-eval-dir>/official-T<TBD>-emission.bin \
  --expect-vocab-sha 2bdb3d883edcf047974ef3081678ca983a14327c6a3a5770ff80c5703698679c \
  --expect-role-sha 87aad0be8a3be488e8333f13ec080a2eaf4350ae6e4a7d21dd7c823c91571b57 \
  --expect-unk 1 --expect-rows <census-TBD>
```

Then: `line3_lm_gold_aggregate.py` (pack SHAs from the built pack, `--eval-T`,
`--expect-*` from the census row map) → `line3_score_driver.py` on
`predictions_official_mean_description.jsonl`.

**Prerequisites before any real run (from PREP §6, unchanged):** Line-3 baseline
checkpoint complete · OD census on Line-3 vocab → eval T · pad-invariance probe
(if eval T > 1024; pack-level probe pattern is implemented and tested in
`test_line3_e2e.py::test_pad_probe_pattern_two_T_values`) · pack + aggregator at
eval T · row map outside `data/` · consolidated review · lead exact eval-only GO.

## 4. Test evidence (CPU-only, hermetic tempdirs, no real OD)

| Suite | Tests | Result |
|---|---:|---|
| `tools/test_line3_eval_pack.py` | 20 | PASS |
| `tools/test_line3_lm_gold_aggregate.py` | 21 | PASS |
| `tools/test_line3_synthetic_fixture.py` | 18 | PASS |
| `tools/test_line3_e2e.py` | 9 | PASS |
| **Total** | **68** | **PASS** |

Coverage highlights: Line-3 pins verify on disk · strict-T/over-T abort writes
nothing · exact 4-file pack + meta contract + PAD-right + 0700/0600 · UNK gates
(ID 1 vs count 0) · emission parser fail-closed (magic/truncation/size/order/
non-finite/duplicates/gaps) · aggregation math matches an independent mirror
exactly · noul adapter swap · pack SHA + purity gates · T cross-checks ·
row↔item mapping cross-check · evidence-class labeling (synthetic can never be
canonical) · full chain fixture→pack→emission→aggregate→score.py with metrics ·
pad-probe pattern at two T values with bit-identical valid prefixes · negative
controls · score.py pin gate · no `jb16-`/real-OD content in any artifact.

End-to-end smoke (synthetic, gold-bonus model): 12 items → pack T=128 (335
positions) → emission 4037 bytes → aggregate → score.py: Capability 99.16
(I 99.72 / C 98.60), 12/12 predicted. **Synthetic metrics are path smoke only —
not Line-3 quality evidence.**

## 5. Hard invariants honored

- score.py unmodified (`478d14ae…` verified before every invocation; eval-only)
- No real OD rows read/generated/embedded by the fixture or tests; OD source is
  only ever an eval-only `--items`/`--source` input in real mode (SHA-pinned)
- No GPU, no Modal ($0.00), no pool submit, no promotion; `official_eval_authorized`
  is false in every report
- All outputs 0600 O_EXCL, dirs 0700; evidence root `private/pod-eval-line3-evidence`
- No GO-JSON/SHA-manifest/frozen-root wrapper frameworks — plain tools + unit tests

## 6. Additive correction — authoritative e2e smoke run (2026-12-29)

*Filed per lead review `private/lead-line3-eval-review-v1/REVIEW-RESULT.md` item 6.
Additive only: the §4 smoke paragraph above and `SUMMARY.json` are preserved
unmodified (SUMMARY.json sha `a54ed59bd0ad7d69b20b4df0779e5d7b5ec3dc98df7264ddae27fe5fbe2c6bc7`).*

§4's closing smoke paragraph (12 items → pack T=128 → 335 positions → 4037-byte
emission, Capability 99.16) describes an earlier draft smoke whose artifacts were
superseded before evidence filing; it is retained verbatim above as the original.
The **authoritative filed run** is the one recorded in `SUMMARY.json` and
`private/pod-eval-line3-evidence/e2e-smoke/` (all SHAs below re-verified on disk):

| Field | Authoritative (filed) | Stale §4 draft text |
|---|---|---|
| items | 24 (8 choice / 8 noul / 8 score, seed 20261229) | 12 |
| pack eval T | 256 | 128 |
| predicted positions | 685 | 335 |
| emission bytes | 8,237 (sha `a9c6a111…`) | 4,037 |
| score.py metrics | I 98.366047 / C 96.855652 / Cal 95.345257, 24/24 predicted, report sha `404d3164…`, verdict PASS__SCORED | Capability 99.16 (I 99.72 / C 98.60), 12/12 |

Authoritative artifact SHAs: items.jsonl `d23fbeaa71dda0163da5b75239b5819f5da016d27708a768f2caba6923db750b`,
emission.bin `a9c6a111f3eabd8482d4fd48b430cde1b35d7c94c01508a2431927e9c4ce0228`,
score report `404d3164e3803ad7591fba7ac45df81450c16010570b49ce589daa692060c1d9`;
agg_report.json enforced expectations rows=24 / positions=685 / emission_bytes=8237
/ eval_T=256 (argv `--expect-*`). Both runs are synthetic path smoke only — not
Line-3 quality evidence; `evidence_class` remains `synthetic` /
`non_official_synthetic`. Machine-readable copy:
`private/pod-eval-line3-evidence/line3-eval-prep/CORRECTION-spec-summary-smoke.json`.

## 7. Additive appendix — lead review b757592c85fa deviations (2026-12-29)

Review `b757592c85fa` (`private/lead-line3-eval-review-v2/REVIEW-RESULT.md`):
CPU prep PASS_WITH_DEVIATIONS; runner/census/V16645/layout/default-off identity
replay PASS; census-derived probe superset ACCEPTED. This appendix files the
four deviation closures additively (all originals untouched, SHAs preserved):

1. **Exact probe row IDs + count filed** —
   `line3-eval-prep/probe_row_map_T1752.json` (sha `b668b662…`): **116**
   canonical row indices = 84 over-T1024 rows + first 32 pinned rows; unique
   longest row 825 already inside the over-T set
   (`longest_row_added_by_selection=false` — count DERIVED, not hardcoded).
   Derived totals: 106,521 predicted positions, 1,278,269 expected emission
   bytes, 16,138 beyond-T positions. Probe pack built at T=1752
   (`probe-pack-T1752/`, report sha `3f2464a3…`). Row IDs are canonical
   `original_row_index` values; raw OD item IDs excluded per the row-map
   contract (id-list sha `8476c2a6…` pins index→item identity). Cross-checked
   by independent recomputation in `tools/line3_eval_argv_plan.py`.
2. **Standalone argv plan filed (DO NOT SUBMIT)** —
   `line3-eval-prep/eval_argv_plan.json` (sha `31a24db9…`): full-2311 + probe
   argv with all pins (direct-binary and colab-wrapper forms), aggregation +
   scoring argv, expected markers, placeholders legend for lead-GO pins.
3. **Stale nested TBD notes corrected additively** — corrections filed in
   `eval_argv_plan.json` §`stale_note_corrections` for the five SHA-cited
   reports; report templates (`line3_eval_common.py` `LINE3_RUN_CONTEXT`,
   `line3_eval_pack.py` `eval_T_note`/help, `line3_lm_gold_aggregate.py` help)
   now emit corrected notes (census candidate eval T=1752; seed remains
   lead-GO-pinned, verified still valid). §3's `<census-TBD>` placeholders are
   resolved: eval T=1752, `--expect-rows 2311`; `--seed` / `--max-seconds`
   remain lead-GO pins.
4. **Invocation-dependent test counts named exactly** —
   `eval_argv_plan.json` §`test_invocation_disclosure`: `lm_line3_v16645`
   default run = **36** checks, `--emit-sample` = **50** (the PREP-SUMMARY flat
   `50` was this invocation), `--write-checkpoint` = **38**; preserved suites
   128 / 33 / 21,589,898 / 36 per their codified invocations in
   `tools/test_lm_line3_host_proofs.py`.

**Structural finding (lead ruling required):** the draft probe plan "T_low=1024
with the over-T rows in the pack" is **infeasible** under the no-truncation
invariant — empirical abort `PACK_BUILD_ABORT category=over_T_strict
row_index=122` (rc=2, nothing written; proof
`line3-eval-prep/probe-T1024-infeasibility-proof.json` sha `04ee2f89…`, log sha
`7aecccbf…`): `emit_row_at_t` raises `over_T_strict` for valid_len > eval_T and
the runner has no `--seq-len` flag (truncation impossible by construction,
pre-registration R3). Line-2 as executed probed **T1683 vs T4096** (both ≥ max
valid len of the 107 probe rows; BIT_IDENTICAL 93,368/93,368). Feasible
realization of the accepted 116-row superset: probe at **T=1752 vs a
lead-pinned larger T_high** (proposals: 2048 conservative / 4096 Line-2-matched;
capacity ceiling T≤11,585 verified; device memory not host-verified). See
`eval_argv_plan.json` §`feasible_probe_options`. GPU_EVAL_PENDING unchanged: no
checkpoint/GPU/Modal/submit before 927bd63f identity + separate exact GO.

## 8. Additive appendix — CUDA gate addendum febf4ec6 (2026-12-29)

Lead addendum `febf4ec6…` (`private/lead-line3-eval-review-v2/ADDENDUM-CUDA-GATE.md`,
supplements review `b757592c…`): **additional mandatory gate before any pad-probe
or official eval submit** — target-compile the R6 CUDA path (`model.cu
eval_lm_gold_logprobs` + the `lm_gold_eval` device target) with nvcc for the
actual Colab/device target, then pass a device emission smoke proving the
`M5LPEMIT1` format and a known-answer logprob. This is **in addition to**
terminal 927bd63f checkpoint identity, the filed exact probe row IDs/argv
artifacts, and a separate exact lead GO. **No GPU compile/smoke is authorized
now.**

Gate prep filed CPU-only: `line3-eval-prep/CUDA-GATE-PREP.json` (sha `bf867492…`)
with the exact target-compile spec (CMakeLists `018a1a57…`: `model_impl` STATIC
from `src/model.cu` `276eda2b…`, separable compilation, `-O3 --use_fast_math`,
CUDA 17; `lm_gold_eval` from `src/lm_gold_eval.cpp` `fcc9f8d5…`; Colab T4 build
`cmake -B build -S . -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
&& cmake --build build -j$(nproc)` per `colab_run.py` `e335391c…`, arch map
{T4:75, L4:89, A100:80, H100:90}), the host-computed known-answer reference kit
(`cuda-gate-emit-sample-reference.bin` `a29d7bf9…`, 9 records / 125 B from
`lm_gold_eval_cpu_test --emit-sample`; `cuda-gate-emit-sample-v16645-reference.bin`
`17bb2354…`, 11 records / 149 B; R6-pinned `lm_head::reference` CE/loss values),
device smoke pass conditions, and the GO-packet doc-correction item
(scaling-ladder note `b6208fce…` §5/§7 wording: "e014d34 model + verbatim
2106308f emission driver (`lm_emit.h`/`lm_gold_eval.cpp`); R6 added" — recorded
for the packet assembler, not edited here, and per the addendum must not trigger
another review round by itself). Full-model device logprob known-answers are not
host-computable (no CPU fallback by design) — lead pins the known-answer
fixture/values at the exact GO.

## 9. Additive appendix — design ruling 96c7cd79 conformance (2026-12-29)

Lead design ruling `96c7cd79…` (`private/lead-line3-eval-review-v2/ADDENDUM-PROBE-AND-DEVICE-SMOKE.md`,
supplements `b757592c…` + `febf4ec6…`; design only, no GPU/GO). Conformance filed in
`line3-eval-prep/DESIGN-RULING-96c7cd79-CONFORMANCE.json` (sha `1de97b37…`, all input pins
verified fail-closed):

- **Probe design as ruled**: filed 116-row set exactly; **T_low=1752** (minimum feasible strict
  length; literal 1024 infeasible per proof `04ee2f89…`); **T_high=2048 primary** — pack built
  CPU-only (`probe-pack-T2048/`, report sha `767cd8ef…`, row map `097ec590…`, membership
  re-verified identical to the T1752 arm; `odreal_len.bin` SHA identical across arms, only PAD
  width differs); **4096 optional stress only, not authorized, not built**. Comparator: record-wise
  shared valid-position `gold_lp` bit-identity after original-row-index remap; expected emission
  **1,278,269 B = 17+12×106,521 at both arms** (T-independent record count; byte-identical
  emissions expected). `LINE3_T1752_EXTRAPOLATION_DISCLOSED` retained, with the ruling caveat
  that 1752→2048 proves right-padding/RoPE invariance at/above eval T, not 1024→1752 quality.
  Ruled-arm run/aggregation argv (direct-binary + Colab wrapper, all pins) filed in the
  conformance artifact.
- **Device-smoke framework as ruled** — GO order: 927bd63f checkpoint identity → nvcc sm_75
  compile of R6 `model.cu` + `lm_gold_eval` → minimal device smoke → pad probe → separate
  official-eval GO. **F1** (real-ckpt format + determinism: M5LPEMIT1 validation, EMIT_OK,
  emission SHA-256, bit-identical re-run; tiny pinned pack GO-pinned). **F2** (synthetic pinned
  checkpoint, host-reference/analytic known-answer, lp=-CE, tolerance GO-pinned, candidate
  rtol=1e-5/atol=1e-6 vs `-O3 --use_fast_math`): format refs `a29d7bf9…`/`17bb2354…` recorded as
  NOT satisfying F2. F2 design analysis filed: emission path is device-only
  (`forward_lm_head_chunks` → fp32 CE → host `ce_to_gold_lp` negation); host reference path is
  `lm_head::reference(H,…)` on given final hidden states (fixed-order float, proven vs the
  double-precision reference) + `ce_to_gold_lp`; proposed fixture = zeroed-trunk synthetic
  checkpoint with known embeddings/ln_final so H is host-computable — marked DESIGN PROPOSAL,
  not host-proven (residual wiring verified only at nvcc compile/smoke); open GO items listed
  (fixture SHA, synthetic checkpoint identity binding, tolerance, F1 pack choice, exact argv).

## 10. Additive appendix — F2 fixture + F1 pack + GO packet proposal (2026-12-29)

Per lead directive (checkpoint PASS review `3e692f64…`): materialized CPU-only
under `line3-eval-prep/go-packet-prep/` (all pins verified fail-closed, O_EXCL
0600/0700), tools `line3_f2_fixture.py` + `lm_f2_host_reference.cpp` (+ 8 tests):

- **F2 zeroed-trunk fixture materialized**: tiny synthetic pack (4 rows, V=48,
  T=256, d16/H2/L3/ff32 — exercises both SSM and full-attention branches) +
  production-`encode_checkpoint` zeroed-trunk checkpoint sha `96541b36…`
  (identity `54cf6b30…` bound to the synthetic pack's role/vocab SHAs,
  num_params 10,064) + host-expected M5LPEMIT1 emission sha `4997b506…`
  (108 positions, 1,313 B = 17+12×108, loss 3.894339). Zeroed-trunk analytic-H
  claim verified at kernel level (rmsnorm w=0→0, no-bias matmul, SSM scan
  A=b=c=D=0→0, residuals x+0=x) and the host H computed with the mirrored
  fixed-order tree reduction; expected logprobs via production `lm_head`
  primitives (`logits_row`/`log_sum_exp`/`label_valid`) + `EmissionBuffer`.
- **Double-precision / finite-diff replay** (`f2_replay_report.json` sha
  `7a285b4e…`): payload patterns + zeroed trunk independently re-verified in
  Python; float64 recomputation agrees with the host float reference at max
  rel diff **9.4e-08** (max abs 3.6e-07); production `lm_head::reference` loss
  cross-check agrees (3.894339); central finite-difference replay of the
  CE/softmax/head wiring: max |fd−analytic| 5.0e-09 (dCE/dlogit) and 7.2e-11
  (dCE/dh). Re-running the pipeline reproduces every F2 SHA bit-identically.
- **Tolerance proposal**: rtol **1e-5** / atol **7.2e-6** = max(ruling candidate
  1e-5/1e-6, 20× measured host float-vs-double gap), covering device rsqrtf +
  `-O3 --use_fast_math`; final tolerance GO-pinned.
- **F1 tiny pack materialized**: first 8 canonical rows at T=256, real-arm bound
  (vocab `2bdb3d88…`/role `87aad0be…` verified), report sha `5e788d79…`,
  958 positions / 11,513 B expected; exact direct-binary + Colab-wrapper argv
  against the real checkpoint (sha `5a2e5840…`, identity `db2c8b7d…`,
  never run here) with determinism = bit-identical re-run.
- **GO-PACKET-PROPOSAL.json** sha `e2a7be0e…`: all gates in order (G0 ckpt
  identity PASS per review `3e692f64…` → G1 nvcc sm_75 compile → G2a F1 →
  G2b F2 → G3 pad probe 1752 vs 2048 → G4 official eval/scoring), every pin,
  exact argv, expected markers, replay stats, tolerance proposal, and open GO
  items (seed proposal 42, caps, final tolerance, fixture confirmation at GO
  HEAD, device-H equality smoke gate). NO GPU/submit; device-H equality
  remains a smoke gate.
