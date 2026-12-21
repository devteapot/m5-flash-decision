# Gate-B gap responses (pod-data, 2026-12-21)

> **CORRECTION (2026-12-21 ~19:40Z, per lead 19:40:01Z):** Section 4 below
> previously cited a lead verdict ("CC BY-SA blocked for training") that was
> **never issued**. I misread shorthand in lead's 19:37Z peer message as a
> verdict. Lead's actual stance: **deferral pending per-item review**; license
> calls are strict-gate and ambiguous → **user decision**. No verdict is
> presumed anywhere in this package. Section 4 is retained unedited below per
> append-only policy and is **superseded by this correction**. The commit
> message of 4923417 repeated the mis-citation; this correction supersedes it
> as well. — pod-data
>
> **Update (same day, later):** the user has now issued the license ruling —
> see **section 5** below. The deferral stance recorded above was accurate
> until that ruling; section 5 is the authoritative license record.
>
> **Authority update (lead, same day):** `6284c1e` accepted. The *substance*
> of section 4 (CC BY-SA = eval-only, no training/publication) is authorized
> by the **user ruling recorded in section 5** — cite section 5 as section
> 4's authority. The "lead decision 19:37Z" attribution in the section 4
> heading remains incorrect (never issued). Permissive-subset training still
> requires per-item review + Gate-C probe.

Responds to lead's gap list (peer msg 19:37Z): noul mapping, ckpt shape,
budget, license verdicts. Additive evidence file — `measure.py` and
`results.json` are untouched (reviewer GO @ c050cc4 was hash-specific and
included "re-run reproduces results.json exactly").

## 1. noul mapping (adapter spec — exact, measured)

Measured on all 586 noul rows of the pinned cache (reproduce:
`python3 -c` aggregate over `question.type=="noul"` — command in git history
of this file's commit):

- labels (ordered): `("no", "yes")` on **586/586** rows
- `question.criteria` keys: `("false", "true")` on **586/586** rows
- predict_letters.py `options()` emits prompt options in order
  **[true (letter A), false (letter B)]**

**Mapping rule for the eval adapter** (model [DECIDE] probs over prompt
options → score.py `probs` object keyed by labels):

```
P(label="yes") = P(option A = "true")
P(label="no")  = P(option B = "false") = 1 - P("yes")
probs = {"no": P(B), "yes": P(A)}
```

This matches score.py's `normalized()` (omitted `no` synthesized as
1 − P(yes)); we emit both keys explicitly. Score-type rows need no mapping:
options are enumerated `str(i)` and labels are the same stringified integers
(all 588 score rows have integer `expected`; labels begin `("0","1")`).
Choice rows need no mapping: `len(options()) == len(labels)` on all rows
(measured, results.json M8).

**Omitted target_probs keys (6 rows — reviewer-2 observation, addressed):**
measured on the pinned cache: exactly 6 rows (all `score` type, all
`calibration_gen` family) omit label `'3'` from `target_probs`
(disclosed in results.json M8 as `target_probs_omitted_label_keys_rows: 6`).
**Adapter rule**: follow the pinned score.py convention —
`target.get(label, 0.0)`, i.e. an omitted label is treated as **0.0 on the
target side** (TVD/calibration computations); the pinned rows are **not
repaired or rejected** (phase-0 REPORT §4 caveat); predictions still cover
every label. This affects only the 129 calibration rows' target side, never
the prediction side.

## 2. Checkpoint shape (from src/model.cu parameter layout, exact)

`num_params = 1,050,752 + 128·V` (d=128, ff=512, L=4, k_max=8; per layer
2d + 4d² + 3d·ff = 262,400; ×4 layers + ln_final 128 + head 128·8).
Cross-validated against the independently computed figure in
`m5-external-data`'s gate-b-plan (1,050,752 non-embedding). Float32
checkpoint = 4 bytes/param. V enters ONLY via tok_emb [V, 128].

| V | total params | ckpt size (f32) | occurrence OOV (OD, measured) |
|---|---|---|---|
| 180 (phase-1) | 1,073,792 | 4.30 MB | n/a (own vocab) |
| 4,096 | 1,575,040 | 6.30 MB | 0.1045 |
| 8,192 | 2,099,328 | 8.40 MB | 0.0607 |
| 16,384 | 3,147,904 | 12.59 MB | 0.0281 |
| 34,273 (full OD coverage) | 5,437,696 | 21.75 MB | 0.0 |

T enters via activation memory/attention window, not parameter count
(RoPE, no position embedding table). K_MAX=8 head is fixed.

## 3. Budget (estimates, labeled as such)

- **Measured**: p1-ref seed 22 (T=256, batch 16, T4): step 1300 at 180.7s
  → ~0.139 s/step → 38400 steps ≈ 5,340s ≈ **1.5 GPU-h per full run**.
- **OpenDecisions eval (inference only)**: 2352 rows; at the 15–50 ms
  batch-1 latency target → 35–118 s of forward time per full pass;
  T=1024 raises per-row cost ~4× tokens vs T=256 → still minutes-scale.
  Eval budget < 0.1 GPU-h per pass. (OpenDecisions is eval-only; no
  training budget exists for it.)
- **DecisionBank training (if ever unblocked)**: 261,561 rows (~22× phase-1
  train), p95 length ~1,015 regex tokens vs phase-1 ~152 → order-of-magnitude
  3–6 GPU-h per 38400-step run at T=1024 on T4. Estimate only; Gate-C probe
  must measure actual-shape step time before any budget commitment.

**Model-side facts (pod-model peer msg, same day) — appended, supersedes
nothing above but bounds it:** V change scales only tok_emb [V,128]; the
1,050,752-param body is V-agnostic (confirmed in src — matches section 2).
At T=1024, B=16, H=4: d_scores_/d_probs_ (+backward twins) allocate full
B·H·T·T ≈ 268 MB each, ~1.07 GB total — **fits T4 16 GB** — but
every-3rd-layer full attention costs T² FLOPs = **16× vs T=256**. Therefore
the T=1024 step-time figures above are **not cleared**: the actual-shape
step-time probe belongs to **Gate C (still unapproved)**, and T=1024
training must not be assumed cleared or budgeted from the T=256 measurement.
The noul true/false→no/yes mapping is data-side; K=2 readout needs no model
change (pod-model confirmed).

> ⚠ **SUPERSEDED attribution — see CORRECTION and Authority update at top of
> file.** The "lead decision 19:37Z" attribution below was **never issued**
> (lead correction 19:40:01Z). The section's *substance* is authorized by the
> **user ruling in section 5** (lead, same day: cite sec5 as sec4's
> authority). Original text retained unedited per append-only policy.

## 4. License verdicts (lead decision, peer msg 19:37Z — recorded)

- **CC BY-SA 3.0 (17 rows) + CC BY-SA 4.0 (2042 rows) = 2,059 rows:
  BLOCKED for training/conversion** (lead verdict).
- **Apache-2.0 (288) + MIT (5) = 293 rows: candidates**, pending per-item
  review before any conversion.
- **Eval-only use** (inference + aggregate scoring, no adapted dataset
  published): unaffected by the training block; OpenDecisions remains
  eval-only regardless (phase-0 gate).
- Per-item license review (lead, 19:35:58Z) remains the blocking artifact
  for the V/T freeze; target dataset question asked of lead 19:36:29Z.

## Status

Gap evidence committed on rig/pod-data; measure.py/results.json untouched
(GO'd artifacts). Awaiting: reviewer hash-specific re-confirm pings
(c4536e0/c050cc4/72bf59a, sent 19:37:54Z), lead's Gate-B freeze call, and
the per-item license review target decision.

## Known limitations (reviewer-2 independent audit, both non-blocking)

1. **gen.py crashed on n=0 splits** (zero-size reduction in stats).
   Fixed in the follow-up commit on rig/pod-data (guard + regression test
   `test_zero_size_split`); the GO'd generator hash c4536e0 is unchanged —
   the fix is a new commit on top, delta re-confirm requested.
2. **Small-cell filter scope**: `measure.py` applies the SMALL_CELL=5 filter
   to the license count maps only. Schema-level count maps (qtype, K
   distribution, adapter-fact counts) are emitted in full, matching the
   phase-0 publication precedent (phase-0 REPORT published qtype/K/family
   counts in full). No raw text, token strings, row IDs, or group IDs are
   ever emitted — the aggregate audit scanned results.json against all 2352
   pinned rows: 0 raw ID matches, 0 raw text matches. measure.py is
   deliberately NOT edited here: its sha256 is pinned in results.json
   provenance, and the reviewer GO included exact re-run reproduction.

## 5. User license ruling (2026-12-21, via lead peer msg) — authoritative

The user ruled on the strict-gate license question. This **supersedes the
deferral stance** recorded in the CORRECTION block above and the superseded
section 4:

- **Restricted rows (copyleft / NC / unknown-license) = EVAL-ONLY** — no
  training, no publication.
- **Training only on permissive subsets, and only after per-item review.**
- Applies to **DecisionBank and OpenDecisions CC BY-SA** rows.
- **Gate-C probe required** before any full training.

OpenDecisions mapping (measured counts, results.json): restricted =
CC BY-SA 4.0 (2,042) + CC BY-SA 3.0 (17) = **2,059 rows → eval-only**;
permissive candidates = Apache-2.0 (288) + MIT (5) = **293 rows → training
candidates only after per-item review**. In practice OpenDecisions remains
eval-only (293 rows is not a training set); any OD training use would
require the per-item review first. DecisionBank restricted counts per
reviewer-2's audit (19:40:14Z): NC 11,262 / unknown-queue 48,091 /
copyleft 102,985 → all eval-only under this ruling.
