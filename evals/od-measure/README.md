# OpenDecisions aggregate tokenizer + leakage measurement (Gate-B evidence)

**Status: measured, aggregate-only. Candidate evidence for Gate-B resolution
(V/T/licenses) — reviewer/lead decision pending. OpenDecisions remains
EVAL-ONLY: no training, no conversion, no packing, no GPU work.**

Manager-directed (lead, 2026-12-21): "aggregate-only tokenizer + leakage
plan; resolve Gate B V/T/licenses". Builds on `evals/phase0` (pinned fetch
`ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe`, all four file hashes
re-verified at fetch time). Complementary to the DecisionBank-side plan in
`/home/carlid/dev/m5-external-data` (different dataset; that plan is
prepared but gated on the external-gate reviewer's freeze).

## Reproduce

```bash
python3 evals/phase0/phase0.py fetch                 # pinned 4-file fetch
python3 -m unittest discover -s evals/od-measure -p 'test_*.py' -v   # 28 tests
python3 evals/od-measure/measure.py all --current-vocab data/vocab.json
```

Output: `evals/od-measure/results.json` (aggregate JSON only; raw cache
stays in the gitignored `evals/phase0/.cache/`). Aggregate audit: 0 raw
item-ID matches, 0 raw text matches across all 2352 pinned rows.

## Pre-registered conventions (frozen in measure.py before execution)

- Tokenizer: verbatim prepare.py regex; specials [PAD..DECIDE]=0..4.
- Layout A1: `[CLS] state_text [SEP] instructions [SEP] (option_line [SEP])*K
  [DECIDE]` → K+4 non-PAD specials; state_text = canonical JSON for dict
  states; option_line = `"<id>: <description>"` from predict_letters.py
  `options()` (verbatim copy, hash in provenance).
- V grid {162…65536}, top-V by (-count, blake2b-128 hash); T grid
  {256…8192}, strict >; percentiles linear at (n-1)*p.
- Truncation policy P1 (simulated): keep instructions + all option lines +
  specials; truncate state tokens to fit T; infeasible rows counted.
- Split rule: union-find co-assignment (group/exact/template always;
  optionset only if ≤100 distinct groups), 5% component cap, hash
  assignment 80/10/10 ±2pp with salt search; keys exclude outcome fields
  (expected, trap_answer, target_probs, panel, label_source).
- Leakage metrics L1–L4 (exact/group/template/optionset cross-split).

## Measured results (2352 rows; full detail in results.json)

**Cross-validation vs phase 0 (exact matches):** current-vocab occurrence
OOV 0.7909066938, unique OOV 0.9956227384; rows-over-T 1049/461/39/4 at
256/512/1024/2048; unique tokens 34,268; license counts; qtype/K
distributions; 129 target_probs rows with 6 omitted-key rows.

### V — vocabulary coverage curve (prepare.py regex tokenizer)

| V | occurrence OOV | unique OOV | embedding params (128·V) |
|---|---|---|---|
| 162 (current, template-built) | 0.7909 (re-verified) | 0.9956 | 20,736 |
| 162 (frequency-built top-V) | 0.4688 | 0.9953 | 20,736 |
| 4,096 | 0.1045 | 0.8805 | 524,288 |
| 8,192 | 0.0607 | 0.7609 | 1,048,576 |
| 16,384 | 0.0281 | 0.5219 | 2,097,152 |
| 32,768 | 0.0021 | 0.0438 | 4,194,304 |
| 34,273 (all uniques + 5 specials) | 0.0 | 0.0 | 4,386,944 |

Full coverage needs V ≥ 34,273 — fits the uint16 ceiling (65,536). V only
changes the token-embedding matrix (128·V params; readout head and encoder
unchanged), so the V decision is an embedding-size vs OOV-rate tradeoff.
A subword tokenizer would change this curve entirely — not measured here
(new dependency, needs reviewer approval).

### T — sequence length and truncation policy P1

ID-sequence lengths: min 39, p50 218, p95 775, p99 1146, max 2213.

| T | rows over T | P1: rows needing state truncation | P1: infeasible rows |
|---|---|---|---|
| 256 | 1049 (44.6%) | 1002 (42.6%) | 47 |
| 512 | 461 (19.6%) | 459 (19.5%) | 2 |
| 1024 | 39 (1.7%) | 39 (1.7%, mean 376 state tokens dropped) | 0 |
| 2048 | 4 (0.17%) | 4 (mean 105 dropped) | 0 |
| 4096 | 0 | 0 | 0 |

T=1024 with P1 encodes 100% of rows feasibly, truncating state in 1.7%;
T=2048 truncates 4 rows; T=4096 needs no truncation. T affects RoPE
range/attention window and activation memory (Gate-C probe required).

### Leakage-safe split (pre-registered rule, executed)

1380 components (biggest 82 rows < 117.6 cap), salt=2 → 80.995/10.714/8.291
(train/val/test, within ±2pp). **L1 exact = 0, L2 group = 0, L3 template =
0, L4 optionset non-generic = 0** (generic optionsets: none exist).
626 grouped rows in 293 distinct groups all group-pure; 1 exact-duplicate
pair co-assigned. The split assignment itself is reproducible from
results.json (pin + salt + row order).

### Adapter facts for the eval path (pod-model interface)

- `len(options()) == len(labels)` on all 2352 rows (zero mismatches).
- **All 586 noul rows: prompt option ids are true/false but labels are
  no/yes** — the eval adapter must map letter probabilities to label
  probabilities (score.py `normalized()` synthesizes no = 1 − P(yes)).
- All 588 score rows have integer `expected`; score labels are stringified
  ranges. 129 calibration rows carry exact `target_probs` (6 omit a label
  key; score.py treats omitted as 0.0).

### Licenses (per-item `provenance.license`, re-verified)

Apache-2.0: 288 · CC BY-SA 4.0: 2042 · CC BY-SA 3.0: 17 · MIT: 5.

**Allowlist proposal (for reviewer/lead decision):** eval-only use
(inference + aggregate scoring, no adapted dataset published) is acceptable
under all four licenses. Training use or converted-dataset publication:
Apache-2.0/MIT items (293 rows) are candidates pending per-item review;
CC BY-SA items (2059 rows) carry share-alike obligations on adaptations and
remain blocked per the phase-0 publication gate. OpenDecisions stays
eval-only regardless.

## What remains gated

1. External-gate reviewer freeze of these conventions + Gate-B V/T/license
   decision (this README + results.json are the evidence package).
   **Update 19:35:58Z**: lead accepted the measurements; freeze deferred
   pending per-item license review. **Gap responses** (noul mapping spec,
   ckpt shape table, budget estimates): see `GATE-B-GAPS.md`.
   **User license ruling recorded in `GATE-B-GAPS.md` section 5**
   (restricted rows eval-only; training only permissive subsets after
   per-item review; Gate-C probe required).
2. Gate-C actual-shape timing/VRAM probe (GPU) — only after Gate B.
3. Any subword-tokenizer measurement — new dependency, needs approval.
4. Eval adapter implementation (noul true/false→no/yes mapping, score
   integer-expected handling) — coordinate with pod-model.
5. OpenDecisions training use: prohibited (eval-only dataset).
