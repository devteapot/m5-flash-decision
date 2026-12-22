# OpenDecisions Eval Adapter

**Status**: oracle tests pass (55/55: 22 adapter + 25 format + 8 e2e). Full pipeline
infrastructure from OD-schema items to score.py format. Eval-only (cc-by-sa-4.0):
inference + aggregate scoring only, no training, no converted-dataset publication.

## What this is

Two-halves pipeline infrastructure for evaluating the Jev-style model on
OpenDecisions-schema data:

```
OD item → format.py → binary tokens → [model / mock model] → position probs
       → adapter.py → score.py label probs → score.py → metrics
```

- **format.py** (front half): OD-schema item → A1 layout → binary token format
  (`tokens.bin`, `len.bin`, `k.bin`, `meta.json`, `vocab.json`)
- **adapter.py** (back half): model position probs → score.py label probs
- **test_e2e.py**: end-to-end integration test with deterministic mock model
  (format → mock inference → adapter → score.py, all on synthetic data)

The model's readout head emits K_MAX=8 logits over option **positions**
(0..K-1). The official OpenDecisions `score.py` expects predictions keyed by
**labels**. The adapter converts between the two.

## Mapping conventions (pre-registered, GATE-B-GAPS.md §1, reviewer-2 GO'd)

| Type | Model position | score.py label | Measured |
|---|---|---|---|
| noul | 0 = "true" (A) | `"yes"` | 586/586 labels (`no`,`yes`) |
| noul | 1 = "false" (B) | `"no"` | criteria keys (`false`,`true`) |
| choice | i | `labels[i]` | len(options()) == len(labels) |
| score | i | `str(i)` | labels are stringified integers |

Omitted `target_probs` keys (6 score rows, all `calibration_gen`): score.py's own
`target.get(label, 0.0)` convention applies — no adapter-side special handling.
Verified by `test_omitted_target_probs_label_convention`.

## Usage

```bash
# Front half: format OD-schema items into binary token format
python3 evals/od-adapter/format.py \
    --items items.jsonl --out data/ --max-seq-len 1024 --split val

# Back half: convert model position probs to score.py predictions
python3 evals/od-adapter/adapter.py \
    --items items.jsonl \
    --probs model_position_probs.jsonl \
    --out predictions.jsonl

# Score with the official scorer
python3 evals/phase0/.cache/<pin>/score.py predictions.jsonl \
    --data evals/phase0/.cache/<pin>/opendecisions.jsonl --json

# Run oracle tests (47 total)
python3 -m unittest discover -s evals/od-adapter -p 'test_*.py' -v
```

`model_position_probs.jsonl` format: one line per item
`{"id": "...", "position_probs": [p0, p1, ..., p_{K-1}]}` — the model's softmax
over valid K positions from the readout head.

## Oracle tests (55/55 pass)

**format.py (25 tests)** — synthetic items only (lead directive: actual OD
dataset use license-gated):
- **tokenizer**: lowercase, punctuation split, numbers, mixed
- **state_text**: string passthrough, canonical JSON for dicts (sort_keys, compact)
- **options()**: noul [true,false], choice dict keys, score str(i) — verbatim
  from pinned predict_letters.py
- **A1 layout**: CLS first, DECIDE at len-1, PAD-right, K+4 non-PAD specials,
  seq-len overflow raises, OOV→UNK
- **binary format**: uint16 LE tokens, int32 LE len/k, DECIDE at len-1,
  K values correct per type
- **build_vocab**: special tokens IDs 0-4, content tokens ≥5, deterministic

**adapter.py (22 tests)**:
- **noul mapping**: P(yes)=P(pos 0), P(no)=P(pos 1); wrong label order / K rejected
- **choice mapping**: position i ↔ labels[i]; normalization; K_MAX padding ignored
- **score mapping**: position i ↔ str(i)
- **error handling**: insufficient positions, zero sum, missing/duplicate IDs
- **real data**: 586/586 noul labels convention; choice labels == criteria keys;
  score labels are stringified integers; 6-row omitted label '3' confirmed
- **end-to-end**: adapter output → score.py → metrics compute (2,352 items,
  uniform baseline: capability=45.39, intelligence=0.43, calibration=90.34)

**test_e2e.py (8 tests)** — full pipeline integration on synthetic data:
- **format → binary**: valid binary files, correct byte counts
- **mock model**: valid probability distributions, deterministic across runs
- **adapter conversion**: mock output → valid score.py predictions
- **full pipeline**: format → mock model → adapter → score.py → metrics compute
- **binary roundtrip**: write → read → identical tokens
- **diversity**: different items → different mock outputs
- **noul end-to-end**: yes/no probs sum to 1 through the full pipeline

## What this does NOT do

- **Model inference on OD text**: requires a checkpoint with vocab covering OD
  natural language (measured: V≥34,273 for full coverage, od-measure results.json).
  Current checkpoints use V=162/180 (synthetic data). Vocab expansion + training
  on OD-compatible data is license-gated (user decisions pending).
- **Actual OD dataset use**: format.py is tested on synthetic items only, per
  lead directive (01:30Z). Running on the real OD cache is license-gated.

## Files

- `format.py` — front half: OD-schema item → A1 layout → binary token format
- `adapter.py` — back half: position probs → score.py label probs
- `test_format.py` — 25 oracle tests (synthetic items only)
- `test_adapter.py` — 22 oracle tests (incl. real-data convention checks)
- `test_e2e.py` — 8 end-to-end integration tests (synthetic + mock model)
- `README.md` — this file

## Real-model e2e evidence binding

Code commit (full hash): `c92fc43015f612792296c882f449f8b34d490494`
Train job: `c8a101c1` (Modal, 2000 steps, phase-1 V=180 data, seed 42)
Train worktree: `/home/carlid/dev/m5-real-e2e-train` @ c92fc43015f (clean, verified by lead)
Infer worktree: `/home/carlid/dev/m5-real-e2e-infer` @ c92fc43015f
Infer job: `f8a5db3c` (Modal, 60 examples, checkpoint shipped locally)
Checkpoint: 4,295,168 bytes (V=180 formula exact), sha256=a8a051f702fc9d83...
Synthetic items: 60 OD-schema items, 98.08% V=180 token coverage
  (OOV: 'true'/'false' noul prefixes → [UNK])
Lead GO: 01:56Z. Provider: Modal (Colab lacks checkpoint persistence).

### Real-model results (2000-step briefly-trained checkpoint)

Full pipeline: synthetic items → format.py → binary → infer.cpp (real CUDA
model) → parse_infer.py → adapter.py → score.py → metrics.

| Metric | Value |
|---|---|
| capability | 31.41 |
| intelligence | 18.18 |
| calibration | 44.64 |
| infer_nll | 1.2057 |
| infer_acc | 0.8667 |
| items | 60 |

Metrics are modest (2000-step model vs 38400-step panel) — the deliverable
is the verified end-to-end pipeline, not model quality. Results in
`results/` (items, position probs, predictions, metrics JSON).
