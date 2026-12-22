# OpenDecisions Eval Adapter

**Status**: oracle tests pass (22/22). Conversion layer from model position probs
to score.py format. Eval-only (cc-by-sa-4.0): inference + aggregate scoring only,
no training, no converted-dataset publication.

## What this is

The Jev-style model's readout head emits K_MAX=8 logits over option **positions**
(0..K-1). The official OpenDecisions `score.py` expects predictions keyed by
**labels**. This adapter converts between the two:

```
model out_probs [p0..p_{K-1}]  →  adapter  →  {"id": ..., "probs": {label: prob}}
```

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
# Convert model position probs to score.py predictions
python3 evals/od-adapter/adapter.py \
    --items evals/phase0/.cache/<pin>/opendecisions.jsonl \
    --probs model_position_probs.jsonl \
    --out predictions.jsonl

# Score with the official scorer
python3 evals/phase0/.cache/<pin>/score.py predictions.jsonl \
    --data evals/phase0/.cache/<pin>/opendecisions.jsonl --json

# Run oracle tests
python3 -m unittest discover -s evals/od-adapter -p 'test_*.py' -v
```

`model_position_probs.jsonl` format: one line per item
`{"id": "...", "position_probs": [p0, p1, ..., p_{K-1}]}` — the model's softmax
over valid K positions from the readout head.

## Oracle tests (22/22 pass)

- **noul mapping**: P(yes)=P(pos 0), P(no)=P(pos 1); wrong label order / K rejected
- **choice mapping**: position i ↔ labels[i]; normalization; K_MAX padding ignored
- **score mapping**: position i ↔ str(i)
- **error handling**: insufficient positions, zero sum, missing/duplicate IDs
- **real data**: 586/586 noul labels convention; choice labels == criteria keys;
  score labels are stringified integers; 6-row omitted label '3' confirmed
- **end-to-end**: adapter output → score.py → metrics compute (2,352 items,
  uniform baseline: capability=45.39, intelligence=0.43, calibration=90.34)

## What this does NOT do

- **Model inference on OD text**: requires a checkpoint with vocab covering OD
  natural language (measured: V≥34,273 for full coverage, od-measure results.json).
  Current checkpoints use V=162/180 (synthetic data). Vocab expansion + training
  on OD-compatible data is license-gated (user decisions pending).
- **Prompt formatting for the model**: converting OD JSONL items to the binary
  token format the trainer consumes. This is the next step when a suitable
  checkpoint exists.

## Files

- `adapter.py` — conversion layer (position probs → score.py label probs)
- `test_adapter.py` — 22 oracle tests
- `README.md` — this file
