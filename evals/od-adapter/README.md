# OpenDecisions eval adapter

Eval-only infrastructure for OpenDecisions-schema data under cc-by-sa-4.0. The
pipeline supports inference and aggregate scoring. It does not authorize
training, converted-dataset publication, or vocabulary expansion.

## Pipeline

1. `format.py` converts an OpenDecisions item to A1 tokens and binary files.
2. The model or a mock model produces a probability for each option position.
3. `adapter.py` maps position probabilities to the labels expected by `score.py`.
4. The official `score.py` computes aggregate metrics.

`format.py` writes `{split}_tokens.bin`, `{split}_len.bin`, `{split}_k.bin`,
`{split}_target.bin`, `{split}_outcome.bin`, `meta.json`, and, when applicable,
`vocab.json`. This adapter fixes K_MAX=8. The adapter maps option positions to
the labels used by the official scorer.

## Mapping conventions

The mapping follows GATE-B-GAPS.md section 1 and the reviewer-2 approval.

| Type | Model position | `score.py` label | Measured convention |
|---|---|---|---|
| noul | 0 = "true" (A) | `"yes"` | 586/586 labels (`no`, `yes`) |
| noul | 1 = "false" (B) | `"no"` | Criteria keys (`false`, `true`) |
| choice | i | `labels[i]` | `len(options()) == len(labels)` |
| score | i | `str(i)` | Labels are stringified integers |

Six score rows in `calibration_gen` omit keys from `target_probs`. The official
scorer applies `target.get(label, 0.0)`. The adapter adds no special handling for
those rows. `test_omitted_target_probs_label_convention` verifies this behavior.

## Format commands

Create separate output directories. Legacy default mode requires the directory
to exist before it writes `vocab.json`:

```bash
	mkdir -p data/legacy data/opt-in
```

Legacy default mode preserves the historical output bytes:

```bash
	python3 evals/od-adapter/format.py \
		--items items.jsonl --out data/legacy --max-seq-len 256 --split val
```

Role-complete mode emits the metadata required by the merged C++ loader:

```bash
	python3 evals/od-adapter/format.py \
		--items items.jsonl --out data/opt-in --max-seq-len 256 --split val \
		--emit-option-roles
```

On current main this is the only format mode the C++ loader accepts: legacy
default output fails `load_meta` (missing `sep_token`/`option_roles`, and no
`vocab.json` when `--vocab` is supplied). The synthetic V=180 benchmark items
(`synthetic_v180.py`) use `choice N has ...` state prose, so they pass the
role-complete guard and the C++ span validator with zero pre-SEP headers;
every row keeps the ordinary A1 `[DECIDE]` fallback readout — the same readout
path the historical real-model e2e benchmark exercised.

Use `--vocab vocab.json` to supply an existing vocabulary. Legacy default mode
reads it with `json.load` and does not write `vocab.json`. Role-complete mode
validates the supplied vocabulary, appends missing role tokens without remapping
existing IDs, and writes `vocab.json`.

Convert model position probabilities to scorer predictions:

```bash
	python3 evals/od-adapter/adapter.py \
		--items items.jsonl \
		--probs model_position_probs.jsonl \
		--out predictions.jsonl
```

Each line of `model_position_probs.jsonl` has this form:

```json
	{"id": "item-id", "position_probs": [0.1, 0.2, 0.7]}
```

Run the official scorer with the licensed pinned paths:

```bash
	python3 evals/phase0/.cache/<pin>/score.py predictions.jsonl \
		--data evals/phase0/.cache/<pin>/opendecisions.jsonl --json
```

## C++ compatibility and guard scope

The merged C++ loader requires root special IDs, including `sep_id`, and
generator-compatible `option_roles` metadata. Legacy default output does not
contain that contract and fails closed at load. Use `--emit-option-roles` for new
C++ consumption.

Role-complete mode provides these checks:

- It rejects K outside `[1, 8]`.
- It rejects `--max-seq-len` outside `[1, 65535]`.
- It validates every item before binary writes.
- It rejects option-like pre-SEP state prose before binary writes.
- It recomputes and validates the role-image fingerprint.

`build_split(..., validate_k_bounds=True)` applies the producer guard to direct
role-complete callers. Default mode and direct `format_a1_tokens()` calls do not
add that guard. Legacy K handling and sequence-length behavior remain unchanged
for byte compatibility. Accepted ordinary rows use the `[DECIDE]` fallback.

Raw hand-built C++ metadata can bypass the Python checks. That path remains a
documented hazard. Use the generator or the role-complete CLI instead. No
universal A1 activation or legacy-A1 safety claim applies.

Current model code also uses a 92-byte checkpoint header and role-aware metadata
checks. Historical checkpoint sizes below do not describe current checkpoints.

## Scope limits

Full OpenDecisions natural-language coverage needs V >= 34,273. The derivation in
`evals/od-measure/README.md` adds 5 special tokens to the 34,268 unique tokens
recorded in `evals/od-measure/results.json`. Current synthetic checkpoints use
V=162 or V=180. Vocabulary expansion and training on OpenDecisions-compatible
data remain license-gated.

## Tests

Run all adapter tests:

```bash
	python3 -m unittest discover -s evals/od-adapter -p 'test_*.py' -v
```

The suite discovers 73 tests. Without the licensed cache, 65 tests pass and 8
cache-dependent tests skip. With the explicitly licensed pinned cache, all 73
tests pass with zero skips.

- `test_format.py` has 43 tests for tokenization, A1 layout, binary output,
  vocabulary handling, legacy byte preservation, role metadata, fail-closed
  validation, the C++ consumer contract, and synthetic_v180.py role-complete
  compatibility.
- `test_adapter.py` has 22 tests for noul, choice, and score mappings, error
  handling, and licensed-data conventions.
- `test_e2e.py` has 8 end-to-end tests with synthetic items and a deterministic
  mock model.
- `option_roles_cpu_test.cpp` checks the C++ role-metadata consumer with
  `-Wall -Wextra -Werror`.

Synthetic tests release no OpenDecisions data. Real cache use requires the
applicable license and lead approval. The licensed pinned-cache suite leaves the
source cache byte-identical and keeps temporary outputs outside that cache.

The licensed uniform-baseline check covers 2,352 items. It records capability
45.3856, intelligence 0.4297, and calibration 90.3415. This checks pipeline
sanity, not model quality.

## Files

- `format.py` converts OpenDecisions-schema items to A1 binary input.
- `adapter.py` maps position probabilities to scorer labels.
- `option_roles_cpu_test.cpp` tests the C++ role-metadata consumer.
- `test_format.py`, `test_adapter.py`, and `test_e2e.py` contain the test suites.

## Historical real-model evidence

The following results belong to commit
`c92fc43015f612792296c882f449f8b34d490494`, not to current HEAD. They demonstrate
the old pipeline only. They are not a current model-quality claim.

- Train job: `c8a101c1`, Modal, 2,000 steps, phase-1 V=180 data, seed 42.
- Train worktree: `/home/carlid/dev/m5-real-e2e-train` at `c92fc43`.
- Infer worktree: `/home/carlid/dev/m5-real-e2e-infer` at `c92fc43`.
- Infer job: `f8a5db3c`, Modal, 60 examples.
- Historical checkpoint: 4,295,168 bytes, SHA256 prefix `a8a051f702fc9d83`.
- Synthetic items: 60 OpenDecisions-schema items with 98.08% V=180 token coverage.

| Metric | Historical value |
|---|---|
| capability | 31.41 |
| intelligence | 18.18 |
| calibration | 44.64 |
| infer_nll | 1.2057 |
| infer_acc | 0.8667 |
| items | 60 |

The 2,000-step checkpoint was briefly trained. The evidence verifies that old
pipeline, not model quality or the current checkpoint format.
