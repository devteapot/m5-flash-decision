# OpenDecisions eval adapter

Eval-only infrastructure for OpenDecisions-schema data. The pipeline supports
local inference and aggregate scoring; it never authorizes training on OD rows or
publication of raw/converted OD data. Expanded-vocab, P1, and verbatim-span paths
are explicit opt-ins for local-eval **preparation**. Expanded execution needs
the direct session scope, a compatible checkpoint, exact-HEAD review, and the
applicable insertion GO. Real-OD counts, vocabs, predictions, and binaries must
remain in ignored local-eval storage and are not committed by this branch.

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

Use `--vocab vocab.json` to supply an existing vocabulary. Legacy default mode
reads it with `json.load` and does not write `vocab.json`. Role-complete mode
validates the supplied vocabulary, appends missing role tokens without remapping
existing IDs, and writes `vocab.json`.

### Expanded vocab and P1 (opt-in local-eval preparation)

The following command documents the interface; it is not an execution GO. Branch
verification uses synthetic fixtures only. Do not generate real-OD artifacts
unless the direct session scope expressly authorizes that step.

```bash
	python3 evals/od-adapter/format.py \
		--items "$IGNORED/items.jsonl" --out "$IGNORED/expanded" \
		--vocab "$IGNORED/base-vocab.json" \
		--expand-counts "$IGNORED/counts.json" --vocab-target 34282 \
		--require-full-coverage --real-od --emit-option-roles \
		--p1-truncate --max-seq-len 1024
```

The example target is the pod-data preserve-and-append full-coverage size for the
current V180 vocab; V162 uses 34,280 and a fresh frequency-built vocab uses
34,273. `--vocab-target` applies before any missing role tokens are appended, so
`meta.json.vocab_size` can be larger when the supplied vocab lacks role tokens.
The processing order is supplied vocab → ranked expansion → missing role tokens
→ newly computed `option_roles` and `role_image_sha256`.

`--expand-counts` accepts a plain `{token: positive_integer}` object only for
synthetic controls. Real-OD input requires a structured local manifest with
this shape:

```json
	{
		"schema": "od-token-counts-v1",
		"source_data_sha256": "<64 lowercase hex>",
		"source_rows": 2352,
		"counts": {"token": 1}
	}
```

Both source fields are mandatory in structured manifests, and empty counts fail
closed in every mode. Duplicate JSON keys, non-single-token keys (apart from
declared specials), and non-positive/non-integer counts also fail closed.
Appended tokens use `(-occurrence_count, blake2b-128 token hash)` ordering;
token spelling breaks the otherwise negligible hash-collision tie. Existing IDs
and specials 0..4 never move. Count files can contain token strings and must
stay in ignored storage.

`--require-full-coverage` recomputes counts from the actual item text, requires
every actual token to have its exact supplied count, and fails before binary
output if any actual token remains OOV. Extra superset count tokens are allowed
and reported separately. For real-OD expansion, `--real-od` (alias
`--require-structured-manifest`) rejects plain objects and requires structured
`source_data_sha256` and `source_rows`, an actual-token count match, and zero
actual OOV. This gate is independent of the optional `--require-full-coverage`
flag. `source_provenance_verified` is true only after structured source binding,
actual-count matching, and zero actual OOV. Otherwise the report keeps source
fields null and never substitutes `items_sha256` for an unverified source.
`--p1-truncate` keeps the state-token prefix and drops only the suffix.
Instructions, every option line, all specials, and final `[DECIDE]` stay
token-identical. If the non-state portion alone exceeds T, the row is infeasible
and fails before output. The pre-SEP role hazard guard runs on the full item,
even when P1 would remove the candidate.

New mode writes `format_report.json` with aggregate counts, actual and supplied
coverage, count-binding differences, split truncation statistics, item/count/
vocab SHA256 values, and append count. It emits no raw text, row IDs, token
strings, or row-level spans. Generated vocabs and binaries remain untracked. P1
is infrastructure, not a quality or Gate-C clearance.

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
- It recomputes exact option ID/description spans in original order and rejects
  any instruction, option, separator, or `[DECIDE]` rewrite. This uses the
  existing span-scoped `option_roles` IDs; no parallel role format is added.
- It recomputes and validates the role-image fingerprint.

`build_split(..., validate_k_bounds=True)` applies the producer and verbatim-span
guards to direct role-complete callers. Default mode and unguarded direct
`format_a1_tokens()` calls do not add those guards. Legacy K handling and
formatting remain byte-compatible. Accepted ordinary rows use the `[DECIDE]`
fallback.

For OD runners, add `--strict-seq-len` to `train` or `infer`. Before model
initialization, strict mode rejects a requested T above `meta.max_seq_len`
instead of clamping it, any row with `valid_len > T`, and any row whose final
valid token is not `[DECIDE]`. A smaller T is accepted only when no row is cut.
Strict `--fit-temperature` also preloads and checks `cal` before model init;
non-strict retains the later calibration load with width validation. Format a
separate P1 dataset at each probe T instead of relying on runtime tail
truncation. Dataset/meta width mismatches are rejected even without the flag.
Legacy non-strict control flow remains separate, but dataset/meta width
validation applies in both modes; it is not an approved OD eval contract.

The vocab ceiling is 65,536 IDs; the sequence ceiling is 65,535. `load_meta`,
Python metadata validation, and `CudaModel::init` now agree on those bounds.
Expanded vocab changes the role fingerprint and embedding shape, so an old
checkpoint does not load into an expanded-vocab model; a new trained checkpoint
is required.

Raw hand-built C++ metadata can bypass the Python checks. That path remains a
documented hazard. Use the generator or the role-complete CLI instead. No
universal A1 activation or legacy-A1 safety claim applies.

Current model code uses a 92-byte checkpoint header and bound role/vocab
identity checks. At the canonical Gem4 L=4 architecture,
`num_params = 920,704 + 128 * V` (including final norm, readout, shared mu/tau
maps, and appended SSM parameters). The file size is `92 + 4 * num_params`
bytes. New saves bind `SHA256("m5-checkpoint-identity-v1\\n" || role_image ||
"\\n" || vocab_sha256)`, parameter count, and payload size. Same-size vocab
content swaps with identical role tables now fail closed. Role-only headers
are accepted only for the exact pinned V162 role+vocab identity; headerless
raw loads require that same identity and an explicit gate.
Pre-Gem4 checkpoints have different parameter counts and require their pinned
old runtime; they do not load into the Gem4 layout. Historical checkpoint sizes
below do not describe current checkpoints.

Pod-data's expanded eval-only producer intentionally omits `target/outcome`
files. Explicit `infer --eval-only` now accepts that shape and emits predicted
argmax/probabilities only; it omits NLL/accuracy and rejects any target/outcome
files so dummy labels cannot become metrics. Standard dataset loads remain
strict and unchanged. Real-OD quality metrics must come from the pinned local
scorer, not from C++ eval-only output. CPU tests cover this contract, not model
quality.

## Scope limits

Fresh full OpenDecisions natural-language coverage needs V >= 34,273. The
current pod-data manifest records preserve-and-append sizes 34,280 from V162 and
34,282 from V180; all fit uint16. Current synthetic checkpoints use V=162 or
V=180. The canonical prep input is pod-data
`4dfd288afce9f7a85c4e9616b9bfb20d15401894` with manifest SHA256
`69d40f5f6f239e09c429441d6ba6019d5aabfe01b49c430d97b9246fa4d8699d`.
The direct session GO permits local eval-only OD scoring and licensed,
OD-disjoint external real-NL training under `REAL-NL-TRAINING-PLAN.md`'s
direct-GO addendum. Training on OD rows and committing raw/converted datasets
remain prohibited.

Pod-model owns the synthetic T512 suffix fixture and quality-eval design in
`SUFFIX-QUALITY-EVAL-DESIGN.md`. Pod-data owns the later real-OD implementation
and evidence after its `fafdbaa` fix and re-review. T1024 is the first
full-coverage P1 candidate, not an execution or training GO.

V changes only the token embedding (`128 * V` parameters at the canonical width);
T changes activation/attention cost, not parameter count. Large-V backward and
T=1024 actual-shape cost are unmeasured here and require Gate-C probes. No
performance or quality claim follows from the CPU tests.

## Tests

Run all adapter tests:

```bash
	python3 -m unittest discover -s evals/od-adapter -p 'test_*.py' -v
```

The suite discovers 114 tests. In the synthetic/no-cache verification run, 106
tests pass and the 8 pre-existing licensed-cache tests skip. The 37 expanded-
infrastructure and additional-prep tests plus the 5 suffix-quality tests are
synthetic and need no cache. A cached run must separately pass those 8.

- `test_format.py` has 42 tests for tokenization, A1 layout, binary output,
  vocabulary handling, legacy byte preservation, role metadata, fail-closed
  validation, and the C++ consumer contract.
- `test_adapter.py` has 22 tests for noul, choice, and score mappings, error
  handling, and licensed-data conventions.
- `test_e2e.py` has 8 end-to-end tests with synthetic items and a deterministic
  mock model.
- `test_expanded_infrastructure.py` has 28 synthetic/CPU tests for ranked
  expansion, uint16 bounds, P1 and independent census cross-checks, exact
  verbatim spans, aggregate reports, strict runner pre-flight, expanded
  role/checkpoint contracts, cross-vocab load-meta rejection, the eval-only
  infer contract, and fail-before-model/output behavior.
- `test_prep_additional.py` has 9 synthetic tests for the 96-case legacy and
  384-case P1 matrix, full-state guard scanning, incomplete/empty/mismatched
  count rejection (including plain input without full-coverage mode), source
  SHA/row provenance binding, the real-OD structured-manifest gate, explicit
  verified/unverified report fields, and superset reporting.
- `test_suffix_quality.py` has 5 synthetic T512 tests for retained, dropped,
  and neutral suffix controls, verbatim non-state spans, and aggregate-only mock
  reports. The mock scorer is a sensitivity control, not a model result.
- `option_roles_cpu_test.cpp`, `seq_len_cpu_test.cpp`, and
  `checkpoint_cpu_test.cpp` check the C++ metadata, sequence pre-flight,
  expanded role/mask, and checkpoint boundary contracts with
  `-Wall -Wextra -Werror`.

Synthetic tests release no OpenDecisions data. Real cache use requires the
applicable license and lead approval. The licensed pinned-cache suite leaves the
source cache byte-identical and keeps temporary outputs outside that cache.

The licensed uniform-baseline check covers 2,352 items. It records capability
45.3856, intelligence 0.4297, and calibration 90.3415. This checks pipeline
sanity, not model quality.

## Files

- `format.py` converts OpenDecisions-schema items to A1 binary input and emits
  expansion/P1 aggregate reports with explicit source-provenance status.
- `adapter.py` maps position probabilities to scorer labels.
- `option_roles_cpu_test.cpp`, `seq_len_cpu_test.cpp`, and
  `checkpoint_cpu_test.cpp` test C++ consumers, sequence guards, expanded role
  images, and checkpoint guards without CUDA.
- `test_format.py`, `test_adapter.py`, `test_e2e.py`,
  `test_expanded_infrastructure.py`, `test_prep_additional.py`, and
  `test_suffix_quality.py` contain the test suites.
- `REAL-NL-TRAINING-PLAN.md` is a plan only; it is not a training GO.
- `SUFFIX-QUALITY-EVAL-DESIGN.md` defines the synthetic suffix fixture and the
  gated later real-OD quality evaluation. It is not an execution GO.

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
