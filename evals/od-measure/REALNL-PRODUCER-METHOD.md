# Real-NL training producer — method note

`evals/od-measure/realnl_training_producer.py` implements
`seats/realnl-producer-brief.md`. Synthetic-tested only
(`test_realnl_training_producer.py`, 72 tests); the real run is executed by
lead after exact-SHA review. No GPU, no real-data execution in tests, no
raw/converted data commits. `training_authorized` remains `false`.

## Pipeline

1. **Strict validation** (fail-closed, aggregate reason counts): state string;
   `state_is_json` actual bool consistent with content (true → parseable JSON,
   canonicalized by the converter; false → rejects JSON object/array strings);
   explicit `qtype` in {choice, noul, score}; `question` string; nonempty
   options list of dicts with unique nonempty string ids/descriptions (no
   `str()` coercion) and nonempty post-`"id: "`-prefix payload; exact-length
   finite nonnegative targets summing to 1 (tol 1e-6); in-range integer label.
   K>8 and over-T are feasibility exclusions, never accepted rows.
2. **One canonical serialization**: `decisionbank_pipeline.convert_row` /
   `to_model_item` behind the strict validator. Every accepted row proves
   (blocking on mismatch): format/measure `options()` ID order + descriptions
   == converted `option_lines`, state text equality on both stacks, and A1
   length equality between `sequence_length(converted)` and the format-stack
   recomputation. Original qtype preserved as `external_qtype` metadata and in
   aggregate reports; formatter `choice` mapping is only a serialization
   adapter. Raw state/question/source guards are consumed **only** inside the
   disjointness-audit key channel (`decisionbank_key_fn` extra guards);
   lengths, vocab, and binaries consume only canonical converted parts.
3. **Dedup + quarantine**: dedup by converted `exact_np`, first in pinned
   order. `external_disjoint._audit_details` called directly (not
   `audit_external`). `component_cap=1.0` documented: the fractional cap can
   never trigger at 1.0; quarantine comes only from OD-touching and
   insufficient-evidence components; union-find keeps whole components intact.
   `blocking_match_rows>0` or cap excess → BLOCKED, no output. Members =
   `eligible` ∩ feasible; every exclusion count reported.
4. **Component-intact split**: whole `union_find` roots assigned by
   BLAKE2b(`source_sha256`:salt:stable_component_hash) mod 10000 (stable
   component hash = BLAKE2b-128 over sorted `exact_np` of all deduped root
   members), 80/10/10 ±2pp, salts 0..100, first fitting salt wins; no salt →
   BLOCKED. The group_id-only report split is never used for training. Raw
   group IDs and every nongeneric exact/group/template/option-set/shingle/
   stream-shingle channel verified zero cross-split; generic option-set
   crossings are informational only; any leak → BLOCKED.
   **Feasibility proof (pre-binaries)**: the plan stage computes member
   component statistics (count, largest rows/pct, top-5 sizes, Σs², and
   E[train]/E[val] if the largest root goes to train under independent
   per-root hashing) and runs the deterministic salt search over the ACTUAL
   member component distribution before any binary is written. The manifest
   records `component_stats` + `salt_feasibility_proof`; a no-salt BLOCKED
   carries the same aggregates in `blocking_details`. The eligible-mask path
   (direct `_audit_details`) is used — `plan_external_split` is never called
   (it refuses REVIEW_REQUIRED audits; proven by test).
5. **Train-only vocab + strict binaries**: base = specials + option-role
   tokens; deterministic `format.expand_vocab` from TRAIN items only (default
   target 16,384; tests use smaller valid targets). No OD-derived vocab, no
   val/test text. Coverage reported per split without token strings. T=1024
   train/val/test binaries via `format.build_split(validate_k_bounds=True,
   validate_verbatim=True, p1_truncation=False)` with exact targets/outcomes;
   no suffix truncation.
6. **Manifest + audit + atomic publish**: aggregate-only manifest (pins,
   code hashes, all counts, split/leak checks, target-origin and
   label-vs-argmax aggregates, vocab/role SHA + coverage, format reports,
   output file SHA/bytes — no raw IDs/prose/token strings/shingles/denial
   keys). Pinned OD `aggregate_output_audit` must return `ok=true` on the
   manifest and its detached audit record. Output built in a staging dir and
   published by atomic rename into a NEW git-ignored directory; any failure
   leaves no partial output.

## Status semantics

- `BLOCKED` — a blocking condition fired; nothing published.
- `ISSUES` — published with a non-blocking `REVIEW_REQUIRED` disjointness
  audit (generic-optionset or insufficient-evidence rows were masked out).
- `PASS` — clean audit and publication.

## Verified at commit time

- `python3 -m unittest discover -s evals/od-measure -p 'test_*.py'`: 161 ran, OK
  (85 base + 76 new producer tests).
- `python3 -m unittest discover -s evals/od-adapter -p 'test_*.py'`: 109 ran,
  OK (8 cache skips) — matches base evidence, no regressions.

## Baseline-shape finding (lead facts: biggest=27085, quarantined=2117,
## insufficient=54, blocking=0)

With biggest component 27,085 of ~71,481 deduped rows, if the giant is mostly
feasible+eligible it is ~46% of the ~59k estimated members
(eligible 69,364 ∩ feasible ~61,121). Under independent per-root hashing
(P(train)=0.8), E[train] = 80% + 0.2×46% ≈ 89% > the 82% band edge and
E[val] = E[test] ≈ 5.4% < the 8% band edge, so the brief's whole-root salt
rule cannot satisfy 80/10/10 ±2pp unless the giant component is mostly
infeasible/quarantined or the remaining components are few and large.
Synthetic replication (giant = 46% of 100 members) deterministically BLOCKs
`no_split_salt_within_tolerance` with the component stats attached; a 6%
giant finds a salt (ratios 81/9/10). The producer therefore proves feasibility
on the actual distribution pre-binaries and fails cleanly with proof
artifacts; whether the real run passes depends on the giant's feasible
fraction, which only the lead run can measure. Output is written only into
the seat-private ignored `wt/realnl-producer/data/` (symlink-isolation
guarded by test).
