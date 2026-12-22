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
   `audit_external`). `component_cap` is **frozen at 0.05** (lead ruling
   15:29:35; any other value is refused with ValueError). An oversized root
   (size > 0.05 × deduped audit rows) is **quarantined in full** as
   `component_cap_quarantine` with aggregate root/row counts — never a hard
   block, never waived into the member set; members = `eligible` minus
   oversized roots ∩ feasible. `blocking_match_rows>0` remains a hard BLOCK
   with no output. Union-find keeps whole components intact; every exclusion
   count (including cap denominator and oversized root/row counts) is
   reported in the manifest.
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

- `python3 -m unittest discover -s evals/od-measure -p 'test_*.py'`: 172 ran, OK
  (85 base + 87 new producer tests).
- `python3 -m unittest discover -s evals/od-adapter -p 'test_*.py'`: 109 ran,
  OK (8 cache skips) — matches base evidence, no regressions.

## Reviewer-data 4f07d85 review response (seats/reviewer-data-4f07d85-review.md)

Applicable findings closed in this producer, each with a regression test:

- **MED-10 word-edit evasion** (reproduced by lead at 4f07d85): supplementary
  fail-closed quarantine for rows with < 2× shingle width (24) stream isalpha
  tokens, whole union-find component. Single-word-edit evasion is closed at all
  lengths (streams < 24 quarantined; longer streams always retain an edit-free
  12-window matching an otherwise-identical OD row). The regression test
  reproduces lead's exact stack result (PASS, all 12 channels 0, insufficient 0,
  quarantined 0, eligible 1) as a non-vacuous control, then asserts the producer
  excludes the twin with ISSUES status — never a silent PASS. Residual
  multi-edit evasion is disclosed in manifest `known_limitations`.
- **MED-1 cap posture**: landed as the lead's frozen-cap ruling (15:29:35,
  brief req 3/4/6): `component_cap=0.05` on the exact deduped audit input,
  whole oversized-root quarantine (`component_cap_quarantine` with cap
  denominator + oversized root/row counts in the manifest), cap excess never
  blocks or includes rows, OD blocking matches still hard-BLOCK. Non-frozen
  cap values are refused; tests cover the frozen record, the refusal, the
  exact-at-cap boundary (not oversized), and a 46%-giant quarantine with
  clean remainder split (ISSUES, counts verified).
- **MED-2 status precedence**: fail-closed by construction (default BLOCKED,
  blocking overwrites); test proves BLOCKED wins over ISSUES-class conditions.
- **MED-3/MED-4 null/duplicate validation**: the strict validator already
  rejects null state/question/qtype, non-string ids (including int-vs-string
  collisions), duplicate ids, and empty payloads; proof mismatches BLOCK. New
  explicit tests with non-vacuous unguarded-converter controls.
- **MED-5/MED-6 publish guards**: no-clobber, ignored-dir, atomic rename, and
  pre-publish audit of manifest + detached record were already present; the CLI
  now pins the OD reference to the in-code constant (overrides rejected;
  explicit `--allow-synthetic-od` opt-in for tests, recorded in the manifest)
  and refuses malformed JSONL lines with line-numbered errors.
- **MED-7 raw target_origin keys**: values emitted only as blake2b-128 hashes
  with SMALL_CELL=5 suppression; raw values never emitted.
- **HIGH-1/HIGH-2 reproducible artifacts**: the manifest records code hashes of
  every consumed module, canonical rows/OD-reference digests, the OD
  pin-verified flag, output file SHA/bytes, and the detached audit record; a
  determinism test proves byte-identical reproduction.
- **LOW-2/4/5/9/12/13**: null group_ids never collapse in the producer path
  (test with stack control); malformed lines refused with line numbers; status
  default is fail-closed BLOCKED with an enum invariant test; mask overlap
  documented in the exclusions note; shingle alpha-only filter disclosed;
  OD-side short-row count disclosed in `known_limitations`.

Out of this seat's scope (base-stack files owned by the lead line / pod-data
per the lead ownership ruling 15:39:01/15:39:59, not modified here): fixes
inside decisionbank_pipeline.py / external_disjoint.py / measure.py / the
compat wrappers themselves, and the req-3b near-duplicate candidate +
verification root channel (pod-data-owned; this writer integrates only the
exact reviewed root SHA the lead selects — the long-repro residual, 58 alpha
with edits every 10 tokens, remains OPEN until then and is disclosed in
manifest `known_limitations`). The stale REALNL-DATA-REPORT.md /
REALNL-DATA-RESULTS.json artifacts (wrong hashes/provenance, HIGH-1/HIGH-2/
MED-8/MED-9) are REMOVED per lead order 15:36:32/15:38:55; no historical
REPORT/RESULTS are landed. These do not propagate into this producer — its
validator fronts the converter, and its status logic and publish discipline
are independent — and the inherited residuals are disclosed in the manifest
as listed above.

## Baseline-shape finding under the frozen cap (lead facts: biggest=27085,
## quarantined=2117, insufficient=54, blocking=0)

With biggest component 27,085 of ~71,481 deduped rows (~38% > the frozen 5%
cap), the lead's 15:29:35 cap ruling quarantines that giant root in full
before any split math: it never enters the member set, so the old
E[train] ≈ 89% salt-infeasibility argument is moot for oversized roots —
the run proceeds on the cap-compliant remainder with ISSUES status and
aggregate quarantine counts (synthetic replication: 46% giant of 100 rows →
1 oversized root / 46 rows quarantined, 54 singletons split cleanly within
bands). The no-salt BLOCKED path is still proven with a cap-compliant
adversarial shape (23 equal 6-row components, n=138: the only in-band count
triple (18,2,3) puts test at 13.04% > 12%, so no whole-root salt can satisfy
80/10/10 ±2pp). The producer proves feasibility on the actual distribution
pre-binaries and fails cleanly with proof artifacts; whether the real run
passes depends on the post-quarantine component distribution, which only the
lead run can measure. Output is written only into the seat-private ignored
`wt/realnl-producer/data/` (symlink-isolation guarded by test).
