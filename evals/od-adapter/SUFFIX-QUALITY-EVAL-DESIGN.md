# P1 suffix quality evaluation design

Status: synthetic CPU fixture and design only. No real-OD run, training, GPU
submit, raw-data commit, or model-quality claim is authorized by this document.
Pod-data must first file a new SHA that resolves the `fafdbaa` review ISSUES and
obtain re-review.

## Ownership and sequence shapes

Pod-model owns the synthetic fixture in `test_suffix_quality.py` and this
evaluation design. Pod-data owns the later real-OD implementation and evidence.

T512 is the synthetic unit-fixture shape. The real-OD census has two infeasible
rows at T512, so T512 is not a full-coverage shape. T1024 is the first
full-coverage real-OD P1 candidate: 39 rows need state truncation and zero rows
are infeasible. This is not a training or execution GO.

## Synthetic unit fixture

The fixture uses 650 synthetic state tokens and two synthetic options. Every
row exceeds T512 before P1. P1 keeps the state prefix and drops only the state
suffix. Tests validate the instructions, options, special tokens, and final
`[DECIDE]` against the full formatting path.

The three cases are:

| Case | Decisive marker position | Expected mock result |
|---|---|---|
| Retained | Inside the kept state prefix | Full and P1 metrics match |
| Dropped | Inside the dropped state suffix | Full accuracy 1.0, P1 accuracy 0.0 |
| Neutral | A non-decisive marker in the dropped suffix | Full and P1 metrics match |

A deterministic mock scorer maps the decisive marker to option zero. The dropped
case also increases mock NLL. These checks prove that the evaluation can detect
a known suffix effect. They say nothing about a real model.

## Later real-OD evaluation

Before any run, preregister the exact lead-line code SHA, pod-data SHA, and
source-data SHA. Preregister the vocab file and canonical hashes, role image,
checkpoint SHA, parameter count, runtime, provider, row cohorts, and metrics.
Include the hashed row-index truncation manifest required by the `fafdbaa`
MED-3 finding.

Use the Gate-B-selected vocab. For the current V180 preserve-and-append
candidate V34282, this lead line's canonical Gem4 formula is
`920,704 + 128 * V`, giving 5,308,800 parameters. Pod-data reported the role
image `a13de52580aa942f0a7e72813f993e29821b7b721161c6b1c1d51603a8bd392c`.
Recompute the actual role image, vocab SHA, checkpoint SHA, and parameter count
on the exact selected code and data before any run. These are contract values,
not approval.

The proposed comparison is:

| Arm | Shape | Purpose |
|---|---|---|
| Full context | T4096 without P1 | Cover every census row without state truncation |
| P1 | T1024 with state-prefix retention | Measure the effect on the 39 altered rows |
| Control | Rows whose original length is at most 1024 | Require token-identical inputs in both arms |

T4096 is a proposed full-context arm, not an approved GPU shape. The census
maximum is 2,213 tokens. Gate-C must measure the selected actual shapes before
any execution.

Use the same compatible checkpoint, provider, and runtime for both arms.
Cross-provider differences are not confirmatory. Run `infer --eval-only` on
inputs that omit `target/outcome`. Use `parse_infer.py` and `adapter.py` to
produce scorer-ready predictions. C++ eval-only output carries predictions but
no NLL or accuracy. Report official aggregate metrics from the pinned local
`score.py` for the altered cohort and the full census.

Abort the evaluation if any control cohort differs, any non-state span changes,
the truncation manifest is absent, or the vocab, role image, checkpoint, or
runtime identity differs. Keep row-level predictions and converted data in
ignored storage. Publish aggregate counts and deltas only.

The synthetic mock result and any later descriptive delta require separate
reviewer disposition. Neither is a promotion claim.

## Current blockers

- Pod-data `fafdbaa` has review ISSUES and needs a new SHA and re-review before
  the later real-OD implementation and evidence.
- A compatible expanded checkpoint for this lead line's exact role and vocab
  identity binding is absent. This line does not accept legacy V180 role-only
  checkpoints.
- At filing, this suffix branch's exact-HEAD review and any required insertion GO
  are pending. Gate-C actual-shape evidence is absent.
- External license, disjointness, training, merge, and release gates remain as
  stated in `REAL-NL-TRAINING-PLAN.md`. This document grants none of those
  approvals.
