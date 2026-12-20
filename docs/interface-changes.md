# Interface changes

Record here any needed change to the interface contract in
docs/implementation-spec.md. Do not silently diverge from the spec. Each entry
names the spec section affected, the gap, and the needed change.

## 2026-12-20: runner seed passthrough (found by impl-docs)

- Spec section 4 requires every experiment to run at least 3 paired seeds.
  Spec section 5 keeps the `--seed` CLI arg on src/train.cpp.
- Gap: neither modal_run.py nor colab_run.py accepts a `--seed` argument or a
  generic extra-args passthrough, and pool/pool.py forwards its `--extra`
  value to those runners. The multi-seed protocol cannot run through the
  current runners.
- Needed change: add `--seed` (and ideally `--extra`) passthrough to
  modal_run.py and colab_run.py, forwarded to the training command. Spec
  section 5 assigns no owner for the runner scripts, so this needs a manager
  decision.
- Related: .gitignore lists `results.tsv` but not `results-jev.tsv`. Add
  `results-jev.tsv` so the new experiment log stays uncommitted, matching the
  results.tsv pattern. No owner is assigned for .gitignore either.
