# OD eval seat status — synthetic V180 benchmark on current main

Seat `od-eval`, branch `rig/od-eval` @ `539afec` (rig/main `49c7ed2` + fix).
Date: 2026-12-22. Scope: synthetic V180 only — no raw OD rows, no vocab
expansion, no OD training, no converted-data publication, no T=1024 probe.

## 1. Tests on current main (evidence: `python3 -m unittest discover -s evals/od-adapter -p 'test_*.py'`)

73 tests: **65 pass, 8 skip** (skips are the licensed-pinned-cache tests;
`evals/phase0/.cache/ff0b640b…/` is absent from this worktree). C++ consumer
harness builds clean under `-Wall -Wextra -Werror` and all `TestOptionRoleCppConsumer`
tests pass.

## 2. Concrete defect found and fixed (commit `539afec`, pushed)

The approved synthetic V180 real-model benchmark was unrunnable on current main:

- `synthetic_v180.py` state prose used `"option N has …"`, which
  `format.py --emit-option-roles` (`validate_a1_state_for_option_roles`) and the
  C++ span validator (`validate_sequence_spans`, pre-first-SEP header candidates)
  both reject fail-closed. Reproduced: `ValueError: item v180-choice-0:
  --emit-option-roles rejects option-like pre-SEP state prose at token 1`.
- Legacy default output separately fails the current C++ loader:
  `meta.json: missing required key 'sep_token'` (harness exit 5), and old V180
  phase-1 data fails `load_roles`: "missing option_roles and vocab is not the
  pinned V=162 legacy image" (exit 5).

Fix: state prose now `"choice N has …"` (token `choice` is in the V180 vocab,
id 127) → zero pre-SEP header candidates → every row keeps the ordinary A1
`[DECIDE]` fallback readout, the same readout path the historical benchmark
(`c92fc43`) exercised. V180 coverage unchanged: **98.08%** (2080 tokens; only
`true`/`false` OOV). Also replaced the machine-local vocab path with the
repo-local `tasks/phase1/gen.py` `build_vocab()` (verified byte-identical to
`m5-p1-ref/data/vocab.json`), keeping a `--vocab` override.

Regression test `test_synthetic_v180_generator_output_is_role_complete_compatible`
(test_format.py) pins generator → opt-in CLI → C++ harness `load` +
`expect-spans-accept` (`rejected=0, headers=0, zero_header_rows=N`); verified it
fails on the unfixed generator with the original guard error.

## 3. Local benchmark metrics (current main, no GPU)

| Check | Result | Evidence |
|---|---|---|
| Test suite | 73 tests, 65 pass + 8 licensed-cache skips | unittest discover |
| Synthetic item V180 coverage | 98.08% (only `true`/`false` OOV) | `synthetic_v180.py --verify` |
| Role-complete format of 60 items | 60 examples, vocab=180, len=[32,54], K∈{2,3} | `format.py --emit-option-roles` |
| C++ consumer load + spans (odval) | `rejected=0 headers=0 zero_header_rows=60` | `option_roles_cpu_test` harness |
| C++ consumer load + spans (phase-1 val/train) | val: 2000 rows, 0 rejected, 8037 headers; train: 12000 rows, 0 rejected | harness `expect-spans-accept` |
| Infer data-path dry-run on exact `odval` binaries | `Dataset::load` validation all pass (lens, K, outcomes, target sums, token range, `[DECIDE]` at len−1, PAD-right); mock forward pass → 60/60 adapter predictions, exact label sets, prob sums = 1 | local dry-run script |
| `parse_infer.py` vs current `infer.cpp` output format | parses header lines + example lines correctly | local simulated log |

Real-model metrics (capability / intelligence / calibration / infer_nll /
infer_acc on current main) are **not yet produced** — they require the two GPU
jobs in §5, held pending lead GO (requested 11:41Z + 11:42Z, unanswered).

Historical real-model metrics (commit `c92fc43`, old pipeline, **not** current
main — listed for reference only): capability 31.41, intelligence 18.18,
calibration 44.64, infer_nll 1.2057, infer_acc 0.8667, 60 items
(train job `c8a101c1` 2000 steps seed 42; infer job `f8a5db3c`).

## 4. Exact remaining code/checkpoint gaps for a future licensed real-OD eval

1. **Checkpoint format**: current `decode_checkpoint` (src/option_roles.h)
   requires the 92-byte header (`M5CKPT1\0` + role-image sha256 + num_params +
   payload bytes); raw float32 checkpoints load only for the pinned V=162
   image. The historical V180 checkpoint (4,295,168 B, sha256 `a8a051f7…`,
   Modal volume `m5-checkpoints/20261222-021426-6ec0ce/checkpoint.bin`) fails
   closed. **No current-format V180 checkpoint exists** — a fresh GPU train run
   on current main is required (staged, see §5).
2. **Vocabulary**: full OpenDecisions coverage needs V ≥ 34,273
   (od-measure/results.json); current synthetic checkpoints are V=162/V=180
   (~95%+ OOV on real OD text). Vocab expansion is license-gated.
3. **Real OD prose vs the role-complete guard**: real OD rows are verbatim
   licensed data and cannot be reworded. Any row whose pre-SEP state prose
   contains an `option <digit>:`-like header candidate is rejected by
   `format.py --emit-option-roles` and by the C++ span validator, while legacy
   output cannot load. Resolution needs either a measured prevalence count
   (aggregate-only measurement over the pinned cache — license-gated) or a
   separately designed pooled layout (design decision for reviewer/lead).
4. **Sequence length**: T=256 current; T=1024 + P1 state-truncation covers 100%
   of OD rows (od-measure) but the T=1024 Gate-C timing/VRAM probe is unapproved.
5. **Official scoring**: `score.py` lives in the licensed pinned cache
   (`evals/phase0/.cache/ff0b640b…`); use requires the applicable license and
   lead approval. With `--data` pointed at synthetic items only, no raw OD rows
   are processed.
6. **K_MAX=8** fixed in adapter and model head (role-complete mode rejects
   K outside [1,8]).

## 5. Staged real-model benchmark run (awaiting lead GO)

Worktree `/home/carlid/dev/m5-od-eval-bench` (detached @ `539afec`):

- `data/`: phase-1 V180 role-complete data regenerated with current
  `tasks/phase1/gen.py` (12000/2000/2000, seeds 42/123/456) — train/val/cal
  tokens and vocab **byte-identical** to the historical `m5-p1-ref` dataset;
  meta carries `option_roles` (role image `c37cc58c197f…`).
- `data/odval_*.bin`: the 60 synthetic items as split `odval` (role-complete,
  same vocab/fingerprint); `bench_items.jsonl` alongside.
- C++ harness: all splits load, 0 rejected (see §3).

Commands (historical actuals: train 284 s / 743 MB peak VRAM; infer 30 s):

```
python3 /home/carlid/dev/m5-flash-decision/pool/pool.py submit \
  --worktree /home/carlid/dev/m5-od-eval-bench --provider modal --gpu T4 \
  --time-budget 1800 --extra "--max-steps 2000 --seed 42 --keep" \
  --desc "od-eval: synthetic V180 real-model e2e TRAIN (lead GO)"
python3 /home/carlid/dev/m5-flash-decision/pool/pool.py submit \
  --worktree /home/carlid/dev/m5-od-eval-bench --provider modal --gpu T4 \
  --time-budget 600 --extra "--infer --num-examples 60 --split odval --seq-len 256" \
  --desc "od-eval: synthetic V180 real-model e2e INFER (lead GO)"
```

Then locally: `parse_infer.py` on the infer log → `adapter.py` → pinned
`score.py predictions.jsonl --data bench_items.jsonl --json` (cache use needs
lead approval; `--data` is the synthetic items file, no raw OD rows).
