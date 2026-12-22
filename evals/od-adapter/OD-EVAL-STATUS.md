# OD eval seat status — synthetic V180 benchmark on current main

Seat `od-eval`, branch `rig/od-eval` (rig/main `49c7ed2` + fix `539afec`;
benchmark run @ `539afec`, this report committed on top).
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

## 3. Benchmark metrics — real-model run COMPLETED on current main

Run under lead GO (2026-12-22 11:43Z), worktree `/home/carlid/dev/m5-od-eval-bench`
@ `539afec`, Modal T4. Jobs: train `edffd9e5` (exit 0, 254.3 s), infer `4ea2dc60`
(exit 0, 28.9 s). Evidence files: `evals/od-adapter/results/current_main_v180/`
(score_metrics.json, position_probs.jsonl, predictions.jsonl,
synthetic_v180_items.jsonl, train/infer log excerpts).

**Train** (2000 steps, seed 42, phase-1 V180 role-complete data, byte-identical
tokens to the historical dataset): val_nll **0.359660**, val_acc **0.908000**,
val_brier 0.056239, val_kl 0.109487, val_ece 0.014743, latency 1.597 ms,
peak VRAM 743.4 MB; `train_pool_ok=16/16`, `eval_pool_ok=16/16` (span pooling
active on the role-complete phase-1 data). Historical `c8a101c1` (old code):
val_nll 0.7915, val_acc 0.6715 — current main is substantially better.

**Checkpoint** (first current-format V180 checkpoint): 4,296,284 bytes =
92-byte header + 1,074,048 params × 4 (loop14 mu+tau included), sha256
`66225d1c603b122c34b2d44f28030e1508ab135fccf4bd16d9721fbb8f26b588`,
`--keep` download VERIFY OK against the volume sidecar; header parsed locally:
magic `M5CKPT1\0`, role_image_sha256 `c37cc58c197f…` (matches the data).

**Infer** (60 synthetic items, `odval` split, `[DECIDE]` fallback readout —
`eval_pool_ok=0/1` as designed for header-free items): infer_nll **1.220002**,
infer_acc 0.0 vs the uniform-target argmax (format.py writes uniform targets;
a trained model disagrees with them — pipeline-sanity metric, not task
accuracy). Historical `f8a5db3c`: infer_nll 1.2057, infer_acc 0.8667.

**Official score.py** (pinned cache, lead license/hash PASS 11:43:47Z; run with
`--data` = the synthetic items file only, never `opendecisions.jsonl`):

| Metric | Current main @539afec | Historical c92fc43 (reference) |
|---|---|---|
| capability | **27.96** | 31.41 |
| intelligence | **21.76** | 18.18 |
| calibration | **34.16** | 44.64 |
| accuracy choice / noul / score | **55% / 40% / 90%** | 40% / 60% / 0% |
| items / predicted | 60 / 60 | 60 / 60 |

Attribution: scored with the official OpenDecisions scorer
(jgeuter/OpenDecisions, CC-BY-SA-4.0, eval-only use). All 60 items are
project-generated synthetic V180 items — no OD rows were processed, and no
converted OD data exists or is published. noul accuracy near chance is
expected: the `true:`/`false:` option prefixes map to [UNK] in V180
(documented in `synthetic_v180.py`), so the model cannot distinguish the two
noul option lines. Metrics verify the end-to-end pipeline on current main,
not model quality (2000-step checkpoint, 60 synthetic items).

**Local pre-GPU verification** (all on current main): V180 coverage 98.08%;
role-complete format of the 60 items (vocab=180, len=[32,54], K∈{2,3}); C++
harness `rejected=0 headers=0 zero_header_rows=60` on `odval` and 0 rejected
on phase-1 val/train; `Dataset::load` validation all-pass on the exact `odval`
binaries (lens, K, outcomes, target sums, token range, `[DECIDE]` at len−1,
PAD-right) with a mock forward pass producing 60/60 valid adapter predictions;
`parse_infer.py` verified against the current `infer.cpp` output format.

## 4. Exact remaining code/checkpoint gaps for a future licensed real-OD eval

1. **Checkpoint format — CLOSED for V180 synthetic** (2026-12-22): the first
   current-format V180 checkpoint now exists (job `edffd9e5`, §3). Raw
   float32 checkpoints still load only for the pinned V=162 image; any future
   vocab size needs its own training run. **Still open for real OD**: no
   V ≥ 34,273 checkpoint exists (see gap 2).
2. **Vocabulary**: full OpenDecisions coverage needs V ≥ 34,273
   (od-measure/results.json); current checkpoints are V=162/V=180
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
   (`evals/phase0/.cache/ff0b640b…`). Lead granted eval-only use 2026-12-22
   11:43:47Z restricted to `--data` = synthetic items files (never
   `opendecisions.jsonl`); real-OD scoring still needs the applicable license
   and lead approval per use.
6. **K_MAX=8** fixed in adapter and model head (role-complete mode rejects
   K outside [1,8]).

## 5. Real-model benchmark run — COMPLETED 2026-12-22 (lead GO 11:43Z)

Worktree `/home/carlid/dev/m5-od-eval-bench` (detached @ `539afec`):

- `data/`: phase-1 V180 role-complete data regenerated with current
  `tasks/phase1/gen.py` (12000/2000/2000, seeds 42/123/456) — train/val/cal
  tokens and vocab **byte-identical** to the historical `m5-p1-ref` dataset;
  meta carries `option_roles` (role image `c37cc58c197f…`).
- `data/odval_*.bin`: the 60 synthetic items as split `odval` (role-complete,
  same vocab/fingerprint); `bench_items.jsonl` alongside.
- Jobs (both exit 0): train `edffd9e5` (`--max-steps 2000 --seed 42 --keep`,
  254.3 s), infer `4ea2dc60` (`--infer --num-examples 60 --split odval
  --seq-len 256`, 28.9 s). Post-processing: `parse_infer.py` → `adapter.py` →
  pinned `score.py --data bench_items.jsonl --json` (synthetic only).
- Reproduce: see job descs in `/home/carlid/dev/m5-flash-decision/pool/done/`
  and logs in `pool/logs/`; evidence copies in
  `evals/od-adapter/results/current_main_v180/`.
