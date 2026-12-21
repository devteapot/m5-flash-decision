# m5-flash-decision

This repo runs an autonomous research loop for a Jev-style decision model. The
model takes an unstructured state, a structured question, and an ordered list of
K options, and returns a calibrated probability distribution over the options in
one forward pass. It is written from scratch in plain CUDA and C++, with no
deep-learning framework. It trains on a synthetic decision task where the exact
Bayes posterior over the options is the training target, so calibration is
measurable against ground truth. The loop follows the karpathy/autoresearch
pattern.

## How the loop works

`program.md` holds the instructions for the research agent. `src/model.cu` is
the only file the agent edits. `prepare.py` and `src/train.cpp` are fixed
infrastructure.

Each experiment follows the same steps:

1. The agent edits `src/model.cu` and commits the change.
2. A rented GPU from Modal or Colab trains the model for the canonical budget
   of 38400 steps, submitted as `--max-steps 38400 --time-budget 7200` (the
   time budget is a safety cap only; a run that hits the cap below 38400 steps
   is inconclusive, never evidence).
3. The training script prints metrics. The primary metric is `val_nll`, the
   soft-target cross-entropy between the model distribution and the exact Bayes
   posterior on a held-out validation split. Lower is better.
4. The agent appends a row to `results-jev.tsv`.
5. The branch advances only when the evaluation protocol's KEEP gate is met
   (see below); a lower `val_nll` point estimate alone is not sufficient. If
   the gate is not met, the change is not merged. An already-merged change that
   later fails review is reverted with a new reviewed commit — never rewrite
   public history with `git reset --hard`.

`val_brier`, `val_kl`, `val_acc`, `val_ece`, and `latency_ms` are secondary
metrics. The step-defined budget makes results comparable across model
sizes and machines: every comparison uses exactly equal step counts, and faster
kernels lower wall-clock per step rather than changing the step count.

The evaluation protocol (full text in `program.md`, "Evaluation protocol") uses
seed tiers: 3 same-seed experiment/reference pairs (seeds 42, 123, 456) for
screening, 6 pairs for a final KEEP/DISCARD verdict, and 10 for close variants
or when ECE/another high-variance secondary metric is decisive. Single runs
are never evidence. Verdicts come from per-seed paired deltas with two-sided
97.5% Student-t intervals (k = t_0.9875,n-1) and a Bonferroni bound across the
four gates {`val_nll`, `val_brier`, `val_acc`, `val_ece`}: KEEP requires the
upper NLL interval bound below zero, upper Brier/ECE bounds <= 0, and the lower
accuracy bound >= 0 at the required tier; DISCARD requires the lower NLL bound
above zero, lower Brier/ECE bounds above zero, or the upper accuracy bound
below zero. Zero tolerance applies in both directions; everything else is
inconclusive. Confirmation panels use fresh seed numbers disjoint from every
earlier panel on that base; seen runs are never pooled with a fresh panel, and
same-code/same-seed reruns are deterministic reproductions, not independent
evidence. A completed pre-registered panel's verdict is final — more seeds
require a new pre-registered hypothesis. `val_kl` = `val_nll` - 0.694048 is an
identity (the constant Bayes floor), not an independent gate. Latency is
host-noise dominated: use interleaved same-worker A/B repeats, not a seed-t
interval.

## Files

Only `src/model.cu` changes during the loop. Every other file is fixed.

| File | Role |
| --- | --- |
| `program.md` | Instructions for the research agent |
| `docs/implementation-spec.md` | Authoritative interface contract for the current target |
| `docs/pivot-jev-style.md` | Design rationale for the pivot |
| `prepare.py` | Dataset generation and target computation |
| `src/model.cu` | Model architecture, CUDA kernels, optimizer |
| `src/model.h` | Model config struct and interface |
| `src/train.cpp` | Training loop driver, eval, metric output |
| `src/common.h` | Tensor utilities, dataset loader, random, timing |
| `src/infer.cpp` | v2 inference driver: loads meta.json + checkpoint, runs batch-1 eval_probs, prints per-example distributions + aggregate infer_nll/infer_acc |
| `CMakeLists.txt` | Build config. CUDA-only: configure fails with a clear error when nvcc is absent (no CPU fallback) |
| `modal_run.py` | Build and train on a Modal GPU |
| `colab_run.py` | Build and train on a Colab GPU |
| `pool/pool.py` | File-based GPU job queue |
| `docs/legacy-policy.md` | Legacy-prevention policy: scope, frozen-history allowlist, scanner rules |
| `tools/legacy_scan.py` | Read-only scanner; fails on legacy patterns in the main active path |
| `tools/test_legacy_scan.py` | Focused tests for the scanner (temporary fixtures) |
| `results-jev.tsv` | Experiment log for the current target, one row per run. Append-only frozen evidence (tracked on this branch) |
| `results.tsv` | Gridworld experiment history. Frozen |

## The model

The model is a bidirectional transformer encoder. Each example is a single
token sequence: `[CLS] state [SEP] question [SEP] option 1 [SEP] ... option K
[DECIDE] [PAD]`. All positions attend to all positions within the valid length.
Position encoding is RoPE. Attention alternates by layer. Every 3rd layer uses
full attention, and the others use a sliding window of 128. The hidden state at
the [DECIDE] position feeds a linear head that emits K_MAX logits. Logits beyond
the example's K are masked, and softmax over the K options gives the output
distribution. The options are encoded listwise, jointly in one sequence, not as
independent per-option passes.

## The dataset

`prepare.py` generates the dataset. Each example is a synthetic decision
problem. K options (2 to 8) each have a latent quality score drawn from
Uniform(0,1). Each option emits 2 to 4 observed attributes. Each observed value
is the latent score plus Gaussian noise, with sigma between 0.05 and 0.5 per
example. The state text describes the situation and lists the per-option
attributes. The question text asks for the best option. The target is the exact
Bayes posterior over which option has the highest latent score, computed by
numerical quadrature. prepare.py also stores the argmax label and one sampled
outcome per example for the calibration metrics.

Files in `data/`: `vocab.json` (token to id mapping), `train_tokens.bin` and
`val_tokens.bin` (uint16 little-endian token ids as flat arrays),
`train_len.bin` and `val_len.bin` (int32 valid sequence lengths),
`train_target.bin` and `val_target.bin` (float32 target distributions,
row-padded to K_MAX = 8), `train_k.bin` and `val_k.bin` (int32 option counts),
`train_outcome.bin` and `val_outcome.bin` (int32 sampled outcomes), and
`meta.json` (vocab size, sequence length, split sizes, special token ids,
generator seed). The same files exist with a `cal_` prefix for the calibration
split. Sequences pad to 256 tokens. The splits are 50,000 train examples (seed
42), 5,000 validation examples (seed 123), and 5,000 calibration examples (seed
456). The calibration split is held out for temperature scaling and conformal
work.

## Quick start

Run these from the repo root.

Generate the dataset. The generator runs on CPU and writes `data/`. Skip this
step if `data/` already exists.

```bash
python3 prepare.py
```

Verify the build on a Modal GPU without training:

```bash
python3 modal_run.py --build-only
```

Train on a Modal GPU (canonical flags — always pass them explicitly, never
rely on runner defaults):

```bash
python3 modal_run.py --gpu T4 --max-steps 38400 --time-budget 7200 --seed 42
```

Or train on a Colab GPU:

```bash
python3 colab_run.py --gpu T4 --max-steps 38400 --time-budget 7200 --seed 42 \
  --exec-timeout 9000
```

Or submit a run to the local GPU pool:

```bash
python3 pool/pool.py submit --worktree . --desc "baseline" --time-budget 7200 --extra "--max-steps 38400 --seed 42"
```

A short smoke run uses a reduced time budget (diagnostic only — never compare
against canonical 38400-step runs):

```bash
python3 modal_run.py --gpu T4 --time-budget 60
```

Run v2 inference on a checkpoint (no budget needed; ships the local
checkpoint.bin, or uses the volume's latest when absent):

```bash
python3 modal_run.py --infer --num-examples 16
```

There is no local CPU build: CMake requires CUDA and fails clearly when nvcc is
absent (the legacy gridworld CPU reference was removed; see
docs/legacy-policy.md). Verify with the GPU build check and the short smoke run
above.

## Requirements

You need these tools on the machine that launches runs:

- Modal CLI authenticated, or the colab CLI with ADC auth.
- cmake 3.18 or newer.
- A C++17 compiler.

For Colab, authenticate once with `colab --auth=adc new -s setup`. You do not
need a local GPU. GPU runs happen on Modal or Colab.

## Current status

The pivot to the Jev-style decision target is complete; the interface contract
is `docs/implementation-spec.md`. The gridworld stack is verified history (best
run: `val_action_ce` 0.3225, `acc` 0.8777 — see `results.tsv`) and is preserved
as frozen evidence along with `docs/pivot-jev-style.md`, `docs/research/`, and
`docs/reflections.md`.

The active protocol is the canonical step-defined budget adopted 2026-12-21
after the budget-scaling probe (see `docs/reflections.md`):

- **Canonical budget: 38400 steps.** Submit every experiment as
  `--max-steps 38400 --time-budget 7200` — the 7200 s time budget is a safety
  cap only (Modal runner timeout: 9000 s; Colab's local `--exec-timeout`
  defaults to 3600 s, so pass `--exec-timeout 9000` for canonical runs). Never
  define the budget in seconds and never compare runs with different step
  counts; a run truncated below 38400 steps is inconclusive.
- **Reference main** (commit `3244573`, pre-GQA + muon_lr 0.00125): seed 42
  val_nll 0.712889, seed 123 val_nll 0.731565, seed 456 val_nll 0.7382; paired
  mean (42+123) 0.7222, 3-seed mean 0.7275. Bayes floor = 0.694048 nats.
- `results-jev.tsv` is the active experiment log (90+ rows and growing).
  Append rows only — it is frozen evidence; never rewrite or delete rows. It
  is tracked on this branch (also listed in `.gitignore` for when tracking is
  dropped).
- Both runners pass `--seed` (default 42) and `--max-steps` through to the
  training script; always submit with explicit canonical flags rather than
  relying on runner defaults.
- The build is CUDA-only: CMake fails clearly when nvcc is absent. There is no
  CPU model for the current target; the legacy gridworld CPU reference was
  removed (see `docs/legacy-policy.md`).
- Inference: `src/infer.cpp` is a v2 driver built by CMake alongside `train`
  (batch-1 `eval_probs` CLI; see `docs/implementation-spec.md` section 7).
  `modal_run.py --infer` runs it remotely. All runners require an explicit
  `--time-budget` for training runs (canonical 7200 + `--max-steps 38400`; no
  silent default) — build-only/infer need none, and `pool/pool.py submit`
  requires it.
- Legacy prevention: `python3 tools/legacy_scan.py` scans the main active path
  and fails on legacy gridworld / pre-pivot patterns; frozen history is
  allowlisted. Policy and rules: `docs/legacy-policy.md`. Tests:
  `python3 tools/test_legacy_scan.py`.
