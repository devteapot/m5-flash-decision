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
the only file the agent edits. `prepare.py`, `src/train.cpp`, and
`src/infer.cpp` are fixed infrastructure.

Each experiment follows the same steps:

1. The agent edits `src/model.cu` and commits the change.
2. A rented GPU from Modal or Colab trains the model for a fixed budget of 300
   seconds.
3. The training script prints metrics. The primary metric is `val_nll`, the
   soft-target cross-entropy between the model distribution and the exact Bayes
   posterior on a held-out validation split. Lower is better.
4. The agent appends a row to `results-jev.tsv`.
5. The commit stays if `val_nll` improved. If not, the agent reverts it with
   `git reset --hard HEAD~1`.

`val_brier`, `val_kl`, `val_acc`, `val_ece`, and `latency_ms` are secondary
metrics. A change is kept only if it improves `val_nll` without materially
regressing them. The fixed budget makes results comparable across model sizes.
Faster kernels fit more training steps into the same 300 seconds. Every
experiment runs at least 3 paired seeds, because single-run deltas below 0.05
NLL are noise.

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
| `src/infer.cpp` | Inference driver, loads weights and runs forward |
| `src/common.h` | Tensor utilities, dataset loader, random, timing |
| `src/model_cpu.cpp` | CPU reference model. Gridworld-specific. The port to the current target is unresolved |
| `CMakeLists.txt` | Build config. Uses CUDA when nvcc exists, else the CPU reference |
| `modal_run.py` | Build and train on a Modal GPU |
| `colab_run.py` | Build and train on a Colab GPU |
| `pool/pool.py` | File-based GPU job queue |
| `results-jev.tsv` | Experiment log for the current target, one row per run. Gitignored |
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

Train on a Modal GPU:

```bash
python3 modal_run.py --gpu T4
```

Or train on a Colab GPU:

```bash
python3 colab_run.py --gpu T4
```

Or submit a run to the local GPU pool:

```bash
python3 pool/pool.py submit --worktree . --desc "baseline"
```

A short smoke run uses a reduced time budget:

```bash
python3 modal_run.py --gpu T4 --time-budget 60
```

A local CPU smoke test needs a CPU reference implementation of the current
architecture. That port is unresolved, so use the GPU build check and the short
smoke run above for verification until it lands.

## Requirements

You need these tools on the machine that launches runs:

- Modal CLI authenticated, or the colab CLI with ADC auth.
- cmake 3.18 or newer.
- A C++17 compiler.

For Colab, authenticate once with `colab --auth=adc new -s setup`. You do not
need a local GPU. GPU runs happen on Modal or Colab.

## Current status

The repo is mid-pivot from the gridworld target to the Jev-style decision
target. The interface contract is `docs/implementation-spec.md`.

- The gridworld stack is verified history. The best gridworld run reached
  `val_action_ce` 0.3225 and `acc` 0.8777. See `results.tsv` for the full log.
- The dataset generator, model, and training driver for the current target are
  defined by the spec. Verification runs through GPU jobs in the pool after
  integration.
- The CPU reference in `src/model_cpu.cpp` is gridworld-specific. A CPU path
  for the current architecture is unresolved.
- `results-jev.tsv` starts with the header row only. The first baseline run of
  the current target has not happened yet.
- `modal_run.py` and `colab_run.py` do not yet pass a `--seed` argument through
  to the training script. The multi-seed evaluation protocol needs this. See
  `docs/interface-changes.md`.
