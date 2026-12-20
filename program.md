# autoresearch: m5-flash-decision

Autonomous research loop for a SOTA decision model written in plain CUDA and C++.
No PyTorch. No frameworks. Custom kernels, custom training loop, custom inference.

## What this repo is

A decision model (causal transformer over observation-action sequences) trained
from scratch on a synthetic gridworld task. The entire stack is C++ and CUDA:
data loading, model forward/backward, optimizer, evaluation, and inference.

The repo follows the karpathy/autoresearch pattern. One file is editable.
Everything else is fixed infrastructure.

## File roles

| File | Role | Editable |
|------|------|----------|
| `prepare.py` | Data prep, dataset generation, metric definition | NO |
| `src/model.cu` | Model architecture, CUDA kernels, optimizer | YES |
| `src/model.h` | Model config struct and interface | NO |
| `src/train.cpp` | Training loop driver, eval, metric output | NO |
| `src/infer.cpp` | Inference driver (load weights, run forward) | NO |
| `src/common.h` | Tensor utilities, random, timing | NO |
| `CMakeLists.txt` | Build configuration | NO |
| `modal_run.py` | Run build+train on Modal GPU | NO |
| `colab_run.py` | Run build+train on Colab GPU | NO |
| `program.md` | These instructions | human edits |

## Setup (one time, before the loop)

1. Agree on a run tag with the human (e.g. `mar5`). Branch `autoresearch/<tag>` must not exist.
2. Create the branch: `git checkout -b autoresearch/<tag>`.
3. Read all in-scope files for full context.
4. Verify data exists: `data/train.bin`, `data/val.bin`, `data/meta.json`.
   If missing, run `python3 prepare.py` (CPU only, takes ~1 min).
5. Verify the build works: `python3 modal_run.py --build-only`
   (or `python3 colab_run.py --build-only` if Modal is unavailable).
6. Initialize `results.tsv` with the header row:
   `commit	val_action_ce	val_all_ce	acc	memory_gb	status	description`
7. Confirm setup with the human, then begin the loop.

## The experiment loop

LOOP FOREVER:

1. Check git state: `git log --oneline -3` and `git status`.
2. Read `results.tsv` to see what has been tried and what worked.
3. Edit `src/model.cu` with an experimental idea. This is the ONLY file you edit.
4. Commit: `git add src/model.cu && git commit -m "<short description>"`.
5. Run the experiment on GPU:
   `python3 modal_run.py > run.log 2>&1`
   (or `python3 colab_run.py > run.log 2>&1`)
6. Read results: `grep -E "^(val_action_ce|val_all_ce|acc|peak_vram_mb|training_seconds):" run.log`
7. If the grep is empty, the run crashed. `tail -n 40 run.log` for the error.
   Fix dumb bugs (typos, missing includes, wrong dims) and re-run.
   If the idea is fundamentally broken, log `crash` and revert.
8. Log to `results.tsv` (tab-separated, do NOT commit this file):
   - commit (7 chars), val_action_ce, val_all_ce, acc, memory_gb, status, description
9. If val_action_cimproved (lower), keep the commit. The branch advances.
10. If val_action_ce is equal or worse, `git reset --hard HEAD~1` to revert.

## Rules

**You CAN:**
- Modify `src/model.cu`. Everything in it is fair game: architecture, kernels,
  optimizer, hyperparameters, attention pattern, normalization, activations,
  attention pattern, model dimensions, batch size, learning rate, etc.
- Add new CUDA kernels inside `src/model.cu`.
- Change the model config struct values in `src/model.cu` (the struct is
  defined in `src/model.h` but you can change the defaults used in `src/model.cu`).

**You CANNOT:**
- Modify `prepare.py`, `src/model.h`, `src/train.cpp`, `src/infer.cpp`,
  `src/common.h`, `CMakeLists.txt`, `modal_run.py`, `colab_run.py`.
- Install new packages or add dependencies.
- Modify the evaluation harness or the metric definition.
- Change the dataset or the data format.

**The goal: get the lowest val_action_ce, and improve all metrics.**

`val_action_ce` is the primary metric: cross-entropy on action tokens, measured
on a held-out validation set. Lower is better. It directly measures decision
quality: how well the model predicts expert actions given observation history.

`val_all_ce` (cross-entropy on all tokens) and `acc` (action prediction
accuracy) are secondary metrics. A change is kept only if it improves
val_action_ce without materially regressing val_all_ce or acc. Record all
three metrics in results.tsv for every run.

**Fixed time budget: 300 seconds of training** (wall clock, excluding build
and data loading). Every experiment trains for exactly 300 seconds regardless
of model size or architecture. This makes results directly comparable.

**VRAM** is a soft constraint. Modest increases are acceptable for meaningful
gains. Do not blow up memory dramatically.

**Simplicity criterion.** All else equal, simpler is better. A 0.001 improvement
that adds 50 lines of hacky CUDA is probably not worth it. A 0.001 improvement
from deleting code is definitely worth it. An improvement of ~0 with much
simpler code is worth keeping.

**Timeout.** Each run should take ~5 minutes of training plus ~2-3 minutes of
build and data loading. If a run exceeds 15 minutes total, kill it and treat
it as a failure.

**Crashes.** If a run crashes (OOM, bug, etc.): if it is a dumb bug (typo,
missing include, wrong dimension), fix it and re-run. If the idea itself is
broken, log `crash` in the TSV, revert, and move on.

**NEVER STOP.** Once the loop begins, do NOT pause to ask the human if you
should continue. Do NOT ask "should I keep going?". The human expects you to
run indefinitely until manually stopped. If you run out of ideas, think harder:
re-read the in-scope files, try combining previous near-misses, try radical
architectural changes, optimize kernels, change the optimizer.

## Idea queue (things to try, in rough priority order)

Baseline first: run the unmodified `src/model.cu` to establish the baseline
val_action_ce. Then try:

### Architecture
- Replace learned positional embeddings with RoPE (rotary position embeddings).
- Replace RMSNorm with LayerNorm, or vice versa. Try pre-norm vs post-norm.
- Try SwiGLU vs GeLU vs ReLU vs SiLU in the MLP.
- Try grouped-query attention (GQA): fewer KV heads than Q heads.
- Try sliding window attention (local + global layers).
- Try value residual connections (ResFormer-style value embeddings).
- Try deeper/narrower vs shallower/wider. Change d_model, n_layers, n_heads.
- Try tying the LM head weight with the token embedding.
- Try adding a reward-conditioning token (Decision Transformer style).

### Optimizer
- Replace AdamW with Muon (Newton-Schulz orthogonalized momentum) for the
  hidden matrices, keep AdamW for embeddings and norms.
- Try different learning rates, warmup schedules, cosine decay.
- Try gradient clipping at different thresholds.
- Try different weight decay values, or decoupled vs coupled.

### Kernels (performance = more steps in the same 300s = lower loss)
- Fuse RMSNorm + residual into one kernel.
- Fuse the QKV projection into a single matmul.
- Write a flash-attention-style kernel (tiled, online softmax) to replace the
  materialize-then-softmax attention.
- Use tensor cores (WMMA/MMA instructions) for the matmuls.
- Fuse SwiGLU (gate * up + silu) into one kernel.
- Overlap data loading with compute (double buffering).
- Try FP16/BF16 for activations (keep FP32 master weights).

### Training
- Try different batch sizes (larger batch = fewer steps but more stable).
- Try gradient accumulation.
- Try different sequence lengths.
- Try curriculum: start with short episodes, increase length.

## Output format

The training script prints this at the end:

```
val_action_ce:    1.234567
val_all_ce:       0.987654
acc:              0.456789
training_seconds: 300.2
total_seconds:    312.5
peak_vram_mb:     1234.5
num_steps:        1234
num_params_M:     12.3
```

Extract the key metric with:
```
grep "^val_action_ce:" run.log
```
