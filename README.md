# m5-flash-decision

This repo runs an autonomous research loop for a decision-model transformer. A decision model is a causal transformer over observation and action sequences. The model is written from scratch in plain CUDA and C++, with no deep-learning framework. It trains on a synthetic gridworld task. The goal is to predict expert actions from observation history. The loop follows the karpathy/autoresearch pattern.

## How the loop works

`program.md` holds the instructions for the research agent. `src/model.cu` is the only file the agent edits. `prepare.py`, `src/train.cpp`, and `src/infer.cpp` are fixed infrastructure.

Each experiment follows the same steps:

1. The agent edits `src/model.cu` and commits the change.
2. A rented GPU from Modal or Colab trains the model for a fixed budget of 300 seconds.
3. The training script prints metrics. The key metric is `val_action_ce`, cross-entropy on action tokens over a held-out validation set. Lower is better.
4. The agent appends a row to `results.tsv`.
5. The commit stays if `val_action_ce` improved. If not, the agent reverts it with `git reset --hard HEAD~1`.

`val_all_ce` and `acc` are secondary metrics. They add context but do not drive keep or revert decisions. The fixed budget makes results comparable across model sizes. Faster kernels fit more training steps into the same 300 seconds.

## Files

Only `src/model.cu` changes during the loop. Every other file is fixed.

| File | Role |
| --- | --- |
| `program.md` | Instructions for the research agent |
| `prepare.py` | Dataset generation and metric definition |
| `src/model.cu` | Model architecture, CUDA kernels, optimizer |
| `src/model_cpu.cpp` | CPU reference model with the same interface |
| `src/model.h` | Model config struct and interface |
| `src/train.cpp` | Training loop driver, eval, metric output |
| `src/infer.cpp` | Inference driver, loads weights and runs forward |
| `src/common.h` | Tensor utilities, random, timing |
| `CMakeLists.txt` | Build config. Uses CUDA when nvcc exists, else the CPU reference |
| `modal_run.py` | Build and train on a Modal GPU |
| `colab_run.py` | Build and train on a Colab GPU |
| `results.tsv` | Experiment log, one row per run. Gitignored |

## The dataset

`prepare.py` generates the dataset. The task is a partially observable gridworld. An agent crosses an 8x8 grid with random walls. It starts at a random cell and moves to a random goal. The expert policy takes the shortest path, found by breadth-first search. Each episode becomes a token sequence of observation and action tokens.

Each timestep takes 6 tokens: `[agent_x, agent_y, goal_x, goal_y, walls_bitmap, action]`. Coordinates run from 0 to 7. The walls bitmap holds 4 bits, one per direction. A set bit means a wall or the grid edge lies in that direction. Action tokens carry an offset of 128, so they stay apart from observation bytes. The four actions are up, right, down, and left, with ids 0 to 3. A sequence starts with BOS=255, ends with EOS=254, and pads to 256 tokens with PAD=253. The vocab size is 256. The split is 20,000 train episodes and 2,000 validation episodes.

## Quick start

Run these from the repo root.

Generate the dataset. It runs on CPU and takes about a minute. Skip this step if `data/` already exists.

```bash
python3 prepare.py
```

Train on a Modal GPU:

```bash
python3 modal_run.py --gpu T4
```

Or train on a Colab GPU:

```bash
python3 colab_run.py --gpu T4
```

Smoke test on local CPU. CMake falls back to `src/model_cpu.cpp` when nvcc is absent:

```bash
cmake -B build && cmake --build build -j8 && ./build/train --data data --time-budget 60 --d-model 64 --n-layers 2 --d-ff 256 --n-heads 4 --seq-len 128 --batch-size 8
```

The smoke test writes `checkpoint.bin` in the repo root. Git ignores it.

## Requirements

You need these tools on the machine that launches runs:

- Modal CLI authenticated, or the colab CLI with ADC auth.
- cmake 3.18 or newer.
- A C++17 compiler.

For Colab, authenticate once with `colab --auth=adc new -s setup`. You do not need a local GPU. GPU runs happen on Modal or Colab.

## Current status

Some parts are verified. Others are not.

- The CPU reference stack in `src/model_cpu.cpp` is verified. The smoke test above reaches `val_action_ce` 1.30 and `acc` 0.48 after 60 seconds on this machine.
- The CUDA model in `src/model.cu` is not verified. It was written fast and has never compiled. Fixes are in progress.
- `modal_run.py` and `colab_run.py` are untested. `colab_run.py` does not yet pass `--auth=adc` to the colab CLI.
- The dataset in `data/` is already generated.
