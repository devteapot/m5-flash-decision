---
language: en
license: other
tags:
  - cuda
  - from-scratch
  - decision-model
  - system-1
  - calibration
---

# m5-decision-model

A Jev-style **System-1 decision model** trained and served by a **custom stack
written in plain CUDA and C++** — no PyTorch, no frameworks, custom kernels,
custom training loop, custom inference. Built by an autonomous research loop
(karpathy/autoresearch pattern) that sweeps architecture, optimizer and
calibration ideas on GPU and keeps only changes that improve **all** metrics.

**Task.** Input: an unstructured state description + a structured question + an
ordered list of K options (2–8). Output: a **calibrated probability
distribution over the K options in ONE forward pass** (~1.5 ms batch-1 on a T4).
Zero autoregressive decoding. Designed for agent-loop routing, triage and
scoring.

**Code:** https://github.com/devteapot/m5-flash-decision (branch
`autoresearch/dec20`)

## This checkpoint

Canonical-budget run through the Modal-Volume checkpoint pipeline (run tag
`20261221-021837-3e5f5b`, seed 42, Tesla T4, **38400 steps ≈ 12.3 epochs**,
~4800 s training). Same `src/model.cu` as the original baseline — the
improvement comes from training to convergence, not from an architecture
change. This is the best run measured on **all** metrics so far.

| metric | value | meaning |
|---|---|---|
| val_nll | **0.743737** | soft-target CE vs exact Bayes posterior (primary, lower better) |
| val_brier | **0.019635** | mean sum_k (p_k − target_k)² (lower better) |
| val_kl | **0.049689** | mean KL(target \|\| model) (lower better) |
| val_acc | **0.892000** | argmax agreement with target (higher better) |
| val_ece | **0.014454** | equal-mass-binned calibration error (lower better) |
| latency_ms | **1.522** | batch-1 forward pass, mean of 100 iterations |
| params | 1,071,488 | ~1.07 M |

**Budget scaling curve (seed 42, identical code):** 2387 steps → nll 0.8257,
4738 → 0.7900, 9563 → 0.7857, 17386 → 0.7759, **38402 → 0.7437** — still
descending at 12 epochs with no overfitting turn. Paired means (seeds 42 +
123): 300 s-era 0.8296 → 1200 s 0.7789 → 2400 s 0.7658. The original 300 s
baseline was under-trained at 0.76 epochs; the loop's first confirmed
improvement was budget scaling, not an architecture change.

**Bayes floor:** the exact-posterior targets have mean entropy
E[H(target)] = **0.694048 nats** (computed from the val split), and
val_nll = floor + val_kl exactly. This checkpoint sits **0.050 nats** above
the floor (down from 0.132 at the original baseline); closing that gap
(driving val_kl → 0) is the loop's definition of SOTA on this task.

Validation split: 5,000 held-out synthetic exact-posterior decision problems
(generator: `prepare.py`, see repo `docs/implementation-spec.md`).

## Architecture

Bidirectional transformer encoder, written as 35 custom CUDA kernels in
`src/model.cu`:

- d_model 128, 4 layers, ff 512, 4 heads, vocab 162, max_seq_len 256, K_MAX 8
- pre-RMSNorm, SwiGLU MLP, no biases, RoPE (base 10000)
- alternating attention: full attention every 3rd layer, sliding window 128 elsewhere
- listwise option encoding: `[CLS] state [SEP] question [SEP] (option [SEP])* [DECIDE]`
- readout at the `[DECIDE]` position → `[d_model, K_MAX]` logits → mask k ≥ K →
  softmax over K options
- uint16 token input; **zero atomicAdd** — all reductions fixed-order, so
  repeated runs with the same seed are **bit-identical** (verified)

## Training

Custom CUDA training loop (`src/train.cpp` + kernels in `src/model.cu`):

- soft-target cross-entropy against the **exact Bayes posterior** over the best
  option (Simpson quadrature, verified to 2e-10 against an independent reference)
- Muon + AdamW hybrid optimizer (Muon for 2D matrices, AdamW for
  embeddings/norms/head), momentum 0.95, Newton-Schulz 5
- 300 s wall-clock budget on one Tesla T4 (Modal), ~2380 steps
- deterministic given (seed, step count)

## Files

| file | description |
|---|---|
| `checkpoint.bin` | raw little-endian float32 weights, `num_params × 4` = **4,285,952 bytes**, no header. sha256 `0e3dd1b36c006a8e531e9438f6e680b2681c05412c24ef9bc71b68a061ae57f2` |
| `vocab.json` | 162-token vocabulary (PAD=0, UNK=1, CLS=2, SEP=3, DECIDE=4) |
| `meta.json` | dataset/model config (vocab size, max seq len, k_max, split sizes) |

**Weight layout** (flat float32 array, in order): `tok_emb[V, d]`; per layer
`ln1, q, k, v, out, ln2, gate, up, down`; then `ln_final`, `head[d, k_max]`.
V=162, d=128, L=4, ff=512, k_max=8. `load()` in `src/model.cu` validates the
exact byte size (`num_params × 4`).

## Usage

Inference is a single forward pass: tokenize with `vocab.json` using the
layout above, run the encoder, read the softmax distribution at the `[DECIDE]`
position, mask to the first K entries. Reference implementation:
`src/model.cu` (`eval_probs`) and `src/infer.cpp` in the GitHub repo.
Training reproduction: `python3 prepare.py && python3 modal_run.py --keep`
(Modal) or `python3 colab_run.py` (Colab).

## Research loop

This checkpoint is one entry in `results-jev.tsv`. The loop (see `program.md`)
edits only `src/model.cu`, runs each idea on GPU via a job pool (Modal + Colab),
and keeps a change only if it improves val_nll without regressing brier, kl,
acc or ece. Manager reflections after each wave live in `docs/reflections.md`.

## Limitations

- Trained on synthetic exact-posterior decision problems only; real-world
  transfer is untested.
- ~1.07 M params — deliberately small for ~1.5 ms batch-1 latency; quality
  ceiling is correspondingly modest.
- Weights are a raw float32 dump with no magic bytes; validity = exact size
  match against the config in `meta.json`.
