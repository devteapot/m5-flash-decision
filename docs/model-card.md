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

Budget-scaled run through the Modal-Volume checkpoint pipeline (run tag
`20261221-015956-28df16`, seed 123, Tesla T4, **1200 s training budget**,
9593 steps ≈ 3.1 epochs). Same `src/model.cu` as the original baseline — the
improvement comes from training longer, not from an architecture change.

| metric | value | meaning |
|---|---|---|
| val_nll | **0.772066** | soft-target CE vs exact Bayes posterior (primary, lower better) |
| val_brier | **0.033468** | mean sum_k (p_k − target_k)² (lower better) |
| val_kl | **0.078018** | mean KL(target \|\| model) (lower better) |
| val_acc | **0.861000** | argmax agreement with target (higher better) |
| val_ece | **0.028272** | equal-mass-binned calibration error (lower better) |
| latency_ms | **1.527** | batch-1 forward pass, mean of 100 iterations |
| params | 1,071,488 | ~1.07 M |

**Paired context (seeds 42 + 123):** at the 1200 s budget the paired mean
val_nll is **0.7789** vs **0.8296** at the original 300 s budget (−0.051,
every metric better on both seeds) — the first confirmed improvement of the
research loop. Budget scaling curve (seed 42): 300 s → 0.8257, 600 s →
0.7900, 1200 s → 0.7857, 2400 s → 0.7759 (still descending).

**Bayes floor:** the exact-posterior targets have mean entropy
E[H(target)] = **0.694048 nats** (computed from the val split), and
val_nll = floor + val_kl exactly. This checkpoint sits 0.078 nats above the
floor; closing that gap (driving val_kl → 0) is the loop's definition of
SOTA on this task.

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
| `checkpoint.bin` | raw little-endian float32 weights, `num_params × 4` = **4,285,952 bytes**, no header. sha256 `71bc1f74dbf3215886a282e2e8c9df8ce32c5d062a6830007ced29c7221a6581` |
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
