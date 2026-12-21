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
`20261221-050045-1ce1e8`, seed 42, Tesla T4, **38400 steps ≈ 12.3 epochs**,
~4800 s training, **muon_lr 0.00125**). This is the best run measured on
**all** metrics so far — the loop's second paired-confirmed keeper (after
budget scaling). The architecture is the original 4-head MHA encoder; a GQA
variant was paired-confirmed at the old LR, then **reverted** after a combo
test showed a negative GQA x LR interaction (see "Research loop" below).

| metric | value | meaning |
|---|---|---|
| val_nll | **0.712889** | soft-target CE vs exact Bayes posterior (primary, lower better) |
| val_brier | **0.006673** | mean sum_k (p_k − target_k)² (lower better) |
| val_kl | **0.018840** | mean KL(target \|\| model) (lower better) |
| val_acc | **0.940000** | argmax agreement with target (higher better) |
| val_ece | **0.011643** | equal-mass-binned calibration error (lower better) |
| latency_ms | **1.538** | batch-1 forward pass, mean of 100 iterations |
| peak_vram_mb | 743.6 | training peak |
| params | 1,071,488 | ~1.07 M |

**Paired confirmation (seeds 42 + 123, both at exactly 38400 steps):**
muon_lr 0.00125 paired mean val_nll **0.7222** vs the previous canonical
paired mean **0.7595** (−0.0372; seed 42: 0.7129 vs 0.7437, seed 123:
0.7316 vs 0.7752). All five metrics improve on both seeds and on paired
means. Seed-123 run of this checkpoint: nll 0.731565, brier 0.015943, kl
0.037516, acc 0.902, ece 0.022118.

**Budget scaling curve (seed 42, pre-keeper code):** 2387 steps → nll
0.8257, 4738 → 0.7900, 9563 → 0.7857, 17386 → 0.7759, 38402 → 0.7437;
then muon_lr 0.00125 at 38400 steps → **0.7129**. The original 300 s
baseline was under-trained at 0.76 epochs; the loop's confirmed keepers are
budget scaling and the LR retune at convergence.

**Bayes floor:** the exact-posterior targets have mean entropy
E[H(target)] = **0.694048 nats** (computed from the val split), and
val_nll = floor + val_kl exactly. This checkpoint sits **0.019 nats** above
the floor (down from 0.132 at the original baseline); closing the remaining
gap (driving val_kl → 0) is the loop's definition of SOTA on this task.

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
  embeddings/norms/head), momentum 0.95, Newton-Schulz 5; **muon_lr
  0.00125** (retuned at the 38400-step canonical budget — paired-confirmed
  keeper; the LR x budget interaction is real: 0.00125 was worse at the
  old 2387-step budget)
- canonical 38400-step budget on one Tesla T4 (Modal), submitted as
  `--max-steps 38400 --time-budget 7200` (7200 s safety cap; ~4800 s training).
  The original 300 s / ~2380-step wall-clock budget is frozen history
  (under-trained at 0.76 epochs — see "Research loop" below), not the current
  protocol.
- deterministic given (seed, step count)

## Files

| file | description |
|---|---|
| `checkpoint.bin` | raw little-endian float32 weights, `num_params × 4` = **4,285,952 bytes** (1,071,488 params), no header. sha256 `0a73ddf225fdfcba1c2820babb7c5276c0260fadda46c7db6af4b8ab08af3e23` |
| `vocab.json` | 162-token vocabulary (PAD=0, UNK=1, CLS=2, SEP=3, DECIDE=4) |
| `meta.json` | dataset/model config (vocab size, max seq len, k_max, split sizes) |

**Weight layout:** flat float32 dump in the model's parameter
initialization order — the authoritative reference is the `CudaModel`
constructor in `src/model.cu` (tok_emb, then per layer ln1/q/k/v/out/ln2/
gate/up/down, then ln_final and the readout head). `load()` validates the exact byte size (`num_params x 4`);

## Usage

Inference is a single forward pass: tokenize with `vocab.json` using the
layout above, run the encoder, read the softmax distribution at the `[DECIDE]`
position, mask to the first K entries. Reference implementations:
`src/model.cu` (`eval_probs`) and `src/infer.cpp` — the v2 inference CLI
(`--data --checkpoint --split --num-examples`, canonical architecture flags
128/4/4/512): it loads meta.json + the checkpoint, runs batch-1 `eval_probs`
over a fixed prefix of the split, and prints per-example K / predicted vs
target argmax / sampled outcome / option probabilities plus aggregate
`infer_nll` (soft-target CE) and `infer_acc` (argmax accuracy).
Training reproduction (canonical flags; training runs require an explicit
`--time-budget`): `python3 prepare.py && python3 modal_run.py --time-budget
7200 --max-steps 38400 --seed 42 --keep` (Modal) or `python3 colab_run.py
--time-budget 7200 --max-steps 38400 --seed 42` (Colab).

## Research loop

This checkpoint is one entry in `results-jev.tsv`. The loop (see `program.md`)
edits only `src/model.cu`, runs each idea on GPU via a job pool (Modal + Colab),
and keeps a change only if it improves val_nll without regressing brier, kl,
acc or ece — confirmed on paired seeds at exactly equal step counts, with
combo tests before stacking keepers. Manager reflections after each wave live
in `docs/reflections.md`. Session arc: 23 experiments at an under-trained
300 s budget produced zero keepers; diagnosing the under-training (0.76
epochs) unlocked budget scaling, then convergence reordered the axes —
muon_lr 0.00125 confirmed, GQA confirmed then reverted after a negative
GQA x LR interaction was measured in a combo test.

## Limitations

- Trained on synthetic exact-posterior decision problems only; real-world
  transfer is untested.
- ~1.07 M params — deliberately small for ~1.5 ms batch-1 latency; quality
  ceiling is correspondingly modest.
- Weights are a raw float32 dump with no magic bytes; validity = exact size
  match against the config in `meta.json`.
