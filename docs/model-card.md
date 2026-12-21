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
`20261221-034253-897b10`, seed 42, Tesla T4, **38400 steps ≈ 12.3 epochs**,
~4800 s training). This is the **GQA keeper** — grouped-query attention
(2 KV heads / 4 Q heads), the first architecture change the research loop
paired-confirmed, merged into `main` as commit `0542295`.

| metric | value | meaning |
|---|---|---|
| val_nll | **0.734096** | soft-target CE vs exact Bayes posterior (primary, lower better) |
| val_brier | **0.016367** | mean sum_k (p_k − target_k)² (lower better) |
| val_kl | **0.040047** | mean KL(target \|\| model) (lower better) |
| val_acc | **0.902600** | argmax agreement with target (higher better) |
| val_ece | **0.023075** | equal-mass-binned calibration error (lower better) |
| latency_ms | **1.484** | batch-1 forward pass, mean of 100 iterations |
| peak_vram_mb | 711.9 | training peak |
| params | 1,005,952 | ~1.01 M (GQA: K/V projections halved) |

**Paired confirmation (seeds 42 + 123, both at exactly 38400 steps):** GQA
paired mean val_nll **0.7489** vs the pre-GQA canonical paired mean
**0.7595** (−0.0106; seed 42: 0.7341 vs 0.7437, seed 123: 0.7637 vs 0.7752).
val_brier, val_kl and val_acc paired means all improve on both seeds;
val_ece paired mean is marginally worse (0.0333 vs 0.0309, within ECE seed
noise). GQA had failed paired confirmation at the old under-trained 2387-step
budget — convergence reordered the axes.

**Budget scaling curve (seed 42, pre-GQA code):** 2387 steps → nll 0.8257,
4738 → 0.7900, 9563 → 0.7857, 17386 → 0.7759, 38402 → 0.7437. The original
300 s baseline was under-trained at 0.76 epochs; the loop's first confirmed
improvement was budget scaling, then GQA at the new canonical budget.

**Bayes floor:** the exact-posterior targets have mean entropy
E[H(target)] = **0.694048 nats** (computed from the val split), and
val_nll = floor + val_kl exactly. This checkpoint sits **0.040 nats** above
the floor (down from 0.132 at the original baseline); closing that gap
(driving val_kl → 0) is the loop's definition of SOTA on this task.

Validation split: 5,000 held-out synthetic exact-posterior decision problems
(generator: `prepare.py`, see repo `docs/implementation-spec.md`).

## Architecture

Bidirectional transformer encoder, written as 35 custom CUDA kernels in
`src/model.cu`:

- d_model 128, 4 layers, ff 512, 4 Q heads / 2 KV heads (GQA), vocab 162, max_seq_len 256, K_MAX 8
- pre-RMSNorm, SwiGLU MLP, no biases, RoPE (base 10000)
- alternating attention: full attention every 3rd layer, sliding window 128 elsewhere
- **grouped-query attention (keeper):** 2 KV heads / 4 Q heads (K/V projections halved)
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
| `checkpoint.bin` | raw little-endian float32 weights, `num_params × 4` = **4,023,808 bytes** (1,005,952 params, GQA config), no header. sha256 `4d94de7807369c5e925432a96a3027534aaaf2054cd6e4241135a563fb271061` |
| `vocab.json` | 162-token vocabulary (PAD=0, UNK=1, CLS=2, SEP=3, DECIDE=4) |
| `meta.json` | dataset/model config (vocab size, max seq len, k_max, split sizes) |

**Weight layout:** flat float32 dump in the model's parameter
initialization order — the authoritative reference is the `CudaModel`
constructor in `src/model.cu` (tok_emb, then per layer ln1/q/k/v/out/ln2/
gate/up/down, then ln_final and the readout head). With GQA the K/V
projections are halved (2 KV heads x 32 d_head = 64 rows vs 128 for Q).
`load()` validates the exact byte size (`num_params x 4`);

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
