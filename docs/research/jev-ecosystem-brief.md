# Jev ecosystem scout brief (condensed, verified sources)

## Output head / architecture (best source: archerhume.com/posts/jevs-architecture-unmasked,
## 10k API probes, author flags speculation; separates published/observed/inferred):
- Readout head, NOT a decode loop. Inference = prefill + readout. output_tokens is billing.
- Shared state encoded ONCE; each question = isolated parallel branch (questions cannot
  attend to each other).
- OPTIONS INTERACT BEFORE CHOOSING — listwise, not independent logits. IIA probe: adding
  an irrelevant 5th option shifted log-odds between existing options (+0.49 -> +0.08).
  => independent per-option logits + softmax is WRONG. Options jointly encoded as ordered
  list + one decision position; one readout emits the distribution.
- Backbone: causal transformer, likely sparse MoE (least-certain claim).
- Training: TypeSafe's published name RLCD (Reinforcement Learning for Calibrated
  Decisions); recipe unpublished; proper scoring rules (log/Brier).

## Official Jev: TypeSafe closed hosted model jev-1.13.0, text-only, 3 primitives:
## Choice, Score, Noul (docs.typesafe.ai/primitives). github.com/jev-ai/* repos are NOT
## official. Canonical lists: cobanov/awesome-jev (155 entries), stefanwebb/meta-awesome-jev
## (1118 entries, warns many mass-created with inflated stars — treat claims skeptically).

## Open alternatives (from READMEs; latency/accuracy are claims):
- Kev (jaredpalmer/kev): Qwen3.5/3.8 0.8/4/9/27B, Apache-2.0, joint readout + fitted
  temperature, TypeSafe-SDK drop-in.
- Laya (NandhaKishorM/laya): ModernBERT ~150-421M encoder, RLCD, Apache-2.0, 33ms/T4,
  encoder readout; "vega" adds per-question logistic head on frozen features +
  temperature + conformal set.
- Nimble (bespokelabsai/nimble): Qwen3.5-9B, LoRA on answer tokens only, single
  answer-token logit per option (logit-lens, NOT joint readout); 90.1% vs Jev 93.2%.
- NanoJev (TianyuCodings/NanoJev): Qwen3-0.6B, zero decoding, full distributions.
- AgentJev-0.6B (malevrigns/agent-jev): Qwen3-0.6B, Apache-2.0, one pass -> prob per option.
- SemIf fka OpenJev (TheoLeeCJ/SemIf): Qwen3.5-4B/3.8-27B/MiniCPM5-2B, reads option probs
  direct one pass, per-workload temperature.
- Von (wfzyx/von): 395M ModernBERT, Apache-2.0, sub-15ms CPU, one-pass encoder;
  ARCHIVED -> LiquidAI/d1-omni-600M.
- OpenJev (razorback16/openjev): server over pplx-decider-27B, DiffusionGemma-26B,
  d1-2B/3B, Clef-27B; reads model's own probs, never generates; /v1/systemone.
- OpenJevX (muthuishere/openjevx): fine-tuned from Laya (RLCD); /v1/systemone :21160.

## Design implication for our from-scratch CUDA build:
shared-state prefill -> isolated per-question branches -> JOINT (listwise) option
encoding -> single readout head -> temperature/conformal calibration, trained with a
proper scoring rule (log/Brier). Small encoder (ModernBERT-style) is the proven
open-alternative backbone shape (Laya/Von). Avoid independent per-option logits.

## OpenJev paper (arXiv:2610.17205) simpler head (from scout-cuda-stacks): last-token
## readout, W0 = LM-head letter rows A-P sliced to K options, softmax over K, LoRA r32
## training, per-type temperature T>=1, ECE metric, Capability=100*(1-ECE/0.5).
## NOTE: paper head (independent letter logits) conflicts with Unmasked listwise finding —
## resolve during pivot design; listwise joint encoding is the stronger evidence.
