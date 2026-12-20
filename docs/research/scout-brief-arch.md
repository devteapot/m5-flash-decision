# Scout brief: modern encoder architectures (scout-arch, verified primary sources)

- Encoder-only bidirectional WINS for single-pass classification: Seq vs Seq study
  (arxiv 2507.11412, ICLR 2026, paired 17M-1B): 400M encoder beats 1B decoder on MNLI;
  cross-objective training does not close gap. Ettin encoders beat ModernBERT.
- CONSENSUS STACK 2025-26: pre-RMSNorm (NeoBERT, cheaper than LN in CUDA) + SwiGLU/GeGLU
  + RoPE + ZERO biases + deep-narrow (28L x 768d beats 16L x 1056d, +2.9% GLUE at fixed
  250M params, NeoBERT arxiv 2502.19587) + alternating attention (every 3rd layer global,
  rest 128-token sliding window — ModernBERT arxiv 2412.13663: IDENTICAL downstream
  quality to full global even at 100B tokens, major speedup).
- Readout: CLS/last-token pooling best for classification (Pool Me Wisely arxiv
  2510.03339); mean pooling best for global-context tasks; max/sum worst.
- Data scale dominates architecture: RefinedWeb swap gave +3.6% GLUE, more than any
  architectural change (NeoBERT). Naive sequence packing without cross-attn masks -2.8%.
- ACTIONS for pivot: (1) BIDIRECTIONAL encoder not causal decoder (our current model.cu
  is causal — mask change required); (2) pre-RMSNorm+SwiGLU+RoPE+no biases; (3) deep
  narrow at 150-300M params (but we train from scratch on synthetic data — start smaller,
  e.g. 4-8L x 256-512d, scale up); (4) alternating attention as two kernel variants;
  (5) CLS-style learned query token or last-token readout -> linear -> softmax over K;
  mean-pooling ablation.
- NOTE: RoPE was never tested on gridworld (ALiBi failed there); RoPE is the consensus
  choice now. Our learned pos_emb must be replaced.

## Scout status: DONE = cuda-stacks, jev-ecosystem, infer, calib, smallmodels, arch.
## RUNNING = literature, data-tasks, optim, eval.
## Brief files: scout-brief-infer.md, scout-brief-calib.md, scout-brief-smallmodels.md,
## jev-ecosystem-brief.md. Pivot design doc: docs/pivot-jev-style.md @ e8b95e3.
## Design updates needed from this brief: bidirectional mask, RoPE, pre-RMSNorm,
## SwiGLU (already have), alternating attention, CLS readout token.
