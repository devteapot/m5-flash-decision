# Scout brief: efficient single-pass inference (scout-infer, verified primary sources)

- Batch-1 inference is memory-bandwidth-bound: latency ≈ weight_bytes / HBM_BW
  (AWQ roofline, arxiv 2306.00978). FP16 AI≈1.
- Q4 weight-only quant = ~4x less weight traffic. AWQ (arxiv 2210.17323): ~1% salient
  channels via activation stats + per-channel scaling, no backprop, small calibration
  set; TinyChat fuses dequant into GEMV loop, packs 8x4-bit per 32-bit word interleaved.
  GPTQ: 3-4 bit, 3.25x A100. Q4 100M params ≈ 50µs @1TB/s — bandwidth NOT binding at
  <50ms for small models; LAUNCH OVERHEAD is (120+ kernels x 5-10µs = 0.6-1.5ms).
- CUDA graphs: 9.6µs launch+sync -> 3.4µs graph replay (NVIDIA dev blog). Capture whole
  forward (encoder+head) as ONE graph with static buffers: copy-in -> single launch ->
  copy K logits out.
- Fusion: FlashAttention IO-aware tiling (arxiv 2205.14135): 15% BERT-large, 3x GPT-2.
- ACTIONS for our CUDA loop: (1) one CUDA graph for whole forward; (2) fuse to <=3-4
  kernels/layer (LN+QKV; tiled flash attention no NxN in HBM; matmul+bias+GELU+residual+LN);
  (3) W4A16 GEMV on-the-fly dequant + interleaved packing, AWQ-style scales from our own
  training activation stats (or QAT); (4) size encoder so Q4 weights fit L2; (5) fuse
  readout GEMV+softmax+temperature into one kernel epilogue.

## Scout status: DONE = cuda-stacks, jev-ecosystem, infer. RUNNING = literature,
## data-tasks, arch, optim, calib, smallmodels, eval. Briefs land as messages; save
## each condensed here or in topic files. Pivot design doc: docs/pivot-jev-style.md @ e8b95e3.
