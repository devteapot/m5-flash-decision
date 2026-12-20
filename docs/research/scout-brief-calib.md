# Scout brief: calibration & proper scoring rules (scout-calib, verified)

- Log score + Brier both strictly proper; K-class log score = cross-entropy
  (Gneiting & Raftery 2007). => primary loss = CE on the K-option distribution.
- Temperature scaling (Guo ICML 2017, arxiv 1706.04599): divide logits by scalar T
  fit to minimize val NLL; preserves argmax; beats vector/matrix scaling.
- Label smoothing LOWERS raw ECE but makes post-hoc calibration HARDER (Wang NeurIPS
  2021, arxiv 2106.07998) => SKIP label smoothing; use weight decay only.
- Focal loss cuts ECE via implicit entropy regularization (Mukhoti NeurIPS 2020).
- MMCE: differentiable kernel calibration measure; train as NLL + lambda*MMCE_w
  (Kumar ICML 2018); O(B^2 K) kernel matrix per batch, trivial in CUDA.
- Conformal prediction: distribution-free marginal coverage for set outputs
  (rank-based CP arxiv 2407.04407); nonconformity 1 - p_true, quantile
  ceil((n+1)(1-alpha))/n.
- Distillation: T^2-scaled KL on softened outputs + hard-label CE (Hinton 2015);
  TS-calibrate teacher first so student inherits calibrated targets.
- ACTIONS: (1) loss = CE; add lambda*MMCE_w only if ECE stays high; (2) no label
  smoothing; (3) post-hoc TS fit scalar T (optionally per question-type) via 1-D
  Newton on dNLL/dT, fold logit/T into inference kernel (zero latency cost);
  (4) reserve calibration split for conformal sets; (5) monitor equal-mass-binned
  ECE + NLL/Brier decomposition (fixed-bin ECE can mislead).
- Claims (indicative): log-trained lowest calibration error, Brier-trained best
  discrimination (arxiv 2608.28482, LLM-forecasting only); small-model calibration
  non-monotonic in capacity (arxiv 2603.07365).

## Scout status: DONE = cuda-stacks, jev-ecosystem, infer, calib. RUNNING = literature,
## data-tasks, arch, optim, smallmodels, eval. Brief files: scout-brief-infer.md,
## jev-ecosystem-brief.md, m5-resume-state.md, research-swarm-map.md.
