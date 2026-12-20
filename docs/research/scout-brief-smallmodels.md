# Scout brief: training small models well (scout-smallmodels, verified abstracts)

- Repetition (Muennighoff et al, 400+ runs, arxiv 2305.16264): <=4 epochs repeated data
  ~= unique data; beyond ~4 epochs returns -> zero. Matches our 600s overfitting probe.
- 2026 prescriptive scaling laws (arxiv 2605.01640, 15M-1B, <=16 epochs): larger models
  overfit FASTER on repeated data; past data-dependent threshold more epochs are
  counterproductive — spend compute on capacity. Strong wd lambda=1.0 vs 0.1 cuts
  overfitting coefficient ~70%. => VALIDATES our gridworld wd1.0 win (0.8756).
- Masked-input regularization aux loss + strong WD improves val loss, worth ~1.3x unique
  data (arxiv 2606.06888, 72M-1.4B).
- Synthetic data works for small models: phi-1 (1.3B on 6B curated + 1B synthetic,
  arxiv 2306.11644), TinyStories (<10M params fluent English, arxiv 2305.07759) —
  authors' claims, abstract-level.
- Dedup does not help downstream in data-constrained regimes; ppl filtering only on
  noisy data (2305.16264).
- Hidden-state MixUp on transformers cuts calibration error up to 50% (arxiv 2102.11402)
  => cheap in CUDA, relevant for our calibrated K-option output.
- Label smoothing aids calibration but destroys logit info for distillation
  (arxiv 1906.02629); temperature scaling robust post-hoc fix (guo17a).
- ACTIONS: cap epochs <=4 (or grow unique data); strong decoupled wd ~1.0 (+dropout 0.1 —
  NOTE gridworld dropout failed, retest on new task); expand unique data via
  teacher-generated synthetic variants, no dedup; hidden-state mixup in encoder
  (interpolate states + K-option targets); distill soft K-way distributions from
  larger teacher/ensemble into readout head, then fit one temperature; skip label
  smoothing when distilling.
- CAUTION: 2605.01640 (bigger+fewer epochs) vs Muennighoff (smaller+more epochs) give
  opposite allocation advice in repeated-data regime; both agree strong wd + limited
  epochs are primary levers for tiny-data regimes.

## Scout status: DONE = cuda-stacks, jev-ecosystem, infer, calib, smallmodels.
## RUNNING = literature, data-tasks, arch, optim, eval.
## Brief files: scout-brief-infer.md, scout-brief-calib.md, jev-ecosystem-brief.md.
