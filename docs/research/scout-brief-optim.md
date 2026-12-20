# Scout brief: optimization research 2025-26 (scout-optim, verified)

- Muon is Scalable (arxiv 2502.16982): scale-up needs (1) weight decay ADDED, (2)
  RMS-matched update: W <- W - lr*(0.2*O*sqrt(max(A,B)) + wd*W), matching AdamW update
  RMS ~0.2-0.4. ~2x compute efficiency vs AdamW. NS iters N=5 (more no gain), momentum
  0.95 (+Nesterov per KellerJordan/Muon repo). Tune ONLY lr+wd. Ref defaults: Muon lr
  0.02 (muP), wd 0.01; AdamW 3e-4 betas (0.9,0.95). NS quintic coeffs (3.4445,-4.7750,
  2.0315), eps 1e-7 (arxiv 2505.02222); muP transfer works (3.7B: lr 0.0612, wd 0.027).
- OUR gridworld Muon used lr*shape_factor*X + separate wd scale — DIFFERENT convention
  from research formula lr*(0.2*O*sqrt(max(A,B)) + wd*W). A/B test the research formula
  on the new task; our winner lr_muon=0.0025 may map differently under RMS-matching.
- MuonClip / Kimi K2 (arxiv 2507.20534): QK-Clip — per attention head, if max logit
  S>tau(100), rescale Wq,Wk by tau/S. Recipe: WSD, 500-step warmup, lr 2e-4 cosine to
  2e-5, wd 0.1, zero spikes. => QK-clip useful if our attention logits spike.
- Schedules: WSD >= cosine at SHORT budgets; decay final 10-20% only (arxiv 2601.09000,
  2508.01483). Warmup horizon-dependent; higher peak lr -> longer warmup (2609.33041).
  (Our gridworld warmup+full-cosine failed; WSD decay-only-final-10-20% is different.)
- Variants (paper-reported, unreplicated): NorMuon +11.3% @1.1B; SF-NorMuon schedule-free
  ~0.03 nats behind scheduled (arxiv 2605.23061); ScheduleFree+ +31% vs WSD at 1000
  tok/param long horizons only (2605.19095). AdaGC per-tensor EMA-relative clipping
  (2502.11034); ZClip (2504.02507). CLAIM wd ~ lr^2 scaling (2512.08217) — A/B test.
- ACTIONS: freeze NS=5, coeffs, momentum 0.95+Nesterov; sweep only lr+wd; adopt
  RMS-matched update formula; Muon lr ~0.02 with 0.2*O*sqrt(max(A,B)) scaling, AdamW
  3e-4 (0.9,0.95) elsewhere, sweep wd 0.01-0.1; short budget -> WSD (warmup 1-2% steps,
  constant peak, cosine final 10-20% to 0.1x); AdaGC-style per-tensor clipping; QK-clip
  if logits spike.

## Scout status: DONE = cuda-stacks, jev-ecosystem, infer, calib, smallmodels, arch,
## eval, optim (8 done). RUNNING = literature, data-tasks (2 remaining).
## All briefs saved: scout-brief-{infer,calib,smallmodels,arch,eval,optim}.md +
## jev-ecosystem-brief.md + m5-resume-state.md + research-swarm-map.md +
## resume-pivot-phase.md. Pivot design doc: docs/pivot-jev-style.md @ e8b95e3 (pushed).
