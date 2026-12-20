# Scout brief: evaluation methodology / run variance (scout-eval, verified)

- FP atomicAdd IS nondeterministic (thread scheduling + non-associative FP addition,
  arxiv 2408.05148) BUT typical drift is ~1e-6-level per epoch; 1000 identical runs gave
  1000 unique weight sets yet small metric spread. => OUR ~40% variance (0.4553 vs
  0.6568 same code) is FAR above FP-ordering noise => suspect REAL RACE or
  uninitialized memory in our backward kernels (attn_backward shared mem, grad buffers).
- Deterministic fixed-order tree reduction vs atomicAdd: -0.2% time V100, <=7.8% GH200
  (arxiv 2408.05148 Table IV). Naive serialized atomics ~100x slower.
- Variance hierarchy: data-split/sampling variance >> weight-init variance (Bouthillier
  MLSys 2021, arxiv 2103.03098). Henderson: 10 same-config runs can split 5/5 by seed
  (arxiv 1709.06560). Field norm <=5 seeds; Colas: Welch t-test, bootstrap CI unreliable
  below N=20 (arxiv 1806.08295).
- ACTIONS: (1) replace atomicAdd backward accumulation with deterministic fixed-order
  reduction (per-block shared-memory partials + fixed-order cross-block reduce);
  (2) run compute-sanitizer --tool racecheck; zero-init grad buffers EVERY step;
  (3) if variance doesn't collapse to ~0 after determinism => it's a bug, hunt it;
  (4) >=10 (ideally >=20) PAIRED seeds per variant, identical seed+data order for A/B;
  (5) compare distributions: Welch's t-test or P(A>B)+bootstrap CI, report mean+-std
  (code: github.com/flowersteam/rl-difference-testing); (6) log seed/config/commit/GPU
  per run; randomize+log data order (dominant variance source).

## Scout status: DONE = cuda-stacks, jev-ecosystem, infer, calib, smallmodels, arch, eval.
## RUNNING = literature, data-tasks, optim. (3 remaining)
## Brief files: scout-brief-{infer,calib,smallmodels,arch,eval}.md, jev-ecosystem-brief.md.
## PIVOT DESIGN IMPACT: deterministic reductions + racecheck are PREREQUISITE before any
## new leaderboard; paired-seed comparison protocol for all future experiments.
