# Phase-2 Full-Length (38400 steps) Benchmark — Old Architecture

**Job**: `6a41cfd8` | **Provider**: Colab (colab-1, T4) | **Commit**: `ef7baf4`
**Seed**: 7042 | **Steps**: 38400 | **Elapsed**: 5365s (~89 min)

## Results

| Metric | Value |
|--------|-------|
| val NLL | **0.749789** |
| val Brier | 0.105972 |
| val KL | 0.205937 |
| val ECE | 0.053251 |
| val Acc | 0.784 |
| Latency | 1.803 ms |
| Peak VRAM | 742.9 MB |

## Verification

- **Bayes identity**: nll - kl = 0.749789 - 0.205937 = **0.543852** = floor (EXACT, diff=0)
- **Exit**: local_exit=0, metrics.exit_code=0
- **Steps**: exactly 38400
- **Provider**: Colab log markers confirmed (`[colab]` session)

## Gap Closure

```
gap_closure = (uniform - nll) / (uniform - floor)
            = (1.317220 - 0.749789) / (1.317220 - 0.543852)
            = 0.567431 / 0.773368
            = 0.7337 = **73.37%**
```

## Comparison vs Phase-1 Panel (old arch, @38400)

| Benchmark | Floor | Gap Closure |
|-----------|-------|-------------|
| Phase-1 seed22 (L139) | 0.250172 | 87.77% |
| Phase-1 seed33 (L154) | 0.250172 | 85.80% |
| Phase-1 seed11 (L156) | 0.250172 | 83.60% |
| **Phase-2 seed7042** | **0.543852** | **73.37%** |

**Interpretation**: Phase-2 is genuinely harder — its floor (0.5439) is 2.2x
phase-1's floor (0.2502), reflecting higher intrinsic uncertainty from
heterogeneous sigma, missing entries, distractors, and correlated clusters.
The model achieves 73.37% gap closure on phase-2 vs 83-88% on phase-1,
confirming the increased difficulty translates to a larger remaining gap.

## Next

- Phase-2 @ d1ee891 (loop14 winner arch): job `2c6e60a9` (Modal, running)
- Phase-1 @ d1ee891 (3-seed panel): jobs `e9d36ebc`/`f7aff0ba`/`ac9e49b5`
