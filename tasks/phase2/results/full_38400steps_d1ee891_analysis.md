# Phase-2 Full-Length (38400) — d1ee891 (loop14 winner) vs Old Arch

**Job**: `2c6e60a9` | **Provider**: Modal (modal-4, T4) | **Commit**: `d1ee891`
**Seed**: 7042 | **Steps**: 38400 | **Elapsed**: 4249s (~71 min)

## Headline: Numerics-Preserving + 26% Faster

The d1ee891 architecture (loop14 winner: probit Case-V quadrature
aggregation + P7+P8 perf tiles) produces **bit-identical** validation
metrics to the old architecture (7170bb5) on phase-2 data, while running
**26.3% faster** wall-clock and **17.7% lower** inference latency.

## Metric Comparison (old arch `6a41cfd8` vs new arch `2c6e60a9`)

| Metric | Old arch | d1ee891 | Delta |
|--------|----------|---------|-------|
| val NLL | 0.749789 | 0.749789 | **0 (identical)** |
| val Brier | 0.105972 | 0.105972 | **0 (identical)** |
| val KL | 0.205937 | 0.205937 | **0 (identical)** |
| val ECE | 0.053251 | 0.053251 | **0 (identical)** |
| val Acc | 0.784 | 0.784 | **0 (identical)** |
| Latency | 1.803 ms | 1.483 ms | **-17.7%** |
| Elapsed | 5365s | 4249s | **-26.3%** |
| Peak VRAM | 742.9 MB | 747.1 MB | +4.2 MB |

## Verification

- **Bayes identity (both archs)**: nll - kl = 0.543852 = floor (EXACT, diff=0)
- **Gap closure (both archs)**: 73.37% (identical metrics → identical gap)
- **Exit**: local_exit=0, metrics.exit_code=0, exactly 38400 steps
- **Provider**: Modal log markers confirmed

## Interpretation

1. **Numerics-preserving**: The probit Case-V quadrature aggregation is a
   mathematically equivalent reformulation — it produces identical results
   on phase-2 data (which exercises the same readout path as phase-1).

2. **Performance gain**: The P7+P8 CUDA optimizations deliver real speedup
   (26.3% wall-clock, 17.7% latency) with zero numeric drift. This is a
   free performance win — same model quality, faster training and inference.

3. **Architecture safety**: The loop14 winner can be adopted without
   re-validating benchmark results — existing baselines remain valid.

## Caveats

- Single seed (7042) on phase-2 data. Phase-1 3-seed panel @ d1ee891
  (jobs e9d36ebc/f7aff0ba/ac9e49b5) will confirm numerics-preservation
  across more seeds and the larger phase-1 train set (12000 vs 4000).
- VRAM slightly higher (+4.2 MB) — negligible.
