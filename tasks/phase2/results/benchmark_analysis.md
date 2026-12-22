# Phase-2 Benchmark Results (Wave 2 Task 1)

Job: 2c8f0691 (Colab, T4, 4000 steps, 8000 train examples, seed 7042)
Commit: 6f7654d (phase-2 generator)

## Metrics

| Metric | Phase-2 (4000 steps) | Phase-1 panel (38400 steps) |
|---|---|---|
| Floor (Bayes NLL) | 0.543852 | 0.250172 |
| Uniform NLL | 1.317220 | 1.320605 |
| Gap (uniform-floor) | 0.773367 | ~1.070 |
| Model NLL | 0.842611 | 0.381-0.426 |
| Gap closure | **61.37%** | 83-88% |
| Accuracy | 0.7150 | 0.878-0.892 |
| Brier | 0.151873 | 0.067-0.086 |

## Key findings

1. **Task is genuinely harder**: floor is 2.2x higher (0.544 vs 0.250) —
   the Bayes-optimal model itself has higher NLL due to more noise and
   more missing information.

2. **Gap closure lower at 4000 steps**: 61.37% vs phase-1's 83-88% at
   38400 steps. Not a fair comparison (10x fewer steps) — phase-2 would
   likely close more gap with full-length training.

3. **Bayes identity EXACT**: nll - kl = 0.543853 vs floor 0.543852
   (diff 7e-07) — confirms exact posterior targets are correct.

4. **Smaller gap**: 0.773 vs phase-1's ~1.07 — less room for improvement,
   consistent with a harder task where even the optimal model is less
   confident.

## Conclusion

Phase-2 generator produces valid harder benchmarks. The model learns
(61% gap closure at 4000 steps) but the task is genuinely more difficult
(higher floor, smaller gap). Full-length (38400-step) runs would provide
a fair comparison to phase-1 panel results.
