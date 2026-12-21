# Async reviewer swarm

Persistent, NON-BLOCKING reviewer agents audit new commits continuously.
They never modify code, never submit or cancel jobs, never message loop
agents, and never push. They report only.

- `reviewer-kernels`: CUDA/kernel correctness of `src/model.cu` diffs
  (backward math, determinism, memory safety, optimizer updates,
  checkpoint save/load size consistency).
- `reviewer-metrics`: metrics/data/protocol correctness (`src/train.cpp`
  metric computation, data format handling, eval protocol adherence,
  results-jev.tsv vs pool/done JSON consistency, pool job labeling).
- Performance specialists (one per area, user request — "don't be shy on
  sub-agents"): `reviewer-perf-training` (step throughput: fwd/bwd/optimizer
  split, launch overhead, Muon NS cost, batch utilization, eval cadence),
  `reviewer-perf-inference` (serving: batch-1 latency, CUDA graphs, fusion,
  quantization), `reviewer-perf-memory` (VRAM/buffer efficiency, larger
  batch feasibility), `reviewer-perf-pipeline` (build/run turnaround:
  cmake caching, data upload strategy). Each writes
  `reviews/perf-<area>-findings.md` with evidence, expected impact, effort,
  and determinism impact (bit-identity is a hard constraint); the manager
  promotes promising proposals into program.md's idea queue. A generalist
  `reviewer-perf` was stood down in favor of these specialists.

Findings land in `reviews/*-findings.md` (gitignored working notes).
CRITICAL findings (anything that invalidates measured results: wrong
gradients, nondeterminism, metric bugs, memory corruption, mislabeled
jobs) also land in `reviews/ALERTS.md` and end the reviewer's turn so the
manager is notified directly. The manager checks ALERTS.md every turn and
promotes notable findings into `docs/reflections.md`.

Severity: CRITICAL = invalidates results; WARNING = suspicious,
unverified; INFO = robustness/style. Findings must cite file:line, quote
code, and state the concrete failure mode — no speculative noise.
