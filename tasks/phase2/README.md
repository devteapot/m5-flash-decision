# Phase-2: Harder/Larger Exact-Posterior Decision Tasks

**Wave 2 directive** (lead 03:45Z, user steering): "Harder/larger synthetic
benchmarks on Colab NOW (scale + adversarial mixes)."

Builds on `tasks/phase1/gen.py` (reviewer-2 GO'd, on rig/main) via module
constant overrides — same generative process, same exact-posterior targets,
same binary format, same V=180 vocab. Phase-1 code is NOT modified.

## Harder (within MAX_SEQ_LEN=256)

| Parameter | Phase-1 | Phase-2 | Effect |
|---|---|---|---|
| sigma | [0.05, 0.50] | [0.15, 0.70] | Noisier observations → targets closer to uniform |
| rho | [0.30, 0.90] | [0.60, 0.95] | Stronger cluster coupling → stronger IIA violations |
| miss rate | [0.05, 0.30] | [0.25, 0.55] | Less information per example (also shortens sequences) |
| P(cluster) | 0.5 | 0.8 | Correlated clusters more frequent |
| P(distractor) | 0.5 | 0.8 | Uninformative distractors more frequent |
| CLUSTER_MAX | 4 | 6 | Larger correlated clusters |

Key insight: more missing entries make the task harder (less information)
while SHORTENING sequences ('unknown' = 1 token vs 3 for a cents value),
keeping max length within 256 (verified: max 212 over 500 samples).

## Larger

| Split | Phase-1 | Phase-2 |
|---|---|---|
| train | 12,000 | 24,000 |
| val | 2,000 | 4,000 |
| cal | 2,000 | 4,000 |

Seeds: 7042/7123/7456 (disjoint from phase-1's 42/123/456).

## Interface compatibility

- V=180 vocab (unchanged — same attribute lists and templates)
- K_GEN_MAX=6, A_MAX=3, K_MAX=8, MAX_SEQ_LEN=256 (unchanged)
- Binary format identical to phase-1 (trainer consumes unchanged)
- Existing V=180 checkpoints can evaluate phase-2 data

## Usage

```bash
# Generate full phase-2 dataset
python3 tasks/phase2/gen.py

# Small sample
python3 tasks/phase2/gen.py --train 256 --val 64 --cal 64 --out /tmp/p2sample

# Verify sequence lengths
python3 tasks/phase2/gen.py --verify-lengths

# Run tests (14 tests)
python3 tasks/phase2/test_phase2.py -v
```

## Tests (14/14 pass)

- Meta parameters reflect harder settings (sigma, rho, miss, P_cluster, P_distractor)
- Sequence lengths within 256
- Target rows sum to 1 (exact posterior integrity, error < 1e-5)
- K values in [2, 6]
- Deterministic generation (same seed → same bytes)
- Vocab unchanged (V=180)
- Interface unchanged (K_MAX, MAX_SEQ_LEN, K_GEN_MAX, A_MAX)
- Seeds disjoint from phase-1
- Phase-1 output unchanged (isolation verified via subprocess)

## Files

- `gen.py` — phase-2 generator (imports phase-1, overrides constants)
- `test_phase2.py` — 14 tests (subprocess-isolated)
- `README.md` — this file
