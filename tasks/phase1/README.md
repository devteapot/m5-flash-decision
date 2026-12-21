# Phase 1: harder exact-posterior decision task (pod-data candidate stage)

**Status: candidate benchmark stage. Existing `data/` binaries untouched.
Training use requires lead approval. Additive: nothing in `prepare.py`,
`src/`, or `data/` was modified.**

## Why

The phase-0 synthetic proxy (prepare.py) is ~91% saturated: canonical 3-seed
mean NLL 0.727556 vs stored-target entropy floor 0.694048, loop13-A descriptive
mean 0.697093 (program.md). Its structure is too easy: homogeneous attributes,
all observed, equal reliability, independent options — the optimal policy is
essentially "compare attribute means". Phase 1 keeps **exact Bayes targets**
but adds the decision phenomena the toy lacks, per the pod-data seat mandate:

| Phenomenon | Phase 0 | Phase 1 |
|---|---|---|
| Attribute reliability | one shared sigma | per-attribute sigma, printed (precision weighting required) |
| Missing evidence | none | "unknown" entries, exact marginalization |
| Distractors | none | declared-uninformative attribute with printed values (must be ignored) |
| Option dependence | independent | correlated clusters via shared factor f (real IIA violations, decoy effects) |

## Generative process (all linear-Gaussian, every parameter printed in text)

```
f ~ N(0,1)                        global factor
e_k ~ N(0,1) iid
z_k = a_k f + b_k e_k             a_k = sqrt(rho) for cluster members else 0
                                  b_k = sqrt(1 - a_k^2)  => z_k ~ N(0,1)
x_{k,a} = z_k + sigma_a n         informative observation, sigma_a printed
x_{k,a} = unobserved              printed "unknown" (missing at random)
x_{k,d} = sigma_d n               distractor, declared "uninformative", printed
```

Observations are quantized to integer cents; the quantized value is what
appears in the text AND what the posterior conditions on (same convention as
prepare.py). K in [2,6], A in [2,3] informative attributes, sigma in
[0.05,0.50], rho in [0.30,0.90], per-entry missing rate in [0.05,0.30],
P(cluster)=0.5, P(distractor)=0.5. Ablation flags: `--no-clusters
--no-missing --no-distractors --no-hetero`.

## Exact target

P(k best | x), "best" = highest latent z_k:

```
f | x ~ N(m_f, s_f^2)                        Gaussian conditioning on all
                                             informative observations
z_k | f, x ~ N(alpha_k f + beta_k, s_k^2)    conjugate update; independent
                                             across k given f
P(k best | x) = ∫ N(f; m_f, s_f^2) ∫ N(z; m_k(f), s_k^2)
                ∏_{j≠k} Φ((z - m_j(f))/s_j) dz df
```

Nested Simpson quadrature: f grid on m_f ± 10 s_f (G_F=128 intervals);
per-example adaptive z grid with h ≤ s_min/12 (1024–16384 intervals).
Distractor values never enter the posterior (excluded by declaration).

**Verification (tasks/phase1/test_phase1.py, 17 tests):**
- high-resolution reference (G_F=1024, h ≤ s_min/48): max abs diff < 1e-5
- Monte Carlo sampling of the exact posterior (100k draws, 8 fixtures):
  max abs diff < 0.02 (>12σ MC noise)
- closed-form identities: precision-weighted conjugate update, missing-data
  marginalization (alpha=a, beta=0, s²=b²), f-posterior shrinkage
- correlated-decoy fixture: identical marginals, correlation moves P(option 1)
  by 0.27 (0.57 → 0.30); IIA ratio moves >5% — the benchmark contains real
  IIA-breaking structure
- distractor exclusion bit-identical; determinism (same seed → same bytes);
  vocab closure (zero [UNK]); analytic worst-case length 246 ≤ 256;
  rowsum/padding; binary schema matches docs/implementation-spec.md §1

Run: `python3 -m unittest discover -s tasks/phase1 -p 'test_*.py' -v`

**Full-generation measurements (12000/2000/2000, 149.5 s total):** max_len
240 (train) / 242 (val, cal) ≤ 256; avg_len ~152; K in [2,6]; rowsum err
1.2e-07 (float32 storage); val split byte-identical on regeneration;
written targets match recomputation < 1e-6; Monte Carlo spot-check on 5
written val targets (200k draws each): worst err 0.0004.

## Output format

Identical binary schema to prepare.py (uint16 LE tokens, int32 LE
len/k/outcome, float32 LE target [N·K_MAX] zero-padded beyond K, vocab.json,
meta.json) so the existing trainer can consume `tasks/phase1/data/`
unchanged. New vocab and templates; target rows padded to K_MAX=8.
Splits: train 12000 (seed 42), val 2000 (seed 123), cal 2000 (seed 456).

Generate: `python3 tasks/phase1/gen.py` (writes `tasks/phase1/data/`,
gitignored; ~10 ms/example).

## Example state text

```
decision task . hidden quality z per option , standard normal . cluster
options share factor f : z = coupling f + independent noise . measurements
= z + gaussian noise , per attribute std printed . unknown = not observed .
std : speed 0.10 reliability 0.30 cost 0.20 . cluster : 2 5 coupling 0.70 .
color uninformative std 0.15 . measurements : option 1 : speed 0.72
reliability unknown cost -0.31 color 0.44 option 2 : ...
```

## Next steps (gated)

1. lead approves phase 1 as a benchmark stage → wire `tasks/phase1/data/`
   into a training run (existing trainer, no src changes expected; confirm
   with pod-model).
2. pod-model: new vocab + richer text; IC-13 explicit option-role metadata
   becomes relevant if option spans move out of the state text.
3. Diagnostic ablation panels via the `--no-*` flags (each phenomenon's
   marginal contribution to NLL).
4. Eval-side: adapter from [DECIDE] probabilities to the OpenDecisions
   score.py prediction format (eval-only; conversion/training stays gated
   per the external-data Gate B review).
