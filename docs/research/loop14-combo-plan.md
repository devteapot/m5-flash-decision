# loop14 combo — frozen descriptive screen plan (pre-GPU)

Frozen: 2026-12-21T19:40Z, **before any GPU run of this treatment**. Branch
`loop14/gem-combo` (worktree `/home/carlid/dev/m5-loop14-combo`), base commit
`a8eee291940d28ecfcac71978caf5463b3440e2f` (loop13-A, gem-choice#2).

## 0. Scope and hard exclusions

- **DESCRIPTIVE ONLY.** No KEEP, DISCARD, merge, HF upload, SOTA, or external
  claim of any kind from this screen.
- **No interim metric-based continuation**: no early stopping, no arm dropping,
  no schedule tweaking, no continuation decisions from interim metrics. Runs go
  to completion unless a technical stop applies.
- **Technical-only stopping**: crash, non-zero exit, truncated below 38400
  steps, missing final metrics, or a failed determinism gate. Rerun only for
  technical invalidity, never for undesirable metrics.
- **One final descriptive analysis** (section 6), after all runs finish.
- **C10 independence**: this screen uses only public ledger references and the
  public canonical seeds. No C10 material (preregistration, manifest, held jobs,
  done rows) was inspected or used for its design. It is not affiliated with the
  loop13-A C10 panel conduct, whose rules, seeds, and verdicts belong to the
  blinded roles.

## 1. Base, treatment, references (frozen hashes)

- **Base / direct parent**: `a8eee29` (loop13-A attribute-wise sufficient-
  statistic readout; src/model.cu blob `d5351767…`).
- **Treatment**: base + ONE change in `src/model.cu` only (this branch's HEAD).
  Every other tracked file is byte-identical to `a8eee29` (verified by
  `git diff a8eee29 HEAD --stat` → only `src/model.cu`, plus new untracked-at-
  base files `tools/verify_loop14_combo*.py/.cpp` and this plan, none of which
  enter the build).
- **References** (public ledger rows, all gates passed, exactly 38400 steps,
  Modal T4, same invocation format `--max-steps 38400 --seed <s>`):
  - seed 42: job `8add7baa`, val_nll 0.697339
  - seed 123: job `9d2ec9e8`, val_nll 0.696981
  - seed 456: job `12153bc9`, val_nll 0.696960
  - reference 3-seed mean val_nll 0.697093 (descriptive; ledger row L136).
- **Data**: `data/` byte-identical to the C10 data manifest (17/17 SHA-256
  verified in this worktree before any run; `prepare.py` blob identical across
  base/HEAD).

## 2. Hypothesis

loop13-A closes 90.9% of the canonical-to-floor descriptive gap with pooled
sufficient statistics but keeps a **softmax link** (fixed temperature 1) over
shared-map logits. The generator's stored targets are a **probit Case-V
aggregation**: `P(k best) = ∫₀¹ f_k(z) ∏_{j≠k} F_j(z) dz` with
`z_k|x ~ TN(mu_k, tau²; [0,1])`, `mu_k = mean of the option's quantized values`,
`tau = sigma/sqrt(A)` (prepare.py). Replacing the softmax link with the same
probit quadrature aggregation on the pooled vectors should close part of the
remaining descriptive gap (0.697093 vs floor 0.694048 ≈ 0.003 nats) by matching
the target's functional form, and gives the readout an explicit tau path
(the softmax link has no temperature degree of freedom).

Motivation: `docs/research/gem-choice.md` §6 (Gem1+Gem2 composition "mirrors
the generator almost exactly: pool attributes → sufficient statistic → probit
aggregation"); prepare.py target math. Gem 1 alone (probit link on the
[DECIDE] state, commit `5c181e4`) was inconclusive — consistent with the
brief's falsification clause (residual was evidence-extraction error, which
Gem 2 then fixed); this screen tests the link hypothesis **with extraction
fixed**, a genuinely new interaction hypothesis, not a re-run of a dead axis.

**Predicted effect (honest range)**: small — remaining headroom is ~0.003 nats;
range **−0.003 to +0.002** paired-mean val_nll vs the references. Main risks:
(i) per-option `tau_k = 0.02 + softplus(w_tau·o_k)` is more flexible than the
generator's shared tau (could overfit or ease optimization); (ii) init scale
mismatch (mu_k ~ N(0,~1) at init vs true mu in [0,1]); (iii) G=256 float32
quadrature vs stored G=4096 float64 targets (bounded by CPU validation below).

## 3. Frozen design (single change vs a8eee29, src/model.cu only)

- Pooled examples (`pool_ok[b]=1`): `mu_k = w_mu·o_k`,
  `raw_k = w_tau·o_k`, `tau_k = 0.02 + softplus(raw_k)`, then log-space Simpson
  quadrature G=256 of the Case-V integral with truncated-normal f/F on [0,1]
  (device math ported verbatim from the CPU-validated gem-choice#1 head,
  commit `5c181e4`: tail-stable `probit_logPhiDiff`, `_rn` intrinsics for
  bit-identical forward/backward recomputation under `--use_fast_math`).
  `logP_k` is written into the logits buffer; the existing masked-softmax /
  CE / Brier epilogue is unchanged, so `dlogits = d(loss)/d(logP_k)`.
- Fallback examples (`pool_ok[b]=0`): incumbent `[DECIDE] → W_head` softmax
  readout, **unchanged** (detector matches K on all 60,000 examples, so the
  fallback never triggers on this data — re-verified below).
- Backward: new stage-1 kernel `probit_pool_backward_kernel` (analytic chain
  dlogits → dmu/draw, ported from `5c181e4`); stage-2 scatter
  `g = (dmu·w_mu[i] + draw·w_tau[i])/count` to value-token positions (disjoint
  spans, single writer, fixed order); stage-3 shared-map grads
  `dw_mu[i] += Σ dmu·o_k[i]`, `dw_tau[i] += Σ draw·o_k[i]` (fixed order over
  b then k). No atomicAdd anywhere.
- Params: `+d` (+128) vs a8eee29. `w_mu` occupies the old `w_util` slot and
  takes its RNG draw sequence (bit-identical init for those slots); `w_tau` is
  appended in fixed RNG order. AdamW segment (ln_final..end) now covers
  head + w_mu + w_tau; Muon segments untouched.
- Determinism: all new kernels single-writer, fixed-order loops; forward and
  backward recompute through the same `_rn`-intrinsic device functions.

## 4. CPU validation evidence (frozen before GPU; scripts committed)

`tools/verify_loop14_combo_prep.py` + `tools/verify_loop14_combo.cpp`
(g++ -O2 -std=c++17; float32 kernel-faithful + float64 FD reference ports):

- **A. Quadrature vs stored targets**: true mu/tau (parsed from val text with
  the option_pool_kernel detection port) through the float32 G=256 port vs
  stored val targets: n=5000, mean KL −1.1e-09, max KL 2.0e-07,
  max |ΔP| 1.3e-06. **PASS**
- **B. Full-chain backward vs central FD** (double): dL/do_k, dL/dw_mu,
  dL/dw_tau max rel err 3.2e-06 / 5.1e-06 / 1.0e-07 over 12 random instances.
  **PASS**
- **C. float32 vs float64 forward**: max rel diff 1.6e-06 (logP). **PASS**
- **D. Pool/scatter adjoint identity**: rel err 5.0e-08. **PASS**
- **Detection re-verified** on all 60,000 train/val/cal examples: detected
  lines == K, every line non-empty (0 bad). Fallback never triggers.

## 5. Frozen run protocol

1. **Determinism gate** (technical gate before full runs): two runs,
   `--max-steps 200 --seed 42`, time-budget 1500, T4; must be bit-identical on
   all metrics. Submitted via `pool.py submit --worktree
   /home/carlid/dev/m5-loop14-combo` (worktree committed at the treatment
   commit before submit).
2. **Full screen**: three runs, seeds 42 / 123 / 456,
   `--max-steps 38400 --seed <s>` (batch 16 = train.cpp default, identical
   invocation format to the reference jobs), time-budget 7200, T4.
3. Equal steps for every comparison; no cross-step-count comparisons.

## 6. Frozen final analysis (descriptive only)

After all runs complete: per-seed deltas vs the reference jobs (section 1) on
val_nll / val_brier / val_kl / val_acc / val_ece, plus the 3-seed treatment mean
vs reference mean 0.697093. Report facts only. No statistical verdict, no
merge recommendation, no continuation. A positive descriptive direction would
motivate a **separately pre-registered** fresh-seed confirmatory panel (which
would also need the loop13-A C10 outcome on the base) — not this screen.

## 7. Termination and multiplicity

Single pre-registered screen, fixed n=3 seeds, one final analysis, no optional
continuation, no seed shopping. This plan is frozen; deviations void the screen's
descriptive status.
