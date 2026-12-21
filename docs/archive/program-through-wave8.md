# autoresearch: m5-flash-decision

Autonomous research loop for a Jev-style decision model written in plain CUDA and C++.
No PyTorch. No frameworks. Custom kernels, custom training loop, custom inference.

## What this repo is

A decision model that takes an unstructured state, a structured question, and an
ordered list of K options, and outputs a calibrated probability distribution over
the options in one forward pass. The model is a bidirectional transformer encoder.
The hidden state at the [DECIDE] token feeds a linear head that emits K_MAX logits.
Masking logits beyond the example's K and applying softmax give the output
distribution.

Training data is a synthetic decision task with an exact Bayes posterior as the
target. Each example has K options with latent quality scores. Observed attributes
are noisy signals of those scores. The target distribution is the exact posterior
over which option has the highest latent score, computed by quadrature in
prepare.py. Calibration is therefore measurable against ground truth.

The entire stack is C++ and CUDA: data loading, model forward and backward,
optimizer, evaluation, and inference.

The repo follows the karpathy/autoresearch pattern. One file is editable.
Everything else is fixed infrastructure.

The gridworld target is history. The current target is defined by
docs/implementation-spec.md, which is the authoritative interface contract. Read
it before touching code. Design rationale is in docs/pivot-jev-style.md.

## File roles

| File | Role | Editable |
|------|------|----------|
| `prepare.py` | Data prep, dataset generation, target computation | NO |
| `src/model.cu` | Model architecture, CUDA kernels, optimizer | YES |
| `src/model.h` | Model config struct and interface | NO |
| `src/train.cpp` | Training loop driver, eval, metric output | NO |
| `src/infer.cpp` | v2 inference driver (batch-1 eval_probs CLI; built by CMake alongside train — see docs/implementation-spec.md section 7) | NO |
| `src/common.h` | Tensor utilities, dataset loader, random, timing | NO |
| `CMakeLists.txt` | Build configuration. CUDA-only; fails clearly without nvcc (no CPU fallback) | NO |
| `modal_run.py` | Run build and train on Modal GPU | NO |
| `colab_run.py` | Run build and train on Colab GPU | NO |
| `pool/pool.py` | File-based GPU job queue | NO |
| `docs/legacy-policy.md` | Legacy-prevention policy and frozen-history allowlist | NO |
| `tools/legacy_scan.py` | Read-only legacy scanner for the main active path | NO |
| `program.md` | These instructions | human edits |
| `results-jev.tsv` | Experiment log for the current target; append-only frozen evidence | NO (tracked on this branch) |
| `results.tsv` | Gridworld experiment history. Do not add rows. | NO |

## Skill routing

Load the project skills at these points.

- Load `modal` before using the Modal CLI, SDK, documentation, or `modal_run.py`.
- Load `colab-operator` before creating or managing a Colab session, including work through `colab_run.py`.
- Load `technical-writing` and `unslop` before writing or reviewing public documentation, model cards, pull request descriptions, or commit messages.
- Load `reflect` after each experiment wave and before the next wave.
- Follow the `karpathy/autoresearch` pattern in this file. Edit `src/model.cu` for each experiment. Preserve fixed infrastructure. Append evidence without rewriting history.

Do not assume that subagents inherit project skills. The manager must check skill availability in each subagent. If a subagent cannot load a skill, paste the relevant skill instructions into that subagent's task message.

## Setup (one time, before the loop)

NOTE: this setup was already completed for the current branch
(`autoresearch/dec20`) and the loop is running. It is kept for reference when
starting a new run tag. Do not re-run it over the existing repo state — in
particular, never re-initialize or truncate `results-jev.tsv` (step 6).

1. Agree on a run tag with the human (such as `mar5`). Branch `autoresearch/<tag>` must not exist.
2. Create the branch: `git checkout -b autoresearch/<tag>`.
3. Read all in-scope files for full context. Read docs/implementation-spec.md first.
4. Verify data exists: `data/meta.json`, `data/vocab.json`, and the files
   `tokens.bin`, `len.bin`, `target.bin`, `k.bin`, `outcome.bin` under each of
   the prefixes `train_`, `val_`, and `cal_` (for example
   `data/train_tokens.bin` and `data/cal_outcome.bin`).
   If missing, run `python3 prepare.py` (CPU only).
5. Verify the build works: `python3 modal_run.py --build-only`
   (or `python3 colab_run.py --build-only` if Modal is unavailable).
6. Verify `results-jev.tsv` exists with the header row below and its existing
   rows intact (only when starting a brand-new log, create it with that
   header; never overwrite or truncate an existing log — it is frozen
   evidence):
   `commit	val_nll	val_brier	val_kl	val_acc	val_ece	latency_ms	steps	status	description`
   Keep the gridworld `results.tsv` as history. Do not add rows to it.
7. Confirm setup with the human, then begin the loop.

## The experiment loop

STRATEGIC CONTEXT: the canonical budget is 38400 steps (see Rules below),
adopted 2026-12-21 after the budget-scaling probe showed the old 300 s
baseline was under-trained (0.76 epochs, learning curve still descending at
the budget boundary). The probe is complete — do not re-litigate the budget.
All dead axes below were tested at the old under-trained budget unless the
reflections say they were re-tested at 38400 steps. Check docs/reflections.md
for the current reference main and wave outcomes before choosing experiments.

LOOP FOREVER:

1. Check git state: `git log --oneline -3` and `git status`.
2. Read `results-jev.tsv` to see what has been tried and what worked.
   Read `docs/reflections.md` — the manager's durable feedback from previous
   waves. Do not repeat experiments already marked discard or inconclusive
   there unless the reflection says to retest.
3. Edit `src/model.cu` with an experimental idea. This is the ONLY file you edit.
4. Commit: `git add src/model.cu && git commit -m "<short description>"`.
5. Run the experiment on GPU with the canonical flags (always explicit —
   never rely on runner defaults):
   `python3 modal_run.py --max-steps 38400 --time-budget 7200 --seed 42 > run.log 2>&1`
   (or `python3 colab_run.py --max-steps 38400 --time-budget 7200 --seed 42 > run.log 2>&1`,
   or submit through
   `python3 pool/pool.py submit --worktree . --desc "text" --time-budget 7200 --extra "--max-steps 38400 --seed 42"`).
   A run that lands below 38400 steps is inconclusive, never evidence.
6. Read results: `grep -E "^(val_nll|val_brier|val_kl|val_acc|val_ece|latency_ms):" run.log`
7. If the grep is empty, the run crashed. `tail -n 40 run.log` for the error.
   Fix dumb bugs (typos, missing includes, wrong dims) and re-run.
   If the idea is fundamentally broken, log `crash` and revert.
8. Run the same commit with at least 3 paired seeds for screening. A final
   keep/discard verdict requires 6 same-seed pairs; use 10 for close variants
   or when ECE/another high-variance secondary metric is decisive. See the
   evaluation protocol below.
9. Log to `results-jev.tsv` (tab-separated, append rows only — never rewrite
   or delete existing rows; the log is frozen evidence):
   commit (7 chars), val_nll, val_brier, val_kl, val_acc, val_ece, latency_ms,
   steps, status, description. Status is one of keep, discard, crash,
   diagnostic, inconclusive (truncated runs or results below the required
   evidence tier are inconclusive, never evidence). The description must include the seeds, the config, and the
   GPU model and the actual provider/runtime evidenced by the log; worker or
   queue labels alone are not provenance. For multi-seed runs, report the mean
   and standard deviation across seeds. Before appending a raw landing row, cross-check every cell
   against the done JSON and log by the embedded primary job ID, never by row
   position or by reference IDs mentioned in a paired description. Before
   appending, read the current protocol and reflections: never present `2087064`
   as current or use the retired ~0.03 noise-band / same-worker latency wording
   as a gate. If a frozen row contains stale protocol wording, append a
   clarification naming the current rule; never rewrite history. If a frozen
   row is wrong, append a diagnostic correction naming that job ID and the exact
   field; never rewrite history.
10. Advance the branch only when the evaluation protocol's KEEP gate is met.
   A lower point estimate alone is not sufficient.
11. If the gate is not met, do not merge. If an already-merged change later
    fails review, revert it with a new reviewed commit; never rewrite public
    history with `git reset --hard`.
12. After each wave integrates (manager only): load the `reflect` skill
    (`.agents/skills/reflect/SKILL.md`), mine the wave for durable learnings,
    append Accepted/Rejected/Backlog to `docs/reflections.md`, and apply the
    accepted edits to this file and the skills before spawning the next wave.
    The manager gives the feedback and approves its own edits — no user wait.

## Evaluation protocol

- **EXACTLY EQUAL STEPS for every comparison.** Wall-clock budgets make step
  counts jitter (baseline code: 2214 steps -> nll 0.865 vs 2384 steps ->
  nll 0.818, i.e. ~0.05 nll per ~170 steps late in training). Always submit
  with `--max-steps <N>` and a `--time-budget` large enough to actually reach
  N steps, and compare only runs with identical N. A run that hits its budget
  below N is `inconclusive`, never evidence. (Wave-1 reflection 3.)
- Deterministic kernels are a PREREQUISITE. Two identical runs with the same
  seed must produce bit-identical val_nll. If they do not, run
  compute-sanitizer racecheck and fix the kernels before trusting any
  comparison. Determinism gates are shipping QA, not statistical evidence and
  do not count toward seed tiers; a 200-step gate cannot detect late-training
  divergence, so also verify full-run restart fingerprints after preemption.
- **Seed panels and evidence tiers.** Use at least 3 same-seed experiment /
  reference pairs for screening. A final KEEP or DISCARD requires 6 pairs;
  use 10 for close variants or when ECE/another high-variance secondary metric
  is decisive. Runs below the required tier are preliminary and cannot advance
  the branch. Pre-register the hypothesis, base commit, seeds, gates, early-stop
  rule, and termination rule before seeing results; run the reference on the
  identical base and seeds. Confirmation seed numbers must be disjoint from
  screening and earlier panels on that base. Label every panel by base commit
  and rerun it after a base change. Historical/seen runs are stratified
  descriptive context and are NEVER pooled with a fresh confirmation panel.
- **Paired uncertainty with family-wise control.** For the gated set
  `{val_nll, val_brier, val_acc, val_ece}` compute per-seed deltas, their mean,
  sample SD, standard error `SD/sqrt(n)`, and a **two-sided 97.5% Student-t
  interval** with `n-1` degrees of freedom (`k = t_0.9875,n-1`). These are not
  one-sided 95% bounds. A Bonferroni bound across the four gates' 1.25%
  wrong-direction tails limits the family-wise rate to 5% for DISCARD and is
  conservative for the KEEP conjunction. Deterministic same-code/same-seed
  repeats have a zero null; paired variance is dominated by treatment-by-seed
  interaction. Never reuse the historical ~0.03 NLL band for other seed counts
  or metrics. `val_kl = val_nll - 0.694048` is excluded from the gated set:
  the constant Bayes floor makes it identical information to NLL, not an
  independent fifth gate. Latency is host-noise dominated: use interleaved A/B repeats in one
  persistent, fingerprinted physical runtime (same GPU UUID/host, toolchain,
  and driver; the same GPU model or worker label alone is insufficient), not a
  seed-t interval or separate pool jobs. Record the actual provider from the
  runner log. Performance merges also require fresh same-toolchain baselines
  and full-run equality/restart fingerprints; timing and quality evidence are
  separate.
- **Uniform verdict rule.** KEEP requires the UPPER bound of the two-sided
  97.5% NLL interval below zero AND the upper bounds for Brier and ECE <= 0
  AND the lower bound for accuracy >= 0 at the required seed tier. DISCARD
  requires the lower NLL bound above zero OR the lower Brier/ECE bound above
  zero OR the upper accuracy bound below zero. Everything else is INCONCLUSIVE.
  Record `do-not-merge` separately whenever KEEP is not justified; an unresolved
  result is not proof of harm. Single runs are never evidence. Zero tolerance
  applies in BOTH directions: even a small but resolved secondary regression
  can justify DISCARD despite an NLL gain; do not add a positive allowance to
  make a preferred experiment pass.
- **Termination and screening early exit.** When the pre-registered panel
  completes, its verdict is final for that hypothesis: KEEP if every gate pass,
  otherwise do-not-merge (with INCONCLUSIVE if unresolved). Do not automatically
  add seeds forever; more seeds require a new pre-registered hypothesis. Before
  the final tier, an obviously harmful arm may stop early as `diagnostic` +
  `do-not-pursue` when both harm resolution and magnitude were pre-registered;
  the formal DISCARD label still requires the final tier.
- **ECE and supplementary diagnostics.** The existing fixed-draw `val_ece`
  definition remains unchanged and gated; sharing that draw makes paired deltas
  valid even though its absolute value is noisy. Perfect-model floors or
  outcome-resampled ECE are NON-GATING in both directions: they cannot trigger
  KEEP or DISCARD, replace the original metric, or relax this rule. Adding a
  diagnostic requires a manager-approved `docs/interface-changes.md` entry and
  bit-identity verification that every existing output is unchanged.
- **External data and benchmarks are manager-gated.** Every external source
  requires a pinned public revision, hash/provenance record, and per-item
  license review before conversion or publication. Raw or converted third-party
  rows are not public by default; only reviewed aggregate reports and synthetic
  fixtures may be published. OpenDecisions Phase 0 is the only currently
  authorized external-data phase: DecisionBank bulk download, new vocab/build,
  packing, training, and GPU phases require explicit Gate B (measurement-derived
  V/T/K/checkpoint plan) and Gate C (actual-shape timing/VRAM probe and
  re-derived budget) approval. A uniform scorer sanity baseline is not a model
  result.
- Pass `--seed` explicitly through the runner (both `modal_run.py` and
  `colab_run.py` support it, default 42). Use seeds 42, 123, and 456 for the
  initial screen, then a fresh pre-registered 6/10-seed panel for confirmation
  with seed numbers disjoint from every earlier panel on that base. A fresh
  execution on unchanged code and a seen seed is a deterministic reproduction,
  not independent evidence; report reproductions separately and never count
  them toward confirmation n. If a runner ever loses seed passthrough,
  record the gap in `docs/interface-changes.md` instead of silently running a
  single seed.
- Log the seed, config, commit, and GPU model per run in the description
  column. Multi-seed verdicts report mean, sample SD, SE, and the paired 97.5%
  interval for every gated metric. Historical rows citing the old ~0.03 band
  are descriptive only under this protocol. An internal KEEP is not an external
  SOTA claim: public SOTA language also requires the complete all-metrics panel,
  same-worker latency evidence, and comparison with an external baseline.

## Rules

**You CAN:**
- Modify `src/model.cu`. Everything in it is fair game: architecture, kernels,
  optimizer, hyperparameters, attention pattern, normalization, activations,
  model dimensions, batch size, and learning rate.
- Add new CUDA kernels inside `src/model.cu`.
- Change the model config struct values in `src/model.cu` (the struct is
  defined in `src/model.h` but you can change the defaults used in `src/model.cu`).

**You CANNOT:**
- Modify `prepare.py`, `src/model.h`, `src/train.cpp`, `src/infer.cpp`,
  `src/common.h`, `CMakeLists.txt`, `modal_run.py`, `colab_run.py`,
  `pool/pool.py`.
- Install new packages or add dependencies.
- Modify the evaluation script or the metric definitions.
- Change the dataset or the data format.
- Silently diverge from docs/implementation-spec.md. If you need an interface
  change, record it in docs/interface-changes.md.

**The goal: get the lowest val_nll, and improve all metrics.**

`val_nll` is the primary metric. It is the soft-target cross-entropy between
the model distribution and the exact Bayes posterior on the held-out
validation split. Lower is better. It measures how well the model distribution
matches the calibrated ground truth.

All runs record these secondary metrics in results-jev.tsv:

- `val_brier`: mean sum over k of (p_k - target_k)^2 on val. Lower is better.
- `val_kl`: mean KL(target || p_model) on val. Lower is better.
- `val_acc`: fraction of val examples where the argmax of the model
  distribution equals the argmax of the target. Higher is better.
- `val_ece`: equal-mass-binned expected calibration error against the sampled
  outcomes in `val_outcome.bin`. Lower is better.
- `latency_ms`: mean milliseconds for a batch-1 forward pass over 100
  iterations. Lower is better. Target below 50 ms.

A change is kept only under the uniform verdict rule above: resolved NLL
improvement with zero-tolerance all-metrics gates (NLL/Brier/accuracy/ECE;
KL is NLL-derived), at the required fresh paired-seed tier. “Materially
regressing” is not a discretionary tolerance; unresolved results are
inconclusive/do-not-merge.

**Canonical budget: 38400 STEPS (step-defined, adopted 2026-12-21 after the
budget-scaling probe — see docs/reflections.md).** Submit every experiment
with `--max-steps 38400 --time-budget 7200` (time budget is a safety cap
only; wall-clock per step varies by machine 0.121-0.145 s/step, and runs
have hit 97% of a 5600 s cap — HIGH-1 from the perf reviewer: truncation
below 38400 steps is worth 0.001-0.005 nll, verdict-margin scale. 7200 s train + build + eval fits the 9000 s runner timeout. NEVER define the
budget in seconds and never compare runs with different step counts). reference metrics at 38400 steps (main = pre-GQA + muon_lr 0.00125, adopted
2026-12-21 as 3244573 after the combo test showed a NEGATIVE GQA x LR
interaction — see docs/reflections.md): seed 42 val_nll 0.712889,
val_brier 0.006673, val_kl 0.018840, val_acc 0.9400, val_ece 0.011643;
seed 123 val_nll 0.731565, val_brier 0.015943, val_kl 0.037516,
val_acc 0.9020, val_ece 0.022118; seed 456 val_nll 0.738213,
val_brier 0.018772, val_kl 0.044164, val_acc 0.8902, val_ece 0.015427.
The current three-seed reference mean NLL is **0.727556**, **0.033508**
above the fixed Bayes floor 0.694048; the earlier two-seed mean 0.722227
is historical context only. GQA was merged then REVERTED (c9917e6): it wins
at LR 0.0025 but loses at LR 0.00125. The old 300 s baseline (2387 steps,
nll 0.8257) was under-trained at 0.76 epochs. Bayes floor = 0.694048 nats;
val_nll = floor + val_kl.

**VRAM** is a soft constraint. Modest increases are acceptable for meaningful
gains. Do not increase memory use dramatically.

**Simplicity criterion.** All else equal, simpler is better. A 0.001 improvement
that adds 50 lines of hacky CUDA is probably not worth it. A 0.001 improvement
from deleting code is definitely worth it. An improvement near zero with much
simpler code is worth keeping.

**Timeout.** Canonical runs train for exactly 38400 steps with
`--time-budget 7200` as a safety cap (wall-clock per step varies by machine;
7200 s train + build + eval fits the 9000 s runner timeout). A run that hits
the cap below 38400 steps is `inconclusive`, never evidence — resubmit it. If
a run exceeds the runner timeout, treat it as a crash: check the log, record
`crash` or `inconclusive` in the TSV, and move on.

**Crashes.** If a run crashes with an OOM or a bug, check the cause. If it is a
dumb bug (typo, missing include, wrong dimension), fix it and re-run. If the
idea itself is broken, log `crash` in the TSV, revert, and move on.

**NEVER STOP.** Once the loop begins, do NOT pause to ask the human if you
should continue. Do NOT ask the human whether to keep going. The human expects
you to run indefinitely until manually stopped. If you run out of ideas, think
harder: re-read the in-scope files, try combining previous near-misses, try
radical architectural changes, optimize kernels, change the optimizer.

## Idea queue (things to try, in rough priority order)

### Phase 0: deterministic reductions (DONE — verified bit-identical repeated runs, see results-jev.tsv diagnostic row)

The gridworld stack showed about 40% run-to-run variance from atomicAdd
ordering. No comparison is trustworthy until this is fixed.

- Replace every atomicAdd accumulation in the backward kernels (RMSNorm weight
  grad, embedding backward, attention backward for keys and values, loss
  accumulators) with a deterministic fixed-order reduction. Use per-block
  shared-memory partials plus a fixed-order cross-block reduce, or
  single-block-per-row designs.
- Zero-init the grad buffers every step. Verify all paths.
- Verify bit-identical repeated runs with the same seed before any other
  experiment.

### Baseline (DONE — commit 22fcf82: val_nll 0.8257, acc 0.813, ece 0.0236, 1.54 ms, 2387 steps)

### Performance optimizations (from reviewer-perf handoff, 2026-12-21)

Evidence: ~1,130 stream ops/step, Muon alone = 840 launches (78%), est.
25-40 ms/step pure launch overhead at batch 16. Proposals are
MATH-PRESERVING (bit-identical output expected) unless flagged — verify by
full-run metric equality vs canonical at equal steps, not just determinism.
Fresh same-toolchain baselines and a persistent same-physical-runtime A/B
harness are prerequisites for any performance merge; separate pool jobs and
cross-host timings are not A/B evidence.

Accounting audit (Wave 5): canonical Muon is **3.271557 GFLOP/step**. As
executed, attention is `2*QK + 5*full_T^2` per layer, not algorithmic `6*QK`.
The canonical total lower bound is **36.158145 GFLOP/step**, versus
**36.557652** for the full-attention form, so the W=128 window saves only
**0.399507 GFLOP (~1.1%)**, excluding softmax and memory traffic. Mechanistic
Model A is suspended because it double-counts batch-independent Muon. The
empirical refit `22.808710 + 2.859419*GFLOP` is a tentative two-point fit, not
a validated scaling law; label algorithmic and as-executed accounting
explicitly in scaling and performance documents.

- P3 (easiest, ~30 lines): softmax block=1 -> 256 warp-packing with
  identical per-row order.
- P4: eliminate 41 D2D activation saves per step.
- P1 (biggest): Muon shape-class batching — 840 launches -> ~90
  (12-25% step time).
- P2: register-blocked matmul preserving exact k-order (12-25%).
- P5/P6: remove the 2 full device syncs per step -> CUDA-graph full-step
  capture (1.5-2x ceiling; determinism risk: graph replay must preserve
  reduction order — verify bit-identity).
- Combined P1+P2 estimated 1.4-1.7x steps/s = -0.02..-0.035 nll by the
  budget-scaling rule. DO-NOT-DO list (determinism-breaking): cublas,
  tensor cores, atomics, online softmax.
- P8 (batch 32/64): comparability-flagged (changes epochs per step) — only
  with an explicit protocol change.
- P9 (deferred): banded/window-aware AV/backward/softmax candidate. Existing
  P5/P6/P8 numbers are unchanged; P9 stays below P1 and long-T memory work
  until the persistent A/B harness and as-executed accounting are landed.
- HIGH-1 (mitigated): the current safety cap is `--time-budget 7200` (older
  5600/6400 values are historical); slowest canonical run was 5433 s = 97% of
  the old 5600 cap. A cap hit below 38400 steps remains inconclusive.

### Gem experiments (deep-literature team, 2026-12-21 — docs/research/gem-*.md)

Prioritized by predicted impact x feasibility x theory-fit. All at canonical
protocol (38400 steps, batch 16, seeds 42+123 paired, --time-budget 7200,
single change vs main @ 3244573-lineage). Reference: seed42 nll 0.712889,
seed123 0.731565, floor 0.694048.

1. **Down-proj fan-in init fix** (gem-training #1, MANAGER-VERIFIED mechanical
   finding): model.cu:969 single proj_std=1/sqrt(d) applied to down [ff x d]
   whose fan-in is ff=512 -> init std 2x too large. Fix: down init std =
   1/sqrt(ff). Single-line. ALERTS.md WARNING filed.
2. **Probit quadrature head** (gem-choice #1, "Rosetta stone": our floor is
   Thurstone Case-V probit RUM; softmax = Gumbel link = wrong noise family for
   the Gaussian generator). Split off_head_ into W_mu/W_tau, fixed-grid
   log-space erfcf quadrature of the probit integral, analytic backward.
   Predicted biggest val_kl win (gap 0.019 -> ~0.008-0.014). Complex surgery —
   dedicated agent. Brief: docs/research/gem-choice.md.
3. **Attribute-wise sufficient-statistic readout** (gem-choice #2): mean of an
   option's A attribute values is sufficient for the posterior; monolithic
   [DECIDE] readout must learn to find/average ~96 scattered tokens. Surgery:
   option_pool_kernel mean-pool + shared per-option utility map.
4. **Target-temperature annealing** (gem-training #2): virtual sigma
   curriculum via head_forward temperature T0=2->1 over first 25% of steps
   (eval path untouched -> metrics stay honest). model.cu-only.
5. **Looped/shared-weight depth** (gem-arch #1 / gem-choice #4): alias
   per-layer offsets, ~40 lines, CRITICAL hazard: dedupe Muon/AdamW loops in
   step() or shared matrices get 4x updates. Predicted -0.005..-0.020.
6. **Iterative refinement readout** (gem-arch #2): R=3 shared bottleneck cell
   on [DECIDE] state; diagnostic value (localizes encoder vs readout gap).
7. **Gated linear attention / delta-rule scans** (gem-arch #3) and **selective
   SSM scan** (gem-arch #4): heaviest surgery (~250-300 lines), predicted
   -0.010..-0.040; causal layout insight (evidence -> options -> [DECIDE]).
   Later wave, shares scan-kernel infrastructure.
8. **Lookahead slow/fast weights** (gem-training #3) and **gradient
   centralization on AdamW segments** (gem-training #4): later wave.
9. **QK-norm/NormFormer re-test** (gem-training #5): only with the new
   convergence evidence (GKA dead-at-2387 -> keeper-at-38400 precedent);
   pre-registered kill criterion + latency guardrail.

Considered-and-rejected by scouts (do not re-propose): z-loss (no-op under
shift-invariant masked softmax), Shampoo/K-FAC (infeasible in plain CUDA),
data-order sigma curriculum (not model.cu-only), static label smoothing
(wrong for exact posteriors), post-hoc temperature (dead), nested logit/GEV
(no nests in generator), pure EBA (anti-Bayes here), decoy module (no
similarity structure), mixed logit proper (subsumed by probit quadrature).

### Wave 3 priority — UNTRIED axes only (wave-1+2 cumulative: 19 experiments, 0 keepers)

Dead axes — DO NOT RETRY: all size changes (d_model/n_layers/d_ff/n_heads),
attention span/pattern (window 64/256, every-2nd/4th), post-RMSNorm, GeLU,
RoPE base (5000/50000), muon_lr (0.00125/0.005), mean-pool readout,
post-hoc temperature scaling, brier-aux at weight 1.0. See
docs/reflections.md for the evidence.

Untried axes, in priority order (scout-brief support in docs/research/):

1. IIA encoding probe: listwise encoding (incumbent) vs independent
   per-option encoding — tests whether decoy options change relative
   probabilities of other options (independence from irrelevant
   alternatives). docs/research/scout-brief-*.md, docs/pivot-jev-style.md.
2. Hidden-state MixUp (scout-smallmodels: ~-50% calibration error) —
   interpolate hidden states of paired examples during training.
3. Strong weight decay on Muon matrices (scout-smallmodels: strong wd cuts
   overfitting coefficient ~70%; gridworld wd winners do NOT transfer —
   retune on Jev). Muon wd constant in model.cu (~line 1214).
4. Value residual connections: each layer's value vector also feeds the
   residual stream.
5. Grouped-query attention: fewer KV heads than Q heads.
6. Prior correction: adjust logits by empirical option-index frequency in
   the train split (training-free, eval-time).
7. Last-token readout (mean-pool failed; [DECIDE] incumbent).
8. Batch size / gradient accumulation.

### Architecture sweeps

WAVE-1 FINAL (all at equal steps where size changed; see docs/reflections.md
and results-jev.tsv): d_model 384/n_layers 8 (NLL parity but ECE 1.8x worse,
6.3x latency — DISCARD), d_ff 1536 (worse on all — DISCARD), n_heads 8
(worse — DISCARD), full-attention every 2nd layer (worse — DISCARD), RoPE
50000 (worse NLL/acc, better ECE only — DISCARD), mean-pool readout (worse —
DISCARD), sliding window 64 (paired equal-steps confirmation FAILED —
DISCARD; ~4% latency win only). Bigger-is-better is dead (3 independent
confirmations). Incumbent design wins: [DECIDE] readout, full attention
every 3rd layer, window 128, RoPE 10000, d_model 128 / 4 layers / ff 512 /
4 heads. Wave 2 probes UNTRIED axes and opposite directions only.

- Sweep d_model, n_layers, n_heads, and d_ff. Try deeper narrow models and
  shallower wide models. DEAD in wave 1 — do not retry size changes.
- UNTRIED attention directions: sliding window 256 (64 failed), full
  attention every 4th layer (every-2nd failed).
- Sweep the alternating attention pattern. The starting point is full attention
  every 3rd layer and a sliding window of 128 elsewhere. Try full attention
  every 2nd layer, every 4th layer, and window sizes 64 and 256.
- Sweep the RoPE base. The default is 10000. Try 5000 and 50000.
- Readout variants: [DECIDE] position readout (current), mean pool over the
  option token positions, last-token readout.
- Encoding probe: compare listwise encoding (options jointly in one sequence,
  current) with independent per-option encoding. Independent per-option
  scoring can violate independence from irrelevant alternatives (IIA), where a
  decoy option changes the relative probabilities of the other options.
- Compare pre-RMSNorm with post-norm. Compare SwiGLU with GeLU in the MLP.
- Try grouped-query attention: fewer KV heads than Q heads.
- Try value residual connections: each layer's value vector also feeds the
  residual stream.

### Calibration methods

The cal split (5,000 examples, seed 456) exists for this work. Use it.
WAVE-1 FINAL: post-hoc temperature scaling is a DEAD END — fitted T = 1.03,
the baseline model is already calibrated (~0.0002 nll gain). The
`--fit-temperature` flag exists on train.cpp (default off, IC-7) for future
checkpoints. Calibration effort moves to TRAINING-TIME methods.

- Training-time calibration (PRIORITY): try the Brier auxiliary loss during
  training (flag-gated, default off — `--brier-aux`), and MMCE/ECE-style
  auxiliary losses implemented inside src/model.cu's loss.
- Try conformal prediction on the cal split.
- Try prior correction: adjust the logits by the empirical option-index
  frequency in the train split.

### Latency work (target: latency_ms below 50)

- Write a flash-attention-style kernel (tiled, online softmax) to replace the
  materialize-then-softmax attention.
- Use tensor cores (WMMA/MMA instructions) for the matmuls. On gridworld, FP16
  gave 2.56x throughput but fed overfitting. Retest on this task with soft
  targets and strong weight decay.
- Fuse the QKV projection into a single matmul. Fuse RMSNorm plus residual
  into one kernel. Fuse SwiGLU into one kernel.
- Try FP16/BF16 activations with FP32 master weights.
- Overlap data loading with compute (double buffering).
- Optimize the batch-1 shape directly. The latency_ms metric measures a
  batch-1 forward pass.

### Optimizer and training

The starting constants come from gridworld: Muon+AdamW hybrid, muon_lr 0.0025,
Muon-matrices weight decay 0.5, AdamW lr 3e-4 with weight decay 0.1. Retune
them on this task.

- Sweep muon_lr and weight decay. On gridworld, strong weight decay was the
  first win and overfitting was the core problem. Regularization is the
  expected winning direction here too.
- Dropout hurt badly on gridworld. Retest only in combination with other
  regularization.
- Warmup plus cosine decay undertrained on gridworld in the fixed 300 second
  budget. Prefer constant or short-warmup schedules.
- Sweep the batch size and try gradient accumulation.
- Try gradient clipping at different thresholds.

## Output format

The training script prints this at the end:

```
val_nll:          0.123456
val_brier:        0.012345
val_kl:           0.001234
val_acc:          0.876543
val_ece:          0.012345
latency_ms:       12.3
training_seconds: 4821.3
total_seconds:    4950.7
peak_vram_mb:     1234.5
num_steps:        38400
num_params_M:     12.3
```

Extract the key metrics with:
```
grep -E "^(val_nll|val_brier|val_kl|val_acc|val_ece|latency_ms):" run.log
```
