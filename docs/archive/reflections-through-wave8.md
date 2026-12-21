# Reflections

Durable learnings from the auto-research loop, mined by the manager after each
wave (see `.agents/skills/reflect/SKILL.md`). Loop agents read this file before
choosing experiments. Newest at the bottom.

## Wave 1 (2026-12-20, manager: main agent) — first Jev experiment wave

Context: baseline `22fcf82` val_nll 0.8257 / acc 0.813 / ece 0.0236 / 1.54 ms
at 2387 steps. Wave-1 experiments all lost on val_nll: A (d_model 384 /
n_layers 8), B (full attention every 2nd layer), C (RoPE base 50000),
D (mean-pool readout), E1 (d_ff 1536).

Accepted:

1. Fixed 300 s wall-clock budget confounds model-size experiments — A reached
   only 273 steps and E1 1221 steps vs baseline 2387, so their val_nll is not
   comparable. -> Size-changing experiments (d_model, n_layers, d_ff, n_heads)
   run to EQUAL STEPS as baseline (`--max-steps 2387`) with `--time-budget`
   scaled (1500 s+); budget-capped runs log status `inconclusive`, not
   `discard`. -> `program.md` (fixed-budget rule, loop step 5) + spawn
   templates. Status: applied; loop1-A rerun submitted at equal steps.
2. Calibration-only wins are discarded by the all-metrics rule (C improved
   ECE 0.0236 -> 0.0173 but worsened NLL/acc). -> Evaluate calibration methods
   post-hoc on the cal split (temperature scaling) instead of via architecture
   changes; the all-metrics rule stays for architecture. -> `program.md` idea
   queue (temperature scaling raised in priority). Status: queued for wave 2.
3. Width/depth increases (A, E1) hurt at fixed budget; the deep-narrow
   consensus from the scout briefs holds. -> Deprioritize width sweeps; prefer
   constant-size tweaks (attention pattern, readout, optimizer, normalization).
   -> `program.md` idea queue ordering. Status: applied.
4. Main repo `data/` held gridworld-format files; a `--keep` run failed with
   "run python3 prepare.py first". -> Preflight check that
   `data/meta.json` generator and file list match the Jev spec before any GPU
   run. -> Backlog (script-enforceable).
5. Binary checkpoint streaming through Modal logs truncates (75-byte file;
   END marker printed inside the chunk loop). -> Never stream binaries via
   logs; use Modal Volume + sha256 sidecar. -> Fixed in `modal_run.py`
   (volume `m5-checkpoints`, `--keep` verifies size+sha256); note kept here
   for runner authors.

Rejected:

- Weakening the all-metrics keep rule because of C — the rule stays;
  calibration is handled post-hoc (Accepted 2).
- Immediate multi-seed reruns of B/D — deltas vs baseline exceed the 0.05 NLL
  noise band, single-seed evidence is sufficient to deprioritize (runs are
  bit-identical per seed, so the noise band covers seed sensitivity only).

Backlog:

- `tools/preflight.py`: verify `data/meta.json` generator + file list +
  checkpoint size sanity before pool submit.
- compute-sanitizer racecheck on `src/model.cu` backward (gridworld's ~40%
  run variance was never root-caused; Jev stack is deterministic by
  construction but unverified on hardware).
- Multi-seed protocol (3 paired seeds) not yet exercised on the Jev target.

## Wave 1 final (2026-12-21, manager: main agent) — loop2 report integrated

Accepted:

1. Equal-steps reruns CONFIRM width increases hurt: E1b (d_ff 1536 @ exactly
   2387 steps) worse on every metric (nll 0.875 vs 0.826 baseline); E2b
   (n_heads 8 @ 2387 steps) nll 0.841, ece doubles to 0.048. -> Width/depth
   sweeps are conclusively deprioritized; constant-size tweaks only. ->
   program.md idea queue (already annotated; this confirms it).
2. Post-hoc temperature scaling is a dead end on this task: fitted T = 1.03
   (model already calibrated), ~0.0002 nll gain. -> Move calibration effort to
   TRAINING-TIME methods: brier_aux flag, MMCE/ECE-style auxiliary losses.
   Keep `--fit-temperature` as flag-gated tooling (merged to main, see
   docs/interface-changes.md IC-7). -> program.md calibration section.
3. Step-count jitter is a first-class confound: baseline code at 2214 steps
   gives nll 0.865 vs 0.818 at 2384 steps (~0.05 nll per ~170 steps late in
   training). -> ALL comparisons must be at exactly equal steps
   (`--max-steps` + sufficient `--time-budget`); raw deltas from unequal-step
   runs are not evidence. -> program.md evaluation protocol (strengthens
   reflection 1 from wave 1 mid-entry).
4. E3 (sliding window 128 -> 64) improves all five metrics vs baseline at
   2234 steps (nll 0.8213, acc 0.830, ece 0.0173) and its equal-steps
   advantage is estimated ~-0.04 nll (baseline code at ~2214 steps = 0.865).
   -> Manager submitted a paired confirmation: baseline vs E3 code, both at
   EXACTLY 2387 steps, seeds 42 + 123 (jobs 7f37ef61, 5ba79118, f51a9787,
   b57fab27). Merge decision waits for those. -> results-jev.tsv +
   this file when confirmed.

Rejected:

- Merging E3 on the raw single-seed delta alone — rejected: step confound
  (Accepted 3) makes the raw -0.004 nll meaningless; paired equal-steps
  confirmation required first.

Backlog:

- Re-verify `--fit-temperature` default-off path empirically on the next
  main-repo GPU job (loop2 verified functionally; conf jobs use pre-merge
  train.cpp).

## Wave 1 confirmation (2026-12-21, manager: main agent) — E3 paired equal-steps verdict + loop1 final

Accepted:

1. E3 (sliding window 64) DOES NOT CONFIRM at exactly equal steps. Paired
   seeds 42+123, all runs at exactly 2387 steps: mean dNLL +0.0015 (noise,
   slightly worse), ECE worse on both seeds, seed-123 pair worse on every
   quality metric; only latency consistently better (~4%, 1.50 vs 1.56 ms).
   -> DISCARD, do not merge. The original single-run "all-metrics win" was
   step-confound luck — this is exactly why the equal-steps rule exists.
   Latency-only wins are logged as diagnostic for the (already-met) <50 ms
   latency target; quality is the bottleneck, not latency.
2. loop1-A at equal steps (9.5M params, 2387 steps, 3000 s budget): NLL
   parity (0.8239 vs 0.8257) but ECE regressed 1.8x (0.0428 vs 0.0236),
   latency 6.3x worse, VRAM 2.5x worse. -> Bigger-is-better is conclusively
   dead at this step budget, now confirmed by THREE independent size
   experiments (A, E1b, E2b). All wave-2 work is constant-size.
3. Seed variance on this task is ~0.008-0.019 nll between seeds (baseline
   seed42 0.8257 vs seed123 0.8335; E3 seed42 0.8216 vs seed123 0.8405).
   -> The 0.05 NLL noise band in program.md is appropriate; confirmations
   need >=2 paired seeds minimum, 3+ for close calls. Determinism
   re-confirmed at full steps: CONF base seed42 is bit-identical to the
   original baseline row.
4. loop1-B/D confirm the current design wins: full-attention every 2nd layer
   and mean-pool readout are both clearly worse on every metric. -> Keep
   [DECIDE]-position readout and every-3rd full attention as the incumbent;
   wave 2 probes the opposite directions (window 256, every-4th) plus
   untried axes (post-norm, GeLU, GQA, value residuals, IIA probe).

Rejected:

- Merging E3 for its latency win — rejected: latency target (<50 ms) is
  already met at 1.5 ms; the all-metrics rule governs quality metrics.

Backlog:

- Size experiments need budget sized by measured s/step (loop1-A measured
  1.106 s/step -> 2387 steps needs ~2641 s; the suggested 1500 s would have
  stayed inconclusive). If size experiments ever resume, compute budget from
  a measured step time first.

## Wave 2 partial (2026-12-21, manager: main agent) — loop3 architecture probes

Accepted:

1. The paired-seed protocol caught 2/2 false positives this wave: window 256
   (seed42 nll -0.018, looked like a keep) reversed at seed 123 (+0.076);
   GeLU-at-param-parity (seed42 small gains) was worse on every metric at
   seed 123. -> Single-seed deltas inside the 0.05 noise band are reliably
   seed luck on this task. The "apparent keep -> paired seed-123
   confirmation" rule stays MANDATORY for every wave.
2. The attention-span axis is EXHAUSTED: window 64 (wave 1) and 256 (wave 2)
   both failed paired confirmation; full-attention every-2nd (wave 1) and
   every-4th (wave 2) both failed. Incumbent window-128 + every-3rd is a
   robust local optimum confirmed from four directions. -> Remove attention
   span/pattern sweeps from the active idea queue; do not retry.
3. Post-RMSNorm trains stably but costs +0.052 nll; its only win is ECE
   (calibration-only pattern, same as RoPE-50000 in wave 1). -> Pre-RMSNorm
   incumbent confirmed; calibration-only wins remain discards under the
   all-metrics rule.
4. GeLU at EXACT param parity (d_ff 768 vs SwiGLU 512) is worse paired
   (+0.007 mean nll, seed-123 worse on every metric). -> SwiGLU incumbent
   confirmed at equal param count.

Rejected:

- Merging window-256 or GeLU on seed-42 evidence alone — rejected: both
  reversed at seed 123 (Accepted 1).

Backlog:

- loop3 notes pool jobs with provider="any" run via modal_run.py regardless
  of claiming worker (the colab-1 thread executes Modal commands for "any"
  jobs) — documentation note for pool readers, no action.

## Wave 2 final (2026-12-21, manager: main agent) — loop4 training/optimizer probes

Accepted:

1. RoPE 5000 FAILED paired confirmation: seed42 looked like a keep (nll
   -0.017, brier/kl/acc better) but seed123 was +0.059 nll, worse on ALL
   five metrics; paired mean +0.021 worse, ECE worse on both seeds. ->
   RoPE base is confirmed tuned at 10000 (5000 and 50000 both dead). This is
   the 4th false positive caught by the paired protocol (E3, window-256,
   GeLU, RoPE-5000) — the protocol is now validated as essential, not
   optional.
2. muon_lr is confirmed tuned at 0.0025 on Jev: 0.00125 (gridworld winner)
   does NOT transfer (+0.008 nll, ECE 1.4x worse), 0.005 is far outside
   noise (+0.087, all metrics worse). -> Gridworld hyperparameter winners do
   not transfer to the Jev task; every axis must be re-tuned per task.
   Stop sweeping muon_lr.
3. brier-aux at weight 1.0 hurts nll (+0.0215) with no calibration gain —
   consistent with wave-1's finding that the model is already near-calibrated
   (post-hoc T=1.03). -> Deprioritize ALL calibration axes (post-hoc AND
   training-time); if brier-aux is ever retried, weight <=0.1 only.
4. Wave-2 cumulative: 8 experiments, 0 keepers. Wave-1+2 cumulative: 19
   experiments, 0 keepers. The baseline is a robust local optimum at this
   scale/budget across architecture, attention, normalization, MLP,
   optimizer, RoPE and calibration axes. -> Wave 3 targets only UNTRIED axes
   with scout-brief support: IIA encoding probe (listwise vs independent
   per-option), hidden-state MixUp, strong weight decay on Muon matrices,
   value residuals, GQA, prior correction.

Rejected:

- Retrying RoPE/muon_lr/calibration axes in wave 3 — rejected: confirmed
  dead from both directions (Accepted 1-3).

Backlog:

- loop4 protocol note: extra train-binary flags (e.g. --brier-aux) must go
  through --train-args "..."; runners use strict argparse. Document in
  pool/README or runner docs.
- loop4 protocol note: never edit worktree model.cu between pool submit and
  the job's snapshot signal ([modal] shipping line) — gate pipelined
  submissions on that signal.

## Wave 3 partial (2026-12-21, manager: main agent) — loop5 architecture probes

Accepted:

1. GQA (2 KV / 4 Q heads) FAILED paired confirmation — the 5th false
   positive caught by the protocol: seed42 nll -0.0057 with ECE 3.2x worse,
   seed123 reversed (+0.0096, brier/kl/acc all worse), paired mean +0.0020
   (noise, wrong direction), no secondary metric consistent across seeds.
   -> Incumbent 4-head MHA stands. The paired protocol remains essential;
   apparent keeps now fail at a 5/5 rate.
2. Value residuals are dead outside the noise band: nll +0.0598, brier/kl/acc
   all worse; only ECE improved (calibration-only pattern, discardable per
   RoPE-50000/post-norm precedent). -> Raw value vectors destabilize the
   residual scale at this LR; do not retry without a scale fix.
3. IIA encoding probe is BLOCKED BY INFRASTRUCTURE, not by evidence: true
   independent per-option encoding needs a prepare.py data-layout change
   (per-option attributes are interleaved in the shared state text) and the
   reduced probes need a consistency metric in train.cpp — both outside the
   loop agents' editable surface. -> Manager decision needed if this axis
   stays high priority: either authorize a prepare.py/train.cpp interface
   change (recorded in docs/interface-changes.md) or drop the axis. The
   listwise-vs-independent question remains scientifically open.
4. Cumulative: 22 experiments, 0 keepers. Every architecture axis tried so
   far confirms the incumbent; the recurring apparent-keep shape is
   "nll/brier/acc better, ECE worse" on seed 42 only.

Rejected:

- Merging GQA on seed-42 evidence — rejected: reversed at seed 123
  (Accepted 1).

Backlog:

- Manager decision: IIA probe infrastructure (prepare.py layout or
  train.cpp metric access) — authorize via docs/interface-changes.md or drop.
- ECE seed variance is large on identical code (baseline: 0.0236 seed42 vs
  0.0381 seed123, ~60% relative). Single-seed ECE comparisons are nearly
  meaningless; only paired ECE deltas count. Consider reporting ECE as
  paired mean +/- spread in future verdict rows.

## Wave 3 final + STRATEGIC FINDING (2026-12-21, manager: main agent) — loop6 + epochs diagnostic

Accepted:

1. loop6: 0 keepers. MixUp paired +0.0236 nll worse (scout calibration claim
   not reproduced). Muon wd bracketed both directions (0.25/0.5/1.0): 0.5 is
   the paired-neutral optimum; wd 0.25 seed-42 "keep" (-0.0121) reversed to
   +0.0121 at seed 123 (paired mean exactly zero) — 6th false positive
   caught. Prior correction is mathematically dead on this task: generator
   draws z_k iid U(0,1), no exploitable option-index prior exists (offline
   proof: applying data-frequency prior to the TRUE posterior raises NLL
   +0.061). -> Dead axes extended: Muon wd both directions, hidden-state
   MixUp (this config), prior correction.
2. STRATEGIC FINDING — the baseline is UNDER-TRAINED, not repetition-
   limited: batch 16 x 2387 steps = 38,192 examples seen vs 50,000 train
   examples = 0.76 EPOCHS in the 300 s budget. The learning curve is still
   descending steeply at the budget boundary (nll 0.865 @ 2214 steps ->
   0.818 @ 2384 steps, ~0.05 nll per ~170 steps). All 23 experiments so far
   compared variants at this under-trained budget. -> The next lever is
   BUDGET SCALING (manager-controlled, not a model.cu change): probe
   600/1200/2400 s (~1.5/3/6 epochs) on unchanged baseline code to find the
   convergence/overfitting point. If nll keeps descending, the loop adopts a
   longer-budget baseline and re-tests the most promising dead axes at
   convergence (bigger models in particular were only tested under-trained).
   If it turns up, the overfitting point is found and data scaling
   (prepare.py can generate unlimited synthetic data) becomes the lever.
3. Cumulative: 23 experiments, 0 keepers at 300 s. Apparent keeps fail at
   6/6 under paired confirmation.

Rejected:

- More model.cu architecture sweeps before the budget question is answered —
   rejected: every axis was tested under-trained; convergence behavior may
   reorder them (Accepted 2).

Backlog:

- Re-test top dead axes at the new baseline budget if budget scaling wins:
   d_model 384/L8 (was NLL parity under-trained), window 256, GQA.
- loop6 reusable infra: flag-gated MixUp implementation (commit a7d0474,
   default-off bit-identical) if MixUp is retried at other layers/alphas.
- IIA probe infrastructure decision still open (prepare.py layout or
   train.cpp metric access).

## Budget scaling confirmed (2026-12-21, manager: main agent) — FIRST KEEPER

Accepted:

1. Budget scaling is PAIRED-CONFIRMED at 1200 s: seed42 nll 0.7857, seed123
   nll 0.7721 -> paired mean 0.7789 vs 300 s paired mean 0.8296 = -0.051
   nll, every metric better on both seeds. This is the first keeper of the
   session (23 prior experiments, 0 keepers) and it is a BUDGET change, not
   a model.cu change. Curve (seed42): 300s=0.8257, 600s=0.7900,
   1200s=0.7857, 2400s=0.7759 — still descending at 2400 s, no overfitting
   turn (soft exact-posterior targets regularize; gridworld overfitting does
   not reproduce on this task).
2. BAYES FLOOR computed from val targets: E[H(target)] = 0.694048 nats.
   nll = floor + mean KL(target||model) exactly (verified: 0.775915 -
   0.694048 = 0.081867 = val_kl). SOTA on this task = driving val_kl -> 0.
   Headroom closed so far: 0.132 (300 s) -> 0.082 (2400 s). Remaining
   headroom is large; longer budgets and re-tested axes at convergence are
   the path.
3. Runner timeout raised 3600->7200 s (modal_run.py, manager
   infrastructure change, pushed) to allow 4800 s probes. 4800 s seed42 and
   2400 s seed123 probes in flight to pick the canonical budget.

Rejected:

- Adopting 1200 s as canonical immediately — rejected: 2400 s is better on
   seed 42 and its seed-123 pair is in flight; pick the canonical budget
   with paired evidence at each candidate.

Backlog:

- Wave 4 (after canonical budget adopted): re-test top dead axes at
   convergence — d_model 384/L8 (was NLL parity under-trained), window 256,
   GQA, muon_lr retune (LR interacts with budget length).
- Update program.md fixed-budget rule + equal-steps reference step count
   once the canonical budget is adopted; fetch best checkpoint to HF.

## Budget curve paired data (2026-12-21, manager: main agent)

Paired means (seeds 42+123) by budget: 300s nll 0.8296 / ece 0.0308;
1200s nll 0.7789 / ece 0.0260; 2400s nll 0.7658 / ece 0.0345. nll, brier,
kl, acc all improve monotonically with budget; ECE is non-monotonic and
within its large seed-noise range (identical code varies 0.024-0.038).
4800s seed42 probe in flight. PROTOCOL NOTE: at the same wall-clock budget
the two seeds completed different step counts (17386 vs 19074 at 2400s) —
the canonical budget must be defined in STEPS (--max-steps N with
time-budget as safety cap), never in seconds, or comparisons re-introduce
the step confound.

## Canonical budget adopted: 38400 steps (2026-12-21, manager: main agent)

Accepted:

1. 4800 s probe (seed 42, 38402 steps, ~12.3 epochs): val_nll 0.7437,
   brier 0.0196, kl 0.0497, acc 0.892, ece 0.0145 — BEST RUN ON ALL METRICS
   ever measured, and the curve is STILL descending at 12 epochs (headroom
   above the 0.694 Bayes floor: 0.132 at 300 s -> 0.050 now). No
   overfitting turn; soft exact-posterior targets regularize.
2. Canonical budget moved from 300 s wall-clock to 38400 STEPS
   (step-defined: --max-steps 38400 --time-budget 5600 as safety cap).
   Rationale: wall-clock budgets let machines complete different step counts
   (17386 vs 19074 at "2400 s"), re-introducing the step confound; steps are
   the only honest unit. Seed-123 pair at 38400 steps submitted for paired
   confirmation. program.md updated.
3. Wave 4 plan: re-test the most promising dead axes at the new canonical
   budget (d_model 384/L8 was NLL parity when under-trained; window 256;
   GQA; muon_lr retune — LR interacts with budget length). All prior dead
   axes were only tested under-trained; convergence may reorder them.

Rejected:

- Probing 9600 s before re-testing axes — rejected for now: axis re-tests at
   convergence carry more information than extending the same code further;
   a longer final-training probe can come after wave 4 (runner timeout
   would need another raise).

Backlog:

- Data-scaling probe (NUM_TRAIN 50k -> 500k, prepare.py line 89, format
   unchanged, manager-authorized): at 38400 steps the model sees each train
   example ~12x; more data may multiply the budget gains. Test after wave 4.
- Final-training probe at 9600 s+ for the published artifact (needs runner
   timeout raise beyond 7200 s).

## Wave 4 + data-scaling probe launched (2026-12-21, manager: main agent)

- Wave 4 (loop7/loop8) re-tests computable axes at the 38400-step canonical
  budget: window 256, GQA (cherry-pick of loop5 surgery), muon_lr 0.00125
  and 0.005 (LR interacts with budget length). d_model 384/L8 re-test is
  INFEASIBLE at 38400 steps (~1.1 s/step -> ~12 h/job > 7200 s runner
  timeout); backlog item if the size question stays open (would need
  timeout raise + ~12 h slot).
- Data-scaling probe submitted (job d680ab3a, worktree m5-datascale, branch
  datascale/probe pushed): NUM_TRAIN 50k -> 500k (prepare.py line 89,
  manager-authorized, format unchanged), val/cal verified BIT-IDENTICAL so
  metrics stay comparable. At 38400 steps the model sees each example 1.2x
  (vs 12.3x at 50k) — tests whether data diversity multiplies budget gains.
- Canonical-budget seed-123 pair (job 0752b708) still running; paired
  confirmation of the 38400-step reference pending.

## WAVE 4 BREAKTHROUGH (2026-12-21, manager: main agent) — first model.cu keeper + LR reordering

Accepted:

1. GQA (2 KV / 4 Q heads) CONFIRMED PAIRED at the 38400-step canonical
   budget: seed42 nll -0.0096, seed123 -0.0115 vs canonical pairs; paired
   mean 0.7489 vs 0.7595 (-0.0106); brier/kl/acc paired means all better;
   ECE paired mean marginally worse (0.0333 vs 0.0309, within ECE seed
   noise). MERGED to main (0542295, cherry-pick of loop8 commit fa987bc,
   model.cu only). This is the FIRST model.cu keeper of the session —
   23 experiments at the old under-trained budget all failed, and
   convergence reordered the axes exactly as the budget-scaling finding
   predicted. New canonical reference at 38400 steps: seed42 nll 0.7341,
   seed123 0.7637, paired mean 0.7489.
2. muon_lr 0.00125 at 38400 steps (seed 42): nll 0.7129 (-0.031 vs
   canonical), ALL FIVE metrics better, val_kl 0.0188 = only 0.019 nats
   above the Bayes floor. Constant LR 0.0025 was too high late in a
   38400-step run; lower LR settles closer to the optimum. Seed-123 pair
   queued (job 5e67c6fa) — if it confirms, wave 5 tests the
   GQA + muon_lr 0.00125 combo.
3. window 256 re-test at convergence: all metrics worse on seed 42
   (nll 0.7499 vs 0.7437) — dead again, attention-span axis stays closed.

Rejected:

- Merging muon_lr 0.00125 before its seed-123 pair lands — rejected:
   paired protocol is mandatory (6/6 apparent keeps reversed at the old
   budget; GQA is the first to survive it).

Backlog:

- Wave 5: GQA + muon_lr 0.00125 combo test at 38400 steps (both confirmed
   individually vs the old canonical; interaction untested).
- ECE caveat on GQA: paired ECE marginally worse; if ECE becomes the
   binding metric, apply --fit-temperature post-hoc on the cal split.
- loop8 nested its worktrees inside the main repo dir
   (m5-flash-decision/m5-loop8*) — hygiene: move or gitignore.

## muon_lr 0.00125 PAIRED-CONFIRMED (2026-12-21, manager: main agent) — second keeper

Accepted:

1. muon_lr 0.0025 -> 0.00125 at 38400 steps: paired mean nll 0.7222 vs
   canonical 0.7595 = **-0.0372** (seed42 -0.0308, seed123 -0.0437 — outside
   the ~0.03 seed-noise band, same direction both seeds), ALL FIVE metrics
   improve on both seeds and paired means (brier -0.0168, kl -0.0372,
   acc +0.0483, ece -0.0140). Paired mean leaves only 0.0282 nats above the
   0.694048 Bayes floor. LR x budget interaction confirmed from both
   directions (at 2387 steps 0.00125 was +0.0084 worse; at 38400 it is
   -0.037 better). Merge decision waits for the GQA+muon_lr combo pair
   (jobs c7f23ec3/c2cd1499) — main already carries GQA, so merging muon_lr
   onto it IS the combo; the in-flight jobs verify the interaction.
2. LR bracket at convergence complete: 0.005 -> 0.8159 (dead), 0.0025 ->
   0.7437, 0.00125 -> 0.7129 (seed42, monotonic down). Backlog: probe
   0.000625 on the combo base; retune AdamW lr and Muon wd at the new LR.
3. PROCESS HAZARD (loop7 report): pool.py labels jobs by `git rev-parse
   HEAD` but modal_run.py ships working-tree file content — a job can be
   labeled with a different commit than the code it ran (loop7 verified one
   case three ways). -> Rule: commit the intended code as HEAD BEFORE
   submitting; manager jobs (combo, datascale) already comply. Document in
   pool README backlog.

Rejected:

- Merging muon_lr before the combo pair lands — rejected: main carries GQA,
   so the merge IS the combo; verify the interaction first (in flight).

Backlog:

- Wave 5 on the combo base: muon_lr 0.000625, AdamW lr retune, Muon wd
   re-bracket at the new LR, 3rd paired seed for GQA (loop8 recommendation).
- pool README: document the HEAD-label vs shipped-content hazard + the
   commit-before-submit rule.

## COMBO TEST: negative GQA x LR interaction (2026-12-21, manager: main agent) — GQA reverted

Accepted:

1. GQA + muon_lr 0.00125 combo (jobs c7f23ec3/c2cd1499, both seeds at 38400
   steps): paired mean nll 0.7383 vs muon_lr-only 0.7222 = **+0.0160 WORSE
   on both seeds, ALL metrics worse** (brier/kl/acc/ece). GQA wins at LR
   0.0025 (-0.0106 paired) but LOSES at LR 0.00125 (+0.0160). Keepers do
   not stack — interactions must be tested, not assumed.
2. DECISION: revert GQA from main (c9917e6) and adopt pre-GQA +
   muon_lr 0.00125 (3244573, model.cu verified byte-identical to the
   winning experiment code). New canonical: paired mean nll 0.7222, seed42
   0.7129 / seed123 0.7316, 0.028 nats above the 0.694048 Bayes floor.
   Best single run ever: seed42 nll 0.7129, kl 0.0188.
3. Science log: the loop now has 2 confirmed keepers (budget scaling,
   muon_lr 0.00125), 1 confirmed-then-reverted keeper (GQA — interaction),
   and a definitive method: single-change paired tests + combo tests before
   stacking. GQA remains available in history (fa987bc) if a future LR
   regime favors it.

Rejected:

- Keeping GQA for its LR-0.0025 win — rejected: the deployed config trains
   at 0.00125, where GQA measurably hurts on every metric.

Backlog:

- Wave 5 on the new base (pre-GQA + muon_lr 0.00125): muon_lr 0.000625
   (LR curve monotonic down at convergence: 0.005->0.8159, 0.0025->0.7437,
   0.00125->0.7129 seed42), AdamW lr retune, Muon wd re-bracket at the new
   LR, 3rd paired seed for the canonical reference.
- HF model card must be updated to the muon_lr-only checkpoint (GQA content
   removed) — in flight with this entry.

## Reviewer swarm active + first CRITICAL handled (2026-12-21, manager: main agent)

The async reviewer swarm (docs/reviewer-swarm.md) is operational: 2 correctness
reviewers (kernels, metrics) + 4 performance specialists (training, inference,
memory, pipeline), all persistent ~10-min loops, non-blocking, CRITICAL ->
reviews/ALERTS.md + direct manager notification.

First deliveries:
1. reviewer-perf (generalist, now stood down) handoff: ~1,130 stream ops/step,
   Muon = 840 launches (78%), 25-40 ms/step launch overhead; proposals P1-P6
   (math-preserving launch reductions, est. 1.4-1.7x steps/s = -0.02..-0.035
   nll by the budget rule) added to program.md idea queue; impl-perf agent
   spawned for P3/P4/P1 with mandatory bit-identity + metric-equivalence
   verification. HIGH-1 (budget cliff at 97% of cap) mitigated: safety cap
   raised 5600 -> 6400 s.
2. reviewer-perf-pipeline CRITICAL: active Modal preemption storm on the
   wd0.25 seed-123 pair job (3 preemptions/16 min, attempt 4 pacing fine).
   Manager actions: storm advisory to all agents, hold new canonical
   submissions, num_steps==38400 verification required on landing (done for
   7fdd0318/7c8481ae: both clean). Completed runs remain bit-valid.
3. reviewer-perf-pipeline PP-4 (latent WARNING, verified real): pool.py colab
   branch omitted --exec-timeout; colab_run.py defaults to 3600 s and would
   kill canonical jobs at 60 min. FIXED in pool.py (exec-timeout = budget +
   1800 s). Daemon restart deferred until in-flight jobs drain (restart would
   kill their subprocesses; no provider=colab jobs pending meanwhile).
4. Pipeline baseline correction: per-job overhead is ~26 s median (not
   minutes); real turnaround costs are preemption restarts and slot capacity.

Also logged: wd 1.0 discard (+0.052 nll, dead at new LR), canonical seed 456
(nll 0.7382; 3-seed canonical mean 0.7275, spread 0.025 — use 3-seed means
where available).

## Storm escalation + hardening (2026-12-21, manager: main agent)

- reviewer-perf-training CRITICAL addendum: preemption storm spread to a
  second job (b11152fc lost ~67 min GPU, restarted from step 0); evidence
  shows it is workspace-capacity-wide (Modal's own preemption message on a
  colab-1-labeled job, consistent with the known provider=any-runs-Modal
  quirk), not one-host-specific. Single-host mitigation won't work.
- Manager hardening: Modal function timeout raised 7200 -> 9000 s (main +
  all 6 active worktrees synced); submission safety cap guidance raised
  6400 -> 7200 s (protects restarted attempts on slow hosts from truncating
  below 38400 steps; truncation threshold moves from ~166 to ~187 ms/step).
  Agents notified; num_steps==38400 verification remains mandatory on every
  landing. reviewer-perf-training re-invoked per protocol.
- reviewer-perf-training baseline (8 passes): step time 120.6-141.5 ms
  (median 126.2, n=12; spread is instance-level not thermal); ~1079 kernels
  + ~50 copies + 2 syncs per step; time-split model ~46 ms compute + ~80 ms
  batch-independent overhead (64% of step); per-op floor ~20 us; eval
  overhead 0.16% (non-issue). Proposals T0-T8 filed incl. per-phase timers
  as enabling step. Reviewed impl-perf P3 commit a264ed1: determinism-
  preserving by construction; bit-match probes queued (baseline 200-step
  val_nll 1.533043).

## Integration + observability audit (2026-12-21, manager: main agent)

Accepted:

1. loop9-b AdamW lr 1.5e-4 paired result -> paired NLL Δ +0.000859 is inside
   the noise band and seed direction reverses; formal status is
   **inconclusive / do-not-merge**, not a keeper and not proven harm ->
   `program.md` Evaluation protocol, applied. Independent reviewer-metrics and
   integrator pass 22 reproduced all gates and arithmetic.
2. Async review found a historical latency transcription mismatch -> every raw
   landing cell must be checked against done JSON/log by explicit primary job
   ID; frozen-history errors get an ID-targeted append-only diagnostic
   correction, never a rewrite or row-position edit -> `program.md` loop step 9,
   applied; cea379e6 correction published in commit c61a559.
3. Recurring ledger transcription hazard -> integrator owns a one-off
   stdlib validator with fixture tests and real-repo read-only audit ->
   `tools/validate_results.py` + `tools/test_validate_results.py`, delegated;
   no new persistent role and no roster growth.
4. User reported ineffective TUI pane utilization -> live Rex size inspection
   found training 130x42 but rendered 80 columns because width was detected
   only at startup and height was unhandled; narrow panes also wrapped and
   compact frames could leave usable rows empty -> dynamic width/height
   refresh, narrow/wide/short/resize tests, and spare-row content restoration
   in `tools/monitor/`, obs-dashboard in progress. Manager must review green
   tests and repeated live captures before deployment.
5. Swarm shape reviewed from a fresh census -> retain current shape; the
   general performance reviewer was already retired, four specialists remain
   active, and validation work routes to the existing integrator -> no roster
   change.

Rejected:

- Calling loop9-b a proven-worse `discard` — the paired delta is deep inside
  noise, directions reverse, and the close-variant seed minimum is incomplete.
- Rewriting the frozen TSV row or matching ledger entries by list position —
  append-only evidence and embedded primary job IDs are required.
- Padding TUI frames with blank rows to claim full-height utilization — use
  available rows for real optional detail; naturally short full content may
  remain short.
- Deploying the monitor diff while its tests are mid-edit or failing — green
  tests plus live resize/no-scroll verification are mandatory.
- Spending the next saturated GPU slot on loop9-b seed456 ahead of the wd0.25
  arbitration and GEM1/loop13 experiments — there is no keep signal; revisit
  only if a new hypothesis justifies it.

Backlog:

- Integrator validator: enforce primary-ID parsing, reference-ID ambiguity
  handling, decimal rounding, corrected vs uncorrected mismatches, and
  malformed-row detection with temporary fixtures.
- impl-perf P3+P4 has 200-step cross-host bit-identity but no canonical
  38400-step equivalence landing; do not merge until a current-base full run
  verifies every metric and clean paired timing. P1 remains unimplemented.
- Dashboard deployment verification must cover actual Rex sizes 130x42,
  57x19, 70x24, 70x15, and 130x19, plus resize and stable title counts.

## Calibration protocol + deployment audit addendum (2026-12-21, manager: main agent)

Accepted:

1. Independent statistical review -> replace the fixed cross-metric noise band
   with per-seed paired deltas, sample SD/SE, and **two-sided 97.5% Student-t
   intervals** (`k = t_0.9875,n-1`), Bonferroni-controlled across NLL/Brier/
   accuracy/ECE for a family-wise 95% wrong-direction rate in either direction;
   3 seeds screen, 6 support a final verdict, and 10 are required for close or
   calibration-decisive comparisons -> `program.md`, applied. Zero tolerance
   applies to KEEP and DISCARD, with a final termination rule and pre-registered
   screening early exit; unresolved results never become automatic seed loops.
2. loop10's offline ECE analysis -> the perfect posterior scores 0.020238 on
   the fixed validation outcome draw and 0.0131 ± 0.0034 over 2000 resamples,
   demonstrating substantial single-draw ECE noise -> retain as NON-GATING
   diagnostic context in both directions. The original `val_ece` definition
   and gate remain unchanged; sharing the draw keeps paired deltas valid.
3. wd0.25 has consistent NLL/Brier/KL/accuracy gains but unresolved ECE ->
   complete the arm with a **fresh independent current-base panel**, not by
   pooling seen runs or deterministic reproductions. Pre-registered confirmation
   seeds, verified unused anywhere in the pool before submission:
   **777, 1234, 2024, 5, 99, 31337, 2718, 101, 2027, 65537**. All 20 full runs
   are new; screening seeds 42/123/456 are disjoint and remain stratified
   screening context only -> loop10 manifest/backlog; no jobs submitted and no
   fresh-panel results seen.
4. Ledger validator -> 30/30 fixtures, real-repository exit 0 with zero
   uncorrected mismatches/unexplained gaps, and a manager negative control
   that deliberately corrupted a correction cell and correctly failed ->
   `tools/validate_results.py` + `tools/test_validate_results.py`, completed.
5. Dashboard dimension report -> 78/78 tests, real pty resize coverage,
   geometry-preserving restart helper, and repeated live captures at every
   actual Rex size -> `tools/monitor/` + `docs/observability.md`, deployed.
   Jobs was recovered; all seven affected panes have one title, advancing
   timestamps, full useful height, bounded width, and no scrollback growth.

Rejected:

- Reusing screening seed numbers for "independent" confirmation — unchanged
  code and seed deterministically reproduce the seen result, so confirmation
  seeds must be disjoint and reproductions reported separately.
- Ambiguous one-sided 95% bounds, unadjusted four-gate multiplicity, or pooling
  seen favorable seeds into confirmation — each can bias KEEP/DISCARD; the
  adopted rule uses explicit two-sided 97.5% intervals, Bonferroni control,
  and fresh stratified panels.
- Supplementary ECE diagnostics triggering either verdict direction, or
  automatically adding seeds after every inconclusive panel — diagnostics are
  non-gating and each pre-registered hypothesis has a termination rule.
- A positive ECE tolerance or loop10's perfect-model actual-draw value as a
  "ceiling" for KEEP — a single noisy draw is not an upper bound, and a
  post-hoc allowance would weaken the user's all-metrics objective.
- Replacing or retroactively relaxing `val_ece` with resampled ECE — new
  diagnostics must preserve every existing output and require an interface
  change plus bit-identity verification.
- Jumping immediately to wd 0.125 — defer until the pre-registered wd 0.25
  10-seed panel resolves the current promising arm; avoid bracket inertia.
- Calling an internal NLL win external SOTA — matched-host latency and an
  external baseline comparison are still missing.

Backlog:

- loop10: prepare a fresh, independent current-base confirmation manifest:
  20 full jobs (10 disjoint pre-registered seeds × experiment/canonical
  reference) plus four 200-step determinism gates (two per arm), 24 jobs total.
  Use seeds 777/1234/2024/5/99/31337/2718/101/2027/65537, exact quantiles
  k=3.163381 (df=5) and k=2.685011 (df=9), and the pre-registered termination
  rule. Accepted harm-only screening early stop: mean NLL delta > +0.02 with
  all completed seeds positive and >=6 pairs; no keep-side early stop and no
  formal DISCARD without the strict final-tier gate. Do not mix historical runs
  or deterministic reproductions into confirmation. Use commit-before-submit
  and shipping-content identity checks; label the panel by base commit.
  Determinism gates are QA, not evidence. Manager releases jobs only after the
  current loop9/loop11/loop12/loop13 landings are integrated and slots are
  available.
- Optional IC-10: add deterministic outcome-resampled `val_ece_mc` and a
  perfect-model reference as SUPPLEMENTARY, NON-GATING diagnostics in both
  directions. Not authorized or started; requires manager interface review and
  proof that all existing metrics and training trajectories remain bit-identical.
- impl-perf P3+P4 still needs a current-base 38400-step equivalence run and
  clean paired timing before merge; P1 remains unimplemented.
- Swarm shape remains unchanged: loop10 owns the panel, reviewer-metrics
  audits the statistics, integrator owns landings/ledger, and no new
  persistent role is justified by this wave.

## Wave 5 integration reflection + swarm reshape (2026-12-21, manager: main agent)

Accepted:

1. **Activity is not integration.** A team deliverable counts as landed only
   when the main branch contains it, its required evidence and tests are
   attached, and the verified public push is complete. Uncommitted reports,
   ignored reviews, idle agents, and prepared GPU manifests are work in
   progress, not results -> integrator scope expands to every deliverable and
   a public integration board; manager retains final audit/publishing.
2. **OpenDecisions Phase 0 is a data/evals infrastructure result, not a model
   result.** The pinned fetch/hash, official uniform-scorer sanity run,
   aggregate schema/length/OOV measurements, synthetic fixtures, and license
   inventory are public at HEAD `661fc80`. External conversion/publication
   remains gated by per-item license review; DecisionBank bulk download, new
   vocab/build, packing, training, and GPU phases require explicit Gate B and
   Gate C approval -> `program.md` external-data rule, applied in the working
   tree; no raw/converted third-party rows may be published by default.
3. **Worker labels are routing metadata, not provider provenance.** The
   canonical `40c98e52` record is labeled `colab-1` but its log proves Modal
   CUDA 12.4. Audit every done JSON against its actual log, preserve frozen
   evidence/verdicts, and append exact-field corrections rather than rewriting
   history -> `program.md` logging/protocol rules, applied; integrator audit
   assigned and running. Fresh same-toolchain baselines remain mandatory.
4. **Performance evidence must be same-runtime and as-executed.** Separate
   pool jobs and cross-host 2.45 ms readings cannot establish a regression or
   speedup. Require one persistent fingerprinted physical runtime, interleaved
   baseline/candidate repeats, fresh baselines, full-run equality/restart
   fingerprints, and separate timing evidence -> `program.md` performance
   rules, applied; temporary `ab-harness` owner spawned for additive CPU-tested
   tooling and an IC-12 draft, with no GPU release before manager review.
   Canonical accounting is now stated as 36.158145 GFLOP/step lower bound
   (Muon 3.271557), full-form 36.557652, window saving 0.399507 (~1.1%),
   excluding softmax/memory; Model A stays suspended and the two-point refit
   is tentative. The banded candidate is P9; existing P5/P6/P8 numbers stay
   unchanged.
5. **T2 ECE needs an overall-statistic interval.** Reviewer-metrics delivered
   M1 (paired group cluster bootstrap of the overall equal-mass ECE delta,
   shared draws, recomputed bins, type-7 tails) plus a shared reference and
   16/16 passing tests, including the sign-flip negative control. Adoption is
   assigned to evals-engineering with golden direction/degenerate/tie/MC
   tests and independent re-review -> `docs/evals/comparison-protocol.md`.
   Until that lands, every T2 ECE-gated verdict remains suspended; the
   all-metrics zero-tolerance rule is not relaxed.
6. **Scaling documents must carry their uncertainty with them.** As-executed
   accounting and the corrected embed-backward thresholds are accepted for the
   next documentation audit, but Model B′ remains a two-point empirical fit,
   embed_backward throughput is unmeasured, and V16k/T=512 DecisionBank remain
   unauthorized -> scaling authors/auditor; do not publish planning estimates
   as validated scaling laws.

Rejected:

- Treating a completed agent turn, an uncommitted document, or a prepared
  queue entry as a landed improvement; requiring a commit/evidence/test/push
  chain prevents the perf-team integration failure from recurring.
- Using worker names, GPU model alone, or separate hosts as provider or
  same-runtime evidence; using algorithmic MAC window savings as executed
  step-time savings; or merging P1/P3/P4 from 200-step/cross-host checks.
- Pooling seen seeds, retroactively relaxing ECE/all-metrics gates, publishing
  raw or converted third-party data before license review, or calling an
  internal synthetic result external SOTA.
- Adding another management layer while integration is the bottleneck, or
  releasing GEM2/loop12/wd0.25/scaling/performance jobs implicitly.

Backlog:

- Integrator: complete the all-done provider-provenance audit, append-only TSV
  corrections, ALERTS/landing notes, and `tools/validate_results.py --all`
  exit 0; then maintain the public integration board.
- ab-harness: finish additive `evals/perf/` tooling, CPU tests, and IC-12
  draft; manager must prove the persistent same-runtime mechanism before any
  GPU A/B or performance merge.
- evals-engineering + reviewer-metrics: adopt and independently re-review M1
  with the authoritative Addendum A.5 goldens; keep R1 open until then.
- docs-sync/evals/data/scaling: audit and publish documentation in separate
  reviewed commits with public evidence links; scaling waits for its author
  and auditor. Re-run scanner, active-path, monitor, and validator suites after
  final edits.
- obs-dashboard: finish adaptive topology tests/docs and verify 130x42,
  80x24, and 57x19 live frames, advancing timestamps, one title, and bounded
  scrollback before committing the topology change.
- Publish HF checkpoints/model cards only for a qualified, reviewed model
  improvement; no model improvement has qualified and external/all-metrics
  SOTA remains unproven.

Swarm reshape decision:

- **Grow temporarily:** `ab-harness` owns the missing persistent-runtime
  evidence path; this is an engineering deliverable, not a new management
  layer. The existing integrator expands to all landings and the public board.
- **Reshape cadence:** persistent correctness/performance reviewers move to
  event-driven review of actual diffs/results rather than continuous generic
  polling; reviewer-metrics remains engaged for M1 adoption and independent
  re-review. Temporary reviewers/authors stay alive until their deliverables
  are integrated, then are retired explicitly.
- **Shrink after evidence:** `evals-phase0` is eligible for retirement because
  its Phase 0 deliverable is publicly landed; scaling, docs, dashboard, and
  performance-review roles remain active while their outputs are unlanded or
  under audit. Roster/census updates accompany the next verified integration
  commit; no experiment queue/hold state changes are authorized by this
  reflection.

## Integration protocol-wording addendum (2026-12-21, manager: main agent)

Accepted:

1. New ledger rows must be checked against the **current** protocol, not an
   agent's remembered HEAD. Loop13-B row L118 cited `2087064` and the retired
   ~0.03 band even though its n=1 diagnostic verdict was correct -> append a
   current-protocol clarification and add a pre-append current-protocol check
   to `program.md` step 9. Frozen wording is clarified, never rewritten.
2. Independent review must cover evidence status as well as arithmetic. The
   docs audits caught ignored-evidence dependencies, false "landed/public"
   claims, stale protocol mirrors, and cross-file dependencies that arithmetic
   review alone missed -> publish only dependency-complete documentation units
   after content and citation re-review.
3. Automated performance claims need a pre-registered distributional guard,
   not only a mean delta -> ab-harness N1 median/sign-consistency requirement
   before IC-12 or any live run.

Rejected:

- Editing frozen ledger rows to remove stale wording, treating a clean local
  test run as proof for an external clone, or publishing one side of a
  cross-linked documentation pair while its references are still unlanded.
- Inferring provider from a commit cell, worker slot, or frozen description
  after log-level corrections exist; commit cells are not unique job IDs.

Backlog:

- Add an epoch-aware validator lint with fixtures for stale protocol HEAD /
  retired noise-band / same-worker wording in newly appended rows; historical
  rows remain frozen and require explicit clarification rather than a global
  rewrite.
- Publish the NumPy version and per-file SHA-256/byte manifest needed for
  independent exact `data/` regeneration; until then record the limitation.
- Keep complete artifact hash manifests with every frozen review snapshot.

Swarm reshape: no new role. The existing integrator receives the current-
protocol append template; reviewers remain event-driven on stable hashes.

## Wave 6 focused operations reflection (2026-12-21, manager: main agent)
Accepted: the broad lean stop also idled roles with direct model value ->
reactivate only targeted kernel correctness, one training and one inference
performance analysis, README reproducibility checking, and an existing-log
experiment-progress dashboard panel; each has one deliverable and no
merge/deploy authority -> manager role messages and this log, active.
Accepted: validator classification produced three GEM2 rows for one landing ->
one raw diagnostic row per primary job and classifier issues reported to the
manager instead of wording-refinement appends -> integrator-state.md, active.
Accepted: the direct Colab quickstart omitted the local exec timeout and the
status bullet generalized Modal's 9000 s timeout to Colab -> add an explicit
`--exec-timeout 9000` and distinguish the two runners -> README.md, manager-
verified with the actual parser and legacy tests.
Accepted: the existing job monitor lacked completed-experiment context ->
add only a descriptive latest-completed current-v2 summary to the existing
Rex pane, with no cross-run ranking or legacy metric fallback ->
tools/monitor/jobs.py + test_monitors.py, manager-verified with 81/81 monitor
tests and real bounded frames.
Accepted: `disable-model-invocation` hid both required writing skills from the
model. Remove that field. Verify both loads in a fresh parent process.
Target: `.agents/skills/`, landed in `24ca6a4`.
Accepted: subagents did not inherit project skills in the current runtime.
Add explicit skill routing. When a subagent cannot load a skill, require
manager-provided instructions. Target: `program.md`, active.
Rejected: continuous status documentation, adaptive dashboard layout polishing,
and new performance harnesses while all GPU slots are occupied — these consumed
manager attention without producing model evidence.
Rejected: parallelizing loop13-A option-pool detection/accumulation without a
same-instance A/B — analytic cost and landed timings are below instance noise,
and changing fixed-order accumulation threatens the determinism prerequisite.
Rejected: a dashboard BEST DONE val_nll leaderboard — unequal-step, failed, and
diagnostic records are not comparable and must never be ranked as model quality.
Rejected: the detached auxiliary head CE variant for the current wave. It would change
the base during an active screen. The change requires full-run reproductions.
When training starts on new-vocab data, detection failure trains the incumbent
fallback. Target: no code change.
Backlog: fix the validator's plural-job row classification with a regression
test before any further GEM2 ledger publication; do not rewrite frozen rows.
Backlog: pinned host staging for the serialized eval copy/launch chain remains
a candidate only until a persistent GPU-UUID/host/toolchain-fingerprinted
interleaved A/B runtime and full-run equality/restart evidence exist; separate
pool-job latency cells are not performance evidence.
Backlog: implement proposed IC-13 role metadata after the active screen. The
independent kernel review approved the design. Add numeric-mask bounds checking.
Unknown templates must fail loudly. Validate quality equality separately from
latency on a self-consistent new-vocab fixture. Target: design only, no code change.
Rejected: ledger append without a schema preflight produced three malformed
uncommitted rows. The integrator removed only those new lines and restored the
validated baseline. Manager verified that all 130 pre-existing lines were
byte-identical. The final validator exited 0. Target: `reviews/integrator-state.md`
and the manager audit.
Backlog: enforce the 10-field schema, `classify_row`, and writing-style checks
before every ledger append. Never use deletion as remediation for frozen rows.

Swarm reshape: grow only the five bounded roles above; keep broad metrics
review, memory/pipeline performance, data/scaling, and documentation-publication
roles idle until a concrete model result needs them. GPU experiment ownership
remains with loop12 and loop13; integration remains with the integrator.

## Wave 7 (2026-12-21, manager: main agent)
Accepted: loop13-A improved NLL, Brier, and accuracy on all three screen seeds,
but every gated interval crossed zero -> append the raw seed456 row and an
INCONCLUSIVE / do-not-merge manager verdict at ledger L135-L136; open a new
fixed-n confirmation hypothesis rather than merging or adding screen seeds ->
`docs/research/loop13a-c10-preregistration.md`, manager publishes before any
C10 submission.
Accepted: independent metrics review rejected an unadjusted three-pair early
look because data-dependent continuation would invalidate the final df9
Student-t coverage -> remove every early look, early stop, and interim verdict;
require exactly 20 fresh runs and one final 10-pair analysis -> the same
pre-registration, reviewer GO on turn 16.
Accepted: the reviewer requested execution binding to the reviewed document ->
pin pre-registration SHA-256
`a3409483d6bbe614b0c9097536f904e40e9e5eae91fc6a620f8eda16b8b08acc`
in the C10 manifest and every job description, active.
Accepted: a job marked `any` executed Modal even when the `colab-1` slot
claimed it -> record the actual runner-log provider and pin every C10 job
explicitly to Modal; do not claim Colab execution from a worker label -> job
schema and pre-registration, active.
Rejected: merging loop13-A from three pairs, pooling fresh runs with historical
canonical references, or reusing seen seeds as independent confirmation.
Rejected: changing pool routing or implementing IC-13 during active loop13-B
and C10 execution. Provenance and the pinned base stay fixed.
Backlog: fix `pool/pool.py` so a worker's provider resolves `any` jobs, add
routing tests, and parse actual provider evidence before relying on the Colab
slot for full runs.
Backlog: enforce technical-invalidity-only reruns in the C10 manifest. Never
rerun a valid pair because its metrics are undesirable. Apply the existing
determinism and post-preemption fingerprint rules to every landing.

Swarm reshape: the census found 33 child agents with only integrator and loop13
running. Activate reviewer-metrics only for the independent screen and design
review; it returned GO and is idle again. Keep the other idle roles idle. The
integrator owns raw landings, while the manager retains fixed-n statistics,
verdicts, reflection, and publishing. No new persistent role is justified.

## Wave 8 (2026-12-21, manager: main agent)
Accepted: loop13-B reversed direction across seeds and its near-zero mean NLL
delta had large uncertainty -> append raw L137 and the INCONCLUSIVE /
do-not-merge verdict at L138; terminate the current hypothesis with no new
panel -> `results-jev.tsv`, reviewer-metrics turn 17 independently reproduced
the arithmetic and termination assessment.
Accepted: independent review found that seed42 also preempted and frozen L125
omitted it -> manager verified 48/48 exact shared metric records through 2400,
605/605 through 30250 for seed456, and no reset for seed123; download and hash
all three checkpoints; clarify L125 and L137 in L138 without editing frozen
history -> integrator template must scan every sibling for resets and report
coverage asymmetry before a panel row, active.
Rejected: optional continuation or a fresh loop13-B panel built from two
favorable point-estimate seeds. A new panel needs a genuinely new scientific
hypothesis pre-registered independently of the observed sign pattern.
Backlog: automate preemption/reset detection and equal-step metric-fingerprint
comparison for every full-run landing and its siblings, with fixtures for
multiple resets, short overlap, final-step ownership, and checkpoint-sidecar
verification limits. Manual review caught the seed42 omission.

Swarm reshape: loop13 monitoring is complete and idle. Reviewer-metrics returns
to event-driven review and is idle. No new persistent role is justified. C10
continues on four Modal workers with no interim verdict. The separate
DecisionBank measurement remains under independent review and is not part of
this model-verdict commit.
