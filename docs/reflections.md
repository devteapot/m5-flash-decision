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
