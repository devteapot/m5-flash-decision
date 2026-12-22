# od-readout O/V package notes (wave 2026-12-22)

Seat `od-readout`, branch `rig/od-readout`. Prefix lock honored: K=capacity,
O=readout, V=vocab (C belongs to od-model). All artifacts aggregate-only;
no raw OD/external rows, IDs, prose, token strings, vocab/count artifacts,
predictions, or checkpoints are committed. Raw inputs stay in ignored
storage (`wt/od-readout/data/`, mode-checked).

## Commits

- `bd4619e` — aggregate-only probe `evals/od-measure/od_readout_probe.py`
  (+ 15 synthetic tests). Subcommands: `oov`, `pool`, `params`, `cover`.
- `faadc82` — O1 arm: `--a1-pool` runtime readout mode (see below).
- this file — package notes.

## Probe evidence (code `bd4619e`, artifacts in `/home/carlid/dev/m5-rig/logs/`)

- `od-readout-probe-oov.json` — OD occurrence-OOV at pinned training vocab
  V=16384 (sha `7622e1e3…`): full 2352 = 24.89% (choice 26.17%, noul 23.29%,
  score 23.14%); feasible 2311 = 21.14%. Unique-token OOV 79.5%. External
  test occurrence-OOV is 6.14% — OD domain shift is a primary hypothesis.
  Feasible-filter replication cross-checked PASS against
  `realnl-od-eval-prep-full.json` (41 excluded = 39 over-T + 2 role-guard).
- `od-readout-probe-pool.json` — A1 option-readout preconditions: K<=7 on
  all rows (K>8: 0, K>16: 0); 4010/8683 option lines have 3+ token id parts
  (canonical header grammar cannot parse them); 1081/8683 spans (12.4%)
  have zero numeric-mask tokens — score 36.4%, and 202/588 score rows have
  ALL spans zero-numeric; 1440 multi-colon lines. pool_ok=0 on 100% of
  observed OD/real-NL batches (expected DECIDE fallback, not a bug).
- `od-readout-probe-params.json` — exact `compute_layout` replica asserted
  against pinned baseline 3,017,856 (PASS). Token embeddings are 69.49% of
  params; non-embedding compute params only 920,704. Candidate capacity
  configs (local aliases; future labels K*): d256/H8/ff1024 = 7,837,952
  (2.60x), L8 = 3,920,768 (1.30x), d256+L8 = 11,436,032 (3.79x),
  ff2048 = 4,129,280 (1.37x). All init-valid.
- `od-readout-probe-cover.json` — vocab coverability curve (code `bd4619e`,
  ranked vocab from producer re-run below). Cross-check PASS: truncating the
  ranked vocab at 16,384 reproduces the pinned training vocab exactly.

## V arm verdict (cover curve)

Producer re-run at `--vocab-target 65536` (reviewed path,
`evals/od-measure/realnl_training_producer.py`, code `bd4619e`):
`wt/od-readout/data/probe-v65536/` (ignored), manifest
`logs/od-readout-producer-v65536-manifest.json`. Provenance: vocab derived
from EXTERNAL train counts only (val/test/OD never consumed for vocab);
the pinned OD jsonl is used only for the standard disjointness audit and
aggregate measurement — identical to the pilot producer path. Determinism
proof: `canonical_rows_sha256` matches the pilot manifest exactly
(same 25,100 members, salt 21). Status ISSUES = the writer's self-flag,
same as pilot.

Result: the external corpus has only **37,880** unique tokens, so vocab
exhausts there. OD occurrence-OOV vs vocab target (feasible 2311 view):
16,384 → 21.14%, 24,576 → 19.73%, 32,768 → 18.82%, 37,880 (max) → 18.45%.
Full-2352 view: 24.89% → 22.24%. **Verdict: the external-corpus-only
vocab-target race is low-EV (~2.7pp max)**; the remaining ~18.5% is
OD-specific text absent from the external corpus. Higher-EV V hypothesis
is an OOV fallback mechanism (e.g. subword/byte decomposition for OOV),
which is a tokenizer-contract change — needs design + lead ruling before
build. No V GPU arm proposed yet.

## O1 arm (commit `faadc82`) — design

`--a1-pool` runtime flag (ModelConfig::a1_pool, default 0 = bit-identical
incumbent; NOT checkpoint-bound — checkpoint identity binds role+vocab+
num_params; train/eval must use the same flag value, recorded in arm
manifests). When enabled, `option_pool_kernel` scans SEP-delimited
option-line spans after the second SEP, position-indexed (span j → option
j), pooling EVERY span token (no numeric-mask gate — measured precondition:
36% of score spans are zero-numeric). `option_pool_backward_dh_kernel`
scatters to every span token to match. Fail-closed: missing first/second
SEP, missing final [DECIDE], empty spans, K mismatch, over-capacity spans,
or trailing tokens before [DECIDE] all keep the incumbent pool_ok=0
[DECIDE] fallback. `decide_id` passed as a plain kernel arg
(OptionRoleView carries no decide_id; mirrors head_forward_kernel).
Forwarded via train.cpp, infer.cpp, modal_run.py (train+infer),
colab_run.py (train).

Why position indexing: 46% of A1 option lines have multi-token id parts,
so the canonical `option <n> :` header grammar cannot parse A1 rows; the
A1 contract guarantees option order = label order, so span position is the
exact index.

Validation (all green at `faadc82`): hermetic CPU ports
(`a1_pool_detect`/`a1_pooled_values`/`a1_backward_scatter`) with 20+
checks in `tools/gem4_readout_cpu_test.cpp` — well-formed activation,
position indexing, all-token pooling means, backward scatter divisors,
every fail-closed case, mode isolation vs canonical grammar, and
canonical-mode-stays-0 on A1 layout (documents the measured baseline);
wiring invariants in `tools/test_gem4_readout.py` (7 groups OK incl.
clang host-syntax pass over model.cu); full regression sweep green
(od-adapter 7 suites, od-measure 5 suites, tools 6 suites, phase1).

## Proposed short O probe (reserved Modal slot, pending lead GO)

Worktree `wt/od-readout-run` (detached at the arm commit, data/ = the 17
pilot binaries, all SHA-verified against `realnl-training-v2-manifest.json`):

```
python3 /home/carlid/dev/m5-flash-decision/pool/pool.py submit \
  --worktree /home/carlid/dev/m5-rig/wt/od-readout-run \
  --desc "od-readout: O1 short probe --a1-pool 600st b1 T1024 s42 Modal" \
  --provider modal --gpu T4 --time-budget 1800 \
  --extra "--batch-size 1 --seq-len 1024 --strict-seq-len --max-steps 600 \
           --seed 42 --a1-pool --keep"
```

Success criteria (feasibility probe, NO quality claim): build OK;
`model: ... a1_pool=1` in log; `train_pool_ok=P/B` with P>0 on the
external A1 train batches (activation proof); eval_pool_ok>0; loss
decreases over the 600 steps (mu/tau receive gradient — in the baseline
they are untrained because pool_ok=0 everywhere); VRAM within T4.
Follow-up full O arm (38400 steps, same shape as pilot 9b98aa8b) and OD
eval (full 2352 + common 2311 via the be0243ef method) only after lead GO.

## K arm (deferred per lead priority O→V→K)

Capacity candidates measured (params artifact above). Plan when reached:
K1 = d256/H8/ff1024 single-change vs pilot shape (b1, 38400 steps, lr 3e-4,
seed 42, existing binaries — CLI-only), smoke first for VRAM (baseline
peak 4313.8MB at d128; d256 roughly doubles activations). Eval worktree
`wt/od-readout-eval` prepared (odreal binaries SHA-verified against
`realnl-od-eval-prep-full.json`; vocab unchanged for K arms so binaries
are reusable byte-identical).

## Constraints honored

- Never trained on OD rows; OD used eval-only for aggregate measurement.
- No raw rows/IDs/prose/token strings/vocab-count artifacts/predictions/
  checkpoints committed; tracked changes are code/tests/notes only.
- No GPU submit without lead GO (f618b207 withdrawn to hold/paused
  acknowledged; not resubmitted).
- Pinned score.py untouched; eval method copies the be0243ef pattern into
  own worktrees only (lead eval worktrees not mutated).
