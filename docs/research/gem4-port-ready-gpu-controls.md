# Gem4 port — ready GPU controls (NO SUBMIT until lead high-EV GO)

Branch `rig/gem4-port` (semantic port of c52457e + 15884bf onto rig/main
49c7ed2). All CPU/host controls are green (evidence in the branch commit
message). The existing 15884bf P1/P2 lane results do NOT prove this rebased
HEAD — any quality claim requires the fresh same-provider runs below.

## 1. V162 legacy 60000-step control (same-provider pair, seed 42, modal T4)

Arm A = incumbent baseline (rig/main 49c7ed2), Arm B = ported HEAD, same V162
data (50k train / 5k val / 5k cal), same seed, same provider.

Arm A worktree prep (once, no submit):

```bash
git -C /home/carlid/dev/m5-flash-decision worktree add \
  /home/carlid/dev/m5-rig/wt/gem4-port-base \
  49c7ed2c428b18b745d6fff9a00ca91dbefcb820
ln -s /home/carlid/dev/m5-flash-decision/data \
  /home/carlid/dev/m5-rig/wt/gem4-port-base/data
```

```bash
# Arm B — ported HEAD (this worktree; data -> V162)
python3 /home/carlid/dev/m5-flash-decision/pool/pool.py submit \
  --worktree /home/carlid/dev/m5-rig/wt/gem4-port \
  --desc "gem4-port: V162 60000st seed42 PORTED <branch-sha>" \
  --provider modal --gpu T4 --time-budget 18000 \
  --extra "--max-steps 60000 --seed 42 --no-volume-save"

# Arm A — main baseline 49c7ed2
python3 /home/carlid/dev/m5-flash-decision/pool/pool.py submit \
  --worktree /home/carlid/dev/m5-rig/wt/gem4-port-base \
  --desc "gem4-port: V162 60000st seed42 MAIN 49c7ed2" \
  --provider modal --gpu T4 --time-budget 18000 \
  --extra "--max-steps 60000 --seed 42 --no-volume-save"
```

Determinism evidence on the ported arm: fire Arm B twice — all done-JSON val
metrics must be bit-identical (A/D grads use the fixed-order single-writer
two-stage reduction; CPU math evidence: tools/verify_ssm_sim.py [4]/[4b]).

## 2. Same-provider quality controls (mirror the 15884bf P1/P2 lanes)

P1 (V180 phase1, 12k train) and P2 (V180 phase2, 24k train), 38400 steps,
seed 42, modal T4, time-budget 10800, arms A=@49c7ed2 vs B=@ported-sha, data
byte-verified per arm worktree. Staged per lead directive (sources never
edited; P2 arm A live): this worktree carries byte-identical copies
`data-p1/` (meta 37250fefccbb8b6f, from wt/lead-gem4-build-b572021/data) and
`data-p2/` (meta bfeb6a97f8e87af0, from wt/lead-gem4-readout-p2/data); both
re-validated with the shipping C++ span validator (0 bad / 16,000 and 32,000
examples, role sha c37cc58c197f). At submit time point the arm worktree's
`data` link at the matching copy (e.g. `ln -sfn data-p1 data` for a P1 arm):

```bash
python3 /home/carlid/dev/m5-flash-decision/pool/pool.py submit \
  --worktree <arm-worktree-with-P1-data> \
  --desc "gem4-port: P1 38400st seed42 <MAIN|PORTED> <sha>" \
  --provider modal --gpu T4 --time-budget 10800 \
  --extra "--max-steps 38400 --seed 42 --no-volume-save"
# identical command with the P2 data worktree for the P2 arm pair
```

Quality comparison is descriptive only until reviewer ruling; no merge from
this branch.
