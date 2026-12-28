# R2 deployment proposal — closing the pre-fix-worktree bypass class

- **Seat:** pod-stage2-prep · **Date:** 2026-12-28 · **Status:** PROPOSAL ONLY — no merge, no canonical edit, no submit is made or authorized by this document
- **Residual:** reviewer-stage2 R2 (REVIEW-verdict-fda7717.md) — highest-ranked operational residual
- **Governing rulings:** global init-from hold `eee83c8b…9fbfc` (GLOBAL-INIT-FROM-HOLD-20261228.md); entry denial `97570e15…8c5`; lead direction 2026-12-28 (empty allowlist / deny-all stays)

## Problem (reviewer-executed proof)

The D1–D4 enforcement (guard, allowlist gate, denylists, pin-required loading) exists **only on branch `rig/pod-stage2-prep`** (local + origin). The main repo (`autoresearch/dec20`) has an **unpatched `pool/pool.py`**, and of ~176 worktree dirs only 2 contain the guard. Because runner code travels with the submitted worktree, a submit from any pre-fix worktree (canonical main-repo `pool.py` → that worktree's unpatched `colab_run.py` → unpatched `train.cpp`) **bypasses every guard** — exactly the original D1 proof shape. Until enforcement is deployed canonically or a fixed-worktree discipline is approved, the bypass class persists operationally; the global hold is the current containment.

## Options (all require a separate lead ruling; none is executed here)

| option | mechanism | closes R2? | lead ruling needed |
|---|---|---|---|
| **A — merge + discipline** | Merge `rig/pod-stage2-prep` (b63c7a7+) to `rig/main`; operational rule: submit only from worktrees whose HEAD contains the guard | Yes, once merged AND discipline held | merge approval + discipline approval |
| **B — central pool patch only** | Patch main-repo `pool/pool.py` to run the guard centrally | **No** — runner code still travels with the (possibly pre-fix) worktree | canonical edit approval; insufficient alone |
| **C — approved-worktree list** | Central submit-time check (in main-repo `pool.py`, canonical edit) that the submitting worktree HEAD is on a lead-maintained approved list (HEADs containing the guard) | Yes, if the list is enforced centrally | canonical edit approval + list ownership |
| **D — status quo** | Keep the global hold as the only containment | No (hold contains, does not close) | none — current state |

## Recommendation

**A + C combined**: (1) lead rules the merge of the fixeset to `rig/main`; (2) under the same ruling, main-repo `pool/pool.py` gains a submit-time check that the submitting worktree HEAD is on the approved list (initially: HEADs containing `tools/stage2_init_guard.py` at the merged commit or later). Option B alone is insufficient (runner code travels with the worktree). Until A+C is deployed, the global hold `eee83c8b…9fbfc` remains the containment and no init-from submit is authorized from anywhere.

## Merge-conflict note for option A

`768dbc1` (rig/pod-throughput, review PASS) also modifies `src/train.cpp` from the same base `cef509c` as this branch — a merge of both will need conflict resolution in `train.cpp` (this branch's `load_init_from`/`--init-from-sha256` regions vs their +33 lines; different regions, expected to be combinable). Lead owns the merge and its conflict resolution.

## What this proposal does NOT do

No merge, no canonical edit, no submit, no allowlist edit, no entry GO. Exit from the global hold additionally requires independent closure of the safety residuals (R1 ✓ b63c7a7, R3 ✓ this packet, T10-modal/O1 ✓, T12 ✓) and a fresh lead GO; data/recipe/readout gates (final RuleTaker packs, control-vocab identity, recipe addendum, readout semantics, integrated review) remain independent and unchanged.
