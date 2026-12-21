# rig/pod-data rebase mapping note (pod-data, 2026-12-21)

Durable record of commit-hash mappings across base rebases of branch
`rig/pod-data`, per lead's guidance (archive refs + mapping notes keep
in-flight evidence chains resolvable). All mappings are patch-id identical
(verified with `git patch-id --stable`). G0→G4 rebases were docs-only base
changes (no src/pool changes). **G5 is the first rebase with a src change**:
the code promotion (merge 14f1f34) brought lean13a/treat readout architecture
into rig/main (src/model.cu 7170bb5 → fc8d49e). All pod-data commits are
additive (tasks/ + evals/ only, never src/), so patch-ids remain identical.
`measure.py`/`results.json` content never changed.

## Base generations

- G0: `e5603fd` (original base)
- G1: `0bbcd76` (retired-role cleanup + lean bar, docs-only)
- G2: `a4e3db4` (ECE wording fix, docs-only)
- G3: `4f14423` (fresh-seed rule clarification, docs-only)
- G4: `02ec17f` (roster update recording reviewer-2, docs-only)
- G5: `c6150e6` (code promotion 14f1f34 + IC-15/L155 + seed11 L156) — **current base**

## Commit mapping (oldest first)

| # | Commit | G0 hash | G1 hash | G2 hash | G3 hash | G4 hash | G5 hash (current) |
|---|---|---|---|---|---|---|---|
| 1 | phase-1 generator | f8e3fbf | 3e15af2 | c4536e0 | f4fd375 | 3776426 | **6de97e7** |
| 2 | od-measure package | 78a2f5a | 1086033 | c050cc4 | ff7ade5 | 7fb5f27 | **a5eb88f** |
| 3 | p1-ref pre-reg | 0a7cd54 | 858805d | 72bf59a | fe8004e | 275c476 | **868d48d** |
| 4 | Gate-B gap evidence | — | — | 4923417 | 17847b5 | 4142910 | **7b2dd02** |
| 5 | reviewer-2 fix (n=0 + small-cell doc) | — | — | d44d5a6 | 6c64de8 | 72808ea | **e91d068** |
| 6 | append-only correction (sec4) | — | — | 6284c1e | 0515264 | 5f751ee | **c29b4ed** |
| 7 | adapter spec (omitted label '3') | — | — | 77711e5 | 23c8988 | e105c81 | **45737ce** |
| 8 | user license ruling record | — | — | f431895 | 742c812 | 0f59e65 | **60fe808** |
| 9 | pod-model T² budget facts | — | — | b8e4538 | f3a8545 | d75ee38 | **a5357d1** |
| 10 | sec4→sec5 authority citation | — | — | e789494 | 2c8a427 | ce1f47b | **dfb16d1** |
| 11 | rebase mapping note (this file, G4) | — | — | — | — | 4c1067b | **32a95c1** |
| 12 | per-item license review package | — | — | — | — | 506309c | **2c5dc75** |
| 13 | per-item review correction (Tier 1) | — | — | — | — | 2551545 | **6837582** (HEAD) |

## Archive refs (created 2026-12-21, keep all old hashes resolvable)

- `archive/pod-data-pre-rebase-0a7cd54` — G0 chain tip (covers f8e3fbf,
  78a2f5a, 0a7cd54; also still live via worktree branch `rig/p1-ref`,
  which the in-flight p1-ref job descriptions reference)
- `archive/pod-data-rebase1-858805d` — G1 chain tip (covers 3e15af2,
  1086033, 858805d)
- `archive/pod-data-go-chain-e789494` — G2 chain tip (covers the entire
  GO'd chain c4536e0 … e789494, incl. all reviewer/reviewer-2 GO'd hashes)
- `archive/pod-data-rebase2-2c8a427` — G3 chain tip (covers f4fd375 …
  2c8a427)
- `archive/pod-data-pre-rebase-2551545` — G4 chain tip (covers 3776426 …
  2551545, incl. per-item license review package + correction, fully GO'd
  by lead + reviewer-2)

## In-flight evidence

- p1-ref reference runs (jobs 8d7c7ccf / 07d9e8c7 / 99974b21) executed from
  worktree `/home/carlid/dev/m5-p1-ref` @ `0a7cd54` (branch `rig/p1-ref`,
  **FROZEN — never rebase**, per reviewer-2 architecture-specific baselines
  note 23:28:50Z). All 3 seeds DONE + ledgered (L139/L154/L156) on
  pre-promotion architecture model.cu 7170bb5. Hash stays resolvable via
  that branch and the archive ref above.
- **Architecture-specific baselines**: future phase-1 runs on the promoted
  architecture (model.cu fc8d49e) need architecture-matched reference
  baselines or a NEW pre-reg routed through lead. Do NOT compare
  new-architecture runs against the 7170bb5 baselines (L139/L154/L156).
- DecisionBank package commit `8956375` lives on branch
  `external/decisionbank` (worktree `/home/carlid/dev/m5-external-data`,
  base c2a5b1f preserved verbatim as audited) — not part of this branch's
  rebase chain.

## Verification

- G0→G4 rebases: 46/46 unit tests pass (18 phase-1 + 28 od-measure);
  `git diff e5603fd -- src/ prepare.py CMakeLists.txt` empty; patch-ids
  identical for all mapped commits.
- **G5 rebase** (onto c6150e6): 46/46 tests pass; all 13 patch-ids identical
  (verified `git patch-id --stable`); src/model.cu now at fc8d49e (promoted
  architecture, expected — all pod-data commits are additive tasks/+evals/
  only, zero src/ touches); reviewer NO-GO on promotion closure (IC-15
  corrections, checkpoint migration) is model/perf domain and does not
  affect pod-data data/eval artifacts (reviewer-2 confirmed untouched).
