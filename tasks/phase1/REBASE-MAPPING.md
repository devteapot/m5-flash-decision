# rig/pod-data rebase mapping note (pod-data, 2026-12-21/22)

Durable record of commit-hash mappings across base rebases of branch
`rig/pod-data`. All mappings patch-id identical (verified `git patch-id
--stable`). All pod-data commits are additive (tasks/ + evals/ only, never
src/), so patch-ids survive src-changing rebases. `measure.py`/`results.json`
content never changed. Per updated AGENTS.md (00:26Z): ceremony cut — this
file is updated at merge boundaries only, not per base tip.

## Base generations

- G0: `e5603fd` (original base)
- G1: `0bbcd76` (retired-role cleanup, docs-only)
- G2: `a4e3db4` (ECE wording fix, docs-only)
- G3: `4f14423` (fresh-seed rule, docs-only)
- G4: `02ec17f` (roster update, docs-only)
- G5: `c6150e6` (code promotion 14f1f34 — src/model.cu 7170bb5→fc8d49e)
- G6: `4de8fea` (promotion REVERTED e180fc4 — src/model.cu back to 7170bb5,
  panel-matched arch) — **current base**

## Current (G6) commit hashes

| # | Commit | G6 hash |
|---|---|---|
| 1 | phase-1 generator | `91a4bbd` |
| 2 | od-measure package | `b7562c4` |
| 3 | p1-ref pre-reg | `4711d89` |
| 4 | Gate-B gap evidence | `ee71969` |
| 5 | reviewer-2 fix (n=0 + small-cell) | `0e2882a` |
| 6 | append-only correction (sec4) | `ccc3ce1` |
| 7 | adapter spec (omitted label '3') | `36409bf` |
| 8 | user license ruling record | `8db09ea` |
| 9 | pod-model T² budget facts | `e3a66c6` |
| 10 | sec4→sec5 authority citation | `386546c` |
| 11 | rebase mapping note | `cb3f411` |
| 12 | per-item license review package | `7a24f37` |
| 13 | per-item review correction (Tier 1) | `6111807` |
| 14 | mapping update (this file) | `dc85304` (HEAD) |

## Historical mappings (G0→G5)

Full G0–G5 hash tables preserved in archive ref commits. Key GO'd chains:

- **G4 chain** (fully GO'd by lead + reviewer-2): generator `3776426`,
  od-measure `7fb5f27`, pre-reg `275c476`, gap evidence `4142910`,
  fix `72808ea`, correction `5f751ee`, adapter `e105c81`, ruling `0f59e65`,
  T² `d75ee38`, authority `ce1f47b`, mapping `4c1067b`, per-item `506309c`,
  correction `2551545`.
- **G5 chain** (GO'd by reviewer-2 @23:32:37Z): generator `6de97e7`,
  od-measure `a5eb88f`, pre-reg `868d48d`, gap `7b2dd02`, fix `e91d068`,
  correction `c29b4ed`, adapter `45737ce`, ruling `60fe808`, T² `a5357d1`,
  authority `dfb16d1`, mapping `32a95c1`, per-item `2c5dc75`,
  correction `6837582`, mapping-update `6a36a77`.
- **G0–G3 chains**: see archive refs below; all patch-id identical.

## Archive refs (keep all old hashes resolvable)

- `archive/pod-data-pre-rebase-0a7cd54` — G0 tip
- `archive/pod-data-rebase1-858805d` — G1 tip
- `archive/pod-data-go-chain-e789494` — G2 tip (entire GO'd chain)
- `archive/pod-data-rebase2-2c8a427` — G3 tip
- `archive/pod-data-pre-rebase-2551545` — G4 tip (per-item review GO'd)
- `archive/pod-data-pre-rebase-6a36a77` — G5 tip (promotion-era, GO'd)

## In-flight evidence

- **p1-ref panel** (jobs 07d9e8c7 / 99974b21 / 8d7c7ccf): all 3 seeds DONE
  + ledgered (L139/L154/L156), executed from `/home/carlid/dev/m5-p1-ref` @
  `0a7cd54` (branch `rig/p1-ref`, **FROZEN — never rebase**). Panel arch =
  model.cu 7170bb5. **G6 revert restores main to 7170bb5** — panel baselines
  are architecture-matched to current main again (lead 00:29Z: "future
  phase-1 pre-regs can use panel baselines again").
- **DecisionBank** package `8956375` on `external/decisionbank`
  (`/home/carlid/dev/m5-external-data`, base c2a5b1f) — not in this chain.

## Verification

- G6 rebase (onto 4de8fea): 46/46 tests pass (18 phase-1 + 28 od-measure);
  all 14 patch-ids identical; src/model.cu at 7170bb5 (reverted, panel-matched);
  tasks/+evals/ content byte-identical to G5.
