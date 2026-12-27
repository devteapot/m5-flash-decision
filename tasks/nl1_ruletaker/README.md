# NL1 Stage-0 package B — RuleTaker (+ retail secondary)

Seat pod-nl-data-rule · CPU-only · evidence root `/home/carlid/dev/m5-rig/private/pod-nl-data-rule-v1/`
Final report: `REPORT.md` there, SHA256 `9023f17cb0008ce0fa89afeacace32838c1bc6629caf0048e29d2f805b3e948a`.

## Status (lead disposition 2026-12-27T06:16:09Z)

- **CWA K=2 pack ACCEPTED for integrated review** (this branch + evidence root).
- **derived-owa-v1 NOT approved** pending semantics review + lead GO — `owa-*.jsonl` files carry `PACK-STATUS.txt` do-not-use markers; files preserved unmodified for review.
- Quarantine stands: 49 rulebases / 244 rows excluded (46 non-stratified oscillations + 3 CWA-label mismatches); OD screen quarantine 0. Scope: depth-0 + depth-1 only.
- Retail (tasks/nl1_retail/): feasibility report only; no OD screen, no conversion, no training use.

## Contents

| file | role |
|---|---|
| `PREREG.md` | frozen pre-registration (scope, templates, screen rules, prover gates, splits) + Addendum A definitions; locked before any OD screening |
| `common.py` | rig tokenizer/norm, secure 0600 writes, official lisp-representation parser |
| `prover.py` | independent signed-Datalog + NAF prover (retracting T_P fixpoint, oscillation/inconsistency detection); gates P1 (CWA reproduction) and P2 (OWA derivation) |
| `run_prover.py` | per-file aggregate prover runner |
| `screen_od.py` | fail-closed OD screener: exact/group/option-set/shingle channels, exact prefix-filter near-dup candidate generation + exact verification, transitive/oversized component quarantine, 5 positive controls with acceptance gates (exit 2 on failure) |
| `convert.py` | deterministic CWA K=2 / OWA K=3 conversion with inline prover gates, rulebase-ID 80/10/10 splits (seed `nl1-rt-split-v1`), canonical serialization, aggregate manifests |
| `validate_pack.py` | full-pack validation against `evals/od-adapter/format.py` (aggregate output only) |
| `test_nl1_ruletaker.py` | 21 unit tests (parser, prover semantics, conversion mapping, split determinism, byte identity) — all pass |

## Reproduce (CPU only)

```bash
cd tasks/nl1_ruletaker
python3 test_nl1_ruletaker.py                     # 21/21 pass
python3 screen_od.py --scope full \
  --quarantine-out $D/quarantined-rulebases.txt --out $D/screen-full.json
python3 convert.py --screen-report $D/screen-full.json \
  --quarantine $D/quarantined-rulebases.txt --out $D/pack-a   # run twice -> byte-identical
python3 validate_pack.py $D/pack-a
```

`$D` = `/home/carlid/dev/m5-external-data/nl1-ruletaker-20261227/` (0700/0600, outside git).
Inputs pinned in PREREG §1: repo commit `abaacec9…`, zip SHA256 `080c8bca…deb0c`,
OD cache SHA256 `78614972…cda6` (score.py `478d14ae…4377`).

## Key measured results

- OD screen: 0/200,008 rows flagged (all channels); controls 5/5 pass; 43,224 components, largest 10.
- Prover: 199,777/199,780 official CWA labels reproduced (99.9985%); 49 rulebases quarantined (0.12%).
- Packs: 199,764 rows/arm; double-build byte-identical; OWA derivation 199,764/0 strategy-agreement.
- Pack file SHA256s: see evidence `g4-pack/PACK.md` and `manifest.json` in each pack dir.

## Pending (not started, per lead)

- Final binary packs: rebuild via `evals/od-adapter/format.py build_split` only AFTER the final
  vocab/reference mask exists, then re-screen or hash-link to screened items (item ids are
  deterministic `rt-<official question id>`; screener used the identical A1 field construction).
- OWA semantics review + lead GO required before any use of `owa-*.jsonl`.
- Any variant beyond depth-0/1 requires its own screen + conversion run.
