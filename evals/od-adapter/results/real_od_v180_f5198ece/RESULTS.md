# Real-OD V180/T256 local-eval baseline — job f5198ece (2026-12-22)

AGGREGATE METRICS ONLY. No row-level predictions, probabilities, raw OD rows,
or converted data are committed; those artifacts live only in local ignored
paths (/tmp/od-real-score/f5198ece/ and the worktree's ignored
`evals/phase0/.cache/od-real/`).

## Method (exact, reproducible)
- Job: pool job `f5198ece` (sole odreal baseline; pod-perf submit 13:17:21Z,
  priority -1, first after main V162). Done record: exit 0, elapsed 30.6 s,
  worker modal-3 (note: done record lists provider modal although the queue
  entry said colab — routing observed, flagged to lead), commit `fb78fd0`
  recorded at claim (worktree pinned detached @fb78fd0).
- Runner: `colab_run.py --infer` @ `fb78fd0` (reviewer-2 NO-CODE-BLOCKER
  review; pod-perf re-review PASS). Extra: `--infer --num-examples 0
  --split odreal --seq-len 256`.
- Checkpoint: `66225d1c603b122c34b2d44f28030e1508ab135fccf4bd16d9721fbb8f26b588`
  (4,296,284 B, M5CKPT1, num_params 1,074,048, role image c37cc58c… — matches
  data/meta.json and the infer log line).
- Data: odreal split, 1303 rows passing the V180/T=256/K<=8 contract out of
  2352 pinned rows (rejects: 1047 seq>256, 2 pre-SEP guard). Vocab sha256
  `50ac3558ab206b32ce888828980cfb2cf04277d6d7212fe4c011b28a507677dc`
  (byte-identical to the synthetic V180 training vocab). Census token OOV vs
  V180: 73.48% (121406/165223).
- Infer output (pool log): `infer_nll: 1.277372`, `infer_acc: 0.561013`,
  `role_image_sha256: c37cc58c197f…` (1303 examples).
- Scoring: unmodified pinned `score.py` @ phase0 cache pin
  `ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe`, via
  `parse_infer.py` -> `adapter.py` -> `score.py` (adapter mappings preserved:
  noul position0->"yes"/position1->"no", choice positions->labels, score
  positions->stringified indices).
  - PRIMARY: `--data <pinned opendecisions.jsonl>` (all 2352 rows; the 1049
    rows without predictions count wrong per scorer convention).
  - SUBSET diagnostic: `--data <real_items.jsonl>` (the 1303 predicted rows).

## Aggregate results
See `score_full_real.json` (primary) and `score_subset_real.json` (subset).

Primary (full 2352-row file, 1303 predicted):
- capability 31.255, intelligence 0.0, calibration 62.510
- accuracy_per_type: choice 13.50, noul 36.52, score 9.52
- calibration_per_type: choice 44.83, noul 83.32, score 59.38
- calibration_items_tvd 0.588 (129 calibration items)

Subset (1303 predicted rows only):
- capability 32.267, intelligence 2.023, calibration 62.510
- accuracy_per_type: choice 28.80, noul 49.88, score 17.39
- calibration_per_type: choice 44.83, noul 83.32, score 59.38
- calibration_items_tvd 0.351 (82 calibration items)

## Remaining gaps for a future licensed real-OD eval
1. Coverage: 1049/2352 pinned rows (44.6%) are outside the V180/T256 contract
   (1047 over-length, 2 pre-SEP guard) — full-file intelligence/competence
   metrics are dominated by the unpredicted-row convention (intelligence 0.0,
   competence 0.0). Needs T=1024 (P1 truncation policy) + verbatim-prose
   handling to cover all rows.
2. Token OOV 73.48% vs the closed V180 vocab — the dominant quality limiter.
   Needs the expanded eval vocab (cache-only generation per pod-data 4dfd288
   contract) AND a compatible expanded-vocab checkpoint (pod-model lane;
   decode_checkpoint fingerprint parity required).
3. Checkpoint: current ckpt is synthetic-V180-trained (2000 steps); real-OD
   quality is bounded by that. No OD-row training is permitted under any
   license; any real-NL training needs the separate explicit GO + Gate-B/C +
   external-disjointness gates (currently unmeasured/blocking).
4. Runner hardening (local fail-closed preflight + vocab-derived role parity)
   shipped on rig/od-eval as cfd586e -> 6cf780a -> 525db48; exact-SHA review
   pending before operational use.
