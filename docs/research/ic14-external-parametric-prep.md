# IC-14 (PROPOSED, design only): parametric detector and role IDs for external-task shapes

Written: 2026-12-21T19:50:16Z (timestamp from date -u at write time).
Owner: pod-model. Status: design record only — no interface change made or implied.

## Context and authorization

- Lead ruling 2026-12-21T19:46Z: external-task model prep is OK as reversible
  prep. Conditions: IC entry + reviewer GO on interface changes; no Gate-B
  implication; loop14 hygiene first (satisfied: analysis scripts frozen
  pre-results in c74d1c6 and ae097e4).
- User licensing ruling 2026-12-21T19:47Z: restricted rows (copyleft/NC/
  unknown) are eval-only, no training/publication; training only on
  permissive subsets after per-item review; applies to DecisionBank and
  OD CC BY-SA; Gate-C probe required.
- This document satisfies the "IC entry" precondition for the prep track.
  It authorizes nothing by itself.

## Hazard (verified at code level, read-only)

Anchors verified 2026-12-21 at commit a8eee29 (treatment line,
/home/carlid/dev/m5-lean13a-treat) and main-line src (rig/pod-model worktree):

1. K cap hardcoded in the option-span detector kernel
   (src/model.cu:437-439): `__shared__ int s_start[8]; s_end[8]; s_count[8];`
   and src/model.cu:456: `if (n >= k_max || n >= 8) { ok = 0; continue; }`.
   Any example with more than 8 options fails detection and falls back
   silently while metrics still log. External phase-1-style data may have
   K up to 16 (pod-data adapter facts @78a2f5a).
2. Compiled-in token/role IDs for vocab 162 (src/model.cu:90 comment:
   SEP=3, ':'=117, 'option'=145; decide_id match at src/model.cu:340).
   This is the documented IC-13 hazard: on any vocab regeneration the
   detector can fall back to the DECIDE path while metrics still log
   (fails safe but silently).
3. Not hazards (verified): Config is data-driven — src/model.h:12,18,20
   (vocab_size/k_max/decide_id fields), src/train.cpp:3 reads data/meta.json
   for vocab_size / MAX_SEQ_LEN / K_MAX / special tokens; validate_inputs
   enforces tokens < vocab_size (src/model.cu:1151, main line :1151);
   embedding and head shapes derive from config (src/model.h:32,41).
   pod-data confirmed their p1-ref path uses canonical src with meta.json
   IDs and position-based readout — no hazard on their side.

Pinned current synthetic manifest (per data/meta.json): vocab_size 162,
max_seq_len 256, k_max 8, decide_token 4, sep_token 3; manifest SHA-256
ec010d3f7509241e41c73e39b0d4a68b65047d0f9e3644eb8ee8e65ab5ba0e88 as
pinned in pre-reg 80cd063.

## Proposed prep items (docs + local code only until gates clear)

- Item A — k_max-driven detector bounds: size s_start/s_end/s_count from
  k_max (or fixed K_MAX=16 arrays plus a config check) and replace the
  silent `n >= 8` fallback with a fail-closed loud error when n > k_max.
- Item B — data-driven role/token IDs: read SEP/decide/option marker IDs
  from data meta.json instead of compiled-in constants; add the cheap CPU
  role-consistency check named as IC-13's "next code touch" — fail closed
  on unknown templates, never silently accept.
- Item C — V-parametric embedding: already config-driven; residual risk is
  only the compiled-in IDs (Item B). No separate code change expected;
  verify by shape check.
- Item D — T-shape facts, no code change proposed now: at T=1024 the score
  buffers total ~1.07 GB at B=16/H=4 (fits T4 16 GB), but every-3rd-layer
  full attention costs ~16x FLOPs vs T=256. A step-time probe on
  external-shaped data is a Gate-C probe: required by the user licensing
  ruling and currently UNAPPROVED. No probe run until lead approves.

## Equivalence class and required proof

Any code change under Items A-C must be bit-identical on the pinned
synthetic manifest (vocab 162, max_seq_len 256, k_max 8). Required proof
before any run counts: det-pair bit-identity on current data (same
protocol as the loop13-A/loop14 det gates) plus a detector re-run on any
vocab regeneration (verify_gemA_detection.py pattern; 60k/60k at current
vocab). Quality equality is validated separately from latency on a
self-consistent new-vocab fixture (IC-13 requirement).

## Gates (all must clear before any interface code touch)

1. This IC entry reviewed; number IC-14 provisional pending lead
   confirmation.
2. Reviewer GO on the actual interface diff.
3. Lead approval; no Gate-B implication (freeze/license/Gate-C pending).
4. User licensing ruling compliance for any external data: restricted
   rows eval-only; permissive-subset training only after per-item review.
5. Gate-C probe approval before any external-shaped (T=1024) run.

## Validity, revocation, publication

Valid as a design record from 2026-12-21T19:50:16Z. Revoked if lead rules external prep
out of scope or licensing review fails. Publication state: internal
design doc only; no external claims; no third-party data touched.
