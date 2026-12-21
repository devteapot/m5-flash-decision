# Mapping note: analysis-script local_exit fix (2026-12-21, written 2026-12-21T20:09:20Z)

Timestamp from date -u at write time. Append-only record; no frozen row edited.

## Catch and ruling
- Reviewer catch (~20:07Z): tools/lean13a_final_analysis.py validity used only
  metrics exit_code (log-parsed) and ignored local_exit (worker process exit in
  the done JSON); repro with local_exit=1 still printed SCREEN PASS.
- Lead confirmed first-hand (grep: no local_exit reference; validity used only
  metrics.exit_code/num_steps/commit) and ruled (~20:09Z): fix PRE-RESULTS as a
  TIGHTENING enforcing the pre-reg's own 'exit 0' rule (pre-reg line 59;
  release conditions 19:45:34Z/19:48:35Z): (1) independent local_exit==0 in
  tvalid AND rvalid; (2) append-only commit + mapping note, ae097e4 stays
  citable; (3) NO other changes, gates/pass bar untouched; (4) reviewer
  one-line hash-specific re-confirm. Combo analyzer c74d1c6 checked for the
  same hole (same hygiene; descriptive-only, lower stakes).

## Hash chain (all commits append-only, local rig/pod-model, unpushed)
| script | original frozen | first fix pass | ruling-scoped final (completion-time) |
|---|---|---|---|
| tools/lean13a_final_analysis.py | ae097e4 | 6094fb1 | 124dab2 |
| tools/loop14_final_analysis.py | c74d1c6 | 6094fb1 | 124dab2 |

- ae097e4 and c74d1c6 REMAIN CITABLE (lead ruling: "ae097e4 stays citable") -
  they are the pre-fix frozen scripts; 6094fb1 remains in history (first pass,
  over-broad: also carried docstring/print reference updates, since narrowed).
- 124dab2 is the ruling-scoped final: diff vs ae097e4 / c74d1c6 is ONLY the
  local_exit==0 additions (lean: 2 lines in tvalid/rvalid; combo: 1 line in
  valid). Gates, PASS bar, reference values, output format untouched.
- Completion-time analysis runs 124dab2 (working tree at that commit).

## Freeze preservation
At fix time, verified NO done JSON existed for any of the 9 in-flight jobs
(lean fulls 74c431d9/0759daa5/898d6b89/cda42807/4a3996f0/e3c535ff; combo
8ba7e7de/dbe3826b/dd42b67b) - all still claimed/running. Fix landed strictly
pre-results; a tightening, not a loosening.

## Tests on the final state (fabricated done JSONs in /tmp; pool untouched)
- lean local_exit=1 -> script exit 1, seed INVALID, ANALYSIS INCOMPLETE;
- lean all local_exit=0 -> script exit 0, SCREEN PASS preserved;
- combo local_exit=1 -> script exit 1, INVALID, ANALYSIS INCOMPLETE;
- combo all local_exit=0 -> script exit 0, VALID preserved.

## Count-time rule (unchanged)
38400 steps / exit 0 (local_exit AND metrics exit_code) / pinned commit
(a8eee29 treat, f547fc9 ref; d9c70ed combo).

## Reviewer re-confirm
One-line hash-specific re-confirm of 124dab2 requested from reviewer per
lead ruling item (4).
