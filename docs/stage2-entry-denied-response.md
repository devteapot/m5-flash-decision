# Stage-2 entry-denial response (D1–D4 fixeset)

Seat `pod-stage2-prep`, branch `rig/pod-stage2-prep`. Response to lead ruling
`private/pod-stage2-prep-evidence/lead-entry-denied-20261228.md` (SHA256
`97570e15353bb7ff2fd0902659fbd515e6a2cad41584c01f93b4bf89788ee8c5`), which
denied the Stage-2 entry GO after independent review (verdict SHA256
`de5d4269db3f431ab5d24dc450a6baf67c2b50083739a6d1122971ba9c478829`).

No `--init-from` submit has been made and none is authorized. This changeset
only adds enforcement so that a future lead GO can be executed safely; under
the current denial every `--init-from` submit is rejected fail-closed.

## Blocker → fix map

| Blocker | Fix | Where |
|---|---|---|
| D1 critical: no exact-SHA allowlist/payload verification on the real pool/runner/remote `--init-from` path | Fail-closed guard at every submit entry point + remote SHA verification before any step + in-binary verification | `tools/stage2_init_guard.py`, `stage2-init-allowlist.json`, `pool/pool.py`, `colab_run.py`, `modal_run.py`, `tools/nl1_fullcorpus_stage_run.py`, `src/train.cpp` |
| D2 high: G4 self-asserted/forgeable | Derivation-bound G4: strip pins bound in code, strip re-derived from the verified source at gate time, tooling commit bound in the manifest | `tools/stage2_lineage.py` (`STRIPPED_INIT`, `tooling_commit()`, `rederive_strip()`, `gate_stripped(..., rederive=True)`) |
| D3 medium: no runnable decision-mode entry template; no init delivery + remote verification | `build_decision_extra()` emits the decision-path argv; submit wrappers ship the init file as `init.bin` and verify its SHA256 remotely before invoking training | `tools/stage2_lineage.py`, `colab_run.py`, `modal_run.py` |
| D4 low: manifest `head` binds the base, not the prep commit | `transfer_manifest` now records `tooling_commit()` (the commit containing the tooling) alongside the base | `tools/stage2_lineage.py` |

## D1 design (fail-closed, default-off)

`tools/stage2_init_guard.py` is the single enforcement point, wired into
`pool/pool.py submit`, `colab_run.py` (`validate_args` + tarball shipping +
runner template), `modal_run.py` (same pattern), and
`tools/nl1_fullcorpus_stage_run.py` (stage delegate, which runs before
`validate_args`). Policy:

- No `--init-from` in the submit argv → allowed, byte-identical default path.
- `--init-from` present → ALL required, any failure rejects before anything
  is queued or uploaded:
  1. `--init-from-sha256 <64-hex>` in the same argv (nested `--train-args`/
     `--extra` values are descended into; duplicate flags rejected);
  2. `<worktree>/stage2-init-allowlist.json` parses with schema
     `stage2-init-allowlist-v1`;
  3. an entry whose absolute `path` equals the `--init-from` path (path AND
     sha both pinned);
  4. the local file exists, is a regular non-symlink file, mode `0600`;
  5. the file's current SHA256 equals the entry pin AND the argv flag.

Allowlist semantics: entries are added **only by lead-GO commits** (the file
is git-tracked; the submit-time clean-tree identity guard makes tampering
visible). The shipped allowlist has **zero entries** under the current
denial, so every `--init-from` submit is rejected. The verified Stage-1
source pins and the quarantined/forensic SHAs are recorded in the file's
`note` field for future lead-GO entries; quarantined
`78122bcd…299a` and all `reviewer-stage2-evidence/attack/` forensic
artifacts are never candidates.

Remote side (authenticated delivery + remote verification before any step):

- `rewrite_init_args_for_remote()` rewrites `--init-from <local>` to the
  shipped tarball name `init.bin` and ensures `--init-from-sha256` is present
  in the remote command.
- `colab_run.py` ships the init file in the tarball; the `RUNNER_TEMPLATE`
  verifies the delivered file's SHA256 against `__INIT_EXPECT_SHA__` before
  invoking the training command and prints `INIT_FROM_REMOTE_*` markers.
  `modal_run.py` does the same with `__INIT_EXPECT_SHA__`/`__INIT_FILE__`
  placeholders.
- `src/train.cpp` adds `--init-from-sha256`: `load_init_from` verifies the
  file bytes against the pin **before** `model->load` and before any training
  step, printing `init_from_sha256_expected/actual` and
  `init_from_sha256_verified: 1` on success; mismatch exits 1 with
  `init-from sha256 mismatch` on stderr. Without the flag (direct non-submit
  invocations) it prints `INIT_FROM_SHA256_UNVERIFIED=1` for log audits; a
  dangling `--init-from-sha256` without `--init-from` fails closed.

## D2 design (derivation-bound G4)

`gate_stripped(path, manifest, rederive=True)` now requires: the arm's strip
pin bound in code (`STRIPPED_INIT`), the manifest's source SHA to equal the
verified Stage-1 source pin, and a **re-derived** strip — the strip harness
is rebuilt from the committed tooling source (`tooling_commit()` keyed) and
re-run on the verified source; the derived SHA must equal both the pin and
the candidate file's SHA. A forged manifest can no longer pass G4 because the
derivation is re-executed, not trusted. `transfer_manifest` additionally
records `tooling_commit` (D4).

## D3 design (decision-mode template)

`build_decision_extra(arm, data_dir, checkpoint_out, seed, max_steps, lr,
init_from, manifest, a1_pool)` emits the ruled decision-path shape:
`--data <assembled decision pack dir>` (fail-closed precondition: the dir
must contain decision-format `meta.json` + `vocab.json`), with `--init-from`
delivered via the submit-path wrappers and `--init-from-sha256` appended from
the gate result. `seed`/`max_steps`/`lr` remain explicit lead-addendum
values, never defaulted.

## Test evidence

All tests run on the real code paths (real `pool.submit`, real
`colab_run.validate_args`, real `RUNNER_TEMPLATE` exec, real modal render,
real `src/train.cpp` main via the FakeModel CPU harness). Synthetic fixtures
only; no OD rows; no real checkpoints; CPU only.

- `tools/test_stage2_entry_guard.py` — 29/29: real-path attacks through
  pool/runner/remote (quarantined init, forged allowlist, missing flag,
  symlink, wrong mode, content mutation, nested-argv smuggling, modal render,
  stage delegate).
- `tools/test_stage2_init_sha.py` — 7/7: binary-level `--init-from-sha256`
  proof on the real train.cpp main (good pin verifies + load at step0 before
  first step; wrong pin fails closed before any load/step; uppercase pin
  accepted; missing flag → `INIT_FROM_SHA256_UNVERIFIED=1`; dangling pin
  fails closed; missing file fails closed; 1-byte mutation rejected).
- `tools/test_stage2_prep.py` — 31/31: incl. derivation-bound G4 verified
  functional (harness rebuilt from committed source, re-derived strip
  matches) and `test_g4_forgery_rejected` (reviewer's forged chain now
  fails).
- Regressions: `evals/od-repr/test_nl1_fresh_load.py` 13/13,
  `tools/test_lm_bridge.py` OK, `evals/od-repr/test_arm1_initfrom.py` 4/4;
  train.cpp host compile clean under
  `g++ -std=c++17 -O1 -Wall -Wextra -Werror`.

Raw logs: `private/pod-stage2-prep-evidence/d1-d4-fixeset/`.

## Scope statement

This changeset adds enforcement only. It does not submit anything, does not
train, does not touch job `6c606d1d`, does not modify `score.py` or OD data,
and does not merge to `rig/main`. The stripped init artifacts under
`private/pod-stage2-prep-evidence/stripped/` remain marked NON-CANDIDATE.
Re-review, final RuleTaker packs, control-vocab identity, recipe, readout
semantics, and a separate lead GO remain mandatory before any entry.
