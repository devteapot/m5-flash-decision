#!/usr/bin/env bash
# od-p2-eval dry-run release script — staged P2 eval job 9959a4ed
# (P2 a88b2ea2 common2311 OD eval; package wt/od-p2-launch-release @5945f3bc)
#
# DEFAULT MODE: DRY-RUN — prints the plan and re-verification results, ZERO side effects.
#   No queue entry, no GPU, no submit, no merge, no push, no file writes.
#
# EXECUTE MODE (intended executor: lead, only after explicit lead GO):
#   requires BOTH --execute AND --confirm-lead-go, re-verifies every pin from primary
#   sources, then releases the staged record into the live pool queue exactly the way
#   P0 f7910343 was released: a released COPY (submission_allowed=true,
#   submit_authorization=RELEASED_BY_LEAD_GO, submitted/submitted_by stamped) is placed
#   in pool/queue/ under the same filename; the worker claims it by filename and runs
#   with the record's id field (9959a4ed), so done/9959a4ed.json + logs/9959a4ed.log
#   result and all full-pin fields (owner/notify/review links/ckpt path) are preserved.
#   The staged-queue original is NEVER modified. Any pin mismatch aborts before release.
#
# od-p2-eval must NOT execute this script in execute mode (standing rule: lead owns
# provider/long-run topology, merges, and promotion). Written by od-p2-eval and
# NOT executed (not even dry-run) at staging time; syntax-checked only (bash -n).

set -euo pipefail

JOB_ID="9959a4ed"
STAGED_RECORD="/home/carlid/dev/m5-rig/logs/staged-queue/14-od-p2-eval-9959a4ed.json"
STAGED_RECORD_SHA256="76f0e0d7424117396d77aaf683c8b6f2e656fb70a715e3a21e5395d5c930b759"
PACKAGE_MANIFEST="/home/carlid/dev/m5-rig/logs/od-p2-eval-final-manifest.json"
PACKAGE_MANIFEST_SHA256="2c05e1f70ce18ec86a92b259341979bdd8484d1efc8078b29ae90bbbe498f346"
LAUNCH_PREFLIGHT="/home/carlid/dev/m5-rig/logs/od-p2-launch-release-preflight.json"
LAUNCH_PREFLIGHT_SHA256="5f2d47c8d20cc01b696f6b564c87345463e40e6e05f957d9ffb439dab76a4193"
COLLECTOR="/home/carlid/dev/m5-rig/od_model2_eval_collect_p2_v7.py"
COLLECTOR_SHA256="7daf4546b2485e10e1722869c808371a8b2c4c44a5e5ae47a0a3f1fd3b35ec7b"
WORKTREE="/home/carlid/dev/m5-rig/wt/od-p2-launch-release"
PINNED_COMMIT="5945f3bc15276c34b18389802b0f0ee0958a6c0c"
CHECKPOINT_SHA256="644e83abc07c7fced3f693a6954dd5abfdbad525a2a826b7896570a0d99d2dac"
PRESERVED_CHECKPOINT="/home/carlid/dev/m5-rig/checkpoints/a88b2ea2.bin"
POOL="/home/carlid/dev/m5-flash-decision/pool"
EXTRA='--infer --num-examples 0 --split odreal --seq-len 1024 --checkpoint checkpoint.bin --a1-pool'
QUEUE_FILE="${POOL}/queue/14-od-p2-eval-${JOB_ID}.json"

MODE="dry-run"
CONFIRM=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --execute) MODE="execute"; shift ;;
    --confirm-lead-go) CONFIRM=1; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

sha_ok() { # path expected
  local got
  got=$(sha256sum "$1" | cut -d' ' -f1)
  [[ "$got" == "$2" ]]
}

echo "=== od-p2-eval release script — job ${JOB_ID} — mode: ${MODE} ==="

echo "--- pin re-verification (read-only) ---"
fail=0
check() { # label command...
  local label="$1"; shift
  if "$@" >/dev/null 2>&1; then echo "PASS: ${label}"; else echo "FAIL: ${label}"; fail=1; fi
}
check "staged record SHA"        sha_ok "$STAGED_RECORD" "$STAGED_RECORD_SHA256"
check "package manifest SHA"     sha_ok "$PACKAGE_MANIFEST" "$PACKAGE_MANIFEST_SHA256"
check "launch preflight SHA"     sha_ok "$LAUNCH_PREFLIGHT" "$LAUNCH_PREFLIGHT_SHA256"
check "collector SHA"            sha_ok "$COLLECTOR" "$COLLECTOR_SHA256"
check "worktree HEAD == pinned"  bash -c "[[ \$(git -C '$WORKTREE' rev-parse HEAD) == '$PINNED_COMMIT' ]]"
check "worktree detached"        bash -c "[[ \$(git -C '$WORKTREE' rev-parse --abbrev-ref HEAD) == 'HEAD' ]]"
check "worktree clean"           bash -c "[[ -z \$(git -C '$WORKTREE' status --porcelain) ]]"
check "data dir mode 0700"       bash -c "[[ \$(stat -c '%a' '$WORKTREE/data') == '700' ]]"
check "7 data files mode 0600"   bash -c "[[ \$(stat -c '%a' '$WORKTREE'/data/* | sort -u) == '600' ]]"
check "7 data files present"     bash -c "[[ \$(ls '$WORKTREE'/data | wc -l) == '7' ]]"
check "checkpoint.bin present"   bash -c "[[ -f '$WORKTREE/checkpoint.bin' ]]"
check "checkpoint.bin mode 0600" bash -c "[[ \$(stat -c '%a' '$WORKTREE/checkpoint.bin') == '600' ]]"
check "checkpoint.bin SHA"       sha_ok "$WORKTREE/checkpoint.bin" "$CHECKPOINT_SHA256"
check "preserved ckpt SHA"       sha_ok "$PRESERVED_CHECKPOINT" "$CHECKPOINT_SHA256"
check "score.py present"         bash -c "[[ -f '$WORKTREE/evals/phase0/.cache/ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe/score.py' ]]"
check "score.py mode 0600"       bash -c "[[ \$(stat -c '%a' '$WORKTREE/evals/phase0/.cache/ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe/score.py') == '600' ]]"
check "no build dir"             bash -c "[[ ! -e '$WORKTREE/build' ]]"
check "job ID absent from pool"  bash -c "! grep -rl '$JOB_ID' '$POOL' >/dev/null 2>&1"
check "queue target name free"   bash -c "[[ ! -e '$QUEUE_FILE' ]]"
check "record submission_allowed=false" bash -c "grep -q '\"submission_allowed\": false' '$STAGED_RECORD'"
check "record owner+notify=lead" bash -c "grep -q '\"owner\": \"lead\"' '$STAGED_RECORD' && grep -q '\"notify\": \"lead\"' '$STAGED_RECORD'"
check "record extra exact"       bash -c "grep -qF '\"extra\": \"$EXTRA\"' '$STAGED_RECORD'"
check "record provider/gpu/budget" bash -c "grep -q '\"provider\": \"modal\"' '$STAGED_RECORD' && grep -q '\"gpu\": \"T4\"' '$STAGED_RECORD' && grep -q '\"time_budget\": 600.0' '$STAGED_RECORD'"
check "record checkpoint pin"    bash -c "grep -q '$CHECKPOINT_SHA256' '$STAGED_RECORD'"
check "record pinned_commit"     bash -c "grep -q '$PINNED_COMMIT' '$STAGED_RECORD'"
check "record worktree pin"      bash -c "grep -q '$WORKTREE' '$STAGED_RECORD'"
check "record collector pin"     bash -c "grep -q '$COLLECTOR_SHA256' '$STAGED_RECORD'"

if [[ "$MODE" == "dry-run" ]]; then
  echo "--- DRY-RUN plan (no side effects) ---"
  if [[ "$fail" == "0" ]]; then
    echo "all pins re-verified PASS."
  else
    echo "PIN FAILURES PRESENT (see above) — release must not proceed."
  fi
  echo "on lead GO, execute mode would:"
  echo "  1. re-run all checks above (abort on any FAIL)"
  echo "  2. write a RELEASED COPY of the staged record (submission_allowed=true,"
  echo "     submit_authorization=RELEASED_BY_LEAD_GO, submitted/submitted_by stamped)"
  echo "     to $QUEUE_FILE"
  echo "  3. pool worker claims it by filename, runs:"
  echo "       cd $WORKTREE && python3 modal_run.py --gpu T4 --time-budget 600.0 $EXTRA"
  echo "     results land in pool/done/${JOB_ID}.json + pool/logs/${JOB_ID}.log;"
  echo "     pool-watch pushes completion to notify=lead (desc prefix 'lead:')"
  echo "  4. lead runs aggregate-only collector:"
  echo "       python3 $COLLECTOR --job $JOB_ID --arm P2 \\"
  echo "         --worktree $WORKTREE --private <priv-dir> --aggregate-out <path> \\"
  echo "         --expected-checkpoint $CHECKPOINT_SHA256 \\"
  echo "         --preserved-checkpoint $PRESERVED_CHECKPOINT \\"
  echo "         --training-job a88b2ea2 --training-worktree /home/carlid/dev/m5-rig/wt/od-p2-r1-lr3e4"
  echo "DRY-RUN complete: no queue entry created, no GPU used, nothing submitted, no files written."
  [[ "$fail" == "0" ]] || exit 1
  exit 0
fi

# --- execute mode (lead only, explicit GO) ---
if [[ "$CONFIRM" != "1" ]]; then
  echo "execute mode requires --confirm-lead-go (explicit lead GO). Aborting." >&2
  exit 2
fi
if [[ "$fail" != "0" ]]; then
  echo "pin re-verification FAILED — aborting before any release." >&2
  exit 1
fi

python3 - "$STAGED_RECORD" "$QUEUE_FILE" "$JOB_ID" <<'PYEOF'
import json, sys, time, os
src, dst, jid = sys.argv[1], sys.argv[2], sys.argv[3]
rec = json.load(open(src))
assert rec["id"] == jid and rec["submission_allowed"] is False
released = dict(rec)
released["submission_allowed"] = True
released["submit_authorization"] = "RELEASED_BY_LEAD_GO"
released["submitted"] = time.time()
released["submitted_by"] = "lead"
tmp = dst + ".tmp"
with open(tmp, "w") as f:
    json.dump(released, f, indent=2, sort_keys=True)
    f.write("\n")
os.chmod(tmp, 0o600)
os.rename(tmp, dst)  # atomic into queue; worker claims by filename
print(f"released copy placed in queue: {dst}")
PYEOF
echo "released. pool worker will run job ${JOB_ID}; done record: pool/done/${JOB_ID}.json"
echo "NEXT (lead): run aggregate-only collector; confirm pool-watch notify=lead."
