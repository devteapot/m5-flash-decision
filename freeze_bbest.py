#!/usr/bin/env python3
"""Freeze plan.md and exact evidence hashes before any argv preflight."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import sys

EVIDENCE = Path("/home/carlid/dev/m5-rig/private/pod-oov-stage1-bbest-earlystop-20261224")
WORKTREE = Path("/home/carlid/dev/m5-rig/wt/pod-oov-stage1-bbest-earlystop-20261224")
sys.dont_write_bytecode = True
sys.path.insert(0, str(WORKTREE))
import rawlm_evidence as evidence  # noqa: E402

SCRIPT_MAP = {
    "prepare_bbest.py": "prepare_bbest.py",
    "run_tests_bbest.py": "run_tests_bbest.py",
    "dress_bbest.py": "dress_bbest.py",
    "collect_bbest_earlystop.py": "collect_bbest.py",
    "submit_bbest.py": "submit_bbest.py",
    "preflight_bbest.py": "preflight_bbest.py",
    "freeze_bbest.py": "freeze_bbest.py",
}


def main():
    os.umask(0o077)
    plan_path = EVIDENCE / "launch-plan.json"
    prepare_path = EVIDENCE / "prepare-report.json"
    test_path = EVIDENCE / "test-report.json"
    dress_path = EVIDENCE / "dress-report.json"
    plan = evidence.load_json(plan_path)
    prepare = evidence.load_json(prepare_path)
    tests = evidence.load_json(test_path)
    dress = evidence.load_json(dress_path)
    if len(plan["profiles"]) != 1:
        raise RuntimeError("exactly one B-best profile is required")
    record = plan["profiles"][0]
    head = plan["head"]
    evidence.verify_clean_head(WORKTREE, head)
    if plan["worktree"] != str(WORKTREE) or prepare["head"] != head \
            or tests["head"] != head or dress["head"] != head:
        raise RuntimeError("evidence HEAD mismatch")
    if prepare["status"] != "PASS" or prepare["pool_submit_executed"] \
            or prepare["gpu_or_modal_used"] or len(dress["profiles"]) != 1 \
            or dress["profiles"][0]["profile"] != record["profile"]:
        raise RuntimeError("prepare/dress scope or profile mismatch")
    if tests["status"] != "PASS" or not tests["all_tests_pass"] \
            or tests["skip_count"] != 0 or tests["total_test_count"] != 68 \
            or tests["real_bbest_header_test"] != "PASS" \
            or dress["status"] != "PASS":
        raise RuntimeError("tests/dress are not PASS at the exact HEAD")
    if (EVIDENCE / "plan.md").exists() or (EVIDENCE / "preflight-freeze.json").exists() \
            or (EVIDENCE / "plan-freeze.json").exists():
        raise RuntimeError("plan freeze already exists; preserve it and do not retry")
    if (EVIDENCE / "independent-review.md").exists() \
            or (EVIDENCE / "bbest-submit.json").exists() \
            or (EVIDENCE / "bbest-submit.log").exists() \
            or os.path.lexists(record["artifact_parent"]):
        raise RuntimeError("review/submit/artifact state changed before preflight")

    script_hashes = {}
    for source_name, dest_name in SCRIPT_MAP.items():
        source = WORKTREE / source_name
        dest = EVIDENCE / dest_name
        payload = source.read_bytes()
        if dest.exists():
            if dest.read_bytes() != payload or os.lstat(dest).st_mode & 0o777 != 0o600:
                raise RuntimeError(f"private script differs: {dest}")
        else:
            evidence.write_exclusive(dest, payload)
        script_hashes[dest_name] = evidence.sha_bytes(payload)
    if prepare["prepare_script"] != {
            "path": str(EVIDENCE / "prepare_bbest.py"),
            "sha256": script_hashes["prepare_bbest.py"]}:
        raise RuntimeError("prepare script identity mismatch")
    if tests["test_runner_script"] != {
            "path": str(EVIDENCE / "run_tests_bbest.py"),
            "sha256": script_hashes["run_tests_bbest.py"]}:
        raise RuntimeError("test runner script identity mismatch")
    if dress["dress_script"] != {
            "path": str(EVIDENCE / "dress_bbest.py"),
            "sha256": script_hashes["dress_bbest.py"]}:
        raise RuntimeError("dress script identity mismatch")

    dress_record = dress["profiles"][0]
    clean_time = datetime.now(timezone.utc).isoformat()
    lines = [
        "<!-- FROZEN-PLAN-BEGIN -->",
        "# Stage-1 B-best early-stop frozen run plan",
        "",
        "## Authority and scope",
        "",
        f"- Implementation: `{EVIDENCE / 'IMPLEMENTATION.md'}` SHA `{plan['authority']['implementation_sha256']}`.",
        f"- Lead directive SHA `{plan['authority']['lead_directive_sha256']}` and amendment SHA `{plan['authority']['lead_amendment_sha256']}`.",
        f"- Base HEAD `{plan['base_head']}`. New detached HEAD `{head}`.",
        f"- Worktree `{WORKTREE}`. Clean status was empty at `{clean_time}`; machine proof is in `preflight-freeze.json`.",
        "- Prepare one Colab T4 FP32 Raw-LM PMC continuation. The child runs no pool submit, GPU, Modal substitution, rig/main edit, or peer message.",
        "",
        "## Fixed init and source",
        "",
        f"- Sole init: `{record['extra'].split('--init-from ', 1)[1].split(' ', 1)[0]}`.",
        f"- Init SHA `{prepare['source']['init']['sha256']}`, bytes `20965968`, mode `0600`, header/local step `10240`, global step `141312`.",
        "- The init is byte-identical to `checkpoint-step00010240.bin`. Final-weight SHA `5eb894bb23c8c2672d2f86fd8fb80ad2dd20e188bffb8bad9f00ac6a10057f46` is forbidden as init.",
        f"- Source collection SHA `{prepare['source']['collection']['sha256']}` with 162/162 checks. Raw log SHA `{prepare['source']['raw_log']['sha256']}`. Done JSON SHA `{prepare['source']['done']['sha256']}`.",
        "- Source best val NLL is `4.678250118` at local `10240` and global `141312`.",
        "",
        "## Frozen training and stop rule",
        "",
        "- Use seed `44`, a fresh optimizer, constant LR `3e-5`, and no warm restart or decay.",
        "- Keep the reviewed A/B pack, vocab, and batch shape: B1, T1024, D128, H4, L4, F512.",
        "- Evaluate every `2048` local steps. The maximum is `12288` local steps and six evals.",
        "- Start with best val NLL `4.678250118`. Only a strictly lower eval replaces the best and resets patience. A tie or higher value increments patience.",
        "- Stop immediately after the second consecutive non-improving eval. Patience wins on the max-step eval; otherwise stop at max with reason `max_steps`.",
        "- Stop before another data batch or optimizer update. Do not change RNG consumption, batch order, LR, optimizer state, or validation order before the stop.",
        "- Preserve `checkpoint-best.bin` and `checkpoint.bin` separately. An unimproved best remains byte-identical to init. Only the best file is eligible as a future init.",
        "- Report best and final/stop NLL plus upticks. The target is descriptive and makes no quality or promotion claim.",
        "",
        "## Exact argv and remote command",
        "",
        "Pool extra argv:",
        "",
        "```text",
        record["extra"],
        "```",
        "",
        f"Extra SHA `{record['extra_sha256']}`. Remote command SHA `{record['remote_command_sha256']}`.",
        "",
        "```text",
        record["remote_command"],
        "```",
        "",
        "Unique submit command, not executed by the child:",
        "",
        "```text",
        shlex.join(record["submit_argv"]),
        "```",
        "",
        "## Positions and caps",
        "",
        "Batch size is `1`. Start row is `141312 * batch = 141312`. Actual coverage must be contiguous and end at `141312 + actual_local_steps`. Maximum end global is `153600`.",
        "",
        "| Local steps | Global/end row | Train positions | Val positions |",
        "|---:|---:|---:|---:|",
    ]
    for steps in sorted(record["expected_actual_train_positions"], key=int):
        lines.append(f"| {steps} | {141312 + int(steps)} | {record['expected_actual_train_positions'][steps]} | {record['expected_val_positions']} |")
    lines.extend([
        "",
        "- Training cap `3600s`; execution cap `5400s`; VRAM cap `14000MB`.",
        "- Use `32MiB` chunks, below the `48MiB` ceiling. Verify remote concat, SHA, size, and cleanup, and capture both streams.",
        "- Private directories are `0700`. Private files and checkpoints are `0600`. Remote and local checkpoint SHA, size, mode, and header identities are mandatory.",
        "",
        "## Frozen evidence and scripts",
        "",
        f"- Launch plan: `{plan_path}` SHA `{evidence.sha_file(plan_path)[1]}`.",
        f"- Prepare report: `{prepare_path}` SHA `{evidence.sha_file(prepare_path)[1]}`.",
        f"- Test report: `{test_path}` SHA `{evidence.sha_file(test_path)[1]}`. Result: 68 tests, zero skips, real B-best header PASS.",
        f"- Dress report: `{dress_path}` SHA `{evidence.sha_file(dress_path)[1]}`. Result: full-size PASS, {dress_record['chunks']} chunks, tarball SHA `{dress_record['tarball_sha256']}`, zero network uploads, no GPU or Colab session.",
        f"- Strict collector: `{EVIDENCE / 'collect_bbest.py'}` SHA `{script_hashes['collect_bbest.py']}`.",
        f"- Unexecuted submit script: `{EVIDENCE / 'submit_bbest.py'}` SHA `{script_hashes['submit_bbest.py']}`.",
        f"- Preflight script: `{EVIDENCE / 'preflight_bbest.py'}` SHA `{script_hashes['preflight_bbest.py']}`.",
        f"- Test runner: `{EVIDENCE / 'run_tests_bbest.py'}` SHA `{script_hashes['run_tests_bbest.py']}`.",
        f"- Dress runner: `{EVIDENCE / 'dress_bbest.py'}` SHA `{script_hashes['dress_bbest.py']}`.",
        f"- Prepare runner: `{EVIDENCE / 'prepare_bbest.py'}` SHA `{script_hashes['prepare_bbest.py']}`.",
        f"- Freeze runner: `{EVIDENCE / 'freeze_bbest.py'}` SHA `{script_hashes['freeze_bbest.py']}`.",
        "",
        "## Submission blockers",
        "",
        "- Independent review with exact `STATUS: GO` is absent and required before submit.",
        "- The parent must refresh the Colab CU budget and hold checks immediately before one submit.",
        "- No training run or collection has occurred. Those actions are outside the child scope.",
        "<!-- FROZEN-PLAN-END -->",
        "",
        "## Evidence appendix",
        "",
        "Preflight is pending. Append evidence only below this heading. The marked frozen section must remain byte-identical.",
        "",
    ])
    plan_md = EVIDENCE / "plan.md"
    plan_payload = "\n".join(lines).encode()
    evidence.write_exclusive(plan_md, plan_payload)
    frozen_sha = evidence.sha_bytes(evidence.frozen_plan_bytes(plan_md))
    freeze = {
        "schema": "pod-oov-stage1-bbest-earlystop-preflight-freeze-v1",
        "status": "FROZEN_FOR_PREFLIGHT",
        "head": head,
        "worktree": str(WORKTREE),
        "clean_status_porcelain": "",
        "clean_verified_utc": clean_time,
        "frozen_plan_sha256": frozen_sha,
        "plan_md_sha256": evidence.sha_bytes(plan_payload),
        "launch_plan_sha256": evidence.sha_file(plan_path)[1],
        "prepare_report_sha256": evidence.sha_file(prepare_path)[1],
        "test_report_sha256": evidence.sha_file(test_path)[1],
        "dress_report_sha256": evidence.sha_file(dress_path)[1],
        "collector_script_sha256": script_hashes["collect_bbest.py"],
        "submit_script_sha256": script_hashes["submit_bbest.py"],
        "preflight_script_sha256": script_hashes["preflight_bbest.py"],
        "test_runner_script_sha256": script_hashes["run_tests_bbest.py"],
        "dress_script_sha256": script_hashes["dress_bbest.py"],
        "prepare_script_sha256": script_hashes["prepare_bbest.py"],
        "freeze_script_sha256": script_hashes["freeze_bbest.py"],
        "submit_executed": False,
        "independent_review_present": False,
    }
    freeze_path = EVIDENCE / "preflight-freeze.json"
    freeze_payload = (json.dumps(freeze, indent=2, sort_keys=True) + "\n").encode()
    evidence.write_exclusive(freeze_path, freeze_payload)
    print(f"PLAN_FROZEN path={plan_md} frozen_sha256={frozen_sha} "
          f"file_sha256={evidence.sha_bytes(plan_payload)}")
    print(f"PREFLIGHT_FREEZE path={freeze_path} sha256={evidence.sha_bytes(freeze_payload)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
