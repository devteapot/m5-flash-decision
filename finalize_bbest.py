#!/usr/bin/env python3
"""Append PASS preflight evidence without changing the frozen plan section."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

EVIDENCE = Path("/home/carlid/dev/m5-rig/private/pod-oov-stage1-bbest-earlystop-20261224")
WORKTREE = Path("/home/carlid/dev/m5-rig/wt/pod-oov-stage1-bbest-earlystop-20261224")
sys.dont_write_bytecode = True
sys.path.insert(0, str(WORKTREE))
import rawlm_evidence as evidence  # noqa: E402


def file_ref(path):
    return {"path": str(path), "sha256": evidence.sha_file(path)[1]}


def main():
    os.umask(0o077)
    plan_path = EVIDENCE / "launch-plan.json"
    prepare_path = EVIDENCE / "prepare-report.json"
    test_path = EVIDENCE / "test-report.json"
    dress_path = EVIDENCE / "dress-report.json"
    preflight_path = EVIDENCE / "bbest-argv-preflight.json"
    initial_freeze_path = EVIDENCE / "preflight-freeze.json"
    final_freeze_path = EVIDENCE / "plan-freeze.json"
    plan_md_path = EVIDENCE / "plan.md"
    if final_freeze_path.exists():
        raise RuntimeError("final plan freeze already exists")
    plan = evidence.load_json(plan_path)
    preflight = evidence.load_json(preflight_path)
    initial = evidence.load_json(initial_freeze_path)
    if len(plan["profiles"]) != 1:
        raise RuntimeError("exactly one B-best profile is required")
    record = plan["profiles"][0]
    head = plan["head"]
    evidence.verify_clean_head(WORKTREE, head)
    initial_plan_sha = evidence.sha_file(plan_md_path)[1]
    if initial_plan_sha != initial["plan_md_sha256"]:
        raise RuntimeError("plan.md changed between preflight and finalization")
    frozen_before = evidence.frozen_plan_bytes(plan_md_path)
    frozen_sha = evidence.sha_bytes(frozen_before)
    expected_argv = [
        "/home/carlid/dev/m5-rig/rig-argv-preflight", "--worktree", str(WORKTREE),
        "--provider", "colab", "--extra", record["extra"],
    ]
    if preflight["status"] != "PASS" or preflight["returncode"] != 0 \
            or preflight["parsed"]["status"] != "PASS" \
            or preflight["argv"] != expected_argv or preflight["head"] != head \
            or preflight["worktree"] != str(WORKTREE) \
            or preflight["extra"] != record["extra"] \
            or preflight["extra_sha256"] != record["extra_sha256"] \
            or preflight["launch_plan_sha256"] != evidence.sha_file(plan_path)[1] \
            or preflight["remote_command_sha256"] != record["remote_command_sha256"] \
            or preflight["plan_md_frozen_sha256"] != frozen_sha \
            or preflight["plan_md_sha256_at_preflight"] != initial_plan_sha \
            or preflight["preflight_freeze"]["sha256"] != evidence.sha_file(initial_freeze_path)[1] \
            or preflight["prepare_report"]["sha256"] != initial["prepare_report_sha256"] \
            or preflight["test_report"]["sha256"] != initial["test_report_sha256"] \
            or preflight["dress_report"]["sha256"] != initial["dress_report_sha256"] \
            or preflight["collector_script"]["sha256"] != initial["collector_script_sha256"] \
            or preflight["submit_script"]["sha256"] != initial["submit_script_sha256"] \
            or preflight["preflight_script"]["sha256"] != initial["preflight_script_sha256"]:
        raise RuntimeError("exact preflight report identity mismatch")
    for key, path in (
            ("launch_plan_sha256", plan_path),
            ("prepare_report_sha256", prepare_path),
            ("test_report_sha256", test_path),
            ("dress_report_sha256", dress_path),
            ("collector_script_sha256", EVIDENCE / "collect_bbest.py"),
            ("submit_script_sha256", EVIDENCE / "submit_bbest.py"),
            ("preflight_script_sha256", EVIDENCE / "preflight_bbest.py"),
            ("test_runner_script_sha256", EVIDENCE / "run_tests_bbest.py"),
            ("dress_script_sha256", EVIDENCE / "dress_bbest.py"),
            ("prepare_script_sha256", EVIDENCE / "prepare_bbest.py"),
            ("freeze_script_sha256", EVIDENCE / "freeze_bbest.py")):
        if initial[key] != evidence.sha_file(path)[1]:
            raise RuntimeError(f"evidence changed after preflight: {key}")
    validation = preflight["profile_validation"]
    if validation["status"] != "PASS" or validation["init_record"] != {
            "init_local_step": 10240, "init_global_step": 141312, "cursor_start": 141312} \
            or validation["input_manifest_files"] != 11 \
            or validation["input_manifest_bytes"] != 787004116 \
            or validation["expected_max_train_positions"] != record["expected_max_train_positions"] \
            or validation["expected_val_positions"] != record["expected_val_positions"] \
            or validation["expected_actual_train_positions"] != record["expected_actual_train_positions"] \
            or not validation["artifact_parent_absent"] or validation["duplicates"] \
            or not validation["unique_submit_argv_verified"] \
            or preflight["pool_submit_executed"] or preflight["gpu_or_modal_used"]:
        raise RuntimeError("preflight semantic validation mismatch")
    if (EVIDENCE / "independent-review.md").exists() \
            or (EVIDENCE / "bbest-submit.json").exists() \
            or (EVIDENCE / "bbest-submit.log").exists() \
            or os.path.lexists(record["artifact_parent"]):
        raise RuntimeError("review/submit/artifact state changed before finalization")

    finalize_source = WORKTREE / "finalize_bbest.py"
    finalize_private = EVIDENCE / "finalize_bbest.py"
    payload = finalize_source.read_bytes()
    if finalize_private.exists():
        if finalize_private.read_bytes() != payload:
            raise RuntimeError("private finalize script differs")
    else:
        evidence.write_exclusive(finalize_private, payload)
    clean_time = datetime.now(timezone.utc).isoformat()
    appendix = [
        "",
        "### Exact argv preflight",
        "",
        f"- Report: `{preflight_path}` SHA `{evidence.sha_file(preflight_path)[1]}`. Result: PASS, return code `0`, exact clean HEAD `{head}`.",
        f"- Frozen plan SHA at preflight: `{frozen_sha}`. Initial plan file SHA: `{initial_plan_sha}`.",
        f"- Preflight freeze: `{initial_freeze_path}` SHA `{evidence.sha_file(initial_freeze_path)[1]}`.",
        "- Local semantic validation passed the pinned init, input manifest, actual position table, unique submit argv, and duplicate checks. No pool submit, GPU, Modal, or budget refresh occurred.",
        "",
        "### Final delivery",
        "",
        f"- Final clean HEAD proof: `{head}`, empty porcelain status at `{clean_time}`.",
        f"- Strict collector: `{EVIDENCE / 'collect_bbest.py'}` SHA `{evidence.sha_file(EVIDENCE / 'collect_bbest.py')[1]}`.",
        f"- Submit script, not executed: `{EVIDENCE / 'submit_bbest.py'}` SHA `{evidence.sha_file(EVIDENCE / 'submit_bbest.py')[1]}`.",
        f"- Finalize runner: `{finalize_private}` SHA `{evidence.sha_file(finalize_private)[1]}`.",
        "- Independent review and the fresh parent Colab budget/hold checks remain submission blockers. No training or collection has occurred.",
        "",
    ]
    with plan_md_path.open("ab") as handle:
        handle.write("\n".join(appendix).encode())
    os.chmod(plan_md_path, 0o600)
    if evidence.frozen_plan_bytes(plan_md_path) != frozen_before:
        raise RuntimeError("frozen plan bytes changed during finalization")
    whole_plan_sha = evidence.sha_file(plan_md_path)[1]
    evidence.verify_clean_head(WORKTREE, head)
    final_freeze = {
        "schema": "pod-oov-stage1-bbest-earlystop-final-freeze-v1",
        "status": "FROZEN",
        "head": head,
        "worktree": str(WORKTREE),
        "clean_status_porcelain": "",
        "clean_verified_utc": clean_time,
        "frozen_plan_sha256": frozen_sha,
        "plan_md_sha256": whole_plan_sha,
        "preflight_report": file_ref(preflight_path),
        "test_report": file_ref(test_path),
        "dress_report": file_ref(dress_path),
        "submit_executed": False,
        "independent_review_present": False,
    }
    final_freeze_payload = (json.dumps(final_freeze, indent=2, sort_keys=True) + "\n").encode()
    evidence.write_exclusive(final_freeze_path, final_freeze_payload)
    delivery = {
        "schema": "pod-oov-stage1-bbest-earlystop-delivery-v1",
        "status": "READY_FOR_INDEPENDENT_REVIEW",
        "head": head,
        "base_head": plan["base_head"],
        "worktree": str(WORKTREE),
        "clean_head_verified": True,
        "plan_md": {"path": str(plan_md_path), "sha256": whole_plan_sha,
                    "frozen_sha256": frozen_sha},
        "plan_freeze": file_ref(final_freeze_path),
        "launch_plan": file_ref(plan_path),
        "prepare_report": file_ref(prepare_path),
        "test_report": file_ref(test_path),
        "dress_report": file_ref(dress_path),
        "preflight_report": file_ref(preflight_path),
        "preflight_freeze": file_ref(initial_freeze_path),
        "collector_script": file_ref(EVIDENCE / "collect_bbest.py"),
        "submit_script": file_ref(EVIDENCE / "submit_bbest.py"),
        "preflight_script": file_ref(EVIDENCE / "preflight_bbest.py"),
        "finalize_script": file_ref(finalize_private),
        "profile": record["profile"],
        "run_tag": record["run_tag"],
        "artifact_parent": record["artifact_parent"],
        "artifact_parent_absent": True,
        "submit_argv": record["submit_argv"],
        "submit_wrapper_argv": [sys.executable, str(EVIDENCE / "submit_bbest.py"),
                                "--parent-authorized"],
        "submit_executed": False,
        "gpu_or_modal_used": False,
        "blockers": [
            "Independent review with exact STATUS: GO is required before submit.",
            "Parent must refresh Colab CU budget and hold checks immediately before one submit.",
            "The authorized Colab training run and strict collection remain unexecuted.",
        ],
    }
    delivery_path = EVIDENCE / "delivery-report.json"
    delivery_payload = (json.dumps(delivery, indent=2, sort_keys=True) + "\n").encode()
    evidence.write_exclusive(delivery_path, delivery_payload)
    summary = (f"BBEST_DELIVERY_READY head={head} plan_sha256={whole_plan_sha} "
               f"frozen_sha256={frozen_sha} preflight_sha256={evidence.sha_file(preflight_path)[1]}\n"
               f"DELIVERY_REPORT path={delivery_path} "
               f"sha256={evidence.sha_bytes(delivery_payload)}\n").encode()
    evidence.write_exclusive(EVIDENCE / "delivery.log", summary)
    sys.stdout.write(summary.decode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
