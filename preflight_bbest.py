#!/usr/bin/env python3
"""Run exact local semantic and rig argv preflight after the plan is frozen."""

import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

EVIDENCE = Path("/home/carlid/dev/m5-rig/private/pod-oov-stage1-bbest-earlystop-20261224")
WORKTREE = Path("/home/carlid/dev/m5-rig/wt/pod-oov-stage1-bbest-earlystop-20261224")
POOL = Path("/home/carlid/dev/m5-flash-decision/pool")
PREFLIGHT = "/home/carlid/dev/m5-rig/rig-argv-preflight"
sys.dont_write_bytecode = True
sys.path.insert(0, str(WORKTREE))
import rawlm_colab_run as runner  # noqa: E402
import rawlm_evidence as evidence  # noqa: E402
import rawlm_modal_volume as volume  # noqa: E402


def duplicates(record):
    found = []
    for sub in ("queue", "claimed", "done", "hold"):
        root = POOL / sub
        if not root.exists():
            continue
        for path in root.rglob("*.json"):
            try:
                job = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError, json.JSONDecodeError):
                continue
            raw = json.dumps(job, sort_keys=True)
            if (job.get("desc") == record["description"]
                    or job.get("extra") == record["extra"]
                    or record["artifact_parent"] in raw):
                found.append(str(path))
    return sorted(set(found))


def file_ref(path):
    return {"path": str(path), "sha256": evidence.sha_file(path)[1]}


def main():
    os.umask(0o077)
    plan_path = EVIDENCE / "launch-plan.json"
    dress_path = EVIDENCE / "dress-report.json"
    test_path = EVIDENCE / "test-report.json"
    prepare_path = EVIDENCE / "prepare-report.json"
    freeze_path = EVIDENCE / "preflight-freeze.json"
    collector_path = EVIDENCE / "collect_bbest.py"
    submit_path = EVIDENCE / "submit_bbest.py"
    report_path = EVIDENCE / "bbest-argv-preflight.json"
    log_path = EVIDENCE / "bbest-argv-preflight.log"
    if os.path.lexists(report_path) or os.path.lexists(log_path):
        raise RuntimeError("preflight report/log already exists; preserve it and do not retry")
    for path in (plan_path, dress_path, test_path, prepare_path, freeze_path,
                 collector_path, submit_path, Path(__file__), EVIDENCE / "plan.md"):
        if os.lstat(path).st_mode & 0o777 != 0o600:
            raise RuntimeError(f"private preflight input mode mismatch: {path}")
    if os.lstat(EVIDENCE).st_mode & 0o777 != 0o700:
        raise RuntimeError("private evidence root mode mismatch")
    plan = evidence.load_json(plan_path)
    dress = evidence.load_json(dress_path)
    tests = evidence.load_json(test_path)
    prepare = evidence.load_json(prepare_path)
    freeze = evidence.load_json(freeze_path)
    if len(plan["profiles"]) != 1:
        raise RuntimeError("exactly one B-best profile is required")
    record = plan["profiles"][0]
    head = plan["head"]
    evidence.verify_clean_head(WORKTREE, head)
    if plan["worktree"] != str(WORKTREE) or freeze["status"] != "FROZEN_FOR_PREFLIGHT" \
            or freeze["head"] != head:
        raise RuntimeError("preflight freeze identity mismatch")
    frozen_sha = evidence.sha_bytes(evidence.frozen_plan_bytes(EVIDENCE / "plan.md"))
    whole_plan_sha = evidence.sha_file(EVIDENCE / "plan.md")[1]
    expected_hashes = {
        "frozen_plan_sha256": frozen_sha,
        "plan_md_sha256": whole_plan_sha,
        "launch_plan_sha256": evidence.sha_file(plan_path)[1],
        "prepare_report_sha256": evidence.sha_file(prepare_path)[1],
        "test_report_sha256": evidence.sha_file(test_path)[1],
        "dress_report_sha256": evidence.sha_file(dress_path)[1],
        "collector_script_sha256": evidence.sha_file(collector_path)[1],
        "submit_script_sha256": evidence.sha_file(submit_path)[1],
        "preflight_script_sha256": evidence.sha_file(__file__)[1],
    }
    for name, actual in expected_hashes.items():
        if freeze.get(name) != actual:
            raise RuntimeError(f"frozen evidence changed before preflight: {name}")
    if prepare["status"] != "PASS" or prepare["head"] != head \
            or prepare["launch_plan"]["sha256"] != expected_hashes["launch_plan_sha256"] \
            or prepare["pool_submit_executed"] or prepare["gpu_or_modal_used"]:
        raise RuntimeError("prepare report gate failed")
    if tests["status"] != "PASS" or tests["head"] != head \
            or not tests["all_tests_pass"] or tests["skip_count"] != 0 \
            or tests["real_bbest_header_test"] != "PASS" or tests["total_test_count"] != 68 \
            or any(item["status"] != "PASS" or item["count"] <= 0 or item["skips"] != 0
                   for item in tests["tests"]):
        raise RuntimeError("test report gate failed")
    dress_records = [item for item in dress["profiles"] if item["profile"] == record["profile"]]
    if dress["status"] != "PASS" or dress["head"] != head or len(dress_records) != 1:
        raise RuntimeError("dress report gate failed")
    dress_record = dress_records[0]
    if dress_record["status"] != "PASS" or dress_record["head"] != head \
            or dress_record["network_uploads"] != 0 \
            or dress_record["gpu_or_colab_session_used"] \
            or dress_record["remote_command_sha256"] != record["remote_command_sha256"] \
            or dress_record["input_manifest_files"] != 11 \
            or dress_record["input_manifest_bytes"] != 787004116 \
            or not dress_record["full_size"] or not dress_record["chunk_assembly_cleanup"] \
            or dress_record["early_stop_log_collection_fixtures"] != "PASS" \
            or not dress_record["artifact_parent_absent"] \
            or not dress_record["temp_cleanup_verified"]:
        raise RuntimeError("full-size dress record gate failed")

    args = runner.build_parser().parse_args(
        ["--gpu", "T4", "--time-budget", "3600"] + shlex.split(record["extra"]))
    runner.validate_inputs(args)
    init_record = runner.validate_continuation_init(args)
    if init_record != {"init_local_step": 10240, "init_global_step": 141312,
                       "cursor_start": 141312}:
        raise RuntimeError(f"init cursor mismatch: {init_record}")
    entries, _, _ = volume.build_input_manifest(args)
    if entries != record["input_manifest"]:
        raise RuntimeError("preflight input manifest mismatch")
    max_positions = volume.expected_run_positions(args)
    if max_positions != (record["expected_max_train_positions"], record["expected_val_positions"]):
        raise RuntimeError("preflight maximum positions mismatch")
    actual_positions = {}
    for steps in range(args.eval_every, args.max_steps + 1, args.eval_every):
        actual_positions[str(steps)] = volume.expected_run_positions(args, steps)[0]
    if actual_positions != record["expected_actual_train_positions"]:
        raise RuntimeError("preflight actual position table mismatch")
    command = runner.build_run_command(args)
    command_sha = hashlib.sha256(command.encode()).hexdigest()
    if command_sha != record["remote_command_sha256"]:
        raise RuntimeError("preflight remote command mismatch")
    expected_submit = [
        "python3", str(POOL / "pool.py"), "submit", "--worktree", str(WORKTREE),
        "--desc", record["description"], "--provider", "colab", "--gpu", "T4",
        "--time-budget", "3600", "--extra", record["extra"],
    ]
    if record["submit_argv"] != expected_submit:
        raise RuntimeError("preflight unique submit argv mismatch")
    duplicate_jobs = duplicates(record)
    if duplicate_jobs or os.path.lexists(record["artifact_parent"]):
        raise RuntimeError(f"preflight collision: {duplicate_jobs}")

    argv = [PREFLIGHT, "--worktree", str(WORKTREE), "--provider", "colab",
            "--extra", record["extra"]]
    result = subprocess.run(argv, text=True, capture_output=True)
    try:
        parsed = json.loads(result.stdout)
    except json.JSONDecodeError:
        parsed = None
    status = "PASS" if result.returncode == 0 and parsed \
        and parsed.get("status") == "PASS" else "FAIL"
    report = {
        "schema": "pod-oov-stage1-bbest-earlystop-argv-preflight-v1",
        "status": status,
        "profile": record["profile"],
        "head": head,
        "worktree": str(WORKTREE),
        "launch_plan_sha256": expected_hashes["launch_plan_sha256"],
        "plan_md_frozen_sha256": frozen_sha,
        "plan_md_sha256_at_preflight": whole_plan_sha,
        "preflight_freeze": file_ref(freeze_path),
        "prepare_report": file_ref(prepare_path),
        "test_report": file_ref(test_path),
        "dress_report": file_ref(dress_path),
        "collector_script": file_ref(collector_path),
        "submit_script": file_ref(submit_path),
        "preflight_script": file_ref(__file__),
        "extra": record["extra"],
        "extra_sha256": record["extra_sha256"],
        "remote_command": command,
        "remote_command_sha256": command_sha,
        "argv": argv,
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "parsed": parsed,
        "profile_validation": {
            "status": "PASS",
            "init_record": init_record,
            "input_manifest_files": len(entries),
            "input_manifest_bytes": sum(item["bytes"] for item in entries),
            "expected_max_train_positions": max_positions[0],
            "expected_val_positions": max_positions[1],
            "expected_actual_train_positions": actual_positions,
            "artifact_parent_absent": True,
            "duplicates": duplicate_jobs,
            "unique_submit_argv_verified": True,
            "local_semantics_only": True,
        },
        "pool_submit_executed": False,
        "gpu_or_modal_used": False,
        "external_budget_refresh": False,
    }
    payload = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()
    evidence.write_exclusive(report_path, payload)
    summary = (f"ARGV_PREFLIGHT_{status} profile={record['profile']} "
               f"path={report_path} sha256={evidence.sha_bytes(payload)}\n").encode()
    evidence.write_exclusive(log_path, summary)
    sys.stdout.write(summary.decode())
    if status != "PASS":
        raise RuntimeError("exact argv preflight failed; no submit")
    evidence.verify_clean_head(WORKTREE, head)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
