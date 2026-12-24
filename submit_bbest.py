#!/usr/bin/env python3
"""Submit one reviewed B-best Colab run at most once; child execution is forbidden."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

EVIDENCE = Path("/home/carlid/dev/m5-rig/private/pod-oov-stage1-bbest-earlystop-20261224")
WORKTREE = Path("/home/carlid/dev/m5-rig/wt/pod-oov-stage1-bbest-earlystop-20261224")
POOL = Path("/home/carlid/dev/m5-flash-decision/pool")
sys.dont_write_bytecode = True
sys.path.insert(0, str(WORKTREE))
import rawlm_evidence as evidence  # noqa: E402
import rawlm_early_stop_collect as actual  # noqa: E402
import rawlm_colab_run as runner  # noqa: E402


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-authorized", action="store_true")
    args = parser.parse_args()
    if not args.parent_authorized:
        parser.error("child execution is forbidden; parent authorization is required")
    os.umask(0o077)

    plan_path = EVIDENCE / "launch-plan.json"
    dress_path = EVIDENCE / "dress-report.json"
    test_path = EVIDENCE / "test-report.json"
    preflight_path = EVIDENCE / "bbest-argv-preflight.json"
    freeze_path = EVIDENCE / "plan-freeze.json"
    initial_freeze_path = EVIDENCE / "preflight-freeze.json"
    review_path = EVIDENCE / "independent-review.md"
    submit_path = EVIDENCE / "bbest-submit.json"
    log_path = EVIDENCE / "bbest-submit.log"
    collector_path = EVIDENCE / "collect_bbest.py"
    plan = evidence.load_json(plan_path)
    dress = evidence.load_json(dress_path)
    tests = evidence.load_json(test_path)
    preflight = evidence.load_json(preflight_path)
    freeze = evidence.load_json(freeze_path)
    initial_freeze = evidence.load_json(initial_freeze_path)
    if len(plan["profiles"]) != 1:
        raise RuntimeError("exactly one B-best profile is required")
    record = plan["profiles"][0]
    head = plan["head"]

    def require(condition, message):
        if not condition:
            raise RuntimeError(message)

    for path in (plan_path, dress_path, test_path, preflight_path, freeze_path,
                 initial_freeze_path, review_path):
        require(actual.mode(path) == 0o600, f"private file mode: {path}")
    require(actual.mode(EVIDENCE) == 0o700, "private evidence root mode")
    require(not os.path.lexists(submit_path) and not os.path.lexists(log_path),
            "submit report/log already exists; no retry")
    evidence.verify_clean_head(WORKTREE, head)
    require(plan["worktree"] == str(WORKTREE)
            and plan["status"] == "READY_FOR_EXACT_ARGV_PREFLIGHT"
            and plan["provider"] == "colab" and plan["gpu"] == "T4"
            and plan["time_budget_seconds"] == 3600
            and plan["exec_timeout_seconds"] == 5400
            and plan["clean_head_verified"] and plan["matched_fresh_optimizer"]
            and plan["no_retry_or_provider_substitution"] and plan["training_only_no_od"]
            and plan["covering_data_holds"] == [], "launch identity gate")
    require(record["profile"] == runner.B_BEST_PROFILE and record["early_stop"] == {
        "patience": 2, "eval_every": 2048, "max_steps": 12288, "eval_count": 6,
        "minimum_improvement": "strictly greater than 0; exact ties do not improve",
        "init_best_val_nll": runner.B_BEST_INIT_VAL_NLL,
        "allowed_stop_reasons": ["patience", "max_steps"],
        "stop_priority": "patience wins on the max-step eval; otherwise max_steps",
    }, "predeclared early-stop rule gate")
    require(record["cursor_contract"]["init_local_step"] == 10240
            and record["cursor_contract"]["init_global_step"] == 141312
            and record["cursor_contract"]["cursor_start"] == 141312
            and record["cursor_contract"]["max_new_local_steps"] == 12288
            and record["cursor_contract"]["max_cursor_end"] == 153600
            and record["cursor_contract"]["max_global_step_end"] == 153600,
            "predeclared cursor gate")
    frozen_sha = evidence.sha_bytes(evidence.frozen_plan_bytes(EVIDENCE / "plan.md"))
    whole_plan_sha = evidence.sha_file(EVIDENCE / "plan.md")[1]
    require(freeze["status"] == "FROZEN" and freeze["head"] == head
            and freeze["frozen_plan_sha256"] == frozen_sha
            and freeze["plan_md_sha256"] == whole_plan_sha
            and freeze["preflight_report"]["sha256"] == evidence.sha_file(preflight_path)[1]
            and freeze["test_report"]["sha256"] == evidence.sha_file(test_path)[1]
            and freeze["dress_report"]["sha256"] == evidence.sha_file(dress_path)[1],
            "final plan freeze gate")
    require(initial_freeze["status"] == "FROZEN_FOR_PREFLIGHT"
            and initial_freeze["head"] == head
            and initial_freeze["frozen_plan_sha256"] == frozen_sha,
            "initial preflight freeze gate")
    for key, path in (
            ("launch_plan_sha256", plan_path),
            ("prepare_report_sha256", EVIDENCE / "prepare-report.json"),
            ("test_report_sha256", test_path),
            ("dress_report_sha256", dress_path),
            ("collector_script_sha256", collector_path),
            ("submit_script_sha256", Path(__file__)),
            ("preflight_script_sha256", EVIDENCE / "preflight_bbest.py"),
            ("test_runner_script_sha256", EVIDENCE / "run_tests_bbest.py"),
            ("dress_script_sha256", EVIDENCE / "dress_bbest.py"),
            ("prepare_script_sha256", EVIDENCE / "prepare_bbest.py"),
            ("freeze_script_sha256", EVIDENCE / "freeze_bbest.py")):
        require(initial_freeze[key] == evidence.sha_file(path)[1],
                f"frozen evidence changed: {key}")

    review = review_path.read_text(encoding="utf-8")
    test_sha = evidence.sha_file(test_path)[1]
    dress_sha = evidence.sha_file(dress_path)[1]
    preflight_sha = evidence.sha_file(preflight_path)[1]
    require(re.search(r"(?m)^STATUS: GO$", review) is not None
            and head in review and whole_plan_sha in review
            and test_sha in review and dress_sha in review and preflight_sha in review,
            "independent review must cover exact HEAD, plan, tests, dress, and preflight")
    require(tests["status"] == "PASS" and tests["head"] == head
            and tests["worktree"] == str(WORKTREE) and tests["all_tests_pass"] is True
            and tests["skip_count"] == 0 and tests["real_bbest_header_test"] == "PASS"
            and tests["total_test_count"] == 68 and len(tests["tests"]) > 0
            and all(item["status"] == "PASS" and item["count"] > 0 and item["skips"] == 0
                    for item in tests["tests"]), "test report gate")
    dress_records = [item for item in dress["profiles"] if item["profile"] == record["profile"]]
    require(dress["status"] == "PASS" and dress["head"] == head and len(dress_records) == 1,
            "dress report identity gate")
    dress_record = dress_records[0]
    require(dress_record["status"] == "PASS" and dress_record["head"] == head
            and dress_record["network_uploads"] == 0
            and dress_record["gpu_or_colab_session_used"] is False
            and dress_record["remote_command_sha256"] == record["remote_command_sha256"]
            and dress_record["input_manifest_files"] == 11
            and dress_record["input_manifest_bytes"] == 787004116
            and dress_record["full_size"] is True
            and dress_record["chunk_assembly_cleanup"] is True
            and dress_record["early_stop_log_collection_fixtures"] == "PASS"
            and dress_record["artifact_parent_absent"] is True
            and dress_record["temp_cleanup_verified"] is True, "full-size dress gate")

    expected_preflight_argv = [
        "/home/carlid/dev/m5-rig/rig-argv-preflight", "--worktree", str(WORKTREE),
        "--provider", "colab", "--extra", record["extra"],
    ]
    require(preflight["status"] == "PASS" and preflight["returncode"] == 0
            and preflight["parsed"]["status"] == "PASS"
            and preflight["argv"] == expected_preflight_argv
            and preflight["extra"] == record["extra"]
            and preflight["head"] == head and preflight["worktree"] == str(WORKTREE)
            and preflight["launch_plan_sha256"] == evidence.sha_file(plan_path)[1]
            and preflight["remote_command_sha256"] == record["remote_command_sha256"]
            and preflight["plan_md_frozen_sha256"] == frozen_sha
            and preflight["test_report"]["sha256"] == test_sha
            and preflight["dress_report"]["sha256"] == dress_sha
            and preflight["collector_script"]["sha256"] == evidence.sha_file(collector_path)[1]
            and preflight["submit_script"]["sha256"] == evidence.sha_file(__file__)[1]
            and preflight["preflight_script"]["sha256"]
            == evidence.sha_file(EVIDENCE / "preflight_bbest.py")[1],
            "exact argv preflight gate")
    validation = preflight["profile_validation"]
    require(validation["status"] == "PASS" and validation["init_record"] == {
            "init_local_step": 10240, "init_global_step": 141312, "cursor_start": 141312}
            and validation["input_manifest_files"] == 11
            and validation["input_manifest_bytes"] == 787004116
            and validation["expected_max_train_positions"] == record["expected_max_train_positions"]
            and validation["expected_val_positions"] == record["expected_val_positions"]
            and validation["expected_actual_train_positions"]
            == record["expected_actual_train_positions"]
            and validation["artifact_parent_absent"] and validation["duplicates"] == []
            and validation["unique_submit_argv_verified"]
            and validation["local_semantics_only"]
            and not preflight["pool_submit_executed"] and not preflight["gpu_or_modal_used"],
            "preflight semantic validation gate")
    expected_submit_argv = [
        "python3", str(POOL / "pool.py"), "submit", "--worktree", str(WORKTREE),
        "--desc", record["description"], "--provider", "colab", "--gpu", "T4",
        "--time-budget", "3600", "--extra", record["extra"],
    ]
    require(record["submit_argv"] == expected_submit_argv, "unique submit argv gate")
    require(record["duplicates"] == [] and not duplicates(record),
            "identical retry/artifact collision gate")
    require(not os.path.lexists(record["artifact_parent"]), "artifact parent already exists")
    status = subprocess.run(["/home/carlid/dev/m5-rig/rig-status"],
                            capture_output=True, text=True)
    require(status.returncode == 0, f"rig-status failed: {status.stderr}")
    covering = [line for line in status.stdout.splitlines() if line.startswith("HOLD")
                and (record["artifact_parent"] in line or record["description"] in line)]
    require(not covering, f"covering hold: {covering}")

    budget_result = subprocess.run(["/home/carlid/dev/m5-rig/rig-budget", "--refresh"],
                                   capture_output=True, text=True)
    require(budget_result.returncode == 0, f"budget refresh failed: {budget_result.stderr}")
    budget = budget_result.stdout
    vibe = int(re.search(r"Vibe Usage: (\d+)%", budget).group(1))
    cu = float(re.search(r"Colab: ([0-9.]+) CU left", budget).group(1))
    active = int(re.search(r"active=(\d+)", budget).group(1))
    require("billed=$0.00" in budget and vibe < 50 and cu > 10 and active < 2,
            f"budget gate: {budget}")

    evidence.verify_clean_head(WORKTREE, head)
    require(not os.path.lexists(record["artifact_parent"]), "artifact parent appeared before submit")
    require(not duplicates(record), "duplicate appeared before submit; no retry")
    result = subprocess.run(record["submit_argv"], capture_output=True, text=True)
    log_payload = (json.dumps(record["submit_argv"]) + "\n"
                   + result.stdout + result.stderr).encode()
    evidence.write_exclusive(log_path, log_payload)
    if result.returncode != 0:
        raise RuntimeError(f"submit failed; preserved {log_path}; no retry")
    match = re.search(r"submitted job ([0-9a-f]+)", result.stdout)
    if not match:
        raise RuntimeError(f"submit returned no job ID; preserved {log_path}; no retry")
    job = match.group(1)
    report = {
        "schema": "pod-oov-stage1-bbest-earlystop-submit-v1",
        "status": "SUBMITTED_ONCE",
        "job_id": job,
        "head": head,
        "worktree": str(WORKTREE),
        "profile": record["profile"],
        "run_tag": record["run_tag"],
        "description": record["description"],
        "artifact_parent": record["artifact_parent"],
        "checkpoint_out": record["checkpoint_out"],
        "cursor_contract": record["cursor_contract"],
        "endpoint_predeclared": record["endpoint_predeclared"],
        "launch_plan": file_ref(plan_path),
        "dress_report": file_ref(dress_path),
        "test_report": file_ref(test_path),
        "argv_preflight": file_ref(preflight_path),
        "plan_md": {"path": str(EVIDENCE / "plan.md"), "sha256": whole_plan_sha,
                    "frozen_sha256": frozen_sha},
        "independent_review": file_ref(review_path),
        "collector_script": file_ref(collector_path),
        "submit_script": file_ref(__file__),
        "submit_argv": record["submit_argv"],
        "submit_stdout": result.stdout,
        "submit_stderr": result.stderr,
        "submit_returncode": result.returncode,
        "submit_log": file_ref(log_path),
        "budget_raw": budget,
        "vibe_percent": vibe,
        "colab_cu_left": cu,
        "colab_active": active,
        "no_retry_or_provider_substitution": True,
        "training_only_no_od": True,
    }
    payload = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()
    evidence.write_exclusive(submit_path, payload)
    print(f"BBEST_SUBMIT_PASS job={job} report={submit_path} "
          f"sha256={hashlib.sha256(payload).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
