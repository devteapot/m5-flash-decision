#!/usr/bin/env python3
"""Strict aggregate-only collection for the B-best early-stop Colab run.

The child must not execute this script. A parent runs it with
--parent-authorized only after a real submit and independent review.
"""

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

EVIDENCE = Path("/home/carlid/dev/m5-rig/private/pod-oov-stage1-bbest-earlystop-20261224")
WORKTREE = Path("/home/carlid/dev/m5-rig/wt/pod-oov-stage1-bbest-earlystop-20261224")
POOL = Path("/home/carlid/dev/m5-flash-decision/pool")
sys.dont_write_bytecode = True
sys.path.insert(0, str(WORKTREE))
import rawlm_colab_run as runner  # noqa: E402
import rawlm_early_stop_collect as actual  # noqa: E402
import rawlm_evidence as evidence  # noqa: E402
import rawlm_modal_volume as volume  # noqa: E402

IMPLEMENTATION_SHA = "2a4d81c3d11976369c5179c7f3d51c556ea63a29919e62a88fbbd8bb0d929c56"
LEAD_DIRECTIVE_SHA = "bcbd305f4e298d3cdf3fc3aebc7335f0f42822b6defeb0e4db482fcc4850ac12"
LEAD_AMENDMENT_SHA = "48ab855917ca3fddcc07735041a4ce7615b0456bbb0f03cbd2e6a1535b0c4137"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-authorized", action="store_true")
    args_cli = parser.parse_args()
    if not args_cli.parent_authorized:
        parser.error("child execution is forbidden; parent authorization is required")
    os.umask(0o077)

    plan_path = EVIDENCE / "launch-plan.json"
    dress_path = EVIDENCE / "dress-report.json"
    test_path = EVIDENCE / "test-report.json"
    preflight_path = EVIDENCE / "bbest-argv-preflight.json"
    submit_path = EVIDENCE / "bbest-submit.json"
    freeze_path = EVIDENCE / "plan-freeze.json"
    initial_freeze_path = EVIDENCE / "preflight-freeze.json"
    review_path = EVIDENCE / "independent-review.md"
    plan = evidence.load_json(plan_path)
    dress = evidence.load_json(dress_path)
    tests = evidence.load_json(test_path)
    preflight = evidence.load_json(preflight_path)
    submit = evidence.load_json(submit_path)
    freeze = evidence.load_json(freeze_path)
    initial_freeze = evidence.load_json(initial_freeze_path)
    if len(plan["profiles"]) != 1:
        raise RuntimeError("exactly one B-best profile is required")
    record = plan["profiles"][0]
    head = plan["head"]
    job = submit["job_id"]
    done_path = POOL / "done" / f"{job}.json"
    log_path = POOL / "logs" / f"{job}.log"
    done = evidence.load_json(done_path)
    log_bytes = log_path.read_bytes()
    lines = log_bytes.decode("utf-8").splitlines()
    checks = {}

    def require(name, condition):
        if not condition:
            raise RuntimeError(f"collection gate failed: {name}")
        checks[name] = True

    def one(prefix):
        found = [line for line in lines if line.startswith(prefix)]
        require(f"single marker {prefix}", len(found) == 1)
        return found[0]

    def file_ref(path):
        return {"path": str(path), "sha256": evidence.sha_file(path)[1]}

    for path in (plan_path, dress_path, test_path, preflight_path, submit_path,
                 freeze_path, initial_freeze_path, review_path, done_path, log_path):
        require(f"private file mode {path.name}", actual.mode(path) == 0o600)
    require("private evidence root mode", actual.mode(EVIDENCE) == 0o700)
    require("clean exact HEAD", evidence.verify_clean_head(WORKTREE, head) == head
            and plan["worktree"] == str(WORKTREE))
    frozen_sha = evidence.sha_bytes(evidence.frozen_plan_bytes(EVIDENCE / "plan.md"))
    whole_plan_sha = evidence.sha_file(EVIDENCE / "plan.md")[1]
    require("final plan freeze", freeze["status"] == "FROZEN" and freeze["head"] == head
            and freeze["frozen_plan_sha256"] == frozen_sha
            and freeze["plan_md_sha256"] == whole_plan_sha
            and freeze["preflight_report"]["sha256"] == evidence.sha_file(preflight_path)[1]
            and freeze["test_report"]["sha256"] == evidence.sha_file(test_path)[1]
            and freeze["dress_report"]["sha256"] == evidence.sha_file(dress_path)[1])
    require("initial preflight freeze", initial_freeze["status"] == "FROZEN_FOR_PREFLIGHT"
            and initial_freeze["head"] == head
            and initial_freeze["frozen_plan_sha256"] == frozen_sha)
    for key, path in (
            ("launch_plan_sha256", plan_path),
            ("prepare_report_sha256", EVIDENCE / "prepare-report.json"),
            ("test_report_sha256", test_path),
            ("dress_report_sha256", dress_path),
            ("collector_script_sha256", Path(__file__)),
            ("submit_script_sha256", EVIDENCE / "submit_bbest.py"),
            ("preflight_script_sha256", EVIDENCE / "preflight_bbest.py"),
            ("test_runner_script_sha256", EVIDENCE / "run_tests_bbest.py"),
            ("dress_script_sha256", EVIDENCE / "dress_bbest.py"),
            ("prepare_script_sha256", EVIDENCE / "prepare_bbest.py"),
            ("freeze_script_sha256", EVIDENCE / "freeze_bbest.py")):
        require(f"frozen evidence unchanged {key}",
                initial_freeze[key] == evidence.sha_file(path)[1])
    review = review_path.read_text(encoding="utf-8")
    require("independent review GO", re.search(r"(?m)^STATUS: GO$", review) is not None
            and head in review and whole_plan_sha in review
            and submit["independent_review"]["sha256"] == evidence.sha_file(review_path)[1])

    require("submit once identity", submit["status"] == "SUBMITTED_ONCE"
            and submit["job_id"] == job and submit["head"] == head
            and submit["worktree"] == str(WORKTREE))
    require("submit no retry/OD", submit["no_retry_or_provider_substitution"] is True
            and submit["training_only_no_od"] is True)
    require("submit evidence pins",
            submit["launch_plan"]["sha256"] == evidence.sha_file(plan_path)[1]
            and submit["dress_report"]["sha256"] == evidence.sha_file(dress_path)[1]
            and submit["test_report"]["sha256"] == evidence.sha_file(test_path)[1]
            and submit["argv_preflight"]["sha256"] == evidence.sha_file(preflight_path)[1]
            and submit["plan_md"]["frozen_sha256"] == frozen_sha
            and submit["plan_md"]["sha256"] == whole_plan_sha)
    require("submit cursor/endpoint identity",
            submit["cursor_contract"] == record["cursor_contract"]
            and submit["endpoint_predeclared"] == record["endpoint_predeclared"])
    require("preflight PASS", preflight["status"] == "PASS" and preflight["returncode"] == 0
            and preflight["parsed"]["status"] == "PASS")
    expected_preflight_argv = [
        "/home/carlid/dev/m5-rig/rig-argv-preflight", "--worktree", str(WORKTREE),
        "--provider", "colab", "--extra", record["extra"],
    ]
    require("preflight exact argv/head", preflight["argv"] == expected_preflight_argv
            and preflight["extra"] == record["extra"] == done["extra"]
            and preflight["head"] == head and preflight["worktree"] == str(WORKTREE)
            and preflight["launch_plan_sha256"] == evidence.sha_file(plan_path)[1]
            and preflight["remote_command_sha256"] == record["remote_command_sha256"]
            and preflight["plan_md_frozen_sha256"] == frozen_sha
            and preflight["test_report"]["sha256"] == evidence.sha_file(test_path)[1]
            and preflight["dress_report"]["sha256"] == evidence.sha_file(dress_path)[1])
    require("preflight script pins",
            preflight["collector_script"]["sha256"] == evidence.sha_file(__file__)[1]
            and preflight["submit_script"]["sha256"] == evidence.sha_file(EVIDENCE / "submit_bbest.py")[1]
            and preflight["preflight_script"]["sha256"]
            == evidence.sha_file(EVIDENCE / "preflight_bbest.py")[1])
    validation = preflight["profile_validation"]
    require("preflight semantic validation", validation["status"] == "PASS"
            and validation["init_record"] == {
                "init_local_step": 10240, "init_global_step": 141312, "cursor_start": 141312,
            }
            and validation["input_manifest_files"] == 11
            and validation["input_manifest_bytes"] == 787004116
            and validation["expected_max_train_positions"] == record["expected_max_train_positions"]
            and validation["expected_val_positions"] == record["expected_val_positions"]
            and validation["expected_actual_train_positions"]
            == record["expected_actual_train_positions"]
            and validation["artifact_parent_absent"] and validation["duplicates"] == []
            and validation["unique_submit_argv_verified"]
            and validation["local_semantics_only"]
            and not preflight["pool_submit_executed"] and not preflight["gpu_or_modal_used"])

    require("launch identity", plan["schema"] == "pod-oov-stage1-bbest-earlystop-launch-plan-v1"
            and plan["status"] == "READY_FOR_EXACT_ARGV_PREFLIGHT"
            and plan["worktree"] == str(WORKTREE) and plan["provider"] == "colab"
            and plan["gpu"] == "T4" and plan["time_budget_seconds"] == 3600
            and plan["exec_timeout_seconds"] == 5400 and plan["clean_head_verified"]
            and plan["matched_fresh_optimizer"] and plan["no_retry_or_provider_substitution"]
            and plan["training_only_no_od"] and plan["covering_data_holds"] == [])
    require("authority identity", plan["authority"] == {
        "implementation_sha256": IMPLEMENTATION_SHA,
        "lead_directive_sha256": LEAD_DIRECTIVE_SHA,
        "lead_amendment_sha256": LEAD_AMENDMENT_SHA,
    })
    require("launch plan profile identity", record["profile"] == runner.B_BEST_PROFILE
            and record["profile"] == submit["profile"]
            and record["run_tag"] == submit["run_tag"]
            and record["extra"] == done["extra"]
            and record["artifact_parent"] == submit["artifact_parent"]
            and record["duplicates"] == []
            and record["input_manifest_files"] == 11
            and record["input_manifest_bytes"] == 787004116)
    require("predeclared early-stop rule", record["early_stop"] == {
        "patience": 2, "eval_every": 2048, "max_steps": 12288, "eval_count": 6,
        "minimum_improvement": "strictly greater than 0; exact ties do not improve",
        "init_best_val_nll": runner.B_BEST_INIT_VAL_NLL,
        "allowed_stop_reasons": ["patience", "max_steps"],
        "stop_priority": "patience wins on the max-step eval; otherwise max_steps",
    })

    dress_records = [item for item in dress["profiles"] if item["profile"] == record["profile"]]
    require("dress profile identity", len(dress_records) == 1)
    dress_record = dress_records[0]
    require("dress PASS identity", dress["status"] == "PASS" and dress["head"] == head
            and dress_record["status"] == "PASS" and dress_record["head"] == head
            and dress_record["network_uploads"] == 0
            and dress_record["gpu_or_colab_session_used"] is False
            and dress_record["remote_command_sha256"] == record["remote_command_sha256"]
            and dress_record["input_manifest_files"] == 11
            and dress_record["input_manifest_bytes"] == 787004116
            and dress_record["full_size"] is True
            and dress_record["chunk_assembly_cleanup"] is True
            and dress_record["early_stop_log_collection_fixtures"] == "PASS"
            and dress_record["artifact_parent_absent"] is True
            and dress_record["temp_cleanup_verified"] is True)
    require("test report identity", tests["status"] == "PASS" and tests["head"] == head
            and tests["worktree"] == str(WORKTREE) and tests["all_tests_pass"] is True
            and tests["skip_count"] == 0 and tests["real_bbest_header_test"] == "PASS"
            and tests["total_test_count"] == 68 and len(tests["tests"]) > 0
            and all(item["status"] == "PASS" and item["count"] > 0 and item["skips"] == 0
                    for item in tests["tests"]))

    require("done identity", done["id"] == job and done["provider"] == "colab"
            and done["gpu"] == "T4" and done["worker"] in ("colab-1", "colab-2")
            and done["commit"] == head[:7] and done["worktree"] == str(WORKTREE)
            and done["desc"] == submit["description"] and done["extra"] == record["extra"]
            and done["time_budget"] == 3600.0)
    require("done success", done["local_exit"] == 0 and done["metrics"]["exit_code"] == 0
            and done["elapsed_sec"] <= 3600)
    require("done extra SHA", evidence.sha_bytes(done["extra"].encode())
            == record["extra_sha256"] == preflight["extra_sha256"])

    args = runner.build_parser().parse_args(
        shlex.split(done["extra"]) + ["--gpu", "T4", "--time-budget", str(done["time_budget"])])
    runner.validate_run_profile(args)
    init_record = runner.validate_continuation_init(args)
    require("pinned local/global init", init_record == {
        "init_local_step": 10240, "init_global_step": 141312, "cursor_start": 141312,
    })
    checks["pinned profile and init"] = True
    require("run tag markers", one("RAWLM_RUN_PROFILE=") == f"RAWLM_RUN_PROFILE={record['profile']}"
            and one("RAWLM_RUN_TAG=") == f"RAWLM_RUN_TAG={record['run_tag']}")
    details = runner.early_stop_log_details(lines, args)
    actual_steps = details["actual_steps"]
    require("done actual stop identity", done["metrics"]["num_steps"] == actual_steps
            and done["metrics"]["val_nll"] == details["final_val_nll"])
    require("global/local cursor markers",
            one("init_global_step: ") == "init_global_step: 141312"
            and one("init_local_step: ") == "init_local_step: 10240"
            and one("cursor_start: ") == "cursor_start: 141312"
            and one("cursor_end: ") == f"cursor_end: {details['cursor_end']}"
            and one("global_step_end: ") == f"global_step_end: {details['stop_global_step']}")
    command = runner.build_run_command(args)
    require("remote command identity",
            evidence.sha_bytes(command.encode()) == record["remote_command_sha256"]
            == preflight["remote_command_sha256"]
            and [line[len("running: "):] for line in lines if line.startswith("running: ")] == [command])

    entries, _, _ = volume.build_input_manifest(args)
    require("input manifest exact", entries == record["input_manifest"] and len(entries) == 11
            and sum(item["bytes"] for item in entries) == 787004116)
    for entry in entries:
        path = Path(entry["local"])
        require(f"input regular/mode {path.name}", path.is_file() and not path.is_symlink()
                and actual.mode(path) == 0o600)
        require(f"input identity {path.name}", actual.sha_file(path)
                == (entry["bytes"], entry["sha256"]))
    runner.check_dataset_permissions(Path(args.rawlm_pack), True)
    runner.check_dataset_permissions(Path(args.rawlm_vocab), False)
    checks["dataset permissions"] = True
    require("local/remote input markers",
            one("RAWLM_INPUT_VERIFY_PASS ") == "RAWLM_INPUT_VERIFY_PASS files=11 bytes=787004116"
            and one("REMOTE_INPUT_VERIFY_PASS ") == "REMOTE_INPUT_VERIFY_PASS files=11 bytes=787004116")
    require("genuine Colab/T4", lines.count("[colab] Session READY.") == 1
            and any("creating Colab session 'pool-" + job + "'" in line for line in lines)
            and lines.count("REMOTE_GPU_VERIFY_PASS name=Tesla T4") == 1)
    require("remote self test/exit/stop", sum(line.startswith("SELF_TEST_PASS ") for line in lines) == 1
            and lines.count("=== REMOTE EXIT: 0 ===") == 1
            and lines[-1] == f"stopping session 'pool-{job}'")

    chunk_marker = one("RAWLM_CHUNKED_UPLOAD_PASS ")
    match = re.fullmatch(
        r"RAWLM_CHUNKED_UPLOAD_PASS chunks=(\d+) bytes=(\d+) sha256=([0-9a-f]{64}) chunk_bytes=(\d+)",
        chunk_marker)
    require("chunk marker shape", match is not None)
    chunks, tarball_bytes, tarball_sha, chunk_bytes = match.groups()
    chunks, tarball_bytes, chunk_bytes = int(chunks), int(tarball_bytes), int(chunk_bytes)
    require("chunk bounds and full-size dress identity", chunks == dress_record["chunks"]
            and chunk_bytes == dress_record["chunk_bytes"] == 33554432
            and 0 < chunk_bytes <= 48 * 1024 * 1024
            and 0 < tarball_bytes <= chunks * chunk_bytes)
    upload_re = re.compile(
        r"RAWLM_UPLOAD_PASS label=(\S+) bytes=(\d+) sha256=([0-9a-f]{64}) remote=(\S+)")
    uploads = [match.groups() for line in lines if (match := upload_re.fullmatch(line))]
    require("upload labels/count", [item[0] for item in uploads]
            == [f"chunk-{index:03d}" for index in range(chunks)] + ["assembler"])
    require("upload stdout/stderr capture",
            all(lines.count(f"RAWLM_UPLOAD_STDOUT label={item[0]}") == 1 for item in uploads)
            and not any(line.startswith("RAWLM_UPLOAD_STDERR") for line in lines))
    chunk_uploads = uploads[:chunks]
    require("chunk sizes/total", all(0 < int(item[1]) <= chunk_bytes for item in chunk_uploads)
            and all(int(item[1]) == chunk_bytes for item in chunk_uploads[:-1])
            and sum(int(item[1]) for item in chunk_uploads) == tarball_bytes)
    require("assembly identity/cleanup",
            one("REMOTE_TARBALL_ASSEMBLY_PASS ") == f"REMOTE_TARBALL_ASSEMBLY_PASS chunks={chunks} bytes={tarball_bytes} sha256={tarball_sha}"
            and one("REMOTE_TARBALL_PART_CLEANUP_PASS ") == f"REMOTE_TARBALL_PART_CLEANUP_PASS chunks={chunks}"
            and one("REMOTE_ASSEMBLER_CLEANUP_PASS") == "REMOTE_ASSEMBLER_CLEANUP_PASS")

    train_lengths = volume._read_lengths(args.rawlm_pack, "train", args.max_rows)
    val_lengths = volume._read_lengths(args.rawlm_pack, "val", args.val_rows)
    max_train, max_val = volume.expected_run_positions(args)
    require("maximum position pins", max_train == record["expected_max_train_positions"]
            and max_val == record["expected_val_positions"] == 1955207)
    expected_train, expected_val = volume.expected_run_positions(args, actual_steps)
    require("actual position predeclared table",
            record["expected_actual_train_positions"][str(actual_steps)] == expected_train
            and expected_val == max_val)
    validation_lines = lines + ["REMOTE_EXIT_CODE=0"]
    with contextlib.redirect_stdout(io.StringIO()):
        volume.validate_run_log(validation_lines, args, expected_train, expected_val)
        records, expected_steps = runner.validate_checkpoint_manifest(validation_lines, args)
    checks["independent run/log and checkpoint validators"] = True
    coverage = actual.validate_actual_coverage(
        lines, args, train_lengths, val_lengths, expected_train, expected_val,
        checkpoint_count=len(records))
    checks["strict actual coverage and markers"] = True
    require("strict actual eval and stop identity", coverage["actual_steps"] == actual_steps
            and coverage["stop_reason"] == details["stop_reason"]
            and coverage["best_val_nll"] == details["best"]["val_lm_nll"]
            and coverage["final_val_nll"] == details["final_val_nll"])

    artifact_report = actual.validate_checkpoint_artifacts(
        lines, args, details, records, expected_steps, record["artifact_parent"], args.init_from)
    checks["strict actual checkpoint identity/mode/header"] = True
    require("best/final selection and future init",
            details["best"]["val_lm_nll"] <= details["final_val_nll"]
            and artifact_report["future_init"]["eligible_path"]
            == str(Path(record["artifact_parent"]) / "checkpoint-best.bin")
            and artifact_report["future_init"]["final_checkpoint_eligible"] is False)
    init_spec = runner.continuation_init_spec(args)
    init_path = Path(args.init_from)
    require("init preserved", actual.sha_file(init_path)
            == (init_spec["bytes"], init_spec["sha256"]) and actual.mode(init_path) == 0o600)
    require("init best/step byte identity", actual.sha_file(init_path)
            == actual.sha_file(init_path.with_name("checkpoint-step00010240.bin")))

    budget = subprocess.check_output(
        ["/home/carlid/dev/m5-rig/rig-budget", "--refresh"], text=True)
    vibe = int(re.search(r"Vibe Usage: (\d+)%", budget).group(1))
    cu = float(re.search(r"Colab: ([0-9.]+) CU left", budget).group(1))
    require("collection budget safety", vibe < 50 and cu > 10 and "billed=$0.00" in budget)

    report = {
        "schema": "pod-oov-stage1-bbest-earlystop-strict-collection-v1",
        "aggregate_only": True,
        "status": "PASS_TECHNICAL",
        "job_id": job,
        "head": head,
        "provider": "colab",
        "gpu": "T4",
        "profile": record["profile"],
        "run_tag": record["run_tag"],
        "done_record": file_ref(done_path),
        "log": {"path": str(log_path), "sha256": evidence.sha_bytes(log_bytes)},
        "submit_report": file_ref(submit_path),
        "preflight_report": file_ref(preflight_path),
        "test_report": file_ref(test_path),
        "dress_report": file_ref(dress_path),
        "launch_plan": file_ref(plan_path),
        "plan_md": {"path": str(EVIDENCE / "plan.md"), "sha256": whole_plan_sha,
                    "frozen_sha256": frozen_sha},
        "independent_review": file_ref(review_path),
        "collector_script": file_ref(__file__),
        "metrics": done["metrics"],
        "elapsed_sec": done["elapsed_sec"],
        "positions": {
            "train": expected_train, "val": expected_val,
            "maximum_train": max_train, "maximum_val": max_val,
            "rows": coverage["rows"],
            "global_step_start": coverage["global_step_start"],
            "global_step_end": coverage["global_step_end"],
            "cursor_start": coverage["cursor_start"], "cursor_end": coverage["cursor_end"],
            "per_logged_step_exact": True,
        },
        "cursor_contract": {
            **record["cursor_contract"],
            "actual_new_local_steps": actual_steps,
            "actual_cursor_end": details["cursor_end"],
            "actual_global_step_end": details["stop_global_step"],
            "actual_markers_verified": True,
        },
        "early_stop": {
            **record["early_stop"],
            "actual_stop_reason": details["stop_reason"],
            "actual_stop_step": actual_steps,
            "actual_stop_global_step": details["stop_global_step"],
            "consecutive_non_improving": details["consecutive_non_improving"],
            "actual_eval_count": len(details["evals"]),
        },
        "init_checkpoint": {
            "path": args.init_from, "sha256": init_spec["sha256"],
            "local_step": init_spec["local_step"], "global_step": init_spec["global_step"],
            "best_val_nll": init_spec["best_val_nll"],
        },
        "lr_schedule": coverage["lr_schedule"], "lr_markers": coverage["lr_markers"],
        "evals": [{"local_step": step, "global_step": args.init_global_step + step,
                   "val_lm_nll": nll} for step, nll in details["evals"]],
        "best_checkpoint": details["best"],
        "final_checkpoint": {"path": str(Path(record["artifact_parent"]) / "checkpoint.bin"),
                             "local_step": actual_steps,
                             "global_step": details["stop_global_step"],
                             "val_lm_nll": details["final_val_nll"]},
        "upticks": coverage["upticks"],
        "checkpoints": artifact_report["checkpoints"],
        "best_final_byte_identity": artifact_report["best_final_byte_identity"],
        "expected_best_final_byte_identity": artifact_report["expected_best_final_byte_identity"],
        "future_init": artifact_report["future_init"],
        "endpoint": {
            "target": "best val NLL < 4.678250118 (descriptive only)",
            "target_met": details["best"]["val_lm_nll"] < runner.B_BEST_INIT_VAL_NLL,
            "best_val_nll": details["best"]["val_lm_nll"],
            "final_stop_val_nll": details["final_val_nll"],
            "upticks": coverage["upticks"], "descriptive_only": True,
        },
        "upload": {
            "chunks": chunks, "chunk_bytes": chunk_bytes,
            "tarball_bytes": tarball_bytes, "tarball_sha256": tarball_sha,
            "dress_tarball_bytes": dress_record["tarball_bytes"],
            "dress_tarball_sha256": dress_record["tarball_sha256"],
            "byte_identity_to_dress": tarball_bytes == dress_record["tarball_bytes"]
            and tarball_sha == dress_record["tarball_sha256"],
            "note": "Gzip/tar metadata may differ; pinned inputs, clean HEAD, exact command, chunk bounds, assembly and cleanup are authoritative.",
        },
        "checks": checks, "budget_raw": budget,
        "additional_jobs_submitted": False, "retry_or_provider_substitution": False,
        "od_training_or_evaluation": False, "quality_or_promotion_claim": False,
        "claim_limit": "Technical Stage-1 continuation only; descriptive best/final metrics; no OD, lift, quality, or promotion claim.",
    }
    encoded = (json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()
    private_out = EVIDENCE / "bbest-collection.json"
    lead_out = Path("/home/carlid/dev/m5-rig/logs") / (
        f"pod-oov-stage1-{record['profile']}-{job}-collection-20261224.json")
    evidence.write_exclusive(private_out, encoded)
    evidence.write_exclusive(lead_out, encoded)
    print(f"BBEST_COLLECTION_PASS job={job} checks={len(checks)} "
          f"best={details['best']['header_step']} stop={actual_steps} "
          f"report={lead_out} sha256={evidence.sha_bytes(encoded)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
