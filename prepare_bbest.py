#!/usr/bin/env python3
"""Prepare one exact B-best launch plan from local evidence; never submits."""

from datetime import datetime, timezone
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
BASE_HEAD = "99d0a738caf7c4cf70d85008b7ba7bbf781f7caf"
PACK = "/mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223"
VOCAB = ("/mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/"
         "candidate-amend2048-20261223/vocab.json")
sys.dont_write_bytecode = True
sys.path.insert(0, str(WORKTREE))
import rawlm_colab_run as runner  # noqa: E402
import rawlm_evidence as evidence  # noqa: E402
import rawlm_modal_volume as volume  # noqa: E402

EXPECTED_TRAIN = {
    2048: 1993677,
    4096: 4009246,
    6144: 6014057,
    8192: 7992326,
    10240: 9990707,
    12288: 11943541,
}
EXPECTED_VAL = 1955207


def duplicates(description, extra, artifact):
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
            if (job.get("desc") == description or job.get("extra") == extra
                    or artifact in raw):
                found.append(str(path))
    return sorted(set(found))


def main():
    os.umask(0o077)
    head = evidence.git_output(WORKTREE, "rev-parse", "HEAD")
    dirty = evidence.git_output(WORKTREE, "status", "--porcelain")
    if head == BASE_HEAD or dirty:
        raise RuntimeError(f"new clean committed HEAD required: {head}, dirty={dirty!r}")
    evidence.verify_clean_head(WORKTREE, head)

    authorities = {
        "implementation_sha256": (
            EVIDENCE / "IMPLEMENTATION.md",
            "2a4d81c3d11976369c5179c7f3d51c556ea63a29919e62a88fbbd8bb0d929c56"),
        "lead_directive_sha256": (
            EVIDENCE.parent / "lead-pod-oov-stage1-colab-directive-20261224.md",
            "bcbd305f4e298d3cdf3fc3aebc7335f0f42822b6defeb0e4db482fcc4850ac12"),
        "lead_amendment_sha256": (
            EVIDENCE.parent / "lead-stage2-pair-init-amendment-20261224.md",
            "48ab855917ca3fddcc07735041a4ce7615b0456bbb0f03cbd2e6a1535b0c4137"),
    }
    authority_report = {}
    for name, (path, expected) in authorities.items():
        actual = evidence.sha_file(path)[1]
        if actual != expected:
            raise RuntimeError(f"authority hash mismatch: {path}")
        authority_report[name] = {"path": str(path), "sha256": actual}
    authority = {name: value["sha256"] for name, value in authority_report.items()}

    source_files = {
        "init": (Path(runner.B_BEST_INIT_FROM), runner.B_BEST_INIT_SHA256),
        "init_periodic": (Path(runner.B_BEST_INIT_FROM).with_name("checkpoint-step00010240.bin"),
                          runner.B_BEST_INIT_SHA256),
        "collection": (Path("/home/carlid/dev/m5-rig/logs/"
                            "pod-oov-stage1-best131072-constant16384-0792f060-collection-20261224.json"),
                       "fb6a196be0d2f762c67a4ba9634edb8715fbc95c5636d5acb994f738f15f0623"),
        "raw_log": (POOL / "logs" / "0792f060.log",
                    "02151ea20354ec2a8e981cfcf0d343e0f6da3f858624c4dc6496732487a78730"),
        "done": (POOL / "done" / "0792f060.json",
                 "5b9b86c2bc006abd2d83c8608dfba3cd958c310422c62be396455f807ddd8aab"),
    }
    source_report = {}
    for name, (path, expected) in source_files.items():
        size, digest = evidence.sha_file(path)
        if digest != expected:
            raise RuntimeError(f"source identity mismatch: {path}")
        source_report[name] = {"path": str(path), "bytes": size, "sha256": digest}
    for name in ("init", "init_periodic"):
        actual_mode = os.lstat(source_files[name][0]).st_mode & 0o777
        if actual_mode != 0o600:
            raise RuntimeError(f"init mode mismatch: {name} mode={oct(actual_mode)}")
    if (source_report["init"]["bytes"] != 20965968
            or source_report["init"]["bytes"] != source_report["init_periodic"]["bytes"]
            or source_report["init"]["sha256"] != source_report["init_periodic"]["sha256"]):
        raise RuntimeError("init size or best/step byte identity mismatch")
    collection = evidence.load_json(source_files["collection"][0])
    if (collection["status"] != "PASS_TECHNICAL"
            or collection["best_local_step"] != 10240
            or collection["best_global_step"] != 141312
            or len(collection["checks"]) != 162
            or not all(collection["checks"].values())):
        raise RuntimeError("source strict collection is not the pinned 162/162 PASS")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    profile = runner.B_BEST_PROFILE
    run_tag = f"{profile}-{stamp}"
    artifact = Path(f"/home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-{profile}-{stamp}")
    checkpoint = artifact / "checkpoint.bin"
    description = (f"pod-oov: Stage1 Raw-LM PMC bbest141312 constant12288 "
                   f"earlystop2 seed44 Colab T4 FP32 {run_tag}")
    cfg = runner.RUN_PROFILES[profile]
    tokens = [
        "--rawlm", "--exec-timeout", str(int(cfg["exec_timeout"])),
        "--upload-chunk-mib", str(cfg["upload_chunk_mib"]),
        "--run-profile", profile, "--run-tag", run_tag,
        "--rawlm-pack", PACK, "--rawlm-vocab", VOCAB,
        "--checkpoint-out", str(checkpoint), "--init-from", cfg["init_from"],
        "--self-test", "--measure-vram", "--validate-pack", "--rawlm-skip-test",
        "--batch-size", str(cfg["batch_size"]), "--seq-len", str(cfg["seq_len"]),
        "--d-model", str(cfg["d_model"]), "--n-heads", str(cfg["n_heads"]),
        "--n-layers", str(cfg["n_layers"]), "--d-ff", str(cfg["d_ff"]),
        "--lr", str(cfg["lr"]), "--lr-final", str(cfg["lr_final"]),
        "--seed", str(cfg["seed"]), "--max-steps", str(cfg["max_steps"]),
        "--max-rows", str(cfg["max_rows"]), "--start-row", str(cfg["start_row"]),
        "--init-global-step", str(cfg["init_global_step"]),
        "--val-rows", str(cfg["val_rows"]), "--eval-every", str(cfg["eval_every"]),
        "--eval-batches", str(cfg["eval_batches"]), "--log-every", str(cfg["log_every"]),
        "--save-every", str(cfg["save_every"]), "--unique-checkpoints",
        "--early-stop-patience", str(cfg["early_stop_patience"]),
        "--init-best-val-nll", str(cfg["init_best_val_nll"]),
        "--vram-cap-mb", str(int(cfg["vram_cap_mb"])),
    ]
    extra = shlex.join(tokens)
    args = runner.build_parser().parse_args(
        ["--gpu", "T4", "--time-budget", str(cfg["time_budget"])] + tokens)
    runner.validate_inputs(args)
    init_record = runner.validate_continuation_init(args)
    if init_record != {"init_local_step": 10240, "init_global_step": 141312,
                       "cursor_start": 141312}:
        raise RuntimeError(f"B-best init cursor mismatch: {init_record}")
    entries, _, _ = volume.build_input_manifest(args)
    if len(entries) != 11 or sum(item["bytes"] for item in entries) != 787004116:
        raise RuntimeError("pinned input manifest count/bytes mismatch")
    max_train, max_val = volume.expected_run_positions(args)
    actual_train = {}
    for steps in range(cfg["eval_every"], cfg["max_steps"] + 1, cfg["eval_every"]):
        train_positions, val_positions = volume.expected_run_positions(args, steps)
        if val_positions != EXPECTED_VAL or train_positions != EXPECTED_TRAIN[steps]:
            raise RuntimeError(f"actual position table mismatch at {steps}")
        actual_train[str(steps)] = train_positions
    if max_train != EXPECTED_TRAIN[cfg["max_steps"]] or max_val != EXPECTED_VAL:
        raise RuntimeError("maximum position table mismatch")
    command = runner.build_run_command(args)
    command_sha = hashlib.sha256(command.encode()).hexdigest()
    duplicate_jobs = duplicates(description, extra, str(artifact))
    if duplicate_jobs or os.path.lexists(artifact):
        raise RuntimeError(f"unique run collision: {duplicate_jobs}, artifact={artifact}")
    submit_argv = [
        "python3", str(POOL / "pool.py"), "submit", "--worktree", str(WORKTREE),
        "--desc", description, "--provider", "colab", "--gpu", "T4",
        "--time-budget", "3600", "--extra", extra,
    ]
    cursor_contract = {
        "init_local_step": 10240,
        "init_global_step": 141312,
        "cursor_start": 141312,
        "max_new_local_steps": 12288,
        "max_cursor_end": 153600,
        "max_global_step_end": 153600,
        "checkpoint_header_step_semantics": (
            "local to each producing run; an init-origin best retains the init header"),
        "actual_rule": ("cursor_end=cursor_start+actual_new_local_steps*batch_size; "
                        "global_step_end=init_global_step+actual_new_local_steps"),
    }
    early_stop = {
        "patience": 2,
        "eval_every": 2048,
        "max_steps": 12288,
        "eval_count": 6,
        "minimum_improvement": "strictly greater than 0; exact ties do not improve",
        "init_best_val_nll": runner.B_BEST_INIT_VAL_NLL,
        "allowed_stop_reasons": ["patience", "max_steps"],
        "stop_priority": "patience wins on the max-step eval; otherwise max_steps",
    }
    endpoint = {
        "target": "best val NLL < 4.678250118 (descriptive only)",
        "metrics": ["best val NLL", "final/stop val NLL", "eval upticks"],
        "best_checkpoint_rule": "Only checkpoint-best.bin is eligible as a future init",
        "claim_limit": "descriptive only; no lift, quality, or promotion claim",
    }
    record = {
        "profile": profile,
        "run_tag": run_tag,
        "description": description,
        "artifact_parent": str(artifact),
        "artifact_parent_absent": True,
        "checkpoint_out": str(checkpoint),
        "extra": extra,
        "extra_sha256": hashlib.sha256(extra.encode()).hexdigest(),
        "submit_argv": submit_argv,
        "remote_command": command,
        "remote_command_sha256": command_sha,
        "expected_max_train_positions": max_train,
        "expected_val_positions": max_val,
        "expected_actual_train_positions": actual_train,
        "input_manifest": entries,
        "input_manifest_files": len(entries),
        "input_manifest_bytes": sum(item["bytes"] for item in entries),
        "duplicates": duplicate_jobs,
        "cursor_contract": cursor_contract,
        "early_stop": early_stop,
        "endpoint_predeclared": endpoint,
    }
    plan = {
        "schema": "pod-oov-stage1-bbest-earlystop-launch-plan-v1",
        "status": "READY_FOR_EXACT_ARGV_PREFLIGHT",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "head": head,
        "base_head": BASE_HEAD,
        "worktree": str(WORKTREE),
        "clean_head_verified": True,
        "provider": "colab",
        "gpu": "T4",
        "time_budget_seconds": 3600,
        "exec_timeout_seconds": 5400,
        "training_only_no_od": True,
        "matched_fresh_optimizer": True,
        "no_retry_or_provider_substitution": True,
        "covering_data_holds": [],
        "budget_gate": "Parent refreshes Colab CU and hold gates immediately before one submit",
        "authority": authority,
        "profiles": [record],
    }
    plan_path = EVIDENCE / "launch-plan.json"
    payload = (json.dumps(plan, indent=2, sort_keys=True) + "\n").encode()
    evidence.write_exclusive(plan_path, payload)
    prepare_report = {
        "schema": "pod-oov-stage1-bbest-earlystop-prepare-v1",
        "status": "PASS",
        "head": head,
        "worktree": str(WORKTREE),
        "clean_head_verified": True,
        "authority": authority_report,
        "source": source_report,
        "source_collection_checks": len(collection["checks"]),
        "launch_plan": {"path": str(plan_path), "sha256": evidence.sha_bytes(payload)},
        "prepare_script": {
            "path": str(Path(__file__).resolve()),
            "sha256": evidence.sha_file(__file__)[1],
        },
        "profile": profile,
        "run_tag": run_tag,
        "artifact_parent": str(artifact),
        "artifact_parent_absent": True,
        "duplicates": duplicate_jobs,
        "remote_command_sha256": command_sha,
        "extra_sha256": record["extra_sha256"],
        "expected_max_train_positions": max_train,
        "expected_val_positions": max_val,
        "expected_actual_train_positions": actual_train,
        "pool_submit_executed": False,
        "gpu_or_modal_used": False,
        "external_budget_refresh": False,
    }
    report_path = EVIDENCE / "prepare-report.json"
    report_payload = (json.dumps(prepare_report, indent=2, sort_keys=True) + "\n").encode()
    evidence.write_exclusive(report_path, report_payload)
    print(f"BBEST_PREPARE_PASS head={head} profile={profile} run_tag={run_tag}")
    print(f"LAUNCH_PLAN path={plan_path} sha256={evidence.sha_bytes(payload)}")
    print(f"PREPARE_REPORT path={report_path} sha256={evidence.sha_bytes(report_payload)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
