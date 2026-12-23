#!/usr/bin/env python3
"""Bind the pinned BF16 Modal runner to lead envelope afbaf18a.

The pinned runner and remote wire format remain byte-identical. This adapter
adds the new integration-HEAD, matrix, artifact-root, and $0.50 submission
checks. It does not grant a provider GO by itself.
"""
from __future__ import annotations

import copy
import importlib.util
import math
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
REPO = Path("/home/carlid/dev/m5-rig")
ARTIFACT_ROOT = Path("/mnt/ssd/m5-datasets/pod-arch-l4-integration")
ENVELOPE_PATH = REPO / "logs/lead-l4-envelope-20261223.json"
ENVELOPE_SHA = "afbaf18a086cfd9f6da4b05126f8a734b3cc9473fd313c6770df1c446d70bb53"
BASE_HEAD = "1d06297fceb0191fb2cbe6a3d41bae001a9efbe2"
MODIFIED_FILE_PINS = {
    "docs/legacy-policy.md": "6eb68f19f58de3ca3c4080712e0bff7f7e037c271106cd492e6d727b96694379",
    "tools/legacy_scan.py": "76c5827fd8994fe2264bc413f48c91ddb2ff2f1fc7097cd56020a4ff01a34a7e",
    "tools/test_legacy_scan.py": "ad22cfd6c18bf3fc150cc4f3d6b3ddc25bb45e37fc6b0edd9dd30c0e2d247efa",
}
BF16_SOURCE_HEAD = "7dad3004054d9de141b275416970ba6c341c403e"
L4_SOURCE_HEAD = "3c4a8edc123cae96b3d28a23a3b0a0f60236e0c2"
RAWLM_SOURCE_HEAD = "06b1d18e2573c8f6650c55da0d8b45ceaff8e3a1"
ADAPTER_REL = "tools/bf16_l4_envelope_adapter.py"
ADAPTER_TEST_REL = "tools/test_bf16_l4_envelope_adapter.py"
PREPARE_REL = "tools/l4_integration_prepare.py"
PREPARE_TEST_REL = "tools/test_l4_integration_prepare.py"
PINNED_RUNNER_REL = "tools/bf16_modal_l4_run.py"
PINNED_RUNNER_SHA = "ae1f89bacc2096b82cad0c3784114e62517447d68f4987e2b0e19b41eab00828"
SUBMISSION_USD_CAP = 0.50
TRACK_USD_CAP = 3.00
MAX_SUBMISSIONS = 6
REFERENCE_META_SHA = "1484d297ba76b43f433c46823b931430a8652d29e23d12ea2406d0146de34a9a"
REFERENCE_VOCAB_SHA = "655e7d9c533da5c62dd4f8ecb80b103c750fbfc36322d76786463fbf92ae0d45"
ROLE_IMAGE_SHA = "515b681a487fef0fa1f47c606f528b117a8ae39fe5d804593f9d9bb2b1a36216"
HEX64 = re.compile(r"[0-9a-f]{64}")

BF16_PORTED_RELS = (
    "docs/research/bf16-exact-mangled-matcher-proposal-ab63c0c4.md",
    "tools/bf16_capped_modal_run.pinned-794a365c.py",
    "tools/bf16_exact_mangled_matcher.py",
    "tools/bf16_matched_driver.py",
    "tools/bf16_modal_accounting.py",
    "tools/bf16_modal_l4_run.py",
    "tools/bf16_modal_remote.py",
    "tools/bf16_stage0/driver_stub.py",
    "tools/bf16_stage0/include/cuda_bf16.h",
    "tools/bf16_stage0/include/mma.h",
    "tools/bf16_stage0/model_cpu_test.cpp",
    "tools/bf16_stage0/run_model_tests.py",
    "tools/bf16_stage0/test_driver.py",
    "tools/test_bf16_exact_mangled_matcher.py",
    "tools/test_bf16_modal_accounting.py",
    "tools/test_bf16_modal_l4_run.py",
)
RAWLM_PORTED_RELS = (
    "docs/research/pod-oov-stage1-rawlm-data-path-prereg-20261223.json",
    "docs/research/pod-oov-stage1-rawlm-data-path-prereg-20261223.md",
    "tools/pod_oov_rawlm_data_path.py",
    "tools/pod_oov_rawlm_data_path_runner.py",
    "tools/test_pod_oov_rawlm_data_path.py",
)
L4_PORTED_RELS = (
    "docs/research/l4-sm89-infer-probe-20261223.md",
    "tools/l4_sm89_cpu_tool.cpp",
    "tools/l4_sm89_infer_run.py",
    "tools/l4_sm89_make_synthetic.py",
    "tools/l4_sm89_modal_run.py",
    "tools/test_l4_sm89.py",
    "tools/test_l4_sm89_modal.py",
)
L4_MODIFIED_RELS = frozenset((
    "tools/l4_sm89_modal_run.py", "tools/test_l4_sm89_modal.py",
))
L4_UNCHANGED_RELS = tuple(rel for rel in L4_PORTED_RELS
                          if rel not in L4_MODIFIED_RELS)
NEW_RELS = (ADAPTER_REL, ADAPTER_TEST_REL, PREPARE_REL, PREPARE_TEST_REL)
EXPECTED_MODIFIED = frozenset((
    "docs/legacy-policy.md", "tools/legacy_scan.py", "tools/test_legacy_scan.py",
))
EXPECTED_ADDED = frozenset((
    *BF16_PORTED_RELS, *RAWLM_PORTED_RELS, *L4_PORTED_RELS, *NEW_RELS,
))
SOURCE_PINS = {
    "tools/bf16_exact_mangled_matcher.py": "fcaf39d1f5fa3cd27122dfad65348bacb6e1249dbaffb3f3e697240c48ba12a6",
    "tools/bf16_matched_driver.py": "dda007f191e3b6b0a83f459bdd087a318ec7038bff591e345a9b6d45bf7d8d5b",
    "tools/bf16_modal_accounting.py": "ca8a5568d3ec91ea0eb4b157306166fbd423153dff744430a6757137f8b8cfc7",
    "tools/bf16_modal_l4_run.py": PINNED_RUNNER_SHA,
    "tools/bf16_modal_remote.py": "73743778d50c30ee4991177597cafca5d20a9e134f3d445310d73b15cfc70578",
    "tools/test_bf16_modal_l4_run.py": "bf5f01c6a404e87a541da4f1955c35313f287da8fa8875071a7db40c80114cac",
}

class AdapterFail(Exception):
    pass


local = None
PINNED_VALIDATE_AUTHORITY = None
PINNED_VALIDATE_REVIEW = None
PINNED_RECONCILE_FINAL_SPEND = None
ACTIVE_REVIEW = None


def sha256_file(path):
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def support_file_map():
    return {rel: sha256_file(ROOT / rel)
            for rel in sorted((*L4_PORTED_RELS, *NEW_RELS))}


def require(condition, code, message):
    if not condition:
        if local is None:
            raise AdapterFail(f"{code}: {message}")
        raise local.Fail("BLOCKED", code, message)


def _blob(commit, relative):
    return local.git_output(["rev-parse", f"{commit}:{relative}"])


def validate_worktree():
    require(ROOT == Path("/home/carlid/dev/m5-rig/wt/pod-arch-l4-integration"),
            "WORKTREE_PATH", str(ROOT))
    require(sha256_file(ROOT / PINNED_RUNNER_REL) == PINNED_RUNNER_SHA,
            "PINNED_RUNNER_SHA", PINNED_RUNNER_REL)
    head = local.git_output(["rev-parse", "HEAD"])
    require(re.fullmatch(r"[0-9a-f]{40}", head) is not None, "HEAD_SHA", head)
    require(not local.git_output(["status", "--porcelain", "--untracked-files=all"]),
            "WORKTREE_DIRTY", "integration worktree must be clean")
    ancestor = local.run_process(
        ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", BASE_HEAD, head],
        timeout=30)
    require(ancestor["returncode"] == 0 and not ancestor["timed_out"],
            "BASE_ANCESTOR", "accepted CPU base is not an ancestor")
    diff = local.git_output(["diff", "--name-status", f"{BASE_HEAD}..{head}"])
    actual = {}
    for line in diff.splitlines():
        row = line.split("\t")
        if len(row) == 2:
            actual[row[1]] = row[0]
    expected = {rel: "A" for rel in EXPECTED_ADDED}
    expected.update({rel: "M" for rel in EXPECTED_MODIFIED})
    require(actual == expected, "INTEGRATION_DELTA_SCOPE", str(actual))
    for commit, relatives in (
        (BF16_SOURCE_HEAD, BF16_PORTED_RELS),
        (RAWLM_SOURCE_HEAD, RAWLM_PORTED_RELS),
        (L4_SOURCE_HEAD, L4_UNCHANGED_RELS),
    ):
        for relative in relatives:
            require(_blob("HEAD", relative) == _blob(commit, relative),
                    "PORTED_BLOB_MISMATCH", relative)
    require(set(MODIFIED_FILE_PINS) == EXPECTED_MODIFIED,
            "MODIFIED_PIN_SCOPE", "all three modified files require exact pins")
    for relative, expected_sha in MODIFIED_FILE_PINS.items():
        require(sha256_file(ROOT / relative) == expected_sha,
                "MODIFIED_FILE_PIN", relative)
    for relative, expected_sha in SOURCE_PINS.items():
        require(sha256_file(ROOT / relative) == expected_sha,
                "ENVELOPE_SOURCE_PIN", relative)
    return {
        "head": head,
        "local_runner_sha256": sha256_file(ROOT / local.LOCAL_REL),
        "remote_runner_sha256": sha256_file(ROOT / local.REMOTE_REL),
        "local_test_sha256": sha256_file(ROOT / local.LOCAL_TEST_REL),
        "accounting_module_sha256": sha256_file(ROOT / local.ACCOUNTING_REL),
        "accounting_test_sha256": sha256_file(ROOT / local.ACCOUNTING_TEST_REL),
        "adapter_sha256": sha256_file(ROOT / ADAPTER_REL),
        "support_files": support_file_map(),
    }


def validate_authority():
    authority = PINNED_VALIDATE_AUTHORITY()
    require(ENVELOPE_PATH.is_file() and not ENVELOPE_PATH.is_symlink() and
            sha256_file(ENVELOPE_PATH) == ENVELOPE_SHA,
            "ENVELOPE_SHA", str(ENVELOPE_PATH))
    envelope = local.load_json(ENVELOPE_PATH)
    require(envelope.get("schema") == "lead-pod-arch-l4-integration-envelope-v1" and
            envelope.get("status") ==
            "CONDITIONAL_L4_MATRIX_GO__ONE_INDEPENDENT_ACTUAL_PATH_PASS_AND_ONE_LEAD_RESOURCE_REPLAY_THEN_POD_EXECUTES_WITHOUT_MICRO_GOS",
            "ENVELOPE_STATUS", "conditional matrix GO required")
    caps = envelope.get("execution_caps", {})
    require(caps.get("provider") == "Modal NVIDIA L4 compute capability 8.9 only" and
            caps.get("concurrent_gpu_jobs") == 1 and
            caps.get("max_submissions_including_failed") == MAX_SUBMISSIONS and
            caps.get("local_seconds_per_submission") == 1800 and
            caps.get("remote_function_seconds_per_process") == 600 and
            caps.get("steps_per_process_max") == 4000 and
            caps.get("usd_per_submission_hard_cap") == SUBMISSION_USD_CAP and
            caps.get("usd_track_hard_cap") == TRACK_USD_CAP and
            caps.get("retry_fallback_or_consumed_artifact_reuse") is False,
            "ENVELOPE_CAPS", "execution caps differ")
    require(local.CAPS["local_seconds"] <= caps["local_seconds_per_submission"] and
            local.CAPS["function_seconds"] == caps["remote_function_seconds_per_process"] and
            4 * local.CAPS["per_process_seconds"] <= local.CAPS["internal_seconds"] and
            local.USD_CAP == 1.0,
            "WIRE_CAP_COMPATIBILITY", "pinned wire caps changed")
    workspace = envelope.get("workspace", {})
    require(workspace.get("base_head") == BASE_HEAD and
            workspace.get("worktree") == str(ROOT) and
            workspace.get("artifact_root") == str(ARTIFACT_ROOT),
            "ENVELOPE_WORKSPACE", "workspace or artifact root differs")
    scope = envelope.get("integration_scope", {})
    require(scope.get("actual_modal_source_head") == BF16_SOURCE_HEAD and
            scope.get("source_pins") == SOURCE_PINS,
            "ENVELOPE_SOURCE_SCOPE", "source pins differ")
    return authority


def _valid_sha(value):
    return isinstance(value, str) and HEX64.fullmatch(value) is not None


def _validate_dtype_triple(triple, train_dtype):
    require(isinstance(triple, dict) and set(triple) == {
        "train_compute_dtype", "train_time_eval_compute_dtype",
        "standalone_eval_compute_dtype",
    }, "DTYPE_TRIPLE_SCHEMA", str(triple))
    require(triple["train_compute_dtype"] == train_dtype and
            triple["train_time_eval_compute_dtype"] == train_dtype and
            triple["standalone_eval_compute_dtype"] == "fp32",
            "DTYPE_TRIPLE_MISMATCH", str(triple))


def validate_matrix(matrix, worktree):
    require(matrix.get("schema") == "pod-arch-l4-job-matrix-v1" and
            matrix.get("status") == "REGISTERED__AWAITING_INDEPENDENT_AND_LEAD_UNLOCK" and
            matrix.get("integration_head") == worktree["head"] and
            matrix.get("envelope_sha256") == ENVELOPE_SHA and
            matrix.get("adapter_sha256") == worktree["adapter_sha256"] and
            matrix.get("support_files") == worktree["support_files"],
            "MATRIX_SCOPE", "matrix does not bind exact HEAD and support files")
    jobs = matrix.get("jobs")
    require(isinstance(jobs, list) and 1 <= len(jobs) <= MAX_SUBMISSIONS,
            "MATRIX_JOB_COUNT", "one to six registered jobs required")
    preparation_path = ARTIFACT_ROOT / "preparation-seed123.json"
    require(preparation_path.is_file() and not preparation_path.is_symlink() and
            local.mode_string(preparation_path) == "0600" and
            sha256_file(preparation_path) == matrix.get("capacity_preparation_sha256"),
            "MATRIX_PREPARATION_SHA", str(preparation_path))
    preparation = local.load_json(preparation_path)
    require(preparation.get("schema") == "pod-arch-l4-capacity-preparation-v1" and
            preparation.get("status") ==
            "CPU_PREPARATION_PASS__MODAL_DRY_RUN_ONLY__NO_PROVIDER_CALL" and
            preparation.get("integration_head") == worktree["head"] and
            preparation.get("seed") == 123 and
            preparation.get("rows") == 16 and
            preparation.get("budget_seconds") == 600 and
            preparation.get("provider_calls") == 0 and
            preparation.get("gpu_calls") == 0 and
            preparation.get("training_processes") == 0 and
            preparation.get("consumed_artifact_reuse") is False,
            "MATRIX_PREPARATION_SCOPE", "fresh CPU preparation required")
    require(preparation.get("python") == str(local.MODAL_PYTHON) and
            preparation.get("python_sha256") == local.MODAL_PYTHON_SHA and
            sha256_file(local.MODAL_PYTHON) == local.MODAL_PYTHON_SHA,
            "MATRIX_PREPARATION_PYTHON", "preparation Python identity differs")
    pack = preparation.get("pack", {})
    carrier = preparation.get("carrier", {})
    reference = preparation.get("reference", {})
    require(pack.get("path") == str(ARTIFACT_ROOT / "capacity-t2304-seed123") and
            pack.get("token_shape") == [16, 2304] and
            pack.get("valid_lengths") == {"min": 36, "max": 2304} and
            pack.get("synthetic") is True and
            pack.get("allocation_stress_only") is True and
            pack.get("quality_evidence") is False and
            carrier.get("num_params") == 3016576 and
            reference.get("meta_sha256") == REFERENCE_META_SHA and
            reference.get("vocab_sha256") == REFERENCE_VOCAB_SHA and
            reference.get("role_image_sha256") == ROLE_IMAGE_SHA and
            reference.get("changed_fields") == {"max_seq_len": [1024, 2304]} and
            reference.get("rows_read") == 0 and
            reference.get("token_rows_copied") == 0,
            "MATRIX_PREPARATION_CONTENT", "synthetic T2304 preparation identity differs")
    expected_capacity_argv = [
        str(local.MODAL_PYTHON), str(ROOT / "tools/l4_sm89_modal_run.py"),
        "--data-dir", str(ARTIFACT_ROOT / "capacity-t2304-seed123"),
        "--checkpoint", str(ARTIFACT_ROOT / "init-t2304-seed123.bin"),
        "--expect-head", worktree["head"], "--eval-only", "--a1-pool",
        "--num-examples", "16", "--seed", "123", "--budget", "600",
    ]
    dry_run = preparation.get("dry_run", {})
    require(dry_run.get("argv") == expected_capacity_argv and
            dry_run.get("argv_sha256") == local.combined_sha(expected_capacity_argv) and
            dry_run.get("provider_calls") == 0 and
            dry_run.get("apps_submitted") == 0,
            "MATRIX_PREPARATION_ARGV", "capacity dry-run argv or no-submit evidence differs")
    require(matrix.get("track_usd_cap") == TRACK_USD_CAP and
            matrix.get("max_submissions") == MAX_SUBMISSIONS,
            "MATRIX_TRACK_CAPS", "track caps differ")
    identifiers = set()
    projected_values = []
    common = {
        "job_id", "kind", "provider", "gpu", "sm_major", "code_head",
        "image_sha256", "runner_sha256", "driver_sha256", "matcher_sha256",
        "data_manifest_sha256", "init_sha256", "argv", "argv_sha256",
        "num_params", "token_shape", "valid_lengths", "steps", "processes",
        "matched_group", "matched_init_sha256", "projected_spend_usd",
        "output_dir", "eval_only", "flock_owner",
    }
    for job in jobs:
        require(isinstance(job, dict) and common <= set(job),
                "MATRIX_JOB_FIELDS", str(sorted(job)) if isinstance(job, dict) else "job")
        require(job["job_id"] not in identifiers and
                re.fullmatch(r"[A-Za-z0-9_-]+", job["job_id"]) is not None,
                "MATRIX_JOB_ID", str(job["job_id"]))
        identifiers.add(job["job_id"])
        require(job["provider"] == "modal" and job["gpu"] == "L4" and
                type(job["sm_major"]) is int and job["sm_major"] == 8 and
                job["code_head"] == worktree["head"],
                "MATRIX_PROVIDER_HEAD", job["job_id"])
        for field in ("image_sha256", "runner_sha256", "driver_sha256",
                      "matcher_sha256", "data_manifest_sha256", "init_sha256",
                      "matched_init_sha256"):
            require(_valid_sha(job[field]), "MATRIX_SHA_FIELD", f"{job['job_id']}:{field}")
        argv = job["argv"]
        require(isinstance(argv, list) and argv and
                all(isinstance(part, str) and part for part in argv) and
                job["argv_sha256"] == local.combined_sha(argv),
                "MATRIX_ARGV_SHA", job["job_id"])
        require(argv[0] == str(local.MODAL_PYTHON),
                "MATRIX_PYTHON", job["job_id"])
        shape = job["token_shape"]
        lengths = job["valid_lengths"]
        require(isinstance(shape, list) and len(shape) == 2 and
                all(type(value) is int and value > 0 for value in shape) and
                isinstance(lengths, dict) and
                type(lengths.get("min")) is int and
                type(lengths.get("max")) is int and
                0 < lengths["min"] <= lengths["max"] <= shape[1],
                "MATRIX_SHAPE", job["job_id"])
        require(type(job["num_params"]) is int and job["num_params"] > 0 and
                type(job["steps"]) is int and 0 <= job["steps"] <= 4000 and
                type(job["processes"]) is int and 1 <= job["processes"] <= 4,
                "MATRIX_CAPACITY", job["job_id"])
        projected = job["projected_spend_usd"]
        require(isinstance(projected, (int, float)) and
                not isinstance(projected, bool) and math.isfinite(projected) and
                0 < projected <= SUBMISSION_USD_CAP,
                "MATRIX_PROJECTED_SPEND", job["job_id"])
        projected_values.append(projected)
        output = Path(job["output_dir"])
        require(output.is_absolute() and output != ARTIFACT_ROOT and
                ARTIFACT_ROOT in output.parents and type(job["eval_only"]) is bool and
                job["flock_owner"] in ("gate", "runner"),
                "MATRIX_OUTPUT", job["job_id"])
        if job["kind"] == "capacity-infer":
            require(job["eval_only"] is True and job["steps"] == 0 and
                    job["processes"] == 1 and job["flock_owner"] == "gate" and
                    job["data_manifest_sha256"] == preparation["pack"]["manifest_sha256"] and
                    job["init_sha256"] == preparation["carrier"]["checkpoint_sha256"] and
                    job["matched_init_sha256"] == preparation["carrier"]["checkpoint_sha256"] and
                    job["num_params"] == preparation["carrier"]["num_params"] and
                    job["token_shape"] == preparation["pack"]["token_shape"] and
                    job["valid_lengths"] == preparation["pack"]["valid_lengths"] and
                    argv == expected_capacity_argv + ["--execute"] and
                    job["runner_sha256"] == worktree["support_files"]["tools/l4_sm89_modal_run.py"] and
                    job["driver_sha256"] == worktree["support_files"]["tools/l4_sm89_infer_run.py"] and
                    job["matcher_sha256"] == worktree["support_files"]["tools/l4_sm89_cpu_tool.cpp"] and
                    job["image_sha256"] == local.IMAGE_DIGEST.removeprefix("sha256:") and
                    argv[1] == str(ROOT / "tools/l4_sm89_modal_run.py") and
                    "--execute" in argv and "--eval-only" in argv and
                    "--a1-pool" in argv and "--budget" in argv and
                    argv[argv.index("--budget") + 1] == "600",
                    "CAPACITY_ARGV", job["job_id"])
            _validate_dtype_triple(job.get("dtype_triple"), "fp32")
        elif job["kind"] == "bf16-matched-train":
            require(job["eval_only"] is False and job["steps"] == 200 and
                    job["processes"] == 4 and job["flock_owner"] == "runner" and
                    job["runner_sha256"] == worktree["adapter_sha256"] and
                    job["driver_sha256"] == SOURCE_PINS["tools/bf16_matched_driver.py"] and
                    job["matcher_sha256"] == SOURCE_PINS["tools/bf16_exact_mangled_matcher.py"] and
                    job["image_sha256"] == local.IMAGE_DIGEST.removeprefix("sha256:") and
                    job["data_manifest_sha256"] == local.MANIFEST_SHA and
                    job["init_sha256"] == local.INIT_SHA and
                    job["matched_init_sha256"] == local.CHECKPOINT_IDENTITY and
                    job["num_params"] == local.NUM_PARAMS and
                    job["token_shape"] == [1, 1024] and
                    job["valid_lengths"] == {"min": 36, "max": 618} and
                    argv[1] == str(ROOT / ADAPTER_REL) and "--execute" in argv,
                    "TRAIN_ARGV", job["job_id"])
            arms = job.get("arms")
            require(isinstance(arms, list) and len(arms) == 2,
                    "TRAIN_ARMS", job["job_id"])
            for arm, dtype in zip(arms, ("fp32", "bf16")):
                require(arm.get("sm_major") == 8 and
                        arm.get("data_manifest_sha256") == job["data_manifest_sha256"] and
                        arm.get("init_sha256") == job["init_sha256"] and
                        arm.get("matched_init_sha256") == job["matched_init_sha256"] and
                        arm.get("matched_group") == job["matched_group"],
                        "MATCHED_ARM_IDENTITY", job["job_id"])
                _validate_dtype_triple(arm.get("dtype_triple"), dtype)
        else:
            raise local.Fail("BLOCKED", "MATRIX_JOB_KIND", str(job["kind"]))
    require({job["kind"] for job in jobs} == {"capacity-infer", "bf16-matched-train"},
            "MATRIX_REQUIRED_KINDS", "capacity and matched-training jobs are both required")
    projected_total = local.accounting_rule.deterministic_sum(projected_values)
    require(math.isfinite(projected_total) and projected_total <= TRACK_USD_CAP,
            "MATRIX_TRACK_PROJECTED_SPEND", str(projected_total))
    return {"jobs": len(jobs), "projected_spend_usd": projected_total}


def validate_review(path, expected_sha, worktree):
    global ACTIVE_REVIEW
    review = PINNED_VALIDATE_REVIEW(path, expected_sha, worktree)
    require(review.get("envelope_sha256") == ENVELOPE_SHA and
            review.get("adapter_sha256") == worktree["adapter_sha256"] and
            review.get("support_files") == worktree["support_files"],
            "REVIEW_ENVELOPE_SCOPE", "review does not bind adapter and support files")
    matrix_path = Path(review.get("matrix_path", ""))
    require(matrix_path.is_absolute() and matrix_path.is_file() and
            not matrix_path.is_symlink() and local.mode_string(matrix_path) == "0600" and
            sha256_file(matrix_path) == review.get("matrix_sha256"),
            "REVIEW_MATRIX_SHA", str(matrix_path))
    matrix = local.load_json(matrix_path)
    validate_matrix(matrix, worktree)
    ACTIVE_REVIEW = review
    return review


def spend_check(self, label, required_headroom_usd=0.0):
    local.require(self.budget_before is not None, "BUDGET_BASELINE_MISSING", label)
    local.require(isinstance(required_headroom_usd, (int, float)) and
                  not isinstance(required_headroom_usd, bool) and
                  math.isfinite(float(required_headroom_usd)) and
                  required_headroom_usd >= 0,
                  "USD_RESERVE_INVALID", label)
    snapshot = local.budget_snapshot(self.log_dir, label, enforce=False)
    self.require_budget_snapshot_fresh(snapshot)
    reconciliation = local.spend_reconciliation(self.budget_before, snapshot)
    delta = reconciliation["spend_delta_usd"]
    credits_required = SUBMISSION_USD_CAP - delta
    self.record.setdefault("budget_checkpoints", []).append({
        "label": label, "spend_delta_usd": delta,
        "required_headroom_usd": required_headroom_usd,
        "credits_required_usd": credits_required,
        "credits_remaining_usd": snapshot["credits_remaining_usd"],
        "live_containers": snapshot["live_containers"],
        "snapshot": copy.deepcopy(snapshot),
        "reconciliation": reconciliation,
    })
    local.require(math.isfinite(delta) and delta >= 0 and
                  math.isfinite(delta + required_headroom_usd) and
                  delta + required_headroom_usd <= SUBMISSION_USD_CAP and
                  math.isfinite(credits_required) and credits_required >= 0 and
                  snapshot["credits_remaining_usd"] >= credits_required,
                  "USD_CAP_EXCEEDED",
                  f"{label}: spend_delta={delta}, reserve={required_headroom_usd}, "
                  f"credits_required={credits_required}")
    return snapshot


def reconcile_final_spend(self):
    result = PINNED_RECONCILE_FINAL_SPEND(self)
    delta = self.record.get("spend_delta_usd")
    local.require(isinstance(delta, (int, float)) and
                  not isinstance(delta, bool) and math.isfinite(delta) and
                  0 <= delta <= SUBMISSION_USD_CAP,
                  "USD_CAP_EXCEEDED", f"final spend_delta={delta}")
    return result


def install():
    global local, PINNED_VALIDATE_AUTHORITY, PINNED_VALIDATE_REVIEW
    global PINNED_RECONCILE_FINAL_SPEND
    if local is not None:
        return local
    tools_path = str(ROOT / "tools")
    if tools_path not in sys.path:
        sys.path.insert(0, tools_path)
    pinned_path = ROOT / PINNED_RUNNER_REL
    require(pinned_path.is_file() and sha256_file(pinned_path) == PINNED_RUNNER_SHA,
            "PINNED_RUNNER_SHA", str(pinned_path))
    spec = importlib.util.spec_from_file_location("bf16_modal_l4_run_pinned", pinned_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    require(sha256_file(pinned_path) == PINNED_RUNNER_SHA,
            "PINNED_RUNNER_CHANGE", str(pinned_path))
    local = module
    local.EXPECTED_ROOT = ROOT
    local.LOG_ROOT = ARTIFACT_ROOT
    PINNED_VALIDATE_AUTHORITY = local.validate_authority
    PINNED_VALIDATE_REVIEW = local.validate_review
    PINNED_RECONCILE_FINAL_SPEND = local.Launcher.reconcile_final_spend
    local.validate_worktree = validate_worktree
    local.validate_authority = validate_authority
    local.validate_review = validate_review
    local.Launcher.spend_check = spend_check
    local.Launcher.reconcile_final_spend = reconcile_final_spend
    return local


if __name__ == "__main__":
    raise SystemExit(install().main())
