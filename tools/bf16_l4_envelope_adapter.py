#!/usr/bin/env python3
"""Bind the pinned BF16 Modal runner to lead envelope afbaf18a.

The pinned runner and remote wire format remain byte-identical. This adapter
adds the new integration-HEAD, matrix, artifact-root, and $0.50 submission
checks. It does not grant a provider GO by itself.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
REPO = Path("/home/carlid/dev/m5-rig")
OLD_ARTIFACT_ROOT = Path("/mnt/ssd/m5-datasets/pod-arch-l4-integration")
ARTIFACT_ROOT = Path("/mnt/ssd/m5-datasets/pod-arch-l4-integration-5f32307")
ENVELOPE_PATH = REPO / "logs/lead-l4-envelope-20261223.json"
ENVELOPE_SHA = "afbaf18a086cfd9f6da4b05126f8a734b3cc9473fd313c6770df1c446d70bb53"
BASE_HEAD = "1d06297fceb0191fb2cbe6a3d41bae001a9efbe2"
CPU_BASE_HEAD = "5f32307d502eb6c028474d7ea729cf454fff37bc"
ADD3_PATH = REPO / "logs/lead-l4-argv-add3-20261223.json"
ADD3_SHA = "6da4c6524729f8824664b9348f7289398cec8cb8c1fb75f574c33c9259696743"
ADD4_PATH = REPO / "logs/lead-l4-argv-add4-20261223.json"
ADD4_SHA = "49cb06613369922386c8fce5bd9fc428ccb4dd6ecc217173436f9318e8051a66"
CARRY_SCHEMA = "pod-arch-l4-synthetic-carry-forward-v1"
CARRY_BINDING_PATH = REPO / "logs/pod-arch-l4-integration-postcommit-5f32307-20261223/fresh-preparation-binding-5f32307.json"
CARRY_BINDING_RECORD_REL = "logs/pod-arch-l4-integration-postcommit-5f32307-20261223/fresh-preparation-binding-5f32307.json"
CARRY_PREPARATION_SHA = "f447202201b6e919b53e86042266c48f2d3bec5c4c733a9b0b34e9daf164761a"
CARRY_BINDING_SHA = "5501b8bcb03cc132c95210056cdea467ca2ea7737bbd8cccfedf534e83fd6f6d"
CARRY_PACK_MANIFEST_SHA = "997802ca57cea63d0431dd58a86b43bd9ddf9a7c2da9728a2e1a429da6ac1d5e"
CARRY_INIT_SHA = "3c71c764fd1e2d52383c81fdb2a3804c85c5c76cb2821ee9a5c314297a2fa581"
CARRY_INIT_BYTES = 12066396
CARRY_CHECKPOINT_IDENTITY_SHA = "384bad87dc64c5369e323718e16f5d7aa74a34bb1b313936cdfdecab8a937e69"
OLD_PREPARATION_SHA = "41d5b98735731f0ec8af94422346e46ced5ca2f2ddd8519fcb1dcec73206e0dc"
MATRIX_SCHEMA = "pod-arch-l4-job-matrix-v2"
LEAD_PIN_SCHEMA = "lead-l4-head-pin-v1"
UNLOCK_SCHEMA = "lead-unlock-v1"
PREPARE_RECORD_SCHEMA = "pod-arch-l4-prepare-invocation-v1"
UNLOCK_PATH_ENV = "M5_L4_UNLOCK_RECORD"
UNLOCK_SHA_ENV = "M5_L4_UNLOCK_SHA256"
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
ACTIVE_MATRIX = None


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


def run_root(head):
    require(re.fullmatch(r"[0-9a-f]{40}", head) is not None, "HEAD_SHA", head)
    return ARTIFACT_ROOT / "runs" / head


def capacity_namespace(head):
    return run_root(head) / "capacity-seed123"


def training_run_dir(head):
    return run_root(head) / "bf16-modal-matched-01"


def carry_pack_path():
    return ARTIFACT_ROOT / "capacity-t2304-seed123"


def carry_init_path():
    return ARTIFACT_ROOT / "init-t2304-seed123.bin"


def carry_preparation_path():
    return ARTIFACT_ROOT / "preparation-seed123.json"


def old_preparation_path():
    return OLD_ARTIFACT_ROOT / "preparation-seed123.json"


def prepare_record_path(run_dir):
    run_dir = Path(run_dir)
    return run_dir.parent / f"{run_dir.name}.prepare-invocation.json"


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
    cpu_ancestor = local.run_process(
        ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", CPU_BASE_HEAD, head],
        timeout=30)
    require(cpu_ancestor["returncode"] == 0 and not cpu_ancestor["timed_out"],
            "CPU_BASE_ANCESTOR", "add3 base is not an ancestor")
    cpu_diff = local.git_output(["diff", "--name-status", f"{CPU_BASE_HEAD}..{head}"])
    cpu_actual = {}
    for line in cpu_diff.splitlines():
        row = line.split("\t")
        if len(row) == 2:
            cpu_actual[row[1]] = row[0]
    require(cpu_actual == {rel: "M" for rel in NEW_RELS},
            "ADD3_FILE_SCOPE", str(cpu_actual))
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
    require(ADD3_PATH.is_file() and not ADD3_PATH.is_symlink() and
            sha256_file(ADD3_PATH) == ADD3_SHA, "ADD3_SHA", str(ADD3_PATH))
    require(ADD4_PATH.is_file() and not ADD4_PATH.is_symlink() and
            sha256_file(ADD4_PATH) == ADD4_SHA, "ADD4_SHA", str(ADD4_PATH))
    add3 = local.load_json(ADD3_PATH)
    add4 = local.load_json(ADD4_PATH)
    cpu_go = add3.get("cpu_adapter_go", {})
    require(add3.get("schema") == "lead-l4-argv-unlock-addendum3-v1" and
            cpu_go.get("authorized") is True and
            cpu_go.get("base_head") == CPU_BASE_HEAD and
            set(cpu_go.get("allowed_files", [])) == set(NEW_RELS) and
            cpu_go.get("provider_network_gpu_matrix_checkout") is False,
            "ADD3_CPU_GO", "add3 CPU-only four-file scope differs")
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
            workspace.get("artifact_root") == str(OLD_ARTIFACT_ROOT),
            "ENVELOPE_WORKSPACE", "envelope must retain its original old-root binding")
    scope = envelope.get("integration_scope", {})
    require(scope.get("actual_modal_source_head") == BF16_SOURCE_HEAD and
            scope.get("source_pins") == SOURCE_PINS,
            "ENVELOPE_SOURCE_SCOPE", "source pins differ")
    validate_add4_records(add4)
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


def _load_private_json(path, expected_sha, code):
    path = Path(path)
    require(path.is_absolute() and path.is_file() and not path.is_symlink() and
            local.mode_string(path) == "0600" and _valid_sha(expected_sha) and
            sha256_file(path) == expected_sha, code, str(path))
    return local.load_json(path)


def _binding(value, code):
    require(isinstance(value, dict) and set(value) == {"path", "sha256"} and
            isinstance(value["path"], str) and value["path"] and
            _valid_sha(value["sha256"]), code, str(value))
    return value


def _recursive_private_map(root):
    root = Path(root)
    require(root.is_dir() and not root.is_symlink() and
            local.mode_string(root) == "0700", "CARRY_ROOT_MODE", str(root))
    directories = {".": "0700"}
    files = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        require(not path.is_symlink(), "CARRY_SYMLINK", str(path))
        if path.is_dir():
            require(local.mode_string(path) == "0700", "CARRY_DIR_MODE", str(path))
            directories[relative] = "0700"
        else:
            require(path.is_file() and local.mode_string(path) == "0600",
                    "CARRY_FILE_MODE", str(path))
            info = path.stat()
            files[relative] = {"sha256": sha256_file(path), "bytes": info.st_size,
                               "mode": "0600"}
    return directories, files


def _validate_source_records():
    source = _load_private_json(carry_preparation_path(), CARRY_PREPARATION_SHA,
                                "CARRY_SOURCE_PREPARATION_SHA")
    require(source.get("schema") == "pod-arch-l4-capacity-preparation-v1" and
            source.get("status") == "CPU_PREPARATION_PASS__MODAL_DRY_RUN_ONLY__NO_PROVIDER_CALL" and
            source.get("integration_head") == CPU_BASE_HEAD and
            source.get("provider_calls") == 0 and source.get("gpu_calls") == 0 and
            source.get("training_processes") == 0 and
            source.get("consumed_artifact_reuse") is False and
            source.get("pack", {}).get("path") == str(carry_pack_path()) and
            source.get("pack", {}).get("manifest_sha256") == CARRY_PACK_MANIFEST_SHA and
            source.get("pack", {}).get("token_shape") == [16, 2304] and
            source.get("pack", {}).get("synthetic") is True and
            source.get("pack", {}).get("allocation_stress_only") is True and
            source.get("pack", {}).get("quality_evidence") is False and
            source.get("carrier", {}).get("checkpoint_sha256") == CARRY_INIT_SHA and
            source.get("carrier", {}).get("checkpoint_bytes") == CARRY_INIT_BYTES,
            "CARRY_SOURCE_PREPARATION_SCOPE", "candidate preparation is not unused synthetic input")
    binding = _load_private_json(CARRY_BINDING_PATH, CARRY_BINDING_SHA,
                                 "CARRY_SOURCE_BINDING_SHA")
    stale = binding.get("stale_preparation", {})
    require(binding.get("schema") == "pod-arch-l4-fresh-preparation-binding-v1" and
            binding.get("integration_head") == CPU_BASE_HEAD and
            binding.get("artifact_root") == str(ARTIFACT_ROOT) and
            binding.get("preparation_path") == str(carry_preparation_path()) and
            binding.get("preparation_sha256") == CARRY_PREPARATION_SHA and
            binding.get("pack_path") == str(carry_pack_path()) and
            binding.get("pack_manifest_sha256") == CARRY_PACK_MANIFEST_SHA and
            binding.get("carrier_path") == str(carry_init_path()) and
            binding.get("carrier_sha256") == CARRY_INIT_SHA and
            binding.get("provider_calls") == 0 and binding.get("gpu_calls") == 0 and
            binding.get("training_processes") == 0 and
            stale.get("path") == str(old_preparation_path()) and
            stale.get("sha256") == OLD_PREPARATION_SHA and
            stale.get("preserved_unchanged") is True and stale.get("reused") is False,
            "CARRY_SOURCE_BINDING_SCOPE", "candidate binding/zero-call evidence differs")
    _load_private_json(old_preparation_path(), OLD_PREPARATION_SHA,
                       "OLD_ROOT_PREPARATION_SHA")


def validate_add4_records(add4):
    require(add4.get("schema") == "lead-l4-argv-unlock-addendum4-v1" and
            add4.get("status") == "NEW_HEAD_ADD3_SELECTED__EXTERNAL_VALIDATOR_WRAPPER_DENIED__NEXT_HEAD_ROOT_AND_UNUSED_SYNTHETIC_INPUT_CARRY_FORWARD_RULED__NO_MATRIX_OR_PROVIDER" and
            add4.get("supersedes", {}).get("add3_sha256") == ADD3_SHA and
            add4.get("ruling", {}).get("choice") == "new-HEAD add3" and
            add4.get("ruling", {}).get("external_wrapper_per_add1") is False,
            "ADD4_SCOPE", "add4 new-HEAD/no-wrapper authority differs")
    amendment = add4.get("artifact_root_amendment", {})
    require(amendment.get("approved_root_for_next_new_head_only") == str(ARTIFACT_ROOT) and
            amendment.get("old_root") == str(OLD_ARTIFACT_ROOT) and
            amendment.get("old_root_preserved") is True and
            add4.get("carry_forward", {}).get("unused_synthetic_data_bytes_only") is True,
            "ADD4_ROOT", "add4 approved root or old-root preservation differs")
    artifacts = add4.get("verified_candidate_artifacts", {})
    observed = artifacts.get("observed_candidate_state", {})
    require(artifacts.get("preparation", {}).get("path") == str(carry_preparation_path()) and
            artifacts.get("preparation", {}).get("sha256") == CARRY_PREPARATION_SHA and
            artifacts.get("binding", {}).get("path") == CARRY_BINDING_RECORD_REL and
            artifacts.get("binding", {}).get("sha256") == CARRY_BINDING_SHA and
            artifacts.get("old_preparation", {}).get("path") == str(old_preparation_path()) and
            artifacts.get("old_preparation", {}).get("sha256") == OLD_PREPARATION_SHA and
            observed.get("provider_calls") == 0 and observed.get("gpu_calls") == 0 and
            observed.get("training_processes") == 0 and
            observed.get("consumed_artifact_reuse") is False and
            observed.get("root_mode") == "0700" and observed.get("preparation_mode") == "0600" and
            observed.get("pack_manifest_sha256") == CARRY_PACK_MANIFEST_SHA and
            observed.get("init_checkpoint_sha256") == CARRY_INIT_SHA,
            "ADD4_CANDIDATE_PINS", "add4 candidate pins or zero-call evidence differ")
    for root in (ARTIFACT_ROOT, OLD_ARTIFACT_ROOT):
        require(root.is_dir() and not root.is_symlink() and
                local.mode_string(root) == "0700", "ADD4_ROOT_MODE", str(root))
    _validate_source_records()


def validate_carry_forward(carry):
    require(isinstance(carry, dict) and set(carry) == {
        "schema", "unused_synthetic_data_bytes_only", "prior_training_consumption",
        "rehashed_before_use", "unchanged_after_preflight", "candidate_evidence",
        "source_preparation", "source_binding", "old_root_preparation", "pack",
        "init_checkpoint"} and carry.get("schema") == CARRY_SCHEMA and
        carry.get("unused_synthetic_data_bytes_only") is True and
        carry.get("prior_training_consumption") is False and
        carry.get("rehashed_before_use") is True and
        carry.get("unchanged_after_preflight") is True and
        carry.get("candidate_evidence") == {"provider_calls": 0, "gpu_calls": 0,
            "training_processes": 0, "consumed_artifact_reuse": False},
        "CARRY_SCOPE", "carry-forward scope/zero-consumption evidence differs")
    require(carry.get("source_preparation") == {
                "path": str(carry_preparation_path()), "sha256": CARRY_PREPARATION_SHA} and
            carry.get("source_binding") == {
                "path": str(CARRY_BINDING_PATH), "sha256": CARRY_BINDING_SHA} and
            carry.get("old_root_preparation") == {
                "path": str(old_preparation_path()), "sha256": OLD_PREPARATION_SHA,
                "preserved_unchanged": True},
            "CARRY_SOURCE_BINDINGS", "carry-forward source record bindings differ")
    pack = carry.get("pack")
    require(isinstance(pack, dict) and set(pack) == {
        "path", "root_mode", "manifest_sha256", "directories", "files"} and
        pack.get("path") == str(carry_pack_path()) and pack.get("root_mode") == "0700" and
        pack.get("manifest_sha256") == CARRY_PACK_MANIFEST_SHA,
        "CARRY_PACK_SCOPE", "carried pack path/manifest pin differs")
    directories, files = _recursive_private_map(carry_pack_path())
    require(pack.get("directories") == directories and pack.get("files") == files,
            "CARRY_PACK_FILE_MAP", "carried pack recursive hashes/modes differ")
    manifest = _load_private_json(carry_pack_path() / "manifest.json",
                                  CARRY_PACK_MANIFEST_SHA, "CARRY_MANIFEST_SHA")
    manifest_files = {relative: {"sha256": row["sha256"], "bytes": row["bytes"]}
                      for relative, row in files.items() if relative != "manifest.json"}
    require(manifest.get("schema") == "l4-sm89-synthetic-pack-v1" and
            manifest.get("aggregate_only") is True and manifest.get("synthetic") is True and
            manifest.get("allocation_stress_only") is True and
            manifest.get("quality_evidence") is False and manifest.get("seed") == 123 and
            manifest.get("split") == "val" and manifest.get("rows") == 16 and
            manifest.get("T") == 2304 and manifest.get("V") == 16374 and
            manifest.get("K") == 8 and manifest.get("token_shape") == [16, 2304] and
            manifest.get("len_min") == 36 and manifest.get("len_max") == 2304 and
            manifest.get("over_T") == 0 and manifest.get("missing_decides") == 0 and
            manifest.get("vocab_sha256") == REFERENCE_VOCAB_SHA and
            manifest.get("role_image_sha256") == ROLE_IMAGE_SHA and
            manifest.get("checkpoint_identity_sha256") == CARRY_CHECKPOINT_IDENTITY_SHA and
            manifest.get("files") == manifest_files and "manifest.json" in files,
            "CARRY_MANIFEST_CONTENT", "carried pack manifest shape/files differ")
    init = carry.get("init_checkpoint")
    init_path = carry_init_path()
    require(isinstance(init, dict) and set(init) == {"path", "sha256", "bytes", "mode"} and
            init.get("path") == str(init_path) and init.get("sha256") == CARRY_INIT_SHA and
            init.get("bytes") == CARRY_INIT_BYTES and init.get("mode") == "0600" and
            init_path.is_file() and not init_path.is_symlink() and
            local.mode_string(init_path) == "0600" and
            init_path.stat().st_size == CARRY_INIT_BYTES and
            sha256_file(init_path) == CARRY_INIT_SHA,
            "CARRY_INIT_MISMATCH", "carried init checkpoint identity/mode differs")
    _validate_source_records()
    return carry


def validate_lead_pin(binding, worktree):
    binding = _binding(binding, "MATRIX_LEAD_PIN_SCHEMA")
    pin = _load_private_json(binding["path"], binding["sha256"], "MATRIX_LEAD_PIN_SHA")
    require(pin.get("schema") == LEAD_PIN_SCHEMA and
            pin.get("status") == "LEAD_HEAD_PINNED__FRESH_PREP_REQUIRED" and
            pin.get("integration_head") == worktree["head"] and
            pin.get("adapter_sha256") == worktree["adapter_sha256"] and
            pin.get("base_head") == CPU_BASE_HEAD and
            pin.get("add3_sha256") == ADD3_SHA and
            pin.get("add4_sha256") == ADD4_SHA and
            pin.get("artifact_root") == str(ARTIFACT_ROOT) and
            pin.get("envelope_sha256") == ENVELOPE_SHA,
            "MATRIX_LEAD_PIN_SCOPE", "lead HEAD pin does not bind this exact adapter")
    return pin


def validate_preparation(binding, worktree, lead_pin_binding):
    binding = _binding(binding, "MATRIX_PREPARATION_SCHEMA")
    expected_path = capacity_namespace(worktree["head"]) / "preparation-seed123.json"
    require(binding["path"] == str(expected_path), "MATRIX_PREPARATION_PATH", str(expected_path))
    preparation = _load_private_json(binding["path"], binding["sha256"],
                                     "MATRIX_PREPARATION_SHA")
    namespace = capacity_namespace(worktree["head"])
    require(namespace.is_dir() and not namespace.is_symlink() and
            local.mode_string(namespace) == "0700",
            "MATRIX_PREPARATION_NAMESPACE_MODE", str(namespace))
    require(preparation.get("schema") == "pod-arch-l4-capacity-preparation-v2" and
            preparation.get("status") ==
            "CPU_PREPARATION_PASS__MODAL_DRY_RUN_ONLY__NO_PROVIDER_CALL" and
            preparation.get("integration_head") == worktree["head"] and
            preparation.get("adapter_sha256") == worktree["adapter_sha256"] and
            preparation.get("add3_sha256") == ADD3_SHA and
            preparation.get("add4_sha256") == ADD4_SHA and
            preparation.get("artifact_root") == str(ARTIFACT_ROOT) and
            preparation.get("namespace") == f"runs/{worktree['head']}/capacity-seed123" and
            preparation.get("namespace_path") == str(namespace) and
            preparation.get("namespace_o_excl") is True and
            preparation.get("lead_pin") == lead_pin_binding and
            preparation.get("seed") == 123 and
            preparation.get("rows") == 16 and
            preparation.get("budget_seconds") == 600 and
            preparation.get("provider_calls") == 0 and
            preparation.get("gpu_calls") == 0 and
            preparation.get("training_processes") == 0 and
            preparation.get("consumed_artifact_reuse") is False,
            "MATRIX_PREPARATION_SCOPE", "fresh namespaced CPU preparation required")
    require(preparation.get("python") == str(local.MODAL_PYTHON) and
            preparation.get("python_sha256") == local.MODAL_PYTHON_SHA and
            sha256_file(local.MODAL_PYTHON) == local.MODAL_PYTHON_SHA,
            "MATRIX_PREPARATION_PYTHON", "preparation Python identity differs")
    pack = preparation.get("pack", {})
    carrier = preparation.get("carrier", {})
    reference = preparation.get("reference", {})
    carry = validate_carry_forward(preparation.get("carry_forward"))
    require(pack.get("path") == str(carry_pack_path()) and
            pack.get("manifest_sha256") == CARRY_PACK_MANIFEST_SHA and
            pack.get("carried_in_place") is True and
            pack.get("token_shape") == [16, 2304] and
            pack.get("valid_lengths") == {"min": 36, "max": 2304} and
            pack.get("synthetic") is True and
            pack.get("allocation_stress_only") is True and
            pack.get("quality_evidence") is False and
            carrier.get("path") == str(carry_init_path()) and
            carrier.get("checkpoint_sha256") == CARRY_INIT_SHA and
            carrier.get("checkpoint_bytes") == CARRY_INIT_BYTES and
            carrier.get("carried_in_place") is True and
            carrier.get("num_params") == 3016576 and
            reference.get("meta_sha256") == REFERENCE_META_SHA and
            reference.get("vocab_sha256") == REFERENCE_VOCAB_SHA and
            reference.get("role_image_sha256") == ROLE_IMAGE_SHA and
            reference.get("changed_fields") == {"max_seq_len": [1024, 2304]} and
            reference.get("rows_read") == 0 and
            reference.get("token_rows_copied") == 0 and
            reference.get("view_path") == str(namespace / "reference-t2304-seed123"),
            "MATRIX_PREPARATION_CONTENT", "synthetic T2304 preparation identity differs")
    view = Path(reference["view_path"])
    view_directories, view_files = _recursive_private_map(view)
    require(view_directories == {".": "0700"} and set(view_files) == {"meta.json", "vocab.json"} and
            view_files["vocab.json"]["sha256"] == REFERENCE_VOCAB_SHA and
            view_files["meta.json"]["sha256"] == reference.get("derived_meta_sha256") and
            local.load_json(view / "meta.json").get("max_seq_len") == 2304,
            "MATRIX_REFERENCE_VIEW", "fresh reference view identity/mode differs")
    logs = preparation.get("logs", {})
    require(isinstance(logs, dict) and
            set(logs) == {"host_preflight", "modal_dry_run"},
            "MATRIX_PREPARATION_LOGS", "fresh host/dry-run log bindings required")
    for key, filename in (("host_preflight", "host-preflight-seed123.log"),
                          ("modal_dry_run", "modal-dry-run-seed123.log")):
        log = _binding(logs.get(key), "MATRIX_PREPARATION_LOGS")
        path = namespace / filename
        require(log["path"] == str(path) and path.is_file() and not path.is_symlink() and
                local.mode_string(path) == "0600" and sha256_file(path) == log["sha256"],
                "MATRIX_PREPARATION_LOGS", str(path))
    expected_argv = [
        str(local.MODAL_PYTHON), str(ROOT / "tools/l4_sm89_modal_run.py"),
        "--data-dir", str(carry_pack_path()),
        "--checkpoint", str(carry_init_path()),
        "--expect-head", worktree["head"], "--eval-only", "--a1-pool",
        "--num-examples", "16", "--seed", "123", "--budget", "600",
    ]
    dry_run = preparation.get("dry_run", {})
    require(dry_run.get("argv") == expected_argv and
            dry_run.get("argv_sha256") == local.combined_sha(expected_argv) and
            dry_run.get("provider_calls") == 0 and
            dry_run.get("apps_submitted") == 0,
            "MATRIX_PREPARATION_ARGV", "capacity dry-run argv or no-submit evidence differs")
    return preparation, expected_argv


def validate_remote_proposal(binding, worktree, lead_pin_binding):
    binding = _binding(binding, "MATRIX_PROPOSAL_SCHEMA")
    proposal = _load_private_json(binding["path"], binding["sha256"],
                                  "MATRIX_PROPOSAL_SHA")
    require(proposal.get("schema") == "pod-arch-l4-remote-training-argv-proposal-v3" and
            proposal.get("status") == "FRESH_PROPOSAL__AWAITING_ACTUAL_BUILD_RECOMPUTE" and
            proposal.get("integration_head") == worktree["head"] and
            proposal.get("adapter_sha256") == worktree["adapter_sha256"] and
            proposal.get("lead_pin") == lead_pin_binding and
            proposal.get("envelope_sha256") == ENVELOPE_SHA and
            proposal.get("add3_sha256") == ADD3_SHA and
            proposal.get("add4_sha256") == ADD4_SHA and
            proposal.get("artifact_root") == str(ARTIFACT_ROOT) and
            proposal.get("remote_runner_sha256") == worktree["remote_runner_sha256"] and
            proposal.get("driver_sha256") == SOURCE_PINS["tools/bf16_matched_driver.py"] and
            proposal.get("provider_calls") == 0 and
            proposal.get("training_processes") == 0,
            "MATRIX_PROPOSAL_SCOPE", "fresh remote-command proposal required")
    commands = proposal.get("commands")
    require(isinstance(commands, list) and len(commands) == 4 and
            all(isinstance(command, list) and command and
                all(isinstance(part, str) and part for part in command)
                for command in commands) and
            proposal.get("commands_sha256") == local.combined_sha(commands),
            "MATRIX_PROPOSAL_ARGV", "four exact remote commands required")
    for index, command in enumerate(commands):
        require("--max-steps" in command and
                command[command.index("--max-steps") + 1] == "200" and
                "--time-budget" in command and
                command[command.index("--time-budget") + 1] == "90" and
                "--strict-seq-len" in command and "--a1-pool" in command and
                "--od" not in command and "--pmc" not in command and
                "--split" not in command,
                "MATRIX_PROPOSAL_CAPS", f"remote command {index}")
        if index % 2 == 0:
            require("--compute-dtype" not in command and "fp32-build/train" in command[0],
                    "MATRIX_PROPOSAL_FP32", f"remote command {index}")
        else:
            require("--compute-dtype" in command and
                    command[command.index("--compute-dtype") + 1] == "bf16" and
                    "bf16-build/train" in command[0],
                    "MATRIX_PROPOSAL_BF16", f"remote command {index}")
    return commands, proposal["commands_sha256"]


def _training_job(matrix):
    jobs = [job for job in matrix.get("jobs", [])
            if isinstance(job, dict) and job.get("kind") == "bf16-matched-train"]
    require(len(jobs) == 1, "MATRIX_TRAIN_COUNT", "exactly one matched-training job required")
    return jobs[0]


def validate_prepare_template(job, worktree):
    require("argv" not in job and "argv_sha256" not in job and
            job.get("execute_binding") == UNLOCK_SCHEMA,
            "TRAIN_EXECUTE_BINDING", "training requires lead-unlock-v1, not a placeholder argv")
    template = job.get("prepare_template")
    require(isinstance(template, dict) and
            set(template) == {"argv", "run_dir", "mode", "adapter_path",
                              "review_json_binding", "review_sha256_binding"},
            "TRAIN_TEMPLATE_SCHEMA", "prepare template fields differ")
    run_dir = training_run_dir(worktree["head"])
    path_marker = {"bind": "review.path"}
    sha_marker = {"bind": "review.sha256"}
    expected_argv = [
        str(local.MODAL_PYTHON), str(ROOT / ADAPTER_REL),
        "--prepare", "--run-dir", str(run_dir),
        "--review-json", path_marker,
        "--review-sha256", sha_marker,
    ]
    require(template.get("argv") == expected_argv and
            template.get("run_dir") == str(run_dir) and
            template.get("mode") == "--prepare" and
            template.get("adapter_path") == str(ROOT / ADAPTER_REL) and
            template.get("review_json_binding") == "independent-review-v1.path" and
            template.get("review_sha256_binding") == "independent-review-v1.sha256" and
            job.get("prepare_template_sha256") == local.combined_sha(template) and
            job.get("output_dir") == str(run_dir),
            "TRAIN_TEMPLATE_PIN", "prepare template/static run namespace differs")
    def no_placeholder(value):
        if isinstance(value, str):
            return HEX64.fullmatch(value) is None and not re.search(
                r"pending|unknown|placeholder|todo|<[^>]+>", value, re.IGNORECASE)
        if isinstance(value, list):
            return all(no_placeholder(item) for item in value)
        if isinstance(value, dict):
            return all(no_placeholder(item) for item in value.values())
        return value is not None
    require(no_placeholder(template), "TRAIN_TEMPLATE_PLACEHOLDER",
            "unknown review/launch hashes may not be placeholders")
    return template


def materialize_prepare_argv(matrix, review_path, review_sha):
    review_path = Path(review_path)
    require(review_path.is_absolute() and _valid_sha(review_sha),
            "PREPARE_REVIEW_IDENTITY", "actual review path/SHA required")
    job = _training_job(matrix)
    template = job.get("prepare_template", {})
    require(job.get("prepare_template_sha256") == local.combined_sha(template),
            "PREPARE_TEMPLATE_SHA", "prepare template changed")
    argv = []
    for part in template.get("argv", []):
        if part == {"bind": "review.path"}:
            argv.append(str(review_path))
        elif part == {"bind": "review.sha256"}:
            argv.append(review_sha)
        else:
            require(isinstance(part, str) and part,
                    "PREPARE_TEMPLATE_SUBSTITUTION", "invalid template component")
            argv.append(part)
    return argv


def validate_matrix(matrix, worktree):
    require(matrix.get("schema") == MATRIX_SCHEMA and
            matrix.get("status") == "REGISTERED__AWAITING_INDEPENDENT_AND_LEAD_UNLOCK" and
            matrix.get("integration_head") == worktree["head"] and
            matrix.get("envelope_sha256") == ENVELOPE_SHA and
            matrix.get("add3_sha256") == ADD3_SHA and
            matrix.get("add4_sha256") == ADD4_SHA and
            matrix.get("artifact_root") == str(ARTIFACT_ROOT) and
            matrix.get("adapter_sha256") == worktree["adapter_sha256"] and
            matrix.get("support_files") == worktree["support_files"] and
            matrix.get("run_root") == str(run_root(worktree["head"])),
            "MATRIX_SCOPE", "matrix v2 does not bind exact HEAD/support/run root")
    lead_pin_binding = matrix.get("lead_pin")
    validate_lead_pin(lead_pin_binding, worktree)
    preparation, expected_capacity_argv = validate_preparation(
        matrix.get("capacity_preparation"), worktree, lead_pin_binding)
    require(matrix.get("carry_forward") == preparation.get("carry_forward"),
            "MATRIX_CARRY_FORWARD", "matrix does not explicitly pin every carried file")
    proposal_binding = matrix.get("remote_command_proposal")
    remote_commands, remote_commands_sha = validate_remote_proposal(
        proposal_binding, worktree, lead_pin_binding)
    require(matrix.get("remote_commands") == remote_commands and
            matrix.get("remote_commands_sha256") == remote_commands_sha,
            "MATRIX_REMOTE_COMMANDS", "matrix does not bind exact remote commands")
    jobs = matrix.get("jobs")
    require(isinstance(jobs, list) and 1 <= len(jobs) <= MAX_SUBMISSIONS,
            "MATRIX_JOB_COUNT", "one to six registered jobs required")
    require(matrix.get("track_usd_cap") == TRACK_USD_CAP and
            matrix.get("max_submissions") == MAX_SUBMISSIONS,
            "MATRIX_TRACK_CAPS", "track caps differ")
    identifiers = set()
    projected_values = []
    common = {
        "job_id", "kind", "provider", "gpu", "sm_major", "code_head",
        "image_sha256", "runner_sha256", "driver_sha256", "matcher_sha256",
        "data_manifest_sha256", "init_sha256", "num_params", "token_shape",
        "valid_lengths", "steps", "processes", "matched_group",
        "matched_init_sha256", "projected_spend_usd", "output_dir",
        "eval_only", "flock_owner",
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
        run_output = (output != run_root(worktree["head"]) and
                      run_root(worktree["head"]) in output.parents)
        carried_capacity_output = (job["kind"] == "capacity-infer" and
                                   output == carry_pack_path())
        require(output.is_absolute() and (run_output or carried_capacity_output) and
                type(job["eval_only"]) is bool and
                job["flock_owner"] in ("gate", "runner"),
                "MATRIX_OUTPUT", job["job_id"])
        if job["kind"] == "capacity-infer":
            argv = job.get("argv")
            require(isinstance(argv, list) and argv and
                    all(isinstance(part, str) and part for part in argv) and
                    job.get("argv_sha256") == local.combined_sha(argv) and
                    argv[0] == str(local.MODAL_PYTHON),
                    "MATRIX_ARGV_SHA", job["job_id"])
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
                    argv[argv.index("--budget") + 1] == "600" and
                    output == Path(preparation["pack"]["path"]),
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
                    job.get("remote_command_proposal") == proposal_binding and
                    job.get("remote_commands") == remote_commands and
                    job.get("remote_commands_sha256") == remote_commands_sha,
                    "TRAIN_STATIC_PINS", job["job_id"])
            validate_prepare_template(job, worktree)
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
    global ACTIVE_REVIEW, ACTIVE_MATRIX
    review = PINNED_VALIDATE_REVIEW(path, expected_sha, worktree)
    require(review.get("envelope_sha256") == ENVELOPE_SHA and
            review.get("add3_sha256") == ADD3_SHA and
            review.get("add4_sha256") == ADD4_SHA and
            review.get("artifact_root") == str(ARTIFACT_ROOT) and
            review.get("adapter_sha256") == worktree["adapter_sha256"] and
            review.get("support_files") == worktree["support_files"] and
            review.get("matrix_schema") == MATRIX_SCHEMA,
            "REVIEW_ENVELOPE_SCOPE", "review does not bind adapter/support/matrix-v2")
    matrix_path = Path(review.get("matrix_path", ""))
    matrix = _load_private_json(matrix_path, review.get("matrix_sha256"),
                                "REVIEW_MATRIX_SHA")
    validate_matrix(matrix, worktree)
    training = _training_job(matrix)
    require(review.get("lead_pin") == matrix.get("lead_pin") and
            review.get("capacity_preparation") == matrix.get("capacity_preparation") and
            review.get("remote_command_proposal") == matrix.get("remote_command_proposal") and
            review.get("remote_commands_sha256") == matrix.get("remote_commands_sha256") and
            review.get("carry_forward") == matrix.get("carry_forward") and
            review.get("prepare_template_sha256") == training.get("prepare_template_sha256") and
            review.get("execute_binding") == UNLOCK_SCHEMA,
            "REVIEW_V2_BINDINGS", "review does not bind every matrix-v2 static/template pin")
    ACTIVE_REVIEW = review
    ACTIVE_MATRIX = matrix
    return review


def _file_stat(path):
    path = Path(path)
    info = path.stat()
    return {"dev": info.st_dev, "inode": info.st_ino,
            "ctime_ns": info.st_ctime_ns, "mode": local.mode_string(path)}


def _require_file_stat(expected, path, code):
    require(isinstance(expected, dict) and
            set(expected) == {"dev", "inode", "ctime_ns", "mode"} and
            expected == _file_stat(path), code, str(path))


def _write_record(path, record):
    data = (json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    local.private_file(Path(path), data)
    return sha256_file(path)


def _option(args, name):
    require(args.count(name) == 1 and args.index(name) + 1 < len(args),
            "ARGV_OPTION", name)
    value = args[args.index(name) + 1]
    require(isinstance(value, str) and value and not value.startswith("--"),
            "ARGV_OPTION_VALUE", name)
    return value


def write_prepare_invocation(review, matrix, review_path, review_sha, argv):
    training = _training_job(matrix)
    run_dir = Path(training["output_dir"])
    head = matrix["integration_head"]
    require(run_dir.parent == run_root(head) and
            run_dir.parent.is_dir() and not run_dir.parent.is_symlink() and
            local.mode_string(run_dir.parent) == "0700" and
            not run_dir.exists() and not run_dir.is_symlink(),
            "PREPARE_RUN_NAMESPACE", str(run_dir))
    record = {
        "schema": PREPARE_RECORD_SCHEMA,
        "integration_head": head,
        "adapter_sha256": matrix["adapter_sha256"],
        "add4_sha256": ADD4_SHA,
        "artifact_root": str(ARTIFACT_ROOT),
        "matrix_path": review["matrix_path"],
        "matrix_sha256": review["matrix_sha256"],
        "review_path": str(review_path),
        "review_sha256": review_sha,
        "review_stat": _file_stat(review_path),
        "run_dir": str(run_dir),
        "argv": argv,
        "argv_sha256": local.combined_sha(argv),
        "prepare_template_sha256": training["prepare_template_sha256"],
        "remote_commands_sha256": matrix["remote_commands_sha256"],
        "created_epoch": time.time(),
    }
    path = prepare_record_path(run_dir)
    digest = _write_record(path, record)
    return path, digest, record


def prepare_main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    module = install()
    require(args.count("--prepare") == 1 and "--execute" not in args,
            "PREPARE_MODE", "exactly one prepare mode required")
    review_path = Path(_option(args, "--review-json"))
    review_sha = _option(args, "--review-sha256")
    run_dir = Path(_option(args, "--run-dir"))
    worktree = validate_worktree()
    validate_authority()
    module.LOG_ROOT = run_root(worktree["head"])
    review = validate_review(review_path, review_sha, worktree)
    matrix = ACTIVE_MATRIX
    training = _training_job(matrix)
    require(run_dir == Path(training["output_dir"]), "PREPARE_RUN_DIR", str(run_dir))
    expected = materialize_prepare_argv(matrix, review_path, review_sha)
    actual = module.full_shell_argv(args)
    require(actual == expected, "PREPARE_ARGV_MISMATCH",
            f"actual prepare argv {actual!r} != reviewed template {expected!r}")
    write_prepare_invocation(review, matrix, review_path, review_sha, actual)
    return module.main(args)


def _unlock_binding(value, fields, code):
    require(isinstance(value, dict) and set(value) == set(fields), code, str(value))
    return value


def validate_execute_unlock(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    module = install()
    require(args.count("--execute") == 1 and "--prepare" not in args,
            "EXECUTE_MODE", "exactly one execute mode required")
    launch_option = Path(_option(args, "--launch"))
    launch_payload_option = _option(args, "--launch-sha256")
    unlock_raw_path = os.environ.get(UNLOCK_PATH_ENV, "")
    unlock_sha = os.environ.get(UNLOCK_SHA_ENV, "")
    require(unlock_raw_path and _valid_sha(unlock_sha),
            "LEAD_UNLOCK_MISSING", "external lead unlock path/SHA required")
    unlock_path = Path(unlock_raw_path)
    unlock = _load_private_json(unlock_path, unlock_sha, "LEAD_UNLOCK_SHA")
    _unlock_binding(unlock, (
        "schema", "status", "lead", "integration_head", "adapter_sha256",
        "envelope_sha256", "add3_sha256", "add4_sha256", "artifact_root",
        "lead_pin", "matrix_path", "matrix_sha256", "carry_forward", "review",
        "prepare", "preexec", "package", "evidence", "launch", "execute",
        "built_remote_commands"),
        "LEAD_UNLOCK_SCHEMA")
    require(unlock["schema"] == UNLOCK_SCHEMA and
            unlock["status"] == "LEAD_UNLOCKED__EXECUTE_REHASH_REQUIRED" and
            unlock["lead"] == "lead" and
            unlock["envelope_sha256"] == ENVELOPE_SHA and
            unlock["add3_sha256"] == ADD3_SHA and
            unlock["add4_sha256"] == ADD4_SHA and
            unlock["artifact_root"] == str(ARTIFACT_ROOT),
            "LEAD_UNLOCK_SCOPE", "valid external lead unlock required")
    worktree = validate_worktree()
    validate_authority()
    module.LOG_ROOT = run_root(worktree["head"])
    require(unlock["integration_head"] == worktree["head"] and
            unlock["adapter_sha256"] == worktree["adapter_sha256"],
            "LEAD_UNLOCK_HEAD", "unlock HEAD/adapter mismatch")
    review_bind = _unlock_binding(unlock["review"],
        ("path", "sha256", "dev", "inode", "ctime_ns", "mode"), "LEAD_UNLOCK_REVIEW")
    review = validate_review(review_bind["path"], review_bind["sha256"], worktree)
    matrix = ACTIVE_MATRIX
    require(unlock["matrix_path"] == review["matrix_path"] and
            unlock["matrix_sha256"] == review["matrix_sha256"] and
            unlock["lead_pin"] == matrix["lead_pin"] and
            unlock["carry_forward"] == matrix["carry_forward"],
            "LEAD_UNLOCK_MATRIX", "unlock matrix/lead-pin/carry-forward mismatch")
    _require_file_stat({key: review_bind[key] for key in ("dev", "inode", "ctime_ns", "mode")},
                       review_bind["path"], "LEAD_UNLOCK_REVIEW_INODE")
    training = _training_job(matrix)
    run_dir = Path(training["output_dir"])

    prepare_bind = _unlock_binding(unlock["prepare"],
        ("record_path", "record_sha256", "argv", "argv_sha256"), "LEAD_UNLOCK_PREPARE")
    prepare_record = _load_private_json(prepare_bind["record_path"],
                                        prepare_bind["record_sha256"],
                                        "LEAD_UNLOCK_PREPARE_RECORD_SHA")
    expected_prepare = materialize_prepare_argv(matrix, review_bind["path"],
                                                review_bind["sha256"])
    require(prepare_bind["argv"] == expected_prepare and
            prepare_bind["argv_sha256"] == local.combined_sha(expected_prepare) and
            prepare_record.get("schema") == PREPARE_RECORD_SCHEMA and
            prepare_record.get("integration_head") == worktree["head"] and
            prepare_record.get("adapter_sha256") == worktree["adapter_sha256"] and
            prepare_record.get("add4_sha256") == ADD4_SHA and
            prepare_record.get("artifact_root") == str(ARTIFACT_ROOT) and
            prepare_record.get("matrix_path") == review["matrix_path"] and
            prepare_record.get("matrix_sha256") == review["matrix_sha256"] and
            prepare_record.get("review_path") == review_bind["path"] and
            prepare_record.get("review_sha256") == review_bind["sha256"] and
            prepare_record.get("review_stat") == _file_stat(review_bind["path"]) and
            prepare_record.get("run_dir") == str(run_dir) and
            prepare_record.get("argv") == expected_prepare and
            prepare_record.get("argv_sha256") == local.combined_sha(expected_prepare) and
            prepare_record.get("prepare_template_sha256") == training["prepare_template_sha256"] and
            prepare_record.get("remote_commands_sha256") == matrix["remote_commands_sha256"],
            "LEAD_UNLOCK_PREPARE_IDENTITY", "prepare record/argv/review mismatch")

    launch_bind = _unlock_binding(unlock["launch"],
        ("path", "file_sha256", "payload_sha256", "dev", "inode", "ctime_ns", "mode"),
        "LEAD_UNLOCK_LAUNCH")
    require(launch_bind["path"] == str(launch_option) and
            launch_bind["payload_sha256"] == launch_payload_option,
            "LEAD_UNLOCK_LAUNCH_ARGV", "launch argv option mismatch")
    launch = _load_private_json(launch_bind["path"], launch_bind["file_sha256"],
                                "LEAD_UNLOCK_LAUNCH_FILE_SHA")
    _require_file_stat({key: launch_bind[key] for key in ("dev", "inode", "ctime_ns", "mode")},
                       launch_bind["path"], "LEAD_UNLOCK_LAUNCH_INODE")
    payload = launch.get("payload")
    require(isinstance(payload, dict) and
            local.combined_sha(payload) == launch_bind["payload_sha256"] and
            payload.get("run_dir") == str(run_dir) and
            Path(launch_bind["path"]).parent == run_dir and
            local.mode_string(run_dir) == "0700" and
            payload.get("review_path") == review_bind["path"] and
            payload.get("review_sha256") == review_bind["sha256"],
            "LEAD_UNLOCK_LAUNCH_PAYLOAD", "launch payload/review/run-dir mismatch")
    execute_bind = _unlock_binding(unlock["execute"], ("argv", "argv_sha256"),
                                   "LEAD_UNLOCK_EXECUTE")
    actual_execute = module.full_shell_argv(args)
    require(execute_bind["argv"] == actual_execute and
            execute_bind["argv_sha256"] == local.combined_sha(actual_execute) and
            launch.get("execute_argv") == actual_execute,
            "LEAD_UNLOCK_EXECUTE_ARGV", "full execute argv mismatch")

    preexec_bind = _unlock_binding(unlock["preexec"], ("path", "sha256"),
                                   "LEAD_UNLOCK_PREEXEC")
    package_bind = _unlock_binding(unlock["package"], ("path", "sha256", "bytes"),
                                   "LEAD_UNLOCK_PACKAGE")
    evidence_bind = _unlock_binding(unlock["evidence"], ("path", "sha256"),
                                    "LEAD_UNLOCK_EVIDENCE")
    require(payload.get("preexec_path") == preexec_bind["path"] and
            payload.get("preexec_sha256") == preexec_bind["sha256"] and
            payload.get("package_path") == package_bind["path"] and
            payload.get("package_sha256") == package_bind["sha256"] and
            payload.get("package_bytes") == package_bind["bytes"] and
            payload.get("evidence_path") == evidence_bind["path"] and
            payload.get("evidence_sha256") == evidence_bind["sha256"],
            "LEAD_UNLOCK_PACKAGE_BINDINGS", "launch/preexec/package/evidence mismatch")
    preexec = _load_private_json(preexec_bind["path"], preexec_bind["sha256"],
                                 "LEAD_UNLOCK_PREEXEC_SHA")
    evidence = _load_private_json(evidence_bind["path"], evidence_bind["sha256"],
                                  "LEAD_UNLOCK_EVIDENCE_SHA")
    package_path = Path(package_bind["path"])
    require(package_path.is_file() and not package_path.is_symlink() and
            local.mode_string(package_path) == "0600" and
            package_path.stat().st_size == package_bind["bytes"] and
            sha256_file(package_path) == package_bind["sha256"],
            "LEAD_UNLOCK_PACKAGE_SHA", str(package_path))
    built = _unlock_binding(unlock["built_remote_commands"],
                            ("commands", "commands_sha256"), "LEAD_UNLOCK_BUILT_COMMANDS")
    require(built["commands"] == matrix["remote_commands"] and
            built["commands_sha256"] == matrix["remote_commands_sha256"] ==
            local.combined_sha(built["commands"]) and
            preexec.get("expected_training_argv") == built["commands"] and
            evidence.get("expected_training_argv") == built["commands"] and
            preexec.get("expected_training_argv_sha256") == built["commands_sha256"] and
            evidence.get("expected_training_argv_sha256") == built["commands_sha256"],
            "LEAD_UNLOCK_BUILT_COMMAND_MISMATCH", "actual built remote commands differ")
    result_path = run_dir / "execution-result.json"
    require(not result_path.exists() and not result_path.is_symlink(),
            "EXECUTION_RESULT_EXISTS", str(result_path))
    consumed_path = run_dir / "execute-gate-consumed.json"
    require(not consumed_path.exists() and not consumed_path.is_symlink(),
            "EXECUTE_GATE_CONSUMED", str(consumed_path))
    _write_record(consumed_path, {
        "schema": "pod-arch-l4-execute-gate-consumed-v1",
        "integration_head": worktree["head"],
        "unlock_path": str(unlock_path), "unlock_sha256": unlock_sha,
        "execute_argv": actual_execute,
        "execute_argv_sha256": local.combined_sha(actual_execute),
        "launch_stat": _file_stat(launch_bind["path"]),
        "created_epoch": time.time(),
    })
    return unlock


def execute_main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    module = install()
    validate_execute_unlock(args)
    return module.main(args)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if "--prepare" in args:
        return prepare_main(args)
    if "--execute" in args:
        return execute_main(args)
    return install().main(args)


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
    raise SystemExit(main())
