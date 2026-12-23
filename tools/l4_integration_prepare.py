#!/usr/bin/env python3
"""Verify carried seed-123 synthetic inputs and stop at a Modal dry-run.

Add4 permits only the exact unused approved-root pack/init bytes in place.
Fresh O_EXCL namespace records, logs, and reference metadata are created for the
new HEAD; carried files are recursively rehashed and never modified. No provider
execute path exists.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import l4_sm89_make_synthetic as synthetic  # noqa: E402

PYTHON = Path("/home/carlid/.local/share/uv/tools/modal/bin/python")
OLD_ARTIFACT_ROOT = Path("/mnt/ssd/m5-datasets/pod-arch-l4-integration")
ARTIFACT_ROOT = Path("/mnt/ssd/m5-datasets/pod-arch-l4-integration-5f32307")
NAMESPACE_ROOT = ARTIFACT_ROOT
REPO = Path("/home/carlid/dev/m5-rig")
CPU_BASE_HEAD = "5f32307d502eb6c028474d7ea729cf454fff37bc"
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
ENVELOPE_SHA = "afbaf18a086cfd9f6da4b05126f8a734b3cc9473fd313c6770df1c446d70bb53"
LEAD_PIN_SCHEMA = "lead-l4-head-pin-v1"
ADAPTER_REL = "tools/bf16_l4_envelope_adapter.py"
REFERENCE = Path("/mnt/ssd/m5-datasets/stage1-arm2-t1024-4083131")
REFERENCE_META_SHA = "1484d297ba76b43f433c46823b931430a8652d29e23d12ea2406d0146de34a9a"
REFERENCE_VOCAB_SHA = "655e7d9c533da5c62dd4f8ecb80b103c750fbfc36322d76786463fbf92ae0d45"
ROLE_IMAGE_SHA = "515b681a487fef0fa1f47c606f528b117a8ae39fe5d804593f9d9bb2b1a36216"
SEED = 123
ROWS = 16
BUDGET = 600
REFERENCE_VIEW = NAMESPACE_ROOT / "reference-t2304-seed123"
PACK = ARTIFACT_ROOT / "capacity-t2304-seed123"
CARRIER = ARTIFACT_ROOT / "init-t2304-seed123.bin"
PREPARATION = NAMESPACE_ROOT / "preparation-seed123.json"
HOST_LOG = NAMESPACE_ROOT / "host-preflight-seed123.log"
DRY_RUN_LOG = NAMESPACE_ROOT / "modal-dry-run-seed123.log"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode()


def combined_sha(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def require(condition, code, message):
    if not condition:
        raise RuntimeError(f"{code}: {message}")


def private_dir(path):
    path = Path(path)
    if path.exists() or path.is_symlink():
        require(path.is_dir() and not path.is_symlink() and
                stat.S_IMODE(path.stat().st_mode) == 0o700,
                "PRIVATE_DIR_INVALID", str(path))
    else:
        path.mkdir(parents=True, mode=0o700)
        os.chmod(path, 0o700)
    return path


def namespace_relative(head):
    require(re.fullmatch(r"[0-9a-f]{40}", head) is not None, "HEAD_FORMAT", head)
    return Path("runs") / head / "capacity-seed123"


def carry_pack_path():
    return ARTIFACT_ROOT / "capacity-t2304-seed123"


def carry_init_path():
    return ARTIFACT_ROOT / "init-t2304-seed123.bin"


def carry_preparation_path():
    return ARTIFACT_ROOT / "preparation-seed123.json"


def old_preparation_path():
    return OLD_ARTIFACT_ROOT / "preparation-seed123.json"


def create_new_namespace(home, relative):
    home = Path(home)
    relative = Path(relative)
    require(home.is_dir() and not home.is_symlink() and
            stat.S_IMODE(home.stat().st_mode) == 0o700,
            "ARTIFACT_ROOT_INVALID", str(home))
    require(not relative.is_absolute() and relative.parts and
            all(part not in ("", ".", "..") for part in relative.parts),
            "NAMESPACE_INVALID", str(relative))
    current = home
    for part in relative.parts[:-1]:
        current = current / part
        if current.exists() or current.is_symlink():
            require(current.is_dir() and not current.is_symlink() and
                    stat.S_IMODE(current.stat().st_mode) == 0o700,
                    "NAMESPACE_PARENT_INVALID", str(current))
        else:
            try:
                os.mkdir(current, 0o700)
            except FileExistsError:
                require(current.is_dir() and not current.is_symlink() and
                        stat.S_IMODE(current.stat().st_mode) == 0o700,
                        "NAMESPACE_PARENT_INVALID", str(current))
    final = current / relative.parts[-1]
    require(not final.exists() and not final.is_symlink(),
            "NAMESPACE_EXISTS", str(final))
    try:
        os.mkdir(final, 0o700)
    except FileExistsError:
        raise RuntimeError(f"NAMESPACE_EXISTS: {final}")
    os.chmod(final, 0o700)
    return final


def load_private_json(path, expected_sha):
    path = Path(path)
    require(path.is_absolute() and path.is_file() and not path.is_symlink() and
            stat.S_IMODE(path.stat().st_mode) == 0o600 and
            re.fullmatch(r"[0-9a-f]{64}", expected_sha) is not None and
            sha256_file(path) == expected_sha,
            "PRIVATE_JSON_SHA", str(path))
    return json.loads(path.read_text(encoding="utf-8"))


def load_add4_authority():
    require(ADD4_PATH.is_file() and not ADD4_PATH.is_symlink() and
            sha256_file(ADD4_PATH) == ADD4_SHA, "ADD4_SHA", str(ADD4_PATH))
    add4 = json.loads(ADD4_PATH.read_text(encoding="utf-8"))
    amendment = add4.get("artifact_root_amendment", {})
    artifacts = add4.get("verified_candidate_artifacts", {})
    observed = artifacts.get("observed_candidate_state", {})
    require(add4.get("schema") == "lead-l4-argv-unlock-addendum4-v1" and
            add4.get("status") == "NEW_HEAD_ADD3_SELECTED__EXTERNAL_VALIDATOR_WRAPPER_DENIED__NEXT_HEAD_ROOT_AND_UNUSED_SYNTHETIC_INPUT_CARRY_FORWARD_RULED__NO_MATRIX_OR_PROVIDER" and
            add4.get("supersedes", {}).get("add3_sha256") == ADD3_SHA and
            add4.get("ruling", {}).get("choice") == "new-HEAD add3" and
            add4.get("ruling", {}).get("external_wrapper_per_add1") is False and
            amendment.get("approved_root_for_next_new_head_only") == str(ARTIFACT_ROOT) and
            amendment.get("old_root") == str(OLD_ARTIFACT_ROOT) and
            amendment.get("old_root_preserved") is True and
            add4.get("carry_forward", {}).get("unused_synthetic_data_bytes_only") is True and
            artifacts.get("preparation", {}).get("path") == str(carry_preparation_path()) and
            artifacts.get("preparation", {}).get("sha256") == CARRY_PREPARATION_SHA and
            artifacts.get("binding", {}).get("path") == CARRY_BINDING_RECORD_REL and
            artifacts.get("binding", {}).get("sha256") == CARRY_BINDING_SHA and
            artifacts.get("old_preparation", {}).get("path") == str(old_preparation_path()) and
            artifacts.get("old_preparation", {}).get("sha256") == OLD_PREPARATION_SHA and
            observed.get("provider_calls") == 0 and observed.get("gpu_calls") == 0 and
            observed.get("training_processes") == 0 and
            observed.get("consumed_artifact_reuse") is False and
            observed.get("pack_manifest_sha256") == CARRY_PACK_MANIFEST_SHA and
            observed.get("init_checkpoint_sha256") == CARRY_INIT_SHA,
            "ADD4_SCOPE", "add4 root/candidate authority differs")
    for root in (ARTIFACT_ROOT, OLD_ARTIFACT_ROOT):
        require(root.is_dir() and not root.is_symlink() and
                stat.S_IMODE(root.stat().st_mode) == 0o700,
                "ADD4_ROOT_MODE", str(root))
    return add4


def recursive_private_map(root):
    root = Path(root)
    require(root.is_dir() and not root.is_symlink() and
            stat.S_IMODE(root.stat().st_mode) == 0o700,
            "CARRY_ROOT_MODE", str(root))
    directories = {".": "0700"}
    files = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        require(not path.is_symlink(), "CARRY_SYMLINK", str(path))
        if path.is_dir():
            require(stat.S_IMODE(path.stat().st_mode) == 0o700,
                    "CARRY_DIR_MODE", str(path))
            directories[relative] = "0700"
        else:
            require(path.is_file() and stat.S_IMODE(path.stat().st_mode) == 0o600,
                    "CARRY_FILE_MODE", str(path))
            files[relative] = {"sha256": sha256_file(path),
                               "bytes": path.stat().st_size, "mode": "0600"}
    return directories, files


def validate_source_records():
    source = load_private_json(carry_preparation_path(), CARRY_PREPARATION_SHA)
    require(source.get("schema") == "pod-arch-l4-capacity-preparation-v1" and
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
            "CARRY_SOURCE_PREPARATION_SCOPE", "candidate is not unused synthetic input")
    binding = load_private_json(CARRY_BINDING_PATH, CARRY_BINDING_SHA)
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
    load_private_json(old_preparation_path(), OLD_PREPARATION_SHA)


def verify_carry_forward():
    load_add4_authority()
    validate_source_records()
    directories, files = recursive_private_map(carry_pack_path())
    manifest = load_private_json(carry_pack_path() / "manifest.json",
                                 CARRY_PACK_MANIFEST_SHA)
    manifest_files = {relative: {"sha256": row["sha256"], "bytes": row["bytes"]}
                      for relative, row in files.items() if relative != "manifest.json"}
    require(manifest.get("schema") == "l4-sm89-synthetic-pack-v1" and
            manifest.get("aggregate_only") is True and manifest.get("synthetic") is True and
            manifest.get("allocation_stress_only") is True and
            manifest.get("quality_evidence") is False and manifest.get("seed") == SEED and
            manifest.get("split") == "val" and manifest.get("rows") == ROWS and
            manifest.get("T") == synthetic.ARM2.t and
            manifest.get("V") == synthetic.ARM2.vocab_size and
            manifest.get("K") == synthetic.ARM2.k_max and
            manifest.get("token_shape") == [ROWS, synthetic.ARM2.t] and
            manifest.get("len_min") == 36 and manifest.get("len_max") == synthetic.ARM2.t and
            manifest.get("over_T") == 0 and manifest.get("missing_decides") == 0 and
            manifest.get("vocab_sha256") == REFERENCE_VOCAB_SHA and
            manifest.get("role_image_sha256") == ROLE_IMAGE_SHA and
            manifest.get("checkpoint_identity_sha256") == CARRY_CHECKPOINT_IDENTITY_SHA and
            manifest.get("files") == manifest_files and "manifest.json" in files,
            "CARRY_MANIFEST_CONTENT", "carried pack manifest shape/files differ")
    init_path = carry_init_path()
    require(init_path.is_file() and not init_path.is_symlink() and
            stat.S_IMODE(init_path.stat().st_mode) == 0o600 and
            init_path.stat().st_size == CARRY_INIT_BYTES and
            sha256_file(init_path) == CARRY_INIT_SHA,
            "CARRY_INIT_MISMATCH", str(init_path))
    carry = {
        "schema": CARRY_SCHEMA,
        "unused_synthetic_data_bytes_only": True,
        "prior_training_consumption": False,
        "rehashed_before_use": True,
        "unchanged_after_preflight": True,
        "candidate_evidence": {"provider_calls": 0, "gpu_calls": 0,
                               "training_processes": 0, "consumed_artifact_reuse": False},
        "source_preparation": {"path": str(carry_preparation_path()),
                               "sha256": CARRY_PREPARATION_SHA},
        "source_binding": {"path": str(CARRY_BINDING_PATH), "sha256": CARRY_BINDING_SHA},
        "old_root_preparation": {"path": str(old_preparation_path()),
                                 "sha256": OLD_PREPARATION_SHA, "preserved_unchanged": True},
        "pack": {"path": str(carry_pack_path()), "root_mode": "0700",
                 "manifest_sha256": CARRY_PACK_MANIFEST_SHA,
                 "directories": directories, "files": files},
        "init_checkpoint": {"path": str(init_path), "sha256": CARRY_INIT_SHA,
                            "bytes": CARRY_INIT_BYTES, "mode": "0600"},
    }
    return carry, manifest


def require_carry_unchanged(carry):
    directories, files = recursive_private_map(carry_pack_path())
    require(directories == carry["pack"]["directories"] and
            files == carry["pack"]["files"] and
            carry_init_path().is_file() and not carry_init_path().is_symlink() and
            stat.S_IMODE(carry_init_path().stat().st_mode) == 0o600 and
            sha256_file(carry_init_path()) == carry["init_checkpoint"]["sha256"] and
            carry_init_path().stat().st_size == carry["init_checkpoint"]["bytes"] and
            carry_preparation_path().is_file() and not carry_preparation_path().is_symlink() and
            sha256_file(carry_preparation_path()) == CARRY_PREPARATION_SHA and
            stat.S_IMODE(carry_preparation_path().stat().st_mode) == 0o600 and
            CARRY_BINDING_PATH.is_file() and not CARRY_BINDING_PATH.is_symlink() and
            sha256_file(CARRY_BINDING_PATH) == CARRY_BINDING_SHA and
            stat.S_IMODE(CARRY_BINDING_PATH.stat().st_mode) == 0o600 and
            old_preparation_path().is_file() and not old_preparation_path().is_symlink() and
            sha256_file(old_preparation_path()) == OLD_PREPARATION_SHA and
            stat.S_IMODE(old_preparation_path().stat().st_mode) == 0o600,
            "CARRY_CHANGED", "carried bytes/modes or preserved records changed")


def configure_namespace(head, adapter_sha, namespace, lead_pin_path, lead_pin_sha):
    global NAMESPACE_ROOT, REFERENCE_VIEW, PACK, CARRIER, PREPARATION
    global HOST_LOG, DRY_RUN_LOG
    load_add4_authority()
    require(re.fullmatch(r"[0-9a-f]{64}", adapter_sha) is not None and
            sha256_file(ROOT / ADAPTER_REL) == adapter_sha,
            "ADAPTER_SHA", adapter_sha)
    expected_relative = namespace_relative(head)
    require(namespace == expected_relative.as_posix(),
            "NAMESPACE_MISMATCH", str(expected_relative))
    lead_pin_path = Path(lead_pin_path)
    pin = load_private_json(lead_pin_path, lead_pin_sha)
    require(pin.get("schema") == LEAD_PIN_SCHEMA and
            pin.get("status") == "LEAD_HEAD_PINNED__FRESH_PREP_REQUIRED" and
            pin.get("integration_head") == head and
            pin.get("adapter_sha256") == adapter_sha and
            pin.get("base_head") == CPU_BASE_HEAD and
            pin.get("add3_sha256") == ADD3_SHA and
            pin.get("add4_sha256") == ADD4_SHA and
            pin.get("artifact_root") == str(ARTIFACT_ROOT) and
            pin.get("envelope_sha256") == ENVELOPE_SHA,
            "LEAD_PIN_SCOPE", "lead pin does not bind this HEAD/adapter")
    NAMESPACE_ROOT = create_new_namespace(ARTIFACT_ROOT, expected_relative)
    REFERENCE_VIEW = NAMESPACE_ROOT / "reference-t2304-seed123"
    PACK = carry_pack_path()
    CARRIER = carry_init_path()
    PREPARATION = NAMESPACE_ROOT / "preparation-seed123.json"
    HOST_LOG = NAMESPACE_ROOT / "host-preflight-seed123.log"
    DRY_RUN_LOG = NAMESPACE_ROOT / "modal-dry-run-seed123.log"
    return {"path": str(lead_pin_path), "sha256": lead_pin_sha}


def private_file(path, data):
    path = Path(path)
    private_dir(path.parent)
    require(not path.exists() and not path.is_symlink(),
            "OUTPUT_EXISTS", str(path))
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.chmod(path, 0o600)
    return path


def run_argv(argv, *, timeout, log_path=None):
    argv = [str(part) for part in argv]
    result = subprocess.run(argv, cwd=str(ROOT), capture_output=True,
                            timeout=timeout, check=False)
    if log_path is not None:
        private_file(log_path, result.stdout + result.stderr)
    require(result.returncode == 0, "COMMAND_FAILED",
            f"{argv[0]} rc={result.returncode}")
    return result


def git_output(*args):
    return run_argv(["git", "-C", str(ROOT), *args], timeout=30).stdout.decode().strip()


def write_reference_view():
    private_dir(NAMESPACE_ROOT)
    require(not REFERENCE_VIEW.exists() and not REFERENCE_VIEW.is_symlink(),
            "REFERENCE_VIEW_EXISTS", str(REFERENCE_VIEW))
    meta_path = REFERENCE / "meta.json"
    vocab_path = REFERENCE / "vocab.json"
    require(sha256_file(meta_path) == REFERENCE_META_SHA and
            sha256_file(vocab_path) == REFERENCE_VOCAB_SHA,
            "REFERENCE_SHA", str(REFERENCE))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    require(meta.get("max_seq_len") == 1024 and
            meta.get("vocab_size") == synthetic.ARM2.vocab_size and
            meta.get("k_max") == synthetic.ARM2.k_max and
            meta.get("vocab_sha256") == REFERENCE_VOCAB_SHA and
            (meta.get("option_roles") or {}).get("role_image_sha256") == ROLE_IMAGE_SHA,
            "REFERENCE_IDENTITY", str(REFERENCE))
    derived = dict(meta)
    derived["max_seq_len"] = synthetic.ARM2.t
    private_dir(REFERENCE_VIEW)
    private_file(REFERENCE_VIEW / "meta.json",
                 (json.dumps(derived, indent=2, sort_keys=True) + "\n").encode())
    private_file(REFERENCE_VIEW / "vocab.json", vocab_path.read_bytes())
    return {
        "source": str(REFERENCE), "meta_sha256": REFERENCE_META_SHA,
        "vocab_sha256": REFERENCE_VOCAB_SHA, "role_image_sha256": ROLE_IMAGE_SHA,
        "changed_fields": {"max_seq_len": [1024, synthetic.ARM2.t]},
        "view_path": str(REFERENCE_VIEW),
        "derived_meta_sha256": sha256_file(REFERENCE_VIEW / "meta.json"),
        "rows_read": 0, "token_rows_copied": 0,
    }


def preflight_carried():
    compiler = shutil.which("g++")
    require(compiler is not None, "HOST_COMPILER_MISSING", "g++")
    with tempfile.TemporaryDirectory(prefix="l4-integration-host-") as temporary:
        executable = Path(temporary) / "l4_sm89_cpu_tool"
        compile_argv = [compiler, "-std=c++17", "-O2", "-I", str(ROOT),
                        str(ROOT / "tools/l4_sm89_cpu_tool.cpp"), "-o", str(executable)]
        run_argv(compile_argv, timeout=120)
        os.chmod(executable, 0o700)
        preflight_argv = [str(executable), "preflight", str(PACK), str(CARRIER), "val", "1"]
        preflight_result = run_argv(preflight_argv, timeout=120, log_path=HOST_LOG)
        binary_sha = sha256_file(executable)
    preflight_text = preflight_result.stdout.decode("utf-8", "replace")
    preflight_match = re.search(
        r"L4_SM89_PREFLIGHT_OK T=(\d+) V=(\d+) K=(\d+) params=(\d+) N=(\d+) "
        r"token_shape=(\d+) x (\d+) len_min=(\d+) len_max=(\d+) over_T=0 "
        r"missing_decides=0 bad_token_ids=0 bad_padding=0 "
        r"vocab_sha256=([0-9a-f]{64}) role_image_sha256=([0-9a-f]{64}) "
        r"checkpoint_bytes=(\d+)", preflight_text)
    require(preflight_match is not None, "PREFLIGHT_MARKER", "missing preflight aggregate")
    values = preflight_match.groups()
    require(tuple(map(int, values[:9])) == (2304, 16374, 8, 3016576, 16, 16, 2304, 36, 2304),
            "PREFLIGHT_SHAPE", preflight_text)
    require(values[9] == REFERENCE_VOCAB_SHA and values[10] == ROLE_IMAGE_SHA and
            int(values[11]) == CARRY_INIT_BYTES and
            sha256_file(CARRIER) == CARRY_INIT_SHA,
            "PREFLIGHT_IDENTITY", preflight_text)
    return {
        "path": str(CARRIER), "carried_in_place": True,
        "compiler": compiler, "compile_argv": compile_argv,
        "compile_argv_sha256": combined_sha(compile_argv),
        "host_binary_sha256": binary_sha,
        "preflight_argv": preflight_argv,
        "preflight_argv_sha256": combined_sha(preflight_argv),
        "num_params": int(values[3]), "token_shape": [int(values[5]), int(values[6])],
        "valid_lengths": {"min": int(values[7]), "max": int(values[8])},
        "checkpoint_bytes": int(values[11]), "checkpoint_sha256": sha256_file(CARRIER),
    }


def dry_run(head):
    argv = [str(PYTHON), str(ROOT / "tools/l4_sm89_modal_run.py"),
            "--data-dir", str(PACK), "--checkpoint", str(CARRIER),
            "--expect-head", head, "--eval-only", "--a1-pool",
            "--num-examples", str(ROWS), "--seed", str(SEED),
            "--budget", str(BUDGET)]
    result = run_argv(argv, timeout=BUDGET, log_path=DRY_RUN_LOG)
    text = result.stdout.decode("utf-8", "replace")
    require("MODAL_DRY_RUN_OK provider=modal gpu=L4 budget=600" in text and
            "no app submitted" in text, "DRY_RUN_MARKER", "Modal dry-run did not pass")
    return {"argv": argv, "argv_sha256": combined_sha(argv),
            "provider_calls": 0, "apps_submitted": 0}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect-head", required=True)
    parser.add_argument("--expect-adapter-sha256", required=True)
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--lead-pin-json", required=True)
    parser.add_argument("--lead-pin-sha256", required=True)
    args = parser.parse_args(argv)
    os.umask(0o077)
    require(Path(sys.executable).resolve() == PYTHON.resolve(),
            "PYTHON_IDENTITY", sys.executable)
    require(re.fullmatch(r"[0-9a-f]{40}", args.expect_head) is not None,
            "HEAD_FORMAT", args.expect_head)
    require(git_output("rev-parse", "HEAD") == args.expect_head and
            not git_output("status", "--porcelain", "--untracked-files=all"),
            "EXACT_CLEAN_HEAD", args.expect_head)
    lead_pin = configure_namespace(
        args.expect_head, args.expect_adapter_sha256, args.namespace,
        args.lead_pin_json, args.lead_pin_sha256)
    require(not PREPARATION.exists() and not PREPARATION.is_symlink(),
            "PREPARATION_EXISTS", str(PREPARATION))
    carry, manifest = verify_carry_forward()
    reference = write_reference_view()
    carrier = preflight_carried()
    dry = dry_run(args.expect_head)
    require_carry_unchanged(carry)
    require(git_output("rev-parse", "HEAD") == args.expect_head and
            not git_output("status", "--porcelain", "--untracked-files=all") and
            sha256_file(ROOT / ADAPTER_REL) == args.expect_adapter_sha256 and
            sha256_file(args.lead_pin_json) == args.lead_pin_sha256,
            "POST_PREPARE_HEAD", args.expect_head)
    record = {
        "schema": "pod-arch-l4-capacity-preparation-v2",
        "status": "CPU_PREPARATION_PASS__MODAL_DRY_RUN_ONLY__NO_PROVIDER_CALL",
        "integration_head": args.expect_head,
        "adapter_sha256": args.expect_adapter_sha256,
        "add3_sha256": ADD3_SHA,
        "add4_sha256": ADD4_SHA,
        "artifact_root": str(ARTIFACT_ROOT),
        "namespace": args.namespace,
        "namespace_path": str(NAMESPACE_ROOT),
        "namespace_o_excl": True,
        "lead_pin": lead_pin,
        "python": str(PYTHON), "python_sha256": sha256_file(PYTHON),
        "seed": SEED, "rows": ROWS, "budget_seconds": BUDGET,
        "reference": reference,
        "carry_forward": carry,
        "pack": {
            "path": str(PACK), "manifest_sha256": CARRY_PACK_MANIFEST_SHA,
            "carried_in_place": True,
            "token_shape": manifest["token_shape"],
            "valid_lengths": {"min": manifest["len_min"], "max": manifest["len_max"]},
            "synthetic": True, "allocation_stress_only": True,
            "quality_evidence": False,
        },
        "carrier": carrier,
        "logs": {
            "host_preflight": {"path": str(HOST_LOG), "sha256": sha256_file(HOST_LOG)},
            "modal_dry_run": {"path": str(DRY_RUN_LOG), "sha256": sha256_file(DRY_RUN_LOG)},
        },
        "dry_run": dry,
        "provider_calls": 0, "gpu_calls": 0, "training_processes": 0,
        "consumed_artifact_reuse": False,
    }
    private_file(PREPARATION,
                 (json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
    print(json.dumps({"status": record["status"], "preparation": str(PREPARATION),
                      "preparation_sha256": sha256_file(PREPARATION),
                      "namespace": str(NAMESPACE_ROOT),
                      "manifest_sha256": CARRY_PACK_MANIFEST_SHA,
                      "checkpoint_sha256": carrier["checkpoint_sha256"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
