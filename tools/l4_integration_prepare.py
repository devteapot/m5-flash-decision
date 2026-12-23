#!/usr/bin/env python3
"""Generate fresh seed-123 L4 capacity inputs and stop at a Modal dry-run.

Only metadata and vocab are read from the pinned reference. Token rows are new
synthetic allocation stress. The carrier is a new host-initialized checkpoint,
not a trained or consumed artifact. This tool has no provider execute path.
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
ARTIFACT_ROOT = Path("/mnt/ssd/m5-datasets/pod-arch-l4-integration")
REFERENCE = Path("/mnt/ssd/m5-datasets/stage1-arm2-t1024-4083131")
REFERENCE_META_SHA = "1484d297ba76b43f433c46823b931430a8652d29e23d12ea2406d0146de34a9a"
REFERENCE_VOCAB_SHA = "655e7d9c533da5c62dd4f8ecb80b103c750fbfc36322d76786463fbf92ae0d45"
ROLE_IMAGE_SHA = "515b681a487fef0fa1f47c606f528b117a8ae39fe5d804593f9d9bb2b1a36216"
SEED = 123
ROWS = 16
BUDGET = 600
TEMP_PACK = ROOT / "data/l4-integration-t2304-seed123"
REFERENCE_VIEW = ARTIFACT_ROOT / "reference-t2304-seed123"
PACK = ARTIFACT_ROOT / "capacity-t2304-seed123"
CARRIER = ARTIFACT_ROOT / "init-t2304-seed123.bin"
PREPARATION = ARTIFACT_ROOT / "preparation-seed123.json"
HOST_LOG = ARTIFACT_ROOT / "host-preflight-seed123.log"
DRY_RUN_LOG = ARTIFACT_ROOT / "modal-dry-run-seed123.log"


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


def private_tree(path):
    for item in [Path(path), *Path(path).rglob("*")]:
        require(not item.is_symlink(), "SYMLINK_OUTPUT", str(item))
        os.chmod(item, 0o700 if item.is_dir() else 0o600)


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
    private_dir(ARTIFACT_ROOT)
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
        "derived_meta_sha256": sha256_file(REFERENCE_VIEW / "meta.json"),
        "rows_read": 0, "token_rows_copied": 0,
    }


def generate_pack():
    require(not TEMP_PACK.exists() and not TEMP_PACK.is_symlink() and
            not PACK.exists() and not PACK.is_symlink(),
            "PACK_OUTPUT_EXISTS", str(PACK))
    manifest = synthetic.build_pack(REFERENCE_VIEW, TEMP_PACK,
                                    rows=ROWS, seed=SEED, spec=synthetic.ARM2)
    private_tree(TEMP_PACK)
    shutil.move(str(TEMP_PACK), str(PACK))
    private_tree(PACK)
    require(sha256_file(PACK / "manifest.json") == manifest["manifest_sha256"],
            "PACK_MOVE_SHA", str(PACK))
    return manifest


def generate_carrier_and_preflight():
    require(not CARRIER.exists() and not CARRIER.is_symlink(),
            "CARRIER_EXISTS", str(CARRIER))
    compiler = shutil.which("g++")
    require(compiler is not None, "HOST_COMPILER_MISSING", "g++")
    with tempfile.TemporaryDirectory(prefix="l4-integration-host-") as temporary:
        executable = Path(temporary) / "l4_sm89_cpu_tool"
        compile_argv = [compiler, "-std=c++17", "-O2", "-I", str(ROOT),
                        str(ROOT / "tools/l4_sm89_cpu_tool.cpp"), "-o", str(executable)]
        run_argv(compile_argv, timeout=120)
        os.chmod(executable, 0o700)
        carrier_argv = [str(executable), "make-carrier", str(PACK), str(CARRIER), str(SEED)]
        carrier_result = run_argv(carrier_argv, timeout=120)
        os.chmod(CARRIER, 0o600)
        preflight_argv = [str(executable), "preflight", str(PACK), str(CARRIER), "val", "1"]
        preflight_result = run_argv(preflight_argv, timeout=120, log_path=HOST_LOG)
        binary_sha = sha256_file(executable)
    carrier_text = carrier_result.stdout.decode("utf-8", "replace")
    carrier_match = re.search(
        r"L4_SM89_CARRIER_OK seed=(\d+) num_params=(\d+) bytes=(\d+) sha256=([0-9a-f]{64})",
        carrier_text)
    require(carrier_match is not None, "CARRIER_MARKER", "missing carrier aggregate")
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
            int(values[11]) == CARRIER.stat().st_size,
            "PREFLIGHT_IDENTITY", preflight_text)
    require(carrier_match.group(1) == str(SEED) and
            carrier_match.group(2) == values[3] and
            carrier_match.group(3) == values[11] and
            carrier_match.group(4) == sha256_file(CARRIER),
            "CARRIER_IDENTITY", carrier_text)
    return {
        "compiler": compiler, "compile_argv": compile_argv,
        "compile_argv_sha256": combined_sha(compile_argv),
        "host_binary_sha256": binary_sha,
        "carrier_argv": carrier_argv, "carrier_argv_sha256": combined_sha(carrier_argv),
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
    args = parser.parse_args(argv)
    os.umask(0o077)
    require(Path(sys.executable).resolve() == PYTHON.resolve(),
            "PYTHON_IDENTITY", sys.executable)
    require(re.fullmatch(r"[0-9a-f]{40}", args.expect_head) is not None,
            "HEAD_FORMAT", args.expect_head)
    require(git_output("rev-parse", "HEAD") == args.expect_head and
            not git_output("status", "--porcelain", "--untracked-files=all"),
            "EXACT_CLEAN_HEAD", args.expect_head)
    require(not PREPARATION.exists() and not PREPARATION.is_symlink(),
            "PREPARATION_EXISTS", str(PREPARATION))
    reference = write_reference_view()
    manifest = generate_pack()
    carrier = generate_carrier_and_preflight()
    dry = dry_run(args.expect_head)
    require(git_output("rev-parse", "HEAD") == args.expect_head and
            not git_output("status", "--porcelain", "--untracked-files=all"),
            "POST_PREPARE_HEAD", args.expect_head)
    record = {
        "schema": "pod-arch-l4-capacity-preparation-v1",
        "status": "CPU_PREPARATION_PASS__MODAL_DRY_RUN_ONLY__NO_PROVIDER_CALL",
        "integration_head": args.expect_head,
        "python": str(PYTHON), "python_sha256": sha256_file(PYTHON),
        "seed": SEED, "rows": ROWS, "budget_seconds": BUDGET,
        "reference": reference,
        "pack": {
            "path": str(PACK), "manifest_sha256": manifest["manifest_sha256"],
            "token_shape": manifest["token_shape"],
            "valid_lengths": {"min": manifest["len_min"], "max": manifest["len_max"]},
            "synthetic": True, "allocation_stress_only": True,
            "quality_evidence": False,
        },
        "carrier": carrier,
        "dry_run": dry,
        "provider_calls": 0, "gpu_calls": 0, "training_processes": 0,
        "consumed_artifact_reuse": False,
    }
    private_file(PREPARATION,
                 (json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
    print(json.dumps({"status": record["status"], "preparation": str(PREPARATION),
                      "preparation_sha256": sha256_file(PREPARATION),
                      "manifest_sha256": manifest["manifest_sha256"],
                      "checkpoint_sha256": carrier["checkpoint_sha256"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
