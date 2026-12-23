#!/usr/bin/env python3
"""One bounded Modal L4 compile+SASS probe for the accepted BF16 B1 plan.

Default is a local dry-run. Execution requires lead ruling b8eb2431 pins,
clean git-archive source exports, exact self/image/argv records, the runner-
held /tmp/m5-gpu-lock, and one --execute call. No training, Stage B, volume,
retry, fallback, raw-data report, or quality/timing/readiness claim is implemented.
"""
from __future__ import annotations

import argparse
import datetime as _datetime
import fcntl
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_REPO = Path("/home/carlid/dev/m5-rig/wt/pod-arch")
LOG_ROOT = Path("/home/carlid/dev/m5-rig/logs")
LOCK_PATH = "/tmp/m5-gpu-lock"
RIG_STATUS = "/home/carlid/dev/m5-rig/rig-status"
DATA_DIR = Path("/home/carlid/dev/m5-rig/wt-archive/pod-oov-arm1-ev/arm1-package/data_control")
DATA_MANIFEST = LOG_ROOT / "arm1-control-probe-data-manifest-88ce685.json"
IMAGE_DIGEST = "sha256:14c54fad24b376ab78a70e1ef6595a2b7c8cdbf187e4f9b76de99a926fb62460"
IMAGE_REFERENCE = "docker.io/nvidia/cuda@" + IMAGE_DIGEST
IMAGE_PLATFORM = "linux/amd64"
IMAGE_APT_PACKAGES = ("build-essential", "cmake", "binutils")
CAPS = {"local_seconds": 600, "function_seconds": 540, "internal_seconds": 480}
USD_CAP = 1.00
FP32_COMMIT = "88ce68521db2c60346a045fc7cc9e22a4d2d7467"
BF16_COMMIT = "66634434c434ffceb19a155c37d7e84f05f3c338"
COMMITS = {"fp32": FP32_COMMIT, "bf16": BF16_COMMIT}
ACTIVE_APP_STATES = {"running", "initializing", "starting", "restarting", "deploying"}
INACTIVE_APP_STATES = {"stopped", "deployed"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def require(condition: bool, code: str, message: str) -> None:
    if not condition:
        raise RuntimeError(f"{code}: {message}")


def atomic_json(path: Path, value) -> None:
    require(not path.exists() and not path.is_symlink(), "OUTPUT_EXISTS", str(path))
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        os.chmod(path, 0o600)
    finally:
        if temporary.exists():
            temporary.unlink()


def git_archive_export(commit: str, files: dict[str, str], destination: Path) -> dict:
    require(bool(re.fullmatch(r"[0-9a-f]{40}", commit)), "COMMIT_SHA", commit)
    resolved = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", f"{commit}^{{commit}}"],
        capture_output=True, text=True, timeout=30)
    require(resolved.returncode == 0 and resolved.stdout.strip() == commit,
            "COMMIT_RESOLUTION", commit)
    argv = ["git", "-C", str(REPO_ROOT), "archive", "--format=tar", commit, "--", *sorted(files)]
    archived = subprocess.run(argv, capture_output=True, timeout=60)
    require(archived.returncode == 0, "GIT_ARCHIVE", f"{commit} rc={archived.returncode}")
    destination.mkdir(parents=True, mode=0o700, exist_ok=False)
    os.chmod(destination, 0o700)
    actual = {}
    with tarfile.open(fileobj=io.BytesIO(archived.stdout), mode="r:") as bundle:
        for member in bundle.getmembers():
            if member.isdir():
                require(not member.issym() and not Path(member.name).is_absolute() and
                        ".." not in Path(member.name).parts, "ARCHIVE_DIRECTORY", member.name)
                continue
            require(member.name in files and member.isfile() and not member.issym(),
                    "ARCHIVE_MEMBER", member.name)
            content = bundle.extractfile(member).read()
            target = destination / member.name
            target.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(content)
            os.chmod(target, 0o600)
            actual[member.name] = sha256_bytes(content)
    require(actual == files, "SOURCE_MAP_MISMATCH", commit)
    require({str(p.relative_to(destination)) for p in destination.rglob("*") if p.is_file()} == set(files),
            "ARCHIVE_FILE_SET", commit)
    return {"argv": argv, "tar_sha256": sha256_bytes(archived.stdout),
            "tar_bytes": len(archived.stdout), "commit": commit, "files": actual}


def validate_data_local(manifest_path: Path, data_dir: Path, expected_manifest_sha: str) -> dict:
    require(manifest_path.is_file() and not manifest_path.is_symlink(), "DATA_MANIFEST_MISSING", str(manifest_path))
    require(sha256_file(manifest_path) == expected_manifest_sha, "DATA_MANIFEST_SHA", str(manifest_path))
    manifest = load_json(manifest_path)
    require(manifest.get("schema") == "arm1-probe-data-manifest-v1", "DATA_SCHEMA", "manifest")
    require(manifest.get("code_commit") == FP32_COMMIT, "DATA_COMMIT", "manifest")
    files = manifest.get("files")
    require(isinstance(files, dict) and len(files) == 18, "DATA_FILE_COUNT", "manifest")
    require(data_dir.is_dir() and not data_dir.is_symlink() and stat.S_IMODE(data_dir.stat().st_mode) == 0o700,
            "DATA_DIR_MODE", str(data_dir))
    require({p.name for p in data_dir.iterdir()} == set(files), "DATA_FILE_SET", str(data_dir))
    for name, pin in files.items():
        path = data_dir / name
        require(path.is_file() and not path.is_symlink() and stat.S_IMODE(path.stat().st_mode) == 0o600,
                "DATA_FILE_MODE", name)
        require(path.stat().st_size == pin.get("bytes") and sha256_file(path) == pin.get("sha256"),
                "DATA_FILE_MISMATCH", name)
    return {"manifest_sha256": expected_manifest_sha, "file_count": 18,
            "files": files, "data_dir": str(data_dir), "manifest_path": str(manifest_path)}


def rig_budget_snapshot(enforce_preflight: bool = True) -> dict:
    result = subprocess.run([RIG_STATUS], capture_output=True, text=True, timeout=60)
    require(result.returncode == 0, "RIG_STATUS", f"rc={result.returncode}")
    text = result.stdout
    credit = re.search(r"Modal Credits:\s*\$([0-9.]+)\s*/\s*\$([0-9.]+)\s*left", text)
    today = re.search(r"Modal:\s*MTD=\$([0-9.]+)\s*\|\s*Today=\$([0-9.]+)\s*\(m5:\s*\$([0-9.]+)\)", text)
    live = re.search(r"Live=(\d+)\s+containers", text)
    require(credit and today and live, "BUDGET_PARSE", "rig-status")
    snapshot = {
        "credits_remaining_usd": float(credit.group(1)),
        "credits_total_usd": float(credit.group(2)),
        "modal_mtd_usd": float(today.group(1)),
        "modal_today_usd": float(today.group(2)),
        "m5_today_usd": float(today.group(3)),
        "live_containers": int(live.group(1)),
    }
    if enforce_preflight:
        require(snapshot["live_containers"] == 0, "MODAL_LIVE_BEFORE", str(snapshot["live_containers"]))
        require(snapshot["credits_remaining_usd"] >= USD_CAP, "MODAL_CREDITS", str(snapshot))
    return snapshot


def modal_app_preflight() -> dict:
    result = subprocess.run(["modal", "app", "list", "--json"], capture_output=True,
                            text=True, timeout=45)
    require(result.returncode == 0, "MODAL_APP_LIST", f"rc={result.returncode}")
    apps = json.loads(result.stdout)
    require(isinstance(apps, list), "MODAL_APP_LIST", "root")
    active = []
    unknown = []
    for app in apps:
        state = str(app.get("state", ""))
        try:
            tasks = int(app.get("tasks") or 0)
        except (TypeError, ValueError):
            tasks = -1
        if tasks != 0 or state in ACTIVE_APP_STATES:
            active.append({"app_id": app.get("app_id"), "state": state, "tasks": tasks})
        if state not in ACTIVE_APP_STATES | INACTIVE_APP_STATES:
            unknown.append({"app_id": app.get("app_id"), "state": state, "tasks": tasks})
    require(not active and not unknown, "MODAL_ACTIVE_APP", json.dumps({"active": active, "unknown": unknown}))
    return {"apps_seen": len(apps), "active_compute_apps": 0,
            "inactive_deployed_apps": sum(app.get("state") == "deployed" for app in apps)}


REMOTE_PREAMBLE = r'''
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import time


class GateFailure(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def private_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    os.chmod(path.parent, 0o700)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(data)
    os.chmod(path, 0o600)


def public_command(record):
    return {key: value for key, value in record.items() if key != "output"}


def run_logged(argv, cwd, deadline, raw, log_name):
    if time.monotonic() >= deadline:
        raise GateFailure("INTERNAL_TIMEOUT", log_name)
    started = time.monotonic()
    process = subprocess.Popen(argv, cwd=cwd, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, start_new_session=True)
    timed_out = False
    try:
        output, _ = process.communicate(timeout=max(0.1, deadline - time.monotonic()))
        rc = process.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(process.pid, signal.SIGKILL)
        output, _ = process.communicate()
        rc = 124
    private_write(Path("/root/private") / log_name, output)
    raw[log_name] = output
    record = {"argv": list(argv), "returncode": rc, "seconds": time.monotonic() - started,
              "log": log_name, "log_sha256": sha256_bytes(output), "log_bytes": len(output),
              "timed_out": timed_out, "output": output}
    if timed_out:
        raise GateFailure("COMMAND_TIMEOUT", log_name)
    return record


def smi(query):
    return subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True, timeout=20)


def fingerprint():
    started = time.monotonic()
    base = smi("name,compute_cap,memory.total,uuid")
    lines = [line.strip() for line in base.stdout.splitlines() if line.strip()]
    if base.returncode != 0 or len(lines) != 1 or "L4" not in lines[0] or "8.9" not in lines[0]:
        raise GateFailure("GPU_FINGERPRINT", f"rc={base.returncode} lines={len(lines)}")
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                           "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
    active = [line for line in apps.stdout.splitlines() if line.strip()]
    if apps.returncode != 0 or active:
        raise GateFailure("GPU_ACTIVE_APPS", f"rc={apps.returncode} count={len(active)}")
    memory = smi("memory.used")
    try:
        baseline = float(memory.stdout.strip())
    except ValueError as exc:
        raise GateFailure("GPU_BASELINE", "invalid sample") from exc
    if memory.returncode != 0 or baseline > 512.0:
        raise GateFailure("GPU_BASELINE", f"{baseline}")
    return {"gpu": lines[0], "active_compute_apps": 0, "baseline_memory_mib": baseline,
            "seconds": time.monotonic() - started}


def verify_data(manifest_path, data_dir, expected_manifest_sha):
    manifest_path = Path(manifest_path)
    data_dir = Path(data_dir)
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise GateFailure("DATA_MANIFEST_MISSING", str(manifest_path))
    manifest_sha = sha256_file(manifest_path)
    if manifest_sha != expected_manifest_sha:
        raise GateFailure("DATA_MANIFEST_SHA", manifest_sha)
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not (manifest.get("schema") == "arm1-probe-data-manifest-v1" and
            manifest.get("code_commit") == BASE_COMMIT and
            manifest.get("expected_num_params") == NUM_PARAMS and
            manifest.get("checkpoint_identity_sha256") == IDENTITY and
            manifest.get("init_checkpoint_sha256") == INIT_SHA and
            manifest.get("split_rows") == {"test": 3007, "train": 19580, "val": 2513}):
        raise GateFailure("DATA_MANIFEST_PINS", "fixed pins")
    files = manifest.get("files")
    if not isinstance(files, dict) or len(files) != 18 or "init_checkpoint.bin" not in files:
        raise GateFailure("DATA_FILE_COUNT", "manifest")
    if not (data_dir.is_dir() and not data_dir.is_symlink() and
            stat.S_IMODE(data_dir.stat().st_mode) == 0o700):
        raise GateFailure("DATA_DIR_MODE", str(data_dir))
    if {path.name for path in data_dir.iterdir()} != set(files):
        raise GateFailure("DATA_FILE_SET", str(data_dir))
    for name, pin in files.items():
        path = data_dir / name
        if not (path.is_file() and not path.is_symlink() and
                stat.S_IMODE(path.stat().st_mode) == 0o600 and
                path.stat().st_size == pin.get("bytes") and
                sha256_file(path) == pin.get("sha256")):
            raise GateFailure("DATA_FILE_MISMATCH", name)
    if not (files["init_checkpoint.bin"].get("sha256") == INIT_SHA and
            files["init_checkpoint.bin"].get("bytes") == CHECKPOINT_BYTES):
        raise GateFailure("INIT_PIN_MISMATCH", "init")
    return manifest


TARGET_TOKEN = re.compile(r"(?<![A-Z0-9_])(?:FFMA|HMMA|QMMA)(?:\.[A-Z0-9_]+)*")
INSTRUCTION = re.compile(r"^\s*(?:@!?\S+\s+)?([A-Z][A-Z0-9_]*(?:\.[A-Z0-9_]+)*)\b")
FUNCTION_HEADER = re.compile(r"^\s*Function\s*:\s*(\S+)\s*$", re.MULTILINE)
ARCH_MARKER = re.compile(r"^\s*(?:arch\s*=\s*|code for\s+)(sm_[A-Za-z0-9_]+)\s*$")


def opcode_family(opcode):
    for family in ("FFMA", "HMMA", "QMMA"):
        if opcode == family or opcode.startswith(family + "."):
            return family
    return None


def parse_sass(text):
    markers = []
    issues = []
    for line in text.splitlines():
        cleaned = re.sub(r"/\*.*?\*/", "", line).split("//", 1)[0]
        match = ARCH_MARKER.match(cleaned)
        if match:
            markers.append(match.group(1))
        elif re.match(r"^\s*(?:arch\s*=|code for\b)", cleaned):
            issues.append("UNPARSED_ARCH_MARKER")
    if not markers or any(marker != "sm_89" for marker in markers):
        issues.append("ARCH_MARKERS:" + ",".join(markers))
    headers = list(FUNCTION_HEADER.finditer(text))
    if not headers:
        issues.append("NO_FUNCTION_SECTIONS")
    sections = []
    for index, header in enumerate(headers):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        body = text[header.start():end]
        header_flags = re.findall(r"EF_CUDA_SM([0-9]+)", body)
        if any(flag != "89" for flag in header_flags):
            issues.append(f"SECTION_ARCH:{index}")
        counts = {}
        opcodes = []
        for line in body.splitlines()[1:]:
            cleaned = re.sub(r"/\*.*?\*/", "", line).split("//", 1)[0]
            match = INSTRUCTION.match(cleaned)
            opcode = match.group(1) if match else None
            family = opcode_family(opcode) if opcode else None
            tokens = TARGET_TOKEN.findall(cleaned)
            if family:
                counts[opcode] = counts.get(opcode, 0) + 1
                opcodes.append(opcode)
            if len(tokens) != (1 if family else 0):
                issues.append(f"UNPARSED_TARGET_TOKEN:{index}")
        sections.append({"index": index, "mangled": header.group(1), "body": body,
                         "opcode_counts": counts, "opcodes": opcodes,
                         "header_arch_flags": header_flags})
    return {"arch_markers": markers, "sections": sections, "issues": issues}


def symbol_tokens(text):
    return set(re.findall(r"(?<![A-Za-z0-9_])(_Z[A-Za-z0-9_]+)", text))


def demangled_base(demangled):
    base = demangled.split("(", 1)[0].strip()
    if base.startswith("void "):
        base = base[5:].strip()
    return base


def helper_match(base, logical):
    if logical == "nvcuda::wmma::fragment constructors/destructors":
        return "nvcuda::wmma::fragment" in base and ("::fragment" in base or "::~fragment" in base)
    if logical == "__nv_bfloat16/__nv_bfloat16_raw constructors/conversions":
        return base.startswith("__nv_bfloat16::") or base.startswith("__nv_bfloat16_raw::")
    return base == logical or base.startswith(logical + "<")


def classify_binary(precision, parsed, cuobjdump_symbols, nm_symbols, demangled_lines, inventory,
                    nm_demangled_symbols=None):
    issues = list(parsed["issues"])
    sections = parsed["sections"]
    authoritative = symbol_tokens(cuobjdump_symbols)
    plain_nm = symbol_tokens(nm_symbols)
    if len(demangled_lines) != len(sections):
        issues.append(f"DEMANGLE_COUNT:{len(demangled_lines)}!={len(sections)}")
    kernels = inventory["kernels"]
    allowed = inventory["allowed_bf16_instantiations"]
    helpers = inventory["optional_helpers"]
    public_sections = []
    matches = {row["logical_name"]: [] for row in kernels}
    allowed_matches = {row["logical_name"]: [] for row in allowed}
    helper_matches = {row["logical_name"]: [] for row in helpers}
    for position, section in enumerate(sections):
        mangled = section["mangled"]
        demangled = demangled_lines[position].strip() if position < len(demangled_lines) else ""
        if mangled not in authoritative:
            issues.append(f"NOT_IN_CUOBJDUMP_SYMBOLS:{mangled}")
        if not demangled or demangled.startswith("_Z"):
            issues.append(f"DEMANGLE_FAILED:{mangled}")
            continue
        base = demangled_base(demangled)
        candidates = []
        for row in kernels:
            if base == row["logical_name"]:
                candidates.append(("kernel", row))
        for row in allowed:
            if base == row["logical_name"]:
                candidates.append(("allowed", row))
        for row in helpers:
            if helper_match(base, row["logical_name"]):
                candidates.append(("helper", row))
        if len(candidates) != 1:
            issues.append(f"SECTION_CLASSIFICATION:{mangled}:{len(candidates)}")
            continue
        kind, row = candidates[0]
        logical = row["logical_name"]
        if kind == "kernel":
            matches[logical].append(mangled)
        elif kind == "allowed":
            allowed_matches[logical].append(mangled)
        else:
            helper_matches[logical].append(mangled)
        counts = dict(sorted(section["opcode_counts"].items()))
        family_counts = {family: sum(count for opcode, count in counts.items()
                                     if opcode_family(opcode) == family)
                         for family in ("FFMA", "HMMA", "QMMA")}
        nm_present = mangled in plain_nm
        nm_crosscheck = "UNAVAILABLE_DEVICE_SYMBOL"
        if nm_present and nm_demangled_symbols is not None:
            nm_crosscheck = "PASS" if base in nm_demangled_symbols else "FAIL"
            if nm_crosscheck == "FAIL":
                issues.append(f"NM_DEMANGLE_MISMATCH:{mangled}")
        public_sections.append({"index": section["index"], "mangled": mangled,
                                "demangled": demangled, "classification": kind,
                                "logical_name": logical, "opcode_counts": counts,
                                "family_counts": family_counts,
                                "nm_device_symbol_present": nm_present,
                                "nm_demangled_crosscheck": nm_crosscheck,
                                "header_arch_flags": section["header_arch_flags"]})
    for row in kernels:
        logical = row["logical_name"]
        if len(matches[logical]) != 1:
            issues.append(f"ORIGINAL_SECTION_COUNT:{logical}:{len(matches[logical])}")
    expected_allowed = len(allowed) if precision == "bf16" else 0
    if sum(len(value) for value in allowed_matches.values()) != expected_allowed:
        issues.append(f"ALLOWED_SECTION_COUNT:{sum(len(value) for value in allowed_matches.values())}!={expected_allowed}")
    for row in allowed:
        logical = row["logical_name"]
        expected = 1 if precision == "bf16" else 0
        if len(allowed_matches[logical]) != expected:
            issues.append(f"ALLOWED_INSTANTIATION_COUNT:{logical}:{len(allowed_matches[logical])}!={expected}")
    allowed_mangled = {mangled for values in allowed_matches.values() for mangled in values}
    for section in public_sections:
        logical = section["logical_name"]
        counts = section["family_counts"]
        allowlisted = section["classification"] == "allowed" and precision == "bf16" and section["mangled"] in allowed_mangled
        section["hmma_allowlisted"] = allowlisted
        if counts["QMMA"]:
            issues.append(f"QMMA:{section['mangled']}")
        if allowlisted:
            exact = section["opcode_counts"].get("HMMA.16816.F32.BF16", 0)
            if exact < 1 or counts["HMMA"] != exact:
                issues.append(f"ALLOWED_HMMA:{section['mangled']}")
        elif counts["HMMA"]:
            issues.append(f"EXCLUDED_HMMA:{section['mangled']}")
        row = next((item for item in kernels if item["logical_name"] == logical), None)
        required = bool(row and row["ffma_required_in_each_binary"])
        section["ffma_required"] = required
        if required and counts["FFMA"] < 1:
            issues.append(f"MISSING_FFMA:{section['mangled']}")
    if precision == "fp32" and any(section["family_counts"]["HMMA"] for section in public_sections):
        issues.append("FP32_GLOBAL_HMMA")
    return {"pass": not issues, "issues": issues, "arch_markers": parsed["arch_markers"],
            "section_count": len(sections), "sections": public_sections,
            "hmma_allowlist_mangled": sorted(allowed_mangled if precision == "bf16" else []),
            "original_kernel_count": sum(len(value) for value in matches.values()),
            "allowed_instantiation_count": sum(len(value) for value in allowed_matches.values()),
            "optional_helper_section_count": sum(len(value) for value in helper_matches.values()),
            "cuobjdump_symbol_count": len(authoritative), "plain_nm_symbol_count": len(plain_nm)}
'''


APP_TEMPLATE = r'''
import modal

BASE_COMMIT = __BASE_COMMIT__
NUM_PARAMS = __NUM_PARAMS__
IDENTITY = __IDENTITY__
INIT_SHA = __INIT_SHA__
CHECKPOINT_BYTES = __CHECKPOINT_BYTES__

app = modal.App(__APP_NAME__)
cuda_image = (
    modal.Image.from_registry(__IMAGE_REFERENCE__, add_python="3.11", platform=__IMAGE_PLATFORM__)
    .apt_install(*__IMAGE_APT_PACKAGES__)
)


@app.function(image=cuda_image, gpu="L4", timeout=__FUNCTION_SECONDS__, cpu=8.0,
              memory=32768, retries=0, max_containers=1, single_use_containers=True)
def run_experiment(files_blob: bytes) -> bytes:
    import pickle
    started = time.monotonic()
    deadline = started + __INTERNAL_SECONDS__
    raw = {}
    result = {
        "schema": "bf16-stage-a-compile-sass-v1", "provider": "modal", "gpu": "L4",
        "compute_capability": "8.9", "run_tag": __RUN_TAG__,
        "verdict": "BLOCKED", "complete": False, "issues": [],
        "source_commits": __COMMITS__, "source_file_maps": __SOURCE_MAPS__,
        "runner_sha256": __RUNNER_SHA__, "image_reference": __IMAGE_REFERENCE__,
        "image_digest": __IMAGE_DIGEST__, "image_platform": __IMAGE_PLATFORM__,
        "image_apt_packages": list(__IMAGE_APT_PACKAGES__),
        "ruling_sha256": __RULING_SHA__, "plan_json_sha256": __PLAN_SHA__,
        "plan_md_sha256": __PLAN_MD_SHA__, "independent_plan_review_sha256": __REVIEW_SHA__,
        "caps": __CAPS__, "usd_cap": __USD_CAP__,
        "training_processes_executed": 0, "stage_b": False, "volume_writes": 0,
        "automatic_retry": False, "provider_fallback": False, "modal_function_calls": 1,
        "claim_boundaries": {"quality": False, "cross_provider_timing": False,
                             "cross_hardware": False, "model_speedup": False,
                             "training_readiness": False, "promotion": False},
    }
    try:
        fp = fingerprint()
        result["fingerprint"] = fp
        files = pickle.loads(gzip.decompress(files_blob))
        expected_files = {}
        for precision, mapping in __SOURCE_MAPS__.items():
            for rel, expected in mapping.items():
                expected_files[f"{precision}-src/{rel}"] = expected
        manifest_bytes = files["go/data-manifest.json"]
        if sha256_bytes(manifest_bytes) != __DATA_MANIFEST_SHA__:
            raise GateFailure("DATA_MANIFEST_SHA", "blob")
        manifest = json.loads(manifest_bytes)
        for name, pin in manifest["files"].items():
            expected_files[f"data/{name}"] = pin["sha256"]
        expected_files["go/data-manifest.json"] = __DATA_MANIFEST_SHA__
        if set(files) != set(expected_files):
            raise GateFailure("BLOB_FILE_SET", f"{len(files)}!={len(expected_files)}")
        for rel, expected in expected_files.items():
            if sha256_bytes(files[rel]) != expected:
                raise GateFailure("BLOB_FILE_SHA", rel)
        staging_started = time.monotonic()
        for rel, content in files.items():
            target = Path("/root/work") / rel
            private_write(target, content)
        os.chmod("/root/work/data", 0o700)
        result["staging_seconds"] = time.monotonic() - staging_started
        result["staged_file_count"] = len(files)
        versions = {}
        for name, argv in (("nvcc", ["nvcc", "--version"]),
                           ("cmake", ["/usr/bin/cmake", "--version"])):
            record = run_logged(argv, "/root/work", deadline, raw, f"tools/{name}-version.log")
            versions[name] = {"argv": record["argv"], "returncode": record["returncode"],
                              "output": record["output"].decode("utf-8", "replace")}
            if record["returncode"] != 0:
                raise GateFailure("TOOL_VERSION", name)
        result["tool_versions"] = versions
        verify_times = []
        for index in range(3):
            before = time.monotonic()
            verify_data("/root/work/go/data-manifest.json", "/root/work/data", __DATA_MANIFEST_SHA__)
            verify_times.append(time.monotonic() - before)
        result["data_verification"] = {"passes": 3, "seconds": verify_times,
                                       "H_seconds": max(verify_times), "file_count": 18,
                                       "manifest_sha256": __DATA_MANIFEST_SHA__}
        builds = {}
        for precision in ("fp32", "bf16"):
            source = f"/root/work/{precision}-src"
            build = f"/root/work/{precision}-build"
            configure = ["/usr/bin/cmake", "-S", source, "-B", build,
                         "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CUDA_ARCHITECTURES=89"]
            compile_argv = ["/usr/bin/cmake", "--build", build, "--target", "train", "-j8"]
            sequence_started = time.monotonic()
            first = run_logged(configure, "/root/work", deadline, raw, f"{precision}/configure.log")
            if first["returncode"] != 0:
                raise GateFailure("CMAKE_CONFIGURE", precision)
            second = run_logged(compile_argv, "/root/work", deadline, raw, f"{precision}/build.log")
            if second["returncode"] != 0:
                raise GateFailure("CMAKE_BUILD", precision)
            builds[precision] = {"configure": public_command(first), "build": public_command(second),
                                 "seconds": time.monotonic() - sequence_started}
        result["builds"] = builds
        result["B_seconds"] = sum(builds[p]["seconds"] for p in ("fp32", "bf16"))
        inventory = __INVENTORY__
        sass_reports = {}
        binaries = {}
        collection_started = time.monotonic()
        for precision in ("fp32", "bf16"):
            train = f"/root/work/{precision}-build/train"
            if not os.path.isfile(train):
                raise GateFailure("TRAIN_BIN_MISSING", precision)
            binaries[precision] = {"path": train, "bytes": os.path.getsize(train),
                                   "sha256": sha256_file(train)}
            cuobjdump = shutil.which("cuobjdump") or "cuobjdump"
            nm = shutil.which("nm") or "nm"
            cxxfilt = shutil.which("c++filt") or "c++filt"
            sass = run_logged([cuobjdump, "-sass", train], "/root/work", deadline, raw,
                              f"{precision}/train.sass")
            symbols = run_logged([cuobjdump, "-symbols", train], "/root/work", deadline, raw,
                                 f"{precision}/cuobjdump-symbols.txt")
            plain_nm = run_logged([nm, "--defined-only", train], "/root/work", deadline, raw,
                                  f"{precision}/nm-defined.txt")
            demangled_nm = run_logged([nm, "-C", "--defined-only", train], "/root/work", deadline, raw,
                                      f"{precision}/nm-demangled.txt")
            for record in (sass, symbols):
                if record["returncode"] != 0:
                    raise GateFailure("BINARY_TOOL", precision)
            # Plain nm and nm -C are display/cross-check aids only. Their
            # failure or omission is recorded in commands; cuobjdump -symbols
            # remains the authoritative device-symbol map.
            parsed = parse_sass(sass["output"].decode("utf-8", "replace"))
            mangled = [section["mangled"] for section in parsed["sections"]]
            if not mangled:
                raise GateFailure("SASS_SECTIONS", precision)
            demangled = run_logged([cxxfilt, *mangled], "/root/work", deadline, raw,
                                   f"{precision}/cxxfilt.txt")
            if demangled["returncode"] != 0:
                raise GateFailure("DEMANGLE_TOOL", precision)
            lines = demangled["output"].decode("utf-8", "replace").splitlines()
            report = classify_binary(precision, parsed, symbols["output"].decode("utf-8", "replace"),
                                     plain_nm["output"].decode("utf-8", "replace"), lines, inventory,
                                     nm_demangled_symbols=demangled_nm["output"].decode("utf-8", "replace"))
            report["commands"] = {"sass": public_command(sass), "symbols": public_command(symbols),
                                  "nm": public_command(plain_nm), "nm_demangled": public_command(demangled_nm),
                                  "cxxfilt": public_command(demangled)}
            sass_reports[precision] = report
            if not report["pass"]:
                result["sass"] = sass_reports
                result["binaries"] = binaries
                raise GateFailure("SASS_GATE", precision)
        result["collection_seconds"] = time.monotonic() - collection_started
        result["binaries"] = binaries
        result["sass"] = sass_reports
        result["O_seconds"] = sum(result.get(key, 0.0) for key in
                                  ("staging_seconds", "collection_seconds")) + fp["seconds"]
        result["verdict"] = "PASS_STAGE_A"
        result["complete"] = True
    except GateFailure as exc:
        result["verdict"] = "BLOCKED"
        result["issues"].append({"code": exc.code, "message": exc.message})
    except Exception as exc:
        result["verdict"] = "BLOCKED"
        result["issues"].append({"code": "REMOTE_EXCEPTION", "message": f"{type(exc).__name__}: {exc}"})
    result["remote_seconds"] = time.monotonic() - started
    result["raw_files"] = [{"path": name, "bytes": len(content), "sha256": sha256_bytes(content), "mode": "0600"}
                           for name, content in sorted(raw.items())]
    print("REMOTE_VERDICT=" + result["verdict"], flush=True)
    print("REMOTE_ISSUES=" + json.dumps(result["issues"], sort_keys=True), flush=True)
    return gzip.compress(pickle.dumps({"result": result, "raw": raw}))


@app.local_entrypoint()
def main():
    import pickle
    files = {}
    for precision, mapping in __SOURCE_MAPS__.items():
        for rel, expected in mapping.items():
            path = Path(__EXPORT_ROOT__) / f"{precision}-src" / rel
            content = path.read_bytes()
            if sha256_bytes(content) != expected:
                raise RuntimeError(f"local source hash mismatch: {precision}/{rel}")
            files[f"{precision}-src/{rel}"] = content
    manifest_path = Path(__DATA_MANIFEST_PATH__)
    manifest_bytes = manifest_path.read_bytes()
    if sha256_bytes(manifest_bytes) != __DATA_MANIFEST_SHA__:
        raise RuntimeError("local manifest hash mismatch")
    manifest = json.loads(manifest_bytes)
    for name, pin in manifest["files"].items():
        content = (Path(__DATA_DIR__) / name).read_bytes()
        if len(content) != pin["bytes"] or sha256_bytes(content) != pin["sha256"]:
            raise RuntimeError(f"local data hash mismatch: {name}")
        files[f"data/{name}"] = content
    files["go/data-manifest.json"] = manifest_bytes
    output = Path(__OUTPUT__)
    raw_dir = Path(__RAW_DIR__)
    if output.exists() or raw_dir.exists():
        raise RuntimeError("output or raw directory already exists")
    try:
        compressed = run_experiment.remote(gzip.compress(pickle.dumps(files)))
        payload = pickle.loads(gzip.decompress(compressed))
        result = payload["result"]
        raw = payload["raw"]
    except Exception as exc:
        result = {"schema": "bf16-stage-a-compile-sass-v1", "provider": "modal",
                  "run_tag": __RUN_TAG__, "verdict": "BLOCKED", "complete": False,
                  "issues": [{"code": "LOCAL_REMOTE_ERROR", "message": f"{type(exc).__name__}: {exc}"}],
                  "training_processes_executed": 0, "stage_b": False, "volume_writes": 0,
                  "modal_function_calls": 1, "raw_files": []}
        raw = {}
    expected_raw = {row["path"]: row for row in result.get("raw_files", [])}
    if set(raw) != set(expected_raw):
        raise RuntimeError("raw file manifest set mismatch")
    raw_dir.mkdir(mode=0o700, exist_ok=False)
    os.chmod(raw_dir, 0o700)
    def local_private_write(path, content):
        path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        os.chmod(path.parent, 0o700)
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
        os.chmod(path, 0o600)
    for name, content in raw.items():
        if name.startswith("/") or ".." in name.split("/"):
            raise RuntimeError("unsafe raw path")
        target = raw_dir / name
        local_private_write(target, content)
        row = expected_raw[name]
        if len(content) != row["bytes"] or sha256_bytes(content) != row["sha256"]:
            raise RuntimeError(f"raw hash mismatch: {name}")
    temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    os.replace(temporary, output)
    os.chmod(output, 0o600)
    print("RESULT_PATH=" + str(output), flush=True)
    print("RESULT_SHA256=" + sha256_file(output), flush=True)
    print("RESULT_VERDICT=" + result.get("verdict", "BLOCKED"), flush=True)
    if result.get("verdict") != "PASS_STAGE_A":
        raise SystemExit(3)
'''


def render_app_source(args, export_root: Path, source_maps: dict, inventory: dict,
                      runner_sha: str, ruling: dict, plan: dict, data_info: dict) -> str:
    review_sha = ruling["bf16"]["independent_plan_review_sha256"]
    replacements = {
        "__APP_NAME__": repr(f"m5-pod-arch-bf16-stage-a-{args.run_tag}"),
        "__IMAGE_REFERENCE__": repr(IMAGE_REFERENCE), "__IMAGE_DIGEST__": repr(IMAGE_DIGEST),
        "__IMAGE_PLATFORM__": repr(IMAGE_PLATFORM), "__IMAGE_APT_PACKAGES__": repr(IMAGE_APT_PACKAGES),
        "__FUNCTION_SECONDS__": repr(CAPS["function_seconds"]),
        "__INTERNAL_SECONDS__": repr(CAPS["internal_seconds"]),
        "__RUN_TAG__": repr(args.run_tag), "__COMMITS__": repr(COMMITS),
        "__SOURCE_MAPS__": repr(source_maps), "__RUNNER_SHA__": repr(runner_sha),
        "__RULING_SHA__": repr(args.ruling_sha256), "__PLAN_SHA__": repr(ruling["bf16"]["plan_json_sha256"]),
        "__PLAN_MD_SHA__": repr(ruling["bf16"]["plan_md_sha256"]),
        "__REVIEW_SHA__": repr(review_sha), "__CAPS__": repr(CAPS), "__USD_CAP__": repr(USD_CAP),
        "__DATA_MANIFEST_SHA__": repr(data_info["manifest_sha256"]),
        "__INVENTORY__": repr(inventory), "__EXPORT_ROOT__": repr(str(export_root)),
        "__DATA_MANIFEST_PATH__": repr(str(DATA_MANIFEST)), "__DATA_DIR__": repr(str(DATA_DIR)),
        "__OUTPUT__": repr(str(args.output.resolve())),
        "__RAW_DIR__": repr(str(raw_dir_for(args.output))),
        "__BASE_COMMIT__": repr(FP32_COMMIT),
        "__NUM_PARAMS__": repr(plan["go_template"]["expected_num_params"]),
        "__IDENTITY__": repr(plan["go_template"]["checkpoint_identity_sha256"]),
        "__INIT_SHA__": repr(plan["go_template"]["init_checkpoint_sha256"]),
        "__CHECKPOINT_BYTES__": repr(plan["go_template"]["expected_checkpoint_bytes"]),
    }
    source = REMOTE_PREAMBLE + "\n" + APP_TEMPLATE
    expected_placeholders = set(re.findall(r"__[A-Z][A-Z0-9_]*__", source))
    require(expected_placeholders == set(replacements), "RENDER_PLACEHOLDER_SET",
            str(sorted(expected_placeholders ^ set(replacements))))
    for key, value in replacements.items():
        source = source.replace(key, value)
    leftovers = [key for key in expected_placeholders if key in source]
    require(not leftovers, "RENDER_PLACEHOLDER", str(sorted(leftovers)))
    compile(source, "<bf16-stage-a-modal>", "exec")
    return source


def raw_dir_for(output: Path) -> Path:
    return output.with_name(output.name[:-5] + "-raw")


def execution_argv(args, include_execute: bool) -> list[str]:
    values = [sys.executable, str(Path(__file__).resolve()),
              "--ruling-json", str(args.ruling_json.resolve()),
              "--ruling-sha256", args.ruling_sha256,
              "--plan-json", str(args.plan_json.resolve()),
              "--plan-md", str(args.plan_md.resolve()),
              "--review-json", str(args.review_json.resolve()),
              "--expect-runner-sha256", args.expect_runner_sha256]
    if args.expect_app_source_sha256:
        values.extend(["--expect-app-source-sha256", args.expect_app_source_sha256])
    values.extend(["--image-digest", args.image_digest,
                   "--run-tag", args.run_tag,
                   "--output", str(args.output.resolve())])
    if include_execute:
        values.append("--execute")
    return values


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--ruling-json", type=Path, required=True)
    parser.add_argument("--ruling-sha256", required=True)
    parser.add_argument("--plan-json", type=Path, required=True)
    parser.add_argument("--plan-md", type=Path, required=True)
    parser.add_argument("--review-json", type=Path, required=True)
    parser.add_argument("--expect-runner-sha256", required=True)
    parser.add_argument("--expect-app-source-sha256")
    parser.add_argument("--image-digest", required=True)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--write-preexec", type=Path)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    started = time.monotonic()
    require(REPO_ROOT == EXPECTED_REPO, "REPO_ROOT", str(REPO_ROOT))
    require(re.fullmatch(r"[0-9a-f]{64}", args.ruling_sha256) is not None, "RULING_SHA", "format")
    require(re.fullmatch(r"[0-9a-f]{64}", args.expect_runner_sha256) is not None, "RUNNER_SHA", "format")
    require(args.expect_app_source_sha256 is None or
            re.fullmatch(r"[0-9a-f]{64}", args.expect_app_source_sha256) is not None,
            "APP_SOURCE_SHA", "format")
    require(re.fullmatch(r"[0-9A-Za-z][0-9A-Za-z-]{5,80}", args.run_tag) is not None, "RUN_TAG", args.run_tag)
    require(args.image_digest == IMAGE_DIGEST and IMAGE_REFERENCE.endswith("@" + args.image_digest),
            "IMAGE_DIGEST", args.image_digest)
    runner_sha = sha256_file(Path(__file__).resolve())
    require(runner_sha == args.expect_runner_sha256, "RUNNER_SHA_MISMATCH", runner_sha)
    ruling_path = args.ruling_json.resolve()
    require(sha256_file(ruling_path) == args.ruling_sha256, "RULING_SHA_MISMATCH", str(ruling_path))
    ruling = load_json(ruling_path)
    bf16 = ruling["bf16"]
    require("ONE_COMPILE_SASS_PROBE_GO" in bf16["disposition"], "RULING_SCOPE", bf16["disposition"])
    require(bf16["source_commits"] == COMMITS, "RULING_COMMITS", str(bf16["source_commits"]))
    require(bf16["provider"] == "modal_l4_sm89" and bf16["usd_cap"] == USD_CAP, "RULING_PROVIDER_CAP", "bf16")
    require(bf16["caps_seconds"] == {"local": 600, "function": 540, "internal": 480},
            "RULING_CAPS", str(bf16["caps_seconds"]))
    for forbidden in ("stage_b", "real_training", "driver_changes", "gate_relaxation",
                      "automatic_retry_or_provider_fallback", "cross_provider_or_quality_claim", "rig_main_merge"):
        require(forbidden in bf16["not_authorized"], "RULING_EXCLUSION", forbidden)
    plan_path = args.plan_json.resolve()
    require(sha256_file(plan_path) == bf16["plan_json_sha256"], "PLAN_JSON_SHA", str(plan_path))
    plan = load_json(plan_path)
    require(sha256_file(args.plan_md.resolve()) == bf16["plan_md_sha256"] == plan["plan_document"]["sha256"],
            "PLAN_MD_SHA", str(args.plan_md))
    require(sha256_file(args.review_json.resolve()) == bf16["independent_plan_review_sha256"],
            "REVIEW_SHA", str(args.review_json))
    require(plan["stage_a"]["caps"] == CAPS and plan["provider"]["name"] == "modal" and
            plan["provider"]["gpu"] == "L4" and plan["provider"]["compute_capability"] == "8.9",
            "PLAN_PROVIDER_CAPS", "stage_a")
    inventory = plan["function_inventory"]
    require(len(inventory["kernels"]) == 42 and len(inventory["allowed_bf16_instantiations"]) == 3 and
            len(inventory["optional_helpers"]) == 24 and
            sum(row["ffma_required_in_each_binary"] for row in inventory["kernels"]) == 30,
            "PLAN_INVENTORY", "counts")
    source_maps = plan["pins"]["source_file_maps"]
    require(set(source_maps) == {"fp32", "bf16"} and all(len(value) == 12 for value in source_maps.values()),
            "PLAN_SOURCE_MAPS", "counts")
    data_info = validate_data_local(DATA_MANIFEST, DATA_DIR, plan["pins"]["data_manifest_sha256"])
    output = args.output.resolve()
    require(output.parent == LOG_ROOT and output.name == f"bf16-stage-a-{args.run_tag}.json",
            "OUTPUT_PATH", str(output))
    raw_dir = raw_dir_for(output)
    require(not output.exists() and not output.is_symlink() and not raw_dir.exists() and not raw_dir.is_symlink(),
            "OUTPUT_EXISTS", str(output))
    export_root = Path(f"/tmp/bf16-stage-a-{args.run_tag}-export")
    require(not export_root.exists() and not export_root.is_symlink(), "EXPORT_ROOT_EXISTS", str(export_root))
    export_root.mkdir(mode=0o700)
    os.chmod(export_root, 0o700)
    app_dir = Path(f"/tmp/bf16-stage-a-{args.run_tag}-app")
    lock_descriptor = None
    try:
        archives = {}
        for precision, commit in COMMITS.items():
            archives[precision] = git_archive_export(commit, source_maps[precision], export_root / f"{precision}-src")
        app_source = render_app_source(args, export_root, source_maps, inventory, runner_sha, ruling, plan, data_info)
        app_source_sha = sha256_bytes(app_source.encode())
        if args.expect_app_source_sha256 is not None:
            require(args.expect_app_source_sha256 == app_source_sha,
                    "APP_SOURCE_SHA_MISMATCH", app_source_sha)
        if args.execute:
            require(args.expect_app_source_sha256 == app_source_sha,
                    "APP_SOURCE_SHA_REQUIRED", app_source_sha)
        elif args.write_preexec:
            args.expect_app_source_sha256 = app_source_sha
        print("execution_argv=" + json.dumps(execution_argv(args, args.execute)), flush=True)
        print(f"app_source_sha256={app_source_sha}", flush=True)
        print(f"runner_sha256={runner_sha}", flush=True)
        print(f"image_reference={IMAGE_REFERENCE}", flush=True)
        print(f"caps={json.dumps(CAPS, sort_keys=True)} usd_cap={USD_CAP:.2f}", flush=True)
        print(f"source_maps_sha256={sha256_bytes(canonical(source_maps))}", flush=True)
        print(f"data_manifest_sha256={data_info['manifest_sha256']}", flush=True)
        if args.write_preexec:
            preexec = args.write_preexec.resolve()
            require(preexec.parent == LOG_ROOT and
                    preexec.name == f"bf16-stage-a-{args.run_tag}-preexec.json", "PREEXEC_PATH", str(preexec))
            record = {
                "schema": "bf16-stage-a-preexec-v1",
                "created_at": _datetime.datetime.now(_datetime.timezone.utc).isoformat(),
                "run_tag": args.run_tag, "execution_argv": execution_argv(args, True),
                "preexec_argv": [sys.executable, str(Path(__file__).resolve()), *list(argv or sys.argv[1:])],
                "runner_path": str(Path(__file__).resolve()), "runner_sha256": runner_sha,
                "image_reference": IMAGE_REFERENCE, "image_digest": IMAGE_DIGEST,
                "image_platform": IMAGE_PLATFORM, "image_apt_packages": list(IMAGE_APT_PACKAGES),
                "ruling_path": str(ruling_path), "ruling_sha256": args.ruling_sha256,
                "plan_json_path": str(plan_path), "plan_json_sha256": bf16["plan_json_sha256"],
                "plan_md_path": str(args.plan_md.resolve()), "plan_md_sha256": bf16["plan_md_sha256"],
                "review_path": str(args.review_json.resolve()),
                "review_sha256": bf16["independent_plan_review_sha256"],
                "source_commits": COMMITS, "source_file_maps": source_maps,
                "source_file_maps_sha256": sha256_bytes(canonical(source_maps)),
                "source_archives": archives, "data": data_info,
                "caps": CAPS, "usd_cap": USD_CAP, "lock_path": LOCK_PATH,
                "output": str(output), "raw_dir": str(raw_dir),
                "app_source_sha256": app_source_sha,
                "app_file_path": f"/tmp/bf16-stage-a-{args.run_tag}-app/modal_app.py",
                "modal_argv": ["modal", "run", "--quiet", f"/tmp/bf16-stage-a-{args.run_tag}-app/modal_app.py"],
                "modal_function_calls_planned": 1, "training": False, "stage_b": False,
                "volume_writes": False, "automatic_retry": False, "provider_fallback": False,
            }
            atomic_json(preexec, record)
            print(f"PREEXEC_PATH={preexec}", flush=True)
            print(f"PREEXEC_SHA256={sha256_file(preexec)}", flush=True)
        if not args.execute:
            print("BF16_STAGE_A_DRY_RUN_OK; no app submitted", flush=True)
            return 0
        budget_before = rig_budget_snapshot()
        lock_descriptor = os.open(LOCK_PATH, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(lock_descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("GPU_LOCK_BUSY: /tmp/m5-gpu-lock") from exc
        print("GPU_LOCK_ACQUIRED=/tmp/m5-gpu-lock", flush=True)
        app_preflight = modal_app_preflight()
        print("MODAL_APP_PREFLIGHT=" + json.dumps(app_preflight, sort_keys=True), flush=True)
        require(not app_dir.exists() and not app_dir.is_symlink(), "APP_DIR_EXISTS", str(app_dir))
        app_dir.mkdir(mode=0o700)
        os.chmod(app_dir, 0o700)
        app_file = app_dir / "modal_app.py"
        descriptor = os.open(app_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(app_source)
        os.chmod(app_file, 0o600)
        require(sha256_file(app_file) == app_source_sha, "APP_FILE_SHA", str(app_file))
        command = ["modal", "run", "--quiet", str(app_file)]
        print("MODAL_ARGV=" + json.dumps(command), flush=True)
        modal_wall_started = time.monotonic()
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, errors="replace", start_new_session=True)
        def pump():
            for line in process.stdout:
                print(line, end="", flush=True)
        import threading
        thread = threading.Thread(target=pump, daemon=True)
        thread.start()
        timed_out = False
        try:
            rc = process.wait(timeout=CAPS["local_seconds"])
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid, signal.SIGKILL)
            rc = process.wait()
            rc = 124
        thread.join(timeout=5)
        modal_wall_seconds = time.monotonic() - modal_wall_started
        post_modal_started = time.monotonic()
        print(f"MODAL_RETURN_CODE={rc} timed_out={timed_out}", flush=True)
        if not output.exists():
            atomic_json(output, {"schema": "bf16-stage-a-compile-sass-v1", "provider": "modal",
                                 "run_tag": args.run_tag, "verdict": "BLOCKED", "complete": False,
                                 "issues": [{"code": "LOCAL_MODAL_FAILURE", "message": f"rc={rc} timed_out={timed_out}"}],
                                 "training_processes_executed": 0, "stage_b": False,
                                 "volume_writes": 0, "modal_function_calls": 1, "raw_files": []})
        result = load_json(output)
        collection_error = None
        budget_after = None
        try:
            require(result.get("run_tag") == args.run_tag, "RESULT_RUN_TAG", str(output))
            for row in result.get("raw_files", []):
                path = raw_dir / row["path"]
                require(path.is_file() and not path.is_symlink() and
                        stat.S_IMODE(path.stat().st_mode) == 0o600, "RAW_MODE", row["path"])
                require(path.stat().st_size == row["bytes"] and
                        sha256_file(path) == row["sha256"], "RAW_HASH", row["path"])
            budget_after = rig_budget_snapshot(enforce_preflight=False)
        except Exception as exc:
            collection_error = f"{type(exc).__name__}: {exc}"
        post_collection_seconds = time.monotonic() - post_modal_started
        remote_seconds = float(result.get("remote_seconds", 0.0))
        local_overhead_seconds = max(0.0, modal_wall_seconds - remote_seconds)
        c_reserved = max(30, int(local_overhead_seconds + post_collection_seconds) + 1)
        if collection_error is not None:
            result["verdict"] = "BLOCKED"
            result.setdefault("issues", []).append({"code": "LOCAL_COLLECTION_ERROR", "message": collection_error})
        if rc != 0 or timed_out:
            result["verdict"] = "BLOCKED"
            result.setdefault("issues", []).append({"code": "MODAL_RETURN_CODE",
                                                    "message": f"rc={rc} timed_out={timed_out}"})
        spend_delta = None
        if budget_after is not None:
            spend_delta = round(budget_after["m5_today_usd"] - budget_before["m5_today_usd"], 2)
            if spend_delta > USD_CAP:
                result.setdefault("issues", []).append({"code": "USD_CAP_EXCEEDED", "message": str(spend_delta)})
                if result.get("verdict") == "PASS_STAGE_A":
                    result["verdict"] = "ISSUES"
        b_value = float(result.get("B_seconds", 0.0))
        h_value = float(result.get("data_verification", {}).get("H_seconds", 0.0))
        o_value = float(result.get("O_seconds", 0.0))
        result["local_collection"] = {
            "seconds_before_final_record": time.monotonic() - started,
            "modal_wall_seconds": modal_wall_seconds, "remote_seconds": remote_seconds,
            "local_overhead_seconds": local_overhead_seconds,
            "post_modal_collection_seconds": post_collection_seconds,
            "C_reserved_seconds": c_reserved,
            "C_formula": "max(30, floor(local Modal overhead + post-Modal collection) + 1)",
            "C_floor_is_evidence": False, "budget_before": budget_before, "budget_after": budget_after,
            "m5_today_delta_usd": spend_delta, "collection_error": collection_error,
            "modal_returncode": rc, "modal_timed_out": timed_out,
            "app_preflight": app_preflight, "lock_path": LOCK_PATH,
        }
        result["admission_inputs"] = {
            "B_seconds": b_value, "H_seconds": h_value, "O_seconds": o_value,
            "C_reserved_seconds": c_reserved,
            "B_plus_11H_plus_O_plus_C_seconds": b_value + 11 * h_value + o_value + c_reserved,
            "inequality": "B + 11 * H + O + C <= 180 seconds",
            "complete_evidence": result.get("verdict") == "PASS_STAGE_A",
            "lead_admission_go": False,
        }
        temporary = output.with_name(f".{output.name}.final-{os.getpid()}")
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, output)
        os.chmod(output, 0o600)
        print(f"FINAL_RESULT_SHA256={sha256_file(output)}", flush=True)
        print(f"FINAL_VERDICT={result.get('verdict')}", flush=True)
        if result.get("verdict") == "PASS_STAGE_A" and rc == 0 and not timed_out and collection_error is None:
            return 0
        return 3 if result.get("verdict") == "BLOCKED" else 2
    finally:
        if lock_descriptor is not None:
            try:
                fcntl.flock(lock_descriptor, fcntl.LOCK_UN)
            finally:
                os.close(lock_descriptor)
                print("GPU_LOCK_RELEASED=/tmp/m5-gpu-lock", flush=True)
        shutil.rmtree(export_root, ignore_errors=True)
        shutil.rmtree(app_dir, ignore_errors=True)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"LOCAL_BLOCKED={type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(3)
