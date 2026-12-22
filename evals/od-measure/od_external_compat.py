"""Minimal OD-external audit compatibility helpers.

This is the lead-line semantic port of the small utility surface used by
external_disjoint.py. It deliberately does not import pod-data's separate
expanded producer stack. JSONL is read by physical lines so valid JSON strings
containing Unicode line/paragraph separators remain intact.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_ROOT = REPO_ROOT / "evals" / "phase0" / ".cache"
K_MAX = 8


def _load_measure():
    path = HERE / "od_external_measure_compat.py"
    spec = importlib.util.spec_from_file_location("od_external_compat_measure", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


measure = _load_measure()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def canonical_json_bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def write_bytes_atomic(path: str | Path, value: bytes) -> None:
    """Publish complete bytes without replacing an existing destination."""
    destination = Path(path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
                dir=destination.parent, prefix=f".{destination.name}.tmp-",
                delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, destination)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def ensure_cache_path(path: str | Path, cache_root: str | Path = CACHE_ROOT) -> Path:
    root = Path(cache_root).resolve()
    candidate = Path(path).resolve()
    if candidate == root or root not in candidate.parents:
        raise ValueError("generated output must be inside the ignored cache root")
    return candidate


def reject_input_aliases(output_paths, input_paths) -> None:
    sources = [Path(path).resolve() for path in input_paths if path is not None]
    for output in output_paths:
        destination = Path(output).resolve()
        for source in sources:
            if destination == source or destination in source.parents:
                raise ValueError("output path aliases or contains an input path")
            if source.is_dir() and source in destination.parents:
                raise ValueError("output path is inside an input directory")


def require_new_path(path: str | Path) -> Path:
    destination = Path(path).resolve()
    if destination.exists():
        raise ValueError("refusing to overwrite an existing output path")
    return destination


def verify_file_sha256(path: str | Path, expected: str) -> str:
    if not isinstance(expected, str) or re.fullmatch(r"[0-9a-f]{64}", expected) is None:
        raise ValueError("expected SHA-256 must be 64 lowercase hex characters")
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {Path(path).name}: {actual} != {expected}")
    return actual


def validate_od_item(item: dict) -> list[dict]:
    """Validate the pinned OD shape and return its ordered option records."""
    if not isinstance(item, dict) or "state" not in item:
        raise ValueError("OD row requires a state field")
    if not isinstance(item["state"], (str, dict)):
        raise ValueError("OD state must be a string or object")
    question = item.get("question")
    if not isinstance(question, dict):
        raise ValueError("OD row requires a question object")
    if not isinstance(question.get("type"), str):
        raise ValueError("OD question requires a string type")
    if "instructions" not in question or "criteria" not in question:
        raise ValueError("OD question requires instructions and criteria")
    try:
        options = measure.options(question)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("OD question criteria do not match its type") from exc
    if not 1 <= len(options) <= K_MAX:
        raise ValueError(f"OD option count {len(options)} outside [1, {K_MAX}]")
    return options


def load_jsonl(path: str | Path, expected_sha256: str | None = None, *,
               require_od_schema: bool = False) -> list[dict]:
    if expected_sha256 is not None:
        verify_file_sha256(path, expected_sha256)
    rows = []
    seen_ids = set()
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"JSONL row {line_number} is not an object")
            item_id = value.get("id")
            if not isinstance(item_id, str) or not item_id:
                raise ValueError(f"JSONL row {line_number} has no string ID")
            if item_id in seen_ids:
                raise ValueError(f"duplicate item ID at JSONL row {line_number}")
            if require_od_schema:
                validate_od_item(value)
            seen_ids.add(item_id)
            rows.append(value)
    return rows
