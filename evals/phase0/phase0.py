#!/usr/bin/env python3
"""Manager-authorized OpenDecisions Phase 0, standard library only.

This tool fetches only the four allowlisted files at the exact commit pin,
creates uniform predictions, measures aggregate schema/text facts, and runs
the pinned official scorer.  It never trains, converts binary data, or emits
raw dataset rows.  Downloaded data and generated predictions live under
``evals/phase0/.cache/`` and are intentionally ignored by git.

OpenDecisions is eval-only: do not use it for training.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

PIN = "ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe"
DATASET = "jgeuter/OpenDecisions"
BASE_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{PIN}"
FILES = ("README.md", "opendecisions.jsonl", "score.py", "predict_letters.py")
DATASET_LICENSE = "cc-by-sa-4.0"
EVAL_ONLY_NOTICE = "OpenDecisions is eval-only; do not use it for training."
SCORER_SUM_TOLERANCE = 0.01

PHASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PHASE_DIR / ".cache" / PIN
MANIFEST_PATH = PHASE_DIR / "source-manifest.json"
DATA_PATH = CACHE_DIR / "opendecisions.jsonl"
SCORER_PATH = CACHE_DIR / "score.py"
PREDICTIONS_PATH = CACHE_DIR / "uniform_predictions.jsonl"

# This is copied, not imported, from prepare.py so this tool remains stdlib-only
# (prepare.py imports numpy).  Keep this expression identical to prepare.py.
TOKEN_RE = re.compile(r"[a-z0-9]+|[^\sa-z0-9]")
TOKENIZER_CONVENTION = "lowercase; re.findall(r'[a-z0-9]+|[^\\sa-z0-9]', text)"
LENGTH_THRESHOLDS = (256, 512, 1024, 2048)


# ---------------------------------------------------------------------------
# Generic, deterministic I/O helpers


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSONL by newline iteration, not str.splitlines().

    The pinned data contains a Unicode line separator inside a JSON string;
    splitlines() would incorrectly split that row.  File iteration recognizes
    the JSONL newline delimiter without inspecting or emitting row content.
    """
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: JSONL row is not an object")
            rows.append(value)
    return rows


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
            handle.write("\n")
    temporary.replace(path)


def relative_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def source_url(name: str) -> str:
    if name not in FILES:
        raise ValueError(f"file is outside the Phase 0 allowlist: {name!r}")
    return f"{BASE_URL}/{name}"


# ---------------------------------------------------------------------------
# Pinned fetch and verification


def manifest_from_records(records: list[dict[str, Any]], accessed_at: str) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "dataset": DATASET,
        "pin": PIN,
        "pin_type": "huggingface_api_commit_sha",
        "accessed_at": accessed_at,
        "license": DATASET_LICENSE,
        "usage_notice": EVAL_ONLY_NOTICE,
        "files": {record["file"]: {k: v for k, v in record.items() if k != "file"} for record in records},
    }


def validate_manifest(manifest: dict[str, Any]) -> None:
    if manifest.get("dataset") != DATASET or manifest.get("pin") != PIN:
        raise ValueError("manifest dataset/pin does not match the authorized Phase 0 pin")
    files = manifest.get("files")
    if not isinstance(files, dict) or set(files) != set(FILES):
        raise ValueError("manifest must contain exactly the four authorized files")
    for name in FILES:
        entry = files[name]
        if entry.get("url") != source_url(name):
            raise ValueError(f"manifest URL is not the pinned allowlisted URL for {name}")
        digest = entry.get("sha256", "")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"manifest has an invalid SHA256 for {name}")
        if not isinstance(entry.get("bytes"), int) or entry["bytes"] < 0:
            raise ValueError(f"manifest has an invalid byte count for {name}")


def load_manifest(path: Path = MANIFEST_PATH) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    validate_manifest(manifest)
    return manifest


def download_authorized_file(name: str, destination: Path) -> tuple[dict[str, Any], str | None]:
    """Download one allowlisted pinned file and return its aggregate record."""
    url = source_url(name)  # allowlist check happens before any network access
    request = urllib.request.Request(url, headers={"User-Agent": "m5-opendecisions-phase0/1.0"})
    digest = hashlib.sha256()
    size = 0
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    try:
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as output:
            remote_commit = response.headers.get("x-repo-commit")
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
                digest.update(chunk)
                size += len(chunk)
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    record = {"file": name, "url": url, "sha256": digest.hexdigest(), "bytes": size}
    return record, remote_commit


def _check_record(record: dict[str, Any], expected: dict[str, Any], name: str) -> None:
    if record["sha256"] != expected["sha256"] or record["bytes"] != expected["bytes"]:
        raise ValueError(f"pinned content hash/size mismatch for {name}")
    if record["url"] != expected["url"]:
        raise ValueError(f"pinned source URL mismatch for {name}")


def check_cached_files(manifest: dict[str, Any], cache_dir: Path = CACHE_DIR) -> list[dict[str, Any]]:
    """Verify local bytes against the source manifest without network access."""
    validate_manifest(manifest)
    records: list[dict[str, Any]] = []
    for name in FILES:
        path = cache_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"missing cached authorized file: {name}")
        record = {
            "file": name,
            "url": source_url(name),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
        _check_record(record, manifest["files"][name], name)
        records.append(record)
    return records


def fetch_pinned(
    manifest_path: Path = MANIFEST_PATH,
    cache_dir: Path = CACHE_DIR,
    downloader: Callable[[str, Path], tuple[dict[str, Any], str | None]] = download_authorized_file,
) -> dict[str, Any]:
    """Fetch exactly FILES at PIN, atomically replacing only cached copies.

    If a source manifest already exists, downloaded bytes must match it before
    any cached file is replaced.  If it does not exist, this command creates it
    from the pinned downloads; subsequent fetches and verifies are hash-checked.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    existing = load_manifest(manifest_path) if manifest_path.exists() else None
    accessed_at = existing["accessed_at"] if existing else utc_now()
    fetched_at = utc_now()
    records: list[dict[str, Any]] = []
    remote_commits: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix=".fetch-", dir=cache_dir) as temporary_dir:
        temporary = Path(temporary_dir)
        for name in FILES:
            record, remote_commit = downloader(name, temporary / name)
            if record.get("file") != name or record.get("url") != source_url(name):
                raise ValueError(f"downloader returned an invalid source record for {name}")
            if existing:
                _check_record(record, existing["files"][name], name)
            if remote_commit:
                if remote_commit.strip().lower() != PIN:
                    raise ValueError(f"remote commit header does not match PIN for {name}")
                remote_commits[name] = remote_commit.strip()
            records.append(record)
        # All downloads and checks passed; only now replace cached files.
        for name in FILES:
            (temporary / name).replace(cache_dir / name)
    if existing is None:
        write_json(manifest_path, manifest_from_records(records, accessed_at))
    result = {
        "ok": True,
        "dataset": DATASET,
        "pin": PIN,
        "accessed_at": accessed_at,
        "fetched_at": fetched_at,
        "files": records,
        "remote_commit_headers": remote_commits,
    }
    write_json(cache_dir / "fetch.json", result)
    return result


def verify_pinned(
    manifest: dict[str, Any],
    cache_dir: Path = CACHE_DIR,
    online: bool = False,
    downloader: Callable[[str, Path], tuple[dict[str, Any], str | None]] = download_authorized_file,
) -> dict[str, Any]:
    """Verify cached bytes and, optionally, re-download every pinned file."""
    cached = check_cached_files(manifest, cache_dir)
    result: dict[str, Any] = {
        "ok": True,
        "dataset": DATASET,
        "pin": PIN,
        "verified_at": utc_now(),
        "mode": "cache+online" if online else "cache",
        "manifest_accessed_at": manifest["accessed_at"],
        "cached_files": cached,
        "online_files": [],
        "remote_commit_headers": {},
    }
    if online:
        with tempfile.TemporaryDirectory(prefix=".verify-", dir=cache_dir) as temporary_dir:
            temporary = Path(temporary_dir)
            for name in FILES:
                record, remote_commit = downloader(name, temporary / name)
                if record.get("file") != name or record.get("url") != source_url(name):
                    raise ValueError(f"downloader returned an invalid source record for {name}")
                _check_record(record, manifest["files"][name], name)
                if remote_commit:
                    if remote_commit.strip().lower() != PIN:
                        raise ValueError(f"remote commit header does not match PIN for {name}")
                    result["remote_commit_headers"][name] = remote_commit.strip()
                result["online_files"].append(record)
    return result


# ---------------------------------------------------------------------------
# Uniform predictions and the official scorer's own validation rules


def load_official_scorer(path: Path = SCORER_PATH) -> Any:
    spec = importlib.util.spec_from_file_location("_opendecisions_pinned_score", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load official scorer at {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def generate_uniform_predictions(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    predictions: list[dict[str, Any]] = []
    seen: set[str] = set()
    for task in tasks:
        item_id = task["id"]
        if item_id in seen:
            raise ValueError("duplicate task id in input")
        seen.add(item_id)
        labels = task["labels"]
        if not isinstance(labels, list) or not labels:
            raise ValueError("every task must have a non-empty labels list")
        if any(not isinstance(label, str) for label in labels):
            raise ValueError("uniform JSON prediction keys require string labels")
        if len(set(labels)) != len(labels):
            raise ValueError("duplicate labels in a task")
        probability = 1.0 / len(labels)
        predictions.append({"id": item_id, "probs": {label: probability for label in labels}})
    return predictions


def validate_predictions_with_scorer(
    tasks: list[dict[str, Any]], predictions: list[dict[str, Any]], scorer: Any
) -> dict[str, Any]:
    """Check IDs and call the pinned scorer's normalized() for every row.

    The scorer itself rejects unknown and duplicate prediction IDs and checks
    finite, non-negative label probabilities with sum within 0.01.  Phase 0
    additionally requires complete coverage because uniform predictions were
    requested for every item; missing predictions are otherwise allowed by the
    official scorer and count as wrong.
    """
    tasks_by_id = {task["id"]: task for task in tasks}
    if len(tasks_by_id) != len(tasks):
        raise ValueError("duplicate task id in input")
    seen: set[str] = set()
    unknown = 0
    duplicates = 0
    extra_label_rows = 0
    missing_label_rows = 0
    sums: list[float] = []
    for prediction in predictions:
        item_id = prediction["id"]
        if item_id not in tasks_by_id:
            unknown += 1
            raise ValueError("unknown prediction id")
        if item_id in seen:
            duplicates += 1
            raise ValueError("duplicate prediction id")
        seen.add(item_id)
        task = tasks_by_id[item_id]
        probs = prediction["probs"]
        if not isinstance(probs, dict):
            raise ValueError("prediction probs must be an object")
        labels = task["labels"]
        if any(label not in probs for label in labels):
            # noul is the one official exception: normalized() can synthesize
            # no from yes.  Keep this as a measurement, not a new scorer rule.
            missing_label_rows += 1
        if any(label not in labels for label in probs):
            extra_label_rows += 1
        normalized = scorer.normalized(task, probs)
        sums.append(sum(float(normalized[label]) for label in labels))
    missing = len(tasks_by_id) - len(seen)
    if unknown or duplicates or missing:
        raise ValueError("prediction IDs do not exactly cover the task IDs")
    if not sums:
        raise ValueError("no predictions to validate")
    return {
        "task_rows": len(tasks),
        "prediction_rows": len(predictions),
        "unique_prediction_ids": len(seen),
        "missing_prediction_rows": missing,
        "unknown_prediction_rows": unknown,
        "duplicate_prediction_rows": duplicates,
        "scorer_normalized_rows": len(sums),
        "scorer_sum_tolerance": SCORER_SUM_TOLERANCE,
        "probability_sum_min": min(sums),
        "probability_sum_max": max(sums),
        "max_abs_probability_sum_error": max(abs(value - 1.0) for value in sums),
        "all_probability_sums_within_scorer_tolerance": all(
            abs(value - 1.0) <= SCORER_SUM_TOLERANCE for value in sums
        ),
        "rows_with_any_missing_label_key": missing_label_rows,
        "rows_with_extra_label_keys": extra_label_rows,
        "all_rows_cover_item_labels": missing_label_rows == 0 and extra_label_rows == 0,
    }


def predict() -> dict[str, Any]:
    tasks = read_jsonl(DATA_PATH)
    predictions = generate_uniform_predictions(tasks)
    scorer = load_official_scorer(SCORER_PATH)
    validation = validate_predictions_with_scorer(tasks, predictions, scorer)
    write_jsonl(PREDICTIONS_PATH, predictions)
    result = {
        "ok": True,
        "generated_at": utc_now(),
        "pin": PIN,
        "data_sha256": sha256_file(DATA_PATH),
        "scorer_sha256": sha256_file(SCORER_PATH),
        "predictions_path": relative_path(PREDICTIONS_PATH),
        "predictions_sha256": sha256_file(PREDICTIONS_PATH),
        "prediction_rule": "for every item, each label receives float 1/K; K=len(labels)",
        "validation": validation,
    }
    write_json(CACHE_DIR / "prediction-validation.json", result)
    return result


def score() -> dict[str, Any]:
    """Run the unmodified pinned score.py CLI and save aggregate JSON output."""
    command = [
        sys.executable,
        str(SCORER_PATH),
        str(PREDICTIONS_PATH),
        "--data",
        str(DATA_PATH),
        "--json",
    ]
    started = utc_now()
    completed = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    finished = utc_now()
    (CACHE_DIR / "scorer-output.json").write_text(completed.stdout, encoding="utf-8")
    (CACHE_DIR / "scorer-stderr.txt").write_text(completed.stderr, encoding="utf-8")
    result: dict[str, Any] = {
        "ok": completed.returncode == 0,
        "started_at": started,
        "finished_at": finished,
        "command": command,
        "shell_command": shlex.join(command),
        "cwd": str(REPO_ROOT),
        "returncode": completed.returncode,
        "stdout_sha256": hashlib.sha256(completed.stdout.encode("utf-8")).hexdigest(),
        "stderr_sha256": hashlib.sha256(completed.stderr.encode("utf-8")).hexdigest(),
        "scorer_sha256": sha256_file(SCORER_PATH),
        "data_sha256": sha256_file(DATA_PATH),
        "predictions_sha256": sha256_file(PREDICTIONS_PATH),
    }
    if completed.returncode == 0:
        result["aggregate"] = json.loads(completed.stdout)
    write_json(CACHE_DIR / "scorer-run.json", result)
    if completed.returncode != 0:
        raise RuntimeError(f"official scorer failed with return code {completed.returncode}")
    return result


# ---------------------------------------------------------------------------
# Aggregate-only schema and text measurements


def canonical_state_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        # Measurement convention only: deterministic JSON for structured state.
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    raise ValueError("state must be a string or object")


def option_texts(task: dict[str, Any]) -> list[str]:
    """Match predict_letters.py's option-description construction, without ML imports."""
    question = task["question"]
    qtype = question["type"]
    criteria = question["criteria"]
    if qtype == "noul":
        pairs = [(key, criteria.get(key, f"The proposition is {key}.")) for key in ("true", "false")]
    elif qtype == "choice" and isinstance(criteria, dict):
        pairs = [(key, text or key) for key, text in criteria.items()]
    elif qtype == "choice":
        pairs = [(str(key), str(key)) for key in criteria]
    else:
        pairs = [(str(index), text) for index, text in enumerate(criteria)]
    return [f"{key}: {text}" for key, text in pairs]


def text_scopes(task: dict[str, Any]) -> dict[str, str]:
    state = canonical_state_text(task["state"])
    question = "\n".join([str(task["question"]["instructions"]), *option_texts(task)])
    return {
        "state": state,
        "question": question,
        "state_plus_question": state + "\n" + question,
    }


def whitespace_tokens(text: str) -> list[str]:
    """Raw whitespace-delimited words; punctuation remains attached."""
    return text.split()


def regex_tokens(text: str) -> list[str]:
    """The existing prepare.py tokenization convention, reproduced exactly."""
    return TOKEN_RE.findall(text.lower())


def percentile(values: list[int | float], probability: float) -> float:
    """Linear-interpolated percentile at position (n-1)*p."""
    if not values:
        raise ValueError("percentile of empty sequence")
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def length_stats(values: list[int]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "min": None, "p50": None, "p95": None, "max": None, "mean": None}
    return {
        "count": len(values),
        "min": min(values),
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "max": max(values),
        "mean": sum(values) / len(values),
    }


def strict_threshold_counts(values: list[int], thresholds: Iterable[int] = LENGTH_THRESHOLDS) -> dict[str, int]:
    """Count values strictly greater than each threshold."""
    return {str(threshold): sum(value > threshold for value in values) for threshold in thresholds}


def _string_counts(values: Iterable[Any]) -> dict[str, int]:
    counts = Counter("<null>" if value is None else str(value) for value in values)
    return dict(sorted(counts.items()))


def _group_stats(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for task in tasks:
        group = task.get("group")
        if group is not None:
            grouped.setdefault(str(group), []).append(task)
    sizes = Counter(len(members) for members in grouped.values())
    by_family: dict[str, Any] = {}
    families = sorted({str(task.get("family")) for task in tasks})
    for family in families:
        members = [task for task in tasks if str(task.get("family")) == family and task.get("group") is not None]
        if not members:
            continue
        family_groups: dict[str, int] = Counter(str(task["group"]) for task in members)
        by_family[family] = {
            "rows": len(members),
            "groups": len(family_groups),
            "group_size_distribution": {
                str(size): count for size, count in sorted(Counter(family_groups.values()).items())
            },
        }
    pair_fields = sorted({key for task in tasks for key in task if "pair" in key.lower()})
    return {
        "field_present": any("group" in task for task in tasks),
        "non_null_rows": sum(len(members) for members in grouped.values()),
        "null_rows": len(tasks) - sum(len(members) for members in grouped.values()),
        "distinct_non_null_groups": len(grouped),
        "group_size_distribution": {str(size): count for size, count in sorted(sizes.items())},
        "by_family": by_family,
        "pair_field_present": bool(pair_fields),
        "pair_field_names": pair_fields,
    }


def _target_stats(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [task for task in tasks if task.get("target_probs") is not None]
    exact_rows = 0
    exact_key_rows = 0
    omitted_key_rows = 0
    extra_key_rows = 0
    valid_numeric_rows = 0
    sums: list[float] = []
    argmax_matches = 0
    omitted_question_types: Counter[str] = Counter()
    omitted_families: Counter[str] = Counter()
    omitted_label_key_types: Counter[str] = Counter()
    omitted_target_key_types: Counter[str] = Counter()
    omitted_per_row: Counter[int] = Counter()
    for task in rows:
        target = task["target_probs"]
        labels = task["labels"]
        if not isinstance(target, dict):
            continue
        keys = set(target)
        if keys == set(labels):
            exact_key_rows += 1
        omitted = [label for label in labels if label not in target]
        extra = [key for key in keys if key not in labels]
        if omitted:
            omitted_key_rows += 1
            omitted_question_types[str(task["question"]["type"])] += 1
            omitted_families[str(task.get("family"))] += 1
            omitted_per_row[len(omitted)] += 1
            omitted_label_key_types.update(type(label).__name__ for label in omitted)
            omitted_target_key_types.update(type(key).__name__ for key in keys)
        extra_key_rows += bool(extra)
        # This is deliberately the same missing-key convention as score.py's
        # item_outcome TVD calculation: target.get(label, 0.0).
        values = [float(target.get(label, 0.0)) for label in labels]
        numeric_ok = all(math.isfinite(value) and value >= 0 for value in values)
        valid_numeric_rows += numeric_ok
        total = sum(values)
        sums.append(total)
        if numeric_ok and abs(total - 1.0) <= 1e-12:
            exact_rows += 1
        expected = str(task["expected"]) if task["question"]["type"] == "score" else task["expected"]
        best = max(labels, key=lambda label: float(target.get(label, 0.0)))
        argmax_matches += expected == best
    programmatic_calibration_rows = sum(
        task.get("label_source") == "programmatic"
        and task.get("family") in {"calibration", "calibration_gen"}
        for task in rows
    )
    return {
        "non_null_rows": len(rows),
        "dict_rows": sum(isinstance(task["target_probs"], dict) for task in rows),
        "exact_target_probs_rows": exact_rows,
        "exact_definition": "non-null object; finite non-negative values over labels using scorer's missing-key=0 rule; sum within 1e-12 of 1",
        "exact_label_key_set_rows": exact_key_rows,
        "rows_with_omitted_label_keys": omitted_key_rows,
        "rows_with_extra_label_keys": extra_key_rows,
        "finite_nonnegative_rows": valid_numeric_rows,
        "sum_over_labels_min": min(sums) if sums else None,
        "sum_over_labels_max": max(sums) if sums else None,
        "rows_sum_within_scorer_tolerance": sum(abs(value - 1.0) <= SCORER_SUM_TOLERANCE for value in sums),
        "expected_argmax_match_rows": argmax_matches,
        "argmax_comparison": "score expected converted to str; other types compared directly; missing target labels default to 0 as in score.py",
        "label_source_counts": _string_counts(task.get("label_source") for task in rows),
        "family_counts": _string_counts(task.get("family") for task in rows),
        "programmatic_calibration_rows": programmatic_calibration_rows,
        "source_evidence": {
            "readme_line": 142,
            "readme_evidence": "README.md line 142 documents target_probs on 129 calibration items as the exact probability of each option implied by the state.",
            "arxiv_id": "arXiv:2610.17205",
            "arxiv_access": "Identifier recorded from the manager authorization; not fetched because Phase 0 allows only four dataset files.",
            "semantic_tag": "exact_posterior",
            "semantic_tag_basis": "Source-documented semantics for the programmatic calibration targets; not independently re-derived by Phase 0.",
            "programmatic_calibration_rows": programmatic_calibration_rows,
        },
        "omitted_key_caveat": f"{omitted_key_rows} rows omit label keys. score.py item_outcome uses target.get(lab, 0.0) for TVD, so omitted labels are treated as zero; do not repair or reject the pinned rows on key-set equality alone.",
        "scorer_missing_key_handling": "target.get(lab, 0.0) in score.py item_outcome; prediction normalization separately checks predicted probabilities over item labels.",
        "omitted_key_breakdown": {
            "rows": omitted_key_rows,
            "question_type_counts": dict(sorted(omitted_question_types.items())),
            "family_counts": dict(sorted(omitted_families.items())),
            "omitted_label_key_type_counts": dict(sorted(omitted_label_key_types.items())),
            "target_object_key_type_counts": dict(sorted(omitted_target_key_types.items())),
            "omitted_labels_per_row_distribution": {str(k): v for k, v in sorted(omitted_per_row.items())},
            "raw_keys_or_rows_included": False,
        },
    }


def measure_tasks(
    tasks: list[dict[str, Any]],
    vocab: dict[str, int],
    current_max_seq_len: int = 256,
    current_k_max: int = 8,
    sample_size: int = 200,
) -> dict[str, Any]:
    """Return aggregate facts only; no row IDs, text, or token lists are emitted."""
    if not tasks:
        raise ValueError("no tasks to measure")
    vocab_keys = set(vocab)
    type_counts = _string_counts(task["question"]["type"] for task in tasks)
    tier_counts = _string_counts(task.get("tier") for task in tasks)
    language_counts = _string_counts(task.get("language") for task in tasks)
    family_counts = _string_counts(task.get("family") for task in tasks)
    k_counts = Counter(len(task["labels"]) for task in tasks)
    k_by_type: dict[str, Any] = {}
    for qtype in sorted({task["question"]["type"] for task in tasks}):
        subset = [task for task in tasks if task["question"]["type"] == qtype]
        k_by_type[qtype] = _string_counts(len(task["labels"]) for task in subset)

    lengths: dict[str, dict[str, list[int]]] = {
        scope: {"whitespace": [], "prepare_regex": []} for scope in ("state", "question", "state_plus_question")
    }
    oov: dict[str, dict[str, Any]] = {}
    oov_accumulators = {
        scope: {"total": 0, "oov": 0, "unique": set(), "unique_oov": set()}
        for scope in ("state", "question", "state_plus_question")
    }
    sample_accumulator = {"total": 0, "oov": 0, "unique": set(), "unique_oov": set()}
    for index, task in enumerate(tasks):
        scopes = text_scopes(task)
        for scope, text in scopes.items():
            raw_tokens = whitespace_tokens(text)
            prepared_tokens = regex_tokens(text)
            lengths[scope]["whitespace"].append(len(raw_tokens))
            lengths[scope]["prepare_regex"].append(len(prepared_tokens))
            accumulator = oov_accumulators[scope]
            accumulator["total"] += len(prepared_tokens)
            accumulator["unique"].update(prepared_tokens)
            for token in prepared_tokens:
                if token not in vocab_keys:
                    accumulator["oov"] += 1
                    accumulator["unique_oov"].add(token)
            if scope == "state_plus_question" and index < sample_size:
                sample_accumulator["total"] += len(prepared_tokens)
                sample_accumulator["unique"].update(prepared_tokens)
                for token in prepared_tokens:
                    if token not in vocab_keys:
                        sample_accumulator["oov"] += 1
                        sample_accumulator["unique_oov"].add(token)
    for scope, accumulator in oov_accumulators.items():
        total = accumulator["total"]
        oov[scope] = {
            "total_regex_tokens": total,
            "oov_regex_tokens": accumulator["oov"],
            "oov_rate": accumulator["oov"] / total if total else None,
            "unique_regex_tokens": len(accumulator["unique"]),
            "unique_oov_regex_tokens": len(accumulator["unique_oov"]),
            "unique_oov_rate": len(accumulator["unique_oov"]) / len(accumulator["unique"]) if accumulator["unique"] else None,
        }
    sample_total = sample_accumulator["total"]
    sample_oov = {
        "definition": f"first {min(sample_size, len(tasks))} rows in source order; deterministic, not random",
        "rows": min(sample_size, len(tasks)),
        "total_regex_tokens": sample_total,
        "oov_regex_tokens": sample_accumulator["oov"],
        "oov_rate": sample_accumulator["oov"] / sample_total if sample_total else None,
        "unique_regex_tokens": len(sample_accumulator["unique"]),
        "unique_oov_regex_tokens": len(sample_accumulator["unique_oov"]),
    }

    score_rows = [task for task in tasks if task["question"]["type"] == "score"]
    noul_rows = [task for task in tasks if task["question"]["type"] == "noul"]
    primary_lengths = lengths["state_plus_question"]
    # Existing prepare.py layout: [CLS], two leading [SEP]s, one [SEP]
    # after each of K option blocks, and [DECIDE] = K+4 non-PAD token IDs.
    # This is reported separately from raw text lengths; it is not a new T.
    special_token_overhead = [len(task["labels"]) + 4 for task in tasks]
    overhead_adjusted_lengths = [
        value + overhead
        for value, overhead in zip(primary_lengths["prepare_regex"], special_token_overhead)
    ]
    unicode_counts: Counter[str] = Counter()
    # Count only separator characters in the already parsed strings; no text is emitted.
    for task in tasks:
        scopes = text_scopes(task)
        # Count each source scope once, not the combined scope a second time.
        for scope in ("state", "question"):
            for character in ("\u2028", "\u2029", "\x85"):
                unicode_counts[f"U+{ord(character):04X}"] += scopes[scope].count(character)

    return {
        "row_count": len(tasks),
        "top_level_field_names": sorted({key for task in tasks for key in task}),
        "question_field_names": sorted({key for task in tasks for key in task["question"]}),
        "unique_id_count": len({task["id"] for task in tasks}),
        "duplicate_id_rows": len(tasks) - len({task["id"] for task in tasks}),
        "question_type_counts": type_counts,
        "tier_counts": tier_counts,
        "language_counts": language_counts,
        "non_en_rows": sum(count for language, count in language_counts.items() if language != "en"),
        "family_counts": family_counts,
        "k_distribution": {str(k): count for k, count in sorted(k_counts.items())},
        "k_min": min(k_counts),
        "k_max": max(k_counts),
        "k_by_question_type": k_by_type,
        "k_rows_exceeding_current_k_max": sum(len(task["labels"]) > current_k_max for task in tasks),
        "target_probs": _target_stats(tasks),
        "groups": _group_stats(tasks),
        "state_container_counts": _string_counts(type(task["state"]).__name__ for task in tasks),
        "question_criteria_container_counts_by_type": {
            qtype: _string_counts(type(task["question"]["criteria"]).__name__ for task in tasks if task["question"]["type"] == qtype)
            for qtype in sorted({task["question"]["type"] for task in tasks})
        },
        "label_element_type_counts": _string_counts(type(label).__name__ for task in tasks for label in task["labels"]),
        "expected_type_counts_by_question_type": {
            qtype: _string_counts(type(task["expected"]).__name__ for task in tasks if task["question"]["type"] == qtype)
            for qtype in sorted({task["question"]["type"] for task in tasks})
        },
        "score_labels_exactly_stringified_range_rows": sum(
            task["labels"] == [str(index) for index in range(len(task["labels"]))] for task in score_rows
        ),
        "score_rows": len(score_rows),
        "noul_rows_with_no_yes_label_set": sum(set(task["labels"]) == {"no", "yes"} for task in noul_rows),
        "noul_rows": len(noul_rows),
        "provenance_license_counts": _string_counts(task.get("provenance", {}).get("license") for task in tasks),
        "text_measurement": {
            "primary_scope": "state_plus_question",
            "scope_definition": "state + newline + question instructions + newline + option descriptions constructed like predict_letters.py; structured state is canonical JSON (sort_keys, compact separators, ensure_ascii=False)",
            "raw_word_definition": "Python str.split() whitespace-delimited tokens; punctuation remains attached",
            "regex_definition": TOKENIZER_CONVENTION,
            "percentile_definition": "linear interpolation at sorted position (n-1)*p; p50=p=0.50 and p95=p=0.95",
            "special_tokens_included": False,
            "truncation_applied": False,
            "lengths": {
                scope: {tokenizer: length_stats(values) for tokenizer, values in tokenizers.items()}
                for scope, tokenizers in lengths.items()
            },
            "length_threshold_curve": {
                "definition": "strict count of primary state_plus_question prepare-regex lengths greater than each threshold; raw text has no special tokens and no truncation",
                "thresholds": list(LENGTH_THRESHOLDS),
                "raw_prepare_regex": strict_threshold_counts(primary_lengths["prepare_regex"]),
                "raw_plus_existing_layout_special_token_ids": strict_threshold_counts(overhead_adjusted_lengths),
                "special_token_overhead": {
                    "label": "separate illustrative existing-prepare.py-layout overhead; not included in raw lengths and not a chosen T",
                    "formula": "K+4 non-PAD special token IDs per item: [CLS] + [SEP] after state + [SEP] after question + K option [SEP]s + [DECIDE]",
                    "one_id_per_special_token": True,
                    "included_in_raw_prepare_regex": False,
                    "distribution": length_stats(special_token_overhead),
                    "adjusted_length_definition": "raw primary prepare-regex length + (K+4), with no padding or truncation",
                    "adjusted_lengths": length_stats(overhead_adjusted_lengths),
                },
            },
            "primary_rows_exceeding_current_max_seq_len": {
                "definition": "strict > comparison; raw text only",
                "whitespace": sum(value > current_max_seq_len for value in primary_lengths["whitespace"]),
                "prepare_regex": sum(value > current_max_seq_len for value in primary_lengths["prepare_regex"]),
                "current_max_seq_len": current_max_seq_len,
            },
        },
        "oov": {
            "vocab_size": len(vocab),
            "metric": "occurrence-level OOV regex tokens / all regex tokens; raw input text only, no special tokens",
            "by_scope": oov,
            "first_200_sample": sample_oov,
        },
        "unicode_separator_counts_in_measured_text": dict(sorted(unicode_counts.items())),
    }


def measure() -> dict[str, Any]:
    tasks = read_jsonl(DATA_PATH)
    vocab_path = REPO_ROOT / "data" / "vocab.json"
    meta_path = REPO_ROOT / "data" / "meta.json"
    prepare_path = REPO_ROOT / "prepare.py"
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    if not isinstance(vocab, dict):
        raise ValueError("data/vocab.json must be a token-to-id object")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    current_max_seq_len = int(meta.get("max_seq_len", 256))
    current_k_max = int(meta.get("k_max", 8))
    measurements = measure_tasks(tasks, vocab, current_max_seq_len, current_k_max)
    result = {
        "ok": True,
        "measured_at": utc_now(),
        "pin": PIN,
        "data_sha256": sha256_file(DATA_PATH),
        "data_bytes": DATA_PATH.stat().st_size,
        "license_and_publication": {
            "dataset_card_license": DATASET_LICENSE,
            "per_item_provenance_license_counts": measurements["provenance_license_counts"],
            "converted_dataset_publication": "BLOCKED pending per-item license review",
            "usage_notice": EVAL_ONLY_NOTICE,
            "aggregate_only": True,
            "raw_rows_included": False,
        },
        "current_repo": {
            "vocab_path": relative_path(vocab_path),
            "vocab_sha256": sha256_file(vocab_path),
            "vocab_size": len(vocab),
            "meta_path": relative_path(meta_path) if meta_path.exists() else None,
            "meta_sha256": sha256_file(meta_path) if meta_path.exists() else None,
            "max_seq_len": current_max_seq_len,
            "k_max": current_k_max,
            "prepare_py_path": relative_path(prepare_path),
            "prepare_py_sha256": sha256_file(prepare_path),
            "tokenizer_convention": TOKENIZER_CONVENTION,
        },
        "measurements": measurements,
        "measured_vs_assumed": {
            "measured": "All counts, distributions, hashes, OOV rates, and length statistics in measurements are computed from the pinned JSONL and local vocab/meta files.",
            "assumptions_or_conventions": "Structured state is serialized as canonical JSON for measurement; option text follows predict_letters.py; raw text excludes special tokens and truncation; the 200-row OOV sample is source-order, not random. No candidate new vocab or model tokenizer is assumed.",
        },
    }
    write_json(CACHE_DIR / "measurements.json", result)
    return result


# ---------------------------------------------------------------------------
# CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("fetch", help="download exactly the four pinned files and record hashes")
    verify_parser = subparsers.add_parser("verify", help="verify cached hashes, optionally against pinned URLs")
    verify_parser.add_argument("--online", action="store_true", help="re-download and compare every pinned file")
    subparsers.add_parser("predict", help="generate and validate uniform 1/K predictions for every item")
    subparsers.add_parser("measure", help="write aggregate-only schema, length, and OOV measurements")
    subparsers.add_parser("score", help="run the unmodified official score.py CLI end-to-end")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "fetch":
        result = fetch_pinned()
    elif args.command == "verify":
        result = verify_pinned(load_manifest(), online=args.online)
        write_json(CACHE_DIR / "verification.json", result)
    elif args.command == "predict":
        result = predict()
    elif args.command == "measure":
        result = measure()
    elif args.command == "score":
        result = score()
    else:  # pragma: no cover - argparse enforces the choices
        raise AssertionError(args.command)
    # Keep stdout aggregate-only.  In particular, never print dataset rows.
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
