#!/usr/bin/env python3
"""Certify metric implementations with the stored-target oracle and audit gates.

This is an instrument check, not model-promotion or generalization evidence. The
oracle predicts the stored soft targets exactly, so its NLL is the entropy floor
under the training metric's clamp. Gate intervals use three paired baseline
jobs and the pre-registered df=2 Student-t multiplier.

The default inputs are tracked, hash-pinned public fixtures. Local done JSON is
an explicit override for developers who want to cross-check the public extract.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "docs" / "research" / "oracle-validation"
DEFAULT_BASELINES_FILE = ROOT / "docs" / "research" / "oracle-baselines.json"
DEFAULT_LEDGER = ROOT / "results-jev.tsv"
VALIDATION_FILES = ("meta.json", "val_target.bin", "val_outcome.bin", "val_k.bin")
CLAMP = 1e-12
DF2_T_09875 = 6.205346816570689
METRICS = ("val_nll", "val_brier", "val_ece", "val_acc")
LEDGER_COLUMN = {"val_nll": 1, "val_brier": 2, "val_acc": 4, "val_ece": 5, "num_steps": 7}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_fixture(data_dir: Path) -> dict[str, object] | None:
    path = data_dir / "manifest.json"
    if not path.exists():
        return None
    manifest = json.loads(path.read_text())
    for name, expected in manifest["files"].items():
        target = data_dir / name
        if target.stat().st_size != int(expected["bytes"]):
            raise ValueError(f"fixture size mismatch: {name}")
        if sha256(target) != expected["sha256"]:
            raise ValueError(f"fixture SHA-256 mismatch: {name}")
    return manifest


def load_validation(data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    manifest = verify_fixture(data_dir)
    meta = json.loads((data_dir / "meta.json").read_text())
    n, k_max = int(meta["num_val"]), int(meta["k_max"])
    targets = np.fromfile(data_dir / "val_target.bin", dtype="<f4")
    outcomes = np.fromfile(data_dir / "val_outcome.bin", dtype="<i4")
    ks = np.fromfile(data_dir / "val_k.bin", dtype="<i4")
    if targets.size != n * k_max or outcomes.size != n or ks.size != n:
        raise ValueError("validation arrays do not match meta.json dimensions")
    targets = targets.reshape(n, k_max)
    if manifest is not None:
        if int(manifest["row_count"]) != n:
            raise ValueError("fixture row count mismatch")
        arrays = (("val_target.bin", targets), ("val_outcome.bin", outcomes), ("val_k.bin", ks))
        for name, array in arrays:
            expected = manifest["arrays"][name]
            if expected["dtype"] != array.dtype.str or expected["shape"] != list(array.shape):
                raise ValueError(f"fixture dtype or shape mismatch: {name}")
        k_manifest = manifest["arrays"]["val_k.bin"]
        if int(k_manifest["minimum"]) != int(ks.min()) or int(k_manifest["maximum"]) != int(ks.max()):
            raise ValueError("fixture variable-K range mismatch")
        if bool(k_manifest["variable"]) != bool(np.unique(ks).size > 1):
            raise ValueError("fixture variable-K marker mismatch")
    return targets, outcomes, ks


def oracle_metrics(
    targets: np.ndarray, outcomes: np.ndarray, ks: np.ndarray | None = None
) -> dict[str, float]:
    """Mirror train.cpp accumulation, first-index argmax, and stable ECE sort."""
    n, k_max = targets.shape
    nll = brier = kl = 0.0
    argmax_hits = sampled_hits = 0
    confidences: list[float] = []
    hits: list[int] = []
    for i in range(n):
        p = targets[i]
        k = int(ks[i]) if ks is not None else k_max
        if not 1 <= k <= k_max:
            raise ValueError(f"invalid option count at row {i}: {k}")
        row_nll = row_brier = row_kl = 0.0
        target_argmax = 0
        max_p = float(p[0])
        pred_argmax = 0
        for j in range(k):
            pj = float(p[j])
            tj = float(p[j])
            clamped = max(pj, CLAMP)
            row_nll -= tj * math.log(clamped)
            delta = pj - tj
            row_brier += delta * delta
            if tj > 0.0:
                row_kl += tj * (math.log(tj) - math.log(clamped))
            if j > 0 and pj > max_p:
                max_p = pj
                pred_argmax = j
            if j > 0 and float(p[j]) > float(p[target_argmax]):
                target_argmax = j
        nll += row_nll
        brier += row_brier
        kl += row_kl
        hit = int(pred_argmax == int(outcomes[i]))
        argmax_hits += int(pred_argmax == target_argmax)
        sampled_hits += hit
        confidences.append(max_p)
        hits.append(hit)

    order = sorted(range(n), key=lambda i: confidences[i])
    ece = 0.0
    for b in range(10):
        lo, hi = b * n // 10, (b + 1) * n // 10
        if lo == hi:
            continue
        sum_conf = 0.0
        sum_hit = 0
        for i in range(lo, hi):
            sum_conf += confidences[order[i]]
            sum_hit += hits[order[i]]
        count = hi - lo
        ece += (count / n) * abs(sum_hit / count - sum_conf / count)
    return {
        "val_nll": nll / n,
        "val_brier": brier / n,
        "val_kl": kl / n,
        "val_ece": ece,
        "val_acc": argmax_hits / n,
        "val_acc_sampled": sampled_hits / n,
    }


def df2_quantile(probability: float) -> float:
    """Closed-form Student-t quantile for df=2; no scipy dependency."""
    if not 0.5 < probability < 1.0:
        raise ValueError("df=2 closed form here expects probability in (0.5, 1)")
    x = 2.0 * probability - 1.0
    return math.sqrt(2.0) * x / math.sqrt(1.0 - x * x)


def paired_stats(deltas: Iterable[float]) -> dict[str, float | int]:
    values = list(deltas)
    n = len(values)
    if n < 2:
        raise ValueError("paired interval needs at least two deltas")
    mean = sum(values) / n
    variance = sum((x - mean) ** 2 for x in values) / (n - 1)
    se = math.sqrt(variance / n)
    if n != 3:
        raise ValueError("this audit intentionally supports only the registered n=3 panel")
    half = DF2_T_09875 * se
    return {
        "n": n,
        "mean": mean,
        "sd": math.sqrt(variance),
        "ci_low": mean - half,
        "ci_high": mean + half,
    }


def load_public_baselines(
    path: Path, ledger_path: Path
) -> tuple[dict[str, dict[str, object]], dict[str, object]]:
    extract = json.loads(path.read_text())
    jobs = extract["jobs"]
    ledger_lines = ledger_path.read_text().splitlines()
    for job_id, record in jobs.items():
        for key in ("seed", "commit", "local_exit", "actual_provider", "provider_evidence", "gpu"):
            if key not in record:
                raise ValueError(f"{job_id}: missing provenance label {key}")
        if len(record["commit"]) != 40 or int(record["local_exit"]) != 0:
            raise ValueError(f"{job_id}: invalid commit or local exit label")
        for key in (*METRICS, "num_steps", "exit_code"):
            if key not in record["metrics"]:
                raise ValueError(f"{job_id}: missing metric label {key}")
        if int(record["metrics"]["exit_code"]) != 0 or int(record["metrics"]["num_steps"]) <= 0:
            raise ValueError(f"{job_id}: invalid exit or step label")
        rows = record.get("ledger_rows") or []
        if not rows:
            raise ValueError(f"{job_id}: no public ledger rows")
        matched = False
        for line_number in rows:
            cells = ledger_lines[line_number - 1].split("\t")
            if len(cells) != 10:
                continue
            try:
                matched = all(
                    float(cells[column]) == float(record["metrics"][metric])
                    for metric, column in LEDGER_COLUMN.items()
                    if metric != "num_steps"
                ) and int(cells[LEDGER_COLUMN["num_steps"]]) == int(
                    record["metrics"]["num_steps"]
                )
            except (ValueError, TypeError):
                matched = False
            if matched:
                break
        if not matched:
            raise ValueError(f"{job_id}: public ledger cells do not match the extract")
    metadata = {key: value for key, value in extract.items() if key != "jobs"}
    return jobs, metadata


def audit_group(
    name: str,
    job_ids: list[str],
    oracle: dict[str, float],
    done_dir: Path | None = None,
    baselines: dict[str, dict[str, object]] | None = None,
) -> dict[str, object]:
    if len(job_ids) != 3 or len(set(job_ids)) != 3:
        raise ValueError(f"{name}: exactly three distinct baseline jobs are required")
    if (done_dir is None) == (baselines is None):
        raise ValueError("provide exactly one of done_dir or baselines")
    records = []
    for job_id in job_ids:
        if baselines is not None:
            metrics = baselines[job_id]["metrics"]
        else:
            done = json.loads((done_dir / f"{job_id}.json").read_text())
            metrics = done["metrics"]
        records.append((job_id, metrics))
    comparisons: dict[str, object] = {}
    keep = True
    for metric in METRICS:
        deltas = [float(oracle[metric]) - float(metrics[metric]) for _, metrics in records]
        stats = paired_stats(deltas)
        if metric == "val_nll":
            passed = stats["ci_high"] < 0.0
        elif metric in ("val_brier", "val_ece"):
            passed = stats["ci_high"] <= 0.0
        else:
            passed = stats["ci_low"] >= 0.0
        keep = keep and bool(passed)
        comparisons[metric] = {**stats, "keep_direction_passes": bool(passed)}
    mean_nll = sum(float(metrics["val_nll"]) for _, metrics in records) / 3
    return {
        "job_ids": job_ids,
        "baseline_mean_nll": mean_nll,
        "oracle_minus_baseline_nll": float(oracle["val_nll"]) - mean_nll,
        "comparisons": comparisons,
        "all_current_keep_gates_pass": keep,
    }


def build_report(
    data_dir: Path,
    done_dir: Path | None,
    groups: list[tuple[str, list[str]]],
    *,
    baselines_file: Path | None = None,
    ledger_path: Path | None = None,
) -> dict[str, object]:
    targets, outcomes, ks = load_validation(data_dir)
    oracle = oracle_metrics(targets, outcomes, ks)
    metadata: dict[str, object] = {}
    baselines = None
    if baselines_file is not None:
        if ledger_path is None:
            raise ValueError("public baselines require a ledger path")
        baselines, metadata = load_public_baselines(baselines_file, ledger_path)
    reports = [
        audit_group(name, ids, oracle, done_dir=done_dir, baselines=baselines)
        for name, ids in groups
    ]
    manifest_path = data_dir / "manifest.json"
    report: dict[str, object] = {
        "scope": "instrument certification only; not model-promotion evidence",
        "validation_rows": int(targets.shape[0]),
        "oracle": oracle,
        "df2_t_0.9875_registered": DF2_T_09875,
        "df2_t_0.9875_closed_form": df2_quantile(0.9875),
        "groups": {name: report for (name, _), report in zip(groups, reports)},
        "input_provenance": {
            "validation_files": {name: sha256(data_dir / name) for name in VALIDATION_FILES},
            "validation_manifest_sha256": sha256(manifest_path) if manifest_path.exists() else None,
            "baseline_extract_sha256": sha256(baselines_file) if baselines_file else None,
            "baseline_extract_metadata": metadata,
        },
    }
    if len(reports) == 2:
        first, second = reports
        denominator = float(first["baseline_mean_nll"]) - float(oracle["val_nll"])
        closed = float(first["baseline_mean_nll"]) - float(second["baseline_mean_nll"])
        report["descriptive_gap_closure_first_to_second"] = {
            "fraction": closed / denominator,
            "remaining_nll": float(second["baseline_mean_nll"]) - float(oracle["val_nll"]),
            "warning": "descriptive and unmerged; stored-target entropy is not an external Bayes floor",
        }
    return report


def parse_group(value: str) -> tuple[str, list[str]]:
    name, separator, ids = value.partition("=")
    if not separator or not name:
        raise argparse.ArgumentTypeError("group must be NAME=JID,JID,JID")
    return name, ids.split(",")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--done-dir", type=Path, help="local done JSON override")
    source.add_argument("--baselines-file", type=Path)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--baseline-group", type=parse_group, action="append", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    baselines_file = args.baselines_file
    if args.done_dir is None and baselines_file is None:
        baselines_file = DEFAULT_BASELINES_FILE
    report = build_report(
        args.data_dir,
        args.done_dir,
        args.baseline_group,
        baselines_file=baselines_file,
        ledger_path=args.ledger,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
