#!/usr/bin/env python3
"""Collect one strict, aggregate-only OpenDecisions eval-only inference job.

The job must use unlabeled tokens/len/K binaries and `infer --eval-only`.
This collector verifies exact code/data/checkpoint identity, parses every
prediction independently, cross-checks parse_infer.py + adapter.py, then runs
the pinned unmodified score.py on the full source and the supplied item subset.
Raw items, position probabilities, and predictions never leave the private dir.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

POOL = Path("/home/carlid/dev/m5-flash-decision/pool")
DEFAULT_SOURCE = Path("/home/carlid/dev/m5-flash-decision/evals/phase0/.cache/ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe/opendecisions.jsonl")
DEFAULT_SCORE = DEFAULT_SOURCE.with_name("score.py")
SOURCE_SHA256 = "78614972006c5e5efbbfc121ce31e15cf576ef6c0cdf24a229b33d34d2bfcda6"
SCORER_SHA256 = "478d14ae7a779c72e0dcd6c3225a3462e24faa8d7e8092afb0d6422ff84e4377"
EXAMPLE_RE = re.compile(
    r"example (\d+): K=(\d+) len=(\d+) pred=(\d+) probs=(.*)")
PROB_RE = re.compile(r"(\d+):([0-9]+(?:\.[0-9]+)?)")
MODEL_RE = re.compile(
    r"model: d_model=\d+ n_heads=\d+ n_layers=\d+ d_ff=\d+ "
    r"k_max=\d+ params=\d+ device=\S+ a1_pool=(\d+)")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def run_json(command: list[str]) -> dict:
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def strict_eval_examples(log_text: str, items: list[dict], max_seq_len: int) -> dict[int, list[float]]:
    """Fail closed on any missing, duplicate, malformed, or inconsistent row."""
    parsed: dict[int, list[float]] = {}
    example_lines = 0
    for line in log_text.split("\n"):
        stripped = line.strip()
        if not stripped.startswith("example "):
            continue
        example_lines += 1
        match = EXAMPLE_RE.fullmatch(stripped)
        if not match:
            raise ValueError("malformed or labeled example line in eval-only log")
        idx, k, valid_len, pred = (int(match.group(i)) for i in range(1, 5))
        if idx in parsed or not 0 <= idx < len(items):
            raise ValueError("duplicate or out-of-range example index")
        if k != len(items[idx]["labels"]):
            raise ValueError("example K differs from item labels")
        if not 1 <= valid_len <= max_seq_len:
            raise ValueError("example valid length outside strict sequence bound")
        tokens = match.group(5).split()
        if len(tokens) != k:
            raise ValueError("wrong position-probability count")
        probs: list[float | None] = [None] * k
        for token in tokens:
            pm = PROB_RE.fullmatch(token)
            if not pm:
                raise ValueError("malformed position probability")
            pos, prob = int(pm.group(1)), float(pm.group(2))
            if not 0 <= pos < k or probs[pos] is not None:
                raise ValueError("duplicate or out-of-range position")
            if not math.isfinite(prob) or not 0.0 <= prob <= 1.0:
                raise ValueError("invalid probability")
            probs[pos] = prob
        if any(prob is None for prob in probs):
            raise ValueError("missing position probability")
        values = [float(prob) for prob in probs]
        if abs(sum(values) - 1.0) > 0.02:
            raise ValueError("position probabilities do not sum to one")
        if not 0 <= pred < k:
            raise ValueError("predicted argmax outside option range")
        # infer chooses argmax before printing four-decimal probabilities.
        # Rounded ties are valid; a strictly lower printed probability is not.
        if values[pred] != max(values):
            raise ValueError("predicted argmax differs from probabilities")
        parsed[idx] = values
    if example_lines != len(items) or set(parsed) != set(range(len(items))):
        raise ValueError("incomplete or repeated inference attempts")
    return parsed


def _tokens(extra: str) -> list[str]:
    return shlex.split(extra)


def _option(tokens: list[str], flag: str) -> str | None:
    return tokens[tokens.index(flag) + 1] if flag in tokens else None


def validate_a1_pool_runtime(meta: dict, log_text: str, expected: int) -> None:
    """Require meta, exactly one model line, and runtime readout to agree."""
    if expected not in (0, 1) or isinstance(expected, bool):
        raise ValueError("invalid expected a1-pool mode")
    if meta.get("a1_pool_required", 0) != expected:
        raise ValueError("meta a1-pool mismatch")
    model_lines = [line for line in log_text.split("\n")
                   if line.startswith("model: ")]
    if len(model_lines) != 1:
        raise ValueError("expected exactly one model runtime marker")
    match = MODEL_RE.fullmatch(model_lines[0])
    if not match or int(match.group(1)) != expected:
        raise ValueError("log a1-pool runtime marker mismatch")


def validate_logged_infer_commands(log_text: str, expected: int) -> None:
    """Require every logged infer command to agree with eval-only/runtime mode."""
    if expected not in (0, 1) or isinstance(expected, bool):
        raise ValueError("invalid expected a1-pool mode")
    commands = [line for line in log_text.split("\n")
                if "./build/infer " in line and "./build/train " not in line]
    if not commands:
        raise ValueError("remote command is not eval-only inference")
    for command in commands:
        tokens = _tokens(command)
        if "--eval-only" not in tokens:
            raise ValueError("remote command is not eval-only inference")
        if ("--a1-pool" in tokens) != bool(expected):
            raise ValueError("logged infer a1-pool flag mismatch")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--worktree", required=True)
    parser.add_argument("--items", required=True)
    parser.add_argument("--expected-items-sha", required=True)
    parser.add_argument("--data-manifest", required=True)
    parser.add_argument("--private", required=True)
    parser.add_argument("--aggregate-out", required=True)
    parser.add_argument("--expected-head", required=True)
    parser.add_argument("--expected-checkpoint", required=True)
    parser.add_argument("--expected-split", required=True)
    parser.add_argument("--expected-seq-len", required=True, type=int)
    parser.add_argument("--expected-a1-pool", required=True, type=int, choices=(0, 1))
    parser.add_argument("--expected-num-params", type=int)
    parser.add_argument("--source", default=str(DEFAULT_SOURCE))
    parser.add_argument("--score", default=str(DEFAULT_SCORE))
    args = parser.parse_args()
    os.umask(0o077)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.arm):
        raise ValueError("invalid arm label")
    if not re.fullmatch(r"[0-9a-f]{40}", args.expected_head):
        raise ValueError("expected HEAD must be a full SHA")
    out_path = Path(args.aggregate_out)
    if out_path.exists():
        raise ValueError("aggregate output already exists")

    wt = Path(args.worktree).resolve()
    private = Path(args.private).resolve()
    items_path = Path(args.items).resolve()
    source = Path(args.source).resolve()
    score = Path(args.score).resolve()
    done_path = POOL / "done" / f"{args.job}.json"
    done = json.loads(done_path.read_text())
    if done.get("id") != args.job or done.get("local_exit") != 0:
        raise ValueError("job did not complete successfully")
    if done.get("metrics", {}).get("exit_code") != 0:
        raise ValueError("remote exit code nonzero")
    if Path(done.get("worktree", "")).resolve() != wt:
        raise ValueError("job worktree mismatch")
    if done.get("pinned_commit", args.expected_head) != args.expected_head:
        raise ValueError("job pinned commit mismatch")
    if not str(done.get("commit", "")).startswith(args.expected_head[:7]):
        raise ValueError("job commit mismatch")
    head = subprocess.run(["git", "-C", str(wt), "rev-parse", "HEAD"],
                          check=True, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(wt), "status", "--porcelain"],
                           check=True, capture_output=True, text=True).stdout.strip()
    if head != args.expected_head or dirty:
        raise ValueError("eval worktree is not clean at the expected HEAD")

    tokens = _tokens(done.get("extra", ""))
    expected_options = {
        "--split": args.expected_split,
        "--seq-len": str(args.expected_seq_len),
        "--num-examples": "0",
        "--checkpoint": "checkpoint.bin",
    }
    for flag in ("--infer", "--eval-only", "--strict-seq-len"):
        if flag not in tokens:
            raise ValueError(f"missing required infer flag {flag}")
    for flag, value in expected_options.items():
        if _option(tokens, flag) != value:
            raise ValueError(f"infer option mismatch: {flag}")
    if ("--a1-pool" in tokens) != bool(args.expected_a1_pool):
        raise ValueError("a1-pool flag mismatch")
    if "--role-row-fallback" in tokens:
        raise ValueError("role-row fallback is outside this lean common-subset path")

    manifest_path = Path(args.data_manifest).resolve()
    manifest = json.loads(manifest_path.read_text())
    files = manifest.get("files", manifest)
    if not isinstance(files, dict) or not files:
        raise ValueError("invalid data manifest")
    expected_files: dict[Path, tuple[str, int | None]] = {
        wt / "checkpoint.bin": (args.expected_checkpoint, None)}
    for rel, entry in files.items():
        if isinstance(entry, str):
            digest, size = entry, None
        else:
            digest, size = entry["sha256"], entry.get("bytes")
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("invalid file digest in manifest")
        expected_files[wt / rel] = (digest, size)
    data_dir = wt / "data"
    actual_data = {p.relative_to(wt).as_posix() for p in data_dir.iterdir() if p.is_file()}
    expected_data = {rel for rel in files if rel.startswith("data/")}
    if actual_data != expected_data or any(p.is_dir() for p in data_dir.iterdir()):
        raise ValueError("data directory has missing, extra, or nested entries")
    if any(p.name.endswith(("_target.bin", "_outcome.bin")) for p in data_dir.iterdir()):
        raise ValueError("eval-only data contains target/outcome files")
    if data_dir.stat().st_mode & 0o777 != 0o700:
        raise ValueError("data directory mode is not 0700")
    for path, (digest, size) in expected_files.items():
        if not path.is_file() or sha(path) != digest:
            raise ValueError(f"input hash mismatch: {path}")
        if size is not None and path.stat().st_size != size:
            raise ValueError(f"input size mismatch: {path}")
        if path.stat().st_mode & 0o777 != 0o600:
            raise ValueError(f"input mode is not 0600: {path}")
    if sha(items_path) != args.expected_items_sha:
        raise ValueError("items hash mismatch")
    if sha(source) != SOURCE_SHA256 or sha(score) != SCORER_SHA256:
        raise ValueError("pinned source or scorer hash mismatch")

    items = load_jsonl(items_path)
    full = load_jsonl(source)
    full_by_id = {item["id"]: item for item in full}
    positions = {item["id"]: idx for idx, item in enumerate(full)}
    if any(item["id"] not in full_by_id or item != full_by_id[item["id"]] for item in items):
        raise ValueError("items are not an exact pinned-source subset")
    if [positions[item["id"]] for item in items] != sorted(positions[item["id"]] for item in items):
        raise ValueError("item order differs from pinned source")
    meta = json.loads((data_dir / "meta.json").read_text())
    vocab_sha = sha(data_dir / "vocab.json")
    role_sha = meta["option_roles"]["role_image_sha256"]
    log_path = Path(done["log"])
    log_text = log_path.read_text()
    validate_a1_pool_runtime(meta, log_text, args.expected_a1_pool)
    log_lines = set(log_text.split("\n"))
    required = [
        "eval_only_mode: predictions_only",
        "infer_metrics: predictions_only (no target/outcome files)",
        f"vocab_sha256: {vocab_sha}",
        f"role_image_sha256: {role_sha}",
        "loaded checkpoint: checkpoint.bin",
        f"running eval_probs on {len(items)} examples (batch-1, fixed order)...",
        f"infer_examples:  {len(items)}",
    ]
    for marker in required:
        if marker not in log_lines:
            raise ValueError(f"log marker missing: {marker!r}")
    if "infer_nll:" in log_text or "infer_acc:" in log_text:
        raise ValueError("label metrics found in eval-only log")
    if "REMOTE_EXIT_CODE=0" not in log_text and "REMOTE EXIT: 0" not in log_text:
        raise ValueError("remote success marker absent")
    validate_logged_infer_commands(log_text, args.expected_a1_pool)
    if args.expected_num_params is not None:
        params = {int(value) for value in re.findall(r"\bparams=(\d+)\b", log_text)}
        if params != {args.expected_num_params}:
            raise ValueError(f"parameter-count mismatch: {params}")

    strict = strict_eval_examples(log_text, items, args.expected_seq_len)
    phase_dir = private / f"{args.arm}-{args.job}"
    phase_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    position_path = phase_dir / "position_probs.jsonl"
    prediction_path = phase_dir / "predictions.jsonl"
    subprocess.run([sys.executable, str(wt / "evals/od-adapter/parse_infer.py"),
                    "--infer-output", str(log_path), "--items", str(items_path),
                    "--out", str(position_path)], check=True, capture_output=True, text=True)
    position_rows = load_jsonl(position_path)
    item_ids = [item["id"] for item in items]
    if [row.get("id") for row in position_rows] != item_ids:
        raise ValueError("parser output IDs/order mismatch")
    for idx, row in enumerate(position_rows):
        if row.get("position_probs") != strict[idx]:
            raise ValueError("parser output differs from strict parse")
    subprocess.run([sys.executable, str(wt / "evals/od-adapter/adapter.py"),
                    "--items", str(items_path), "--probs", str(position_path),
                    "--out", str(prediction_path)], check=True, capture_output=True, text=True)
    prediction_rows = load_jsonl(prediction_path)
    if [row.get("id") for row in prediction_rows] != item_ids:
        raise ValueError("adapter output IDs/order mismatch")

    full_score = run_json([sys.executable, str(score), str(prediction_path),
                           "--data", str(source), "--json"])
    subset_score = run_json([sys.executable, str(score), str(prediction_path),
                             "--data", str(items_path), "--json"])
    if full_score.get("items") != 2352 or full_score.get("predicted") != len(items):
        raise ValueError("full-file score cardinality mismatch")
    if subset_score.get("items") != len(items) or subset_score.get("predicted") != len(items):
        raise ValueError("subset score cardinality mismatch")

    report = {
        "status": "PASS",
        "schema": "od-eval-only-collect-v1",
        "aggregate_only": True,
        "raw_rows_ids_or_predictions_in_report": False,
        "arm": args.arm,
        "job": args.job,
        "commit": head,
        "provider": done.get("provider"),
        "worker": done.get("worker"),
        "checkpoint_sha256": args.expected_checkpoint,
        "data_manifest_sha256": sha(manifest_path),
        "items_sha256": args.expected_items_sha,
        "source_sha256": SOURCE_SHA256,
        "scorer_sha256": SCORER_SHA256,
        "done_sha256": sha(done_path),
        "log_sha256": sha(log_path),
        "collector_path": str(Path(__file__).resolve()),
        "collector_sha256": sha(Path(__file__).resolve()),
        "strict_examples": len(strict),
        "coverage": {"items": 2352, "predicted": len(items), "missing": 2352 - len(items)},
        "full_file_primary": full_score,
        "items_score": subset_score,
        "position_probs_sha256": sha(position_path),
        "prediction_stream_sha256": sha(prediction_path),
        "derived_artifacts_local_only": str(phase_dir),
        "raw_policy": "aggregate-only report; raw items/positions/predictions private 0700/0600",
    }
    if len(items) == 2311:
        report["common_subset_2311"] = subset_score
    tmp = out_path.with_name(out_path.name + ".tmp")
    with tmp.open("w") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.chmod(tmp, 0o600)
    os.replace(tmp, out_path)
    print(json.dumps({"status": "PASS", "job": args.job, "arm": args.arm,
                      "coverage": report["coverage"],
                      "capability": full_score.get("capability"),
                      "intelligence": full_score.get("intelligence"),
                      "calibration": full_score.get("calibration")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
