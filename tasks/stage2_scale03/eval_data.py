#!/usr/bin/env python3
"""Reconstruct the common eval subset and collect aggregate OD score.py results.

OD JSONL is used only inside local eval-only commands. Raw items, position
probabilities, and predictions stay in private 0700/0600 storage. This module
has no GO records, approval references, data manifests, or frozen worktrees.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO_ROOT / "evals" / "od-adapter"))
import common  # noqa: E402
import format as fmt  # noqa: E402

POOL = Path("/home/carlid/dev/m5-flash-decision/pool")
DEFAULT_SOURCE = Path("/home/carlid/dev/m5-flash-decision/evals/phase0/.cache/ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe/opendecisions.jsonl")
DEFAULT_SCORE = DEFAULT_SOURCE.with_name("score.py")
DEFAULT_PROBS = Path("/mnt/ssd/m5-datasets/od-eval-runs-scale01-20261223/scale01-t-seed42-0ff87bca/position_probs.jsonl")
OFFICIAL_SOURCE_SHA256 = "78614972006c5e5efbbfc121ce31e15cf576ef6c0cdf24a229b33d34d2bfcda6"
OFFICIAL_SCORER_SHA256 = "478d14ae7a779c72e0dcd6c3225a3462e24faa8d7e8092afb0d6422ff84e4377"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def secure_tree(root: Path) -> None:
    for dirpath, _, filenames in os.walk(root):
        os.chmod(dirpath, 0o700)
        for name in filenames:
            path = Path(dirpath) / name
            if not path.is_symlink():
                os.chmod(path, 0o600)


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write((json.dumps(value, indent=2, sort_keys=True) + "\n").encode())
    os.replace(temporary, path)
    os.chmod(path, 0o600)


def reconstruct_items(source: Path, probs: Path, out: Path) -> dict:
    """Select the prior eval-only ID subset, preserving source order and bytes."""
    ids = [json.loads(line)["id"] for line in probs.read_text().splitlines() if line.strip()]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate eval subset IDs")
    wanted = set(ids)
    selected = []
    with source.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["id"] in wanted:
                selected.append(row)
    if [row["id"] for row in selected] != ids:
        raise ValueError("eval subset order differs from source order")
    data = b"".join((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                    for row in selected)
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
    return {"rows": len(selected), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def verify_eval_data(worktree: Path, items_path: Path, train_meta_path: Path,
                     split: str = "odreal") -> dict:
    items = common.load_jsonl(items_path)
    data = worktree / "data"
    expected_files = {"meta.json", "vocab.json", f"{split}_tokens.bin",
                      f"{split}_len.bin", f"{split}_k.bin"}
    actual_files = {path.name for path in data.iterdir() if path.is_file()}
    if actual_files != expected_files or any(path.is_dir() for path in data.iterdir()):
        raise ValueError("eval data must contain exactly five flat eval-only files")
    meta = json.loads((data / "meta.json").read_text())
    train_meta = json.loads(train_meta_path.read_text())
    vocab = fmt.load_vocab_json(data / "vocab.json")
    fmt.validate_metadata(meta, vocab, fmt.K_MAX)
    vocab_sha = sha(data / "vocab.json")
    roles = fmt.build_option_roles(vocab, fmt.K_MAX)
    role_sha = roles["role_image_sha256"]
    computed_identity = hashlib.sha256(
        ("m5-checkpoint-identity-v1\n" + role_sha + "\n" + vocab_sha).encode()
    ).hexdigest()
    if meta.get("option_roles") != roles:
        raise ValueError("eval vocab role table mismatch")
    for field, actual in (("vocab_sha256", vocab_sha), ("role_image_sha256", role_sha),
                          ("checkpoint_identity_sha256", computed_identity)):
        if field in meta and meta[field] != actual:
            raise ValueError(f"eval metadata identity mismatch: {field}")
        if train_meta.get(field) != actual:
            raise ValueError(f"eval/train identity mismatch: {field}")
    if meta.get("num_examples") != len(items):
        raise ValueError("eval meta/item cardinality mismatch")
    import numpy as np
    ks = np.fromfile(data / f"{split}_k.bin", dtype="<i4")
    lens = np.fromfile(data / f"{split}_len.bin", dtype="<i4")
    tokens = np.fromfile(data / f"{split}_tokens.bin", dtype="<u2")
    if not (len(ks) == len(lens) == len(items)) or len(tokens) != len(items) * meta["max_seq_len"]:
        raise ValueError("eval binary cardinality mismatch")
    tokens = tokens.reshape(len(items), meta["max_seq_len"])
    for index, item in enumerate(items):
        k = len(fmt.options(item["question"]))
        length = int(lens[index])
        if int(ks[index]) != k or not 1 <= length <= meta["max_seq_len"]:
            raise ValueError(f"eval item/binary mismatch at row {index}")
        if int(tokens[index, length - 1]) != fmt.DECIDE_ID:
            raise ValueError(f"eval row {index} lacks final DECIDE")
    checkpoint = worktree / "checkpoint.bin"
    header = checkpoint.read_bytes()[:92]
    if len(header) != 92 or header[:8] != b"M5CKPT1\x00":
        raise ValueError("invalid checkpoint header")
    fingerprint_size = struct.unpack_from("<I", header, 8)[0]
    identity = header[12:76].decode("ascii") if fingerprint_size == 64 else ""
    if identity != train_meta["checkpoint_identity_sha256"]:
        raise ValueError("checkpoint/data identity mismatch")
    num_params = struct.unpack_from("<Q", header, 76)[0]
    return {
        "items": len(items), "split": split, "max_seq_len": meta["max_seq_len"],
        "vocab_sha256": vocab_sha, "role_image_sha256": role_sha,
        "checkpoint_identity_sha256": identity, "num_params": num_params,
        "data_mode": oct(data.stat().st_mode & 0o777),
    }


def run_json(command: list[str]) -> dict:
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def collect(args) -> dict:
    worktree = args.worktree.resolve()
    head = subprocess.run(["git", "-C", str(worktree), "rev-parse", "HEAD"],
                          check=True, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(worktree), "status", "--porcelain"],
                           check=True, capture_output=True, text=True).stdout.strip()
    if dirty:
        raise ValueError("eval worktree is dirty")
    done_path = POOL / "done" / f"{args.job}.json"
    done = json.loads(done_path.read_text())
    if done.get("local_exit") != 0 or done.get("metrics", {}).get("exit_code") != 0:
        raise ValueError("eval job did not exit cleanly")
    if done.get("provider") != "colab" or done.get("gpu") != "T4":
        raise ValueError("eval job was not Colab T4")
    done_commit = done.get("commit", "")
    if (Path(done.get("worktree", "")).resolve() != worktree
            or not done_commit or not head.startswith(done_commit)):
        raise ValueError("eval job worktree/commit mismatch")
    identity = verify_eval_data(worktree, args.items, args.train_meta, args.split)
    extra = shlex.split(done.get("extra") or "")
    for flag in ("--infer", "--eval-only", "--strict-seq-len", "--a1-pool"):
        if flag not in extra:
            raise ValueError(f"missing required eval flag: {flag}")
    def option(flag: str) -> str | None:
        return extra[extra.index(flag) + 1] if flag in extra else None
    expected_options = {
        "--split": args.split, "--seq-len": str(identity["max_seq_len"]),
        "--num-examples": "0", "--checkpoint": "checkpoint.bin",
    }
    for flag, expected in expected_options.items():
        if option(flag) != expected:
            raise ValueError(f"eval option mismatch: {flag}")
    require_fallback = getattr(args, "require_role_fallback", False)
    if ("--role-row-fallback" in extra) != require_fallback:
        raise ValueError("role-row-fallback flag does not match phase scope")
    log_path = Path(done["log"])
    log = log_path.read_text(errors="replace")
    for marker in ("eval_only_mode: predictions_only", "infer_metrics: predictions_only (no target/outcome files)",
                   "loaded checkpoint: checkpoint.bin", "REMOTE_EXIT_CODE=0"):
        if marker not in log and not (marker == "REMOTE_EXIT_CODE=0" and "REMOTE EXIT: 0" in log):
            raise ValueError(f"missing eval log marker: {marker}")
    if "infer_nll:" in log or "infer_acc:" in log:
        raise ValueError("labeled metrics found in eval-only log")
    if f"running eval_probs on {identity['items']} examples" not in log:
        raise ValueError("eval log cardinality mismatch")
    params = {int(value) for value in re.findall(r"\bparams=(\d+)\b", log)}
    if params != {identity["num_params"]}:
        raise ValueError("checkpoint/log parameter-count mismatch")
    pool_diagnostics = []
    if require_fallback:
        if f"role_row_fallback: on split={args.split}" not in log:
            raise ValueError("role fallback was not active on the isolated split")
        pool_diagnostics = re.findall(r"model diagnostic: eval_pool_ok=(\d+)/(\d+)", log)
        if not pool_diagnostics or any(int(ok) != int(total) for ok, total in pool_diagnostics):
            raise ValueError("missing or incomplete role-row pool diagnostic")
    if sha(args.source) != OFFICIAL_SOURCE_SHA256 or sha(args.score) != OFFICIAL_SCORER_SHA256:
        raise ValueError("official OD source or unmodified score.py identity mismatch")

    phase = args.private / f"{args.arm}-{args.job}"
    phase.mkdir(parents=True, mode=0o700, exist_ok=False)
    position_path = phase / "position_probs.jsonl"
    prediction_path = phase / "predictions.jsonl"
    subprocess.run([sys.executable, str(worktree / "evals/od-adapter/parse_infer.py"),
                    "--infer-output", str(log_path), "--items", str(args.items),
                    "--out", str(position_path)], check=True, capture_output=True, text=True)
    subprocess.run([sys.executable, str(worktree / "evals/od-adapter/adapter.py"),
                    "--items", str(args.items), "--probs", str(position_path),
                    "--out", str(prediction_path)], check=True, capture_output=True, text=True)
    items = common.load_jsonl(args.items)
    positions = common.load_jsonl(position_path)
    predictions = common.load_jsonl(prediction_path)
    item_ids = [item["id"] for item in items]
    if [row.get("id") for row in positions] != item_ids or [row.get("id") for row in predictions] != item_ids:
        raise ValueError("prediction ID/order mismatch")
    full_score = run_json([sys.executable, str(args.score), str(prediction_path),
                           "--data", str(args.source), "--json"])
    subset_score = run_json([sys.executable, str(args.score), str(prediction_path),
                             "--data", str(args.items), "--json"])
    if full_score.get("items") != 2352 or full_score.get("predicted") != len(items):
        raise ValueError("full-file score cardinality mismatch")
    if subset_score.get("items") != len(items) or subset_score.get("predicted") != len(items):
        raise ValueError("subset score cardinality mismatch")
    if sha(args.source) != OFFICIAL_SOURCE_SHA256 or sha(args.score) != OFFICIAL_SCORER_SHA256:
        raise ValueError("OD source or score.py changed during evaluation")
    report = {
        "schema": "scale03-plain-od-eval-v1", "status": "PASS", "aggregate_only": True,
        "raw_rows_ids_or_predictions_in_report": False,
        "arm": args.arm, "job": args.job, "commit": head, "split": args.split,
        "pool_diagnostics": pool_diagnostics,
        "provider": done["provider"], "gpu": done["gpu"], "worker": done.get("worker"),
        "coverage": {"items": 2352, "predicted": len(items), "missing": 2352 - len(items)},
        "full_file_primary": full_score, "items_score": subset_score,
        "identity": identity, "checkpoint_sha256": sha(worktree / "checkpoint.bin"),
        "scorer_sha256": OFFICIAL_SCORER_SHA256, "source_sha256": OFFICIAL_SOURCE_SHA256,
        "raw_artifacts_private": str(phase),
    }
    atomic_json(args.aggregate_out, report)
    secure_tree(args.private)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    items = sub.add_parser("items")
    items.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    items.add_argument("--probs", type=Path, default=DEFAULT_PROBS)
    items.add_argument("--out", type=Path, required=True)
    collect_parser = sub.add_parser("collect")
    collect_parser.add_argument("--job", required=True)
    collect_parser.add_argument("--arm", required=True)
    collect_parser.add_argument("--worktree", type=Path, required=True)
    collect_parser.add_argument("--items", type=Path, required=True)
    collect_parser.add_argument("--train-meta", type=Path, required=True)
    collect_parser.add_argument("--private", type=Path, required=True)
    collect_parser.add_argument("--aggregate-out", type=Path, required=True)
    collect_parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    collect_parser.add_argument("--score", type=Path, default=DEFAULT_SCORE)
    collect_parser.add_argument("--split", default="odreal")
    collect_parser.add_argument("--require-role-fallback", action="store_true")
    args = parser.parse_args(argv)
    os.umask(0o077)
    try:
        if args.command == "items":
            result = reconstruct_items(args.source, args.probs, args.out)
        else:
            report = collect(args)
            result = {"status": report["status"], "job": report["job"],
                      "coverage": report["coverage"], "capability": report["full_file_primary"].get("capability"),
                      "intelligence": report["full_file_primary"].get("intelligence"),
                      "calibration": report["full_file_primary"].get("calibration")}
    except Exception as exc:
        print(f"EVAL_FAILED {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
