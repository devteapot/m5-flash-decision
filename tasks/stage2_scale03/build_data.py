#!/usr/bin/env python3
"""Build strict A1 train/val/test binaries from owned synthetic JSONL rows.

The default vocabulary and role metadata come from the existing scale01 pack,
not from OD. No manifest or approval artifact is produced. Output is staged
privately and atomically renamed only after every row and binary check passes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO_ROOT / "evals" / "od-adapter"))
import common  # noqa: E402
import format as fmt  # noqa: E402

DEFAULT_PACK = Path("/mnt/ssd/m5-datasets/scale01-treatment-build-20261223/pack")
SCALE01_DOMAINS = {"planning", "purchase", "schedule", "social", "travel", "home"}
SPLITS = ("train", "val", "test")


def write_bytes(path: Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)


def secure_tree(root: Path) -> None:
    for dirpath, _, filenames in os.walk(root):
        os.chmod(dirpath, 0o700)
        for name in filenames:
            path = Path(dirpath) / name
            if not path.is_symlink():
                os.chmod(path, 0o600)


def scale01_errors(row: dict) -> list[str]:
    errors = []
    required = {"domain", "question_stem", "options", "soft_labels", "difficulty", "provenance"}
    if not isinstance(row, dict) or set(row) != required:
        return ["field_set_mismatch"]
    if row.get("domain") not in SCALE01_DOMAINS:
        errors.append("bad_domain")
    if row.get("difficulty") not in common.DIFFICULTIES:
        errors.append("bad_difficulty")
    stem = row.get("question_stem")
    if not isinstance(stem, str) or common.words(stem) < 12:
        errors.append("bad_question_stem")
    options = row.get("options")
    if (not isinstance(options, list) or len(options) != 4
            or any(not isinstance(x, str) or common.words(x) < 4 for x in options)
            or len({common.norm_no_punct(x) for x in options}) != 4):
        errors.append("bad_options")
        options = []
    labels = row.get("soft_labels")
    try:
        if not isinstance(labels, list) or len(labels) != len(options):
            errors.append("bad_soft_labels")
        elif abs(sum(labels) - 1.0) > 0.01:
            errors.append("soft_labels_sum")
        else:
            common.normalize_labels(labels)
    except (TypeError, ValueError):
        errors.append("soft_labels_invalid")
    if not isinstance(row.get("provenance"), dict):
        errors.append("bad_provenance")
    return errors


def convert_row(row: dict, index: int) -> dict:
    if "row_id" in row:
        errors = common.validate_row(row, None, final=True)
        source = "scale03"
        state = {
            "domain": row.get("domain"), "difficulty": row.get("difficulty"),
            "reasoning_type": row.get("reasoning_type"), "structure": row.get("structure"),
        }
        row_id = row.get("row_id")
    else:
        errors = scale01_errors(row)
        source = "scale01"
        state = {"domain": row.get("domain"), "difficulty": row.get("difficulty")}
        row_id = (row.get("provenance") or {}).get("private_row_identity") or f"scale01-{index:06d}"
    if errors:
        raise ValueError(f"row {index} ({row_id}) invalid: {','.join(errors)}")
    labels = common.normalize_labels(row["soft_labels"])
    outcome = max(range(len(labels)), key=lambda j: (labels[j], -j))
    criteria = {str(j + 1): option for j, option in enumerate(row["options"])}
    item = {
        "id": str(row_id),
        "state": state,
        "question": {
            "type": "choice", "instructions": row["question_stem"], "criteria": criteria,
        },
        "labels": list(criteria),
        "expected": str(outcome + 1),
        "tier": row["difficulty"],
    }
    return {"item": item, "target": labels, "outcome": outcome,
            "source": source, "raw": row}


def dedup_entries(entries: list[dict], enabled: bool = True) -> tuple[list[dict], dict]:
    if not enabled:
        return entries, {"enabled": False, "input_rows": len(entries), "dropped": 0, "channels": {}}
    index = common.DedupIndex()
    kept = []
    channels: Counter = Counter()
    for entry in entries:
        matches = index.match(entry["raw"])
        if matches:
            channels.update(matches)
            continue
        index.add(entry["raw"])
        kept.append(entry)
    return kept, {
        "enabled": True, "input_rows": len(entries), "kept_rows": len(kept),
        "dropped": len(entries) - len(kept), "channels": dict(channels),
    }


def assign_splits(entries: list[dict], seed: int, all_train: bool) -> dict[str, list[dict]]:
    if all_train:
        return {"train": list(entries), "val": [], "test": []}
    ordered = sorted(entries, key=lambda entry: (
        common.h128(f"{seed}:{common.norm_no_punct(entry['raw']['question_stem'])}"),
        str(entry["item"]["id"]),
    ))
    splits = {split: [] for split in SPLITS}
    for position, entry in enumerate(ordered):
        split = "train" if position % 10 < 8 else ("val" if position % 10 == 8 else "test")
        splits[split].append(entry)
    return splits


def checkpoint_identity(role_sha: str, vocab_sha: str) -> str:
    return hashlib.sha256(
        ("m5-checkpoint-identity-v1\n" + role_sha + "\n" + vocab_sha).encode()
    ).hexdigest()


def verify_split(directory: Path, split: str, vocab_size: int, max_seq_len: int) -> dict:
    len_path = directory / f"{split}_len.bin"
    n = len_path.stat().st_size // 4
    if not n:
        return {"rows": 0}
    lens = np.fromfile(len_path, dtype="<i4")
    ks = np.fromfile(directory / f"{split}_k.bin", dtype="<i4")
    outcomes = np.fromfile(directory / f"{split}_outcome.bin", dtype="<i4")
    targets = np.fromfile(directory / f"{split}_target.bin", dtype="<f4").reshape(n, fmt.K_MAX)
    tokens = np.fromfile(directory / f"{split}_tokens.bin", dtype="<u2").reshape(n, max_seq_len)
    if not (len(ks) == len(outcomes) == n):
        raise ValueError(f"{split}: binary row count mismatch")
    max_sum_error = 0.0
    unk = 0
    for index in range(n):
        length, k, outcome = int(lens[index]), int(ks[index]), int(outcomes[index])
        if not (1 <= length <= max_seq_len and 1 <= k <= fmt.K_MAX and 0 <= outcome < k):
            raise ValueError(f"{split}: invalid len/K/outcome at row {index}")
        row = tokens[index]
        if int(row[length - 1]) != fmt.DECIDE_ID or np.any(row[length:] != fmt.PAD_ID):
            raise ValueError(f"{split}: invalid DECIDE/PAD layout at row {index}")
        if np.any(row[:length] >= vocab_size):
            raise ValueError(f"{split}: token outside vocabulary at row {index}")
        target = targets[index]
        max_sum_error = max(max_sum_error, abs(float(sum(target[:k])) - 1.0))
        if max_sum_error > 1e-5 or np.any(target[k:] != 0):
            raise ValueError(f"{split}: invalid target at row {index}")
        unk += int(np.count_nonzero(row[:length] == fmt.UNK_ID))
    return {
        "rows": n, "min_len": int(lens.min()), "max_len": int(lens.max()),
        "k_values": sorted(int(x) for x in set(ks.tolist())),
        "unk_occurrences": unk, "target_max_sum_error": max_sum_error,
    }


def build_pack(args) -> dict:
    raw_entries = []
    input_counts = {}
    for path in args.rows:
        rows = common.load_jsonl(path)
        input_counts[str(path)] = len(rows)
        raw_entries.extend(rows)
    entries = [convert_row(row, index) for index, row in enumerate(raw_entries)]
    entries, dedup_report = dedup_entries(entries, enabled=not args.no_dedup)
    if not entries:
        raise ValueError("no valid rows remain")
    splits = assign_splits(entries, args.seed, args.all_train)
    if not args.all_train and (not splits["train"] or not splits["val"] or not splits["test"]):
        raise ValueError("at least 10 deduped rows are required for nonempty train/val/test splits")

    vocab_bytes = args.vocab.read_bytes()
    vocab = fmt.load_vocab_json(args.vocab)
    vocab_sha = hashlib.sha256(vocab_bytes).hexdigest()
    roles = fmt.build_option_roles(vocab, fmt.K_MAX)
    role_sha = roles["role_image_sha256"]
    base_meta = json.loads(args.base_meta.read_text())
    if base_meta.get("vocab_sha256") != vocab_sha or base_meta.get("role_image_sha256") != role_sha:
        raise ValueError("supplied vocab does not match base metadata identity")
    if base_meta.get("option_roles") != roles:
        raise ValueError("supplied vocab role table differs from base metadata")

    out = args.out
    staging = out.with_name(f".{out.name}.tmp-{os.getpid()}")
    if out.exists() or staging.exists():
        raise FileExistsError(f"output or staging exists: {out} / {staging}")
    staging.mkdir(mode=0o700)
    os.chmod(staging, 0o700)
    split_metas = {}
    format_reports = {}
    try:
        for split in SPLITS:
            members = splits[split]
            meta = fmt.build_split(
                [entry["item"] for entry in members], vocab, args.max_seq_len, split, staging,
                targets=[entry["target"] for entry in members],
                outcomes=[entry["outcome"] for entry in members],
                validate_k_bounds=True, p1_truncation=False,
                validate_verbatim=True, emit_format_report=True,
            )
            format_reports[split] = meta.pop("format_report")
            split_metas[split] = meta
        nonempty = [meta for meta in split_metas.values() if meta["num_examples"]]
        aggregate = {
            "split": "all",
            "num_examples": sum(meta["num_examples"] for meta in split_metas.values()),
            "max_seq_len": args.max_seq_len,
            "max_observed_len": max(meta["max_observed_len"] for meta in nonempty),
            "min_observed_len": min(meta["min_observed_len"] for meta in nonempty),
            "k_values": sorted({k for meta in split_metas.values() for k in meta["k_values"]}),
        }
        meta = fmt.build_metadata(aggregate, vocab, k_max=fmt.K_MAX, roles=roles)
        for split in SPLITS:
            meta[f"num_{split}"] = split_metas[split]["num_examples"]
        meta["vocab_sha256"] = vocab_sha
        meta["role_image_sha256"] = role_sha
        meta["checkpoint_identity_sha256"] = checkpoint_identity(role_sha, vocab_sha)
        meta["tokenizer"] = base_meta.get("tokenizer") or {
            "name": "word-level-baseline-v1", "rule": "word_level_baseline",
            "external_train_only": True, "deterministic": True,
            "vocab_sha256": vocab_sha, "role_image_sha256": role_sha,
        }
        meta["dataset"] = {
            "name": "scale03", "owned_synthetic_only": True,
            "od_strictly_eval_only": True, "source_rows": dict(Counter(e["source"] for e in entries)),
        }
        fmt.validate_metadata(meta, vocab, fmt.K_MAX)
        write_bytes(staging / "meta.json", (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode())
        write_bytes(staging / "vocab.json", vocab_bytes)
        verification = {
            split: verify_split(staging, split, len(vocab), args.max_seq_len)
            for split in SPLITS
        }
        report = {
            "schema": "scale03-plain-binary-build-v1",
            "status": "PASS", "aggregate_only": True,
            "input_counts": input_counts, "dedup": dedup_report,
            "source_rows": dict(Counter(e["source"] for e in entries)),
            "split_rows": {split: len(splits[split]) for split in SPLITS},
            "split_assignments": {
                split: dict(Counter(entry["source"] for entry in splits[split]))
                for split in SPLITS
            },
            "format_reports": format_reports, "verification": verification,
            "vocab_sha256": vocab_sha, "role_image_sha256": role_sha,
            "checkpoint_identity_sha256": meta["checkpoint_identity_sha256"],
            "max_seq_len": args.max_seq_len, "seed": args.seed,
            "all_train": args.all_train,
        }
        write_bytes(staging / "format_report.json",
                    (json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
        secure_tree(staging)
        os.rename(staging, out)
        return report
    except Exception as exc:
        raise RuntimeError(f"build failed; private staging preserved at {staging}: {exc}") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, default=DEFAULT_PACK / "vocab.json")
    parser.add_argument("--base-meta", type=Path, default=DEFAULT_PACK / "meta.json")
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--all-train", action="store_true", help="regression mode; empty val/test")
    parser.add_argument("--no-dedup", action="store_true", help="byte-regression mode only")
    args = parser.parse_args(argv)
    os.umask(0o077)
    try:
        report = build_pack(args)
    except Exception as exc:
        print(f"BUILD_FAILED {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({
        "status": report["status"], "out": str(args.out),
        "split_rows": report["split_rows"], "source_rows": report["source_rows"],
        "dedup": report["dedup"], "verification": report["verification"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
