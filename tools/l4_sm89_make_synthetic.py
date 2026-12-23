#!/usr/bin/env python3
"""Build a tiny eval-only T2304 allocation/timing pack on CPU.

The pack copies only the pinned vocab and role metadata from a reference pack.
Its token rows are deterministic synthetic allocation stress, not source rows
and not quality evidence. The output directory must be new or empty and must be
git-ignored. No target or outcome files are written, so the inference runner
must use --eval-only.
"""
from __future__ import annotations

import argparse
import array
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass


@dataclass(frozen=True)
class ProbeSpec:
    t: int = 2304
    vocab_size: int = 16374
    k_max: int = 8
    vocab_sha256: str = "655e7d9c533da5c62dd4f8ecb80b103c750fbfc36322d76786463fbf92ae0d45"
    role_image_sha256: str = "515b681a487fef0fa1f47c606f528b117a8ae39fe5d804593f9d9bb2b1a36216"

    @property
    def checkpoint_identity_sha256(self) -> str:
        return checkpoint_identity(self.role_image_sha256, self.vocab_sha256)


ARM2 = ProbeSpec()
SPLIT_RE = re.compile(r"[A-Za-z0-9_.-]+")
LENGTH_ANCHORS = (36, 663, 2231, 2304)


def checkpoint_identity(role_sha: str, vocab_sha: str) -> str:
    return hashlib.sha256(
        ("m5-checkpoint-identity-v1\n" + role_sha + "\n" + vocab_sha).encode()
    ).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_array(path: Path, typecode: str, values) -> None:
    expected_size = {"H": 2, "i": 4}[typecode]
    if array.array(typecode).itemsize != expected_size:
        raise ValueError(f"platform {typecode} size is not {expected_size} bytes")
    array_value = array.array(typecode, values)
    if sys.byteorder != "little":
        array_value.byteswap()
    path.write_bytes(array_value.tobytes())


def read_reference(reference: Path, spec: ProbeSpec) -> tuple[dict, bytes]:
    meta = json.loads((reference / "meta.json").read_text(encoding="utf-8"))
    vocab_bytes = (reference / "vocab.json").read_bytes()
    vocab_sha = sha256_bytes(vocab_bytes)
    roles = meta.get("option_roles") or {}
    checks = (
        (meta.get("max_seq_len") == spec.t, "reference max_seq_len"),
        (meta.get("vocab_size") == spec.vocab_size, "reference vocab_size"),
        (meta.get("k_max") == spec.k_max, "reference k_max"),
        (vocab_sha == spec.vocab_sha256, "reference vocab SHA-256"),
        (meta.get("vocab_sha256") == spec.vocab_sha256, "meta vocab SHA-256"),
        (roles.get("role_image_sha256") == spec.role_image_sha256,
         "reference role image"),
        (meta.get("role_image_sha256", spec.role_image_sha256) == spec.role_image_sha256,
         "meta role image"),
    )
    for ok, name in checks:
        if not ok:
            raise ValueError(f"{name} does not match the pinned probe spec")
    return meta, vocab_bytes


def synthetic_rows(rows: int, spec: ProbeSpec) -> tuple[list[int], list[int]]:
    if rows < len(LENGTH_ANCHORS):
        raise ValueError(f"rows must be >= {len(LENGTH_ANCHORS)} to cover every length anchor")
    anchors = tuple(min(spec.t, value) for value in LENGTH_ANCHORS)
    if anchors[-1] != spec.t:
        raise ValueError("the final length anchor must equal the probe T")
    lengths = [anchors[i % len(anchors)] for i in range(rows)]
    ks = [2 + (i % max(1, spec.k_max - 1)) for i in range(rows)]
    if any(k < 1 or k > spec.k_max for k in ks):
        raise ValueError("synthetic K is outside the probe contract")
    return lengths, ks


def make_meta(reference_meta: dict, vocab_bytes: bytes, rows: int,
              lengths: list[int], ks: list[int], spec: ProbeSpec) -> dict:
    # Keep only the consumer contract and the vocab-derived role image. Source
    # provenance and source row counts are deliberately not carried over.
    keys = ("vocab_size", "max_seq_len", "k_max", "pad_id", "unk_id",
            "cls_id", "sep_id", "decide_id", "option_roles")
    meta = {key: copy.deepcopy(reference_meta[key]) for key in keys}
    meta.update({
        "num_examples": rows,
        "num_train": 0,
        "num_val": rows,
        "num_test": 0,
        "split": "val",
        "min_observed_len": min(lengths),
        "max_observed_len": max(lengths),
        "k_values": sorted(set(ks)),
        "strict_full_coverage": True,
        "p1_truncation": False,
        "runtime_truncation": False,
        "probe_local_synthetic": True,
        "quality_evidence": False,
        "allocation_stress_only": True,
        "vocab_sha256": sha256_bytes(vocab_bytes),
        "role_image_sha256": spec.role_image_sha256,
        "checkpoint_identity_sha256": spec.checkpoint_identity_sha256,
        "tokenizer": {
            "name": "l4-sm89-synthetic-allocation-v1",
            "rule": "constant_non_special_fill_final_decide",
            "vocab_sha256": spec.vocab_sha256,
        },
    })
    return meta


def synthetic_fill_id(meta: dict, vocab_bytes: bytes) -> int:
    """Choose a deterministic non-special, non-role token ID for stress rows."""
    vocab = json.loads(vocab_bytes.decode("utf-8"))
    roles = meta.get("option_roles") or {}
    excluded = {int(meta.get(key, -1)) for key in
                ("pad_id", "unk_id", "cls_id", "sep_id", "decide_id")}
    for key in ("option_keyword_ids", "colon_ids", "numeric_value_ids"):
        excluded.update(int(value) for value in roles.get(key, []))
    excluded.update(int(value) for value in roles.get("option_number_ids", {}).values())
    for token, token_id in sorted(vocab.items(), key=lambda item: item[1]):
        if int(token_id) not in excluded:
            return int(token_id)
    raise ValueError("vocab has no token available for synthetic fill")


def build_pack(reference: Path, out_dir: Path, rows: int = 16, seed: int = 42,
               split: str = "val", spec: ProbeSpec = ARM2) -> dict:
    if not SPLIT_RE.fullmatch(split):
        raise ValueError("split contains characters outside [A-Za-z0-9_.-]")
    if split != "val":
        raise ValueError("this synthetic pack writer currently emits only split 'val'")
    reference_meta, vocab_bytes = read_reference(reference, spec)
    lengths, ks = synthetic_rows(rows, spec)
    random.Random(seed).shuffle(lengths)
    meta = make_meta(reference_meta, vocab_bytes, rows, lengths, ks, spec)

    out_dir = out_dir.resolve()
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"output directory is not empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    ignored = subprocess.run(
        ["git", "check-ignore", "--", str(out_dir)],
        cwd=str(Path(__file__).resolve().parent.parent),
        capture_output=True, text=True,
    )
    if ignored.returncode != 0:
        raise ValueError(f"output directory must be git-ignored: {out_dir}")

    staging = Path(tempfile.mkdtemp(prefix=".l4-sm89-staging-", dir=out_dir.parent))
    published = False
    try:
        (staging / "vocab.json").write_bytes(vocab_bytes)
        (staging / "meta.json").write_text(
            json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        fill_id = synthetic_fill_id(meta, vocab_bytes)
        decide_id = int(meta["decide_id"])
        pad_id = int(meta["pad_id"])
        all_tokens = []
        for length in lengths:
            row = [fill_id] * length
            row[-1] = decide_id
            row.extend([pad_id] * (spec.t - length))
            all_tokens.extend(row)
        write_array(staging / f"{split}_tokens.bin", "H", all_tokens)
        write_array(staging / f"{split}_len.bin", "i", lengths)
        write_array(staging / f"{split}_k.bin", "i", ks)

        files = {}
        for path in sorted(staging.iterdir()):
            if path.is_file():
                files[path.name] = {"bytes": path.stat().st_size,
                                    "sha256": sha256_file(path)}
        manifest = {
            "schema": "l4-sm89-synthetic-pack-v1",
            "aggregate_only": True,
            "synthetic": True,
            "allocation_stress_only": True,
            "quality_evidence": False,
            "seed": seed,
            "split": split,
            "rows": rows,
            "T": spec.t,
            "V": spec.vocab_size,
            "K": spec.k_max,
            "token_shape": [rows, spec.t],
            "len_min": min(lengths),
            "len_max": max(lengths),
            "over_T": 0,
            "missing_decides": 0,
            "vocab_sha256": spec.vocab_sha256,
            "role_image_sha256": spec.role_image_sha256,
            "checkpoint_identity_sha256": spec.checkpoint_identity_sha256,
            "files": files,
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if out_dir.exists():
            out_dir.rmdir()
        os.rename(staging, out_dir)
        published = True
    finally:
        if not published:
            shutil.rmtree(staging, ignore_errors=True)
    manifest["manifest_sha256"] = sha256_file(out_dir / "manifest.json")
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-data", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    try:
        manifest = build_pack(args.reference_data, args.out_dir,
                              rows=args.rows, seed=args.seed)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
