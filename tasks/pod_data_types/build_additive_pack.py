#!/usr/bin/env python3
"""Additive pack builder for pod-data-types wave v1.

Starts from the accepted source pack, appends only verified new deterministic
exact-posterior train rows, and preserves every existing binary exactly:
  - val/test binaries and vocab.json: byte-identical copies
  - train binaries: source bytes as an exact prefix + new row bytes appended
  - meta.json: counts updated; vocab/role/checkpoint identities unchanged

Screens (fail closed, aggregate-only reports):
  - deterministic dedup: exact full token-sequence duplicates within the new
    rows and against every existing source row (train+val+test) are rejected
  - the existing eval-only OD disjointness screen (tasks/stage2_scale03
    common.ODIndex) over the pinned common items: positive control must fire
    every channel; any channel match or alpha < INSUFFICIENT_ALPHA on any new
    row's A1 base fields stops the build before any output is written

No approval records, authority pins, or frozen-root wrappers are used. The
source pack is never modified. Output dirs are 0700, files 0600, no symlinks,
O_EXCL creation.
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
for _p in (str(REPO_ROOT), str(REPO_ROOT / "evals" / "od-adapter"),
           str(REPO_ROOT / "tasks" / "stage2_scale03"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import format as fmt    # noqa: E402
import common           # noqa: E402  (stage2_scale03: OD screen primitives)
import exact_posterior_gen as gen  # noqa: E402

PINNED_VOCAB_SHA256 = "7622e1e37e30d1866d3b4536a9e6c6d796791856522789dac5a9407e5799bdac"
PINNED_ROLE_IMAGE_SHA256 = "05480afe1612f4204386d5dae0e01135c4e5668c51a2c078413bc782725ec10a"
SPLITS = ("train", "val", "test")
BIN_SUFFIXES = ("tokens", "len", "k", "target", "outcome")
PACK_JSON = ("format_report.json", "meta.json", "split_map.jsonl", "vocab.json")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def write_bytes_excl(path: Path, payload: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(payload)
    os.chmod(path, 0o600)


def read_split_tokens(pack: Path, split: str, max_seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    lens = np.fromfile(pack / f"{split}_len.bin", dtype="<i4")
    tokens = np.fromfile(pack / f"{split}_tokens.bin", dtype="<u2")
    n = len(lens)
    if tokens.size != n * max_seq_len:
        raise ValueError(f"{split}: token file size mismatch")
    return tokens.reshape(n, max_seq_len), lens


def existing_token_sequences(pack: Path, max_seq_len: int) -> set[tuple[int, ...]]:
    """Full valid-token sequences of every existing row (all splits)."""
    seqs: set[tuple[int, ...]] = set()
    for split in SPLITS:
        tokens, lens = read_split_tokens(pack, split, max_seq_len)
        for row, length in zip(tokens, lens):
            seqs.add(tuple(int(t) for t in row[: int(length)]))
    return seqs


def verify_source_pack(source: Path) -> dict:
    """Verify every source file against the source pack's own manifest."""
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("source manifest has no files map")
    report = {"manifest_sha256": sha256_bytes(manifest_path.read_bytes()),
              "files": {}, "status": "PASS"}
    for name, record in sorted(files.items()):
        path = source / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"source file missing or symlink: {name}")
        payload = path.read_bytes()
        if len(payload) != record["bytes"]:
            raise ValueError(f"source file bytes mismatch: {name}")
        if sha256_bytes(payload) != record["sha256"]:
            raise ValueError(f"source file sha mismatch: {name}")
        report["files"][name] = {"bytes": len(payload),
                                 "sha256": record["sha256"]}
    vocab_payload = (source / "vocab.json").read_bytes()
    if sha256_bytes(vocab_payload) != PINNED_VOCAB_SHA256:
        raise ValueError("source vocab sha does not match the pinned vocab")
    meta = json.loads((source / "meta.json").read_bytes())
    if meta.get("vocab_sha256") != PINNED_VOCAB_SHA256:
        raise ValueError("source meta vocab_sha256 mismatch")
    if meta.get("role_image_sha256") != PINNED_ROLE_IMAGE_SHA256:
        raise ValueError("source meta role_image_sha256 mismatch")
    vocab = fmt.load_vocab_json(source / "vocab.json")
    roles = fmt.build_option_roles(vocab, fmt.K_MAX)
    if roles["role_image_sha256"] != PINNED_ROLE_IMAGE_SHA256:
        raise ValueError("recomputed role image does not match the pinned role image")
    if meta.get("option_roles") != roles:
        raise ValueError("source meta option_roles differ from recomputed roles")
    expected_ckpt_id = hashlib.sha256(
        ("m5-checkpoint-identity-v1\n" + roles["role_image_sha256"] + "\n"
         + PINNED_VOCAB_SHA256).encode()).hexdigest()
    if meta.get("checkpoint_identity_sha256") != expected_ckpt_id:
        raise ValueError("source checkpoint_identity_sha256 does not recompute")
    report["vocab_sha256"] = PINNED_VOCAB_SHA256
    report["role_image_sha256"] = PINNED_ROLE_IMAGE_SHA256
    report["checkpoint_identity_sha256"] = expected_ckpt_id
    report["meta"] = meta
    return report


def od_disjointness_screen(items: list[dict], od_items_path: Path) -> dict:
    """Existing eval-only OD screen (common.ODIndex) over A1 base fields.

    Aggregate-only: the report contains counts and channel names, never OD
    text, IDs, tokens, or shingles. Any match or insufficient alpha stops.
    """
    od_rows = common.load_jsonl(od_items_path)
    index = common.ODIndex(od_rows)
    if not index.positive_control(od_rows):
        raise RuntimeError("OD index positive control did not fire every channel")
    channels: Counter = Counter()
    matched = 0
    insufficient = 0
    for item in items:
        fields = [fmt.state_text(item["state"]),
                  str(item["question"]["instructions"])]
        fields.extend(opt["description"] for opt in fmt.options(item["question"]))
        matches, alpha = index.match(fields)
        if matches:
            matched += 1
            channels.update(matches)
        if alpha < common.INSUFFICIENT_ALPHA:
            insufficient += 1
    report = {
        "screen": "common.ODIndex (tasks/stage2_scale03, eval-only)",
        "od_reference": str(od_items_path),
        "od_reference_sha256": sha256_bytes(od_items_path.read_bytes()),
        "od_rows": len(od_rows),
        "positive_control": True,
        "rows_screened": len(items),
        "matched_rows": matched,
        "insufficient_alpha_rows": insufficient,
        "channels": dict(channels),
        "index_aggregate": index.aggregate(),
        "aggregate_only": True,
        "status": "PASS" if not (matched or insufficient) else "BLOCKED",
    }
    if matched or insufficient:
        raise RuntimeError(f"OD disjointness screen blocked the build: {report}")
    return report


def dedup_screen(items: list[dict], vocab: dict[str, int], max_seq_len: int,
                 existing: set[tuple[int, ...]]) -> dict:
    """Deterministic exact-duplicate screen on full A1 token sequences."""
    seen = set(existing)
    duplicates = 0
    for item in items:
        ids, valid_len = fmt.format_a1_tokens(item, vocab, max_seq_len)
        key = tuple(int(t) for t in ids[:valid_len])
        if key in seen:
            duplicates += 1
        seen.add(key)
    report = {
        "screen": "exact full A1 token-sequence dedup (deterministic)",
        "existing_rows_indexed": len(existing),
        "rows_screened": len(items),
        "duplicate_rows": duplicates,
        "aggregate_only": True,
        "status": "PASS" if duplicates == 0 else "BLOCKED",
    }
    if duplicates:
        raise RuntimeError(f"dedup screen blocked the build: {report}")
    return report


def verify_split_bins(directory: Path, split: str, vocab_size: int,
                      max_seq_len: int, expect_rows: int | None = None,
                      unk_allowed: bool = True) -> dict:
    """Mirror of the accepted pack verification over one split's binaries."""
    len_path = directory / f"{split}_len.bin"
    n = len_path.stat().st_size // 4
    if expect_rows is not None and n != expect_rows:
        raise ValueError(f"{split}: row count {n} != expected {expect_rows}")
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
    if not unk_allowed and unk:
        raise ValueError(f"{split}: {unk} OOV occurrences in verified-new rows")
    return {
        "rows": n, "min_len": int(lens.min()), "max_len": int(lens.max()),
        "k_values": sorted(int(x) for x in set(ks.tolist())),
        "unk_occurrences": unk, "target_max_sum_error": max_sum_error,
    }


def build_pack(source: Path, out_pack: Path, evidence: Path, od_items: Path,
               n_rows: int, seed: int, max_seq_len: int = 1024) -> dict:
    os.umask(0o077)
    source_report = verify_source_pack(source)
    meta = source_report["meta"]
    vocab = fmt.load_vocab_json(source / "vocab.json")
    vocab_size = len(vocab)

    old_counts = {s: int(meta[f"num_{s}"]) for s in SPLITS}
    old_total = int(meta["num_examples"])
    if old_counts["train"] + old_counts["val"] + old_counts["test"] != old_total:
        raise ValueError("source meta split counts are inconsistent")

    # generate + screen before writing anything
    generated = gen.generate_rows(n_rows, seed, vocab)
    items = generated["items"]
    if len(items) != n_rows:
        raise RuntimeError("generator returned fewer rows than requested")
    existing = existing_token_sequences(source, max_seq_len)
    if len(existing) != old_total:
        raise ValueError("existing token-sequence index size != source row count")
    dedup_report = dedup_screen(items, vocab, max_seq_len, existing)
    od_report = od_disjointness_screen(items, od_items)

    # build the new-row binaries through the accepted format layer (all guards)
    staging = evidence / ".staging-new-rows"
    if staging.exists():
        raise FileExistsError(f"staging exists: {staging}")
    staging.mkdir(parents=True, mode=0o700)
    os.chmod(staging, 0o700)
    split_meta = fmt.build_split(
        items, vocab, max_seq_len, "new", staging,
        targets=generated["targets"], outcomes=generated["outcomes"],
        validate_k_bounds=True, p1_truncation=False, validate_verbatim=True,
        emit_format_report=True, k_max=fmt.K_MAX)
    new_format_report = split_meta.pop("format_report")
    new_verify = verify_split_bins(staging, "new", vocab_size, max_seq_len,
                                   expect_rows=n_rows, unk_allowed=False)

    # assemble the output pack
    if out_pack.exists():
        raise FileExistsError(f"output pack exists: {out_pack}")
    out_pack.mkdir(parents=True, mode=0o700)
    os.chmod(out_pack, 0o700)
    file_records: dict[str, dict] = {}

    def emit(name: str, payload: bytes) -> None:
        write_bytes_excl(out_pack / name, payload)
        file_records[name] = {"bytes": len(payload),
                              "sha256": sha256_bytes(payload), "mode": "0o600"}

    # byte-identical preservation: val/test binaries + vocab.json
    for split in ("val", "test"):
        for suffix in BIN_SUFFIXES:
            name = f"{split}_{suffix}.bin"
            payload = (source / name).read_bytes()
            if sha256_bytes(payload) != source_report["files"][name]["sha256"]:
                raise ValueError(f"source changed during build: {name}")
            emit(name, payload)
    emit("vocab.json", (source / "vocab.json").read_bytes())

    # train binaries: exact source prefix + appended new rows
    prefix_report = {}
    for suffix in BIN_SUFFIXES:
        name = f"train_{suffix}.bin"
        src = (source / name).read_bytes()
        new = (staging / f"new_{suffix}.bin").read_bytes()
        combined = src + new
        if combined[: len(src)] != src:
            raise ValueError(f"prefix preservation failed: {name}")
        emit(name, combined)
        prefix_report[name] = {
            "source_bytes": len(src), "appended_bytes": len(new),
            "total_bytes": len(combined),
            "source_sha256": sha256_bytes(src),
            "prefix_identical": True,
        }

    # updated meta.json (identities unchanged, counts updated)
    new_meta = dict(meta)
    new_meta["num_train"] = old_counts["train"] + n_rows
    new_meta["num_examples"] = old_total + n_rows
    all_lens = []
    for split in SPLITS:
        lens = np.fromfile(out_pack / f"{split}_len.bin", dtype="<i4")
        all_lens.append(lens)
    all_lens = np.concatenate(all_lens)
    new_meta["max_observed_len"] = int(all_lens.max())
    new_meta["min_observed_len"] = int(all_lens.min())
    k_values = set()
    for split in SPLITS:
        ks = np.fromfile(out_pack / f"{split}_k.bin", dtype="<i4")
        k_values.update(int(x) for x in ks.tolist())
    new_meta["k_values"] = sorted(k_values)
    new_meta["dataset"] = {
        "name": f"{meta['dataset']['name']}+{gen.COMPONENT}",
        "od_strictly_eval_only": True,
        "owned_synthetic_only": True,
        "source_rows": {
            meta["dataset"]["name"]: old_total,
            gen.COMPONENT: n_rows,
        },
    }
    fmt.validate_metadata(new_meta, vocab, fmt.K_MAX)
    emit("meta.json", (json.dumps(new_meta, indent=2, sort_keys=True) + "\n").encode())

    # split_map.jsonl: source lines + new train row entries
    split_map_src = (source / "split_map.jsonl").read_bytes()
    gen_code_sha = gen.generator_identity()["code_sha256"]
    new_lines = []
    for i, item in enumerate(items):
        row_sha = sha256_bytes(json.dumps(item, sort_keys=True,
                                          separators=(",", ":")).encode())
        new_lines.append(json.dumps({
            "component": gen.COMPONENT,
            "component_row_index": i,
            "row_id": item["id"],
            "row_index": old_counts["train"] + i,
            "row_sha256": row_sha,
            "source_row": f"{gen_code_sha}:{i}",
            "split": "train",
        }, sort_keys=True))
    emit("split_map.jsonl", split_map_src + ("\n".join(new_lines) + "\n").encode())

    # full verification of the assembled pack
    assembled_verify = {
        "train": verify_split_bins(out_pack, "train", vocab_size, max_seq_len,
                                   expect_rows=old_counts["train"] + n_rows),
        "val": verify_split_bins(out_pack, "val", vocab_size, max_seq_len,
                                 expect_rows=old_counts["val"]),
        "test": verify_split_bins(out_pack, "test", vocab_size, max_seq_len,
                                  expect_rows=old_counts["test"]),
    }
    for split in ("val", "test"):
        for suffix in BIN_SUFFIXES:
            name = f"{split}_{suffix}.bin"
            if file_records[name]["sha256"] != source_report["files"][name]["sha256"]:
                raise ValueError(f"assembled {name} differs from source")
    if file_records["vocab.json"]["sha256"] != PINNED_VOCAB_SHA256:
        raise ValueError("assembled vocab.json differs from the pinned vocab")
    # new train rows region: zero OOV
    train_tokens, train_lens = read_split_tokens(out_pack, "train", max_seq_len)
    new_region_unk = 0
    for row, length in zip(train_tokens[old_counts["train"]:],
                           train_lens[old_counts["train"]:]):
        new_region_unk += int(np.count_nonzero(row[: int(length)] == fmt.UNK_ID))
    if new_region_unk:
        raise ValueError(f"new train rows contain {new_region_unk} OOV occurrences")

    build_report = {
        "schema": "pod-data-types-additive-pack-build-v1",
        "status": "PASS",
        "aggregate_only": True,
        "source_pack": str(source),
        "source_manifest_sha256": source_report["manifest_sha256"],
        "generator": gen.generator_identity(),
        "generator_stats": generated["stats"],
        "screening": {"dedup": dedup_report, "od_disjointness": od_report},
        "new_rows_format_report": new_format_report,
        "new_rows_verification": new_verify,
        "prefix_preservation": prefix_report,
        "assembled_verification": assembled_verify,
        "new_train_region_unk_occurrences": new_region_unk,
        "split_rows": {
            "train": old_counts["train"] + n_rows,
            "val": old_counts["val"],
            "test": old_counts["test"],
        },
        "identities": {
            "vocab_sha256": PINNED_VOCAB_SHA256,
            "role_image_sha256": PINNED_ROLE_IMAGE_SHA256,
            "checkpoint_identity_sha256": source_report["checkpoint_identity_sha256"],
        },
        "max_seq_len": max_seq_len,
        "k_max": fmt.K_MAX,
    }
    emit("format_report.json", (json.dumps(build_report, indent=2, sort_keys=True) + "\n").encode())

    screening_payload = (json.dumps({
        "dedup": dedup_report, "od_disjointness": od_report,
        "aggregate_only": True,
    }, indent=2, sort_keys=True) + "\n").encode()
    screening_sha = sha256_bytes(screening_payload)

    manifest = {
        "schema": "pod-data-types-wave-v1-pack-manifest",
        "status": "PASS",
        "aggregate_only": True,
        "component": gen.COMPONENT,
        "source_pack": str(source),
        "source_manifest_sha256": source_report["manifest_sha256"],
        "generator": gen.generator_identity(),
        "screening": {
            "dedup": "PASS",
            "od_disjointness": "PASS",
            "screening_report_sha256": screening_sha,
        },
        "split_rows": build_report["split_rows"],
        "files": file_records,
        "identities": build_report["identities"],
        "prefix_preservation": "all train binaries keep the source bytes as an "
                               "exact prefix; val/test/vocab byte-identical",
        "owned_synthetic_only": True,
        "od_strictly_eval_only": True,
    }
    emit("manifest.json", (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode())

    # evidence root: aggregate reports (dirs 0700, files 0600, no symlinks)
    evidence.mkdir(parents=True, exist_ok=True)
    os.chmod(evidence, 0o700)
    write_bytes_excl(evidence / "aggregate-manifest.json",
                     (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode())
    write_bytes_excl(evidence / "build-report.json",
                     (json.dumps(build_report, indent=2, sort_keys=True) + "\n").encode())
    write_bytes_excl(evidence / "screening-report.json", screening_payload)
    write_bytes_excl(evidence / "generator-identity.json",
                     (json.dumps(gen.generator_identity(), indent=2, sort_keys=True) + "\n").encode())

    # staging cleanup (new-row binaries are preserved inside the pack)
    for path in sorted(staging.iterdir()):
        os.chmod(path, 0o600)
        path.unlink()
    staging.rmdir()

    return {
        "status": "PASS",
        "out_pack": str(out_pack),
        "evidence": str(evidence),
        "split_rows": build_report["split_rows"],
        "generator_stats": generated["stats"],
        "new_rows_verification": new_verify,
        "assembled_verification": assembled_verify,
        "manifest_sha256": file_records["manifest.json"]["sha256"],
        "meta_sha256": file_records["meta.json"]["sha256"],
        "identities": build_report["identities"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-pack", type=Path, required=True)
    parser.add_argument("--out-pack", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--od-items", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=gen.N_ROWS)
    parser.add_argument("--seed", type=int, default=gen.SEED)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    args = parser.parse_args(argv)
    try:
        summary = build_pack(args.source_pack, args.out_pack, args.evidence,
                             args.od_items, args.rows, args.seed,
                             args.max_seq_len)
    except Exception as exc:
        print(f"BUILD_FAILED {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
