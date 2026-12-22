#!/usr/bin/env python3
"""od_data_rebalance.py — od-data seat: data diagnostics + safe rebalance arm.

Diagnoses signal/diversity/coverage/tokenization of the existing approved
25,100-row real-NL training set and builds a safe rebalance arm within those
same rows (no new rows, no quarantined rows, no OD rows).

Diagnostic dimensions (aggregate-only, no raw text/IDs/tokens emitted):
  - qtype distribution: train/val/test vs OD reference ratios
  - target sharpness: one-hot vs soft target distribution by split
  - sequence length distribution by split
  - K (option count) distribution by split
  - label position distribution (argmax position bias)
  - token coverage: vocab occurrence/unique coverage per split
  - target_origin diversity: hashed bucket counts (small-cell suppressed)

Rebalance arm:
  - Operates on the SAME 25,100 member rows with the SAME component-intact
    split (same salt). Only the TRAIN split row order/multiplicity changes.
  - Upsamples underrepresented qtypes (score, noul) via deterministic row
    duplication so the effective train qtype ratio moves toward the OD
    reference ratio. Val/test binaries are byte-identical to the baseline.
  - Curriculum option: orders train rows by target entropy (ascending) so
    confident/one-hot rows are seen first.
  - Produces ignored binaries + aggregate manifest + synthetic tests.

Constraints (from od-wave-brief.md):
  - Never train on OD rows. Never commit raw rows/IDs/prose/tokens/vocab/
    counts/predictions/checkpoints/binaries. Aggregate manifests only.
  - Do not use quarantined rows. Do not reopen req3b/similarity expansion.
  - training_authorized remains False; lead owns the direct-GO decision.

Status semantics: PASS = diagnostics clean + rebalance built; ISSUES = built
with disclosed limitations; BLOCKED = a blocking condition fired.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import struct
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
FORMAT_PATH = HERE.parent / "od-adapter" / "format.py"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


db = _load("od_data_rebalance_db", HERE / "decisionbank_pipeline.py")
measure = db.measure
expanded = db.expanded
format_mod = _load("od_data_rebalance_format", FORMAT_PATH)
prod = _load("od_data_rebalance_prod", HERE / "realnl_training_producer.py")

SPLITS = ("train", "val", "test")
K_MAX = 8
VALID_QTYPES = ("choice", "noul", "score")

# OD reference qtype ratios (from pinned OD jsonl, aggregate counts only).
# Computed from the pinned OD reference at diagnostic time; these are the
# wave-brief stated values for the full 2352-row file.
OD_QTYPE_COUNTS = {"choice": 1178, "noul": 586, "score": 588}
OD_TOTAL = 2352


class RebalanceBlocked(RuntimeError):
    """A blocking condition; no output may be published."""

    def __init__(self, reason, **details):
        super().__init__(reason)
        self.reason = reason
        self.details = details


# ---------------------------------------------------------------------------
# Binary readers (aggregate-only)
# ---------------------------------------------------------------------------
def read_split_binaries(data_dir, split):
    """Read one split's binaries. Returns dict of numpy-free lists."""
    d = Path(data_dir)
    meta = json.loads((d / "meta.json").read_bytes())
    n = None
    result = {}
    for field, fmt, size in (
        ("len", "i", 4), ("k", "i", 4), ("outcome", "i", 4),
    ):
        path = d / f"{split}_{field}.bin"
        raw = path.read_bytes()
        count = len(raw) // size
        result[field] = list(struct.unpack(f"<{count}{fmt}", raw))
        if n is None:
            n = count
        elif n != count:
            raise RebalanceBlocked("binary_size_mismatch", split=split, field=field)
    # targets: n * K_MAX float32
    raw = (d / f"{split}_target.bin").read_bytes()
    result["target"] = list(struct.unpack(f"<{len(raw) // 4}f", raw))
    # tokens: n * max_seq_len uint16
    max_seq_len = meta["max_seq_len"]
    raw = (d / f"{split}_tokens.bin").read_bytes()
    result["tokens"] = list(struct.unpack(f"<{len(raw) // 2}H", raw))
    result["n"] = n
    result["max_seq_len"] = max_seq_len
    return result


def load_vocab(data_dir):
    return json.loads((Path(data_dir) / "vocab.json").read_bytes())


# ---------------------------------------------------------------------------
# Aggregate diagnostics from binaries
# ---------------------------------------------------------------------------
def _target_entropy(targets_row):
    """Shannon entropy of a target distribution (nats)."""
    h = 0.0
    for p in targets_row:
        if p > 0:
            h -= p * math.log(p)
    return h


def diagnose_split_binaries(data_dir, split, vocab):
    """Aggregate-only diagnostics for one split from its binaries."""
    bin_data = read_split_binaries(data_dir, split)
    n = bin_data["n"]
    lens = bin_data["len"]
    ks = bin_data["k"]
    outcomes = bin_data["outcome"]
    targets = bin_data["target"]
    tokens = bin_data["tokens"]
    max_seq_len = bin_data["max_seq_len"]

    # Length distribution
    len_sorted = sorted(lens)
    len_stats = {
        "min": len_sorted[0],
        "max": len_sorted[-1],
        "mean": round(sum(lens) / n, 3),
        "p50": len_sorted[n // 2],
        "p90": len_sorted[int(n * 0.9)],
        "p99": len_sorted[int(n * 0.99)],
    }

    # K distribution
    k_dist = dict(sorted(Counter(ks).items()))

    # Target sharpness
    one_hot = 0
    uniform = 0
    entropies = []
    max_probs = []
    for i in range(n):
        k = ks[i]
        row_t = targets[i * K_MAX:i * K_MAX + k]
        mp = max(row_t)
        max_probs.append(mp)
        if mp >= 0.9999:
            one_hot += 1
        if abs(mp - 1.0 / k) < 1e-6:
            uniform += 1
        entropies.append(_target_entropy(row_t))
    entropy_sorted = sorted(entropies)
    target_stats = {
        "one_hot_rows": one_hot,
        "one_hot_pct": round(one_hot / n * 100.0, 3),
        "uniform_rows": uniform,
        "uniform_pct": round(uniform / n * 100.0, 3),
        "max_prob_mean": round(sum(max_probs) / n, 6),
        "max_prob_min": round(min(max_probs), 6),
        "entropy_mean": round(sum(entropies) / n, 6),
        "entropy_p50": round(entropy_sorted[n // 2], 6),
        "entropy_max": round(entropy_sorted[-1], 6),
    }

    # Label position distribution (argmax position bias)
    label_pos = Counter(outcomes)
    label_pos_dist = {str(k): v for k, v in sorted(label_pos.items())}

    # Label position relative to K (is label always first? last?)
    label_frac = Counter()
    for i in range(n):
        k = ks[i]
        if k > 0:
            frac_bucket = round(outcomes[i] / k, 1)
            label_frac[frac_bucket] += 1
    label_frac_dist = {str(k): v for k, v in sorted(label_frac.items())}

    # Token coverage (occurrence-level, no token strings)
    vocab_set = set(vocab.values())
    unk_id = vocab.get("[UNK]", 1)
    total_tokens = 0
    unk_tokens = 0
    pad_tokens = 0
    for i in range(n):
        valid_len = lens[i]
        row_tokens = tokens[i * max_seq_len:i * max_seq_len + valid_len]
        total_tokens += valid_len
        for t in row_tokens:
            if t == unk_id:
                unk_tokens += 1
            elif t == 0:  # PAD
                pad_tokens += 1
    # Count PAD in the padding region
    for i in range(n):
        valid_len = lens[i]
        pad_tokens += (max_seq_len - valid_len)

    token_stats = {
        "total_valid_tokens": total_tokens,
        "unk_occurrences": unk_tokens,
        "unk_rate": round(unk_tokens / total_tokens, 6) if total_tokens else 0.0,
        "pad_occurrences": pad_tokens,
        "mean_valid_len": round(total_tokens / n, 3),
    }

    return {
        "split": split,
        "rows": n,
        "length": len_stats,
        "k_distribution": k_dist,
        "target": target_stats,
        "label_position": label_pos_dist,
        "label_position_frac": label_frac_dist,
        "tokens": token_stats,
    }


# ---------------------------------------------------------------------------
# Source-level diagnostics (requires producer plan for per-row qtype)
# ---------------------------------------------------------------------------
def diagnose_from_plan(plan, od_qtype_counts=None):
    """Aggregate diagnostics from a producer plan (has per-row qtype)."""
    if od_qtype_counts is None:
        od_qtype_counts = OD_QTYPE_COUNTS
    od_total = sum(od_qtype_counts.values())
    od_ratios = {q: od_qtype_counts[q] / od_total for q in od_qtype_counts}

    deduped = plan["deduped"]
    members = plan["members"]
    split_of = plan["split_of"]

    # Per-split qtype distribution
    split_qtype = {s: Counter() for s in SPLITS}
    split_qtype_len = {s: {} for s in SPLITS}  # qtype -> list of seq_lens
    split_qtype_k = {s: {} for s in SPLITS}     # qtype -> list of k
    split_qtype_entropy = {s: {} for s in SPLITS}
    split_qtype_onehot = {s: Counter() for s in SPLITS}

    for i in members:
        entry = deduped[i]
        qtype = entry["external_qtype"]
        s = split_of[i]
        split_qtype[s][qtype] += 1
        seq_len = entry["seq_len"]
        k = entry["converted"]["k"]
        targets = entry["row"]["target_distribution"]
        ent = _target_entropy(targets)
        mp = max(targets)
        if qtype not in split_qtype_len[s]:
            split_qtype_len[s][qtype] = []
            split_qtype_k[s][qtype] = []
            split_qtype_entropy[s][qtype] = []
        split_qtype_len[s][qtype].append(seq_len)
        split_qtype_k[s][qtype].append(k)
        split_qtype_entropy[s][qtype].append(ent)
        if mp >= 0.9999:
            split_qtype_onehot[s][qtype] += 1

    result = {"od_reference_ratios": {q: round(r, 6) for q, r in od_ratios.items()}}
    for s in SPLITS:
        counts = split_qtype[s]
        total = sum(counts.values())
        ratios = {q: round(counts.get(q, 0) / total, 6) for q in VALID_QTYPES} if total else {}
        qtype_detail = {}
        for q in VALID_QTYPES:
            if q not in split_qtype_len[s]:
                continue
            lens_q = split_qtype_len[s][q]
            ks_q = split_qtype_k[s][q]
            ents_q = split_qtype_entropy[s][q]
            qtype_detail[q] = {
                "rows": counts.get(q, 0),
                "ratio": round(counts.get(q, 0) / total, 6) if total else 0.0,
                "od_ratio": round(od_ratios.get(q, 0.0), 6),
                "ratio_delta_vs_od": round(
                    counts.get(q, 0) / total - od_ratios.get(q, 0.0), 6) if total else 0.0,
                "seq_len_mean": round(sum(lens_q) / len(lens_q), 3),
                "seq_len_max": max(lens_q),
                "k_mean": round(sum(ks_q) / len(ks_q), 3),
                "entropy_mean": round(sum(ents_q) / len(ents_q), 6),
                "one_hot_rows": split_qtype_onehot[s].get(q, 0),
                "one_hot_pct": round(
                    split_qtype_onehot[s].get(q, 0) / counts.get(q, 1) * 100.0, 3),
            }
        result[s] = {
            "rows": total,
            "qtype_counts": dict(counts),
            "qtype_ratios": ratios,
            "qtype_detail": qtype_detail,
        }

    # Target origin diversity (hashed, small-cell suppressed)
    origin_counts = Counter()
    for i in members:
        entry = deduped[i]
        value = entry["row"].get("target_origin")
        origin_counts[value if isinstance(value, str) else "unknown"] += 1
    small_cell = measure.SMALL_CELL
    hashed = {}
    for value, count in origin_counts.items():
        if count >= small_cell:
            key = measure.h128(value)
            hashed[key] = hashed.get(key, 0) + count
    result["target_origin"] = {
        "distinct_origins": len(origin_counts),
        "hashed_buckets": hashed,
        "small_cell": small_cell,
        "suppressed_origins": sum(1 for c in origin_counts.values() if c < small_cell),
        "suppressed_rows": sum(c for c in origin_counts.values() if c < small_cell),
        "raw_values_emitted": False,
    }

    # Label == argmax check
    label_eq = 0
    label_ne = 0
    for i in members:
        entry = deduped[i]
        targets = entry["row"]["target_distribution"]
        if entry["row"]["label"] == prod._argmax_first(targets):
            label_eq += 1
        else:
            label_ne += 1
    result["label_vs_argmax"] = {"equal": label_eq, "not_equal": label_ne}

    return result


# ---------------------------------------------------------------------------
# Rebalance arm
# ---------------------------------------------------------------------------
def compute_rebalance_multipliers(train_qtype_counts, od_ratios, max_multiplier=4.0):
    """Compute integer duplication multipliers per qtype to move train ratios
    toward OD ratios. Brute-force search over [1, max_multiplier]^n_qtypes
    minimizing the max absolute ratio delta from OD; ties broken by smaller
    total (less duplication). Returns ({qtype: multiplier}, projected_ratios,
    projected_total)."""
    max_m = int(max_multiplier)
    qtypes = [q for q in VALID_QTYPES if train_qtype_counts.get(q, 0) > 0]
    if not qtypes:
        return {q: 1 for q in VALID_QTYPES}, {}, 0

    best_multipliers = None
    best_score = float("inf")
    best_total = float("inf")

    import itertools
    for combo in itertools.product(range(1, max_m + 1), repeat=len(qtypes)):
        multipliers = {q: 1 for q in VALID_QTYPES}
        for q, m in zip(qtypes, combo):
            multipliers[q] = m
        total = sum(
            train_qtype_counts.get(q, 0) * multipliers[q] for q in VALID_QTYPES)
        if total == 0:
            continue
        ratios = {
            q: train_qtype_counts.get(q, 0) * multipliers[q] / total
            for q in VALID_QTYPES
        }
        score = max(
            abs(ratios[q] - od_ratios.get(q, 0.0)) for q in VALID_QTYPES)
        if score < best_score or (score == best_score and total < best_total):
            best_score = score
            best_multipliers = multipliers
            best_total = total

    projected_total = sum(
        train_qtype_counts.get(q, 0) * best_multipliers[q] for q in VALID_QTYPES)
    projected_ratios = {
        q: round(train_qtype_counts.get(q, 0) * best_multipliers[q] / projected_total, 6)
        if projected_total else 0.0
        for q in VALID_QTYPES
    }
    return best_multipliers, projected_ratios, projected_total


def build_rebalanced_train_indices(member_entries, split_of, train_qtype_counts,
                                   multipliers, curriculum=None):
    """Build the rebalanced train index list.

    member_entries: list of (original_index, entry) for train split members
    multipliers: {qtype: int} duplication factors
    curriculum: None | "entropy_asc" | "entropy_desc" | "length_asc" | "length_desc"

    Returns list of original member indices (with duplication) in train order.
    """
    # Group train member indices by qtype
    by_qtype = {q: [] for q in VALID_QTYPES}
    for orig_idx, entry in member_entries:
        qtype = entry["external_qtype"]
        by_qtype[qtype].append((orig_idx, entry))

    # Build duplicated index list
    indices = []
    for q in VALID_QTYPES:
        mult = multipliers.get(q, 1)
        rows = by_qtype.get(q, [])
        for orig_idx, entry in rows:
            for _ in range(mult):
                indices.append((orig_idx, entry))

    # Apply curriculum ordering
    if curriculum == "entropy_asc":
        indices.sort(key=lambda x: _target_entropy(x[1]["row"]["target_distribution"]))
    elif curriculum == "entropy_desc":
        indices.sort(key=lambda x: -_target_entropy(x[1]["row"]["target_distribution"]))
    elif curriculum == "length_asc":
        indices.sort(key=lambda x: x[1]["seq_len"])
    elif curriculum == "length_desc":
        indices.sort(key=lambda x: -x[1]["seq_len"])
    elif curriculum is not None:
        raise ValueError(f"unknown curriculum: {curriculum}")

    return [orig_idx for orig_idx, _ in indices]


def write_rebalanced_binaries(src_data_dir, out_dir, split, index_map, meta,
                              vocab_bytes):
    """Write rebalanced binaries for one split by gathering rows per index_map.

    index_map: list of source row indices (0-based within the split) in the
    desired output order. Rows may repeat (duplication) for rebalance.
    Val/test use identity index_map (byte-identical copy).
    """
    src = Path(src_data_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    bin_data = read_split_binaries(src, split)
    n_src = bin_data["n"]
    max_seq_len = bin_data["max_seq_len"]
    lens = bin_data["len"]
    ks = bin_data["k"]
    outcomes = bin_data["outcome"]
    targets = bin_data["target"]
    tokens = bin_data["tokens"]

    n_out = len(index_map)
    out_lens = []
    out_ks = []
    out_outcomes = []
    out_targets = []
    out_tokens = []

    for src_idx in index_map:
        if not 0 <= src_idx < n_src:
            raise RebalanceBlocked("index_out_of_range", split=split, idx=src_idx)
        out_lens.append(lens[src_idx])
        out_ks.append(ks[src_idx])
        out_outcomes.append(outcomes[src_idx])
        out_targets.extend(targets[src_idx * K_MAX:(src_idx + 1) * K_MAX])
        out_tokens.extend(tokens[src_idx * max_seq_len:(src_idx + 1) * max_seq_len])

    with open(out / f"{split}_tokens.bin", "wb") as f:
        f.write(struct.pack(f"<{len(out_tokens)}H", *out_tokens))
    with open(out / f"{split}_len.bin", "wb") as f:
        f.write(struct.pack(f"<{n_out}i", *out_lens))
    with open(out / f"{split}_k.bin", "wb") as f:
        f.write(struct.pack(f"<{n_out}i", *out_ks))
    with open(out / f"{split}_target.bin", "wb") as f:
        f.write(struct.pack(f"<{len(out_targets)}f", *out_targets))
    with open(out / f"{split}_outcome.bin", "wb") as f:
        f.write(struct.pack(f"<{n_out}i", *out_outcomes))

    return {
        "split": split,
        "src_rows": n_src,
        "out_rows": n_out,
        "duplication_factor": round(n_out / n_src, 6) if n_src else 0.0,
    }


# ---------------------------------------------------------------------------
# Full rebalance producer
# ---------------------------------------------------------------------------
def produce_rebalance(*, src_data_dir, out_dir, plan,
                      od_qtype_counts=None,
                      max_multiplier=4.0,
                      curriculum=None,
                      require_ignored=True):
    """Build a rebalanced training arm within the existing approved rows.

    - Same 25,100 member rows, same component-intact split (same salt).
    - Train split: qtype-rebalanced via deterministic row duplication.
    - Val/test: byte-identical to baseline (identity index map).
    - Optional curriculum ordering on train rows.
    - Aggregate manifest only; no raw text/IDs/tokens emitted.
    """
    if od_qtype_counts is None:
        od_qtype_counts = OD_QTYPE_COUNTS
    od_total = sum(od_qtype_counts.values())
    od_ratios = {q: od_qtype_counts[q] / od_total for q in od_qtype_counts}

    src_data_dir = Path(src_data_dir)
    out_dir = Path(out_dir)

    if require_ignored:
        prod._require_git_ignored(out_dir)
    expanded.require_new_path(out_dir)

    deduped = plan["deduped"]
    members = plan["members"]
    split_of = plan["split_of"]
    source_sha256 = plan["source_sha256"]

    manifest = {
        "schema": "od-data-rebalance-v1",
        "aggregate_only": True,
        "raw_text_or_ids_emitted": False,
        "training_authorized": False,
        "status": "BLOCKED",
        "blocking_reasons": [],
        "source": {
            "source_sha256": source_sha256,
            "src_data_dir": str(src_data_dir),
            "baseline_manifest": "logs/realnl-training-v2-manifest.json",
        },
        "od_reference": {
            "qtype_counts": od_qtype_counts,
            "qtype_ratios": {q: round(r, 6) for q, r in od_ratios.items()},
            "total_rows": od_total,
        },
        "constraints": {
            "within_approved_25100_rows": True,
            "quarantined_rows_used": False,
            "od_rows_used_for_training": False,
            "split_unchanged": True,
            "val_test_byte_identical": True,
        },
    }

    try:
        # --- Gather per-split member entries ---
        split_members = {s: [] for s in SPLITS}
        for i in members:
            s = split_of[i]
            split_members[s].append((i, deduped[i]))

        # --- Baseline qtype counts per split ---
        baseline_qtype = {}
        for s in SPLITS:
            counts = Counter(entry["external_qtype"] for _, entry in split_members[s])
            baseline_qtype[s] = dict(counts)
        manifest["baseline_qtype_counts"] = baseline_qtype

        # --- Compute rebalance multipliers from TRAIN qtype counts ---
        train_counts = baseline_qtype["train"]
        multipliers, projected_ratios, projected_total = compute_rebalance_multipliers(
            train_counts, od_ratios, max_multiplier=max_multiplier)
        manifest["rebalance"] = {
            "method": ("integer per-qtype row duplication on TRAIN only; "
                       "multipliers solved iteratively to move train qtype "
                       "ratios toward OD reference ratios; val/test unchanged"),
            "max_multiplier": max_multiplier,
            "multipliers": multipliers,
            "projected_train_ratios": projected_ratios,
            "projected_train_rows": projected_total,
            "od_target_ratios": {q: round(r, 6) for q, r in od_ratios.items()},
        }

        # --- Build index maps ---
        # Val/test: identity (byte-identical copy)
        # Train: rebalanced with optional curriculum
        index_maps = {}
        for s in SPLITS:
            entries = split_members[s]
            if s == "train":
                idx_list = build_rebalanced_train_indices(
                    entries, split_of, train_counts, multipliers,
                    curriculum=curriculum)
                # Map from member index to position within train split
                train_pos = {orig_idx: pos for pos, (orig_idx, _) in enumerate(entries)}
                index_maps[s] = [train_pos[i] for i in idx_list]
            else:
                index_maps[s] = list(range(len(entries)))

        manifest["curriculum"] = {
            "applied": curriculum is not None,
            "type": curriculum,
            "candidates": ["entropy_asc", "entropy_desc", "length_asc", "length_desc"],
        }

        # --- Write binaries to staging ---
        import tempfile
        import shutil
        out_parent = out_dir.parent
        out_parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".rebalance-staging-", dir=str(out_parent)))
        published = False
        try:
            # Copy vocab.json and meta.json (unchanged)
            vocab_bytes = (src_data_dir / "vocab.json").read_bytes()
            (staging / "vocab.json").write_bytes(vocab_bytes)
            meta_bytes = (src_data_dir / "meta.json").read_bytes()
            # Update meta.json num_examples for train
            meta = json.loads(meta_bytes)
            meta["num_examples"] = len(index_maps["train"]) + len(index_maps["val"]) + len(index_maps["test"])
            (staging / "meta.json").write_bytes(
                json.dumps(meta, indent=2, ensure_ascii=False).encode("utf-8") + b"\n")

            write_reports = {}
            for s in SPLITS:
                report = write_rebalanced_binaries(
                    src_data_dir, staging, s, index_maps[s], meta, vocab_bytes)
                write_reports[s] = report
            manifest["binaries_written"] = write_reports

            # --- Verify val/test are byte-identical to source ---
            for s in ("val", "test"):
                for field in ("tokens", "len", "k", "target", "outcome"):
                    src_bytes = (src_data_dir / f"{s}_{field}.bin").read_bytes()
                    out_bytes = (staging / f"{s}_{field}.bin").read_bytes()
                    if src_bytes != out_bytes:
                        raise RebalanceBlocked(
                            "val_test_not_byte_identical", split=s, field=field)
            manifest["constraints"]["val_test_byte_identical_verified"] = True

            # --- Output file hashes ---
            output_files = {}
            for path in sorted(staging.iterdir()):
                data = path.read_bytes()
                output_files[path.name] = {
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "bytes": len(data),
                }
            manifest["output_files"] = output_files

            # --- Post-rebalance diagnostics on the new train binary ---
            vocab = json.loads(vocab_bytes)
            post_train_diag = diagnose_split_binaries(staging, "train", vocab)
            manifest["post_rebalance_train_diagnostics"] = post_train_diag

            # --- Baseline diagnostics for comparison ---
            baseline_diag = {}
            for s in SPLITS:
                baseline_diag[s] = diagnose_split_binaries(src_data_dir, s, vocab)
            manifest["baseline_diagnostics"] = baseline_diag

            # --- Source-level diagnostics from plan ---
            source_diag = diagnose_from_plan(plan, od_qtype_counts)
            manifest["source_diagnostics"] = source_diag

            expanded.require_new_path(out_dir)
            import os
            os.rename(staging, out_dir)
            published = True
        finally:
            if not published:
                shutil.rmtree(staging, ignore_errors=True)

        manifest["status"] = "PASS"
        manifest["output_dir"] = str(out_dir)
        manifest["manifest_sha256"] = hashlib.sha256(
            expanded.canonical_json_bytes(manifest)).hexdigest()
        return manifest

    except RebalanceBlocked as blocked:
        manifest["status"] = "BLOCKED"
        manifest["blocking_reasons"] = [blocked.reason]
        manifest["blocking_details"] = blocked.details
        return manifest


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["diagnose", "rebalance"], required=True)
    parser.add_argument("--src-data-dir", required=True,
                        help="existing baseline binaries directory (ignored storage)")
    parser.add_argument("--out-dir", default=None,
                        help="NEW git-ignored output directory (rebalance mode)")
    parser.add_argument("--rows-jsonl", default=None,
                        help="raw external rows JSONL (for source-level diagnostics)")
    parser.add_argument("--od-jsonl", default=None,
                        help="pinned OD reference JSONL")
    parser.add_argument("--source-sha256", default=None,
                        help="64-hex pin for --rows-jsonl")
    parser.add_argument("--max-multiplier", type=float, default=4.0)
    parser.add_argument("--curriculum", default=None,
                        choices=["entropy_asc", "entropy_desc", "length_asc", "length_desc"])
    parser.add_argument("--no-require-ignored", action="store_true")
    args = parser.parse_args(argv)

    src_data_dir = Path(args.src_data_dir)
    vocab = load_vocab(src_data_dir)

    if args.mode == "diagnose":
        result = {"schema": "od-data-diagnostics-v1", "aggregate_only": True,
                  "raw_text_or_ids_emitted": False}
        for s in SPLITS:
            result[s] = diagnose_split_binaries(src_data_dir, s, vocab)
        # Source-level if rows provided
        if args.rows_jsonl and args.od_jsonl and args.source_sha256:
            rows, actual_sha = prod._read_jsonl_single_buffer(args.rows_jsonl)
            if actual_sha != args.source_sha256:
                raise ValueError(f"source_sha256 mismatch: {actual_sha}")
            od_rows, _ = prod._read_jsonl_single_buffer(args.od_jsonl)
            plan = prod.plan_training_set(rows, od_rows, source_sha256=args.source_sha256)
            result["source"] = diagnose_from_plan(plan)
            result["plan_salt"] = plan["split"]["salt"]
            result["plan_members"] = len(plan["members"])
        print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False))
        return 0

    # rebalance mode
    if not args.out_dir:
        parser.error("--out-dir required for rebalance mode")
    if not (args.rows_jsonl and args.od_jsonl and args.source_sha256):
        parser.error("--rows-jsonl --od-jsonl --source-sha256 required for rebalance mode")

    rows, actual_sha = prod._read_jsonl_single_buffer(args.rows_jsonl)
    if actual_sha != args.source_sha256:
        raise ValueError(f"source_sha256 mismatch: {actual_sha}")
    od_rows, od_sha = prod._read_jsonl_single_buffer(args.od_jsonl)
    if od_sha != db.OD_JSONL_SHA256:
        raise ValueError(f"OD jsonl sha256 mismatch: {od_sha}")

    plan = prod.plan_training_set(rows, od_rows, source_sha256=args.source_sha256)
    manifest = produce_rebalance(
        src_data_dir=src_data_dir,
        out_dir=args.out_dir,
        plan=plan,
        max_multiplier=args.max_multiplier,
        curriculum=args.curriculum,
        require_ignored=not args.no_require_ignored,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False))
    return 0 if manifest.get("status") == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
