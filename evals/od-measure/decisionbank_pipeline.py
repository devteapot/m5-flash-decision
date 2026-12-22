#!/usr/bin/env python3
"""Aggregate-only DecisionBank license filter + OD-disjointness + T1024 feasibility.

Pipeline (all in memory, aggregate-only output):
1. Verify six pinned DecisionBank-260k shard SHA256 values against the source
   manifest (independent recomputation, not trusting the manifest's claims).
2. Stream all rows; apply the direct-GO license allowlist (EXACT labels only:
   apache-2.0, mit, cc0-1.0, cc-by-4.0, cc-by-3.0). All variants, unknown, NC,
   research-only, share-alike, and other labels are excluded.
3. Run the MED1-fixed OD-disjointness audit in memory against the pinned
   OpenDecisions JSONL (SHA256 78614972...). DecisionBank rows are adapted to
   the shared key-computation path; no row IDs, text, or denial keys are emitted.
4. Compute T1024 training-conversion feasibility: sequence-length distribution
   under the prepare tokenizer, K distribution vs K_MAX=8, and aggregate
   coverage/infeasible counts.
5. Compute conversion-report additions: target_origin aggregates, exact
   normalized dedup counts, deterministic group_id-disjoint train/val/test
   split (no random row split), and K<=8 initial subset definition.

Vocab policy: external-only. Any training vocab must be built from the
approved external source. OD-derived vocabs (e.g. V34282 from the OD census)
must never be used for training.

Never trains on OD rows. Never commits raw OD/external data, row IDs/text, or
converted datasets. Aggregate manifests and code only. No GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


measure = _load("db_pipeline_measure", HERE / "od_external_measure_compat.py")
external = _load("db_pipeline_external", HERE / "external_disjoint.py")
expanded = external.expanded

# --- Pinned constants (independent verification required) ---
DECISIONBANK_PIN = "fbeee67758966fe78bfb008b28fc771924c0bc71"
OD_JSONL_SHA256 = "78614972006c5e5efbbfc121ce31e15cf576ef6c0cdf24a229b33d34d2bfcda6"
OD_PIN = "ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe"

# Direct-GO license allowlist: EXACT labels only. No variants, no unknown,
# no NC, no research-only, no share-alike, no other.
LICENSE_ALLOWLIST = frozenset({
    "apache-2.0",
    "mit",
    "cc0-1.0",
    "cc-by-4.0",
    "cc-by-3.0",
})
EXPECTED_ALLOWLIST_ROWS = 72509

# Pinned shard SHA256 values (from source-manifest.json, independently verified)
SHARD_SHA256 = {
    "train-00000-of-00006.jsonl": "cc114a021bfb190ba347837d824be1a6c4bc66baffa16193128243484aa237fc",
    "train-00001-of-00006.jsonl": "58d1cbd0ab933a6e1d4b024797e36977f3fb3e44955ced8a3fc5c0dfb91251a3",
    "train-00002-of-00006.jsonl": "f2e73a854d18fe85ac561d03f6be0f9a9249cdd669f09fa42fe64d1cebe87179",
    "train-00003-of-00006.jsonl": "81f52d0ed41262a8ff103484640a349fa07868348e81eaf4defc446577ce1fde",
    "train-00004-of-00006.jsonl": "1a694f38c4b4e059467e18cfba482703492afd4d6b45550b4257acc1be4f236e",
    "train-00005-of-00006.jsonl": "f4802401f7ef7d38b5413d11578e15f16625ec40e67f3574aa95a181a3b8fa91",
}

DEFAULT_SHARD_DIR = Path(
    "/home/carlid/dev/m5-external-data/evals/decisionbank-measure/"
    ".cache/fbeee67758966fe78bfb008b28fc771924c0bc71/data/DecisionBank-260k"
)
DEFAULT_OD_JSONL = Path(
    "/home/carlid/dev/m5-rig/wt/pod-data/evals/phase0/.cache/"
    "ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe/opendecisions.jsonl"
)

T1024 = 1024
K_MAX = 8  # current model readout head width (expanded.py K_MAX)
VALID_QTYPES = frozenset({"choice", "noul", "score"})


# ---------------------------------------------------------------------------
# Hash verification
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_shard_hashes(shard_dir: Path) -> dict:
    """Independently recompute and verify all six shard SHA256 values."""
    results = {}
    all_ok = True
    for filename, expected in SHARD_SHA256.items():
        path = shard_dir / filename
        if not path.exists():
            results[filename] = {"status": "MISSING", "expected": expected}
            all_ok = False
            continue
        actual = sha256_file(path)
        ok = actual == expected
        results[filename] = {
            "status": "VERIFIED" if ok else "MISMATCH",
            "expected": expected,
            "actual": actual,
            "bytes": path.stat().st_size,
        }
        if not ok:
            all_ok = False
    return {"all_verified": all_ok, "shards": results}


def verify_od_hash(od_path: Path) -> dict:
    """Independently verify the pinned OD JSONL SHA256."""
    if not od_path.exists():
        return {"status": "MISSING", "expected": OD_JSONL_SHA256}
    actual = sha256_file(od_path)
    return {
        "status": "VERIFIED" if actual == OD_JSONL_SHA256 else "MISMATCH",
        "expected": OD_JSONL_SHA256,
        "actual": actual,
    }


# ---------------------------------------------------------------------------
# DecisionBank schema adapter for disjointness key computation
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Unified row converter — single source of truth for all pipeline stages
# ---------------------------------------------------------------------------
def convert_row(row: dict) -> dict:
    """Unified DecisionBank row converter.

    Single source of truth used by ALL pipeline stages: filter, length,
    vocab, binaries, disjointness keys, and component-disjoint splits.

    Handles three lead-reported issues:
    1. JSON state canonicalization: state_is_json=true rows have state as a
       JSON-encoded string; parse and canonically re-serialize (sorted keys,
       compact separators) matching measure.state_text() behavior.
    2. Pinned "id: desc" option format: always format as "id: desc" even when
       id==desc (noul yes/no, choice neutral/neutral). Matches OD's
       measure.options() which always produces f"{key}: {text}".
    3. score qtype external-verbatim: score descriptions already carry the
       "id: " prefix; detect and use as-is to avoid double-prefixing.

    Fail-closed validation (lead addendum): invalid JSON states or invalid
    options set valid=false. Raw-on-parse-failure is fail-open and prohibited;
    invalid rows are excluded from all downstream processing.

    Returns canonical parts dict with keys:
      state_text, instructions, option_lines, qtype, group, k, option_ids,
      state_is_json, valid, invalid_reason
    """
    valid = True
    invalid_reason = None

    def reject(reason):
        nonlocal valid, invalid_reason
        valid = False
        invalid_reason = invalid_reason or reason

    if not isinstance(row, dict):
        reject("invalid_row_not_dict")
        row = {}

    # --- State canonicalization (issue 1: JSON states) ---
    state_raw = row.get("state")
    state_flag = row.get("state_is_json")
    state_text = ""
    if not isinstance(state_raw, str):
        reject("invalid_state_missing_or_not_string")
    elif not isinstance(state_flag, bool):
        reject("invalid_state_flag_not_bool")
    elif state_flag:
        try:
            state_obj = json.loads(state_raw)
            state_text = json.dumps(
                state_obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            )
        except (json.JSONDecodeError, TypeError):
            reject("invalid_json_state")
    else:
        state_text = state_raw
        try:
            parsed = json.loads(state_raw)
        except (json.JSONDecodeError, TypeError):
            parsed = None
        else:
            if isinstance(parsed, (dict, list)):
                reject("invalid_state_flag_inconsistent")

    question = row.get("question")
    if not isinstance(question, str):
        reject("invalid_instructions_missing_or_not_string")
        instructions = ""
    else:
        instructions = question
    qtype_raw = row.get("qtype")
    if not isinstance(qtype_raw, str) or qtype_raw not in VALID_QTYPES:
        reject("invalid_qtype")
        qtype = qtype_raw if isinstance(qtype_raw, str) else "invalid"
    else:
        qtype = qtype_raw
    group = row.get("group_id")

    # --- Option validation + formatting (issues 2+3) ---
    options = row.get("options", [])
    if not isinstance(options, list) or len(options) == 0:
        reject("invalid_options_not_list_or_empty")
        options = []

    option_lines = []
    option_ids = []
    seen_option_ids = set()
    for opt in options:
        if not isinstance(opt, dict):
            reject("invalid_option_not_dict")
            continue
        opt_id = opt.get("id")
        opt_desc = opt.get("description")
        if not isinstance(opt_id, str):
            reject("invalid_option_id")
            continue
        if not opt_id.strip():
            reject("invalid_option_empty_id_or_desc")
            continue
        if not isinstance(opt_desc, str):
            reject("invalid_option_description")
            continue
        if not opt_desc.strip():
            reject("invalid_option_empty_id_or_desc")
            continue
        if opt_id in seen_option_ids:
            reject("invalid_duplicate_option_id")
            continue
        seen_option_ids.add(opt_id)
        if opt_desc.startswith(f"{opt_id}:") and not opt_desc[len(opt_id) + 1:].strip():
            reject("invalid_option_empty_payload")
            continue
        option_ids.append(opt_id)
        # Issue 3: descriptions already carrying "id: " prefix — use as-is.
        # Issue 2: all other cases get pinned "id: desc" format (even id==desc).
        # Prefix exactly once (lead addendum): 56,669 options already have it.
        if opt_desc.startswith(f"{opt_id}: "):
            option_lines.append(opt_desc)  # already pinned (score + some choice)
        elif opt_desc.startswith(f"{opt_id}:"):
            # Has "id:" but no space — normalize to "id: " format
            option_lines.append(f"{opt_id}: {opt_desc[len(f'{opt_id}:'):]}")
        else:
            option_lines.append(f"{opt_id}: {opt_desc}")  # apply pinned format

    return {
        "state_text": state_text,
        "instructions": instructions,
        "option_lines": option_lines,
        "qtype": qtype,
        "group": group,
        "k": len(option_lines),
        "option_ids": option_ids,
        "state_is_json": state_flag if isinstance(state_flag, bool) else False,
        "valid": valid,
        "invalid_reason": invalid_reason,
    }


def to_model_item(converted: dict) -> dict:
    """Convert canonical parts to a model-ready OD-schema-compatible item.

    Produces an item whose question can be passed to format.options() and
    yield descriptions identical to the converter's option_lines.

    All DecisionBank qtypes map to OD "choice" with dict criteria, where:
    - criteria keys = option_ids
    - criteria values = option_line text with the "id: " prefix stripped

    This construction guarantees format.options() == option_lines (proven
    by prove_format_options_match()).
    """
    criteria = {}
    for opt_id, line in zip(converted["option_ids"], converted["option_lines"]):
        prefix = f"{opt_id}: "
        if line.startswith(prefix):
            criteria[opt_id] = line[len(prefix):]
        else:
            # Should not happen with current converter, but fail-closed
            criteria[opt_id] = line
    return {
        "state": converted["state_text"],
        "question": {
            "type": "choice",
            "instructions": converted["instructions"],
            "criteria": criteria,
        },
        "group": converted["group"],
    }


def prove_format_options_match(rows: list[dict]) -> dict:
    """Prove format.options() produces identical output to converter option_lines.

    For each valid row:
    1. Convert via convert_row() → option_lines
    2. Convert via to_model_item() → OD-schema item
    3. Run format.options() on the model item's question
    4. Compare format.options() descriptions to option_lines

    Returns aggregate match/mismatch counts. No row IDs or text emitted.
    """
    format_mod = _load("db_pipeline_format", HERE.parent / "od-adapter" / "format.py")

    total_valid = 0
    total_invalid = 0
    match_count = 0
    mismatch_count = 0
    mismatch_reasons = Counter()

    for row in rows:
        c = convert_row(row)
        if not c["valid"]:
            total_invalid += 1
            mismatch_reasons[c["invalid_reason"] or "unknown"] += 1
            continue
        total_valid += 1

        model_item = to_model_item(c)
        try:
            format_opts = format_mod.options(model_item["question"])
            format_lines = [o["description"] for o in format_opts]
        except (KeyError, TypeError, AttributeError) as exc:
            mismatch_count += 1
            mismatch_reasons[f"format_options_error:{type(exc).__name__}"] += 1
            continue

        if format_lines == c["option_lines"]:
            match_count += 1
        else:
            mismatch_count += 1
            mismatch_reasons["option_lines_mismatch"] += 1

    return {
        "description": "Proof: format.options() descriptions == converter option_lines",
        "total_rows": len(rows),
        "valid_rows": total_valid,
        "invalid_rows_excluded": total_invalid,
        "format_options_matches": match_count,
        "format_options_mismatches": mismatch_count,
        "match_rate_pct": round(match_count / total_valid * 100, 3) if total_valid else None,
        "mismatch_reasons": dict(mismatch_reasons),
        "proof_method": "to_model_item() → format.options() → compare descriptions to option_lines",
    }


def sequence_length(converted: dict) -> int:
    """Compute A1 layout sequence length from converted parts.

    Layout: [CLS] state [SEP] instructions [SEP] (option [SEP])*K [DECIDE]
    """
    return (1 + len(measure.tokenize(converted["state_text"])) + 1
            + len(measure.tokenize(converted["instructions"])) + 1
            + sum(len(measure.tokenize(line)) + 1 for line in converted["option_lines"])
            + 1)


def decisionbank_key_fn(row: dict) -> dict:
    """Compute disjointness keys for a DecisionBank-schema row.

    Uses the unified convert_row() for canonical parts, then delegates to the
    shared _keys_from_parts path. Invalid rows (valid=false) produce empty
    keys that won't match anything — they're excluded upstream anyway.
    """
    c = convert_row(row)
    if not c["valid"]:
        # Fail-closed: invalid rows get empty keys (no match possible).
        # They are excluded from the eligible set upstream.
        return {
            "exact": "", "group": None, "template": "", "optionset": "",
            "exact_np": "", "group_np": None, "template_np": "", "optionset_np": "",
            "shingles": frozenset(), "stream_shingles": frozenset(),
            "short_shingles": frozenset(), "insufficient_evidence": True,
        }
    # Extra guard texts from raw row fields for per-text shingle coverage.
    extra_guard = set()
    for key in ("state", "question", "family", "source_dataset", "source_ref"):
        val = row.get(key)
        if isinstance(val, str):
            extra_guard.add(val)
    return external._keys_from_parts(
        c["state_text"], c["instructions"], c["option_lines"],
        c["qtype"], c["group"],
        extra_guard_texts=extra_guard,
    )


# ---------------------------------------------------------------------------
# License filter + streaming
# ---------------------------------------------------------------------------
def stream_filtered_rows(shard_dir: Path, allowlist: frozenset = LICENSE_ALLOWLIST):
    """Stream all shards, yielding (row, license_label) for allowlist rows only.

    Returns (allowed_rows_generator, aggregate_counts). The generator yields
    raw DecisionBank row dicts; callers must not persist them.
    """
    license_counts = Counter()
    total_rows = 0
    allowed_rows = 0
    malformed_rows = 0
    per_shard_rows = {}
    per_shard_malformed = {}

    def generator():
        nonlocal total_rows, allowed_rows, malformed_rows
        for filename in sorted(SHARD_SHA256.keys()):
            path = shard_dir / filename
            shard_count = 0
            shard_malformed = 0
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    total_rows += 1
                    shard_count += 1
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        malformed_rows += 1
                        shard_malformed += 1
                        continue
                    if not isinstance(row, dict):
                        malformed_rows += 1
                        shard_malformed += 1
                        continue
                    label = row.get("source_license", "")
                    license_counts[label] += 1
                    if label in allowlist:
                        allowed_rows += 1
                        yield row
            per_shard_rows[filename] = shard_count
            per_shard_malformed[filename] = shard_malformed

    return generator(), license_counts, lambda: {
        "total_rows": total_rows,
        "allowed_rows": allowed_rows,
        "malformed_rows": malformed_rows,
        "per_shard_rows": per_shard_rows,
        "per_shard_malformed": per_shard_malformed,
        "license_counts": dict(license_counts),
    }


def validated_targets_and_label(row: dict, k: int):
    """Return (targets, label, error) without coercing malformed values.

    The exact source distribution is preserved; no renormalization or silent
    default target/outcome is permitted on the production path.
    """
    targets = row.get("target_distribution") if isinstance(row, dict) else None
    if targets is None:
        return None, None, "missing_targets"
    if not isinstance(targets, list) or len(targets) != k:
        return None, None, "invalid_targets_length"
    total = 0.0
    for value in targets:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None, None, "invalid_targets_non_numeric"
        if not math.isfinite(value):
            return None, None, "invalid_targets_not_finite"
        if value < 0:
            return None, None, "invalid_targets_negative"
        total += value
    if abs(total - 1.0) > 1e-6:
        return None, None, "invalid_targets_sum"
    label = row.get("label")
    if isinstance(label, bool) or not isinstance(label, int):
        return None, None, "invalid_label_not_int"
    if not 0 <= label < k:
        return None, None, "invalid_label_out_of_range"
    return list(targets), label, None


# ---------------------------------------------------------------------------
# T1024 feasibility
# ---------------------------------------------------------------------------
def compute_t1024_feasibility(rows: list[dict]) -> dict:
    """Compute aggregate T1024 conversion feasibility for filtered rows.

    Uses the unified convert_row() + sequence_length() for canonical parts.
    """
    lengths = []
    k_values = []
    over_t1024 = 0
    over_kmax = 0
    missing_targets = 0
    invalid_targets = 0
    feasible = 0
    json_state_count = 0
    json_parse_failure_count = 0
    invalid_converter = 0
    invalid_labels = 0

    for row in rows:
        c = convert_row(row)
        if c["state_is_json"]:
            json_state_count += 1
            raw = row.get("state", "")
            if isinstance(raw, str):
                try:
                    json.loads(raw)
                except (json.JSONDecodeError, TypeError):
                    json_parse_failure_count += 1
        if not c["valid"]:
            invalid_converter += 1
            continue

        n = sequence_length(c)
        k = c["k"]
        lengths.append(n)
        k_values.append(k)

        if n > T1024:
            over_t1024 += 1
        if k > K_MAX:
            over_kmax += 1

        _targets, _label, target_error = validated_targets_and_label(row, k)
        if target_error == "missing_targets":
            missing_targets += 1
        elif target_error is not None and target_error.startswith("invalid_targets"):
            invalid_targets += 1
        elif target_error is not None:
            invalid_labels += 1

        if n <= T1024 and k <= K_MAX and target_error is None:
            feasible += 1

    sorted_lengths = sorted(lengths)
    n_rows = len(rows)
    n_length_rows = len(lengths)

    def pct(p):
        if not sorted_lengths:
            return None
        pos = (len(sorted_lengths) - 1) * p
        lo = int(pos)
        hi = min(lo + 1, len(sorted_lengths) - 1)
        frac = pos - lo
        return float(sorted_lengths[lo] * (1 - frac) + sorted_lengths[hi] * frac)

    k_counter = Counter(k_values)
    return {
        "t_max": T1024,
        "k_max": K_MAX,
        "rows_evaluated": n_rows,
        "length_stats": {
            "min": sorted_lengths[0] if sorted_lengths else None,
            "p50": pct(0.50),
            "p95": pct(0.95),
            "p99": pct(0.99),
            "max": sorted_lengths[-1] if sorted_lengths else None,
            "mean": sum(lengths) / n_length_rows if n_length_rows else None,
        },
        "rows_over_t1024": over_t1024,
        "rows_over_kmax": over_kmax,
        "rows_invalid_converter": invalid_converter,
        "rows_missing_targets": missing_targets,
        "rows_invalid_targets": invalid_targets,
        "rows_invalid_labels": invalid_labels,
        "rows_feasible_t1024_kmax": feasible,
        "rows_infeasible_t1024_or_kmax": n_rows - feasible,
        "coverage_pct": round(feasible / n_rows * 100, 3) if n_rows else None,
        "k_distribution": {str(k): v for k, v in sorted(k_counter.items())},
        "converter_diagnostics": {
            "json_state_rows": json_state_count,
            "json_parse_failures": json_parse_failure_count,
        },
        "tokenizer": "prepare regex (measure.tokenize)",
        "layout": "[CLS] state [SEP] instructions [SEP] (option [SEP])*K [DECIDE]",
        "converter": "unified convert_row() — single source of truth",
    }


# ---------------------------------------------------------------------------
# Conversion report additions (lead request)
# ---------------------------------------------------------------------------
def compute_target_origin_aggregates(rows: list[dict]) -> dict:
    """Aggregate counts without emitting free-text provenance values."""
    counts = Counter()
    for row in rows:
        origin = row.get("target_origin") if isinstance(row, dict) else None
        if not isinstance(origin, str) or not origin:
            origin = "unknown"
        digest = hashlib.sha256(
            b"realnl-target-origin-v1\0" + origin.encode("utf-8")).hexdigest()
        counts[digest] += 1
    small_cell_threshold = 5
    emitted = [
        {"origin_sha256": digest, "rows": count}
        for digest, count in counts.items() if count >= small_cell_threshold
    ]
    emitted.sort(key=lambda item: (-item["rows"], item["origin_sha256"]))
    return {
        "description": "Aggregate row counts by domain-separated target_origin SHA256; raw values suppressed",
        "distinct_origins": len(counts),
        "small_cell_threshold": small_cell_threshold,
        "suppressed_origins": sum(count < small_cell_threshold for count in counts.values()),
        "suppressed_rows": sum(count for count in counts.values() if count < small_cell_threshold),
        "counts": emitted,
    }


def compute_normalized_dedup(rows: list[dict]) -> dict:
    """Exact normalized dedup using punctuation-insensitive exact_np keys.

    Rows sharing the same exact_np key are content duplicates (modulo
    punctuation). First occurrence kept; subsequent duplicates counted.
    Aggregate counts only — no row IDs or text emitted.
    """
    seen_keys = set()
    unique_rows = []
    duplicate_count = 0
    for row in rows:
        key = decisionbank_key_fn(row)
        np_key = key["exact_np"]
        if np_key in seen_keys:
            duplicate_count += 1
        else:
            seen_keys.add(np_key)
            unique_rows.append(row)
    return {
        "description": "Exact normalized dedup via punctuation-insensitive exact_np keys",
        "input_rows": len(rows),
        "unique_rows": len(unique_rows),
        "duplicate_rows_removed": duplicate_count,
        "dedup_rate_pct": round(duplicate_count / len(rows) * 100, 3) if rows else None,
        "unique_rows_list": unique_rows,  # internal use only, not emitted
    }


def compute_group_disjoint_split(rows: list[dict], *, train_pct: float = 80.0,
                                  val_pct: float = 10.0, test_pct: float = 10.0) -> dict:
    """Deterministic group_id-disjoint train/val/test split.

    All rows sharing a group_id are assigned to the same split. Assignment is
    deterministic: BLAKE2b hash of (source_pin + group_id) mod 10000, mapped to
    train/val/test by percentage thresholds. No random row-level split — group
    integrity is preserved across splits.

    Aggregate counts only — no group IDs emitted.
    """
    if not all(isinstance(value, (int, float)) and not isinstance(value, bool)
               and math.isfinite(value) and value >= 0
               for value in (train_pct, val_pct, test_pct)):
        raise ValueError("split percentages must be finite non-negative numbers")
    if abs(train_pct + val_pct + test_pct - 100.0) > 1e-9:
        raise ValueError("split percentages must sum to 100")
    # Group rows by group_id; null and absent IDs remain distinct fail-closed
    # singleton groups rather than collapsing into the literal string "None".
    groups = {}  # group_id -> list of row indices
    for idx, row in enumerate(rows):
        raw_gid = row.get("group_id") if isinstance(row, dict) else None
        gid = str(raw_gid) if raw_gid is not None else f"__no_group_{idx}"
        if gid not in groups:
            groups[gid] = []
        groups[gid].append(idx)

    # Deterministic assignment by group_id hash
    split_counts = {"train": 0, "val": 0, "test": 0}
    split_group_counts = {"train": 0, "val": 0, "test": 0}
    for gid, indices in groups.items():
        digest = hashlib.blake2b(
            f"{DECISIONBANK_PIN}:{gid}".encode("utf-8"), digest_size=32
        ).hexdigest()
        value = int(digest, 16) % 10000
        if value < train_pct * 100:
            split = "train"
        elif value < (train_pct + val_pct) * 100:
            split = "val"
        else:
            split = "test"
        split_counts[split] += len(indices)
        split_group_counts[split] += 1

    total = len(rows)
    return {
        "description": "Deterministic group_id-disjoint split; no random row split",
        "method": f"BLAKE2b({DECISIONBANK_PIN[:12]}…:group_id) mod 10000 → train/val/test",
        "total_rows": total,
        "total_groups": len(groups),
        "split_rows": split_counts,
        "split_groups": split_group_counts,
        "split_row_ratios_pct": {
            s: round(split_counts[s] / total * 100, 3) if total else None
            for s in ("train", "val", "test")
        },
        "group_disjoint": True,
        "random_row_split": False,
    }


def compute_k8_initial_subset(rows: list[dict], t1024_result: dict) -> dict:
    """Define the K<=8 initial training subset with explicit exclusion counts.

    Uses the unified convert_row() + sequence_length() for canonical parts.
    The initial training subset is restricted to rows with K<=8 (current model
    K_MAX) and T<=1024. K>8 rows are excluded pending K16 integration.
    """
    k8_rows = []
    k8_t1024_rows = []
    invalid_converter = 0
    invalid_targets_or_labels = 0
    for row in rows:
        c = convert_row(row)
        if not c["valid"]:
            invalid_converter += 1
            continue
        _targets, _label, target_error = validated_targets_and_label(row, c["k"])
        if target_error is not None:
            invalid_targets_or_labels += 1
            continue
        if c["k"] > K_MAX:
            continue
        k8_rows.append(row)
        if sequence_length(c) <= T1024:
            k8_t1024_rows.append(row)

    return {
        "description": "K<=8 initial training subset (current model K_MAX=8)",
        "k_max": K_MAX,
        "t_max": T1024,
        "total_allowlist_rows": len(rows),
        "invalid_converter_rows_excluded": invalid_converter,
        "invalid_targets_or_labels_excluded": invalid_targets_or_labels,
        "k8_subset_rows": len(k8_rows),
        "k8_excluded_rows": len(rows) - len(k8_rows),
        "k8_exclusion_reason": "K>8 pending K16 integration, or invalid converter/target/label; see counts",
        "k8_t1024_subset_rows": len(k8_t1024_rows),
        "k8_t1024_excluded_rows": len(k8_rows) - len(k8_t1024_rows),
        "k8_t1024_exclusion_reason": "sequence length > T1024",
        "initial_training_subset_rows": len(k8_t1024_rows),
        "initial_training_subset_pct": round(len(k8_t1024_rows) / len(rows) * 100, 3) if rows else None,
        "k8_subset_list": k8_t1024_rows,  # internal use only, not emitted
        "converter": "unified convert_row() — single source of truth",
    }


def compute_converter_diagnostics(rows: list[dict]) -> dict:
    """Aggregate diagnostics for the lead-reported converter issues.

    Counts (aggregate only, no row IDs or text):
    1. JSON state rows (state_is_json=true) and parse failures
    2. id==desc option rows (pinned "id: desc" format applied)
    3. qtype distribution (noul/score/choice) with verbatim mapping applied
    4. Option-level "id: " prefix counts (lead addendum: prefix exactly once)
    5. Valid/invalid row counts (fail-closed validation)
    """
    json_state_rows = 0
    json_parse_failures = 0
    id_eq_desc_rows = 0
    qtype_counts = Counter()
    valid_rows = 0
    invalid_rows = 0
    # Option-level prefix counts (lead addendum)
    option_prefix_by_qtype = Counter()  # qtype -> options already starting "id: "
    option_total_by_qtype = Counter()   # qtype -> total options

    for row in rows:
        c = convert_row(row)
        qtype_counts[c["qtype"]] += 1

        if c["valid"]:
            valid_rows += 1
        else:
            invalid_rows += 1

        if c["state_is_json"]:
            json_state_rows += 1
            raw = row.get("state", "")
            if isinstance(raw, str):
                try:
                    json.loads(raw)
                except (json.JSONDecodeError, TypeError):
                    json_parse_failures += 1

        # Option-level diagnostics
        options = row.get("options", [])
        row_has_id_eq_desc = False
        for opt in options:
            if not isinstance(opt, dict):
                continue
            oid = str(opt.get("id", ""))
            odesc = str(opt.get("description", ""))
            qt = c["qtype"]
            option_total_by_qtype[qt] += 1
            if oid == odesc:
                row_has_id_eq_desc = True
            if odesc.startswith(f"{oid}: "):
                option_prefix_by_qtype[qt] += 1
        if row_has_id_eq_desc:
            id_eq_desc_rows += 1

    return {
        "description": "Aggregate converter diagnostics for lead-reported issues",
        "json_state_rows": json_state_rows,
        "json_parse_failures": json_parse_failures,
        "id_eq_desc_rows": id_eq_desc_rows,
        "qtype_distribution": dict(sorted(qtype_counts.items())),
        "valid_rows": valid_rows,
        "invalid_rows": invalid_rows,
        "option_level_prefix_counts": {
            "description": "Options already starting with 'id: ' prefix (lead addendum: prefix exactly once)",
            "by_qtype": {
                qt: {
                    "already_prefixed": option_prefix_by_qtype.get(qt, 0),
                    "total_options": option_total_by_qtype.get(qt, 0),
                }
                for qt in sorted(option_total_by_qtype.keys())
            },
            "total_already_prefixed": sum(option_prefix_by_qtype.values()),
            "total_options": sum(option_total_by_qtype.values()),
        },
        "converter": "unified convert_row() — single source of truth for all stages",
    }


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def run_pipeline(shard_dir: Path, od_path: Path, *,
                 component_cap: float = external.COMPONENT_CAP) -> dict:
    """Run the full aggregate-only pipeline. Returns the report dict."""
    report = {
        "schema": "realnl-data-pipeline-v1",
        "aggregate_only": True,
        "raw_text_or_ids_emitted": False,
        "training_authorized": False,
        "decisionbank_pin": DECISIONBANK_PIN,
        "od_pin": OD_PIN,
        "od_jsonl_sha256": OD_JSONL_SHA256,
        "license_allowlist": sorted(LICENSE_ALLOWLIST),
        "license_allowlist_exact_labels_only": True,
    }

    # Step 1: Verify shard hashes
    shard_verification = verify_shard_hashes(shard_dir)
    report["shard_verification"] = shard_verification
    if not shard_verification["all_verified"]:
        report["status"] = "BLOCKED"
        report["blocking_reason"] = "shard hash verification failed"
        return report

    # Step 2: Verify OD hash
    od_verification = verify_od_hash(od_path)
    report["od_verification"] = od_verification
    if od_verification["status"] != "VERIFIED":
        report["status"] = "BLOCKED"
        report["blocking_reason"] = "OD JSONL hash verification failed"
        return report

    # Step 3: Stream + license filter
    gen, license_counts, get_counts = stream_filtered_rows(shard_dir)
    all_filtered_rows = list(gen)
    counts = get_counts()
    report["license_filter"] = {
        "total_rows_scanned": counts["total_rows"],
        "allowed_rows": counts["allowed_rows"],
        "expected_allowed_rows": EXPECTED_ALLOWLIST_ROWS,
        "allowlist_count_matches_expected": counts["allowed_rows"] == EXPECTED_ALLOWLIST_ROWS,
        "per_shard_rows": counts["per_shard_rows"],
        "malformed_rows": counts["malformed_rows"],
        "per_shard_malformed": counts["per_shard_malformed"],
        "license_label_counts": counts["license_counts"],
        "excluded_labels": sorted(
            label for label in counts["license_counts"] if label not in LICENSE_ALLOWLIST
        ),
    }

    if counts["allowed_rows"] != EXPECTED_ALLOWLIST_ROWS:
        report["status"] = "ISSUES"
        report["issue"] = (
            f"allowlist row count {counts['allowed_rows']} != expected {EXPECTED_ALLOWLIST_ROWS}"
        )
    if counts["malformed_rows"]:
        report["status"] = "ISSUES"
        report["issue"] = f"malformed shard rows excluded: {counts['malformed_rows']}"

    # Step 3b: Fail-closed validation — exclude invalid rows (lead addendum)
    valid_rows = []
    invalid_rows = []
    invalid_reasons = Counter()
    for row in all_filtered_rows:
        c = convert_row(row)
        if c["valid"]:
            valid_rows.append(row)
        else:
            invalid_rows.append(row)
            invalid_reasons[c["invalid_reason"] or "unknown"] += 1

    report["validation"] = {
        "description": "Fail-closed validation: invalid JSON/options excluded (lead addendum)",
        "total_allowlist_rows": len(all_filtered_rows),
        "valid_rows": len(valid_rows),
        "invalid_rows_excluded": len(invalid_rows),
        "invalid_reasons": dict(invalid_reasons),
        "raw_on_parse_failure_prohibited": True,
    }

    # Use valid rows for all downstream processing
    filtered_rows = valid_rows
    if not filtered_rows:
        report["status"] = "BLOCKED"
        report["blocking_reason"] = "no valid allowlisted rows"
        return report

    # Step 3c: Prove format.options() == option_lines (lead addendum)
    report["format_options_proof"] = prove_format_options_match(all_filtered_rows)

    # Step 4: OD-disjointness audit (MED1-fixed, in memory)
    od_rows = []
    with open(od_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                od_rows.append(json.loads(line))

    audit_report = external.audit_external(
        filtered_rows, od_rows,
        component_cap=component_cap,
        external_key_fn=decisionbank_key_fn,
    )
    report["od_disjointness"] = audit_report

    # Step 5: T1024 feasibility (all rows, so invalid diagnostics are measured)
    t1024 = compute_t1024_feasibility(all_filtered_rows)
    report["t1024_feasibility"] = t1024

    # Step 5b: Converter diagnostics (all rows, not a valid-only vacuous subset)
    report["converter_diagnostics"] = compute_converter_diagnostics(all_filtered_rows)

    # Step 6: Conversion report additions (lead request)
    # 6a. target_origin aggregates
    target_origin = compute_target_origin_aggregates(filtered_rows)
    report["target_origin_aggregates"] = target_origin

    # 6b. Exact normalized dedup
    dedup = compute_normalized_dedup(filtered_rows)
    dedup_unique_rows = dedup.pop("unique_rows_list")  # internal only
    report["normalized_dedup"] = dedup

    # 6c. Deterministic group_id-disjoint split (on deduped rows)
    group_split = compute_group_disjoint_split(dedup_unique_rows)
    report["group_disjoint_split"] = group_split

    # 6d. K<=8 initial subset (on deduped rows)
    k8_subset = compute_k8_initial_subset(dedup_unique_rows, t1024)
    k8_subset.pop("k8_subset_list")  # internal only
    report["k8_initial_subset"] = k8_subset

    # 6e. Vocab policy note
    report["vocab_policy"] = {
        "external_only": True,
        "od_derived_vocab_prohibited_for_training": True,
        "note": ("Training vocab must be built from the approved external source. "
                 "OD-derived vocabs (e.g. V34282 from the OD census) must never "
                 "be used for training."),
    }

    # Overall status: BLOCKED > REVIEW_REQUIRED > ISSUES > PASS. In particular,
    # an allowlist ISSUES must never mask an audit or conversion-proof BLOCKED.
    issues = report.get("status") == "ISSUES"
    proof_mismatches = report["format_options_proof"]["format_options_mismatches"]
    report.pop("blocking_reason", None)
    if audit_report["status"] == "BLOCKED" or proof_mismatches:
        report["status"] = "BLOCKED"
        report["blocking_reason"] = (
            "OD-disjointness audit BLOCKED" if audit_report["status"] == "BLOCKED"
            else f"format.options() proof mismatches: {proof_mismatches}"
        )
    elif audit_report["status"] == "REVIEW_REQUIRED":
        report["status"] = "REVIEW_REQUIRED"
        report["blocking_reason"] = "OD-disjointness audit requires review"
    elif issues:
        report["status"] = "ISSUES"
    else:
        report["status"] = "PASS"

    return report


def main(argv=None, *, cache_root=expanded.CACHE_ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-dir", type=Path, default=DEFAULT_SHARD_DIR)
    parser.add_argument("--od-jsonl", type=Path, default=DEFAULT_OD_JSONL)
    parser.add_argument("--out", type=Path, required=True,
                        help="aggregate report output path inside the ignored cache")
    parser.add_argument("--component-cap", type=float, default=external.COMPONENT_CAP)
    args = parser.parse_args(argv)
    try:
        destination = expanded.require_new_path(
            expanded.ensure_cache_path(args.out, cache_root))
        audit_destination = expanded.require_new_path(
            destination.with_name(destination.name + ".audit.json"))
        expanded.reject_input_aliases(
            [destination, audit_destination], [args.shard_dir, args.od_jsonl])
        report = run_pipeline(args.shard_dir, args.od_jsonl,
                              component_cap=args.component_cap)
        report_bytes = expanded.canonical_json_bytes(report) + b"\n"
        audit = measure.aggregate_output_audit(
            {str(destination): report_bytes.decode("utf-8")},
            source_path=args.od_jsonl, source_sha256=OD_JSONL_SHA256)
        if not audit["ok"]:
            raise ValueError("aggregate output audit failed; report not written")
        audit_record = {
            "schema": "od-detached-aggregate-audit-v1",
            "aggregate_only": True,
            "raw_text_or_ids_emitted": False,
            "report_file": destination.name,
            "report_sha256": expanded.sha256_bytes(report_bytes),
            "audit": audit,
        }
        audit_bytes = expanded.canonical_json_bytes(audit_record) + b"\n"
        audit_check = measure.aggregate_output_audit(
            {str(audit_destination): audit_bytes.decode("utf-8")},
            source_path=args.od_jsonl, source_sha256=OD_JSONL_SHA256)
        if not audit_check["ok"]:
            raise ValueError("detached audit failed its own output audit")
        expanded.write_bytes_atomic(destination, report_bytes)
        expanded.write_bytes_atomic(audit_destination, audit_bytes)
        print(json.dumps({
            "status": report.get("status"),
            "out": str(destination),
            "out_sha256": expanded.sha256_bytes(report_bytes),
            "audit_sha256": expanded.sha256_bytes(audit_bytes),
        }, indent=2))
        return 0 if report.get("status") == "PASS" else 2
    except (ValueError, KeyError, TypeError, RuntimeError, OSError,
            json.JSONDecodeError) as exc:
        print(f"DecisionBank pipeline failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
