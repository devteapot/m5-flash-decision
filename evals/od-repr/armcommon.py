#!/usr/bin/env python3
"""Shared helpers for the pod-oov representation-track arms (CPU-first race).

This file carries IDENTICAL content on every arm branch (rig/pod-oov,
rig/pod-oov-arm2) so each arm stays an independent, self-contained commit from
base e5970d2da47ca708ccb2edf9da335b0ca2e753f7 and the arms remain cleanly
mergeable in either order.

Discipline (standing rules):
  - OD text is eval-only; vocab/tokenizer training NEVER consumes OD text.
  - Aggregate-only reports: no raw tokens, rows, item IDs, or token strings.
  - Every input is SHA-pinned and verified fail-closed before use.
  - Lean exact-SHA records only; no frozen packets, no review chains.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import subprocess
from pathlib import Path

# ---------------------------------------------------------------------------
# Pins (all verified fail-closed before use)
# ---------------------------------------------------------------------------
BASE_COMMIT = "e5970d2da47ca708ccb2edf9da335b0ca2e753f7"
OD_JSONL_SHA256 = "78614972006c5e5efbbfc121ce31e15cf576ef6c0cdf24a229b33d34d2bfcda6"
OD_JSONL_PATH = Path(
    "/home/carlid/dev/m5-flash-decision/evals/phase0/.cache/"
    "ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe/opendecisions.jsonl")
TRAIN_VOCAB_SHA256 = "7622e1e37e30d1866d3b4536a9e6c6d796791856522789dac5a9407e5799bdac"
TRAIN_VOCAB_PATH = Path(
    "/home/carlid/dev/m5-rig/wt/od-data-3-d1/data/vocab.json")
# Surviving local copies of the same pinned vocab (the 2026-12-22 prune
# removed wt/od-data-3-d1 and later wt/od-data-3-d2; every candidate is
# SHA-verified fail-closed before use, so a stale path can never silently
# substitute different bytes). OD_REPR_TRAIN_VOCAB_PATH overrides the list.
TRAIN_VOCAB_CANDIDATE_PATHS = [
    TRAIN_VOCAB_PATH,
    Path("/home/carlid/dev/m5-rig/wt/od-data-3-d2/data/vocab.json"),
    Path("/home/carlid/dev/m5-rig/wt/od-perf/data/vocab.json"),
]


def resolve_train_vocab_path() -> Path:
    """First existing candidate (or the env override); SHA-verified by callers."""
    import os
    override = os.environ.get("OD_REPR_TRAIN_VOCAB_PATH")
    if override:
        return Path(override)
    for candidate in TRAIN_VOCAB_CANDIDATE_PATHS:
        if candidate.exists():
            return candidate
    return TRAIN_VOCAB_PATH  # primary; load_pinned_train_vocab fails closed
TRAIN_ROLE_IMAGE_SHA256 = "05480afe1612f4204386d5dae0e01135c4e5668c51a2c078413bc782725ec10a"
TRAIN_VOCAB_SIZE = 16384
# Published real-NL v2 producer manifest (external DecisionBank train split).
V2_MANIFEST_PATH = Path(
    "/home/carlid/dev/m5-rig/logs/realnl-training-v2-manifest.json")
V2_SOURCE_SHA256 = "44aa2a8d96f8eb68a61f7e52a2acaecb77669295ad6d62a83e447dc1c7e4e5a7"
V2_CANONICAL_ROWS_SHA256 = "5f7a37258d0bcd2d86e7e682bd5b0768edc190cb1e6abe350b87772f60403eaf"
V2_OD_REFERENCE_CANONICAL_SHA256 = "c923be041fff5e63bb13e51c7a466cf8ac3366559cd3b12f074848fbd78fe9a1"
V2_INPUT_ROWS = 72509
V2_MEMBERS = 25100
V2_SALT_USED = 21
V2_SPLIT_ROWS = {"train": 19580, "val": 2513, "test": 3007}
# Per-split base-token aggregates from the v2 manifest vocab coverage block
# (token_occurrences / unique_tokens), used as extraction cross-checks.
V2_SPLIT_TOKEN_AGGREGATES = {
    "train": (2246547, 37875),
    "val": (265658, 11354),
    "test": (278698, 11642),
}
DECISIONBANK_SHARD_DIR = Path(
    "/home/carlid/dev/m5-external-data/evals/decisionbank-measure/"
    ".cache/fbeee67758966fe78bfb008b28fc771924c0bc71/data/DecisionBank-260k")

K_MAX = 8
EVAL_T = 1024
SMALL_CELL = 5

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_HEX_GIT = re.compile(r"^[0-9a-f]{40}$")
_DYNAMIC_KEY_RE = re.compile(r"^[0-9]+$")

REPO = Path(__file__).resolve().parents[2]

# Shared label allowlist for aggregate-only string values. Arms extend this
# with their own labels via make_validator(extra_labels=...).
BASE_LABELS = {
    "all", "full", "feasible", "choice", "noul", "score",
    "train", "val", "test", "state", "instructions", "options",
    "PASS", "FAIL", "PASSfc", "baseline", "arm", "control",
    "aggregate_only", "raw_rows_ids_or_token_strings_in_report",
    "occurrence_oov", "unique_oov", "over_t1024", "k_out_of_range",
    "role_guard", "ascii_digits_or_dash_or_dot",
    "target_exceeds_ranked_vocab", "extract", "train", "probe",
    "arm1", "arm2", "numeric_spans", "subword", "identity",
    "serialization_proof", "fail_closed", "roundtrip", "control_ok",
    "old_under_new_rejected", "new_under_old_rejected",
    "prefix_identity_preserved", "special_ids_preserved",
    "numeric_value_ids_unchanged", "tokenizer_version_bound",
    "external_train_only", "od_eval_only", "deterministic",
    "greedy_longest_match", "merge_replay", "sentinel_aware",
    "word_level_baseline", "published_feasible_subset",
    "arm_native_feasible", "strict_T", "seq_len_growth",
    "producer expand_vocab id order (external train counts only)",
    "v2_manifest_cross_check", "vocab_rebuild_cross_check",
    "canonical_rows_cross_check", "shard_hash_cross_check",
    "code_hash_cross_check", "split_cross_check", "salt_cross_check",
    "coverage_aggregate_cross_check", "baseline_control_cross_check",
    "pool_probe_cross_check", "oov_probe_cross_check",
    "m5-checkpoint-identity-v1",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verified_bytes(path: Path, expected_sha: str, what: str) -> bytes:
    data = Path(path).read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected_sha:
        raise ValueError(f"{what} sha256 mismatch: got {actual}, pinned {expected_sha}")
    return data


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_format():
    return load_module("od_repr_format", REPO / "evals" / "od-adapter" / "format.py")


def load_gen():
    return load_module("od_repr_phase1_gen", REPO / "tasks" / "phase1" / "gen.py")


def load_probe():
    """The published od-readout probe (feasible filter + aggregate validator)."""
    return load_module("od_repr_readout_probe",
                       REPO / "evals" / "od-measure" / "od_readout_probe.py")


def load_producer():
    return load_module("od_repr_realnl_producer",
                       REPO / "evals" / "od-measure" / "realnl_training_producer.py")


def load_decisionbank():
    return load_module("od_repr_decisionbank",
                       REPO / "evals" / "od-measure" / "decisionbank_pipeline.py")


def code_sha() -> str:
    out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO),
                         capture_output=True, text=True, timeout=10)
    if out.returncode != 0:
        raise RuntimeError("git rev-parse HEAD failed: " + out.stderr)
    return out.stdout.strip()


def code_dirty() -> bool:
    out = subprocess.run(["git", "status", "--porcelain"], cwd=str(REPO),
                         capture_output=True, text=True, timeout=10)
    return bool(out.stdout.strip())


def small_cell(count):
    """measure.py convention: suppress cells < SMALL_CELL unless exactly 0."""
    return count if (count >= SMALL_CELL or count == 0) else None


def ratio(num, den):
    if num is None or den is None or not den:
        return None
    return num / den


def make_validator(schema_keys: set, extra_labels: set | None = None,
                   dynamic_key_re=_DYNAMIC_KEY_RE):
    """Fail-closed aggregate-only validator (od_readout_probe pattern).

    Token strings can appear neither as keys (schema allowlist + numeric
    dynamic keys) nor as values (label/hex allowlist), so no input token,
    item ID, or raw row can leak into a record.
    """
    labels = set(BASE_LABELS) | set(extra_labels or set())

    def validate(obj, path: str = "$"):
        if isinstance(obj, dict):
            for key, value in obj.items():
                if (not isinstance(key, str) or len(key) > 64
                        or (key not in schema_keys
                            and not dynamic_key_re.match(key))):
                    raise ValueError(f"non-schema key at {path}: {key!r}")
                validate(value, f"{path}.{key}")
        elif isinstance(obj, list):
            for i, value in enumerate(obj):
                validate(value, f"{path}[{i}]")
        elif isinstance(obj, str):
            if (obj not in labels and not _HEX64.match(obj)
                    and not _HEX_GIT.match(obj)):
                raise ValueError(f"non-aggregate string value at {path}")
        elif obj is None or isinstance(obj, (bool, int, float)):
            return
        else:
            raise ValueError(f"non-aggregate type at {path}: {type(obj).__name__}")

    return validate


def emit_record(result: dict, validate, out_path: Path | None,
                extra_meta: dict | None = None) -> dict:
    """Stamp aggregate-only provenance, validate fail-closed, write + return."""
    result = dict(result)
    result["aggregate_only"] = True
    result["raw_rows_ids_or_token_strings_in_report"] = False
    result["code_commit"] = code_sha()
    result["code_dirty"] = code_dirty()
    if extra_meta:
        result.update(extra_meta)
    validate(result)
    text = json.dumps(result, indent=1, sort_keys=True)
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    return result


def load_pinned_od_rows():
    """Verified pinned OD rows (eval-only input). Returns list of dicts.

    Text-mode line iteration exactly mirrors od_readout_probe.iter_od_rows:
    the pinned file contains U+2028 inside JSON string values, which
    str.splitlines() would wrongly split on (verified 2026-12-22).
    """
    verified_bytes(OD_JSONL_PATH, OD_JSONL_SHA256, "od jsonl")
    rows = []
    with open(OD_JSONL_PATH, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_pinned_train_vocab(fmt):
    """Verified pinned V=16384 external-train word vocab."""
    path = resolve_train_vocab_path()
    verified_bytes(path, TRAIN_VOCAB_SHA256, "train vocab")
    vocab = fmt.load_vocab_json(path)
    if len(vocab) != TRAIN_VOCAB_SIZE:
        raise ValueError(f"train vocab size {len(vocab)} != pinned {TRAIN_VOCAB_SIZE}")
    return vocab


def canonical_vocab_bytes(vocab: dict) -> bytes:
    """Canonical vocab.json bytes (producer form: json.dumps ensure_ascii=False)."""
    return json.dumps(vocab, ensure_ascii=False).encode("utf-8")


def vocab_sha256_of(vocab: dict) -> str:
    return hashlib.sha256(canonical_vocab_bytes(vocab)).hexdigest()


def check_pinned_vocab_canonical_form(fmt, vocab) -> None:
    """The pinned file bytes must equal the canonical re-serialization."""
    if vocab_sha256_of(vocab) != TRAIN_VOCAB_SHA256:
        raise ValueError("pinned train vocab is not in canonical producer form")


def role_image_for(vocab: dict, gen, k_max: int = K_MAX) -> dict:
    """Generator-owned role image for a vocab (mirrors C++ derive_roles)."""
    return gen.build_option_roles(vocab, k_max)
