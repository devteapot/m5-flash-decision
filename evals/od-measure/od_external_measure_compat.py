"""Lead-line compatibility wrapper for the external disjointness audit.

The incumbent measure.py remains unchanged. This module aliases its public
API and adds only the shingle/output-audit primitives required by the new
external DecisionBank pipeline.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load_base():
    path = HERE / "measure.py"
    spec = importlib.util.spec_from_file_location("od_external_measure_base", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = _load_base()

# Explicit aliases are also visible inside the added functions below.
PIN = base.PIN
JSONL = base.JSONL
JSONL_SHA256 = base.JSONL_SHA256
GENERIC_MAX = base.GENERIC_MAX
COMPONENT_CAP = base.COMPONENT_CAP
SPLIT_TOL_PP = base.SPLIT_TOL_PP
MAX_SALTS = base.MAX_SALTS
UnionFind = base.UnionFind
h128 = base.h128
norm = base.norm
options = base.options
row_parts = base.row_parts
state_text = base.state_text
tokenize = base.tokenize
sha256_file = base.sha256_file

VERBATIM_SHINGLE_TOKENS = 12
LONG_TEXT_MIN_CHARACTERS = 20


def __getattr__(name):
    """Delegate every other incumbent measurement attribute unchanged."""
    return getattr(base, name)


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, child in value.items():
            if isinstance(key, str):
                yield key
            yield from _strings(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _strings(child)


def _token_shingles(tokens):
    words = [token for token in tokens if token.isalpha()]
    width = VERBATIM_SHINGLE_TOKENS
    for start in range(len(words) - width + 1):
        yield h128(" ".join(words[start:start + width]))


def aggregate_output_audit(artifact_texts, rows=None, *, source_path=None,
                           source_sha256=None):
    """Scan artifact text for verbatim OD content and return counts only."""
    if not artifact_texts:
        raise ValueError("aggregate output audit requires at least one artifact")
    if source_path is not None and rows is not None:
        raise ValueError("pass either source_path or rows, not both")
    if source_path is not None:
        if source_sha256 is None:
            raise ValueError("source_path audit requires source_sha256")
        actual = sha256_file(source_path)
        if actual != source_sha256:
            raise RuntimeError(f"source jsonl sha256 mismatch: {actual}")
        records = []
        with open(source_path, "r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    raw_line = line.strip()
                    records.append((raw_line, json.loads(raw_line)))
        raw_line_mode = "original-source-lines"
    elif rows is None:
        actual = sha256_file(JSONL)
        if actual != JSONL_SHA256:
            raise RuntimeError(f"pinned jsonl sha256 mismatch: {actual}")
        records = []
        with open(JSONL, "r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    raw_line = line.strip()
                    records.append((raw_line, json.loads(raw_line)))
        raw_line_mode = "original-pinned-lines"
    else:
        records = [(json.dumps(row, sort_keys=True), row) for row in rows]
        raw_line_mode = "reserialized-legacy-rows"

    combined = "\n".join(artifact_texts.values())
    raw_line_matches = 0
    item_id_matches = 0
    group_id_matches = 0
    long_text_matches = 0
    source_shingles = set()
    for raw_line, row in records:
        if raw_line in combined:
            raw_line_matches += 1
        row_id = str(row.get("id", ""))
        if row_id and row_id in combined:
            item_id_matches += 1
        group_id = row.get("group")
        if group_id is not None and str(group_id) in combined:
            group_id_matches += 1
        state, instructions, option_lines, _ = row_parts(row)
        guard_texts = {state, instructions} | set(option_lines)
        for field in ("state", "question"):
            guard_texts.update(_strings(row.get(field)))
        for text in guard_texts:
            if len(text) >= LONG_TEXT_MIN_CHARACTERS and text in combined:
                long_text_matches += 1
            source_shingles.update(_token_shingles(tokenize(text)))

    shingle_matches = sum(
        1 for shingle in _token_shingles(tokenize(combined))
        if shingle in source_shingles
    )
    ok = not any((raw_line_matches, item_id_matches, group_id_matches,
                  long_text_matches, shingle_matches))
    return {
        "ok": ok,
        "rows_scanned": len(records),
        "raw_line_mode": raw_line_mode,
        "source_sha256_verified": source_path is not None or rows is None,
        "artifacts": sorted(artifact_texts),
        "raw_jsonl_row_matches": raw_line_matches,
        "raw_item_id_matches": item_id_matches,
        "raw_group_id_matches": group_id_matches,
        "raw_long_text_matches": long_text_matches,
        "verbatim_token_shingle_matches": shingle_matches,
        "long_text_min_characters": LONG_TEXT_MIN_CHARACTERS,
        "verbatim_shingle_tokens": VERBATIM_SHINGLE_TOKENS,
        "verbatim_shingle_token_filter": "unicode-isalpha",
        "raw_rows_included": False,
        "example_text_included": False,
        "method": (
            "Artifact text scanned against pinned raw JSONL lines, row/group "
            "IDs, dictionary keys and values, generated A1 option spans, and "
            "verbatim Unicode-isalpha token shingles; only aggregate match "
            "counts are emitted."
        ),
    }
