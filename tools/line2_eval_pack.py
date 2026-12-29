#!/usr/bin/env python3
"""line2_eval_pack.py — additive Line-2 LM eval-pack builder (CPU-only, eval-only).

Implements the pack condition of lead ruling `a730b5af…` (EVAL-T-RULING.md,
strict longest-row T=1683) with the lead-pinned fixture values of
LINE2-COLAB-ARGV.md SHA `14063416…` (fixture-correction source; the earlier
dc20553d/3a95f4c fixtures have ISSUES and are deliberately not referenced):

  - Full pack: all 2311 pinned rows in pinned order, no truncation, no
    feasible-set re-pinning, strict T=1683, 820400 predicted positions,
    132077 description positions, 161875 full-line positions, zero
    valid-region/description UNK (UNK token ID is 1; the valid-region UNK
    COUNT is 0 — distinct values, never conflated), max valid len 1683 at
    original zero-based row 825, token-array bytes 7778826 (= 2311*1683*2).
  - Probe pack (--probe-pack): the ruling's matched pad-invariance probe —
    union of all 75 over-T1024 rows plus pinned rows 0-31 (all 32 fit T1024;
    census-proven first 32 T1024-fitting rows), plus the unique longest row
    825 only if absent (it is already in the 75, so it is never duplicated).
    Expected union 107. Buildable at T1683 or T4096 only.
  - Exact four pack files ONLY: meta.json, byte-verbatim vocab.json,
    {split}_tokens.bin (uint16 LE, [N*T] PAD-right), {split}_len.bin
    (int32 LE, [N]). NO _k/_target/_outcome files, NO a1_pool_required field.
  - meta.json: max_seq_len == --eval-T, lm_mode_required=1, unk_token=1,
    pad_token=0, sep/decide/k_max/vocab_size from the Line-2 arm meta,
    option_roles copied VERBATIM from the Line-2 arm meta, vocab_sha256 and
    role_image_sha256 pins.
  - Fail-closed per row: exact manual-length build with expected-ID
    cross-check, base/reference/piece/intersection guards, span scorability,
    scoring-position validity, disjoint region-UNK accounting, then a rebuild
    at --eval-T with valid-prefix identity and PAD-right mapping checks. Any
    failure aborts BEFORE any file is written. No truncation mode exists.
  - Fail-closed T consistency: argv T, pack meta T, token-array T (derived
    from byte size), and max valid length must agree; real-mode full pack
    requires T == 1683 exactly, real-mode probe requires T in {1683, 4096}.
  - Reports and the probe row map are AGGREGATE-ONLY (no raw OD IDs, prose,
    prompts, option text, or token strings), written mode 0600 O_EXCL; pack
    dir mode 0700. Every report carries the ruling SHA, the fixture SHA, and
    the mandatory label LINE2_T1683_EXTRAPOLATION_DISCLOSED.
  - The probe row map (outside the pack dir) maps probe row -> original
    pack-row index, valid_len, over_T1024 flag, plus aggregate position
    counts derived from the map itself (never invented from the full-pack
    total), so its SHA can be pinned before any submission.
  - JSONL is read by newline iteration only (rig-jsonl-lint clean).

This tool NEVER submits, spends Modal, promotes, or publishes raw OD.
Expected emission bytes (9844817 = 17 + 12*820400 full; derived per probe map)
are the Colab runner's emission format: recorded here as pins/derived values
for cross-checking, but emission itself is produced and verified by the
runner, not by this pack builder.

Usage (real inputs; authorized CPU prep only, NO submit):
  python3 tools/line2_eval_pack.py --eval-T 1683 --out-dir <pack> --report <json>
  python3 tools/line2_eval_pack.py --eval-T 1683 --probe-pack \
      --out-dir <probe-pack> --row-map <rowmap.json> --report <json>
  python3 tools/line2_eval_pack.py --eval-T 4096 --probe-pack ... (T4096 arm)

Synthetic/host-test mode (no pin verification, no real OD):
  python3 tools/line2_eval_pack.py --synthetic --eval-T <T> --items <jsonl> \
      --vocab <vocab.json> --arm-meta <meta.json> --word-level \
      --out-dir <pack> --report <json> [--probe-pack --row-map <json> \
      --probe-first-pinned <k> --probe-trained-max-t <t>]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

# ---------------------------------------------------------------------------
# Lead pins: ruling, fixture, disclosure label, ruled T values
# ---------------------------------------------------------------------------
RULING_PATH = Path(
    "/home/carlid/dev/m5-rig/private/lead-line2-baseline-v1/EVAL-T-RULING.md")
RULING_SHA256 = "a730b5af5dc44980bb7adb45a5371bb21c12ada3d36d04e4b9f17beffbc8e080"
FIXTURE_PATH = Path(
    "/home/carlid/dev/m5-rig/private/lead-line2-baseline-v1/LINE2-COLAB-ARGV.md")
FIXTURE_SHA256 = "14063416fa6a9e8c8c57088a4a6dc13d55a87bb0881f7d31f31b02fedf17021c"
DISCLOSURE_LABEL = "LINE2_T1683_EXTRAPOLATION_DISCLOSED"
RULED_EVAL_T = 1683          # strict longest-row T selected by the ruling
TRAINED_MAX_T = 1024         # Line-2 trained max sequence length
PROBE_ALT_T = 4096           # matched pad-invariance probe alternative T
PROBE_FIRST_PINNED_ROWS = 32  # first 32 pinned rows == first 32 T1024-fitting
DEFAULT_SPLIT = "odreal"

# Runner-argv context pins recorded for traceability (NOT pack-build inputs;
# the pack build is deterministic and seed-independent).
EVAL_RUN_CONTEXT = {
    "architecture": "d256/H8/L4/ff1024",
    "d_model": 256,
    "n_heads": 8,
    "n_layers": 4,
    "d_ff": 1024,
    "batch_size": 1,
    "compute_dtype": "fp32",
    "lm_mode": 1,
    "seed": 42,
}

# Colab runner emission format pins (runner-side; recorded for cross-check).
EMISSION_HEADER_BYTES = 17
EMISSION_BYTES_PER_POSITION = 12
EMISSION_BYTES_FORMULA = "17 + 12*predicted_positions"
EXPECTED_EMISSION_BYTES_FULL = 9844817  # 17 + 12*820400

# ---------------------------------------------------------------------------
# Identity pins (Line-2 arm + inputs), from the census/ruling/fixture
# ---------------------------------------------------------------------------
TOKENIZER_PATH = Path("/home/carlid/dev/m5-rig/wt/pod-vocab-scale/tools/nl_tokenizer.py")
TOKENIZER_SHA256 = "27f45e0d171a3bc4d7de115dc02edefc885ccd035357b217725a767bc6d7f7d8"
VOCAB_PATH = Path(
    "/home/carlid/dev/m5-rig/private/pod-vocab-scale-evidence/line2-rebuild-0840929"
    "/pack/train-shard-000/vocab.json")
VOCAB_SHA256 = "8de92ce4084636343f00ab5cf9bc14a0c7e11207c815b1848a785a4ef851ab01"
ARM_META_PATH = Path(
    "/home/carlid/dev/m5-rig/private/pod-vocab-scale-evidence/line2-rebuild-0840929"
    "/pack/train-shard-000/meta.json")
ARM_META_SHA256 = "b984d0c12c4bd2486c044a954b8dce228eda279e48e601e4d9fef59a6cc0bf9d"
ROLE_IMAGE_SHA256 = "4e75dbd0d426091ceedcb1c06b8172588dc9ea6571b0d92525792f40966568a6"
COLLECTION_PATH = Path(
    "/home/carlid/dev/m5-rig/private/lead-line2-baseline-v1/collection-efae26ab.json")
COLLECTION_SHA256 = "4a7ff1e7b5c1711537776130ccb9910fa1644288cee29697770aee6fd478e419"
CHECKPOINT_PATH = Path(
    "/home/carlid/dev/m5-rig/private/lead-line2-baseline-v1/line2-baseline-fp16-seed42.bin")
CHECKPOINT_SHA256 = "cb2baa4f662df03880330e95387da759f5a22cd82c055998645fd07e079c97c8"
CHECKPOINT_IDENTITY = "09d16da0c85cdca7ab0209debe380af556017991a5550d9cddb7c2d9461212d4"
CHECKPOINT_NUM_PARAMS = 12096768
CHECKPOINT_PAYLOAD_BYTES = 48387072
CHECKPOINT_FILE_BYTES = 48387164
SOURCE_PATH = Path(
    "/home/carlid/dev/m5-flash-decision/evals/phase0/.cache"
    "/ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe/opendecisions.jsonl")
SOURCE_SHA256 = "78614972006c5e5efbbfc121ce31e15cf576ef6c0cdf24a229b33d34d2bfcda6"
PINNED_PATH = Path(
    "/mnt/ssd/m5-datasets/od-eval-runs-scale01-20261223"
    "/scale01-t-seed42-0ff87bca/position_probs.jsonl")
PINNED_FILE_SHA256 = "91d0667f2d9af6ab48f89e1fc57cffaa875225e4bc11cd393bb97a1b9384bdfe"
PINNED_ID_LIST_SHA256 = "8476c2a6664ace7fc9b1ca364cd364bfee1e3a6d72e43810a40ee74a494de89e"
FORMAT_FILE_SHA256 = {
    "format.py": "f043c57c35a1433f4a6386d6f337deb346d8505bc0330ed07b052d197ff11a9e",
    "format_nl1.py": "5c6c70fec62dff04eb837126cb738e3c9545ef4302742965e6a76441f29ea2e4",
    "adapter.py": "d132442dffd06a52dac3adaf489e10e40356cfb45eb93fccecbd3c6eecf4c42d",
}
EXPECTED_VOCAB_SIZE = 16510
EXPECTED_K_MAX = 8
EXPECTED_PAD_ID = 0
EXPECTED_UNK_ID = 1
EXPECTED_CLS_ID = 2
EXPECTED_SEP_ID = 3
EXPECTED_DECIDE_ID = 4

# Ruled full-population expectations (census e4b03648… + addendum 2aa38a77…
# + fixture 14063416…). Verified fail-closed on every real-OD build.
EXPECTED_FULL_POPULATION = {
    "rows": 2311,
    "valid_tokens": 822711,
    "predicted_positions": 820400,
    "description_positions": 132077,
    "full_line_positions": 161875,
    "max_valid_len": 1683,
    "max_valid_len_original_row_index": 825,
    "max_valid_len_unique": True,
    "unk_valid_region_tokens": 0,
    "unk_description_gold_tokens": 0,
    "over_T1024_rows": 75,
    "beyond_T1024_valid_token_positions": 12386,
    "beyond_valid_position_index_min": 1024,
    "beyond_valid_position_index_max": 1682,
    "first_pinned_max_valid_len": 247,
    "first_pinned_over_T1024_count": 0,
}
EXPECTED_TOKEN_ARRAY_BYTES_FULL = 7778826  # 2311 * 1683 * 2
EXPECTED_PROBE_SELECTION = {
    "over_T1024_rows": 75,
    "first_pinned_rows": 32,
    "first_pinned_over_T1024_count": 0,
    "first_pinned_max_valid_len": 247,
    "union_rows": 107,
    "longest_original_row_index": 825,
    "longest_added": False,  # row 825 is already inside the 75 over-T1024 rows
}

SCHEMA_REPORT = "pod-vocab-scale-line2-eval-pack-v1"
SCHEMA_ROW_MAP = "pod-vocab-scale-line2-probe-row-map-v1"


class PackBuildError(Exception):
    """Fail-closed build abort.

    Messages are aggregate-only by construction: fixed category labels, row
    indices, and numeric counts only — never raw OD IDs, prose, prompts,
    option text, or token strings.
    """

    def __init__(self, category: str, row_index: int | None = None,
                 detail: str | None = None):
        self.category = category
        self.row_index = row_index
        message = f"PACK_BUILD_ABORT category={category}"
        if row_index is not None:
            message += f" row_index={row_index}"
        if detail is not None:
            message += f" detail={detail}"
        super().__init__(message)


# ---------------------------------------------------------------------------
# Hashing / JSONL / pin helpers
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_texts(texts) -> str:
    return hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    """Newline JSONL iteration only; never splitlines() (U+2028/U+2029 safe)."""
    rows = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def require_sha(path: Path, expected: str, label: str) -> None:
    path = Path(path)
    if not path.is_file():
        raise PackBuildError("missing_input", detail=f"{label}")
    got = sha256_file(path)
    if got != expected:
        raise PackBuildError("pin_sha_mismatch", detail=f"{label}")


def checkpoint_identity(role_sha: str, vocab_sha: str) -> str:
    return hashlib.sha256(
        ("m5-checkpoint-identity-v1\n" + role_sha + "\n" + vocab_sha).encode()
    ).hexdigest()


def read_checkpoint_header(path: Path) -> dict:
    with Path(path).open("rb") as fh:
        header = fh.read(92)
    if len(header) != 92 or header[:8] != b"M5CKPT1\x00":
        raise PackBuildError("checkpoint_header_mismatch")
    header_len = struct.unpack_from("<I", header, 8)[0]
    identity = header[12:76].decode("ascii")
    num_params = struct.unpack_from("<Q", header, 76)[0]
    payload_bytes = struct.unpack_from("<Q", header, 84)[0]
    if header_len != 64:
        raise PackBuildError("checkpoint_header_length_mismatch")
    return {
        "identity_sha256": identity,
        "num_params": num_params,
        "payload_bytes": payload_bytes,
        "file_bytes": Path(path).stat().st_size,
    }


def write_file_600_oxcl(path: Path, data: bytes) -> str:
    """Write bytes mode 0600 with O_EXCL; return the SHA-256 of the bytes."""
    path = Path(path)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        raise PackBuildError("output_exists_O_EXCL", detail=f"path={path}")
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.chmod(path, 0o600)
    return hashlib.sha256(data).hexdigest()


def write_json_600_oxcl(path: Path, obj: dict) -> str:
    data = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return write_file_600_oxcl(path, data)


# ---------------------------------------------------------------------------
# Span / position helpers (same semantics as the census and old builder)
# ---------------------------------------------------------------------------

def span_scorability(item: dict, ids: list[int], valid_len: int,
                     spans: list[list[int]], pad_id: int) -> tuple[bool, str | None]:
    if len(spans) != len(item["labels"]):
        return False, "count_ne_labels"
    for ds, de in spans:
        if de - ds < 1:
            return False, "empty_span"
        if ds - 1 < 0 or de - 2 > valid_len - 2:
            return False, "out_of_range"
        for t in range(ds - 1, de - 1):
            if ids[t + 1] == pad_id:
                return False, "pad_gold"
    return True, None


def scoring_positions(span: list[int], valid_len: int) -> list[int]:
    ds, de = span
    if not (0 <= ds < de <= valid_len) or de - ds < 1:
        raise ValueError("invalid scoring span")
    positions = list(range(ds - 1, de - 1))
    if not positions or positions[0] < 0 or positions[-1] > valid_len - 2:
        raise ValueError("scoring positions outside predictable range")
    return positions


def length_stats(values: list[int]) -> dict:
    if not values:
        return {"n": 0}
    ordered = sorted(values)

    def pct(q: float) -> int:
        return ordered[min(len(ordered) - 1, int(q * len(ordered)))]

    return {
        "n": len(values),
        "min": min(values),
        "max": max(values),
        "mean": sum(values) / len(values),
        "p50": pct(0.50),
        "p99": pct(0.99),
    }


# ---------------------------------------------------------------------------
# Row construction (fail-closed; fmt/fnl/tok injected for testability)
# ---------------------------------------------------------------------------

def encode_regions(item: dict, fmt, tok) -> dict:
    """Manual exact-length region build with expected-ID cross-check.

    Disjoint regions: state / instructions / option_id / option_colon /
    option_description. Returns the expected full A1 ID sequence and its
    manual length; no truncation anywhere.
    """
    state_ids = list(tok.encode_text(fmt.state_text(item["state"])))
    instruction_ids = list(tok.encode_text(str(item["question"]["instructions"])))
    regions = {
        "state": state_ids,
        "instructions": instruction_ids,
        "option_id": [],
        "option_colon": [],
        "option_description": [],
    }
    option_lines = []
    for opt in fmt.options(item["question"]):
        prefix = f"{opt['id']}: "
        if not opt["description"].startswith(prefix):
            raise ValueError("option prefix mismatch")
        description_text = opt["description"][len(prefix):]
        line_ids = list(tok.encode_text(opt["description"]))
        id_ids = list(tok.encode_text(str(opt["id"])))
        description_ids = list(tok.encode_text(description_text))
        if len(line_ids) != len(id_ids) + 1 + len(description_ids):
            raise ValueError("option region decomposition mismatch")
        colon_id = line_ids[len(id_ids)]
        if line_ids != id_ids + [colon_id] + description_ids:
            raise ValueError("option region byte mismatch")
        regions["option_id"].extend(id_ids)
        regions["option_colon"].append(colon_id)
        regions["option_description"].extend(description_ids)
        option_lines.append(line_ids)
    expected = [fmt.CLS_ID, *state_ids, fmt.SEP_ID, *instruction_ids, fmt.SEP_ID]
    for line_ids in option_lines:
        expected.extend(line_ids)
        expected.append(fmt.SEP_ID)
    expected.append(fmt.DECIDE_ID)
    return {"regions": regions, "expected_ids": expected,
            "manual_len": len(expected)}


def unk_by_region(regions: dict[str, list[int]], unk_id: int) -> dict:
    return {
        name: {"tokens": len(ids), "unk": sum(t == unk_id for t in ids)}
        for name, ids in sorted(regions.items())
    }


def build_full_row_record(item: dict, index: int, fmt, fnl, tok, roles: dict,
                          unk_id: int, pad_id: int) -> dict:
    """Phase-1 exact manual-length row build. Fail-closed on ANY defect.

    Returns an aggregate-safe record (no raw IDs/text retained beyond what
    the caller already holds): valid ids, valid_len, spans, and counts.
    """
    try:
        encoded = encode_regions(item, fmt, tok)
    except (ValueError, KeyError, TypeError):
        raise PackBuildError("encode_or_region_error", row_index=index)
    manual_len = encoded["manual_len"]
    if manual_len > fmt.MAX_SEQ_LEN_LIMIT:
        raise PackBuildError("over_formatter_limit", row_index=index)
    try:
        fnl.validate_state_guard(item, tok)
    except ValueError:
        raise PackBuildError("base_guard_reject", row_index=index)
    try:
        reference_ok = bool(fnl.reference_row_mask(item, tok, roles))
    except ValueError:
        raise PackBuildError("reference_guard_error", row_index=index)
    if not reference_ok:
        raise PackBuildError("reference_guard_reject", row_index=index)
    try:
        ids, valid_len = fnl.format_a1_row(item, tok, manual_len)
    except ValueError:
        raise PackBuildError("full_row_build_error", row_index=index)
    if valid_len != manual_len or ids[:valid_len] != encoded["expected_ids"]:
        raise PackBuildError("builder_manual_mismatch", row_index=index)
    valid_ids = list(ids[:valid_len])
    try:
        fnl.validate_piece_spans(valid_ids, valid_len, roles)
    except ValueError:
        raise PackBuildError("piece_guard_reject", row_index=index)
    try:
        intersection_ok = bool(
            fnl.intersection_row_mask(item, tok, valid_ids, valid_len, roles))
    except ValueError:
        raise PackBuildError("intersection_guard_error", row_index=index)
    if not intersection_ok:
        raise PackBuildError("intersection_guard_reject", row_index=index)
    try:
        spans = fnl.a1_option_spans(item, tok, valid_ids, valid_len, roles)
    except ValueError:
        raise PackBuildError("span_extract_error", row_index=index)
    description_spans = [list(s["description_span"]) for s in spans]
    full_line_spans = [list(s["line_span"]) for s in spans]
    ok, category = span_scorability(
        item, valid_ids, valid_len, description_spans, pad_id)
    if not ok:
        raise PackBuildError(f"span_not_scorable_{category}", row_index=index)
    try:
        for span in description_spans:
            scoring_positions(span, valid_len)
        for span in full_line_spans:
            scoring_positions(span, valid_len)
    except ValueError:
        raise PackBuildError("scoring_position_error", row_index=index)
    k = len(fmt.options(item["question"]))
    if not (1 <= k <= fmt.K_MAX):
        raise PackBuildError("k_bounds", row_index=index)
    if len(spans) != k:
        raise PackBuildError("span_count_mismatch", row_index=index)
    unk_valid = sum(t == unk_id for t in valid_ids)
    description_unk = sum(
        valid_ids[ds:de].count(unk_id) for ds, de in description_spans)
    region_unk = sum(
        v["unk"] for v in unk_by_region(encoded["regions"], unk_id).values())
    if region_unk != unk_valid:
        raise PackBuildError("region_unk_accounting_mismatch", row_index=index)
    # Ruling requires ZERO valid-region and description-gold UNK. UNK token
    # ID is 1; the UNK COUNT must be 0 — distinct values, never conflated.
    if description_unk:
        raise PackBuildError("unk_description_gold", row_index=index)
    if unk_valid:
        raise PackBuildError("unk_valid_region", row_index=index)
    return {
        "index": index,
        "valid_len": valid_len,
        "ids": valid_ids,
        "description_spans": description_spans,
        "full_line_spans": full_line_spans,
        "description_positions": sum(de - ds for ds, de in description_spans),
        "full_line_positions": sum(de - ds for ds, de in full_line_spans),
        "unk_valid": unk_valid,
        "description_unk": description_unk,
        "qtype": item["question"]["type"],
    }


def emit_row_at_t(record: dict, item: dict, eval_t: int, fmt, fnl, tok,
                  pad_id: int) -> list[int]:
    """Phase-2 rebuild at eval_t with mapping checks; returns a padded row of
    exactly eval_t tokens (uint16 range checked at pack time). Strict: any
    over-T row aborts; no truncation exists."""
    index = record["index"]
    valid_len = record["valid_len"]
    if valid_len > eval_t:
        raise PackBuildError("over_T_strict", row_index=index)
    try:
        ids, rebuilt_len = fnl.format_a1_row(item, tok, eval_t)
    except ValueError:
        raise PackBuildError("emit_build_error", row_index=index)
    if rebuilt_len != valid_len or list(ids[:valid_len]) != record["ids"]:
        raise PackBuildError("mapping_mismatch", row_index=index)
    if any(t != pad_id for t in ids[valid_len:]):
        raise PackBuildError("mapping_pad_right_mismatch", row_index=index)
    if len(ids) != eval_t:
        raise PackBuildError("row_width_mismatch", row_index=index)
    return list(ids)


# ---------------------------------------------------------------------------
# Aggregates, expectations, probe selection
# ---------------------------------------------------------------------------

def population_aggregates(records: list[dict], *, trained_max_t: int,
                          first_pinned: int) -> dict:
    lens = [r["valid_len"] for r in records]
    # Original pack-row indices (records carry their pinned-order index); for
    # the full population these equal the enumerate positions.
    idxs = [r.get("index", i) for i, r in enumerate(records)]
    max_len = max(lens) if lens else 0
    longest = [idxs[i] for i, l in enumerate(lens) if l == max_len]
    over = [idxs[i] for i, l in enumerate(lens) if l > trained_max_t]
    first = idxs[:first_pinned]
    return {
        "rows": len(records),
        "valid_tokens": sum(lens),
        "predicted_positions": sum(l - 1 for l in lens),
        "description_positions": sum(r["description_positions"] for r in records),
        "full_line_positions": sum(r["full_line_positions"] for r in records),
        "max_valid_len": max_len,
        "max_valid_len_original_row_index": longest[0] if len(longest) == 1 else None,
        "max_valid_len_unique": len(longest) == 1,
        "unk_valid_region_tokens": sum(r["unk_valid"] for r in records),
        "unk_description_gold_tokens": sum(r["description_unk"] for r in records),
        "over_T1024_rows": len(over),
        "beyond_T1024_valid_token_positions": sum(
            l - trained_max_t for l in lens if l > trained_max_t),
        "beyond_valid_position_index_min": trained_max_t if over else None,
        "beyond_valid_position_index_max": (max_len - 1) if over else None,
        "first_pinned_max_valid_len": max(
            (lens[i] for i in first), default=None),
        "first_pinned_over_T1024_count": sum(
            1 for i in first if lens[i] > trained_max_t),
    }


def verify_expectations(aggregates: dict, expected: dict, label: str) -> None:
    """Fail closed on ANY mismatch vs lead-pinned aggregate expectations."""
    for key, want in sorted(expected.items()):
        got = aggregates.get(key)
        if got != want:
            raise PackBuildError(
                f"{label}_expectation_mismatch",
                detail=f"{key} got={got} want={want}")


def select_probe_indices(valid_lens: list[int], *, trained_max_t: int,
                         first_pinned: int, expected: dict | None = None) -> dict:
    """Ruling probe selection: union of all over-T1024 rows, the first
    `first_pinned` pinned rows (census-proven first T1024-fitting rows), and
    the unique longest row only if absent. Fail-closed on overlap between the
    first-pinned set and the over-T set, on a non-unique longest row, on
    duplicate indices, and on any pinned expectation mismatch."""
    n = len(valid_lens)
    if first_pinned < 1 or first_pinned > n:
        raise PackBuildError("probe_first_pinned_out_of_range",
                             detail=f"first_pinned={first_pinned} rows={n}")
    over = [i for i, l in enumerate(valid_lens) if l > trained_max_t]
    first = list(range(first_pinned))
    overlap = sorted(set(over) & set(first))
    if overlap:
        raise PackBuildError("probe_first_pinned_over_T_overlap",
                             detail=f"count={len(overlap)}")
    max_len = max(valid_lens)
    longest = [i for i, l in enumerate(valid_lens) if l == max_len]
    if len(longest) != 1:
        raise PackBuildError("probe_longest_not_unique",
                             detail=f"count={len(longest)}")
    longest_index = longest[0]
    union_set = set(over) | set(first) | {longest_index}
    indices = sorted(union_set)
    if len(indices) != len(union_set):
        raise PackBuildError("probe_duplicate_indices")
    longest_added = longest_index not in (set(over) | set(first))
    result = {
        "indices": indices,
        "over_T1024": over,
        "first_pinned": first,
        "longest_index": longest_index,
        "longest_added": longest_added,
        "trained_max_t": trained_max_t,
        "first_pinned_count": first_pinned,
        "first_pinned_max_valid_len": max(valid_lens[i] for i in first),
        "first_pinned_over_T1024_count": sum(
            1 for i in first if valid_lens[i] > trained_max_t),
    }
    if expected:
        checks = {
            "over_T1024_rows": len(over),
            "first_pinned_rows": first_pinned,
            "first_pinned_over_T1024_count": result["first_pinned_over_T1024_count"],
            "first_pinned_max_valid_len": result["first_pinned_max_valid_len"],
            "union_rows": len(indices),
            "longest_original_row_index": longest_index,
            "longest_added": longest_added,
        }
        verify_expectations(checks, expected, "probe_selection")
    return result


# ---------------------------------------------------------------------------
# Pack meta / pack dir write + verify
# ---------------------------------------------------------------------------

def build_pack_meta(arm_meta: dict, *, vocab_sha256: str,
                    role_image_sha256: str, eval_t: int, num_examples: int,
                    split: str) -> dict:
    """Exact LM-pack meta contract. option_roles is copied VERBATIM from the
    Line-2 arm meta (deep copy via JSON round-trip). NO a1_pool_required."""
    if "option_roles" not in arm_meta:
        raise PackBuildError("arm_meta_missing_option_roles")
    roles_verbatim = json.loads(json.dumps(arm_meta["option_roles"]))
    meta = {
        "vocab_size": arm_meta.get("vocab_size"),
        "max_seq_len": eval_t,
        "k_max": arm_meta.get("k_max"),
        "pad_token": arm_meta.get("pad_token", arm_meta.get("pad_id", 0)),
        "sep_token": arm_meta.get("sep_token", arm_meta.get("sep_id", 3)),
        "decide_token": arm_meta.get("decide_token", arm_meta.get("decide_id", 4)),
        "unk_token": arm_meta.get("unk_token", arm_meta.get("unk_id", 1)),
        "lm_mode_required": 1,
        "option_roles": roles_verbatim,
        "vocab_sha256": vocab_sha256,
        "role_image_sha256": role_image_sha256,
        "num_examples": num_examples,
        "split": split,
    }
    if "a1_pool_required" in meta:
        raise PackBuildError("a1_pool_required_forbidden")
    return meta


def write_pack_dir(out_dir: Path, *, split: str, meta: dict,
                   vocab_bytes: bytes, padded_rows: list[list[int]],
                   valid_lens: list[int], eval_t: int) -> dict:
    """Write EXACTLY four files, mode 0600 O_EXCL, dir mode 0700."""
    out = Path(out_dir)
    if out.exists() and not out.is_dir():
        raise PackBuildError("out_dir_not_a_directory", detail=f"path={out}")
    out.mkdir(parents=True, exist_ok=True)
    existing = sorted(os.listdir(out))
    if existing:
        raise PackBuildError("out_dir_not_empty", detail=f"entries={len(existing)}")
    os.chmod(out, 0o700)
    n = len(padded_rows)
    if len(valid_lens) != n:
        raise PackBuildError("row_len_count_mismatch")
    tokens_buf = bytearray()
    for i, row in enumerate(padded_rows):
        if len(row) != eval_t:
            raise PackBuildError("row_width_mismatch", row_index=i)
        if any(t < 0 or t > 0xFFFF for t in row):
            raise PackBuildError("token_id_out_of_uint16", row_index=i)
        tokens_buf += struct.pack(f"<{eval_t}H", *row)
    len_buf = struct.pack(f"<{n}i", *valid_lens)
    meta_bytes = (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode("utf-8")
    write_file_600_oxcl(out / "meta.json", meta_bytes)
    write_file_600_oxcl(out / "vocab.json", vocab_bytes)
    write_file_600_oxcl(out / f"{split}_tokens.bin", bytes(tokens_buf))
    write_file_600_oxcl(out / f"{split}_len.bin", len_buf)
    return {f: sha256_file(out / f) for f in sorted(os.listdir(out))}


def verify_pack_dir(out_dir: Path, *, split: str, eval_t: int,
                    num_examples: int, vocab_bytes: bytes, pad_id: int,
                    meta: dict) -> dict:
    """Post-write fail-closed integrity gate: exact file set, meta T == argv
    T, token-array T (from byte size) == argv T, max valid length <= argv T,
    byte-verbatim vocab, PAD-right on every row."""
    out = Path(out_dir)
    expected_files = sorted(
        ["meta.json", "vocab.json", f"{split}_tokens.bin", f"{split}_len.bin"])
    found = sorted(os.listdir(out))
    if found != expected_files:
        raise PackBuildError("pack_file_set_mismatch",
                             detail=f"found={len(found)} want=4")
    meta_on_disk = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    if meta_on_disk != meta:
        raise PackBuildError("meta_roundtrip_mismatch")
    if meta_on_disk.get("max_seq_len") != eval_t:
        raise PackBuildError("meta_T_mismatch")
    if meta_on_disk.get("lm_mode_required") != 1:
        raise PackBuildError("meta_lm_mode_required_mismatch")
    if "a1_pool_required" in meta_on_disk:
        raise PackBuildError("a1_pool_required_forbidden")
    if (out / "vocab.json").read_bytes() != vocab_bytes:
        raise PackBuildError("vocab_not_byte_verbatim")
    tokens_bytes = (out / f"{split}_tokens.bin").read_bytes()
    if len(tokens_bytes) != num_examples * eval_t * 2:
        raise PackBuildError("token_array_T_mismatch",
                             detail=f"bytes={len(tokens_bytes)}")
    len_bytes = (out / f"{split}_len.bin").read_bytes()
    if len(len_bytes) != num_examples * 4:
        raise PackBuildError("len_array_size_mismatch",
                             detail=f"bytes={len(len_bytes)}")
    lens = list(struct.unpack(f"<{num_examples}i", len_bytes))
    for i, l in enumerate(lens):
        if not (1 <= l <= eval_t):
            raise PackBuildError("len_out_of_range", row_index=i)
    tokens = struct.unpack(f"<{num_examples * eval_t}H", tokens_bytes)
    for i, l in enumerate(lens):
        row = tokens[i * eval_t:(i + 1) * eval_t]
        if any(t != pad_id for t in row[l:]):
            raise PackBuildError("pad_right_violation", row_index=i)
    return {
        "files": found,
        "lens": lens,
        "token_array_bytes": len(tokens_bytes),
        "max_valid_len_on_disk": max(lens) if lens else 0,
    }


# ---------------------------------------------------------------------------
# Probe row map (aggregate-only; outside the pack dir)
# ---------------------------------------------------------------------------

def build_row_map(selection: dict, records: list[dict], *, eval_t: int,
                  trained_max_t: int) -> dict:
    """probe row -> original pack-row index, valid_len, over_T1024 flag.
    NO raw OD IDs. Position counts are derived from this map's own rows."""
    rows = []
    for probe_row, orig in enumerate(selection["indices"]):
        rec = records[orig]
        rows.append({
            "probe_row": probe_row,
            "original_row_index": orig,
            "valid_len": rec["valid_len"],
            "over_T1024": rec["valid_len"] > trained_max_t,
        })
    predicted = sum(r["valid_len"] - 1 for r in rows)
    return {
        "schema": SCHEMA_ROW_MAP,
        "aggregate_only": True,
        "raw_od_ids_prose_prompts_option_text_or_token_strings_in_row_map": False,
        "label": DISCLOSURE_LABEL,
        "ruling_sha256": RULING_SHA256,
        "fixture_sha256": FIXTURE_SHA256,
        "eval_T": eval_t,
        "trained_max_T": trained_max_t,
        "row_count": len(rows),
        "over_T1024_row_count": sum(1 for r in rows if r["over_T1024"]),
        "first_pinned_row_count": selection["first_pinned_count"],
        "longest_original_row_index": selection["longest_index"],
        "longest_row_added_by_selection": selection["longest_added"],
        "valid_tokens": sum(r["valid_len"] for r in rows),
        "predicted_positions": predicted,
        "description_positions": sum(
            records[r["original_row_index"]]["description_positions"] for r in rows),
        "full_line_positions": sum(
            records[r["original_row_index"]]["full_line_positions"] for r in rows),
        "beyond_T1024_valid_token_positions": sum(
            max(0, r["valid_len"] - trained_max_t) for r in rows),
        "emission_bytes_formula": EMISSION_BYTES_FORMULA,
        "expected_emission_bytes_derived": (
            EMISSION_HEADER_BYTES + EMISSION_BYTES_PER_POSITION * predicted),
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Formatter loading / eval-T validation
# ---------------------------------------------------------------------------

def load_formatter(formatter_worktree: Path, *, verify_pins: bool):
    """Import format.py / format_nl1.py from <worktree>/evals/od-adapter."""
    adapter_dir = Path(formatter_worktree) / "evals" / "od-adapter"
    if verify_pins:
        for name, expected in sorted(FORMAT_FILE_SHA256.items()):
            require_sha(adapter_dir / name, expected, f"formatter {name}")
    sys.path.insert(0, str(adapter_dir))
    try:
        import format as fmt
        import format_nl1 as fnl
    finally:
        try:
            sys.path.remove(str(adapter_dir))
        except ValueError:
            pass
    return fmt, fnl, adapter_dir


def validate_eval_t(eval_t: int, *, probe_pack: bool, synthetic: bool) -> int:
    """Fail-closed argv-T gate. Real full pack: exactly the ruled 1683. Real
    probe: 1683 or 4096 only. Synthetic: any formatter-representable T."""
    if isinstance(eval_t, bool) or not isinstance(eval_t, int):
        raise PackBuildError("eval_T_not_int")
    if synthetic:
        if not (1 <= eval_t <= 65535):
            raise PackBuildError("eval_T_out_of_range",
                                 detail=f"eval_T={eval_t}")
        return eval_t
    if probe_pack:
        if eval_t not in (RULED_EVAL_T, PROBE_ALT_T):
            raise PackBuildError("probe_eval_T_not_ruled",
                                 detail=f"eval_T={eval_t}")
        return eval_t
    if eval_t != RULED_EVAL_T:
        raise PackBuildError("full_pack_eval_T_not_ruled",
                             detail=f"eval_T={eval_t} want={RULED_EVAL_T}")
    return eval_t


def git_head_or_none(worktree: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(worktree), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Real-input pin verification and pinned item selection
# ---------------------------------------------------------------------------

def verify_real_pins(args) -> dict:
    """Verify every lead-pinned input SHA fail-closed. Returns an identity
    dict of verified values for the report."""
    require_sha(RULING_PATH, RULING_SHA256, "eval-T ruling")
    require_sha(FIXTURE_PATH, FIXTURE_SHA256, "colab-argv fixture")
    require_sha(Path(args.tokenizer), TOKENIZER_SHA256, "tokenizer")
    require_sha(Path(args.vocab), VOCAB_SHA256, "Line-2 vocab")
    require_sha(Path(args.arm_meta), ARM_META_SHA256, "Line-2 arm meta")
    require_sha(Path(args.collection), COLLECTION_SHA256, "lead collection")
    require_sha(Path(args.checkpoint), CHECKPOINT_SHA256, "Line-2 checkpoint")
    require_sha(Path(args.source), SOURCE_SHA256, "OD source")
    require_sha(Path(args.pinned), PINNED_FILE_SHA256, "pinned subset file")
    header = read_checkpoint_header(Path(args.checkpoint))
    derived_identity = checkpoint_identity(ROLE_IMAGE_SHA256, VOCAB_SHA256)
    if (header["identity_sha256"] != CHECKPOINT_IDENTITY
            or derived_identity != CHECKPOINT_IDENTITY
            or header["num_params"] != CHECKPOINT_NUM_PARAMS
            or header["payload_bytes"] != CHECKPOINT_PAYLOAD_BYTES
            or header["file_bytes"] != CHECKPOINT_FILE_BYTES
            or header["file_bytes"] != header["payload_bytes"] + 92):
        raise PackBuildError("checkpoint_identity_mismatch")
    return {
        "ruling_sha256": RULING_SHA256,
        "fixture_sha256": FIXTURE_SHA256,
        "tokenizer_sha256": TOKENIZER_SHA256,
        "vocab_sha256": VOCAB_SHA256,
        "arm_meta_sha256": ARM_META_SHA256,
        "role_image_sha256": ROLE_IMAGE_SHA256,
        "collection_sha256": COLLECTION_SHA256,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "checkpoint_identity_sha256": header["identity_sha256"],
        "checkpoint_num_params": header["num_params"],
        "checkpoint_payload_bytes": header["payload_bytes"],
        "checkpoint_file_bytes": header["file_bytes"],
        "source_sha256": SOURCE_SHA256,
        "pinned_file_sha256": PINNED_FILE_SHA256,
        "pinned_id_list_sha256": PINNED_ID_LIST_SHA256,
        "format_file_sha256": dict(sorted(FORMAT_FILE_SHA256.items())),
    }


def select_pinned_items(source_path: Path, pinned_path: Path) -> list[dict]:
    """All pinned rows in pinned order; fail-closed on any identity/order
    mismatch. No re-pinning, no subsetting."""
    pinned_rows = load_jsonl(pinned_path)
    pinned_ids = [row["id"] for row in pinned_rows]
    if sha256_texts(pinned_ids) != PINNED_ID_LIST_SHA256:
        raise PackBuildError("pinned_id_list_sha_mismatch")
    wanted = set(pinned_ids)
    if len(wanted) != len(pinned_ids):
        raise PackBuildError("pinned_id_list_duplicates")
    items = [it for it in load_jsonl(source_path) if it["id"] in wanted]
    if [it["id"] for it in items] != pinned_ids:
        raise PackBuildError("pinned_order_differs_from_source")
    return items


# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval-T", dest="eval_t", type=int, required=True,
                    help="strict eval T; real full pack requires the ruled 1683, "
                         "real probe requires 1683 or 4096")
    ap.add_argument("--formatter-worktree", default=None,
                    help="worktree containing evals/od-adapter (default: this "
                         "script's worktree)")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--vocab", default=None)
    ap.add_argument("--arm-meta", default=None)
    ap.add_argument("--collection", default=None)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--source", default=None)
    ap.add_argument("--pinned", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--split", default=DEFAULT_SPLIT)
    ap.add_argument("--probe-pack", action="store_true",
                    help="build the ruling's matched pad-invariance probe pack")
    ap.add_argument("--row-map", default=None,
                    help="probe row-map output path (required with --probe-pack; "
                         "written outside the pack dir, mode 0600 O_EXCL)")
    ap.add_argument("--probe-first-pinned", type=int,
                    default=PROBE_FIRST_PINNED_ROWS,
                    help="pinned at 32 in real mode; free in --synthetic mode")
    ap.add_argument("--probe-trained-max-t", type=int, default=TRAINED_MAX_T,
                    help="pinned at 1024 in real mode; free in --synthetic mode")
    ap.add_argument("--synthetic", action="store_true",
                    help="host-test mode: no pin verification, no real OD")
    ap.add_argument("--items", default=None,
                    help="synthetic items JSONL (required with --synthetic)")
    ap.add_argument("--word-level", action="store_true",
                    help="synthetic mode: use the word-level reference tokenizer")
    return ap


def run(args) -> int:
    synthetic = bool(args.synthetic)
    probe_pack = bool(args.probe_pack)
    eval_t = validate_eval_t(args.eval_t, probe_pack=probe_pack,
                             synthetic=synthetic)
    if probe_pack and not args.row_map:
        raise PackBuildError("row_map_required_for_probe")
    if not probe_pack and args.row_map:
        raise PackBuildError("row_map_only_with_probe_pack")
    if not synthetic and (args.probe_first_pinned != PROBE_FIRST_PINNED_ROWS
                          or args.probe_trained_max_t != TRAINED_MAX_T):
        raise PackBuildError("probe_selection_params_pinned_in_real_mode")
    trained_max_t = args.probe_trained_max_t
    first_pinned = args.probe_first_pinned

    formatter_worktree = Path(
        args.formatter_worktree) if args.formatter_worktree else (
        Path(__file__).resolve().parents[1])

    # --- resolve input paths ---
    if synthetic:
        if not (args.items and args.vocab and args.arm_meta):
            raise PackBuildError("synthetic_requires_items_vocab_arm_meta")
        if not (args.word_level or args.tokenizer):
            raise PackBuildError("synthetic_requires_word_level_or_tokenizer")
        items_path = Path(args.items)
        vocab_path = Path(args.vocab)
        arm_meta_path = Path(args.arm_meta)
        tokenizer_path = Path(args.tokenizer) if args.tokenizer else None
        identity = {"synthetic": True}
    else:
        items_path = None
        vocab_path = Path(args.vocab) if args.vocab else VOCAB_PATH
        arm_meta_path = Path(args.arm_meta) if args.arm_meta else ARM_META_PATH
        tokenizer_path = Path(args.tokenizer) if args.tokenizer else TOKENIZER_PATH
        args.tokenizer = str(tokenizer_path)
        args.vocab = str(vocab_path)
        args.arm_meta = str(arm_meta_path)
        args.collection = args.collection or str(COLLECTION_PATH)
        args.checkpoint = args.checkpoint or str(CHECKPOINT_PATH)
        args.source = args.source or str(SOURCE_PATH)
        args.pinned = args.pinned or str(PINNED_PATH)
        identity = verify_real_pins(args)

    # --- preflight output absence (O_EXCL is re-enforced at write time) ---
    out_dir = Path(args.out_dir)
    report_path = Path(args.report)
    row_map_path = Path(args.row_map) if args.row_map else None
    if os.path.lexists(report_path):
        raise PackBuildError("report_exists_O_EXCL", detail=f"path={report_path}")
    if row_map_path is not None and os.path.lexists(row_map_path):
        raise PackBuildError("row_map_exists_O_EXCL", detail=f"path={row_map_path}")
    if out_dir.exists() and not out_dir.is_dir():
        raise PackBuildError("out_dir_not_a_directory", detail=f"path={out_dir}")
    if out_dir.is_dir() and os.listdir(out_dir):
        raise PackBuildError("out_dir_not_empty",
                             detail=f"entries={len(os.listdir(out_dir))}")

    # --- formatter + vocab + arm meta + tokenizer ---
    fmt, fnl, adapter_dir = load_formatter(formatter_worktree,
                                           verify_pins=not synthetic)
    vocab_bytes = vocab_path.read_bytes()
    vocab_sha = hashlib.sha256(vocab_bytes).hexdigest()
    vocab = fmt.load_vocab_json(vocab_path)
    arm_meta = json.loads(arm_meta_path.read_text(encoding="utf-8"))
    unk_id = arm_meta.get("unk_token", arm_meta.get("unk_id", -1))
    pad_id = arm_meta.get("pad_token", arm_meta.get("pad_id", 0))
    sep_id = arm_meta.get("sep_token", arm_meta.get("sep_id", 3))
    decide_id = arm_meta.get("decide_token", arm_meta.get("decide_id", 4))
    k_max = arm_meta.get("k_max", fmt.K_MAX)
    vocab_size = arm_meta.get("vocab_size", len(vocab))
    # Line-2 arm identity checks (all modes): trained max T, special IDs,
    # k_max, vocab size, and role-image consistency vs the loaded vocab.
    if arm_meta.get("max_seq_len") != TRAINED_MAX_T:
        raise PackBuildError("arm_meta_trained_max_T_mismatch")
    if unk_id != fmt.UNK_ID or unk_id != EXPECTED_UNK_ID:
        raise PackBuildError("arm_unk_id_mismatch")
    if pad_id != fmt.PAD_ID or pad_id != EXPECTED_PAD_ID:
        raise PackBuildError("arm_pad_id_mismatch")
    if sep_id != fmt.SEP_ID or decide_id != fmt.DECIDE_ID:
        raise PackBuildError("arm_sep_decide_id_mismatch")
    if k_max != fmt.K_MAX or k_max != EXPECTED_K_MAX:
        raise PackBuildError("arm_k_max_mismatch")
    if vocab_size != len(vocab) or (not synthetic and vocab_size != EXPECTED_VOCAB_SIZE):
        raise PackBuildError("arm_vocab_size_mismatch")
    roles = fmt.build_option_roles(vocab, k_max)
    arm_role_sha = arm_meta.get("option_roles", {}).get("role_image_sha256")
    if roles["role_image_sha256"] != arm_role_sha:
        raise PackBuildError("role_image_mismatch_vs_arm_meta")
    if not synthetic and arm_role_sha != ROLE_IMAGE_SHA256:
        raise PackBuildError("role_image_mismatch_vs_pin")
    if not synthetic and vocab_sha != VOCAB_SHA256:
        raise PackBuildError("vocab_sha_mismatch_vs_pin")

    if synthetic and args.word_level:
        tok = fnl.WordLevelTokenizer(vocab)
        tokenizer_desc = "synthetic-word-level"
    else:
        tok = fnl.load_tokenizer_module(tokenizer_path, vocab)
        tokenizer_desc = (f"module sha {sha256_file(tokenizer_path)}"
                          if synthetic else f"module sha {TOKENIZER_SHA256}")

    # --- items ---
    if synthetic:
        items = load_jsonl(items_path)
        if not items:
            raise PackBuildError("synthetic_items_empty")
    else:
        items = select_pinned_items(Path(args.source), Path(args.pinned))

    # --- phase 1: exact manual-length build of EVERY row, fail-closed ---
    records = [build_full_row_record(it, i, fmt, fnl, tok, roles, unk_id, pad_id)
               for i, it in enumerate(items)]
    population = population_aggregates(
        records, trained_max_t=trained_max_t, first_pinned=first_pinned)
    if not synthetic:
        verify_expectations(population, EXPECTED_FULL_POPULATION,
                            "full_population")

    # --- phase 2: probe selection or full emission set ---
    selection = None
    if probe_pack:
        selection = select_probe_indices(
            [r["valid_len"] for r in records],
            trained_max_t=trained_max_t, first_pinned=first_pinned,
            expected=None if synthetic else EXPECTED_PROBE_SELECTION)
        emitted = [records[i] for i in selection["indices"]]
    else:
        emitted = records

    # --- phase 3: rebuild every emitted row at eval_t (mapping checks) ---
    padded_rows = [emit_row_at_t(rec, items[rec["index"]], eval_t, fmt, fnl,
                                 tok, pad_id)
                   for rec in emitted]
    valid_lens = [rec["valid_len"] for rec in emitted]
    emitted_agg = population_aggregates(
        emitted, trained_max_t=trained_max_t, first_pinned=first_pinned)

    # --- pack meta + write + verify ---
    meta = build_pack_meta(arm_meta, vocab_sha256=vocab_sha,
                           role_image_sha256=arm_role_sha, eval_t=eval_t,
                           num_examples=len(emitted), split=args.split)
    file_shas = write_pack_dir(out_dir, split=args.split, meta=meta,
                               vocab_bytes=vocab_bytes,
                               padded_rows=padded_rows, valid_lens=valid_lens,
                               eval_t=eval_t)
    verified = verify_pack_dir(out_dir, split=args.split, eval_t=eval_t,
                               num_examples=len(emitted),
                               vocab_bytes=vocab_bytes, pad_id=pad_id,
                               meta=meta)
    if verified["max_valid_len_on_disk"] > eval_t:
        raise PackBuildError("max_valid_len_exceeds_argv_T")
    token_array_bytes = verified["token_array_bytes"]
    derived_emission_bytes = (EMISSION_HEADER_BYTES
                              + EMISSION_BYTES_PER_POSITION
                              * emitted_agg["predicted_positions"])
    if not synthetic and not probe_pack:
        if token_array_bytes != EXPECTED_TOKEN_ARRAY_BYTES_FULL:
            raise PackBuildError(
                "token_array_bytes_mismatch",
                detail=f"got={token_array_bytes} want={EXPECTED_TOKEN_ARRAY_BYTES_FULL}")
        if derived_emission_bytes != EXPECTED_EMISSION_BYTES_FULL:
            raise PackBuildError(
                "emission_bytes_mismatch",
                detail=f"got={derived_emission_bytes} want={EXPECTED_EMISSION_BYTES_FULL}")

    # --- probe row map (outside the pack dir) ---
    row_map_sha = None
    row_map_obj = None
    if probe_pack:
        row_map_obj = build_row_map(selection, records, eval_t=eval_t,
                                    trained_max_t=trained_max_t)
        row_map_sha = write_json_600_oxcl(row_map_path, row_map_obj)

    # --- aggregate-only report ---
    identity = dict(identity)
    identity.update({
        "vocab_sha256": vocab_sha,
        "role_image_sha256": arm_role_sha,
        "arm_meta_sha256": (identity.get("arm_meta_sha256")
                            or sha256_file(arm_meta_path)),
        "tokenizer": tokenizer_desc,
        "formatter_worktree": str(formatter_worktree),
        "formatter_head": git_head_or_none(formatter_worktree),
        "formatter_adapter_dir": str(adapter_dir),
        "vocab_size": vocab_size,
        "k_max": k_max,
        "pad_token": pad_id,
        "unk_token": unk_id,
        "sep_token": sep_id,
        "decide_token": decide_id,
        "trained_max_seq_len": TRAINED_MAX_T,
    })
    report = {
        "schema": SCHEMA_REPORT,
        "verdict": ("PASS__PROBE_PACK_BUILT" if probe_pack
                    else "PASS__PACK_BUILT"),
        "aggregate_only": True,
        "raw_ids_prose_prompts_option_text_or_token_strings_in_report": False,
        "label": DISCLOSURE_LABEL,
        "ruling_sha256": RULING_SHA256,
        "ruling_path": str(RULING_PATH),
        "fixture_sha256": FIXTURE_SHA256,
        "fixture_path": str(FIXTURE_PATH),
        "synthetic": synthetic,
        "eval_T": eval_t,
        "trained_max_T": trained_max_t,
        "split": args.split,
        "probe_pack": probe_pack,
        "rows": len(emitted),
        "population_rows": len(records),
        "valid_tokens": emitted_agg["valid_tokens"],
        "predicted_positions": emitted_agg["predicted_positions"],
        "description_positions": emitted_agg["description_positions"],
        "full_line_positions": emitted_agg["full_line_positions"],
        "unk_token_id": unk_id,
        "unk_valid_region_tokens": emitted_agg["unk_valid_region_tokens"],
        "unk_description_gold_tokens": emitted_agg["unk_description_gold_tokens"],
        "guard_failure_rows": 0,
        "span_failure_rows": 0,
        "mapping_failure_rows": 0,
        "over_T_rows": 0,
        "max_valid_len": emitted_agg["max_valid_len"],
        "max_valid_len_original_row_index": emitted_agg[
            "max_valid_len_original_row_index"],
        "length_stats": length_stats(valid_lens),
        "token_array_bytes": token_array_bytes,
        "emission_bytes_formula": EMISSION_BYTES_FORMULA,
        "expected_emission_bytes_derived": derived_emission_bytes,
        "extrapolation": {
            "over_T1024_rows": population["over_T1024_rows"],
            "beyond_T1024_valid_token_positions":
                population["beyond_T1024_valid_token_positions"],
            "beyond_valid_position_index_min":
                population["beyond_valid_position_index_min"],
            "beyond_valid_position_index_max":
                population["beyond_valid_position_index_max"],
            "note": ("Rows beyond trained T1024 exercise RoPE angles/relative "
                     "distances and SSM recurrence depths outside the training "
                     "range; they are out-of-training-distribution extrapolation. "
                     "Cross-line comparisons remain descriptive and no promotion "
                     "claim may rely on this run alone."),
        },
        "eval_run_context": dict(EVAL_RUN_CONTEXT),
        "identity": identity,
        "pack_dir": str(out_dir),
        "pack_files": verified["files"],
        "file_sha256": file_shas,
        "row_map_path": str(row_map_path) if row_map_path else None,
        "row_map_sha256": row_map_sha,
        "probe": (None if not probe_pack else {
            "selection": ("union of all over-T1024 rows + first "
                          f"{first_pinned} pinned rows + unique longest row "
                          "if absent; no duplicates"),
            "trained_max_T": trained_max_t,
            "first_pinned_rows": first_pinned,
            "over_T1024_rows": len(selection["over_T1024"]),
            "first_pinned_over_T1024_count":
                selection["first_pinned_over_T1024_count"],
            "first_pinned_max_valid_len":
                selection["first_pinned_max_valid_len"],
            "union_rows": len(selection["indices"]),
            "longest_original_row_index": selection["longest_index"],
            "longest_row_added": selection["longest_added"],
            "duplicate_indices": 0,
            "predicted_positions": row_map_obj["predicted_positions"],
            "valid_tokens": row_map_obj["valid_tokens"],
            "expected_emission_bytes_derived":
                row_map_obj["expected_emission_bytes_derived"],
        }),
        "authority": {
            "pack_built": True,
            "cpu_prep_authorized_by_ruling": True,
            "submit_authorized": False,
            "job_submitted": False,
            "modal_used": False,
            "modal_spend": 0.0,
            "od_eval_only": True,
            "raw_od_written": False,
            "official_scoring_run": False,
            "promotion": False,
        },
    }
    report_sha = write_json_600_oxcl(report_path, report)
    print(json.dumps({
        "verdict": report["verdict"],
        "label": DISCLOSURE_LABEL,
        "out_dir": str(out_dir),
        "rows": len(emitted),
        "eval_T": eval_t,
        "probe_pack": probe_pack,
        "predicted_positions": emitted_agg["predicted_positions"],
        "token_array_bytes": token_array_bytes,
        "file_sha256": file_shas,
        "row_map_sha256": row_map_sha,
        "report_sha256": report_sha,
    }, sort_keys=True))
    return 0


def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        return run(args)
    except PackBuildError as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
