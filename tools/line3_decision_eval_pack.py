#!/usr/bin/env python3
"""Build and verify the Line-3 Stage-2 decision-format OD eval pack (CPU only).

The Stage-1 LM pack is NOT consumable by decision `infer --eval-only`: its
meta declares lm_mode_required=1 and it has no K file. This tool independently
rebuilds the same pinned A1 rows and writes the decision contract:

  meta.json + byte-verbatim vocab.json
  {split}_tokens.bin  uint16-LE [N*T], PAD-right, [DECIDE] at len-1
  {split}_len.bin     int32-LE [N]
  {split}_k.bin       int32-LE [N]
  NO {split}_target.bin or {split}_outcome.bin

Real mode is fail-closed on the canonical 2,311 items, OD source, V16645
vocab, role 87aad0be…, tokenizer, formatters, parse/collect modules and
score.py pins. T is DERIVED as the strict longest valid row (no truncation);
an explicit --eval-T must equal that derived value. Real mode also requires:
  * fresh-from-source compilation of the production C++ host loader probe
    (eval-only Dataset::load + layout); ignored/supplied binaries are rejected
  * a byte cross-check against the prior LM pack's tokens/len/vocab (the LM
    meta is explicitly rejected; the LM pack is never staged for infer)
  * the ACTUAL infer.cpp compiled with a deterministic host stub, then an
    in-memory parse_infer + strict collector + adapter replay over every row
    (NO device model forward, NO real checkpoint and NO real-OD scoring)
  * a colab_run.py parser/render preflight using a dummy local checkpoint
    (the rendered command is never executed)
and files a DO-NOT-SUBMIT argv plan. No GPU/Modal/pool submit/retry/promotion.

Synthetic mode uses hermetic fixtures and omits the real-only gates. Tests may
optionally supply a paired --infer-host-bin/--infer-host-src built from the
hermetic fixture; real mode instead compiles both probes from pinned sources.
  python3 tools/line3_decision_eval_pack.py --synthetic --items items.jsonl \
    --vocab vocab.json --arm-meta arm_meta.json --word-level \
    --out-dir pack --report report.json

Real mode (all real-only verification args required):
  python3 tools/line3_decision_eval_pack.py --eval-T 1752 \
    --items real_items.jsonl --items-sha256 f2882f26… --source opendecisions.jsonl \
    --out-dir pack --report report.json --argv-plan argv.json \
    --loader-probe-src tools/line3_decision_eval_loader.cpp \
    --infer-host-src tools/line3_decision_infer_host.cpp \
    --lm-reference-pack line3-eval-prep/pack-T1752 \
    --lm-reference-report line3-eval-prep/pack_report_T1752.json

Default --a1-pool 1 preserves the T1009Z producer contract. Explicit real
--a1-pool 0 additionally requires the exact pinned lead ruling path+SHA, the
pinned canonical emitter, and T1009Z pack/report/argv references. It enforces a
meta-only a1_pool_required 1->0 delta, byte-identical tokens/len/K/vocab, an
independent canonical-emitter replay, infer argv without --a1-pool, and collector
--expected-a1-pool 0. T1009Z remains unchanged as DO-NOT-USE producer history.

Reports are aggregate-only: no raw OD IDs, prose, prompts, option text or
token strings. Outputs are dirs 0700/files 0600 O_EXCL. OD is eval-only.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shlex
import stat
import struct
import subprocess
import sys
import tempfile

TOOLS_DIR = Path(__file__).resolve().parent
WORKTREE = TOOLS_DIR.parent
sys.path.insert(0, str(TOOLS_DIR))

import line3_eval_common as C
import line3_eval_pack as lp
import line3_od_census as od_census

SCHEMA_REPORT = "pod-eval-line3-stage2-decision-eval-pack-v1"
SCHEMA_ARGV = "pod-eval-line3-stage2-decision-eval-argv-v1"
PARSE_INFER_SHA256 = "9eef6fafef808c3ca282ae52d77ebad4332273a829b482f764738ae143ffe3c0"
COLLECT_EVAL_ONLY_SHA256 = "ca709762fc0155446969a4c990c9efe5b565c13ba10c5ee097d20f18b21814b7"
LM_REFERENCE_REPORT_SHA256 = "31cb18b40261a236cf9bf23d6e29067edd38ebd7ffdc9061e9c5c4c9e6cc4818"
SOURCE_PIN_SHAS = {
    "colab_run.py": "e335391cee416fc3394513a1e7f3f08c8d33aaab0d044ee26df79327a4abbbdd",
    "src/infer.cpp": "2e5d2e369ab8f6437f2fc69757d52f620499391e051e0e90f412477db4c3d76a",
    "src/common.h": "c67d104bd478d7e52fcc4b714db3c64110dd315601ba322740bda252b133a2b9",
    "src/lm_data.h": "7c45fdd2735f4c6b129dd9e881c15608184fe8dc48ec9f791497a3c355b4cf77",
    "src/model.h": "62374916a80b24cf477da6cdf12e923bec9fa01e26d837ccea49be0ed7cdb5b7",
    "src/param_init.h": "229cbef929eac3777e05f6b9dcff5868010b4daeebd24a04a1c5e24ed870aeb8",
}
DECISION_NUM_PARAMS = 23018496
LM_NUM_PARAMS = 31540736
ARCH_ARGS = "--d-model 512 --n-heads 16 --n-layers 4 --d-ff 2048"
LEAD_SEED = "<LEAD-GO:seed>"
LEAD_CAP = "<LEAD-GO:pool-cap-s>"
# colab_run.make_tarball and collect_eval_only both hardcode this literal name.
LEAD_CKPT = "checkpoint.bin"
A1_POOL0_RULING_SHA256 = "154799fa62bc78da98a35d51138177e2f4831553e72d24166ddac82204a83cd7"
CANONICAL_EMITTER_SHA256 = "591ea12cf47df427b20051874301a7685b42b1f9e8a9bb26d37dfcfec319b9af"
CANONICAL_MEASURE_SHA256 = "76714407be4ae150877b58160fcd6b0be973856d1000d8adddd2dd129f4de2ff"
T1009Z_HEAD = "6f1aa3e7b8d1d6f332f4c3460ed62e351ec431b5"
T1009Z_REPORT_SHA256 = "1d1852c67945e63213ca371f30883cb411aabf709d6d972b3b6690e945c1abe2"
T1009Z_ARGV_SHA256 = "e2830e88b28fb252bf77b8e2be6bceee559bf5dd468653a196f6da41836172a6"


class DecisionPackError(C.Line3EvalError):
    """Aggregate-only fail-closed abort (category/row index/numeric detail)."""

    def __init__(self, category: str, row_index: int | None = None,
                 detail: str | None = None):
        self.category = category
        self.row_index = row_index
        message = f"DECISION_PACK_ABORT category={category}"
        if row_index is not None:
            message += f" row_index={row_index}"
        if detail is not None:
            message += f" detail={detail}"
        super().__init__(message)


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _file_info(path: Path) -> dict:
    return {"sha256": C.sha256_file(path), "bytes": path.stat().st_size,
            "mode": f"{_mode(path):04o}"}


def _git_state(worktree: Path) -> dict:
    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", "-C", str(worktree), *args], text=True,
            stderr=subprocess.DEVNULL).strip()
    return {"head": git("rev-parse", "HEAD"),
            "tree": git("rev-parse", "HEAD^{tree}"),
            "dirty": git("status", "--porcelain=v1", "--untracked-files=all")}


def _load_source_module(name: str, path: Path, expected_sha: str):
    C.require_sha(path, expected_sha, name)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise DecisionPackError("module_load", detail=name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_item_mapping(item: dict, index: int, fmt, k_max: int) -> tuple[int, str]:
    """Validate the exact position<->label contract consumed by adapter.py."""
    try:
        qtype = item["question"]["type"]
        options = fmt.options(item["question"])
        labels = item["labels"]
        option_ids = [str(opt["id"]) for opt in options]
    except (KeyError, TypeError, ValueError) as exc:
        raise DecisionPackError("item_schema", row_index=index) from exc
    k = len(options)
    if not isinstance(labels, list) or len(labels) != k or len(set(labels)) != k:
        raise DecisionPackError("label_count_or_duplicate", row_index=index)
    if not 1 <= k <= k_max:
        raise DecisionPackError("k_bounds", row_index=index)
    if qtype in ("choice", "score"):
        if labels != option_ids:
            raise DecisionPackError("choice_score_label_mapping", row_index=index)
    elif qtype == "noul":
        if labels != ["no", "yes"] or option_ids != ["true", "false"]:
            raise DecisionPackError("noul_label_mapping", row_index=index)
    else:
        raise DecisionPackError("unknown_qtype", row_index=index)
    return k, qtype


def build_records(items: list[dict], fmt, fnl, tok, roles: dict,
                  unk_id: int, pad_id: int, k_max: int) -> list[dict]:
    records = []
    for index, item in enumerate(items):
        k, qtype = validate_item_mapping(item, index, fmt, k_max)
        record = lp.build_full_row_record(
            item, index, fmt, fnl, tok, roles, unk_id, pad_id)
        if len(item["labels"]) != k:
            raise DecisionPackError("record_k_mismatch", row_index=index)
        record["k"] = k
        record["qtype"] = qtype
        records.append(record)
    return records


def derive_census(records: list[dict], trained_max_t: int) -> dict:
    lens = [r["valid_len"] for r in records]
    ks = [r["k"] for r in records]
    max_len = max(lens) if lens else 0
    longest = [i for i, value in enumerate(lens) if value == max_len]
    k_counts = collections.Counter(ks)
    q_counts = collections.Counter(r["qtype"] for r in records)
    return {
        "rows": len(records),
        "length_stats": od_census.length_stats(lens),
        "max_valid_len": max_len,
        "max_valid_len_original_row_index": longest[0] if len(longest) == 1 else None,
        "max_valid_len_unique": len(longest) == 1,
        "valid_tokens": sum(lens),
        "sequence_predictable_positions_sum_len_minus_1": sum(l - 1 for l in lens),
        "option_probability_values_sum_k": sum(ks),
        "description_positions": sum(r["description_positions"] for r in records),
        "full_line_positions": sum(r["full_line_positions"] for r in records),
        "unk_valid_region_tokens": sum(r["unk_valid"] for r in records),
        "unk_description_gold_tokens": sum(r["description_unk"] for r in records),
        "over_trained_T_rows": sum(l > trained_max_t for l in lens),
        "beyond_trained_T_valid_token_positions": sum(
            max(0, l - trained_max_t) for l in lens),
        "k_census": {str(k): k_counts[k] for k in sorted(k_counts)},
        "qtype_census": {q: q_counts[q] for q in sorted(q_counts)},
        "max_token_id_valid_regions": max(
            (max(r["ids"]) for r in records if r["ids"]), default=0),
    }


def build_decision_meta(arm_meta: dict, vocab: dict, roles: dict,
                        records: list[dict], eval_t: int, split: str,
                        vocab_sha: str, fmt, k_max: int,
                        a1_pool: int = 1) -> dict:
    lens = [r["valid_len"] for r in records]
    ks = [r["k"] for r in records]
    split_meta = {
        "split": split,
        "num_examples": len(records),
        "num_train": 0,
        "num_val": len(records),
        "max_seq_len": eval_t,
        "min_observed_len": min(lens) if lens else 0,
        "max_observed_len": max(lens) if lens else 0,
        "k_values": sorted(set(ks)),
    }
    meta = fmt.build_metadata(split_meta, vocab, k_max=k_max, roles=roles)
    if a1_pool not in (0, 1) or isinstance(a1_pool, bool):
        raise DecisionPackError("a1_pool_out_of_range")
    meta.update({
        "lm_mode_required": 0,
        "a1_pool_required": a1_pool,
        "eval_only": True,
        "guard_intersection": "reference_row_mask_and_piece_guard",
        "vocab_sha256": vocab_sha,
        "role_image_sha256": roles["role_image_sha256"],
    })
    fmt.validate_metadata(meta, vocab, k_max)
    if meta["lm_mode_required"] != 0 or meta["a1_pool_required"] != a1_pool:
        raise DecisionPackError("decision_meta_gate")
    arm_role = arm_meta.get("option_roles", {}).get("role_image_sha256")
    if arm_role != roles["role_image_sha256"]:
        raise DecisionPackError("role_image_mismatch_vs_arm_meta")
    return meta


def _meta_bytes(meta: dict) -> bytes:
    return (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode("utf-8")


def write_pack_dir(out_dir: Path, split: str, meta: dict, vocab_bytes: bytes,
                   padded_rows: list[list[int]], records: list[dict],
                   eval_t: int) -> dict:
    if os.path.lexists(out_dir):
        raise DecisionPackError("out_dir_exists_O_EXCL")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    try:
        os.mkdir(out_dir, 0o700)
        os.chmod(out_dir, 0o700)
        tokens_buf = bytearray()
        for index, row in enumerate(padded_rows):
            if len(row) != eval_t:
                raise DecisionPackError("row_width_mismatch", row_index=index)
            tokens_buf += struct.pack(f"<{eval_t}H", *row)
        payloads = {
            "meta.json": _meta_bytes(meta),
            "vocab.json": vocab_bytes,
            f"{split}_tokens.bin": bytes(tokens_buf),
            f"{split}_len.bin": struct.pack(
                f"<{len(records)}i", *[r["valid_len"] for r in records]),
            f"{split}_k.bin": struct.pack(
                f"<{len(records)}i", *[r["k"] for r in records]),
        }
        for name, data in payloads.items():
            path = out_dir / name
            C.write_file_600_oxcl(path, data)
            created.append(path)
        return {name: _file_info(out_dir / name) for name in sorted(payloads)}
    except Exception:
        for path in reversed(created):
            try:
                path.unlink()
            except FileNotFoundError:
                pass
        try:
            out_dir.rmdir()
        except OSError:
            pass
        raise


def verify_pack_dir(out_dir: Path, split: str, meta: dict, vocab_bytes: bytes,
                    items: list[dict], records: list[dict], eval_t: int,
                    fmt, fnl, tok, roles: dict, vocab_size: int,
                    pad_id: int, unk_id: int, a1_pool: int = 1) -> dict:
    expected = sorted(["meta.json", "vocab.json", f"{split}_tokens.bin",
                       f"{split}_len.bin", f"{split}_k.bin"])
    if not out_dir.is_dir() or os.path.islink(out_dir) or _mode(out_dir) != 0o700:
        raise DecisionPackError("pack_dir_mode_or_symlink")
    found = sorted(os.listdir(out_dir))
    if found != expected:
        raise DecisionPackError("pack_file_set_mismatch",
                                detail=f"found={len(found)} want=5")
    for name in found:
        path = out_dir / name
        if not path.is_file() or os.path.islink(path) or _mode(path) != 0o600:
            raise DecisionPackError("pack_file_mode_or_symlink", detail=name)
    if json.loads((out_dir / "meta.json").read_text(encoding="utf-8")) != meta:
        raise DecisionPackError("meta_roundtrip_mismatch")
    if meta.get("lm_mode_required") != 0 or meta.get("a1_pool_required") != a1_pool \
            or meta.get("eval_only") is not True:
        raise DecisionPackError("decision_meta_mismatch")
    if (out_dir / "vocab.json").read_bytes() != vocab_bytes:
        raise DecisionPackError("vocab_not_byte_verbatim")
    n = len(records)
    tokens_bytes = (out_dir / f"{split}_tokens.bin").read_bytes()
    len_bytes = (out_dir / f"{split}_len.bin").read_bytes()
    k_bytes = (out_dir / f"{split}_k.bin").read_bytes()
    if len(tokens_bytes) != n * eval_t * 2:
        raise DecisionPackError("token_array_T_mismatch")
    if len(len_bytes) != n * 4 or len(k_bytes) != n * 4:
        raise DecisionPackError("len_or_k_array_size_mismatch")
    lens = list(struct.unpack(f"<{n}i", len_bytes))
    ks = list(struct.unpack(f"<{n}i", k_bytes))
    for index, (item, record, valid_len, k) in enumerate(
            zip(items, records, lens, ks)):
        if valid_len != record["valid_len"] or k != record["k"]:
            raise DecisionPackError("on_disk_len_or_k_mismatch", row_index=index)
        if not 1 <= valid_len <= eval_t or not 1 <= k <= meta["k_max"]:
            raise DecisionPackError("on_disk_len_or_k_range", row_index=index)
        row = struct.unpack_from(f"<{eval_t}H", tokens_bytes, index * eval_t * 2)
        if list(row[:valid_len]) != record["ids"]:
            raise DecisionPackError("on_disk_row_mismatch", row_index=index)
        manual = lp.encode_regions(item, fmt, tok)["expected_ids"]
        if list(row[:valid_len]) != manual:
            raise DecisionPackError("independent_region_replay_mismatch", row_index=index)
        if row[0] != fmt.CLS_ID or row[valid_len - 1] != fmt.DECIDE_ID:
            raise DecisionPackError("cls_or_decide_boundary", row_index=index)
        if any(token != pad_id for token in row[valid_len:]):
            raise DecisionPackError("pad_right_violation", row_index=index)
        if any(token >= vocab_size for token in row):
            raise DecisionPackError("token_outside_vocab", row_index=index)
        if unk_id in row[:valid_len]:
            raise DecisionPackError("unk_valid_region", row_index=index)
        spans = fnl.a1_option_spans(
            item, tok, list(row[:valid_len]), valid_len, roles,
            k_max=meta["k_max"])
        if len(spans) != k:
            raise DecisionPackError("on_disk_span_count", row_index=index)
    return {"files": found, "lens": lens, "ks": ks,
            "token_array_bytes": len(tokens_bytes),
            "file_sha256": {name: _file_info(out_dir / name) for name in found}}


def cross_check_lm_reference(reference_dir: Path, reference_report: Path,
                             decision_dir: Path, split: str) -> dict:
    C.require_sha(reference_report, LM_REFERENCE_REPORT_SHA256,
                  "prior LM pack report (cross-check only)")
    report = json.loads(reference_report.read_text(encoding="utf-8"))
    expected_files = sorted(["meta.json", "vocab.json", f"{split}_tokens.bin",
                             f"{split}_len.bin"])
    if sorted(os.listdir(reference_dir)) != expected_files:
        raise DecisionPackError("lm_reference_file_set")
    reference_meta = json.loads((reference_dir / "meta.json").read_text())
    decision_meta = json.loads((decision_dir / "meta.json").read_text())
    if reference_meta.get("lm_mode_required") != 1:
        raise DecisionPackError("lm_reference_not_lm")
    if decision_meta.get("lm_mode_required") != 0:
        raise DecisionPackError("decision_meta_not_decision")
    comparisons = {}
    for name in (f"{split}_tokens.bin", f"{split}_len.bin", "vocab.json"):
        reference_path = reference_dir / name
        expected_sha = report.get("file_sha256", {}).get(name)
        C.require_sha(reference_path, expected_sha, f"LM reference {name}")
        same = reference_path.read_bytes() == (decision_dir / name).read_bytes()
        if not same:
            raise DecisionPackError("lm_reference_byte_mismatch", detail=name)
        comparisons[name] = {"byte_identical": True,
                             "sha256": C.sha256_file(reference_path)}
    return {"purpose": "A1 row-byte cross-check only; LM pack is NOT eval input",
            "reference_dir": str(reference_dir),
            "reference_report_sha256": LM_REFERENCE_REPORT_SHA256,
            "reference_meta_lm_mode_required": 1,
            "decision_meta_lm_mode_required": 0,
            "reference_has_k_file": False,
            "decision_has_k_file": True,
            "comparisons": comparisons}


def verify_a1_pool0_ruling(path: Path, expected_sha: str) -> dict:
    """Verify the explicit lead ruling input; never infer authority from mode 0."""
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha or ""):
        raise DecisionPackError("a1_pool0_ruling_sha256_invalid")
    if expected_sha != A1_POOL0_RULING_SHA256:
        raise DecisionPackError("a1_pool0_ruling_sha256_not_pinned")
    path = path.resolve()
    C.require_sha(path, expected_sha, "a1_pool=0 lead ruling")
    text = path.read_text(encoding="utf-8")
    required = ("CANONICAL_A1_POOL_0_FOR_TRAIN_AND_EVAL",
                "a1_pool_required=0", "--expected-a1-pool 0",
                "DO-NOT-USE for this Stage-2 run",
                "CPU-only ruling; no GPU submit",
                "No official eval GPU job is authorized")
    if any(marker not in text for marker in required):
        raise DecisionPackError("a1_pool0_ruling_marker_mismatch")
    return {"path": str(path), "sha256": expected_sha,
            "verdict": "CANONICAL_A1_POOL_0_FOR_TRAIN_AND_EVAL",
            "mapping_confirmed": True}


def verify_t1009z_reference(reference_dir: Path, reference_report: Path,
                            reference_argv: Path, split: str) -> dict:
    """Rehash the superseded pooled-mode producer history without modifying it."""
    reference_dir = reference_dir.resolve()
    reference_report = reference_report.resolve()
    reference_argv = reference_argv.resolve()
    C.require_sha(reference_report, T1009Z_REPORT_SHA256, "T1009Z pack report")
    C.require_sha(reference_argv, T1009Z_ARGV_SHA256, "T1009Z argv plan")
    report = json.loads(reference_report.read_text(encoding="utf-8"))
    plan = json.loads(reference_argv.read_text(encoding="utf-8"))
    if report.get("identity", {}).get("head") != T1009Z_HEAD \
            or plan.get("generated_by", {}).get("head") != T1009Z_HEAD:
        raise DecisionPackError("t1009z_reference_head_mismatch")
    if Path(report.get("pack_dir", "")).resolve() != reference_dir \
            or Path(plan.get("pack", {}).get("path", "")).resolve() != reference_dir:
        raise DecisionPackError("t1009z_reference_path_mismatch")
    if plan.get("pack", {}).get("report_sha256") != T1009Z_REPORT_SHA256 \
            or plan.get("readout_mapping", {}).get("eval_a1_pool") != 1 \
            or "--a1-pool" not in plan.get("argv", {}).get("pool_extra_argv", ""):
        raise DecisionPackError("t1009z_reference_not_superseded_pool1_argv")
    expected_names = sorted(["meta.json", "vocab.json", f"{split}_tokens.bin",
                             f"{split}_len.bin", f"{split}_k.bin"])
    if sorted(os.listdir(reference_dir)) != expected_names \
            or sorted(report.get("pack_files", {})) != expected_names:
        raise DecisionPackError("t1009z_reference_file_set")
    file_shas = {}
    for name in expected_names:
        expected = report["pack_files"][name]["sha256"]
        C.require_sha(reference_dir / name, expected, f"T1009Z {name}")
        file_shas[name] = expected
    return {"reference_dir": str(reference_dir),
            "reference_report": str(reference_report),
            "reference_report_sha256": T1009Z_REPORT_SHA256,
            "reference_argv": str(reference_argv),
            "reference_argv_sha256": T1009Z_ARGV_SHA256,
            "reference_head": T1009Z_HEAD, "file_sha256": file_shas,
            "reference_argv_status": "DO-NOT-USE for Stage-2; preserved producer history"}


def cross_check_t1009z(reference_dir: Path, reference_report: Path,
                       reference_argv: Path, decision_dir: Path,
                       split: str) -> dict:
    """Require only meta a1_pool_required 1->0; all other pack bytes stay exact."""
    reference = verify_t1009z_reference(
        reference_dir, reference_report, reference_argv, split)
    reference_dir = Path(reference["reference_dir"])
    reference_meta = json.loads((reference_dir / "meta.json").read_text(encoding="utf-8"))
    decision_meta = json.loads((decision_dir / "meta.json").read_text(encoding="utf-8"))
    delta = {key: {"t1009z": reference_meta.get(key), "additive": decision_meta.get(key)}
             for key in sorted(set(reference_meta) | set(decision_meta))
             if reference_meta.get(key) != decision_meta.get(key)}
    expected_delta = {"a1_pool_required": {"t1009z": 1, "additive": 0}}
    if delta != expected_delta:
        raise DecisionPackError("t1009z_meta_delta_mismatch",
                                detail=",".join(sorted(delta)))
    if decision_meta.get("lm_mode_required") != 0 \
            or decision_meta.get("eval_only") is not True:
        raise DecisionPackError("a1_pool0_decision_meta_mismatch")
    comparisons = {}
    for name in (f"{split}_tokens.bin", f"{split}_len.bin",
                 f"{split}_k.bin", "vocab.json"):
        reference_bytes = (reference_dir / name).read_bytes()
        decision_bytes = (decision_dir / name).read_bytes()
        if reference_bytes != decision_bytes:
            raise DecisionPackError("t1009z_byte_mismatch", detail=name)
        comparisons[name] = {"byte_identical": True,
                             "sha256": hashlib.sha256(decision_bytes).hexdigest()}
    comparisons["meta.json"] = {
        "byte_identical": False,
        "t1009z_sha256": reference["file_sha256"]["meta.json"],
        "additive_sha256": C.sha256_file(decision_dir / "meta.json"),
        "only_delta": "a1_pool_required: 1 -> 0"}
    return {**reference, "meta_delta": delta, "comparisons": comparisons,
            "token_len_k_vocab_byte_identical": True,
            "originals_rehashed_unchanged": True}


def replay_canonical_emitter(emitter_path: Path, items: list[dict],
                             records: list[dict], meta: dict, tok, fmt,
                             eval_t: int, pad_id: int, k_max: int,
                             decision_dir: Path, split: str) -> dict:
    """Independently rebuild tokens/len/K via pinned measure + emitter functions.

    This imports pure layout functions only: no emitter main, training, target or
    outcome emission, checkpoint, device, or raw-OD report is invoked.
    """
    emitter_path = emitter_path.resolve()
    C.require_sha(emitter_path, CANONICAL_EMITTER_SHA256, "canonical Stage-2 emitter")
    emitter = _load_source_module("_line3_canonical_stage2_emitter",
                                  emitter_path, CANONICAL_EMITTER_SHA256)
    measure_path = Path(emitter.DEF_MEASURE).resolve()
    if emitter.DEF_MEASURE_SHA != CANONICAL_MEASURE_SHA256:
        raise DecisionPackError("canonical_emitter_measure_pin_mismatch")
    C.require_sha(measure_path, CANONICAL_MEASURE_SHA256, "canonical measure")
    measure = _load_source_module("_line3_canonical_measure",
                                  measure_path, CANONICAL_MEASURE_SHA256)
    special_meta = {key: meta[key] for key in ("cls_id", "sep_id", "decide_id")}
    tokens = bytearray()
    lens: list[int] = []
    ks: list[int] = []
    for index, (item, record) in enumerate(zip(items, records)):
        try:
            state, instructions, option_lines, opts = measure.row_parts(item)
            option_ids = [str(opt["id"]) for opt in opts]
            expected_ids = [str(opt["id"]) for opt in fmt.options(item["question"])]
            if option_ids != expected_ids or len(option_lines) != len(opts):
                raise DecisionPackError("canonical_emitter_option_mismatch",
                                        row_index=index)
            ids = emitter.encode_a1(tok, special_meta, state, instructions, option_lines)
        except DecisionPackError:
            raise
        except Exception as exc:
            raise DecisionPackError("canonical_emitter_row_rejected",
                                    row_index=index) from exc
        if ids != record["ids"] or len(option_lines) != record["k"]:
            raise DecisionPackError("canonical_emitter_layout_mismatch",
                                    row_index=index)
        if len(ids) > eval_t:
            raise DecisionPackError("canonical_emitter_over_T", row_index=index)
        padded = ids + [pad_id] * (eval_t - len(ids))
        tokens += struct.pack(f"<{eval_t}H", *padded)
        lens.append(len(ids))
        ks.append(len(option_lines))
    payloads = {f"{split}_tokens.bin": bytes(tokens),
                f"{split}_len.bin": struct.pack(f"<{len(lens)}i", *lens),
                f"{split}_k.bin": struct.pack(f"<{len(ks)}i", *ks)}
    comparisons = {}
    for name, payload in payloads.items():
        if payload != (decision_dir / name).read_bytes():
            raise DecisionPackError("canonical_emitter_byte_mismatch", detail=name)
        comparisons[name] = {"byte_identical": True,
                             "sha256": hashlib.sha256(payload).hexdigest()}
    return {"mode": "pinned_measure_row_parts_plus_emitter_encode_a1_in_memory_only",
            "emitter_path": str(emitter_path),
            "emitter_sha256": CANONICAL_EMITTER_SHA256,
            "measure_path": str(measure_path),
            "measure_sha256": CANONICAL_MEASURE_SHA256,
            "rows_compared": len(records), "token_layout_mismatches": 0,
            "over_T": 0, "max_valid_len": max(lens, default=0),
            "sum_valid_len": sum(lens), "sum_k": sum(ks),
            "comparisons": comparisons, "training_invoked": False,
            "target_or_outcome_emitted": False, "checkpoint_read": False,
            "device_model_executed": False}


def run_native_loader(binary: Path, source: Path, pack_dir: Path, split: str,
                      eval_t: int, rows: int, k_max: int,
                      a1_pool: int = 1, census: dict | None = None) -> dict:
    binary = binary.resolve()
    source = source.resolve()
    pack_dir = pack_dir.resolve()
    if not binary.is_file() or not source.is_file():
        raise DecisionPackError("native_loader_missing")
    if a1_pool not in (0, 1) or isinstance(a1_pool, bool):
        raise DecisionPackError("a1_pool_out_of_range")
    if census is not None and (census.get("rows") != rows
                               or census.get("max_valid_len") != eval_t):
        raise DecisionPackError("native_loader_census_shape_mismatch")
    argv = [str(binary), str(pack_dir), split, C.LINE3_ROLE_IMAGE_SHA256,
            C.LINE3_VOCAB_SHA256, str(eval_t), str(k_max), str(rows),
            str(DECISION_NUM_PARAMS), str(a1_pool)]
    result = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    marker = result.stdout.strip()
    if result.returncode != 0:
        raise DecisionPackError("native_loader_rejected",
                                detail=f"rc={result.returncode}")
    match = re.fullmatch(
        r"DECISION_EVAL_LOADER_PASS rows=(\d+) T=(\d+) k_max=(\d+) "
        r"len_min=(\d+) len_max=(\d+) k_min=(\d+) k_max_seen=(\d+) "
        r"valid_tokens=(\d+) option_values=(\d+) max_token=(\d+) "
        r"overlong=(\d+) missing_decide=(\d+) bad_padding=(\d+) bad_cls=(\d+) "
        r"decision_params=(\d+) lm_params=(\d+) lm_mode_required=(\d+) "
        r"a1_pool_required=(\d+) role=([0-9a-f]{64}) vocab=([0-9a-f]{64})",
        marker)
    if not match:
        raise DecisionPackError("native_loader_marker_mismatch")
    expected_groups = {
        1: str(rows), 2: str(eval_t), 3: str(k_max),
        11: "0", 12: "0", 13: "0", 14: "0",
        15: str(DECISION_NUM_PARAMS), 16: str(LM_NUM_PARAMS), 17: "0",
        18: str(a1_pool), 19: C.LINE3_ROLE_IMAGE_SHA256,
        20: C.LINE3_VOCAB_SHA256}
    if census is not None:
        k_values = [int(value) for value in census["k_census"]]
        expected_groups.update({
            4: str(census["length_stats"]["min"]),
            5: str(census["length_stats"]["max"]),
            6: str(min(k_values)), 7: str(max(k_values)),
            8: str(census["valid_tokens"]),
            9: str(census["option_probability_values_sum_k"]),
            10: str(census["max_token_id_valid_regions"])})
    if any(match.group(index) != value
           for index, value in expected_groups.items()):
        raise DecisionPackError("native_loader_marker_mismatch")
    return {"argv": argv, "returncode": result.returncode, "marker": marker,
            "a1_pool": a1_pool,
            "stderr_sha256": hashlib.sha256(result.stderr.encode()).hexdigest(),
            "stderr_bytes": len(result.stderr.encode()),
            "binary_sha256": C.sha256_file(binary),
            "source_path": str(source), "source_sha256": C.sha256_file(source)}


def run_host_infer(binary: Path, source: Path, pack_dir: Path, split: str,
                   eval_t: int, rows: int,
                   expected_decision_params: int | None = None,
                   a1_pool: int | None = None) -> tuple[dict, str]:
    """Execute actual infer.cpp with its deterministic host stub (no GPU/ckpt)."""
    binary = binary.resolve()
    source = source.resolve()
    pack_dir = pack_dir.resolve()
    if not binary.is_file() or not source.is_file():
        raise DecisionPackError("host_infer_missing")
    meta = json.loads((pack_dir / "meta.json").read_text(encoding="utf-8"))
    meta_a1_pool = meta.get("a1_pool_required", 0)
    if meta_a1_pool not in (0, 1) or isinstance(meta_a1_pool, bool):
        raise DecisionPackError("host_infer_meta_a1_pool_invalid")
    if a1_pool is None:
        a1_pool = meta_a1_pool
    if a1_pool != meta_a1_pool or isinstance(a1_pool, bool):
        raise DecisionPackError("host_infer_a1_pool_mapping_mismatch")
    vocab_sha = C.sha256_file(pack_dir / "vocab.json")
    role_sha = meta["option_roles"]["role_image_sha256"]
    with tempfile.TemporaryDirectory(prefix="l3-decision-infer-host-") as tmp:
        root = Path(tmp)
        dummy = root / "cpu-stub-checkpoint.bin"
        dummy_bytes = b"CPU-HOST-STUB-NOT-A-CHECKPOINT\n"
        with dummy.open("xb") as handle:
            handle.write(dummy_bytes)
        os.chmod(dummy, 0o600)
        argv = [str(binary), "--data", str(pack_dir), "--checkpoint",
                "cpu-stub-checkpoint.bin", "--split", split, "--num-examples", "0",
                "--seq-len", str(eval_t), "--eval-only", "--strict-seq-len",
                *(["--a1-pool"] if a1_pool else []),
                *shlex.split(ARCH_ARGS), "--seed", "42",
                "--compute-dtype", "fp32"]
        result = subprocess.run(argv, cwd=str(root), capture_output=True,
                                text=True, timeout=120)
    log_text = result.stdout
    if result.returncode != 0:
        raise DecisionPackError("host_infer_rejected",
                                detail=f"rc={result.returncode}")
    log_lines = log_text.split("\n")
    model_lines = [line for line in log_lines if line.startswith("model: ")]
    if len(model_lines) != 1:
        raise DecisionPackError("host_infer_params_marker_missing")
    model_match = re.fullmatch(
        r"model: d_model=(\d+) n_heads=(\d+) n_layers=(\d+) d_ff=(\d+) "
        r"k_max=(\d+) params=(\d+) device=(\S+) a1_pool=(\d+)",
        model_lines[0])
    if not model_match:
        raise DecisionPackError("host_infer_params_marker_missing")
    params = int(model_match.group(6))
    expected_model = ("512", "16", "4", "2048", str(meta["k_max"]),
                      str(params), "cpu-stub", str(a1_pool))
    if tuple(model_match.groups()) != expected_model:
        raise DecisionPackError("host_infer_marker_mismatch")
    if expected_decision_params is not None and params != expected_decision_params:
        raise DecisionPackError("host_infer_decision_params_mismatch")
    required_lines = {
        f"meta: vocab_size={meta['vocab_size']} max_seq_len={eval_t} "
        f"k_max={meta['k_max']} pad={meta['pad_id']} decide={meta['decide_id']}",
        f"loaded split '{split}': {rows} examples, max_seq_len={eval_t} "
        f"k_max={meta['k_max']}",
        "eval_only_mode: predictions_only",
        f"role_image_sha256: {role_sha}", f"vocab_sha256: {vocab_sha}",
        "compute_dtype: fp32", "loaded checkpoint: cpu-stub-checkpoint.bin",
        "init_batch: 1",
        f"running eval_probs on {rows} examples (batch-1, fixed order)...",
        f"infer_examples:  {rows}",
        "infer_metrics: predictions_only (no target/outcome files)",
        "device:          cpu-stub"}
    if any(marker not in log_lines for marker in required_lines):
        raise DecisionPackError("host_infer_marker_mismatch")
    if "infer_nll:" in log_text or "infer_acc:" in log_text \
            or " target=" in log_text or " outcome=" in log_text:
        raise DecisionPackError("host_infer_label_metric_leak")
    example_lines = sum(line.startswith("example ") for line in log_text.split("\n"))
    if example_lines != rows:
        raise DecisionPackError("host_infer_example_count_mismatch")
    info = {"mode": "actual_infer_cpp_with_deterministic_host_stub_not_device_model",
            "argv": argv, "returncode": result.returncode, "a1_pool": a1_pool,
            "log_sha256": hashlib.sha256(log_text.encode()).hexdigest(),
            "example_lines": example_lines, "decision_params": params,
            "role_image_sha256": role_sha, "vocab_sha256": vocab_sha,
            "dummy_checkpoint_sha256": hashlib.sha256(dummy_bytes).hexdigest(),
            "binary_sha256": C.sha256_file(binary),
            "source_path": str(source), "source_sha256": C.sha256_file(source),
            "real_checkpoint_read": False, "device_model_executed": False,
            "model_quality_claimed": False, "raw_log_written": False,
            "stderr_sha256": hashlib.sha256(result.stderr.encode()).hexdigest(),
            "stderr_bytes": len(result.stderr.encode())}
    return info, log_text


def _compile_probe(source: Path, binary: Path) -> dict:
    """Compile one host probe from source; never trust an ignored binary."""
    source = source.resolve()
    binary = binary.resolve()
    argv = ["g++", "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror",
            f"-I{WORKTREE.resolve()}", str(source), "-o", str(binary)]
    result = subprocess.run(argv, capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        raise DecisionPackError("host_probe_compile_failed",
                                detail=f"rc={result.returncode} probe={binary.name}")
    return {"argv": argv, "returncode": result.returncode,
            "stderr_sha256": hashlib.sha256(result.stderr.encode()).hexdigest(),
            "stderr_bytes": len(result.stderr.encode()),
            "binary_sha256": C.sha256_file(binary),
            "source_path": str(source), "source_sha256": C.sha256_file(source)}


def run_compiled_native_loader(source: Path, pack_dir: Path, split: str,
                               eval_t: int, rows: int, k_max: int,
                               a1_pool: int = 1,
                               census: dict | None = None) -> dict:
    with tempfile.TemporaryDirectory(prefix="l3-compiled-loader-") as tmp:
        binary = Path(tmp) / "line3_decision_eval_loader"
        compiled = _compile_probe(source, binary)
        info = run_native_loader(binary, source, pack_dir, split,
                                 eval_t, rows, k_max, a1_pool=a1_pool,
                                 census=census)
    info["fresh_compile"] = compiled
    info["binary_is_fresh_from_source"] = True
    return info


def run_compiled_host_infer(source: Path, pack_dir: Path, split: str,
                            eval_t: int, rows: int,
                            expected_decision_params: int | None = None,
                            a1_pool: int | None = None) -> tuple[dict, str]:
    with tempfile.TemporaryDirectory(prefix="l3-compiled-infer-") as tmp:
        binary = Path(tmp) / "line3_decision_infer_host"
        compiled = _compile_probe(source, binary)
        info, log_text = run_host_infer(
            binary, source, pack_dir, split, eval_t, rows,
            expected_decision_params=expected_decision_params, a1_pool=a1_pool)
    info["fresh_compile"] = compiled
    info["binary_is_fresh_from_source"] = True
    return info, log_text


def synthetic_weights(index: int, k: int,
                      anchor: int | None = None) -> tuple[list[int], int]:
    """Four-decimal-exact synthetic probabilities; unique argmax, sum=10000."""
    if k == 1:
        return [10000], 0
    if anchor is None:
        anchor = index % k
    if not 0 <= anchor < k:
        raise DecisionPackError("synthetic_anchor_out_of_range", row_index=index)
    weights = [0] * k
    weights[anchor] = 6000
    others = [pos for pos in range(k) if pos != anchor]
    base, remainder = divmod(4000, len(others))
    for offset, pos in enumerate(others):
        weights[pos] = base + (1 if offset < remainder else 0)
    return weights, anchor


def gold_position(item: dict, index: int) -> int:
    """Canonical option-position mapping for synthetic known-answer tests."""
    qtype = item["question"]["type"]
    expected = str(item["expected"])
    if qtype == "noul":
        if expected not in ("yes", "no"):
            raise DecisionPackError("synthetic_noul_expected", row_index=index)
        return 0 if expected == "yes" else 1
    try:
        return item["labels"].index(expected)
    except ValueError as exc:
        raise DecisionPackError("synthetic_expected_not_in_labels", row_index=index) from exc


def make_synthetic_infer_log(lens: list[int], ks: list[int],
                             items: list[dict] | None = None) -> str:
    """Synthetic shape/known-answer replay only; never model output."""
    if items is not None and len(items) != len(lens):
        raise DecisionPackError("synthetic_items_length_mismatch")
    lines = []
    for index, (valid_len, k) in enumerate(zip(lens, ks)):
        anchor = gold_position(items[index], index) if items is not None else None
        weights, pred = synthetic_weights(index, k, anchor=anchor)
        order = sorted(range(k), key=lambda pos: (-weights[pos], pos))
        probs = " ".join(f"{pos}:{weights[pos] / 10000:.4f}" for pos in order)
        lines.append(f"example {index}: K={k} len={valid_len} pred={pred} probs={probs}")
    return "\n".join(lines) + ("\n" if lines else "")


def replay_parse_adapter(worktree: Path, items: list[dict], lens: list[int],
                         ks: list[int], eval_t: int, adapter_mod,
                         log_text: str | None = None,
                         log_mode: str = "python_synthetic_shape_replay_only") -> dict:
    adapter_dir = worktree / "evals" / "od-adapter"
    parse_mod = _load_source_module(
        "_line3_decision_parse_infer", adapter_dir / "parse_infer.py",
        PARSE_INFER_SHA256)
    collect_mod = _load_source_module(
        "_line3_decision_collect_eval_only", adapter_dir / "collect_eval_only.py",
        COLLECT_EVAL_ONLY_SHA256)
    if log_text is None:
        log_text = make_synthetic_infer_log(lens, ks, items=items)
    try:
        strict = collect_mod.strict_eval_examples(log_text, items, eval_t)
    except (ValueError, KeyError, TypeError) as exc:
        raise DecisionPackError("strict_shape_replay") from exc
    parsed = parse_mod.parse_infer_output(log_text)
    if parsed != strict or set(parsed) != set(range(len(items))):
        raise DecisionPackError("parse_infer_replay_mismatch")
    for index, item in enumerate(items):
        try:
            label_probs = adapter_mod.position_probs_to_label_probs(
                item, strict[index])
        except (ValueError, KeyError, TypeError) as exc:
            raise DecisionPackError("adapter_replay", row_index=index) from exc
        labels = item["labels"]
        if len(label_probs) != len(labels) or set(label_probs) != set(labels):
            raise DecisionPackError("adapter_label_coverage", row_index=index)
        if any(not math.isfinite(v) or v < 0 for v in label_probs.values()) \
                or abs(sum(label_probs.values()) - 1.0) > 1e-12:
            raise DecisionPackError("adapter_probability_sum", row_index=index)
    return {"mode": log_mode,
            "strict_examples": len(strict), "parse_infer_examples": len(parsed),
            "adapter_examples": len(items),
            "option_probability_values": sum(ks),
            "mapping_violations": 0,
            "infer_log_sha256": hashlib.sha256(log_text.encode()).hexdigest(),
            "parse_infer_sha256": PARSE_INFER_SHA256,
            "collect_eval_only_sha256": COLLECT_EVAL_ONLY_SHA256,
            "model_forward_executed": False, "score_py_invoked": False,
            "raw_log_or_predictions_written": False}


def argv_templates(eval_t: int, split: str, *, seed: str = LEAD_SEED,
                   cap: str = LEAD_CAP, checkpoint: str = LEAD_CKPT,
                   a1_pool: int = 1) -> dict:
    if a1_pool not in (0, 1) or isinstance(a1_pool, bool):
        raise DecisionPackError("a1_pool_out_of_range")
    pool_flag = "--a1-pool " if a1_pool else ""
    extra = (f"--infer --eval-only --split {split} --num-examples 0 "
             f"--seq-len {eval_t} --strict-seq-len {pool_flag}"
             f"--checkpoint {checkpoint} {ARCH_ARGS} --seed {seed} "
             "--compute-dtype fp32")
    direct_wrapper = f"python3 colab_run.py --gpu T4 --time-budget {cap} {extra}"
    remote_infer = (f"./build/infer --data data --checkpoint checkpoint.bin "
                    f"--split {split} --num-examples 0 --seq-len {eval_t} "
                    f"--eval-only --strict-seq-len {pool_flag}{ARCH_ARGS} "
                    f"--seed {seed} --compute-dtype fp32")
    return {"pool_extra_argv": extra, "colab_direct_wrapper_argv": direct_wrapper,
            "remote_infer_argv": remote_infer}


def render_colab_preflight(worktree: Path, eval_t: int, split: str,
                           a1_pool: int = 1) -> dict:
    """Parse/render only with dummy values; never execute the rendered command."""
    colab_path = worktree / "colab_run.py"
    C.require_sha(colab_path, SOURCE_PIN_SHAS["colab_run.py"], "colab_run.py")
    colab_sha = C.sha256_file(colab_path)
    spec = importlib.util.spec_from_file_location("_line3_decision_colab_run", colab_path)
    if spec is None or spec.loader is None:
        raise DecisionPackError("colab_module_load")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    templates = argv_templates(eval_t, split, seed="42", cap="900",
                               checkpoint="checkpoint.bin", a1_pool=a1_pool)
    with tempfile.TemporaryDirectory(prefix="l3-decision-argv-") as tmp:
        root = Path(tmp)
        dummy = root / "checkpoint.bin"
        with dummy.open("xb") as handle:
            handle.write(b"CPU-ARGV-RENDER-ONLY-NOT-A-CHECKPOINT\n")
        os.chmod(dummy, 0o600)
        module.REPO_ROOT = str(root)
        parser = module.build_parser()
        wrapper_argv = shlex.split(templates["colab_direct_wrapper_argv"])
        if wrapper_argv[:2] != ["python3", "colab_run.py"]:
            raise DecisionPackError("colab_wrapper_prefix_mismatch")
        args = parser.parse_args(wrapper_argv[2:])
        module.validate_args(parser, args)
        command = module.build_run_command(args)
    required = ["./build/infer ", "--eval-only", "--strict-seq-len",
                f"--seq-len {eval_t}", "--num-examples 0", ARCH_ARGS,
                "--seed 42", "--compute-dtype fp32"]
    if a1_pool:
        required.append("--a1-pool")
    if any(value not in command for value in required) \
            or (not a1_pool and "--a1-pool" in command) \
            or "./build/lm_gold_eval" in command or "./build/train " in command:
        raise DecisionPackError("colab_render_marker_mismatch")
    return {"mode": "parser_and_render_only_command_not_executed",
            "a1_pool": a1_pool,
            "dummy_seed": 42, "dummy_pool_cap_seconds": 900,
            "dummy_checkpoint": "CPU-ARGV-RENDER-ONLY-NOT-A-CHECKPOINT",
            "colab_run_sha256": colab_sha,
            "rendered_command_sha256": hashlib.sha256(command.encode()).hexdigest(),
            "required_markers_present": True,
            "lm_gold_eval_absent": True, "train_absent": True,
            "templates_at_dummy_values": templates}


def build_argv_plan(worktree: Path, git_state: dict, pack_dir: Path,
                    report_path: Path, report_sha: str, split: str, eval_t: int,
                    census: dict, file_info: dict, loader: dict,
                    render: dict, items_path: Path, trained_max_t: int,
                    host_infer: dict | None = None, a1_pool: int = 1,
                    a1_pool_ruling: dict | None = None,
                    mapping_confirmed: bool = False,
                    emitter_replay: dict | None = None,
                    t1009z_cross_check: dict | None = None) -> dict:
    templates = argv_templates(eval_t, split, a1_pool=a1_pool)
    mapping_confirmed = bool(a1_pool == 0 and mapping_confirmed and a1_pool_ruling
                             and a1_pool_ruling.get("mapping_confirmed") is True)
    if a1_pool == 0:
        readout_mapping = {
            "eval_a1_pool": 0,
            "basis": "explicit lead ruling plus pinned canonical Stage-2 emitter replay",
            "train_eval_must_match": True,
            "confirmed": mapping_confirmed,
            "ruling": a1_pool_ruling,
            "infer_flag": None,
            "collector_expected_a1_pool": 0,
            "superseded_t1009z_argv": "DO-NOT-USE for Stage-2; preserved unchanged as producer history",
            "open_gate": None if mapping_confirmed else "valid explicit a1_pool=0 lead ruling required"}
        remaining_gates = [
            "lead pins clean Stage-2 eval HEAD/worktree and exact decision checkpoint SHA/identity/num_params",
            "target device compile plus decision-mode known-answer/determinism smoke under separate GO",
            "lead issues exact ONE-job Colab GO with seed/caps; NO retry and NO Modal",
            "collect log with --expected-a1-pool 0, then parse_infer -> adapter -> unmodified score.py closeout under that GO",
            "lead owns any promotion or rig/main merge"]
    else:
        readout_mapping = {
            "eval_a1_pool": 1,
            "basis": "current format_nl1 A1 producer and infer meta gate",
            "train_eval_must_match": True,
            "confirmed": False,
            "open_gate": ("private/lead-line3-stage2-run-20261229/pool-argv.json "
                          "is DO_NOT_SUBMIT and does not name --a1-pool; lead must "
                          "pin the same a1_pool=1 in training or issue a different "
                          "eval-mapping ruling before any eval GO")}
        remaining_gates = [
            "lead resolves train/eval a1_pool mapping: current unsubmitted training draft omits --a1-pool; eval pack/argv here require a1_pool=1",
            "lead pins clean Stage-2 eval HEAD/worktree and exact decision checkpoint SHA/identity/num_params",
            "target device compile plus decision-mode known-answer/determinism smoke under separate GO",
            "lead issues exact ONE-job Colab GO with seed/caps; NO retry and NO Modal",
            "collect log, then parse_infer -> adapter -> unmodified score.py closeout under that GO",
            "lead owns any promotion or rig/main merge"]
    decision_params = DECISION_NUM_PARAMS
    identity = C.checkpoint_identity(C.LINE3_ROLE_IMAGE_SHA256,
                                     C.LINE3_VOCAB_SHA256)
    private = "<LEAD-GO:private-closeout-dir>"
    items = str(items_path)
    pool_extra = templates["pool_extra_argv"]
    return {
        "schema": SCHEMA_ARGV,
        "status": "DO NOT SUBMIT — CPU prep only; no Stage-2 checkpoint/eval GO",
        "generated_by": {"worktree": str(worktree), **git_state,
                         "tool": str(Path(__file__).resolve()),
                         "tool_sha256": C.sha256_file(Path(__file__).resolve())},
        "authority": {"cpu_only": True, "gpu_used": False, "modal_used": False,
                      "modal_spend": 0.0, "submit_authorized": False,
                      "job_submitted": False, "retry_authorized": False,
                      "official_eval_authorized": False, "promotion": False,
                      "od_eval_only": True, "raw_od_written": False,
                      "stage1_lm_checkpoint_accepted_for_stage2": False,
                      "train_eval_a1_pool_mapping_confirmed": mapping_confirmed},
        "pack": {"path": str(pack_dir), "report_path": str(report_path),
                 "report_sha256": report_sha, "split": split, "eval_T": eval_t,
                 "rows": census["rows"], "files": file_info,
                 "staging_rule": "copy exactly these five files to clean eval data/; no target/outcome/LM meta",
                 "data_manifest_template": {"files": {
                     f"data/{name}": {"sha256": info["sha256"],
                                      "bytes": info["bytes"]}
                     for name, info in sorted(file_info.items())}}},
        "identity": {"vocab_sha256": C.LINE3_VOCAB_SHA256,
                     "role_image_sha256": C.LINE3_ROLE_IMAGE_SHA256,
                     "items_path": items,
                     "items_sha256": C.sha256_file(items_path),
                     "source_sha256": C.OD_SOURCE_SHA256,
                     "score_py_path": str(C.SCORE_PY_PATH),
                     "score_py_sha256": C.SCORE_PY_SHA256,
                     "trained_max_T": trained_max_t,
                     "disclosure_label": C.disclosure_label(eval_t, trained_max_t)},
        "readout_mapping": readout_mapping,
        "canonical_emitter_replay": emitter_replay,
        "t1009z_cross_check": t1009z_cross_check,
        "argv": {**templates,
                 "pool_submit_argv_template": [
                     "python3", "/home/carlid/dev/m5-flash-decision/pool/pool.py",
                     "submit", "--worktree", "<LEAD-GO:clean-stage2-eval-worktree>",
                     "--desc", f"pod-eval-line3: line3 stage2 decision eval T{eval_t}",
                     "--provider", "colab", "--gpu", "T4", "--time-budget", LEAD_CAP,
                     "--extra", pool_extra],
                 "parse_infer_argv_template": [
                     "python3", "evals/od-adapter/parse_infer.py", "--infer-output",
                     "<LEAD-GO:eval-log>", "--items", items, "--out",
                     f"{private}/position_probs.jsonl"],
                 "adapter_argv_template": [
                     "python3", "evals/od-adapter/adapter.py", "--items", items,
                     "--probs", f"{private}/position_probs.jsonl", "--out",
                     f"{private}/predictions.jsonl"],
                 "score_argv_template": [
                     "python3", str(C.SCORE_PY_PATH), f"{private}/predictions.jsonl",
                     "--data", items, "--json"],
                 "strict_collect_eval_only_argv_template": [
                     "python3", "evals/od-adapter/collect_eval_only.py",
                     "--job", "<LEAD-GO:job-id>", "--arm", "line3-stage2-decision",
                     "--worktree", "<LEAD-GO:clean-stage2-eval-worktree>",
                     "--items", items, "--expected-items-sha", C.sha256_file(items_path),
                     "--data-manifest", "<LEAD-GO:data-manifest-json>",
                     "--private", private, "--aggregate-out",
                     f"{private}/aggregate-report.json",
                     "--expected-head", "<LEAD-GO:clean-eval-head>",
                     "--expected-checkpoint", "<LEAD-GO:stage2-decision-checkpoint-sha256>",
                     "--expected-split", split, "--expected-seq-len", str(eval_t),
                     "--expected-a1-pool", str(a1_pool),
                     "--expected-num-params", str(decision_params),
                     "--source", str(C.OD_SOURCE_PATH),
                     "--score", str(C.SCORE_PY_PATH)]},
        "expected_checkpoint_at_future_go": {
            "status": "placeholder only; no Stage-2 checkpoint exists or was read",
            "staging_path_literal": "checkpoint.bin",
            "staging_rule": ("stage the verified Stage-2 decision bytes as "
                             "<clean-eval-worktree>/checkpoint.bin; colab tarball, "
                             "remote argv and strict collector all hardcode this literal name"),
            "file_sha256": "<LEAD-GO:stage2-decision-checkpoint-sha256>",
            "identity_sha256_derived_from_role_vocab": identity,
            "num_params_derived_by_native_layout": decision_params,
            "payload_bytes_derived": decision_params * 4,
            "file_bytes_derived": 92 + decision_params * 4,
            "lm_num_params_rejected": LM_NUM_PARAMS},
        "expected_markers": {
            "meta": f"vocab_size={C.LINE3_VOCAB_SIZE} max_seq_len={eval_t} k_max={C.K_MAX} pad=0 decide=4",
            "loaded_split": f"loaded split '{split}': {census['rows']} examples, max_seq_len={eval_t} k_max={C.K_MAX}",
            "eval_only": "eval_only_mode: predictions_only",
            "running": f"running eval_probs on {census['rows']} examples (batch-1, fixed order)...",
            "infer_examples": f"infer_examples:  {census['rows']}",
            "infer_metrics": "infer_metrics: predictions_only (no target/outcome files)",
            "loaded_checkpoint": "loaded checkpoint: checkpoint.bin",
            "remote_exit_any_of": ["REMOTE_EXIT_CODE=0", "REMOTE EXIT: 0"],
            "role": f"role_image_sha256: {C.LINE3_ROLE_IMAGE_SHA256}",
            "vocab": f"vocab_sha256: {C.LINE3_VOCAB_SHA256}",
            "model_params": f"params={decision_params}",
            "a1_pool": f"a1_pool={a1_pool}",
            "compute_dtype": "compute_dtype: fp32",
            "example_lines": census["rows"],
            "option_probability_values": census["option_probability_values_sum_k"],
            "score_items_and_predicted": census["rows"]},
        "forbidden_markers": ["infer_nll:", "infer_acc:", "./build/lm_gold_eval",
                              "lm_mode_required=1"],
        "native_loader": loader,
        "host_infer_preflight": host_infer,
        "argv_render_preflight": render,
        "remaining_gates": remaining_gates,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-T", dest="eval_t", type=int, default=0,
                        help="0 derives strict longest row; otherwise must equal it")
    parser.add_argument("--items", default=None)
    parser.add_argument("--items-sha256", default=None)
    parser.add_argument("--source", default=None)
    parser.add_argument("--vocab", default=None)
    parser.add_argument("--arm-meta", default=None)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--word-level", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--split", default=C.DEFAULT_SPLIT)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--argv-plan", default=None)
    parser.add_argument("--loader-probe-bin", default=None)
    parser.add_argument("--loader-probe-src", default=None)
    parser.add_argument("--infer-host-bin", default=None)
    parser.add_argument("--infer-host-src", default=None)
    parser.add_argument("--lm-reference-pack", default=None)
    parser.add_argument("--lm-reference-report", default=None)
    parser.add_argument("--a1-pool", type=int, choices=(0, 1), default=None,
                        help="runtime readout; default 1 preserves producer history")
    parser.add_argument("--a1-pool-ruling", default=None)
    parser.add_argument("--a1-pool-ruling-sha256", default=None)
    parser.add_argument("--canonical-emitter", default=None)
    parser.add_argument("--t1009z-reference-pack", default=None)
    parser.add_argument("--t1009z-reference-report", default=None)
    parser.add_argument("--t1009z-reference-argv", default=None)
    return parser


def _preflight_outputs(args) -> None:
    for label, value in (("out_dir", args.out_dir), ("report", args.report),
                         ("argv_plan", args.argv_plan)):
        if value is not None and os.path.lexists(value):
            raise DecisionPackError("output_exists_O_EXCL", detail=label)


def run(args) -> int:
    synthetic = bool(args.synthetic)
    real = not synthetic
    a1_pool = 1 if args.a1_pool is None else args.a1_pool
    a1_pool_ruling = None
    t1009z_reference = None
    emitter_replay = None
    t1009z_cross_check = None
    mapping_confirmed = False
    mode0_args = ("a1_pool_ruling", "a1_pool_ruling_sha256", "canonical_emitter",
                  "t1009z_reference_pack", "t1009z_reference_report",
                  "t1009z_reference_argv")
    if a1_pool != 0 and any(getattr(args, name) for name in mode0_args):
        raise DecisionPackError("a1_pool0_args_require_mode0")
    if isinstance(args.eval_t, bool) or not 0 <= args.eval_t <= 65535:
        raise DecisionPackError("eval_T_out_of_range")
    if real:
        required = ("argv_plan", "loader_probe_src", "infer_host_src",
                    "lm_reference_pack", "lm_reference_report")
        if any(getattr(args, name) is None for name in required):
            raise DecisionPackError("real_mode_requires_full_verification_args")
        if a1_pool == 0 and any(not getattr(args, name) for name in mode0_args):
            raise DecisionPackError("real_a1_pool0_requires_ruling_emitter_and_t1009z_refs")
        if args.loader_probe_bin or args.infer_host_bin:
            raise DecisionPackError("real_mode_compiles_probes_from_source")
        loader_src = Path(args.loader_probe_src).resolve()
        host_src = Path(args.infer_host_src).resolve()
        if loader_src != (WORKTREE / "tools/line3_decision_eval_loader.cpp").resolve() \
                or host_src != (WORKTREE / "tools/line3_decision_infer_host.cpp").resolve():
            raise DecisionPackError("real_mode_probe_source_outside_pinned_head")
        git_state = _git_state(WORKTREE)
        if git_state["dirty"]:
            raise DecisionPackError("real_mode_worktree_dirty")
        for relative, expected_sha in sorted(SOURCE_PIN_SHAS.items()):
            C.require_sha(WORKTREE / relative, expected_sha, f"pinned source {relative}")
        if a1_pool == 0:
            a1_pool_ruling = verify_a1_pool0_ruling(
                Path(args.a1_pool_ruling), args.a1_pool_ruling_sha256)
            t1009z_reference = verify_t1009z_reference(
                Path(args.t1009z_reference_pack), Path(args.t1009z_reference_report),
                Path(args.t1009z_reference_argv), args.split)
            C.require_sha(Path(args.canonical_emitter), CANONICAL_EMITTER_SHA256,
                          "canonical Stage-2 emitter (pre-run)")
            mapping_confirmed = True
    else:
        git_state = {"head": None, "tree": None, "dirty": "synthetic"}
        if args.argv_plan or args.loader_probe_bin or args.loader_probe_src \
                or args.lm_reference_pack or args.lm_reference_report \
                or any(getattr(args, name) for name in mode0_args):
            raise DecisionPackError("real_only_verification_arg_in_synthetic_mode")
        if not (args.items and args.vocab and args.arm_meta):
            raise DecisionPackError("synthetic_requires_items_vocab_arm_meta")
        if not (args.word_level or args.tokenizer):
            raise DecisionPackError("synthetic_requires_word_level_or_tokenizer")
    if not real and bool(args.infer_host_bin) != bool(args.infer_host_src):
        raise DecisionPackError("infer_host_bin_and_src_required_together")
    _preflight_outputs(args)
    C.require_sha(C.SCORE_PY_PATH, C.SCORE_PY_SHA256, "score.py (pre-run)")

    if real:
        items_path = Path(args.items) if args.items else od_census.CANONICAL_ITEMS_PATH
        source_path = Path(args.source) if args.source else C.OD_SOURCE_PATH
        vocab_path = Path(args.vocab) if args.vocab else C.LINE3_ARM_DIR / "vocab.json"
        arm_meta_path = Path(args.arm_meta) if args.arm_meta else C.LINE3_ARM_DIR / "meta.json"
        tokenizer_path = Path(args.tokenizer) if args.tokenizer else C.LINE3_TOKENIZER_PATH
        if not args.items_sha256:
            raise DecisionPackError("real_mode_requires_items_sha256")
        if args.items_sha256 != od_census.CANONICAL_ITEMS_SHA256:
            raise DecisionPackError("canonical_items_sha256_not_pinned")
        C.require_sha(items_path, od_census.CANONICAL_ITEMS_SHA256, "canonical items")
        C.require_sha(source_path, C.OD_SOURCE_SHA256, "OD source")
        C.require_sha(vocab_path, C.LINE3_VOCAB_SHA256, "Line-3 vocab")
        C.require_sha(arm_meta_path, C.LINE3_ARM_META_SHA256, "Line-3 arm meta")
        C.require_sha(tokenizer_path, C.LINE3_TOKENIZER_SHA256, "tokenizer")
    else:
        items_path = Path(args.items)
        source_path = None
        vocab_path = Path(args.vocab)
        arm_meta_path = Path(args.arm_meta)
        tokenizer_path = Path(args.tokenizer) if args.tokenizer else None

    fmt, fnl, adapter_mod, _ = C.load_formatter(WORKTREE, verify_pins=real)
    vocab_bytes = vocab_path.read_bytes()
    vocab_sha = hashlib.sha256(vocab_bytes).hexdigest()
    vocab = fmt.load_vocab_json(vocab_path)
    arm_meta = json.loads(arm_meta_path.read_text(encoding="utf-8"))
    trained_max_t = arm_meta.get("max_seq_len")
    if not isinstance(trained_max_t, int) or isinstance(trained_max_t, bool) \
            or trained_max_t < 1:
        raise DecisionPackError("trained_max_T_invalid")
    if real and trained_max_t != C.LINE3_TRAINED_MAX_T:
        raise DecisionPackError("trained_max_T_pin_mismatch")
    k_max = arm_meta.get("k_max", fmt.K_MAX)
    if k_max != C.K_MAX or len(vocab) != arm_meta.get("vocab_size"):
        raise DecisionPackError("arm_k_or_vocab_mismatch")
    if real and len(vocab) != C.LINE3_VOCAB_SIZE:
        raise DecisionPackError("arm_vocab_pin_mismatch")
    pad_id = arm_meta.get("pad_token", arm_meta.get("pad_id", -1))
    unk_id = arm_meta.get("unk_token", arm_meta.get("unk_id", -1))
    if (pad_id, unk_id) != (C.PAD_ID, C.UNK_ID):
        raise DecisionPackError("arm_special_id_mismatch")
    roles = fmt.build_option_roles(vocab, k_max)
    if roles["role_image_sha256"] != arm_meta.get("option_roles", {}).get("role_image_sha256"):
        raise DecisionPackError("role_image_mismatch_vs_arm_meta")
    if real and roles["role_image_sha256"] != C.LINE3_ROLE_IMAGE_SHA256:
        raise DecisionPackError("role_image_pin_mismatch")
    tok = fnl.WordLevelTokenizer(vocab) if args.word_level else \
        fnl.load_tokenizer_module(tokenizer_path, vocab)

    items = C.load_jsonl(items_path)
    if not items:
        raise DecisionPackError("items_empty")
    if real:
        if len(items) != od_census.CANONICAL_ITEMS_COUNT:
            raise DecisionPackError("canonical_count_mismatch")
        item_ids = [item["id"] for item in items]
        if len(set(item_ids)) != len(item_ids) or \
                C.sha256_texts(item_ids) != od_census.CANONICAL_ITEMS_ID_LIST_SHA256:
            raise DecisionPackError("canonical_id_list_mismatch")
        source_rows = C.load_jsonl(source_path)
        if len(source_rows) != od_census.SOURCE_ROW_COUNT:
            raise DecisionPackError("source_count_mismatch")
        source_by_id = {row["id"]: row for row in source_rows}
        source_positions = {row["id"]: i for i, row in enumerate(source_rows)}
        if any(item["id"] not in source_by_id or item != source_by_id[item["id"]]
               for item in items):
            raise DecisionPackError("items_not_exact_source_subset")
        positions = [source_positions[item["id"]] for item in items]
        if positions != sorted(positions):
            raise DecisionPackError("items_order_differs_from_source")

    records = build_records(items, fmt, fnl, tok, roles, unk_id, pad_id, k_max)
    census = derive_census(records, trained_max_t)
    derived_t = census["max_valid_len"]
    eval_t = args.eval_t or derived_t
    if eval_t != derived_t:
        raise DecisionPackError("eval_T_not_strict_longest",
                                detail=f"argv={eval_t} derived={derived_t}")
    ceiling = od_census.max_safe_eval_t(od_census.LINE3_N_HEADS,
                                       od_census.EVAL_BATCH)
    if eval_t > ceiling:
        raise DecisionPackError("eval_T_above_capacity_ceiling")
    if census["unk_valid_region_tokens"] or census["unk_description_gold_tokens"]:
        raise DecisionPackError("unk_census_nonzero")
    padded_rows = [lp.emit_row_at_t(record, items[record["index"]], eval_t,
                                    fmt, fnl, tok, pad_id) for record in records]
    meta = build_decision_meta(arm_meta, vocab, roles, records, eval_t,
                               args.split, vocab_sha, fmt, k_max, a1_pool=a1_pool)
    out_dir = Path(args.out_dir)
    file_info = write_pack_dir(out_dir, args.split, meta, vocab_bytes,
                               padded_rows, records, eval_t)
    verified = verify_pack_dir(out_dir, args.split, meta, vocab_bytes, items,
                               records, eval_t, fmt, fnl, tok, roles,
                               len(vocab), pad_id, unk_id, a1_pool=a1_pool)

    loader = None
    reference = None
    render = None
    host_infer = None
    host_log = None
    if real:
        loader = run_compiled_native_loader(
            Path(args.loader_probe_src), out_dir, args.split,
            eval_t, len(items), k_max, a1_pool=a1_pool, census=census)
        loader["binary_is_fresh_from_pinned_source"] = True
        host_infer, host_log = run_compiled_host_infer(
            Path(args.infer_host_src), out_dir, args.split, eval_t, len(items),
            expected_decision_params=DECISION_NUM_PARAMS, a1_pool=a1_pool)
        host_infer["binary_is_fresh_from_pinned_source"] = True
        reference = cross_check_lm_reference(
            Path(args.lm_reference_pack), Path(args.lm_reference_report),
            out_dir, args.split)
        render = render_colab_preflight(WORKTREE, eval_t, args.split, a1_pool=a1_pool)
        if a1_pool == 0:
            emitter_replay = replay_canonical_emitter(
                Path(args.canonical_emitter), items, records, meta, tok, fmt,
                eval_t, pad_id, k_max, out_dir, args.split)
            t1009z_cross_check = cross_check_t1009z(
                Path(args.t1009z_reference_pack), Path(args.t1009z_reference_report),
                Path(args.t1009z_reference_argv), out_dir, args.split)
    elif args.infer_host_bin:
        host_infer, host_log = run_host_infer(
            Path(args.infer_host_bin), Path(args.infer_host_src), out_dir,
            args.split, eval_t, len(items), expected_decision_params=None)
    replay = replay_parse_adapter(
        WORKTREE, items, verified["lens"], verified["ks"], eval_t, adapter_mod,
        log_text=host_log,
        log_mode=(host_infer["mode"] if host_infer else
                  "python_synthetic_shape_replay_only_not_model_output"))
    C.require_sha(C.SCORE_PY_PATH, C.SCORE_PY_SHA256, "score.py (post-run)")

    report = {
        "schema": SCHEMA_REPORT,
        "verdict": "PASS__DECISION_PACK_BUILT_AND_VERIFIED",
        "aggregate_only": True,
        "raw_od_ids_prose_prompts_option_text_or_token_strings_in_report": False,
        "synthetic": synthetic,
        "line": "line3", "stage": "stage2-decision-eval-prep",
        "split": args.split, "eval_T": eval_t, "trained_max_T": trained_max_t,
        "label": C.disclosure_label(eval_t, trained_max_t),
        "eval_T_derivation": {
            "rule": "strict longest valid A1 row; no truncation; argv T must equal derived T",
            "derived_T": derived_t, "argv_T": args.eval_t, "effective_T": eval_t,
            "unique_longest_row": census["max_valid_len_unique"],
            "longest_original_row_index": census["max_valid_len_original_row_index"],
            "capacity_constraint": "T*T*n_heads*batch < 2^31-1",
            "max_safe_T_B1_H16": ceiling, "within_capacity": True},
        "census": census,
        "identity": {"worktree": str(WORKTREE), **git_state,
                     "a1_pool": a1_pool,
                     "a1_pool_ruling": a1_pool_ruling,
                     "t1009z_reference": t1009z_reference,
                     "items_path": str(items_path),
                     "items_sha256": C.sha256_file(items_path),
                     "source_path": str(source_path) if source_path else None,
                     "source_sha256": C.OD_SOURCE_SHA256 if real else None,
                     "vocab_path": str(vocab_path), "vocab_sha256": vocab_sha,
                     "vocab_size": len(vocab),
                     "role_image_sha256": roles["role_image_sha256"],
                     "arm_meta_path": str(arm_meta_path),
                     "arm_meta_sha256": C.sha256_file(arm_meta_path),
                     "tokenizer_path": str(tokenizer_path) if tokenizer_path else "word-level",
                     "tokenizer_sha256": C.sha256_file(tokenizer_path) if tokenizer_path else None,
                     "formatter_sha256": dict(sorted(C.FORMATTER_PIN_SHAS.items())),
                     "source_pin_sha256": dict(sorted(SOURCE_PIN_SHAS.items())) if real else {},
                     "score_py_sha256": C.SCORE_PY_SHA256,
                     "score_py_invoked": False},
        "pack_dir": str(out_dir), "pack_files": file_info,
        "verification": {"on_disk_rows": len(verified["lens"]),
                         "on_disk_k_rows": len(verified["ks"]),
                         "native_loader": loader,
                         "host_infer": host_infer,
                         "lm_reference_cross_check": reference,
                         "canonical_emitter_replay": emitter_replay,
                         "t1009z_cross_check": t1009z_cross_check,
                         "parse_adapter_replay": replay,
                         "colab_render_preflight": render},
        "authority": {"pack_built": True, "cpu_prep_only": True,
                      "submit_authorized": False, "job_submitted": False,
                      "retry_authorized": False, "gpu_used": False,
                      "modal_used": False, "modal_spend": 0.0,
                      "od_eval_only": True, "raw_od_written": False,
                      "train_eval_a1_pool_mapping_confirmed": mapping_confirmed,
                      "official_scoring_run": False, "promotion": False},
    }
    report_path = Path(args.report)
    report_sha = C.write_json_600_oxcl(report_path, report)
    argv_plan_sha = None
    if real:
        plan = build_argv_plan(WORKTREE, git_state, out_dir, report_path,
                               report_sha, args.split, eval_t, census, file_info,
                               loader, render, items_path, trained_max_t,
                               host_infer=host_infer, a1_pool=a1_pool,
                               a1_pool_ruling=a1_pool_ruling,
                               mapping_confirmed=mapping_confirmed,
                               emitter_replay=emitter_replay,
                               t1009z_cross_check=t1009z_cross_check)
        argv_plan_sha = C.write_json_600_oxcl(Path(args.argv_plan), plan)
    print(json.dumps({"verdict": report["verdict"], "eval_T": eval_t,
                      "a1_pool": a1_pool, "rows": len(items),
                      "option_probability_values": census["option_probability_values_sum_k"],
                      "file_sha256": {name: info["sha256"] for name, info in file_info.items()},
                      "report_sha256": report_sha,
                      "argv_plan_sha256": argv_plan_sha}, sort_keys=True))
    return 0


def _output_paths(args) -> dict[str, Path | None]:
    return {"pack": Path(args.out_dir), "report": Path(args.report),
            "argv": Path(args.argv_plan) if args.argv_plan else None}


def _output_existence(args) -> dict[str, bool]:
    return {label: path is not None and os.path.lexists(path)
            for label, path in _output_paths(args).items()}


def _cleanup_failed_outputs(args, preexisting: dict[str, bool]) -> None:
    """Remove only outputs absent before this invocation; never recursive delete."""
    split = args.split
    pack_names = ("meta.json", "vocab.json", f"{split}_tokens.bin",
                  f"{split}_len.bin", f"{split}_k.bin")
    for label, path in _output_paths(args).items():
        if path is None or preexisting.get(label, False) or not os.path.lexists(path):
            continue
        try:
            if label == "pack" and path.is_dir() and not path.is_symlink():
                for name in pack_names:
                    candidate = path / name
                    if candidate.is_file() or candidate.is_symlink():
                        candidate.unlink()
                path.rmdir()  # fails closed if any unexpected entry remains
            elif path.is_file() or path.is_symlink():
                path.unlink()
        except OSError:
            pass


def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)
    preexisting = _output_existence(args)
    try:
        return run(args)
    except DecisionPackError as exc:
        _cleanup_failed_outputs(args, preexisting)
        print(str(exc), file=sys.stderr)
        return 2
    except C.Line3EvalError as exc:
        _cleanup_failed_outputs(args, preexisting)
        print(f"DECISION_PACK_ABORT category=pin_or_io detail={exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        _cleanup_failed_outputs(args, preexisting)
        print(f"DECISION_PACK_ABORT category=internal_error detail={type(exc).__name__}",
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
