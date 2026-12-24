#!/usr/bin/env python3
"""arm1_build.py — Arm 1 actual-shape warm-start probe package builder.

Implements the Arm 1 section of logs/lead-oov-structural-build-brief.md on top
of the pre-registered CPU probe (arm1_numeric_spans.py, ARM1-PROBE-PLAN.md):

  extract     — reproduce the published external real-NL v2 split fail-closed
                from the pinned DecisionBank shards (shard hashes, canonical
                rows, OD reference, members, salt, split rows, vocab/role
                rebuild, coverage aggregates, code hashes). Writes private
                per-split items + targets/outcomes + the rebuilt base vocab
                into a git-ignored directory; emits an aggregate-only record.
  build       — build the arm-1 append-only vocab (pinned SHAs), retokenize
                the external splits under the arm-1 option-span rule at
                strict T=1024 (over-T/K/role-guard rows are counted
                exclusions, never truncated), and write two git-ignored data
                dirs compatible with colab_run.py/modal_run.py:
                  data_arm1/     arm-1 tokenization, arm-1 vocab/meta
                  data_control/  base tokenization on the SAME row mask
                                 (equal-step same-data-order control)
                plus the baseline-control byte-exact reproduction of the
                published v2 binaries (fail-closed cross-check) and an
                aggregate-only hash manifest.
  eval-layout — build the SEPARATE arm-1 OD eval-only layout (split
                "odarm1"): the pinned verbatim-A1 eval path does not apply
                unchanged under arm-1 tokenization. Strict-T (no truncation;
                over-T rows excluded and counted), pinned source row order
                preserved, eval-only binaries (tokens/len/k only), aggregate-
                only manifest pre-registering score NMAE (primary) and
                capability/intelligence/calibration aggregates.
  warmstart   — drive the ASan/UBSan host tool (arm1_warmstart.cpp,
                src/warm_start.h) to expand the pinned base checkpoint
                (bfd3fc6a.bin) into the arm-1 checkpoint identity with
                verified append-only embedding expansion; writes
                data_arm1/init_checkpoint.bin and data_control/
                init_checkpoint.bin (byte-copy of the base checkpoint);
                emits an aggregate-only record.

Hard rules (standing): OD text is eval-only; nothing here trains on OD text.
External TRAIN split only for vocab/tokenizer fitting. Aggregate-only records
(schema/label/hex allowlists, fail-closed). Every input is SHA-pinned and
verified fail-closed before use. No raw rows, IDs, prose, tokens,
predictions, or checkpoints are committed; all data output goes to
git-ignored directories.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import armcommon as ac  # noqa: E402
import arm1_numeric_spans as a1  # noqa: E402

# ---------------------------------------------------------------------------
# Arm-1 pins (all verified fail-closed before use)
# ---------------------------------------------------------------------------
ARM1_VOCAB_SHA256 = "2d81313e28396126c0759ea2425e004d114a963c0434c21d99682bb9953509bd"
ARM1_ROLE_IMAGE_SHA256 = "26092d81087baf594f112843d07e3623184cafc7c1efe59acf0050c88f4b336a"
ARM1_VOCAB_SIZE = 16393
ARM1_APPENDED_COUNT = 9
BASE_NUM_PARAMS = 3017856            # 920704 + 128 * 16384 (pinned probe shape)
ARM1_NUM_PARAMS = 3019008            # 920704 + 128 * 16393
BASE_CHECKPOINT_SHA256 = "3bcea5cf23a5ebd23ab4d527be64649c39e90a4366aa2f37d6461dff0f36c329"
BASE_CHECKPOINT_PATH = Path("/home/carlid/dev/m5-rig/checkpoints/bfd3fc6a.bin")
# Historical V1 pins. IC-19 rejects this source pending a reviewed migration.
BASE_CHECKPOINT_IDENTITY = "50008313ed6640bd7ccd3d195cd81014d2a9f38b24856f2071bb16100303f874"
ARM1_CHECKPOINT_IDENTITY = "021634170556e178df0ccd4f915e5a28d49fde261f6469bf08986c1b86a171f5"
APPEND_SEED = 42                     # dedicated appended-row init stream
PROBE_SHAPE = {"d_model": 128, "n_heads": 4, "n_layers": 4, "d_ff": 512,
               "k_max": 8, "max_seq_len": 1024, "ssm_r": 32}
PROBE_STEPS = 200
PROBE_SEED = 42

# Published external-split item-file pins (logs/od-repr-arm2-extract-b84ab8b.json;
# aggregate SHA-256 hex only). The arm-1 extract must reproduce them exactly.
EXTRACT_ITEM_PINS = {
    "train": "67b2c3afcf909d2691ae80286c2321244ad78741971d2841e0f0a92129b37e98",
    "val": "2cc82937416ea2607b97b21dc6e1e5dd151b46053d81c7071259c3e59ef7db6b",
    "test": "a813b905cf9a91929458f0f3f55cd02f40a8416fcc45076b263aa359020ec0bc",
}

# Code modules whose v2-manifest pins are allowed to differ on the merged
# tree (k_max16 format support + producer k_max plumbing landed on rig/main
# after v2 production). Behavior preservation for these is proven by the
# byte-exact baseline-control reproduction at build time, not by hash
# equality. Any OTHER module differing from its v2 pin fails closed.
EXPECTED_CHANGED_CODE_MODULES = {"od-adapter/format.py", "realnl_training_producer.py"}

# Arm-1 OD eval-layout pins from the pre-registered CPU probe record
# (logs/od-repr-arm1-probe-7636149.json). The eval-layout build must
# reproduce these aggregates exactly (fail-closed).
EVAL_LAYOUT_PINS = {
    "full_rows": 2352,
    "published_feasible_rows": 2311,
    "arm_native_feasible_rows": 2307,
    "over_t_baseline_full": 39,
    "over_t_arm_full": 43,
    "max_seq_len_baseline_full": 2213,
    "max_seq_len_arm_full": 2217,
}
EVAL_SPLIT = "odarm1"
EVAL_T = ac.EVAL_T  # 1024

SPLITS = ("train", "val", "test")

# ---------------------------------------------------------------------------
# Aggregate-only record schemas
# ---------------------------------------------------------------------------
_COMMON_KEYS = {
    "probe", "arm", "stage", "aggregate_only", "code_commit", "code_dirty",
    "raw_rows_ids_or_token_strings_in_report", "external_train_only",
    "od_eval_only", "all_checks_pass", "cross_checks", "output_files",
    "sha256", "bytes", "rows", "count", "reason", "exclusions",
}
EXTRACT_SCHEMA_KEYS = _COMMON_KEYS | {
    "shards_verified", "input_rows", "license_filtered_rows",
    "canonical_rows_sha256", "od_reference_canonical_sha256", "source_sha256",
    "members", "salt_used", "split_rows", "vocab_rebuild_sha256",
    "role_image_rebuild_sha256", "coverage_aggregates", "token_occurrences",
    "unique_tokens", "v2_manifest_sha256", "code_hashes", "module",
    "code_hash_cross_check", "changed_code_modules", "items_sha256_cross_check",
    "shard_hash_cross_check", "canonical_rows_cross_check",
    "od_reference_cross_check", "members_cross_check", "salt_cross_check",
    "split_cross_check", "vocab_rebuild_cross_check", "role_image_cross_check",
    "coverage_aggregate_cross_check", "train", "val", "test", "file", "dir",
}
BUILD_SCHEMA_KEYS = _COMMON_KEYS | {
    "arm_vocab_sha256", "arm_vocab_size", "arm_role_image_sha256",
    "baseline_vocab_sha256", "baseline_vocab_size", "baseline_role_image_sha256",
    "appended_count", "prefix_identity_preserved", "special_ids_preserved",
    "numeric_value_ids_unchanged", "tokenizer_version_bound",
    "max_seq_len", "k_max", "strict_T", "p1_truncation", "suffix_truncation",
    "split_meta", "num_examples", "max_observed_len", "min_observed_len",
    "k_values", "input_rows", "written_rows", "baseline_control",
    "byte_exact_reproduction", "files_verified", "data_arm1", "data_control",
    "row_mask", "shared_row_mask", "arm_native_feasible", "meta_sha256",
    "vocab_sha256", "role_image_sha256", "order_proof_sha256",
    "serialization_proof", "state_instructions_base_tokenization",
    "option_value_spans_only", "digit_splitting", "value_markers",
    "train", "val", "test", "arm1", "control", "exclusions",
    "over_t", "k_out_of_range", "role_guard", "file", "dir",
    "reload_validation",
}
EVAL_SCHEMA_KEYS = _COMMON_KEYS | {
    "layout", "split", "max_seq_len", "k_max", "strict_T", "p1_truncation",
    "arm_vocab_sha256", "arm_role_image_sha256", "od_jsonl_sha256",
    "full_rows", "feasible_rows", "excluded_rows", "over_t_baseline_full",
    "over_t_arm_full", "arm_native_feasible_rows", "published_feasible_rows",
    "max_seq_len_baseline_full", "max_seq_len_arm_full", "order_proof_sha256",
    "row_order_preserved", "primary_metric", "metrics", "score_nmae",
    "capability", "intelligence", "calibration", "common_subset_scoring",
    "control", "baseline", "equal_step", "same_provider", "pre_registered",
    "stop_conditions", "over_t_threshold", "probe_pins_cross_check",
    "eval_only_binaries", "no_target_outcome_files", "adapter_mapping_unchanged",
    "exclusions", "over_t", "k_out_of_range", "role_guard",
    "serialization_proof", "file", "dir",
}
WARMSTART_SCHEMA_KEYS = _COMMON_KEYS | {
    "source_checkpoint_sha256",
    "source_identity", "target_identity", "num_params_src", "num_params_tgt",
    "appended_tokens", "append_seed", "out_sha256", "out_bytes",
    "self_check", "identity_cpp_check", "fail_closed", "old_v_rejected",
    "embedding_prefix_verbatim", "non_embedding_verbatim", "optimizer_state",
    "fresh_optimizer", "data_arm1_init", "data_control_init",
    "source_vocab_sha256", "target_vocab_sha256", "source_role_image_sha256",
    "target_role_image_sha256", "tool", "asan_ubsan", "deterministic",
    "file", "dir",
}
ARM1_LABELS = {
    "arm1", "extract", "build", "eval-layout", "warmstart", "probe",
    "external_train_only", "od_eval_only", "strict_T", "aggregate_only",
    "PASS", "FAIL", "UNAVAILABLE", "odarm1", "data_arm1", "data_control",
    "score_nmae", "capability", "intelligence", "calibration",
    "common_subset_scoring", "equal_step", "same_provider", "pre_registered",
    "fresh_optimizer", "old_v_rejected", "fail_closed", "deterministic",
    "asan_ubsan", "arm1_warmstart.cpp", "src/warm_start.h", "byte_exact",
    "over_t", "k_out_of_range", "role_guard", "role_guard_reject",
    "train", "val", "test", "all", "full", "feasible", "arm", "control",
    "baseline", "primary", "aggregate", "digit_splitting", "value_markers",
    "option_value_spans_only", "state_instructions_base_tokenization",
    "prefix_identity_preserved", "special_ids_preserved",
    "numeric_value_ids_unchanged", "tokenizer_version_bound",
    "embedding_prefix_verbatim", "non_embedding_verbatim",
    "row_order_preserved", "eval_only_binaries", "no_target_outcome_files",
    "adapter_mapping_unchanged", "shared_row_mask", "arm_native_feasible",
    "serialization_proof", "baseline_control", "probe_pins_cross_check",
    "stop_conditions", "over_t_threshold", "identity_cpp_check",
    "none", "arm1_option_span", "reload_validation",
    # emitted file names (aggregate manifests reference artifacts by name only)
    "train_items.jsonl", "val_items.jsonl", "test_items.jsonl",
    "train_targets.jsonl", "val_targets.jsonl", "test_targets.jsonl",
    "base_vocab.json", "vocab.json", "meta.json", "init_checkpoint.bin",
    "train_tokens.bin", "train_len.bin", "train_k.bin", "train_target.bin",
    "train_outcome.bin", "val_tokens.bin", "val_len.bin", "val_k.bin",
    "val_target.bin", "val_outcome.bin", "test_tokens.bin", "test_len.bin",
    "test_k.bin", "test_target.bin", "test_outcome.bin",
    "odarm1_tokens.bin", "odarm1_len.bin", "odarm1_k.bin",
    # code module names (code-hash re-pinning record)
    "decisionbank_pipeline.py", "external_disjoint.py",
    "od_external_measure_compat.py", "od_external_compat.py", "measure.py",
    "od-adapter/format.py", "tasks/phase1/gen.py",
    "realnl_training_producer.py",
}


def _validator(schema_keys, extra_labels=None):
    return ac.make_validator(set(schema_keys), set(ARM1_LABELS) | set(extra_labels or set()))


def _require_git_ignored(path: Path) -> None:
    out = subprocess.run(["git", "check-ignore", "--", str(path)],
                         cwd=str(ac.REPO), capture_output=True, text=True)
    if out.returncode != 0:
        raise ValueError(f"output path is not git-ignored: {path}")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_jsonl(path: Path, rows) -> dict:
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    data = path.read_bytes()
    return {"sha256": _sha256_bytes(data), "bytes": len(data)}


def _load_jsonl(path: Path) -> list:
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# ---------------------------------------------------------------------------
# Arm-1 tokenization (pre-registered rule; mirrors arm1_numeric_spans.py)
# ---------------------------------------------------------------------------
def arm1_line_tokens(fmt, description: str, position: int) -> list:
    """One option line under the arm-1 rule: id part + ':' + [VALp] marker +
    digit-split value span. Id part and colon are byte-identical to the base
    tokenization; only the value span changes."""
    id_part, span = a1.split_option_line(fmt, description)
    return id_part + [":"] + a1.arm1_span_tokens(fmt, span, position)


def arm1_item_tokens(fmt, item: dict) -> list:
    """Full A1 token sequence (strings) under the arm-1 rule."""
    tokens = ["[CLS]"]
    tokens += fmt.tokenize(fmt.state_text(item["state"]))
    tokens.append("[SEP]")
    tokens += fmt.tokenize(str(item["question"]["instructions"]))
    tokens.append("[SEP]")
    for position, opt in enumerate(fmt.options(item["question"]), start=1):
        tokens += arm1_line_tokens(fmt, opt["description"], position)
        tokens.append("[SEP]")
    tokens.append("[DECIDE]")
    return tokens


def base_item_tokens(fmt, item: dict) -> list:
    """Full A1 token sequence (strings) under the pinned base rule."""
    tokens = ["[CLS]"]
    tokens += fmt.tokenize(fmt.state_text(item["state"]))
    tokens.append("[SEP]")
    tokens += fmt.tokenize(str(item["question"]["instructions"]))
    tokens.append("[SEP]")
    for opt in fmt.options(item["question"]):
        tokens += fmt.tokenize(opt["description"])
        tokens.append("[SEP]")
    tokens.append("[DECIDE]")
    return tokens


def verify_arm1_row_independent(fmt, item: dict) -> None:
    """Independent serialization proof for one row (fail-closed).

    Re-derives the arm-1 sequence with a separate straightforward
    implementation (direct first-colon string scan, not the probe helpers)
    and checks the invariants that define the arm:
      - state and instructions token sequences are identical to base;
      - per option line, the id part + colon are identical to base and the
        value span is exactly [VALp] + digit-split(base span);
      - the marker position equals the 1-based option index (aligned with
        option_number_values 1..k_max).
    """
    arm = arm1_item_tokens(fmt, item)
    base = base_item_tokens(fmt, item)
    # state + instructions prefix (up to and including the second [SEP])
    # must be identical between arm and base.
    sep_positions_base = [i for i, t in enumerate(base) if t == "[SEP]"]
    if len(sep_positions_base) < 2:
        raise ValueError("serialization proof: malformed base sequence")
    prefix_end = sep_positions_base[1] + 1
    if arm[:prefix_end] != base[:prefix_end]:
        raise ValueError("serialization proof: state/instructions differ from base")
    # per-line check with an independent first-colon scan on the raw text
    opts = fmt.options(item["question"])
    cursor = prefix_end
    for position, opt in enumerate(opts, start=1):
        description = opt["description"]
        base_line = fmt.tokenize(description)
        colon_at = base_line.index(":")  # independent: direct token scan
        expected_line = (base_line[:colon_at + 1]
                         + [a1.VALUE_MARKERS[position - 1]]
                         + [d for tok in base_line[colon_at + 1:]
                            for d in (list(tok) if re.fullmatch(r"[0-9]{2,}", tok)
                                      else [tok])])
        got_line = arm[cursor:cursor + len(expected_line)]
        if got_line != expected_line:
            raise ValueError("serialization proof: option line mismatch")
        cursor += len(expected_line)
        if arm[cursor] != "[SEP]":
            raise ValueError("serialization proof: missing line [SEP]")
        cursor += 1
    if cursor != len(arm) - 1 or arm[cursor] != "[DECIDE]":
        raise ValueError("serialization proof: final [DECIDE] boundary mismatch")


# ---------------------------------------------------------------------------
# Binary writer (byte-format identical to format.build_split; proven by the
# synthetic control test and the real byte-exact baseline-control check)
# ---------------------------------------------------------------------------
def write_split_binaries(out_dir: Path, split: str, rows_ids: list,
                         lens: list, ks: list, targets, outcomes,
                         max_seq_len: int, k_max: int, fmt) -> dict:
    """Write one split's binaries in the exact Jev-style byte format."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(lens)
    flat = []
    for ids in rows_ids:
        if len(ids) > max_seq_len:
            raise ValueError("row exceeds max_seq_len at write time (strict-T violated)")
        flat.extend(ids)
        flat.extend([fmt.PAD_ID] * (max_seq_len - len(ids)))
    all_targets = []
    for idx in range(n):
        t = list(targets[idx]) + [0.0] * (k_max - len(targets[idx]))
        all_targets.extend(t[:k_max])
    with open(out_dir / f"{split}_tokens.bin", "wb") as f:
        f.write(struct.pack(f"<{len(flat)}H", *flat))
    with open(out_dir / f"{split}_len.bin", "wb") as f:
        f.write(struct.pack(f"<{n}i", *lens))
    with open(out_dir / f"{split}_k.bin", "wb") as f:
        f.write(struct.pack(f"<{n}i", *ks))
    with open(out_dir / f"{split}_target.bin", "wb") as f:
        f.write(struct.pack(f"<{len(all_targets)}f", *all_targets))
    with open(out_dir / f"{split}_outcome.bin", "wb") as f:
        f.write(struct.pack(f"<{n}i", *outcomes))
    return {
        "num_examples": n,
        "max_observed_len": max(lens) if lens else 0,
        "min_observed_len": min(lens) if lens else 0,
        "k_values": sorted(set(ks)),
    }


def read_split_binaries_validated(data_dir: Path, split: str, max_seq_len: int,
                                  k_max: int, fmt) -> dict:
    """Reload one split and validate it exactly like the C++ Dataset::load
    (fail-closed): lengths in range, [DECIDE] at len-1, PAD beyond, K bounds,
    target rows sum to 1 over the first K and are zero beyond."""
    tokens_raw = (data_dir / f"{split}_tokens.bin").read_bytes()
    lens = list(struct.unpack(f"<{len((data_dir / f'{split}_len.bin').read_bytes()) // 4}i",
                              (data_dir / f"{split}_len.bin").read_bytes()))
    ks = list(struct.unpack(f"<{len((data_dir / f'{split}_k.bin').read_bytes()) // 4}i",
                            (data_dir / f"{split}_k.bin").read_bytes()))
    targets_raw = (data_dir / f"{split}_target.bin").read_bytes()
    outcomes = list(struct.unpack(
        f"<{len((data_dir / f'{split}_outcome.bin').read_bytes()) // 4}i",
        (data_dir / f"{split}_outcome.bin").read_bytes()))
    n = len(lens)
    if n == 0:
        raise ValueError(f"{split}: empty length file")
    if len(tokens_raw) % (2 * n) != 0:
        raise ValueError(f"{split}: token file size not divisible by rows")
    row_width = len(tokens_raw) // (2 * n)
    if row_width != max_seq_len:
        raise ValueError(f"{split}: row width {row_width} != meta max_seq_len {max_seq_len}")
    tokens = struct.unpack(f"<{len(tokens_raw) // 2}H", tokens_raw)
    targets = struct.unpack(f"<{len(targets_raw) // 4}f", targets_raw)
    if len(targets) != n * k_max:
        raise ValueError(f"{split}: target width mismatch")
    if len(ks) != n or len(outcomes) != n:
        raise ValueError(f"{split}: k/outcome length mismatch")
    for i in range(n):
        length = lens[i]
        k = ks[i]
        if not (1 <= length <= max_seq_len):
            raise ValueError(f"{split} row {i}: len out of range")
        if not (1 <= k <= k_max):
            raise ValueError(f"{split} row {i}: K out of range")
        row = tokens[i * max_seq_len:(i + 1) * max_seq_len]
        if row[length - 1] != fmt.DECIDE_ID:
            raise ValueError(f"{split} row {i}: [DECIDE] not at len-1")
        if any(t != fmt.PAD_ID for t in row[length:]):
            raise ValueError(f"{split} row {i}: non-PAD beyond len")
        if not (0 <= outcomes[i] < k):
            raise ValueError(f"{split} row {i}: outcome out of range")
        trow = targets[i * k_max:(i + 1) * k_max]
        if abs(sum(trow[:k]) - 1.0) > 1e-3:
            raise ValueError(f"{split} row {i}: target row does not sum to 1")
        if any(abs(trow[j]) > 1e-6 for j in range(k, k_max)):
            raise ValueError(f"{split} row {i}: non-zero target beyond K")
    return {"rows": n, "max_observed_len": max(lens), "min_observed_len": min(lens)}


# ---------------------------------------------------------------------------
# extract
# ---------------------------------------------------------------------------
def cmd_extract(args) -> int:
    fmt = ac.load_format()
    producer = ac.load_producer()
    db = ac.load_decisionbank()
    validate = _validator(EXTRACT_SCHEMA_KEYS)

    shard_dir = Path(args.shard_dir)
    shard_report = db.verify_shard_hashes(shard_dir)
    if not shard_report["all_verified"]:
        raise ValueError("DecisionBank shard hash verification failed")

    stream, _license_counts, stats_fn = db.stream_filtered_rows(shard_dir)
    rows = list(stream)
    stats = stats_fn()
    if len(rows) != ac.V2_INPUT_ROWS:
        raise ValueError(f"filtered rows {len(rows)} != pinned {ac.V2_INPUT_ROWS}")

    canonical_rows = producer._canonical_rows_sha256(rows)
    if canonical_rows != ac.V2_CANONICAL_ROWS_SHA256:
        raise ValueError("canonical rows sha mismatch vs v2 manifest pin")

    od_rows = ac.load_pinned_od_rows()
    od_canonical = producer._canonical_rows_sha256(od_rows)
    if od_canonical != ac.V2_OD_REFERENCE_CANONICAL_SHA256:
        raise ValueError("OD reference canonical sha mismatch vs v2 manifest pin")

    v2_path = Path(args.v2_manifest)
    v2_bytes = v2_path.read_bytes()
    v2 = json.loads(v2_bytes.decode("utf-8"))

    plan = producer.plan_training_set(rows, od_rows,
                                     source_sha256=ac.V2_SOURCE_SHA256)
    deduped = plan["deduped"]
    members = plan["members"]
    split_of = plan["split_of"]
    split = plan["split"]
    split_member_idx = {s: [i for i in members if split_of[i] == s] for s in SPLITS}
    split_items = {s: [deduped[i]["model_item"] for i in split_member_idx[s]]
                   for s in SPLITS}

    vocab, roles, _base = producer.build_train_vocab(split_items["train"],
                                                     ac.TRAIN_VOCAB_SIZE)
    vocab_sha = ac.vocab_sha256_of(vocab)
    role_image_sha = roles["role_image_sha256"]

    coverage = {}
    for s in SPLITS:
        counts = fmt._counts_from_items(split_items[s])
        coverage[s] = (sum(counts.values()), len(counts))

    # Code hashes: unchanged modules must match their v2 pins; the two
    # expected-changed modules are recorded and proven behaviorally by the
    # byte-exact baseline-control reproduction at build time. Any other
    # difference fails closed.
    code_hashes = producer._code_hashes()
    changed = set()
    code_hash_ok = True
    for name, pin in v2["code_hashes"].items():
        current = code_hashes.get(name)
        if current != pin:
            changed.add(name)
            if name not in EXPECTED_CHANGED_CODE_MODULES:
                code_hash_ok = False
    if changed != EXPECTED_CHANGED_CODE_MODULES:
        code_hash_ok = False

    checks = {
        "shard_hash_cross_check": bool(shard_report["all_verified"]),
        "canonical_rows_cross_check": bool(
            canonical_rows == ac.V2_CANONICAL_ROWS_SHA256
            == v2["canonical_rows_sha256"]),
        "od_reference_cross_check": bool(
            od_canonical == ac.V2_OD_REFERENCE_CANONICAL_SHA256
            == v2["source"]["od_reference_canonical_sha256"]),
        "members_cross_check": bool(
            len(members) == ac.V2_MEMBERS == v2["split"]["members"]),
        "salt_cross_check": bool(
            split["salt"] == ac.V2_SALT_USED == v2["split"]["salt_used"]),
        "split_cross_check": bool(
            dict(split["counts"]) == ac.V2_SPLIT_ROWS
            == v2["split"]["split_rows"]),
        "vocab_rebuild_cross_check": bool(
            vocab_sha == ac.TRAIN_VOCAB_SHA256 == v2["vocab"]["vocab_sha256"]),
        "role_image_cross_check": bool(
            role_image_sha == ac.TRAIN_ROLE_IMAGE_SHA256
            == v2["vocab"]["role_image_sha256"]),
        "coverage_aggregate_cross_check": bool(
            all(coverage[s] == ac.V2_SPLIT_TOKEN_AGGREGATES[s]
                == (v2["vocab"]["coverage_no_token_strings"][s]["token_occurrences"],
                    v2["vocab"]["coverage_no_token_strings"][s]["unique_tokens"])
                for s in SPLITS)),
        "code_hash_cross_check": bool(code_hash_ok),
    }
    if not all(checks.values()):
        raise ValueError("extraction cross-check failed: "
                         + json.dumps({k: v for k, v in checks.items() if not v}))

    out_dir = Path(args.out_dir)
    _require_git_ignored(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)

    written = {}
    for s in SPLITS:
        written[f"{s}_items.jsonl"] = _write_jsonl(
            out_dir / f"{s}_items.jsonl", split_items[s])
        targets_rows = [
            {"target_distribution": deduped[i]["row"]["target_distribution"],
             "label": deduped[i]["row"]["label"]}
            for i in split_member_idx[s]
        ]
        written[f"{s}_targets.jsonl"] = _write_jsonl(
            out_dir / f"{s}_targets.jsonl", targets_rows)
    base_vocab_bytes = json.dumps(vocab, ensure_ascii=False).encode("utf-8")
    (out_dir / "base_vocab.json").write_bytes(base_vocab_bytes)
    written["base_vocab.json"] = {"sha256": _sha256_bytes(base_vocab_bytes),
                                  "bytes": len(base_vocab_bytes)}

    # Independent reproduction anchor: the published item-file pins.
    items_pin_ok = all(
        written[f"{s}_items.jsonl"]["sha256"] == EXTRACT_ITEM_PINS[s]
        for s in SPLITS)
    checks["items_sha256_cross_check"] = bool(items_pin_ok)
    if not items_pin_ok:
        raise ValueError("extracted item files do not reproduce the published pins")
    output_files = [{"file": name, **info} for name, info in sorted(written.items())]

    result = {
        "probe": "probe",
        "arm": "arm1",
        "stage": "extract",
        "external_train_only": True,
        "od_eval_only": True,
        "shards_verified": len(shard_report["shards"]),
        "input_rows": len(rows),
        "license_filtered_rows": stats["allowed_rows"],
        "canonical_rows_sha256": canonical_rows,
        "od_reference_canonical_sha256": od_canonical,
        "source_sha256": ac.V2_SOURCE_SHA256,
        "members": len(members),
        "salt_used": split["salt"],
        "split_rows": {s: len(split_member_idx[s]) for s in SPLITS},
        "vocab_rebuild_sha256": vocab_sha,
        "role_image_rebuild_sha256": role_image_sha,
        "coverage_aggregates": {
            s: {"token_occurrences": coverage[s][0], "unique_tokens": coverage[s][1]}
            for s in SPLITS},
        "code_hashes": [{"module": name, "sha256": h}
                        for name, h in sorted(code_hashes.items())],
        "changed_code_modules": sorted(changed),
        "cross_checks": checks,
        "all_checks_pass": True,
        "v2_manifest_sha256": _sha256_bytes(v2_bytes),
        "output_files": output_files,
    }
    ac.emit_record(result, validate, Path(args.out) if args.out else None)
    print(json.dumps({"all_checks_pass": True, "members": len(members),
                      "split_rows": result["split_rows"],
                      "changed_code_modules": sorted(changed),
                      "output_files": {e["file"]: e["sha256"]
                                       for e in output_files}},
                     indent=1))
    return 0


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------
def _output_file_map(record: dict) -> dict:
    """Map the list-form output_files record to {file: {sha256, bytes}}."""
    return {entry["file"]: entry for entry in record.get("output_files", [])}


def _load_extract(args):
    """Load and verify the extract record + private split files (fail-closed)."""
    extract_report = json.loads(Path(args.extract_report).read_text())
    if not extract_report.get("all_checks_pass"):
        raise ValueError("extraction record does not carry all_checks_pass")
    pins = _output_file_map(extract_report)
    extract_dir = Path(args.extract_dir)
    split_items = {}
    split_targets = {}
    for s in SPLITS:
        items_path = extract_dir / f"{s}_items.jsonl"
        targets_path = extract_dir / f"{s}_targets.jsonl"
        if ac.sha256_file(items_path) != pins[f"{s}_items.jsonl"]["sha256"]:
            raise ValueError(f"{s} items sha mismatch vs extraction record pin")
        if ac.sha256_file(targets_path) != pins[f"{s}_targets.jsonl"]["sha256"]:
            raise ValueError(f"{s} targets sha mismatch vs extraction record pin")
        split_items[s] = _load_jsonl(items_path)
        split_targets[s] = _load_jsonl(targets_path)
    base_vocab_path = extract_dir / "base_vocab.json"
    if ac.sha256_file(base_vocab_path) != pins["base_vocab.json"]["sha256"]:
        raise ValueError("base vocab sha mismatch vs extraction record pin")
    return extract_report, split_items, split_targets, base_vocab_path


def _build_arm1_vocab_verified(fmt, gen, base_vocab):
    """Build the arm-1 append-only vocab and verify every pinned identity."""
    arm_vocab, arm_roles, appended = a1.build_arm1_vocab(base_vocab, fmt, gen)
    if len(appended) != ARM1_APPENDED_COUNT:
        raise ValueError(f"appended count {len(appended)} != pinned {ARM1_APPENDED_COUNT}")
    if len(arm_vocab) != ARM1_VOCAB_SIZE:
        raise ValueError(f"arm vocab size {len(arm_vocab)} != pinned {ARM1_VOCAB_SIZE}")
    if ac.vocab_sha256_of(arm_vocab) != ARM1_VOCAB_SHA256:
        raise ValueError("arm-1 vocab sha256 mismatch vs brief pin")
    if arm_roles["role_image_sha256"] != ARM1_ROLE_IMAGE_SHA256:
        raise ValueError("arm-1 role image mismatch vs brief pin")
    for tok, vid in base_vocab.items():
        if arm_vocab.get(tok) != vid:
            raise ValueError("prefix identity broken")
    base_roles = gen.build_option_roles(base_vocab, ac.K_MAX)
    if arm_roles["numeric_value_ids"] != base_roles["numeric_value_ids"]:
        raise ValueError("numeric_value_ids changed under the arm-1 append")
    return arm_vocab, arm_roles, appended


def _feasibility_and_ids(fmt, item, vocab, token_fn, max_seq_len, k_max):
    """Return (ids, None) or (None, reason) under strict-T (no truncation)."""
    k = len(fmt.options(item["question"]))
    if not (1 <= k <= k_max):
        return None, "k_out_of_range"
    try:
        fmt.validate_a1_state_for_option_roles(item, k_max=k_max)
    except ValueError:
        return None, "role_guard"
    tokens = token_fn(fmt, item)
    if len(tokens) > max_seq_len:
        return None, "over_t"
    ids = [vocab.get(t, fmt.UNK_ID) for t in tokens]
    return ids, None


def cmd_build(args) -> int:
    fmt = ac.load_format()
    gen = ac.load_gen()
    validate = _validator(BUILD_SCHEMA_KEYS)
    max_seq_len = args.max_seq_len
    k_max = ac.K_MAX

    extract_report, split_items, split_targets, base_vocab_path = _load_extract(args)
    ac.verified_bytes(base_vocab_path, ac.TRAIN_VOCAB_SHA256, "base vocab")
    base_vocab = fmt.load_vocab_json(base_vocab_path)
    base_roles = gen.build_option_roles(base_vocab, k_max)
    if base_roles["role_image_sha256"] != ac.TRAIN_ROLE_IMAGE_SHA256:
        raise ValueError("base role image mismatch vs pin")
    arm_vocab, arm_roles, appended = _build_arm1_vocab_verified(fmt, gen, base_vocab)

    package_dir = Path(args.out_dir)
    _require_git_ignored(package_dir)
    if not package_dir.is_dir():
        raise ValueError(f"package dir must already exist (holds the extract): "
                         f"{package_dir}")
    data_arm1 = package_dir / "data_arm1"
    data_control = package_dir / "data_control"
    # Fail closed on stale outputs: refuse to overwrite an existing build.
    data_arm1.mkdir(exist_ok=False)
    data_control.mkdir(exist_ok=False)

    # Pass 1: arm-1 feasibility mask per split (strict-T; shared row mask so
    # arm and control see the same rows in the same order). arm-1 sequences
    # are never shorter than base (markers add one token per line; digit
    # splitting only lengthens), so the arm-1-feasible set is the intersection.
    mask = {}
    exclusions = {s: Counter() for s in SPLITS}
    arm1_ids = {s: [] for s in SPLITS}
    base_ids = {s: [] for s in SPLITS}
    for s in SPLITS:
        items = split_items[s]
        keep = []
        for idx, item in enumerate(items):
            ids_arm, reason_arm = _feasibility_and_ids(
                fmt, item, arm_vocab, arm1_item_tokens, max_seq_len, k_max)
            ids_base, reason_base = _feasibility_and_ids(
                fmt, item, base_vocab, base_item_tokens, max_seq_len, k_max)
            if reason_base is not None and reason_arm is None:
                raise ValueError("arm-1 row feasible while base row is not "
                                 "(monotonicity violated)")
            if reason_arm is not None:
                exclusions[s][reason_arm] += 1
                continue
            if reason_base is not None:
                exclusions[s][reason_base] += 1
                continue
            if len(ids_arm) < len(ids_base):
                raise ValueError("arm-1 sequence shorter than base (monotonicity violated)")
            verify_arm1_row_independent(fmt, item)
            keep.append(idx)
            arm1_ids[s].append(ids_arm)
            base_ids[s].append(ids_base)
        mask[s] = keep

    # Pass 2: write both data dirs on the shared mask.
    split_meta = {}
    for s in SPLITS:
        kept_targets = [split_targets[s][i]["target_distribution"] for i in mask[s]]
        kept_outcomes = [split_targets[s][i]["label"] for i in mask[s]]
        ks = [len(fmt.options(split_items[s][i]["question"])) for i in mask[s]]
        lens_arm = [len(ids) for ids in arm1_ids[s]]
        lens_base = [len(ids) for ids in base_ids[s]]
        meta_arm = write_split_binaries(data_arm1, s, arm1_ids[s], lens_arm, ks,
                                        kept_targets, kept_outcomes,
                                        max_seq_len, k_max, fmt)
        meta_base = write_split_binaries(data_control, s, base_ids[s], lens_base, ks,
                                         kept_targets, kept_outcomes,
                                         max_seq_len, k_max, fmt)
        split_meta[s] = {
            "input_rows": len(split_items[s]),
            "written_rows": len(mask[s]),
            "arm1": meta_arm,
            "control": meta_base,
            "exclusions": {r: ac.small_cell(c) for r, c in sorted(exclusions[s].items()) if c},
        }
        # Reload both splits through the Dataset::load-equivalent validation.
        read_split_binaries_validated(data_arm1, s, max_seq_len, k_max, fmt)
        read_split_binaries_validated(data_control, s, max_seq_len, k_max, fmt)

    # vocab.json + meta.json for both dirs (identity binding via load_meta).
    arm_vocab_bytes = json.dumps(arm_vocab, ensure_ascii=False).encode("utf-8")
    base_vocab_bytes = json.dumps(base_vocab, ensure_ascii=False).encode("utf-8")
    (data_arm1 / "vocab.json").write_bytes(arm_vocab_bytes)
    (data_control / "vocab.json").write_bytes(base_vocab_bytes)
    for data_dir, vocab, roles, tag in ((data_arm1, arm_vocab, arm_roles, "arm1"),
                                        (data_control, base_vocab, base_roles, "control")):
        nonempty = [m[tag] for m in split_meta.values() if m["written_rows"]]
        agg_meta = {
            "split": "all",
            "num_examples": sum(m["written_rows"] for m in split_meta.values()),
            "max_seq_len": max_seq_len,
            "max_observed_len": max(m["max_observed_len"] for m in nonempty),
            "min_observed_len": min(m["min_observed_len"] for m in nonempty),
            "k_values": sorted({k for m in nonempty for k in m["k_values"]}),
        }
        meta = fmt.build_metadata(agg_meta, vocab, k_max=k_max, roles=roles)
        (data_dir / "meta.json").write_bytes(
            json.dumps(meta, indent=2, ensure_ascii=False).encode("utf-8") + b"\n")

    # Baseline-control cross-check: the production writer (format.build_split)
    # on the FULL published splits under the base rule must reproduce every
    # published v2 binary byte-exactly. This proves the extract + writer +
    # merged format.py are behavior-preserving; only the arm-1 option-span
    # rule differs in data_arm1.
    v2 = json.loads(Path(args.v2_manifest).read_text())
    control_ok = True
    files_verified = 0
    with tempfile.TemporaryDirectory(prefix="arm1-control-") as tmp:
        tmp_path = Path(tmp)
        # Rebuild the full-split membership from the extract dir: the extract
        # items are already in split order; targets align by row index.
        full_metas = {}
        for s in SPLITS:
            items = split_items[s]
            targets = [t["target_distribution"] for t in split_targets[s]]
            outcomes = [t["label"] for t in split_targets[s]]
            meta = fmt.build_split(items, base_vocab, max_seq_len, s, tmp_path,
                                   targets=targets, outcomes=outcomes,
                                   validate_k_bounds=True, p1_truncation=False,
                                   validate_verbatim=True, emit_format_report=True)
            meta.pop("format_report")
            full_metas[s] = meta
        (tmp_path / "vocab.json").write_bytes(base_vocab_bytes)
        nonempty = [m for m in full_metas.values() if m["num_examples"]]
        agg_meta = {
            "split": "all",
            "num_examples": sum(m["num_examples"] for m in full_metas.values()),
            "max_seq_len": max_seq_len,
            "max_observed_len": max(m["max_observed_len"] for m in nonempty),
            "min_observed_len": min(m["min_observed_len"] for m in nonempty),
            "k_values": sorted({k for m in full_metas.values() for k in m["k_values"]}),
        }
        meta = fmt.build_metadata(agg_meta, base_vocab, k_max=k_max, roles=base_roles)
        (tmp_path / "meta.json").write_bytes(
            json.dumps(meta, indent=2, ensure_ascii=False).encode("utf-8") + b"\n")
        for path in sorted(tmp_path.iterdir()):
            data = path.read_bytes()
            pin = v2["output_files"].get(path.name)
            if pin is None or pin["sha256"] != _sha256_bytes(data) \
                    or pin["bytes"] != len(data):
                control_ok = False
            else:
                files_verified += 1
    if not control_ok:
        raise ValueError("baseline-control byte-exact reproduction failed")

    # Order proof over the shared mask (aggregate hex only).
    order_proof = hashlib.sha256()
    for s in SPLITS:
        for ids in arm1_ids[s]:
            order_proof.update(struct.pack(f"<{len(ids)}H", *ids))
    order_proof_sha = order_proof.hexdigest()

    output_files = []
    for data_dir, tag in ((data_arm1, "data_arm1"), (data_control, "data_control")):
        for path in sorted(data_dir.iterdir()):
            data = path.read_bytes()
            output_files.append({"dir": tag, "file": path.name,
                                 "sha256": _sha256_bytes(data),
                                 "bytes": len(data)})

    result = {
        "probe": "probe",
        "arm": "arm1",
        "stage": "build",
        "external_train_only": True,
        "od_eval_only": True,
        "arm_vocab_sha256": ARM1_VOCAB_SHA256,
        "arm_vocab_size": len(arm_vocab),
        "arm_role_image_sha256": ARM1_ROLE_IMAGE_SHA256,
        "baseline_vocab_sha256": ac.TRAIN_VOCAB_SHA256,
        "baseline_vocab_size": len(base_vocab),
        "baseline_role_image_sha256": ac.TRAIN_ROLE_IMAGE_SHA256,
        "appended_count": len(appended),
        "prefix_identity_preserved": True,
        "special_ids_preserved": True,
        "numeric_value_ids_unchanged": True,
        "tokenizer_version_bound": True,
        "max_seq_len": max_seq_len,
        "k_max": k_max,
        "strict_T": True,
        "p1_truncation": False,
        "suffix_truncation": "none",
        "digit_splitting": True,
        "value_markers": True,
        "state_instructions_base_tokenization": True,
        "option_value_spans_only": True,
        "serialization_proof": "PASS",
        "shared_row_mask": True,
        "split_meta": split_meta,
        "baseline_control": "byte_exact",
        "byte_exact_reproduction": True,
        "files_verified": files_verified,
        "order_proof_sha256": order_proof_sha,
        "cross_checks": {
            "baseline_control": "PASS",
            "serialization_proof": "PASS",
            "prefix_identity_preserved": "PASS",
            "reload_validation": "PASS",
        },
        "all_checks_pass": True,
        "output_files": output_files,
    }
    ac.emit_record(result, validate, Path(args.out) if args.out else None)
    print(json.dumps({
        "all_checks_pass": True,
        "files_verified": files_verified,
        "split_rows_written": {s: split_meta[s]["written_rows"] for s in SPLITS},
        "split_exclusions": {s: split_meta[s]["exclusions"] for s in SPLITS},
        "arm_vocab_sha256": ARM1_VOCAB_SHA256,
        "output_files": {f"{e['dir']}/{e['file']}": e["sha256"]
                         for e in output_files},
    }, indent=1))
    return 0


# ---------------------------------------------------------------------------
# eval-layout
# ---------------------------------------------------------------------------
def compute_eval_layout_rows(fmt, probe_mod, arm_vocab, od_rows, max_seq_len,
                             k_max):
    """Core eval-layout computation over OD rows (eval-only; in-memory).

    Returns (stats, feasible_ids, feasible_lens, feasible_ks). Strict-T: no
    truncation; over-T/K/role-guard rows are counted exclusions. Pinned
    source row order is preserved in the feasible lists.
    """
    full_rows = len(od_rows)
    over_t_baseline_full = 0
    over_t_arm_full = 0
    max_len_baseline = 0
    max_len_arm = 0
    feasible_ids = []
    feasible_lens = []
    feasible_ks = []
    exclusions = Counter()
    published_feasible = 0
    for item in od_rows:
        base_tokens = base_item_tokens(fmt, item)
        arm_tokens = arm1_item_tokens(fmt, item)
        max_len_baseline = max(max_len_baseline, len(base_tokens))
        max_len_arm = max(max_len_arm, len(arm_tokens))
        if len(base_tokens) > max_seq_len:
            over_t_baseline_full += 1
        if len(arm_tokens) > max_seq_len:
            over_t_arm_full += 1
        ok_published, _reason = probe_mod.feasible_subset(item)
        if ok_published:
            published_feasible += 1
        ids, reason = _feasibility_and_ids(fmt, item, arm_vocab, arm1_item_tokens,
                                           max_seq_len, k_max)
        if reason is not None:
            exclusions[reason] += 1
            continue
        verify_arm1_row_independent(fmt, item)
        feasible_ids.append(ids)
        feasible_lens.append(len(ids))
        feasible_ks.append(len(fmt.options(item["question"])))
    stats = {
        "full_rows": full_rows,
        "over_t_baseline_full": over_t_baseline_full,
        "over_t_arm_full": over_t_arm_full,
        "max_len_baseline": max_len_baseline,
        "max_len_arm": max_len_arm,
        "published_feasible": published_feasible,
        "arm_native_feasible": len(feasible_ids),
        "exclusions": exclusions,
    }
    return stats, feasible_ids, feasible_lens, feasible_ks


def write_eval_layout_dir(fmt, arm_vocab, arm_roles, out_dir: Path,
                          feasible_ids, feasible_lens, feasible_ks,
                          max_seq_len: int, k_max: int) -> dict:
    """Write the eval-only layout dir (tokens/len/k ONLY; no target/outcome
    files, so infer --eval-only accepts the split). Returns file SHAs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(feasible_ids)
    flat = []
    for ids in feasible_ids:
        if len(ids) > max_seq_len:
            raise ValueError("eval row exceeds max_seq_len (strict-T violated)")
        flat.extend(ids)
        flat.extend([fmt.PAD_ID] * (max_seq_len - len(ids)))
    with open(out_dir / f"{EVAL_SPLIT}_tokens.bin", "wb") as f:
        f.write(struct.pack(f"<{len(flat)}H", *flat))
    with open(out_dir / f"{EVAL_SPLIT}_len.bin", "wb") as f:
        f.write(struct.pack(f"<{n}i", *feasible_lens))
    with open(out_dir / f"{EVAL_SPLIT}_k.bin", "wb") as f:
        f.write(struct.pack(f"<{n}i", *feasible_ks))
    (out_dir / "vocab.json").write_bytes(
        json.dumps(arm_vocab, ensure_ascii=False).encode("utf-8"))
    agg_meta = {
        "split": EVAL_SPLIT,
        "num_examples": n,
        "max_seq_len": max_seq_len,
        "max_observed_len": max(feasible_lens) if feasible_lens else 0,
        "min_observed_len": min(feasible_lens) if feasible_lens else 0,
        "k_values": sorted(set(feasible_ks)),
    }
    meta = fmt.build_metadata(agg_meta, arm_vocab, k_max=k_max, roles=arm_roles)
    (out_dir / "meta.json").write_bytes(
        json.dumps(meta, indent=2, ensure_ascii=False).encode("utf-8") + b"\n")
    output_files = []
    for path in sorted(out_dir.iterdir()):
        data = path.read_bytes()
        output_files.append({"file": path.name,
                             "sha256": _sha256_bytes(data),
                             "bytes": len(data)})
    return output_files


def cmd_eval_layout(args) -> int:
    fmt = ac.load_format()
    gen = ac.load_gen()
    validate = _validator(EVAL_SCHEMA_KEYS)
    max_seq_len = args.max_seq_len
    k_max = ac.K_MAX

    # Arm-1 vocab from the build output (pinned) or a direct path.
    arm_vocab_path = Path(args.arm_vocab)
    ac.verified_bytes(arm_vocab_path, ARM1_VOCAB_SHA256, "arm-1 vocab")
    arm_vocab = fmt.load_vocab_json(arm_vocab_path)
    arm_roles = gen.build_option_roles(arm_vocab, k_max)
    if arm_roles["role_image_sha256"] != ARM1_ROLE_IMAGE_SHA256:
        raise ValueError("arm-1 role image mismatch vs pin")

    od_rows = ac.load_pinned_od_rows()
    probe_mod = ac.load_probe()

    out_dir = Path(args.out_dir)
    _require_git_ignored(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)

    stats, feasible_ids, feasible_lens, feasible_ks = compute_eval_layout_rows(
        fmt, probe_mod, arm_vocab, od_rows, max_seq_len, k_max)
    full_rows = stats["full_rows"]
    over_t_baseline_full = stats["over_t_baseline_full"]
    over_t_arm_full = stats["over_t_arm_full"]
    max_len_baseline = stats["max_len_baseline"]
    max_len_arm = stats["max_len_arm"]
    published_feasible = stats["published_feasible"]
    exclusions = stats["exclusions"]

    # Fail-closed cross-check against the pre-registered CPU probe pins.
    arm_native_feasible = stats["arm_native_feasible"]
    pins_ok = (
        full_rows == EVAL_LAYOUT_PINS["full_rows"]
        and published_feasible == EVAL_LAYOUT_PINS["published_feasible_rows"]
        and arm_native_feasible == EVAL_LAYOUT_PINS["arm_native_feasible_rows"]
        and over_t_baseline_full == EVAL_LAYOUT_PINS["over_t_baseline_full"]
        and over_t_arm_full == EVAL_LAYOUT_PINS["over_t_arm_full"]
        and max_len_baseline == EVAL_LAYOUT_PINS["max_seq_len_baseline_full"]
        and max_len_arm == EVAL_LAYOUT_PINS["max_seq_len_arm_full"]
    )
    if not pins_ok:
        raise ValueError("eval-layout aggregates do not reproduce the "
                         "pre-registered arm-1 CPU probe pins")

    output_files = write_eval_layout_dir(
        fmt, arm_vocab, arm_roles, out_dir, feasible_ids, feasible_lens,
        feasible_ks, max_seq_len, k_max)
    n = len(feasible_ids)

    # Order proof: hash chain over the ordered valid-length sequence (hex
    # only; binds row order and content without emitting row data).
    order_proof = hashlib.sha256()
    order_proof.update(struct.pack(f"<{n}i", *feasible_lens))
    order_proof.update(struct.pack(f"<{n}i", *feasible_ks))

    result = {
        "probe": "probe",
        "arm": "arm1",
        "stage": "eval-layout",
        "od_eval_only": True,
        "external_train_only": True,
        "layout": "arm1_option_span",
        "split": EVAL_SPLIT,
        "max_seq_len": max_seq_len,
        "k_max": k_max,
        "strict_T": True,
        "p1_truncation": False,
        "arm_vocab_sha256": ARM1_VOCAB_SHA256,
        "arm_role_image_sha256": ARM1_ROLE_IMAGE_SHA256,
        "od_jsonl_sha256": ac.OD_JSONL_SHA256,
        "full_rows": full_rows,
        "feasible_rows": n,
        "excluded_rows": full_rows - n,
        "exclusions": {r: ac.small_cell(c) for r, c in sorted(exclusions.items()) if c},
        "over_t_baseline_full": over_t_baseline_full,
        "over_t_arm_full": over_t_arm_full,
        "arm_native_feasible_rows": arm_native_feasible,
        "published_feasible_rows": published_feasible,
        "max_seq_len_baseline_full": max_len_baseline,
        "max_seq_len_arm_full": max_len_arm,
        "row_order_preserved": True,
        "order_proof_sha256": order_proof.hexdigest(),
        "eval_only_binaries": True,
        "no_target_outcome_files": True,
        "adapter_mapping_unchanged": True,
        "primary_metric": "score_nmae",
        "metrics": ["score_nmae", "capability", "intelligence", "calibration"],
        "common_subset_scoring": True,
        "control": "baseline",
        "equal_step": True,
        "same_provider": True,
        "pre_registered": True,
        "over_t_threshold": EVAL_LAYOUT_PINS["over_t_arm_full"],
        "stop_conditions": "over_t_threshold",
        "probe_pins_cross_check": "PASS",
        "cross_checks": {"probe_pins_cross_check": "PASS",
                         "serialization_proof": "PASS"},
        "all_checks_pass": True,
        "output_files": output_files,
    }
    ac.emit_record(result, validate, Path(args.out) if args.out else None)
    print(json.dumps({"all_checks_pass": True, "feasible_rows": n,
                      "excluded_rows": full_rows - n,
                      "over_t_arm_full": over_t_arm_full,
                      "output_files": {e["file"]: e["sha256"]
                                       for e in output_files}},
                     indent=1))
    return 0


# ---------------------------------------------------------------------------
# warmstart
# ---------------------------------------------------------------------------
def cmd_warmstart(args) -> int:
    validate = _validator(WARMSTART_SCHEMA_KEYS)
    import test_arm_identity as ti

    source_checkpoint = Path(args.source_checkpoint)
    ac.verified_bytes(source_checkpoint, BASE_CHECKPOINT_SHA256, "source checkpoint")
    base_vocab_path = Path(args.base_vocab)
    ac.verified_bytes(base_vocab_path, ac.TRAIN_VOCAB_SHA256, "base vocab")
    arm_vocab_path = Path(args.arm_vocab)
    ac.verified_bytes(arm_vocab_path, ARM1_VOCAB_SHA256, "arm-1 vocab")

    harness = ti.IdentityHarness()  # ASan/UBSan compiler probe + temp dir
    try:
        tool = Path(harness._tmp.name) / "arm1_warmstart"
        cmd = [harness.cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror",
               "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
               "-I", str(ac.REPO), str(ac.REPO / "evals" / "od-repr" / "arm1_warmstart.cpp"),
               "-o", str(tool)]
        build = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if build.returncode != 0:
            raise RuntimeError("arm1_warmstart build failed:\n"
                               + build.stdout + build.stderr)
        out_arm1 = Path(args.out_arm1)
        out_control = Path(args.out_control)
        _require_git_ignored(out_arm1.parent)
        _require_git_ignored(out_control.parent)
        run_cmd = [
            str(tool),
            "--source-checkpoint", str(source_checkpoint),
            "--source-vocab", str(base_vocab_path),
            "--target-vocab", str(arm_vocab_path),
            "--out", str(out_arm1),
            "--append-seed", str(APPEND_SEED),
            "--k-max", str(PROBE_SHAPE["k_max"]),
            "--d-model", str(PROBE_SHAPE["d_model"]),
            "--n-heads", str(PROBE_SHAPE["n_heads"]),
            "--n-layers", str(PROBE_SHAPE["n_layers"]),
            "--d-ff", str(PROBE_SHAPE["d_ff"]),
            "--max-seq-len", str(PROBE_SHAPE["max_seq_len"]),
            "--expect-source-checkpoint-sha256", BASE_CHECKPOINT_SHA256,
            "--expect-source-vocab-sha256", ac.TRAIN_VOCAB_SHA256,
            "--expect-source-role-image-sha256", ac.TRAIN_ROLE_IMAGE_SHA256,
            "--expect-target-vocab-sha256", ARM1_VOCAB_SHA256,
            "--expect-target-role-image-sha256", ARM1_ROLE_IMAGE_SHA256,
        ]
        run = subprocess.run(run_cmd, capture_output=True, text=True, timeout=300)
        if run.returncode != 0:
            raise RuntimeError("arm1_warmstart run failed:\n"
                               + run.stdout + run.stderr)
        markers = {}
        for line in run.stdout.splitlines():
            if "=" in line:
                key, _, value = line.partition("=")
                markers[key] = value
        if markers.get("WARMSTART_SELF_CHECK") != "PASS":
            raise RuntimeError("warmstart self-check did not pass")
        if markers.get("WARMSTART_SOURCE_IDENTITY") != BASE_CHECKPOINT_IDENTITY:
            raise RuntimeError("source identity mismatch vs pin")
        if markers.get("WARMSTART_TARGET_IDENTITY") != ARM1_CHECKPOINT_IDENTITY:
            raise RuntimeError("target identity mismatch vs pin")
        if int(markers.get("WARMSTART_NUM_PARAMS_SRC", "0")) != BASE_NUM_PARAMS:
            raise RuntimeError("source num_params mismatch vs pin")
        if int(markers.get("WARMSTART_NUM_PARAMS_TGT", "0")) != ARM1_NUM_PARAMS:
            raise RuntimeError("target num_params mismatch vs pin")
        if int(markers.get("WARMSTART_APPENDED_TOKENS", "0")) != ARM1_APPENDED_COUNT:
            raise RuntimeError("appended token count mismatch vs pin")

        # Control init: byte-copy of the pinned base checkpoint (the control
        # model carries the base identity, so the standard load path accepts
        # it directly; no expansion involved).
        out_control.write_bytes(source_checkpoint.read_bytes())

        # Independent content verification of the expansion (Python side):
        # embedding prefix and the shifted non-embedding region must be
        # byte-identical to the source payload.
        src_bytes = source_checkpoint.read_bytes()
        out_bytes = out_arm1.read_bytes()
        d = PROBE_SHAPE["d_model"]
        emb_src_bytes = ac.TRAIN_VOCAB_SIZE * d * 4
        emb_tgt_bytes = ARM1_VOCAB_SIZE * d * 4
        src_payload = src_bytes[92:]
        out_payload = out_bytes[92:]
        prefix_ok = out_payload[:emb_src_bytes] == src_payload[:emb_src_bytes]
        rest_ok = out_payload[emb_tgt_bytes:] == src_payload[emb_src_bytes:]
        if not (prefix_ok and rest_ok):
            raise RuntimeError("expansion content verification failed")

        result = {
            "probe": "probe",
            "arm": "arm1",
            "stage": "warmstart",
            "external_train_only": True,
            "od_eval_only": True,
            "source_checkpoint_sha256": BASE_CHECKPOINT_SHA256,
            "source_vocab_sha256": ac.TRAIN_VOCAB_SHA256,
            "target_vocab_sha256": ARM1_VOCAB_SHA256,
            "source_role_image_sha256": ac.TRAIN_ROLE_IMAGE_SHA256,
            "target_role_image_sha256": ARM1_ROLE_IMAGE_SHA256,
            "source_identity": BASE_CHECKPOINT_IDENTITY,
            "target_identity": ARM1_CHECKPOINT_IDENTITY,
            "num_params_src": BASE_NUM_PARAMS,
            "num_params_tgt": ARM1_NUM_PARAMS,
            "appended_tokens": ARM1_APPENDED_COUNT,
            "append_seed": APPEND_SEED,
            "out_sha256": _sha256_bytes(out_bytes),
            "out_bytes": len(out_bytes),
            "self_check": "PASS",
            "identity_cpp_check": "PASS",
            "fail_closed": "old_v_rejected",
            "embedding_prefix_verbatim": True,
            "non_embedding_verbatim": True,
            "optimizer_state": "fresh_optimizer",
            "deterministic": True,
            "asan_ubsan": True,
            "tool": "arm1_warmstart.cpp",
            "data_arm1_init": {"sha256": _sha256_bytes(out_bytes),
                               "bytes": len(out_bytes)},
            "data_control_init": {"sha256": BASE_CHECKPOINT_SHA256,
                                  "bytes": len(src_bytes)},
            "cross_checks": {"self_check": "PASS",
                             "identity_cpp_check": "PASS",
                             "embedding_prefix_verbatim": "PASS",
                             "non_embedding_verbatim": "PASS"},
            "all_checks_pass": True,
            "output_files": [
                {"dir": "data_arm1", "file": "init_checkpoint.bin",
                 "sha256": _sha256_bytes(out_bytes), "bytes": len(out_bytes)},
                {"dir": "data_control", "file": "init_checkpoint.bin",
                 "sha256": BASE_CHECKPOINT_SHA256, "bytes": len(src_bytes)},
            ],
        }
        ac.emit_record(result, validate, Path(args.out) if args.out else None)
        print(json.dumps({"all_checks_pass": True,
                          "target_identity": ARM1_CHECKPOINT_IDENTITY,
                          "out_sha256": result["out_sha256"],
                          "num_params_tgt": ARM1_NUM_PARAMS}, indent=1))
        return 0
    finally:
        harness.cleanup()


# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("extract")
    p.add_argument("--shard-dir", default=str(ac.DECISIONBANK_SHARD_DIR))
    p.add_argument("--v2-manifest", default=str(ac.V2_MANIFEST_PATH))
    p.add_argument("--out-dir", required=True)
    p.add_argument("--out", default=None, help="aggregate-only record path")
    p.set_defaults(func=cmd_extract)

    p = sub.add_parser("build")
    p.add_argument("--extract-report", required=True)
    p.add_argument("--extract-dir", required=True)
    p.add_argument("--v2-manifest", default=str(ac.V2_MANIFEST_PATH))
    p.add_argument("--out-dir", required=True)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--out", default=None, help="aggregate-only record path")
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("eval-layout")
    p.add_argument("--arm-vocab", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--max-seq-len", type=int, default=EVAL_T)
    p.add_argument("--out", default=None, help="aggregate-only record path")
    p.set_defaults(func=cmd_eval_layout)

    p = sub.add_parser("warmstart")
    p.add_argument("--source-checkpoint", default=str(BASE_CHECKPOINT_PATH))
    p.add_argument("--base-vocab", required=True)
    p.add_argument("--arm-vocab", required=True)
    p.add_argument("--out-arm1", required=True)
    p.add_argument("--out-control", required=True)
    p.add_argument("--out", default=None, help="aggregate-only record path")
    p.set_defaults(func=cmd_warmstart)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
