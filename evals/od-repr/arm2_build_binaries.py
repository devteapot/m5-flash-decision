#!/usr/bin/env python3
"""Arm 2 actual train/val/test binary producer (strict full coverage at T2304).

Implements the lead structural-OOV build brief (logs/lead-oov-structural-build-brief.md)
Arm 2 build path on top of the CPU-race tokenizer (evals/od-repr/arm2_subword.py):

  - External train/val/test only, targets/outcomes unchanged. The pinned real-NL
    v2 split is reproduced fail-closed from the DecisionBank shards through the
    reviewed producer (realnl_training_producer.plan_training_set) and
    cross-checked byte-exactly against the pinned arm-2 extraction record
    (members=25100, salt=21, split rows 19580/2513/3007, per-split item SHAs).
    Targets (target_distribution) and outcomes (label) are taken from the same
    deduped plan entries that produced the pinned items, so they are unchanged
    by construction and re-validated fail-closed at build time.
  - Deterministic subword tokenization: the exact arm2_subword.train_bpe /
    assemble_vocab / SubwordTokenizer path, re-run from the extracted TRAIN
    items only and verified against the pinned vocab SHA
    655e7d9c533da5c62dd4f8ecb80b103c750fbfc36322d76786463fbf92ae0d45, role
    image SHA 515b681a487fef0fa1f47c606f528b117a8ae39fe5d804593f9d9bb2b1a36216,
    and merge-sequence SHA before any binary is written.
  - Strict full coverage at T=2304: every member row is encoded whole. There is
    NO p1-truncate path, NO silent row exclusion, and NO runtime truncation —
    any row over T, out of K bounds, or failing the role guard raises and
    nothing is published.
  - Identity binding: data/vocab.json is the exact pinned arm-2 vocab bytes and
    meta.json carries the generator-validated option_roles plus explicit root
    vocab_sha256 / role_image_sha256 / tokenizer identity fields. The C++
    checkpoint path (src/option_roles.h checkpoint_identity_sha256) binds
    role_image+vocab into the checkpoint fingerprint and fails closed on
    mismatch; this module mirrors that computation in Python and proves the
    arm-2 identity differs from the old word-vocab identity (old-vocab loads
    fail closed). load_and_verify_data_dir is the Python fail-closed gate.
  - Hash manifest: every emitted file is SHA-256 pinned in manifest.json and in
    the aggregate-only build record.

Output layout is byte-compatible with format.build_split / the C++ Dataset
loader (uint16 LE tokens [N*T], int32 LE len/k/outcome, float32 LE target
[N*k_max]) so colab_run.py / modal_run.py pack it and ./build/train /
./build/infer load it unchanged.

Subcommands:
  plan   — reproduce + cross-check the pinned split and measure arm-2 lengths
           (aggregate only); no binaries written.
  build  — full pipeline: plan -> vocab -> strict T2304 binaries -> meta ->
           manifest, published atomically into a NEW git-ignored directory.
  verify — fail-closed re-verification of a built data directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import armcommon as ac  # noqa: E402
import arm2_subword as a2  # noqa: E402

# ---------------------------------------------------------------------------
# Arm-2 build pins (from logs/od-repr-arm2-{extract,train}-b84ab8b.json)
# ---------------------------------------------------------------------------
ARM2_VOCAB_SHA256 = "655e7d9c533da5c62dd4f8ecb80b103c750fbfc36322d76786463fbf92ae0d45"
ARM2_ROLE_IMAGE_SHA256 = "515b681a487fef0fa1f47c606f528b117a8ae39fe5d804593f9d9bb2b1a36216"
ARM2_VOCAB_SIZE = 16374
ARM2_MERGE_SEQUENCE_SHA256 = "836ba58d4bc11441718ee359e506cc158d05383a88db9b02a69b5111ec131e68"
ARM2_SPLIT_ITEMS_SHA256 = {
    "train": "67b2c3afcf909d2691ae80286c2321244ad78741971d2841e0f0a92129b37e98",
    "val": "2cc82937416ea2607b97b21dc6e1e5dd151b46053d81c7071259c3e59ef7db6b",
    "test": "a813b905cf9a91929458f0f3f55cd02f40a8416fcc45076b263aa359020ec0bc",
}
ARM2_T = 2304  # strict full-coverage sequence length (brief: T2304)
ARM2_TOKENIZER = "arm2-subword-greedy-longest-match-v1"
SPLITS = ("train", "val", "test")

# Aggregate-only record schema (armcommon.make_validator). Logical key names
# only — no filenames, token strings, row IDs, or prose can appear.
BUILD_SCHEMA_KEYS = {
    "probe", "arm", "stage", "tokenizer", "tokenizer_rule",
    "external_train_only", "od_eval_only", "deterministic",
    "strict_full_coverage", "p1_truncation", "runtime_truncation",
    "silent_exclusion", "fail_closed", "old_v_rejected", "identity",
    "identity_distinct", "t", "max_seq_len", "k_max",
    "vocab_sha256", "vocab_size", "role_image_sha256",
    "merge_sequence_sha256", "vocab_file_sha256", "meta_file_sha256",
    "baseline_vocab_sha256", "baseline_role_image_sha256",
    "checkpoint_identity_sha256", "baseline_checkpoint_identity_sha256",
    "members", "salt_used", "split_rows", "splits", "split",
    "train", "val", "test", "num_examples", "max_observed_len",
    "min_observed_len", "k_values", "rows", "rows_truncated",
    "infeasible_rows", "verbatim_rows_validated", "max_original_len",
    "unk_occurrences", "total_units", "mean_seq_len", "over_t",
    "role_guard_bypassed_rows",
    "train_items_sha256", "val_items_sha256", "test_items_sha256",
    "output_files", "manifest_sha256", "sha256", "bytes",
    "tokens", "len", "k", "target", "outcome", "vocab", "meta", "manifest",
    "cross_checks", "all_checks_pass", "plan_reproduced",
    "items_sha_cross_check", "vocab_cross_check", "role_image_cross_check",
    "merge_sequence_cross_check", "targets_outcomes_unchanged",
    "shard_hash_cross_check", "canonical_rows_cross_check",
    "od_reference_cross_check", "members_cross_check", "salt_cross_check",
    "split_cross_check", "license_filtered_rows_cross_check",
    "corpus_cross_check", "vocab_size_cross_check", "verify",
    "aggregate_only", "code_commit", "code_dirty",
    "raw_rows_ids_or_token_strings_in_report", "format_report", "binaries",
    "over_t1024_baseline", "over_t1024_arm2", "coverage", "PASS", "FAIL",
}
BUILD_LABELS = {"arm2", "subword", "build", "plan", "verify",
                "greedy_longest_match", "sentinel_aware",
                "external_train_only", "od_eval_only", "deterministic",
                "strict_T", "no_p1_truncation", "full_coverage",
                "m5-checkpoint-identity-v1", "PASS", "FAIL",
                ARM2_TOKENIZER}


# ---------------------------------------------------------------------------
# Checkpoint identity (Python mirror of src/option_roles.h)
# ---------------------------------------------------------------------------
def checkpoint_identity_sha256(role_image_sha256: str, vocab_sha256: str) -> str:
    """Mirror of option_roles_detail::checkpoint_identity_sha256.

    sha256("m5-checkpoint-identity-v1\n" + role_image_sha256 + "\n" +
    vocab_sha256). The C++ encoder binds this fingerprint into every
    checkpoint and the decoder fails closed on mismatch.
    """
    for name, value in (("role_image_sha256", role_image_sha256),
                        ("vocab_sha256", vocab_sha256)):
        if not isinstance(value, str) or len(value) != 64 or any(
                c not in "0123456789abcdef" for c in value):
            raise ValueError(f"invalid {name}")
    return hashlib.sha256(
        ("m5-checkpoint-identity-v1\n" + role_image_sha256 + "\n" + vocab_sha256
         ).encode("utf-8")).hexdigest()


def arm2_checkpoint_identity() -> str:
    return checkpoint_identity_sha256(ARM2_ROLE_IMAGE_SHA256, ARM2_VOCAB_SHA256)


def baseline_checkpoint_identity() -> str:
    return checkpoint_identity_sha256(ac.TRAIN_ROLE_IMAGE_SHA256,
                                      ac.TRAIN_VOCAB_SHA256)


# ---------------------------------------------------------------------------
# Deterministic arm-2 subword A1 formatting (strict; no truncation path)
# ---------------------------------------------------------------------------
def encode_base_tokens(tok: a2.SubwordTokenizer, base_tokens) -> list[int]:
    """Expand base tokens to arm-2 unit IDs; one [UNK] per unencodable token."""
    out = []
    for token in base_tokens:
        ids = tok.encode_token(token)
        if ids is None:
            out.append(tok.unk_id)
        else:
            out.extend(ids)
    return out


def format_a1_tokens_arm2(item: dict, tok: a2.SubwordTokenizer, fmt,
                          max_seq_len: int):
    """Strict arm-2 A1 formatting. Mirrors format._format_a1_tokens layout:

      [CLS] state [SEP] instructions [SEP] (option_line [SEP])*K [DECIDE] [PAD]*

    with each base token expanded to its arm-2 subword units. There is NO
    truncation path: a row whose full length exceeds max_seq_len raises
    (strict full coverage; no p1-truncate, no silent exclusion).
    Returns (ids, valid_len, stats).
    """
    state_ids = encode_base_tokens(tok, fmt.tokenize(fmt.state_text(item["state"])))
    instr_ids = encode_base_tokens(
        tok, fmt.tokenize(str(item["question"]["instructions"])))
    option_ids = [encode_base_tokens(tok, fmt.tokenize(o["description"]))
                  for o in fmt.options(item["question"])]
    original_len = (1 + len(state_ids) + 1 + len(instr_ids) + 1
                    + sum(len(x) + 1 for x in option_ids) + 1)
    if original_len > max_seq_len:
        raise ValueError(
            f"arm2 strict-T: row length {original_len} > max_seq_len "
            f"{max_seq_len}; full coverage requires a larger T (no truncation)")
    ids = [fmt.CLS_ID]
    ids.extend(state_ids)
    ids.append(fmt.SEP_ID)
    ids.extend(instr_ids)
    ids.append(fmt.SEP_ID)
    for opt in option_ids:
        ids.extend(opt)
        ids.append(fmt.SEP_ID)
    ids.append(fmt.DECIDE_ID)
    valid_len = len(ids)
    ids.extend([fmt.PAD_ID] * (max_seq_len - valid_len))
    unk_occurrences = sum(1 for x in ids[:valid_len] if x == tok.unk_id)
    stats = {
        "original_len": original_len,
        "valid_len": valid_len,
        "unk_occurrences": unk_occurrences,
        "truncated": False,
        "truncation_policy": None,
    }
    return ids, valid_len, stats


def verify_a1_verbatim_arm2(item: dict, tok: a2.SubwordTokenizer, fmt,
                            ids: list[int], valid_len: int,
                            max_seq_len: int) -> bool:
    """Independent fail-closed verbatim check (arm-2 analog of
    format.validate_verbatim_option_lines): re-encode every part from the item
    and require the emitted sequence to match exactly — full state present (no
    truncation), instructions/options/specials token-identical, [DECIDE] at
    valid_len-1, PAD-only beyond."""
    if not (1 <= valid_len <= len(ids)) or len(ids) != max_seq_len:
        raise ValueError("arm2 verbatim: invalid valid_len/ids length")
    if ids[0] != fmt.CLS_ID:
        raise ValueError("arm2 verbatim: missing [CLS]")
    if ids[valid_len - 1] != fmt.DECIDE_ID:
        raise ValueError("arm2 verbatim: [DECIDE] not at valid_len-1")
    if any(t != fmt.PAD_ID for t in ids[valid_len:]):
        raise ValueError("arm2 verbatim: non-PAD after valid_len")
    state_ids = encode_base_tokens(tok, fmt.tokenize(fmt.state_text(item["state"])))
    instr_ids = encode_base_tokens(
        tok, fmt.tokenize(str(item["question"]["instructions"])))
    option_ids = [encode_base_tokens(tok, fmt.tokenize(o["description"]))
                  for o in fmt.options(item["question"])]
    suffix = [fmt.SEP_ID, *instr_ids, fmt.SEP_ID]
    for opt in option_ids:
        suffix.extend([*opt, fmt.SEP_ID])
    suffix.append(fmt.DECIDE_ID)
    suffix_start = valid_len - len(suffix)
    if suffix_start < 1 or ids[suffix_start:valid_len] != suffix:
        raise ValueError("arm2 verbatim: instructions/options/specials differ")
    state_keep = suffix_start - 1
    if state_keep != len(state_ids) or ids[1:suffix_start] != state_ids:
        raise ValueError("arm2 verbatim: state is not fully present (no truncation)")
    return True


# ---------------------------------------------------------------------------
# Strict split binary writer (byte-compatible with format.build_split)
# ---------------------------------------------------------------------------
def build_split_arm2(items, targets, outcomes, tok, fmt, max_seq_len, split,
                     out_dir, k_max=ac.K_MAX, role_guard_bypass=False):
    """Build one split's binaries under arm-2 tokenization, strict full
    coverage. Byte layout identical to format.build_split (uint16 LE tokens
    [N*T], int32 LE len/k/outcome [N], float32 LE target [N*k_max]).

    Every row must pass the role guard, K bounds, strict-T, and the independent
    verbatim re-encode check; any violation raises before any file is written.
    Returns (meta, report) with aggregate counts only.

    role_guard_bypass is a DOCUMENTED, opt-in bypass of
    validate_a1_state_for_option_roles only (od-perf odrec_rg_* concept): used
    solely for isolated one-row role-guard recovery splits whose rows are
    confirmed pool_ok=0 (fallback readout) separately. Every other guard
    (K bounds, strict-T, verbatim re-encode, target/outcome validation) stays
    active. Default False: the train/val/test path never bypasses.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = len(items)
    if targets is not None and len(targets) != n:
        raise ValueError("targets length != items length")
    if outcomes is not None and len(outcomes) != n:
        raise ValueError("outcomes length != items length")

    all_ids = []
    lens = []
    ks = []
    report = {
        "split": split,
        "rows": n,
        "rows_truncated": 0,
        "infeasible_rows": 0,
        "verbatim_rows_validated": 0,
        "max_original_len": 0,
        "unk_occurrences": 0,
        "total_units": 0,
        "role_guard_bypassed_rows": 0,
    }
    # Encode + validate EVERY row before writing anything (fail closed).
    for idx, item in enumerate(items):
        if role_guard_bypass:
            report["role_guard_bypassed_rows"] += 1
        else:
            fmt.validate_a1_state_for_option_roles(item, k_max=k_max)
        ids, valid_len, stats = format_a1_tokens_arm2(item, tok, fmt, max_seq_len)
        verify_a1_verbatim_arm2(item, tok, fmt, ids, valid_len, max_seq_len)
        k = len(fmt.options(item["question"]))
        if not (1 <= k <= k_max):
            raise ValueError(f"arm2 build: K={k} outside [1, {k_max}]")
        all_ids.append(ids)
        lens.append(valid_len)
        ks.append(k)
        report["verbatim_rows_validated"] += 1
        report["max_original_len"] = max(report["max_original_len"],
                                         stats["original_len"])
        report["unk_occurrences"] += stats["unk_occurrences"]
        report["total_units"] += valid_len

    tokens = np.array(all_ids, dtype="<u2").ravel()
    lens_arr = np.array(lens, dtype="<i4")
    ks_arr = np.array(ks, dtype="<i4")
    if targets is not None:
        target_rows = []
        for idx in range(n):
            t = list(targets[idx])
            if len(t) != ks[idx]:
                raise ValueError("arm2 build: target row length != K")
            total = sum(t)
            if any((not np.isfinite(x)) or x < 0.0 for x in t) \
                    or abs(total - 1.0) > 1e-6:
                raise ValueError("arm2 build: invalid target distribution")
            target_rows.append(t + [0.0] * (k_max - len(t)))
        targets_arr = np.array(target_rows, dtype="<f4").ravel()
    else:
        targets_arr = None
    if outcomes is not None:
        for idx in range(n):
            o = outcomes[idx]
            if isinstance(o, bool) or not isinstance(o, int) \
                    or not (0 <= o < ks[idx]):
                raise ValueError("arm2 build: outcome out of range [0, K)")
        outcomes_arr = np.array(outcomes, dtype="<i4")
    else:
        outcomes_arr = None

    # Write only after every row passed all guards.
    tokens.tofile(str(out / f"{split}_tokens.bin"))
    lens_arr.tofile(str(out / f"{split}_len.bin"))
    ks_arr.tofile(str(out / f"{split}_k.bin"))
    if targets_arr is not None:
        targets_arr.tofile(str(out / f"{split}_target.bin"))
    if outcomes_arr is not None:
        outcomes_arr.tofile(str(out / f"{split}_outcome.bin"))

    meta = {
        "split": split,
        "num_examples": n,
        "max_seq_len": max_seq_len,
        "max_observed_len": max(lens) if lens else 0,
        "min_observed_len": min(lens) if lens else 0,
        "k_values": sorted(set(ks)),
    }
    return meta, report


# ---------------------------------------------------------------------------
# Pinned plan reproduction (fail-closed) + arm-2 vocab rebuild
# ---------------------------------------------------------------------------
def reproduce_pinned_plan(fmt, producer, db, shard_dir):
    """Re-run the reviewed producer plan and cross-check every pin fail-closed.

    Returns (plan, split_member_idx, split_items, split_targets, split_outcomes,
    checks). Raises on any mismatch; nothing is published on failure.
    """
    shard_dir = Path(shard_dir)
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

    plan = producer.plan_training_set(rows, od_rows,
                                      source_sha256=ac.V2_SOURCE_SHA256)
    deduped = plan["deduped"]
    members = plan["members"]
    split_of = plan["split_of"]
    split = plan["split"]

    split_member_idx = {s: [i for i in members if split_of[i] == s]
                        for s in SPLITS}
    split_items = {s: [deduped[i]["model_item"] for i in split_member_idx[s]]
                   for s in SPLITS}
    split_targets = {s: [deduped[i]["row"]["target_distribution"]
                         for i in split_member_idx[s]] for s in SPLITS}
    split_outcomes = {s: [deduped[i]["row"]["label"]
                          for i in split_member_idx[s]] for s in SPLITS}

    # Byte-exact item reproduction against the pinned arm-2 extraction record.
    items_sha = {}
    for s in SPLITS:
        data = b"".join((json.dumps(it, ensure_ascii=False) + "\n").encode("utf-8")
                        for it in split_items[s])
        items_sha[s] = hashlib.sha256(data).hexdigest()

    checks = {
        "shard_hash_cross_check": bool(shard_report["all_verified"]),
        "canonical_rows_cross_check": bool(
            canonical_rows == ac.V2_CANONICAL_ROWS_SHA256),
        "od_reference_cross_check": bool(
            od_canonical == ac.V2_OD_REFERENCE_CANONICAL_SHA256),
        "members_cross_check": bool(len(members) == ac.V2_MEMBERS),
        "salt_cross_check": bool(split["salt"] == ac.V2_SALT_USED),
        "split_cross_check": bool(dict(split["counts"]) == ac.V2_SPLIT_ROWS),
        "items_sha_cross_check": bool(
            all(items_sha[s] == ARM2_SPLIT_ITEMS_SHA256[s] for s in SPLITS)),
        "license_filtered_rows_cross_check": bool(
            stats["allowed_rows"] == ac.V2_INPUT_ROWS),
    }
    if not all(checks.values()):
        raise ValueError("plan reproduction cross-check failed: "
                         + json.dumps({k: v for k, v in checks.items() if not v}))
    return (plan, split_member_idx, split_items, split_targets, split_outcomes,
            checks, items_sha)


def build_arm2_vocab(fmt, gen, train_items, vocab_target=ac.TRAIN_VOCAB_SIZE):
    """Re-train the deterministic arm-2 BPE from TRAIN items only and verify
    every identity pin fail-closed. Returns (vocab, roles, merge_sha, checks)."""
    counts = fmt._counts_from_items(train_items)
    occ, uniq = sum(counts.values()), len(counts)
    exp_occ, exp_uniq = ac.V2_SPLIT_TOKEN_AGGREGATES["train"]
    if (occ, uniq) != (exp_occ, exp_uniq):
        raise ValueError(f"train corpus aggregates {(occ, uniq)} != pinned "
                         f"{(exp_occ, exp_uniq)}")
    symbol_budget = vocab_target - len(fmt.SPECIAL_TOKENS) - len(a2.ROLE_REQUIRED)
    if symbol_budget < 1:
        raise ValueError("vocab_target too small for specials + role spellings")
    symbols, merges = a2.train_bpe(counts, symbol_budget)
    vocab, roles, _appended = a2.assemble_vocab(symbols, fmt, gen, vocab_target)
    vocab_sha = ac.vocab_sha256_of(vocab)
    merge_sha = hashlib.sha256(json.dumps(merges).encode("utf-8")).hexdigest()
    checks = {
        "corpus_cross_check": True,
        "vocab_cross_check": bool(vocab_sha == ARM2_VOCAB_SHA256),
        "role_image_cross_check": bool(
            roles["role_image_sha256"] == ARM2_ROLE_IMAGE_SHA256),
        "merge_sequence_cross_check": bool(
            merge_sha == ARM2_MERGE_SEQUENCE_SHA256),
        "vocab_size_cross_check": bool(len(vocab) == ARM2_VOCAB_SIZE),
    }
    if not all(checks.values()):
        raise ValueError("arm-2 vocab identity cross-check failed: "
                         + json.dumps({k: v for k, v in checks.items() if not v}))
    return vocab, roles, merge_sha, checks


# ---------------------------------------------------------------------------
# meta.json with bound identity
# ---------------------------------------------------------------------------
def build_arm2_metadata(fmt, gen, vocab, roles, split_metas, max_seq_len,
                        merge_sha, items_sha):
    """meta.json via format.build_metadata (generator-validated option_roles)
    plus explicit root identity fields binding the exact vocab SHA, role image
    SHA, and tokenizer rule into the data/checkpoint identity.

    Identity fields are COMPUTED from the actual vocab/roles (never hardcoded);
    callers building the real arm-2 package verify them against the pinned
    ARM2_VOCAB_SHA256 / ARM2_ROLE_IMAGE_SHA256 fail-closed (build_arm2_vocab).
    """
    vocab_sha = ac.vocab_sha256_of(vocab)
    role_image_sha = roles["role_image_sha256"]
    nonempty = [m for m in split_metas.values() if m["num_examples"]]
    agg_meta = {
        "split": "all",
        "num_examples": sum(m["num_examples"] for m in split_metas.values()),
        "max_seq_len": max_seq_len,
        "max_observed_len": max(m["max_observed_len"] for m in nonempty),
        "min_observed_len": min(m["min_observed_len"] for m in nonempty),
        "k_values": sorted({k for m in split_metas.values()
                            for k in m["k_values"]}),
    }
    meta = fmt.build_metadata(agg_meta, vocab, k_max=ac.K_MAX, roles=roles)
    meta["num_train"] = split_metas.get("train", {}).get("num_examples", 0)
    meta["num_val"] = split_metas.get("val", {}).get("num_examples", 0)
    meta["num_test"] = split_metas.get("test", {}).get("num_examples", 0)
    # Explicit identity binding (root fields; C++ load_meta recomputes
    # vocab_sha256 from vocab.json bytes and re-derives option_roles from the
    # vocab, so these roots are audited, not trusted).
    meta["vocab_sha256"] = vocab_sha
    meta["role_image_sha256"] = role_image_sha
    meta["checkpoint_identity_sha256"] = checkpoint_identity_sha256(
        role_image_sha, vocab_sha)
    meta["tokenizer"] = {
        "name": ARM2_TOKENIZER,
        "rule": "greedy_longest_match",
        "sentinel_bound": True,
        "external_train_only": True,
        "deterministic": True,
        "vocab_sha256": vocab_sha,
        "role_image_sha256": role_image_sha,
        "merge_sequence_sha256": merge_sha,
        "train_items_sha256": items_sha.get("train", ""),
    }
    meta["strict_full_coverage"] = True
    meta["p1_truncation"] = False
    # Re-validate the complete contract after adding identity fields.
    fmt.validate_metadata(meta, vocab, ac.K_MAX)
    return meta


# ---------------------------------------------------------------------------
# Fail-closed data-dir verification (Python gate before any training)
# ---------------------------------------------------------------------------
def load_and_verify_data_dir(data_dir, fmt, gen, splits=SPLITS,
                             expect_t=ARM2_T, require_manifest=True,
                             expect_vocab_sha256=ARM2_VOCAB_SHA256,
                             expect_role_image_sha256=ARM2_ROLE_IMAGE_SHA256,
                             expect_vocab_size=ARM2_VOCAB_SIZE):
    """Fail-closed verification of a built arm-2 data directory.

    Proves: exact pinned vocab bytes; generator-validated role image == pin;
    meta.json contract + explicit identity roots == pins; the data identity is
    distinct from the old word-vocab identity (old-vocab fail-closed); every
    split binary present, manifest-SHA-matched, and per-row valid (len range,
    [DECIDE] at valid_len-1, PAD-only padding, max token id < vocab_size,
    K bounds, target rows sum to 1 over first K and zero beyond, outcomes in
    [0, K)). Returns an aggregate report dict; raises on any violation.

    The expect_* pins default to the real arm-2 identity; tests override them
    for synthetic fixtures.
    """
    data_dir = Path(data_dir)
    report = {"data_dir": str(data_dir), "checks": {}}

    vocab_path = data_dir / "vocab.json"
    vocab_bytes = vocab_path.read_bytes()
    vocab_sha = hashlib.sha256(vocab_bytes).hexdigest()
    if vocab_sha != expect_vocab_sha256:
        raise ValueError(f"old-vocab fail-closed: vocab.json sha {vocab_sha} "
                         f"!= pinned {expect_vocab_sha256}")
    report["checks"]["vocab_sha256"] = "PASS"
    vocab = fmt.load_vocab_json(vocab_path)
    if len(vocab) != expect_vocab_size:
        raise ValueError(f"vocab size {len(vocab)} != pinned {expect_vocab_size}")
    roles = gen.build_option_roles(vocab, ac.K_MAX)
    if roles["role_image_sha256"] != expect_role_image_sha256:
        raise ValueError("role image mismatch vs pinned role image")
    report["checks"]["role_image_sha256"] = "PASS"

    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    fmt.validate_metadata(meta, vocab, ac.K_MAX)
    if meta.get("vocab_sha256") != expect_vocab_sha256:
        raise ValueError("meta vocab_sha256 root != pinned vocab")
    if meta.get("role_image_sha256") != expect_role_image_sha256:
        raise ValueError("meta role_image_sha256 root != pinned role image")
    expect_identity = checkpoint_identity_sha256(expect_role_image_sha256,
                                                 expect_vocab_sha256)
    if meta.get("checkpoint_identity_sha256") != expect_identity:
        raise ValueError("meta checkpoint identity mismatch")
    if meta.get("max_seq_len") != expect_t:
        raise ValueError(f"meta max_seq_len {meta.get('max_seq_len')} != {expect_t}")
    if meta.get("p1_truncation") is not False:
        raise ValueError("meta must declare p1_truncation=false")
    tok_block = meta.get("tokenizer") or {}
    if tok_block.get("vocab_sha256") != expect_vocab_sha256 \
            or tok_block.get("role_image_sha256") != expect_role_image_sha256:
        raise ValueError("meta tokenizer identity block mismatch")
    report["checks"]["meta_identity"] = "PASS"

    data_id = expect_identity
    base_id = baseline_checkpoint_identity()
    if data_id == base_id:
        raise ValueError("data and baseline checkpoint identities collide")
    report["checks"]["identity_distinct"] = "PASS"
    report["checkpoint_identity_sha256"] = data_id
    report["baseline_checkpoint_identity_sha256"] = base_id

    manifest = None
    manifest_path = data_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    elif require_manifest:
        raise ValueError("manifest.json missing")
    report["checks"]["manifest_present"] = "PASS" if manifest else "ABSENT"

    split_reports = {}
    for split in splits:
        base = data_dir / split
        tokens_path = base.parent / f"{split}_tokens.bin"
        len_path = data_dir / f"{split}_len.bin"
        k_path = data_dir / f"{split}_k.bin"
        target_path = data_dir / f"{split}_target.bin"
        outcome_path = data_dir / f"{split}_outcome.bin"
        for p in (tokens_path, len_path, k_path, target_path, outcome_path):
            if not p.is_file():
                raise ValueError(f"missing split file: {p.name}")
        if manifest is not None:
            files = manifest.get("files") or manifest.get("output_files") or {}
            for p in (tokens_path, len_path, k_path, target_path, outcome_path):
                entry = files.get(p.name)
                if entry is None:
                    raise ValueError(f"manifest missing entry for {p.name}")
                actual = ac.sha256_file(p)
                if actual != entry.get("sha256"):
                    raise ValueError(f"manifest sha mismatch for {p.name}")
        tokens = np.fromfile(str(tokens_path), dtype="<u2")
        lens = np.fromfile(str(len_path), dtype="<i4")
        ks = np.fromfile(str(k_path), dtype="<i4")
        targets = np.fromfile(str(target_path), dtype="<f4")
        outcomes = np.fromfile(str(outcome_path), dtype="<i4")
        n = int(lens.size)
        if n == 0:
            raise ValueError(f"split {split}: empty")
        if tokens.size % n != 0:
            raise ValueError(f"split {split}: tokens not divisible by rows")
        t_derived = int(tokens.size // n)
        if t_derived != expect_t:
            raise ValueError(f"split {split}: derived T {t_derived} != {expect_t}")
        if ks.size != n or outcomes.size != n:
            raise ValueError(f"split {split}: k/outcome length mismatch")
        if targets.size != n * ac.K_MAX:
            raise ValueError(f"split {split}: target width mismatch")
        tokens2d = tokens.reshape(n, t_derived)
        max_id = int(tokens.max())
        if max_id >= len(vocab):
            raise ValueError(f"split {split}: max token id {max_id} >= vocab_size")
        over_t = 0
        missing_decide = 0
        bad_pad = 0
        bad_target = 0
        bad_outcome = 0
        bad_k = 0
        for i in range(n):
            length = int(lens[i])
            k = int(ks[i])
            if not (1 <= length <= t_derived):
                raise ValueError(f"split {split} row {i}: len out of range")
            if length > expect_t:
                over_t += 1
            if not (1 <= k <= ac.K_MAX):
                bad_k += 1
            row = tokens2d[i]
            if int(row[length - 1]) != fmt.DECIDE_ID:
                missing_decide += 1
            if length < t_derived and bool((row[length:] != fmt.PAD_ID).any()):
                bad_pad += 1
            trow = targets[i * ac.K_MAX:(i + 1) * ac.K_MAX]
            if abs(float(trow[:k].sum()) - 1.0) > 1e-3 \
                    or bool((trow[k:] != 0.0).any()) or bool((trow < -1e-6).any()):
                bad_target += 1
            if not (0 <= int(outcomes[i]) < k):
                bad_outcome += 1
        if over_t or missing_decide or bad_pad or bad_target or bad_outcome or bad_k:
            raise ValueError(
                f"split {split}: row validation failed "
                f"(over_t={over_t} missing_decide={missing_decide} bad_pad={bad_pad} "
                f"bad_target={bad_target} bad_outcome={bad_outcome} bad_k={bad_k})")
        split_reports[split] = {
            "num_examples": n,
            "max_observed_len": int(lens.max()),
            "min_observed_len": int(lens.min()),
            "over_t": over_t,
            "missing_decide": missing_decide,
        }
        report["checks"][f"{split}_rows"] = "PASS"
    report["splits"] = split_reports
    report["vocab_sha256"] = expect_vocab_sha256
    report["role_image_sha256"] = expect_role_image_sha256
    report["all_checks_pass"] = True
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _require_git_ignored(path: Path) -> None:
    result = subprocess.run(["git", "check-ignore", "--", str(path)],
                            cwd=str(ac.REPO), capture_output=True, text=True)
    if result.returncode != 0:
        raise ValueError(f"output directory must be git-ignored: {path}")


def _write_manifest(out_dir, extra: dict, vocab_sha256=None,
                    role_image_sha256=None) -> dict:
    out_dir = Path(out_dir)
    vocab_sha256 = vocab_sha256 or ARM2_VOCAB_SHA256
    role_image_sha256 = role_image_sha256 or ARM2_ROLE_IMAGE_SHA256
    files = {}
    for path in sorted(out_dir.iterdir()):
        if path.is_file() and path.name != "manifest.json":
            data = path.read_bytes()
            files[path.name] = {"sha256": hashlib.sha256(data).hexdigest(),
                                "bytes": len(data)}
    manifest = {
        "schema": "arm2-build-manifest-v1",
        "arm": "arm2",
        "tokenizer": ARM2_TOKENIZER,
        "vocab_sha256": vocab_sha256,
        "role_image_sha256": role_image_sha256,
        "checkpoint_identity_sha256": checkpoint_identity_sha256(
            role_image_sha256, vocab_sha256),
        "max_seq_len": extra.get("max_seq_len", ARM2_T),
        "k_max": ac.K_MAX,
        "strict_full_coverage": True,
        "p1_truncation": False,
        "files": files,
    }
    manifest.update(extra)
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def cmd_plan(args) -> int:
    fmt = ac.load_format()
    producer = ac.load_producer()
    db = ac.load_decisionbank()
    gen = ac.load_gen()
    (plan, split_member_idx, split_items, split_targets, split_outcomes,
     checks, items_sha) = reproduce_pinned_plan(fmt, producer, db, args.shard_dir)
    vocab, roles, merge_sha, vocab_checks = build_arm2_vocab(
        fmt, gen, split_items["train"], args.vocab_target)
    tok = a2.SubwordTokenizer(vocab)
    # Aggregate length measurement over every member (strict-T feasibility).
    per_split = {}
    for s in SPLITS:
        max_len = 0
        min_len = 1 << 30
        total = 0
        over = 0
        for item in split_items[s]:
            _ids, valid_len, _st = format_a1_tokens_arm2(item, tok, fmt, args.t)
            max_len = max(max_len, valid_len)
            min_len = min(min_len, valid_len)
            total += valid_len
            if valid_len > args.t:
                over += 1
        per_split[s] = {"rows": len(split_items[s]), "max_observed_len": max_len,
                        "min_observed_len": min_len,
                        "mean_seq_len": total / max(1, len(split_items[s])),
                        "over_t": over}
    result = {
        "probe": "plan",
        "arm": "arm2",
        "stage": "plan",
        "tokenizer": ARM2_TOKENIZER,
        "external_train_only": True,
        "od_eval_only": True,
        "deterministic": True,
        "strict_full_coverage": True,
        "p1_truncation": False,
        "runtime_truncation": False,
        "silent_exclusion": False,
        "t": args.t,
        "max_seq_len": args.t,
        "k_max": ac.K_MAX,
        "members": len(plan["members"]),
        "salt_used": plan["split"]["salt"],
        "split_rows": {s: len(split_member_idx[s]) for s in SPLITS},
        "vocab_sha256": ARM2_VOCAB_SHA256,
        "vocab_size": len(vocab),
        "role_image_sha256": ARM2_ROLE_IMAGE_SHA256,
        "merge_sequence_sha256": merge_sha,
        "baseline_vocab_sha256": ac.TRAIN_VOCAB_SHA256,
        "baseline_role_image_sha256": ac.TRAIN_ROLE_IMAGE_SHA256,
        "checkpoint_identity_sha256": arm2_checkpoint_identity(),
        "baseline_checkpoint_identity_sha256": baseline_checkpoint_identity(),
        "identity_distinct": bool(arm2_checkpoint_identity()
                                  != baseline_checkpoint_identity()),
        "train_items_sha256": items_sha["train"],
        "val_items_sha256": items_sha["val"],
        "test_items_sha256": items_sha["test"],
        "splits": per_split,
        "cross_checks": {**checks, **vocab_checks},
        "all_checks_pass": True,
        "plan_reproduced": True,
    }
    validate = ac.make_validator(BUILD_SCHEMA_KEYS, BUILD_LABELS)
    ac.emit_record(result, validate, Path(args.out) if args.out else None)
    print(json.dumps({"all_checks_pass": True,
                      "members": result["members"],
                      "split_rows": result["split_rows"],
                      "splits": per_split,
                      "vocab_sha256": ARM2_VOCAB_SHA256,
                      "role_image_sha256": ARM2_ROLE_IMAGE_SHA256,
                      "checkpoint_identity_sha256": arm2_checkpoint_identity()},
                     indent=1))
    return 0


def cmd_build(args) -> int:
    fmt = ac.load_format()
    gen = ac.load_gen()
    producer = ac.load_producer()
    db = ac.load_decisionbank()
    validate = ac.make_validator(BUILD_SCHEMA_KEYS, BUILD_LABELS)

    out_dir = Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"out_dir must be new or empty: {out_dir}")
    # Ensure the directory exists so gitignore directory-only patterns (e.g.
    # "data/") match during the check-ignore gate (git does not match a
    # directory pattern against a non-existent path).
    out_dir.mkdir(parents=True, exist_ok=True)
    _require_git_ignored(out_dir)

    (plan, split_member_idx, split_items, split_targets, split_outcomes,
     checks, items_sha) = reproduce_pinned_plan(fmt, producer, db, args.shard_dir)
    vocab, roles, merge_sha, vocab_checks = build_arm2_vocab(
        fmt, gen, split_items["train"], args.vocab_target)
    tok = a2.SubwordTokenizer(vocab)

    out_parent = out_dir.parent
    out_parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".arm2-build-staging-",
                                    dir=str(out_parent)))
    published = False
    try:
        split_metas = {}
        format_reports = {}
        for s in SPLITS:
            meta, report = build_split_arm2(
                split_items[s], split_targets[s], split_outcomes[s], tok, fmt,
                args.t, s, staging, k_max=ac.K_MAX)
            split_metas[s] = meta
            format_reports[s] = report
        # Exact pinned vocab bytes.
        vocab_bytes = ac.canonical_vocab_bytes(vocab)
        if hashlib.sha256(vocab_bytes).hexdigest() != ARM2_VOCAB_SHA256:
            raise ValueError("arm-2 vocab canonical bytes != pinned sha")
        (staging / "vocab.json").write_bytes(vocab_bytes)
        meta = build_arm2_metadata(fmt, gen, vocab, roles, split_metas, args.t,
                                   merge_sha, items_sha)
        (staging / "meta.json").write_bytes(
            json.dumps(meta, indent=2, ensure_ascii=False).encode("utf-8") + b"\n")
        manifest = _write_manifest(staging, {
            "max_seq_len": args.t,
            "split_rows": {s: split_metas[s]["num_examples"] for s in SPLITS},
            "members": len(plan["members"]),
            "salt_used": plan["split"]["salt"],
            "merge_sequence_sha256": merge_sha,
            "train_items_sha256": items_sha["train"],
            "val_items_sha256": items_sha["val"],
            "test_items_sha256": items_sha["test"],
        })
        # Fail-closed self-verification before publication.
        verify_report = load_and_verify_data_dir(staging, fmt, gen,
                                                 splits=SPLITS, expect_t=args.t)
        if os.path.exists(str(out_dir)) and any(out_dir.iterdir()):
            raise ValueError(f"out_dir became non-empty: {out_dir}")
        if out_dir.exists():
            out_dir.rmdir()
        os.rename(staging, out_dir)
        published = True
    finally:
        if not published:
            shutil.rmtree(staging, ignore_errors=True)

    manifest_sha = ac.sha256_file(out_dir / "manifest.json")
    meta_sha = ac.sha256_file(out_dir / "meta.json")
    vocab_file_sha = ac.sha256_file(out_dir / "vocab.json")

    def _file_entry(name):
        p = out_dir / name
        return {"sha256": ac.sha256_file(p), "bytes": p.stat().st_size}
    # Filename-keyed listing for stdout only (never enters the validated record).
    file_listing = {p.name: _file_entry(p.name)
                    for p in sorted(out_dir.iterdir()) if p.is_file()}
    # Aggregate-record file SHAs nested under schema-safe logical keys (the
    # aggregate-only validator allowlists keys; filenames never appear in it).
    output_files = {
        s: {part: _file_entry(f"{s}_{part}.bin")
            for part in ("tokens", "len", "k", "target", "outcome")}
        for s in SPLITS
    }
    output_files["vocab"] = _file_entry("vocab.json")
    output_files["meta"] = _file_entry("meta.json")
    output_files["manifest"] = _file_entry("manifest.json")
    result = {
        "probe": "build",
        "arm": "arm2",
        "stage": "build",
        "tokenizer": ARM2_TOKENIZER,
        "tokenizer_rule": "greedy_longest_match",
        "external_train_only": True,
        "od_eval_only": True,
        "deterministic": True,
        "strict_full_coverage": True,
        "p1_truncation": False,
        "runtime_truncation": False,
        "silent_exclusion": False,
        "fail_closed": True,
        "old_v_rejected": True,
        "identity": "m5-checkpoint-identity-v1",
        "identity_distinct": True,
        "t": args.t,
        "max_seq_len": args.t,
        "k_max": ac.K_MAX,
        "members": len(plan["members"]),
        "salt_used": plan["split"]["salt"],
        "split_rows": {s: split_metas[s]["num_examples"] for s in SPLITS},
        "vocab_sha256": ARM2_VOCAB_SHA256,
        "vocab_size": len(vocab),
        "role_image_sha256": ARM2_ROLE_IMAGE_SHA256,
        "merge_sequence_sha256": merge_sha,
        "vocab_file_sha256": vocab_file_sha,
        "meta_file_sha256": meta_sha,
        "manifest_sha256": manifest_sha,
        "baseline_vocab_sha256": ac.TRAIN_VOCAB_SHA256,
        "baseline_role_image_sha256": ac.TRAIN_ROLE_IMAGE_SHA256,
        "checkpoint_identity_sha256": arm2_checkpoint_identity(),
        "baseline_checkpoint_identity_sha256": baseline_checkpoint_identity(),
        "train_items_sha256": items_sha["train"],
        "val_items_sha256": items_sha["val"],
        "test_items_sha256": items_sha["test"],
        "targets_outcomes_unchanged": True,
        "binaries": {s: format_reports[s] for s in SPLITS},
        "splits": {s: {k: split_metas[s][k] for k in
                       ("num_examples", "max_observed_len", "min_observed_len",
                        "k_values")} for s in SPLITS},
        "output_files": output_files,
        "cross_checks": {**checks, **vocab_checks,
                         "verify": "PASS" if verify_report["all_checks_pass"] else "FAIL"},
        "all_checks_pass": True,
        "plan_reproduced": True,
    }
    ac.emit_record(result, validate, Path(args.out) if args.out else None)
    print(json.dumps({
        "all_checks_pass": True,
        "out_dir": str(out_dir),
        "split_rows": result["split_rows"],
        "vocab_sha256": vocab_file_sha,
        "role_image_sha256": ARM2_ROLE_IMAGE_SHA256,
        "meta_sha256": meta_sha,
        "manifest_sha256": manifest_sha,
        "checkpoint_identity_sha256": arm2_checkpoint_identity(),
        "output_files": file_listing,
    }, indent=1))
    return 0


def cmd_verify(args) -> int:
    fmt = ac.load_format()
    gen = ac.load_gen()
    splits = tuple(s for s in args.splits.split(",") if s) if args.splits else SPLITS
    report = load_and_verify_data_dir(args.data_dir, fmt, gen, splits=splits,
                                      expect_t=args.t)
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("plan")
    p.add_argument("--shard-dir", default=str(ac.DECISIONBANK_SHARD_DIR))
    p.add_argument("--vocab-target", type=int, default=ac.TRAIN_VOCAB_SIZE)
    p.add_argument("--t", type=int, default=ARM2_T)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser("build")
    p.add_argument("--shard-dir", default=str(ac.DECISIONBANK_SHARD_DIR))
    p.add_argument("--vocab-target", type=int, default=ac.TRAIN_VOCAB_SIZE)
    p.add_argument("--t", type=int, default=ARM2_T)
    p.add_argument("--out-dir", required=True,
                   help="NEW or empty git-ignored output directory")
    p.add_argument("--out", default=None, help="aggregate-only record path")
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("verify")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--splits", default=None, help="comma-separated (default train,val,test)")
    p.add_argument("--t", type=int, default=ARM2_T)
    p.set_defaults(func=cmd_verify)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
