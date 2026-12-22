#!/usr/bin/env python3
"""Arm 2 aggregate-only OD eval layout at T2304 (covers every arm2-over-T row).

Implements the lead structural-OOV build brief Arm 2 eval item: an aggregate-
only OD eval layout that covers EVERY arm2-over-T row and preserves row
order/metric compatibility, reusing evals/od-perf/odperf_build_recovery.py
concepts. The old fixed 39+2 odrec recovery split does NOT cover arm2: under
the arm-2 subword tokenizer 103 full-view / 64 published-feasible OD rows are
over T1024 (pinned from logs/od-repr-arm2-probe-b84ab8b.json), so this layout
is built at T2304 (measured arm-2 max length 2231 + headroom) with strict full
coverage — no p1 truncation, no silent row exclusion, no runtime truncation.

Layout (pinned OD source order preserved within every split):
  - odarm2        — every OD row passing K bounds and the role guard, in exact
                    pinned source order, at T2304, targets/outcomes unchanged
                    (odperf_diagnose.target_and_outcome). Covers all arm2-over-T
                    rows.
  - odarm2_rg_a / odarm2_rg_b — the role-guard rows, each isolated into its own
                    one-row split at T2304 (od-perf concept) with the documented
                    role-guard-only bypass; every other guard stays active and
                    pool_ok=0 (fallback readout) is required fail-closed.
                    NOTE: the C++ --role-row-fallback infer allowlist
                    (src/model.h role_row_fallback_split_allowed) currently
                    pins odrec_rg_a/odrec_rg_b only; running these arm-2
                    one-row splits with that bypass on GPU requires a
                    lead-approved allowlist extension. The layout build itself
                    is CPU-only and needs no C++ change.

Aggregate-only discipline: the emitted record carries counts, SHA-256 hashes,
and order-chain hashes only — no raw rows, item IDs, prose, or token strings
(armcommon.make_validator enforced fail-closed). Binary artifacts and the
row-mapping plan stay in git-ignored storage.

Cross-checks (fail-closed) against the pinned arm-2 probe record:
  rows=2352, baseline feasible=2311, baseline over-T1024=39, role-guard=2,
  arm2 over-T1024 full=103, arm2 over-T1024 feasible=64, arm2 max len=2231.

Usage:
  python3 evals/od-repr/arm2_od_eval_layout.py build \
      --vocab /path/to/arm2/vocab.json --out-dir <new git-ignored dir> \
      [--out aggregate-record.json]
  python3 evals/od-repr/arm2_od_eval_layout.py verify --data-dir <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import armcommon as ac  # noqa: E402
import arm2_subword as a2  # noqa: E402
import arm2_build_binaries as abb  # noqa: E402

# Pinned OD eval facts (logs/od-repr-arm2-probe-b84ab8b.json, code b84ab8b).
OD_ROWS = 2352
BASELINE_FEASIBLE = 2311
BASELINE_OVER_T1024 = 39
BASELINE_ROLE_GUARD = 2
ARM2_OVER_T1024_FULL = 103
ARM2_OVER_T1024_FEASIBLE = 64
ARM2_MAX_LEN = 2231
ARM2_NATIVE_FEASIBLE_T1024 = 2247
T_BASELINE = 1024

SPLIT_MAIN = "odarm2"
SPLIT_RG = ("odarm2_rg_a", "odarm2_rg_b")

LAYOUT_SCHEMA_KEYS = {
    "probe", "arm", "stage", "tokenizer", "tokenizer_rule",
    "external_train_only", "od_eval_only", "deterministic",
    "strict_full_coverage", "p1_truncation", "runtime_truncation",
    "silent_exclusion", "fail_closed", "old_v_rejected", "identity",
    "t", "max_seq_len", "k_max", "t_baseline",
    "vocab_sha256", "vocab_size", "role_image_sha256",
    "checkpoint_identity_sha256", "od_jsonl_sha256",
    "rows_total", "baseline_feasible", "baseline_over_t1024",
    "baseline_role_guard", "arm2_over_t1024_full",
    "arm2_over_t1024_feasible", "arm2_max_len",
    "arm2_native_feasible_t1024", "arm2_feasible_t2304",
    "splits", "split", "rows", "num_examples", "max_observed_len",
    "min_observed_len", "k_values", "order_chain_sha256",
    "target_sha256", "outcome_sha256", "k_sha256", "tokens_sha256",
    "len_sha256", "meta_sha256", "vocab_file_sha256", "manifest_sha256",
    "role_guard_bypassed_rows", "pool_ok_zero_rows", "pool_ok_rows",
    "verbatim_rows_validated", "rows_truncated",
    "qtype", "choice", "noul", "score", "all", "full", "feasible",
    "cross_checks", "all_checks_pass", "coverage", "over_t1024",
    "role_guard", "k_out_of_range", "output_files", "sha256", "bytes",
    "aggregate_only", "code_commit", "code_dirty",
    "raw_rows_ids_or_token_strings_in_report", "PASS", "FAIL",
    "metric_compatibility", "row_order", "source_order",
    "targets_outcomes_unchanged",
    # cross-check key names (values are bools / PASS / FAIL)
    "rows_cross_check", "baseline_feasible_cross_check",
    "baseline_over_t_cross_check", "baseline_role_guard_cross_check",
    "baseline_k_out_of_range_cross_check", "arm2_over_t_full_cross_check",
    "arm2_over_t_feasible_cross_check", "arm2_max_len_cross_check",
    "arm2_native_feasible_cross_check", "arm2_full_coverage_t2304_cross_check",
    "vocab_cross_check", "role_image_cross_check",
}
LAYOUT_LABELS = {"arm2", "subword", "od_eval_layout", "build", "verify",
                 "greedy_longest_match", "sentinel_aware", "od_eval_only",
                 "external_train_only", "deterministic", "strict_T",
                 "no_p1_truncation", "full_coverage", "aggregate_only",
                 "odarm2", "odarm2_rg_a", "odarm2_rg_b", "source_order",
                 "metric_compatible", "m5-checkpoint-identity-v1",
                 "full", "PASS", "FAIL", abb.ARM2_TOKENIZER}


def order_chain_sha256(positions) -> str:
    """Order-preserving aggregate hash over source positions (ints only)."""
    h = hashlib.sha256()
    for p in positions:
        h.update(str(int(p)).encode("utf-8") + b"\n")
    return h.hexdigest()


def analyze_od_rows_arm2(fmt, probe_mod, diag, tok, od_rows, t):
    """Per-row arm-2 analysis in pinned source order (in-memory only).

    Raises fail-closed if any row exceeds T (strict full coverage). Returns a
    list of per-row info dicts; callers reduce to aggregates before emitting.
    """
    infos = []
    for pos, item in enumerate(od_rows):
        base_feasible, base_reason = probe_mod.feasible_subset(item)
        base_len = probe_mod.a1_original_len(item)
        ids, valid_len, stats = abb.format_a1_tokens_arm2(item, tok, fmt, t)
        abb.verify_a1_verbatim_arm2(item, tok, fmt, ids, valid_len, t)
        k = len(fmt.options(item["question"]))
        k_ok = 1 <= k <= fmt.K_MAX
        try:
            fmt.validate_a1_state_for_option_roles(item)
            role_guard_ok = True
        except ValueError:
            role_guard_ok = False
        target, outcome = diag.target_and_outcome(item)
        infos.append({
            "pos": pos,
            "item": item,
            "ids": ids,
            "valid_len": valid_len,
            "base_feasible": base_feasible,
            "base_reason": base_reason,
            "base_len": base_len,
            "arm_len": valid_len,
            "k": k,
            "k_ok": k_ok,
            "role_guard_ok": role_guard_ok,
            "target": target,
            "outcome": outcome,
            "qtype": item["question"]["type"],
        })
    return infos


# Default expected aggregates = the pinned arm-2 probe record values.
DEFAULT_EXPECT = {
    "rows_total": OD_ROWS,
    "baseline_feasible": BASELINE_FEASIBLE,
    "baseline_over_t1024": BASELINE_OVER_T1024,
    "baseline_role_guard": BASELINE_ROLE_GUARD,
    "arm2_over_t1024_full": ARM2_OVER_T1024_FULL,
    "arm2_over_t1024_feasible": ARM2_OVER_T1024_FEASIBLE,
    "arm2_max_len": ARM2_MAX_LEN,
    "arm2_native_feasible_t1024": ARM2_NATIVE_FEASIBLE_T1024,
}


def build_od_eval_layout(fmt, gen, probe_mod, diag, tok, vocab, roles, od_rows,
                         out_dir, t=abb.ARM2_T, t_baseline=T_BASELINE,
                         expect=None, expect_vocab_sha256=abb.ARM2_VOCAB_SHA256,
                         expect_role_image_sha256=abb.ARM2_ROLE_IMAGE_SHA256):
    """Build the aggregate-only arm-2 OD eval layout. Returns (result, plan).

    result is aggregate-only (validated by the caller); plan carries the
    row-mapping for git-ignored private storage only.

    expect/t_baseline/expect_* default to the real pinned arm-2 probe values;
    tests override them for synthetic fixtures. Any cross-check mismatch raises
    fail-closed before binaries are published.
    """
    expect = dict(DEFAULT_EXPECT if expect is None else expect)
    out_dir = Path(out_dir)
    infos = analyze_od_rows_arm2(fmt, probe_mod, diag, tok, od_rows, t)

    rows_total = len(infos)
    baseline_feasible = sum(1 for i in infos if i["base_feasible"])
    baseline_over_t = sum(1 for i in infos if i["base_reason"] == "over_t1024")
    baseline_rg = sum(1 for i in infos if i["base_reason"] == "role_guard")
    baseline_k_oor = sum(1 for i in infos if i["base_reason"] == "k_out_of_range")
    arm2_over_t_full = sum(1 for i in infos if i["arm_len"] > t_baseline)
    arm2_over_t_feasible = sum(1 for i in infos
                               if i["base_feasible"] and i["arm_len"] > t_baseline)
    arm2_max_len = max(i["arm_len"] for i in infos)
    arm2_native_feasible = sum(
        1 for i in infos
        if i["arm_len"] <= t_baseline and i["k_ok"] and i["role_guard_ok"])
    arm2_feasible_t2304 = sum(1 for i in infos if i["arm_len"] <= t)

    # Fail-closed cross-checks against the pinned arm-2 probe record.
    checks = {
        "rows_cross_check": bool(rows_total == expect["rows_total"]),
        "baseline_feasible_cross_check": bool(
            baseline_feasible == expect["baseline_feasible"]),
        "baseline_over_t_cross_check": bool(
            baseline_over_t == expect["baseline_over_t1024"]),
        "baseline_role_guard_cross_check": bool(
            baseline_rg == expect["baseline_role_guard"]),
        "baseline_k_out_of_range_cross_check": bool(baseline_k_oor == 0),
        "arm2_over_t_full_cross_check": bool(
            arm2_over_t_full == expect["arm2_over_t1024_full"]),
        "arm2_over_t_feasible_cross_check": bool(
            arm2_over_t_feasible == expect["arm2_over_t1024_feasible"]),
        "arm2_max_len_cross_check": bool(arm2_max_len == expect["arm2_max_len"]),
        "arm2_native_feasible_cross_check": bool(
            arm2_native_feasible == expect["arm2_native_feasible_t1024"]),
        "arm2_full_coverage_t2304_cross_check": bool(arm2_feasible_t2304 == rows_total),
        "vocab_cross_check": bool(
            ac.vocab_sha256_of(vocab) == expect_vocab_sha256),
        "role_image_cross_check": bool(
            roles["role_image_sha256"] == expect_role_image_sha256),
    }
    if not all(checks.values()):
        raise ValueError("OD eval layout cross-check failed: "
                         + json.dumps({k: v for k, v in checks.items() if not v}))

    # Layout assignment: main split = K-ok + role-guard-ok rows in source
    # order; role-guard rows isolated into one-row splits (od-perf concept).
    main_infos = [i for i in infos if i["k_ok"] and i["role_guard_ok"]]
    rg_infos = [i for i in infos if i["k_ok"] and not i["role_guard_ok"]]
    k_oor_infos = [i for i in infos if not i["k_ok"]]
    if k_oor_infos:
        raise ValueError("k_out_of_range rows present; layout refuses silent "
                         "exclusion (handle explicitly)")
    # Role-guard one-row split names (real data: exactly odarm2_rg_a/b).
    rg_names = [f"odarm2_rg_{chr(ord('a') + i)}" for i in range(len(rg_infos))]

    out_dir.mkdir(parents=True, exist_ok=True)
    split_metas = {}
    split_reports = {}
    split_order = {}
    plan = {"splits": {}}

    def _build(split_name, rows, bypass):
        items = [i["item"] for i in rows]
        targets = [i["target"] for i in rows]
        outcomes = [i["outcome"] for i in rows]
        meta, report = abb.build_split_arm2(
            items, targets, outcomes, tok, fmt, t, split_name, out_dir,
            k_max=ac.K_MAX, role_guard_bypass=bypass)
        split_metas[split_name] = meta
        split_reports[split_name] = report
        split_order[split_name] = [i["pos"] for i in rows]
        plan["splits"][split_name] = {
            "source_positions": [i["pos"] for i in rows],
            "role_guard_bypassed": bool(bypass),
        }
        # pool_ok simulation (od-perf concept), aggregate recording only.
        pool_ok_zero = 0
        pool_ok = 0
        for i in rows:
            sim = diag.simulate_pool_ok(i["ids"], i["valid_len"], i["k"],
                                        roles, len(vocab))
            if sim["pool_ok"] == 0:
                pool_ok_zero += 1
            else:
                pool_ok += 1
        if bypass and pool_ok_zero != len(rows):
            raise ValueError(f"{split_name}: role-guard bypass requires pool_ok=0 "
                             "on every row (fallback readout)")
        return pool_ok_zero, pool_ok

    pool = {}
    pool[SPLIT_MAIN] = _build(SPLIT_MAIN, main_infos, bypass=False)
    for name, info in zip(rg_names, rg_infos):
        pool[name] = _build(name, [info], bypass=True)

    # vocab + meta + manifest
    vocab_bytes = ac.canonical_vocab_bytes(vocab)
    if hashlib.sha256(vocab_bytes).hexdigest() != expect_vocab_sha256:
        raise ValueError("arm-2 vocab canonical bytes != pinned sha")
    (out_dir / "vocab.json").write_bytes(vocab_bytes)
    meta = abb.build_arm2_metadata(fmt, gen, vocab, roles, split_metas, t,
                                   merge_sha=abb.ARM2_MERGE_SEQUENCE_SHA256,
                                   items_sha={})
    # eval-only dir: no train/val/test membership
    meta["num_train"] = 0
    meta["num_val"] = 0
    meta["num_test"] = 0
    meta["eval_layout"] = True
    (out_dir / "meta.json").write_bytes(
        json.dumps(meta, indent=2, ensure_ascii=False).encode("utf-8") + b"\n")

    # Per-split aggregate hashes (content hashes; no raw data emitted).
    split_blocks = []
    all_split_names = [SPLIT_MAIN, *rg_names]
    for name in all_split_names:
        m = split_metas[name]
        rep = split_reports[name]
        block = {
            "split": name,
            "rows": m["num_examples"],
            "num_examples": m["num_examples"],
            "max_observed_len": m["max_observed_len"],
            "min_observed_len": m["min_observed_len"],
            "k_values": m["k_values"],
            "order_chain_sha256": order_chain_sha256(split_order[name]),
            "tokens_sha256": ac.sha256_file(out_dir / f"{name}_tokens.bin"),
            "len_sha256": ac.sha256_file(out_dir / f"{name}_len.bin"),
            "k_sha256": ac.sha256_file(out_dir / f"{name}_k.bin"),
            "target_sha256": ac.sha256_file(out_dir / f"{name}_target.bin"),
            "outcome_sha256": ac.sha256_file(out_dir / f"{name}_outcome.bin"),
            "role_guard_bypassed_rows": rep["role_guard_bypassed_rows"],
            "pool_ok_zero_rows": pool[name][0],
            "pool_ok_rows": pool[name][1],
            "verbatim_rows_validated": rep["verbatim_rows_validated"],
            "rows_truncated": rep["rows_truncated"],
        }
        split_blocks.append(block)

    manifest = abb._write_manifest(out_dir, {
        "max_seq_len": t,
        "eval_layout": True,
        "splits": all_split_names,
        "rows_total": rows_total,
    }, vocab_sha256=expect_vocab_sha256,
        role_image_sha256=expect_role_image_sha256)
    manifest_sha = ac.sha256_file(out_dir / "manifest.json")
    meta_sha = ac.sha256_file(out_dir / "meta.json")

    result = {
        "probe": "od_eval_layout",
        "arm": "arm2",
        "stage": "build",
        "tokenizer": abb.ARM2_TOKENIZER,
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
        "t": t,
        "max_seq_len": t,
        "k_max": ac.K_MAX,
        "t_baseline": t_baseline,
        "vocab_sha256": abb.ARM2_VOCAB_SHA256,
        "vocab_size": len(vocab),
        "role_image_sha256": abb.ARM2_ROLE_IMAGE_SHA256,
        "checkpoint_identity_sha256": abb.arm2_checkpoint_identity(),
        "od_jsonl_sha256": ac.OD_JSONL_SHA256,
        "rows_total": rows_total,
        "baseline_feasible": baseline_feasible,
        "baseline_over_t1024": baseline_over_t,
        "baseline_role_guard": baseline_rg,
        "arm2_over_t1024_full": arm2_over_t_full,
        "arm2_over_t1024_feasible": arm2_over_t_feasible,
        "arm2_max_len": arm2_max_len,
        "arm2_native_feasible_t1024": arm2_native_feasible,
        "arm2_feasible_t2304": arm2_feasible_t2304,
        "coverage": "full",
        "row_order": "source_order",
        "metric_compatibility": "metric_compatible",
        "targets_outcomes_unchanged": True,
        "splits": split_blocks,
        "meta_sha256": meta_sha,
        "manifest_sha256": manifest_sha,
        "vocab_file_sha256": ac.sha256_file(out_dir / "vocab.json"),
        "cross_checks": checks,
        "all_checks_pass": True,
    }
    return result, plan, split_metas, all_split_names


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _require_git_ignored(path: Path) -> None:
    result = subprocess.run(["git", "check-ignore", "--", str(path)],
                            cwd=str(ac.REPO), capture_output=True, text=True)
    if result.returncode != 0:
        raise ValueError(f"output directory must be git-ignored: {path}")


def _load_verify_vocab(fmt, gen, vocab_path):
    vocab_path = Path(vocab_path)
    sha = ac.sha256_file(vocab_path)
    if sha != abb.ARM2_VOCAB_SHA256:
        raise ValueError(f"old-vocab fail-closed: vocab sha {sha} != pinned "
                         f"arm-2 {abb.ARM2_VOCAB_SHA256}")
    vocab = fmt.load_vocab_json(vocab_path)
    if len(vocab) != abb.ARM2_VOCAB_SIZE:
        raise ValueError(f"vocab size {len(vocab)} != pinned {abb.ARM2_VOCAB_SIZE}")
    roles = gen.build_option_roles(vocab, ac.K_MAX)
    if roles["role_image_sha256"] != abb.ARM2_ROLE_IMAGE_SHA256:
        raise ValueError("role image mismatch vs pinned arm-2 role image")
    return vocab, roles


def cmd_build(args) -> int:
    fmt = ac.load_format()
    gen = ac.load_gen()
    probe_mod = ac.load_probe()
    diag = ac.load_module("od_repr_odperf_diagnose",
                          ac.REPO / "evals" / "od-perf" / "odperf_diagnose.py")
    validate = ac.make_validator(LAYOUT_SCHEMA_KEYS, LAYOUT_LABELS)

    vocab, roles = _load_verify_vocab(fmt, gen, args.vocab)
    tok = a2.SubwordTokenizer(vocab)
    od_rows = ac.load_pinned_od_rows()

    out_dir = Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"out_dir must be new or empty: {out_dir}")
    # Ensure the directory exists so gitignore directory-only patterns match
    # during the check-ignore gate (git skips directory patterns for
    # non-existent paths).
    out_dir.mkdir(parents=True, exist_ok=True)
    _require_git_ignored(out_dir)
    out_parent = out_dir.parent
    out_parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".arm2-od-layout-staging-",
                                    dir=str(out_parent)))
    published = False
    try:
        result, plan, _split_metas, split_names = build_od_eval_layout(
            fmt, gen, probe_mod, diag, tok, vocab, roles, od_rows, staging,
            t=args.t)
        # Fail-closed self-verification before publication.
        abb.load_and_verify_data_dir(staging, fmt, gen, splits=tuple(split_names),
                                     expect_t=args.t)
        if out_dir.exists():
            out_dir.rmdir()
        os.rename(staging, out_dir)
        published = True
        # Private row-mapping plan (git-ignored storage; never committed).
        plan_path = out_dir / "layout-plan.json"
        plan_path.write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n",
                             encoding="utf-8")
    finally:
        if not published:
            shutil.rmtree(staging, ignore_errors=True)

    ac.emit_record(result, validate, Path(args.out) if args.out else None)
    print(json.dumps({
        "all_checks_pass": True,
        "out_dir": str(out_dir),
        "rows_total": result["rows_total"],
        "arm2_over_t1024_full": result["arm2_over_t1024_full"],
        "arm2_over_t1024_feasible": result["arm2_over_t1024_feasible"],
        "arm2_max_len": result["arm2_max_len"],
        "splits": [{k: b[k] for k in ("split", "rows", "max_observed_len",
                                      "order_chain_sha256")}
                   for b in result["splits"]],
        "meta_sha256": result["meta_sha256"],
        "manifest_sha256": result["manifest_sha256"],
    }, indent=1))
    return 0


def cmd_verify(args) -> int:
    fmt = ac.load_format()
    gen = ac.load_gen()
    report = abb.load_and_verify_data_dir(args.data_dir, fmt, gen,
                                          splits=(SPLIT_MAIN, *SPLIT_RG),
                                          expect_t=args.t)
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build")
    p.add_argument("--vocab", required=True, help="pinned arm-2 vocab.json")
    p.add_argument("--out-dir", required=True, help="NEW or empty git-ignored dir")
    p.add_argument("--t", type=int, default=abb.ARM2_T)
    p.add_argument("--out", default=None, help="aggregate-only record path")
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("verify")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--t", type=int, default=abb.ARM2_T)
    p.set_defaults(func=cmd_verify)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
