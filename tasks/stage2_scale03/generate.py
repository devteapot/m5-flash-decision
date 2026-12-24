#!/usr/bin/env python3
"""Generate scale03 rows with sequential, bounded `vibe -p` headless calls.

Standard ~/.vibe authentication is inherited unchanged. Tools are disabled,
usage is checked before and after every call, and the default 58% software
pause leaves margin below the rig's 60% hard pause. Long runs belong under
rig-bg. Completed calls resume from their private exports without duplication.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

DEFAULT_OD = Path("/home/carlid/dev/m5-flash-decision/evals/phase0/.cache/ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe/opendecisions.jsonl")
DEFAULT_SCALA01 = Path("/mnt/ssd/m5-datasets/synth-stage2-scale01-20261223/frozen/probe-rows-512.jsonl")
DEFAULT_PRIOR = Path("/mnt/ssd/m5-datasets/synth-stage2-scale01-20261223/prior-accepted-rows.jsonl")
SYSTEM_PROMPT = """You are a synthetic data generator. Invent fictional everyday and professional decision scenarios for model training. Output ONLY one valid JSON array, with no markdown, commentary, or extra fields.

Each array element must have exactly these eight fields and no others: row_id, domain, reasoning_type, structure, question_stem, options, soft_labels, difficulty. Follow the supplied row plan exactly, including row order, row_id, category assignments, option count, and calibration target. Never output option_count, calibration, metadata, or any other extra key. The calibration target is expressed only through soft_labels; do not copy it into the row.

High-level structural patterns only: multi_constraint_choice balances competing constraints; causal_consequence reasons about likely consequences; commonsense_selection uses everyday causal knowledge; pairwise_preference compares responses with calibrated preference; intent_classification selects among plausible intents; calibrated_attribute makes a binary judgment under uncertainty; numeric_tradeoff compares costs, benefits, and risks.

Each question_stem must be 18-90 words, contain a concrete fictional situation with at least two interacting constraints or pieces of evidence, and end with a clear decision question. Each option must be a distinct, plausible, scenario-specific choice of 3-24 words; do not use generic fixed yes/no options. soft_labels must contain one finite non-negative probability per option and sum to 1.0. For calibration=uncertain, keep the largest probability at most 0.70. For calibration=tie, make the two largest probabilities differ by at most 0.02. For calibration=confident, give the largest probability at least 0.40 while preserving meaningful uncertainty where appropriate.

Use only the high-level patterns above as structural references. Never copy, paraphrase, or mention any real dataset, benchmark, exam, or existing question-answer pair. Do not read files or use tools. Do not use real people's private data. All names, places, numbers, and events must be invented. Return strict JSON only.
"""


def write_bytes(path: Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)


def replace_bytes(path: Path, data: bytes) -> None:
    temporary = path.with_name(path.name + ".tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
    os.replace(temporary, path)
    os.chmod(path, 0o600)


def write_json(path: Path, value: dict) -> None:
    replace_bytes(path, (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode())


def secure_tree(root: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(root):
        os.chmod(dirpath, 0o700)
        for name in filenames:
            path = Path(dirpath) / name
            if not path.is_symlink():
                os.chmod(path, 0o600)


def usage_pct(rig_budget: Path) -> int:
    result = subprocess.run([str(rig_budget), "--json"], capture_output=True, text=True, timeout=25)
    if result.returncode != 0:
        raise RuntimeError("could not read rig budget")
    value = json.loads(result.stdout).get("vibe", {}).get("usage_pct")
    if not isinstance(value, int) or not 0 <= value <= 100:
        raise RuntimeError("rig budget returned no valid Vibe usage percentage")
    return value


def read_call_export(call_dir: Path) -> dict:
    """Use export accounting as authoritative, including for failed calls."""
    path = call_dir / "export" / "export.json"
    if not path.is_file():
        raise RuntimeError(f"missing token usage export for {call_dir.name}: {path}")
    try:
        return common.read_export_accounting(path)
    except ValueError as exc:
        raise RuntimeError(f"invalid token usage export for {call_dir.name}: {exc}") from exc


def read_call_usage(call_dir: Path) -> dict:
    return read_call_export(call_dir)["usage"]


def report_int(report: dict, key: str, call_id: str) -> int:
    value = report.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RuntimeError(f"invalid {key} in {call_id} report")
    return value


def validate_report_export(report: dict, export: dict, call_id: str) -> None:
    returncode = report_int(report, "returncode", call_id)
    if returncode != export["exit_code"]:
        raise RuntimeError(f"report/export exit mismatch for {call_id}")
    clean = export["exit_code"] == 0 and export["outcome"] == "finished" and export["steps"] == 1
    if report.get("status") == "completed" and not clean:
        raise RuntimeError(f"report/export status mismatch for {call_id}")
    if report.get("call_id") not in (None, call_id):
        raise RuntimeError(f"report call_id mismatch for {call_id}")


def validate_call_rows(report: dict, call_dir: Path, export_usage: dict,
                       plan: list[dict] | None, seen_row_ids: set[str]) -> tuple[int, int, list[dict]]:
    call_id = call_dir.name
    plan_start = report_int(report, "plan_start_index", call_id)
    plan_count = report_int(report, "plan_count", call_id)
    rows_total = report_int(report, "rows_total", call_id)
    rows_accepted = report_int(report, "rows_accepted", call_id)
    rows_rejected = report_int(report, "rows_rejected", call_id)
    if plan_count == 0 or rows_total != rows_accepted + rows_rejected:
        raise RuntimeError(f"report row/plan count mismatch for {call_id}")
    if report.get("status") == "completed" and rows_total != plan_count:
        raise RuntimeError(f"completed report row count mismatch for {call_id}")
    if plan is not None:
        if plan_start + plan_count > len(plan):
            raise RuntimeError(f"report plan range mismatch for {call_id}")
        if report.get("plan_start") not in (None, plan[plan_start]["row_id"]):
            raise RuntimeError(f"report plan_start mismatch for {call_id}")
    rows_path = call_dir / "accepted.jsonl"
    if rows_path.exists():
        rows = common.load_jsonl(rows_path)
    elif rows_accepted:
        raise RuntimeError(f"missing accepted rows for {call_id}")
    else:
        rows = []
    if len(rows) != rows_accepted:
        raise RuntimeError(f"accepted row count mismatch for {call_id}")
    plan_indices = {row["row_id"]: index for index, row in enumerate(plan or [])}
    previous_plan_index = -1
    for row in rows:
        row_id = row.get("row_id")
        if not isinstance(row_id, str) or not row_id or row_id in seen_row_ids:
            raise RuntimeError(f"duplicate or invalid accepted row_id for {call_id}")
        planned = None
        if plan is not None:
            planned_index = plan_indices.get(row_id)
            if (planned_index is None or not plan_start <= planned_index < plan_start + plan_count
                    or planned_index <= previous_plan_index):
                raise RuntimeError(f"accepted row plan range/order mismatch for {call_id}")
            planned = plan[planned_index]
            previous_plan_index = planned_index
        errors = common.validate_row(row, planned, final=True)
        if errors:
            raise RuntimeError(f"invalid accepted row in {call_id}: {','.join(errors)}")
        provenance = row["provenance"]
        if provenance.get("call_id") != call_id:
            raise RuntimeError(f"accepted row call_id mismatch for {call_id}")
        if provenance.get("call_total_tokens") != export_usage["total_tokens"]:
            raise RuntimeError(f"accepted row token provenance mismatch for {call_id}")
        seen_row_ids.add(row_id)
    return plan_start, plan_count, rows


def usage_totals(reports: list[dict]) -> dict:
    totals = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    for report in reports:
        try:
            usage = common.normalize_usage(report.get("usage"))
        except ValueError as exc:
            raise RuntimeError(f"invalid usage for {report.get('call_id', 'unknown')}: {exc}") from exc
        for key in totals:
            totals[key] += usage[key]
    return totals


def call_reserve(reports: list[dict], per_call_max: int, configured: int) -> int:
    """Reserve observed input+output; excess over the cap pauses for explicit disposition."""
    max_input = 0
    max_output = per_call_max
    for report in reports:
        try:
            usage = common.normalize_usage(report.get("usage"))
        except ValueError as exc:
            raise RuntimeError(f"invalid usage for {report.get('call_id', 'unknown')}: {exc}") from exc
        max_input = max(max_input, usage["input_tokens"])
        max_output = max(max_output, usage["output_tokens"])
    return max(configured, max_input + max_output)


def validate_token_caps(max_total: int, per_call_max: int, reserve: int) -> None:
    if not 0 < per_call_max <= reserve <= max_total:
        raise ValueError(
            "require 0 < per-call-max-tokens <= per-call-reserve-tokens <= max-total-tokens"
        )


def token_cap_pause(total_tokens: int, max_total: int, reserve: int) -> dict | None:
    """Return cap evidence when actual usage or the next full reserve crosses the cap."""
    if total_tokens < max_total and total_tokens + reserve <= max_total:
        return None
    return {
        "status": "paused_token_cap",
        "total_tokens": total_tokens,
        "max_total_tokens": max_total,
        "reserve_tokens": reserve,
        "cap_overshoot_tokens": max(0, total_tokens - max_total),
        "cap_headroom_tokens": max(0, max_total - total_tokens),
    }


def validate_usage_caps(pause_pct: int, hard_pct: int) -> None:
    if not 0 < pause_pct < hard_pct <= 60:
        raise ValueError("require 0 < usage-pause-pct < hard-usage-pct <= 60")


def load_dedup_rows(paths: list[Path]) -> list[dict]:
    rows: list[dict] = []
    for path in paths:
        if path is None or not path.is_file():
            raise RuntimeError(f"dedup reference JSONL is missing: {path}")
        loaded = common.load_jsonl(path)
        if not loaded:
            raise RuntimeError(f"dedup reference JSONL is empty: {path}")
        rows.extend(loaded)
    return rows


def load_regression_rows(path: Path | None) -> list[dict]:
    if path is None or not path.is_file():
        raise RuntimeError(f"regression JSONL is missing: {path}")
    rows = common.load_jsonl(path)
    if not rows:
        raise RuntimeError(f"regression JSONL is empty: {path}")
    return rows


def load_completed(root: Path, plan: list[dict] | None = None) -> tuple[list[dict], list[dict], int, int, int]:
    """Rebuild state from exports; fail closed on incomplete calls or usage."""
    accepted: list[dict] = []
    reports: list[dict] = []
    seen_row_ids: set[str] = set()
    next_plan = 0
    total_tokens = 0
    max_call = 0
    calls_dir = root / "calls"
    if not calls_dir.exists():
        return accepted, reports, 1, next_plan, total_tokens
    for call_dir in sorted(calls_dir.glob("call-*")):
        match = re.fullmatch(r"call-(\d{4})", call_dir.name)
        if not match:
            raise RuntimeError(f"unrecognized call directory: {call_dir.name}")
        max_call = max(max_call, int(match.group(1)))
        report_path = call_dir / "report.json"
        if not report_path.is_file():
            raise RuntimeError(
                f"incomplete call {call_dir.name}: missing report.json; usage needs explicit disposition"
            )
        try:
            report = json.loads(report_path.read_text())
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"invalid report for {call_dir.name}: {exc}") from exc
        if not isinstance(report, dict) or report.get("status") not in ("completed", "rejected"):
            raise RuntimeError(f"incomplete call {call_dir.name}: invalid report status")
        export = read_call_export(call_dir)
        validate_report_export(report, export, call_dir.name)
        export_usage = export["usage"]
        reported_usage = report.get("usage")
        if reported_usage is None or reported_usage == {}:
            report["accounting_recovered_from_export"] = True
        else:
            try:
                normalized_reported = common.normalize_usage(reported_usage)
            except ValueError as exc:
                raise RuntimeError(f"invalid report usage for {call_dir.name}: {exc}") from exc
            mismatches = [
                key for key in ("input_tokens", "output_tokens", "total_tokens")
                if normalized_reported[key] != export_usage[key]
            ]
            if mismatches:
                raise RuntimeError(
                    f"report/export usage mismatch for {call_dir.name}: {','.join(mismatches)}"
                )
        report["usage"] = export_usage
        plan_start, plan_count, rows = validate_call_rows(
            report, call_dir, export_usage, plan, seen_row_ids
        )
        reports.append(report)
        next_plan = max(next_plan, plan_start + plan_count)
        total_tokens += export_usage["total_tokens"]
        accepted.extend(rows)
    return accepted, reports, max_call + 1, next_plan, total_tokens


def rebuild_accumulated(root: Path, rows: list[dict]) -> None:
    data = b"".join((json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n").encode() for row in rows)
    replace_bytes(root / "accepted.jsonl", data)


def screen_regression(rows: list[dict], index: common.ODIndex, label: str) -> dict:
    matched = 0
    insufficient = 0
    channels: collections.Counter = collections.Counter()
    for row in rows:
        matches, alpha = index.match(common.row_fields(row))
        matched += bool(matches)
        insufficient += alpha < common.INSUFFICIENT_ALPHA
        channels.update(matches)
    report = {
        "label": label,
        "rows": len(rows),
        "matched": matched,
        "insufficient": insufficient,
        "channels": dict(channels),
    }
    if matched or insufficient:
        raise RuntimeError(f"OD regression failed for {label}: {report}")
    return report


def make_prompt(plan: list[dict]) -> str:
    return (
        f"Generate exactly {len(plan)} rows in the order below. Return only the JSON array.\n"
        "The plan fields option_count and calibration are instructions, not output fields. Do not copy either key into any output row; express calibration only through soft_labels.\n"
        "ROW PLAN:\n" + json.dumps(plan, ensure_ascii=False, separators=(",", ":")) + "\n"
    )


def run_call(args, call_id: str, plan: list[dict]) -> tuple[list[dict], dict]:
    call_dir = args.out / "calls" / call_id
    work_dir = call_dir / "work"
    export_dir = call_dir / "export"
    work_dir.mkdir(parents=True, mode=0o700)
    export_dir.mkdir(mode=0o700)
    system_path = call_dir / "system-prompt.txt"
    prompt_path = call_dir / "prompt.txt"
    write_bytes(system_path, SYSTEM_PROMPT.encode())
    write_bytes(prompt_path, make_prompt(plan).encode())
    command = [
        str(args.vibe), "--prompt-file", str(prompt_path),
        "--system-prompt-file", str(system_path),
        "--workdir", str(work_dir), "--trust",
        "--max-turns", "1", "--output", "json",
        "--model", "mistral-5-0-flash", "--thinking", "off",
        "--max-tokens", str(args.per_call_max_tokens),
        "--time-limit", str(args.time_limit),
        "--enabled-tools", "re:^__no_tool__$", "--disabled-tools", "*",
        "--output-dir", str(export_dir),
    ]
    started = time.time()
    try:
        result = subprocess.run(command, capture_output=True, timeout=args.time_limit + 60)
        stdout, stderr, returncode = result.stdout, result.stderr, result.returncode
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or b""
        stderr = (exc.stderr or b"") + b"\nlocal subprocess timeout"
        returncode = 124
    write_bytes(call_dir / "stdout.json", stdout)
    write_bytes(call_dir / "stderr.txt", stderr)
    write_bytes(call_dir / "exitcode.txt", str(returncode).encode() + b"\n")
    report = {
        "call_id": call_id,
        "plan_start": plan[0]["row_id"],
        "plan_count": len(plan),
        "plan_start_index": int(plan[0]["row_id"].rsplit("-", 1)[1]) - 1,
        "returncode": returncode,
        "elapsed_sec": round(time.time() - started, 3),
        "status": "rejected",
        "rows_total": 0,
        "rows_accepted": 0,
        "rows_rejected": 0,
        "rejection_reasons": {},
        "od_channels": {},
        "od_insufficient": 0,
        "usage": {},
    }
    accepted: list[dict] = []
    reasons: collections.Counter = collections.Counter()
    od_channels: collections.Counter = collections.Counter()
    row_errors = []
    dedup_snapshot = (
        set(args.dedup_index.stems), set(args.dedup_index.option_sets),
        set(args.dedup_index.stem_shingles),
    )
    try:
        accounting = common.read_export_accounting(export_dir / "export.json")
        report["usage"] = accounting["usage"]
        report["export_exit_code"] = accounting["exit_code"]
        report["export_outcome"] = accounting["outcome"]
        report["export_steps"] = accounting["steps"]
    except ValueError as exc:
        report["accounting_error"] = f"{type(exc).__name__}: {exc}"[:500]
    try:
        if "accounting_error" in report:
            raise ValueError("token usage unavailable; failing closed")
        if returncode != 0:
            raise ValueError(f"vibe exit {returncode}")
        export_info = common.read_export(export_dir / "export.json")
        if export_info["usage"] != report["usage"]:
            raise ValueError("headless export usage changed during validation")
        report["model"] = export_info["model"]
        report["vibe_version"] = export_info["vibe_version"]
        rows = common.extract_answer(stdout)
        report["rows_total"] = len(rows)
        if len(rows) != len(plan):
            raise ValueError(f"answer row count {len(rows)} != plan {len(plan)}")
        for row, planned in zip(rows, plan):
            errors = common.validate_row(row, planned)
            if errors:
                reasons.update(errors)
                row_errors.append({"row_id": planned["row_id"], "schema_errors": errors})
                continue
            matches, alpha = args.od_index.match(common.row_fields(row))
            if matches or alpha < common.INSUFFICIENT_ALPHA:
                od_channels.update(matches)
                report["od_insufficient"] += int(alpha < common.INSUFFICIENT_ALPHA)
                reasons["od_overlap" if matches else "od_insufficient"] += 1
                continue
            duplicates = args.dedup_index.match(row)
            if duplicates:
                reasons.update("dedup_" + channel for channel in duplicates)
                continue
            final = common.finalize_row(
                row, planned, call_id=call_id, model=export_info["model"],
                total_tokens=export_info["usage"]["total_tokens"],
            )
            accepted.append(final)
            args.dedup_index.add(final)
        report["rows_accepted"] = len(accepted)
        report["rows_rejected"] = len(rows) - len(accepted)
        report["status"] = "completed"
    except Exception as exc:
        reasons[type(exc).__name__] += 1
        report["error"] = f"{type(exc).__name__}: {exc}"[:500]
        accepted = []
        (args.dedup_index.stems, args.dedup_index.option_sets,
         args.dedup_index.stem_shingles) = dedup_snapshot
    if "accounting_error" not in report:
        try:
            validate_report_export(report, {
                "exit_code": report["export_exit_code"],
                "outcome": report["export_outcome"],
                "steps": report["export_steps"],
            }, call_id)
        except RuntimeError as exc:
            report["accounting_error"] = str(exc)[:500]
            report["error"] = str(exc)[:500]
            report["status"] = "rejected"
            reasons["accounting_mismatch"] += 1
            accepted = []
            (args.dedup_index.stems, args.dedup_index.option_sets,
             args.dedup_index.stem_shingles) = dedup_snapshot
    report["rows_accepted"] = len(accepted)
    report["rows_rejected"] = report["rows_total"] - len(accepted)
    report["rejection_reasons"] = dict(reasons)
    report["od_channels"] = dict(od_channels)
    if row_errors:
        report["row_errors"] = row_errors[:20]
    if accepted:
        data = b"".join((json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n").encode() for row in accepted)
        write_bytes(call_dir / "accepted.jsonl", data)
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(call_dir / "report.json", report)
    secure_tree(call_dir)
    return accepted, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--od-jsonl", type=Path, default=DEFAULT_OD)
    parser.add_argument("--dedup-against", type=Path, action="append", default=[])
    parser.add_argument("--regression-jsonl", type=Path, default=DEFAULT_SCALA01)
    parser.add_argument("--target-rows", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-calls", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--usage-pause-pct", type=int, default=58)
    parser.add_argument("--hard-usage-pct", type=int, default=60)
    parser.add_argument("--max-total-tokens", type=int, default=900000)
    parser.add_argument("--per-call-max-tokens", type=int, default=24576,
                        help="output token limit requested from vibe; actual export usage is authoritative")
    parser.add_argument("--per-call-reserve-tokens", type=int, default=65536,
                        help="minimum input+output reserve; observed call maxima can increase it")
    parser.add_argument("--time-limit", type=int, default=300)
    parser.add_argument("--vibe", type=Path, default=Path("/home/carlid/.local/bin/vibe"))
    parser.add_argument("--rig-budget", type=Path, default=Path("/home/carlid/dev/m5-rig/rig-budget"))
    args = parser.parse_args(argv)
    os.umask(0o077)
    if not (1 <= args.batch_size <= 64 and 1 <= args.target_rows <= args.batch_size * args.max_calls):
        parser.error("require 1<=batch-size<=64 and 1<=target-rows<=batch-size*max-calls")
    try:
        validate_usage_caps(args.usage_pause_pct, args.hard_usage_pct)
        validate_token_caps(
            args.max_total_tokens, args.per_call_max_tokens, args.per_call_reserve_tokens
        )
    except ValueError as exc:
        parser.error(str(exc))
    args.out.mkdir(parents=True, mode=0o700, exist_ok=True)
    (args.out / "calls").mkdir(mode=0o700, exist_ok=True)
    plan = common.make_plan(args.batch_size * args.max_calls, args.seed)
    accepted, reports, next_call, next_plan, total_tokens = load_completed(args.out, plan)
    totals = usage_totals(reports)
    input_tokens = totals["input_tokens"]
    output_tokens = totals["output_tokens"]
    reserve_tokens = call_reserve(reports, args.per_call_max_tokens, args.per_call_reserve_tokens)
    dedup_paths = args.dedup_against or [DEFAULT_PRIOR, DEFAULT_SCALA01]
    dedup_rows = load_dedup_rows(dedup_paths)
    dedup_rows.extend(accepted)
    args.dedup_index = common.DedupIndex(dedup_rows)
    od_rows = common.load_jsonl(args.od_jsonl)
    args.od_index = common.ODIndex(od_rows)
    if not args.od_index.positive_control(od_rows):
        raise RuntimeError("OD index positive control did not trigger every channel")
    regression_rows = load_regression_rows(args.regression_jsonl)
    regressions = [screen_regression(regression_rows, args.od_index, "scale01")]
    initial_usage = usage_pct(args.rig_budget)
    progress = {
        "status": "running", "accepted_rows": len(accepted), "completed_calls": len(reports),
        "next_call": next_call, "next_plan_index": next_plan,
        "input_tokens": input_tokens, "output_tokens": output_tokens, "total_tokens": total_tokens,
        "max_total_tokens": args.max_total_tokens,
        "configured_per_call_reserve_tokens": args.per_call_reserve_tokens,
        "per_call_reserve_tokens": reserve_tokens,
        "cap_overshoot_tokens": max(0, total_tokens - args.max_total_tokens),
        "accounting_complete": True,
        "recovered_usage_calls": [
            report.get("call_id", "unknown") for report in reports
            if report.get("accounting_recovered_from_export")
        ],
        "initial_usage_pct": initial_usage, "od_index": args.od_index.aggregate(),
        "regressions": regressions, "updated_utc": common.utc_now(),
    }
    complete = len(accepted) >= args.target_rows
    # A complete resume needs no next-call reserve, but actual usage must fit the cap.
    cap_pause = token_cap_pause(
        total_tokens, args.max_total_tokens, 0 if complete else reserve_tokens
    )
    if cap_pause is not None:
        progress.update(
            status="paused_token_cap", cap_overshoot_tokens=cap_pause["cap_overshoot_tokens"],
            per_call_reserve_tokens=reserve_tokens, updated_utc=common.utc_now(),
        )
        write_json(args.out / "progress.json", progress)
        secure_tree(args.out)
        print(json.dumps({**cap_pause, "accepted": len(accepted)}), flush=True)
        return 4
    if complete:
        progress.update(status="complete", updated_utc=common.utc_now())
        write_json(args.out / "progress.json", progress)
        secure_tree(args.out)
        print(json.dumps({"status": "complete", "rows": len(accepted),
                          "calls": len(reports), "total_tokens": total_tokens}), flush=True)
        return 0
    write_json(args.out / "progress.json", progress)
    secure_tree(args.out)
    print(json.dumps({"status": "ready", "accepted": len(accepted), "next_call": next_call,
                      "next_plan_index": next_plan, "usage_pct": initial_usage,
                      "od_regressions": regressions}), flush=True)
    while len(accepted) < args.target_rows and next_call <= args.max_calls and next_plan < len(plan):
        current_usage = usage_pct(args.rig_budget)
        if current_usage >= args.usage_pause_pct:
            progress.update(status="paused_usage", usage_pct=current_usage, updated_utc=common.utc_now())
            write_json(args.out / "progress.json", progress)
            print(json.dumps({"status": "paused_usage", "usage_pct": current_usage,
                              "accepted": len(accepted)}), flush=True)
            return 3
        cap_pause = token_cap_pause(
            total_tokens, args.max_total_tokens, reserve_tokens
        )
        if cap_pause is not None:
            progress.update(
                status="paused_token_cap", input_tokens=input_tokens, output_tokens=output_tokens,
                total_tokens=total_tokens, cap_overshoot_tokens=cap_pause["cap_overshoot_tokens"],
                per_call_reserve_tokens=reserve_tokens, updated_utc=common.utc_now(),
            )
            write_json(args.out / "progress.json", progress)
            print(json.dumps({**cap_pause, "accepted": len(accepted)}), flush=True)
            return 4
        call_id = f"call-{next_call:04d}"
        call_plan = plan[next_plan:next_plan + args.batch_size]
        new_rows, report = run_call(args, call_id, call_plan)
        reports.append(report)
        next_plan += len(call_plan)
        next_call += 1
        try:
            if report.get("accounting_error"):
                raise ValueError(str(report["accounting_error"]))
            call_usage = common.normalize_usage(report.get("usage"))
        except ValueError as exc:
            progress.update(
                status="paused_accounting", accepted_rows=len(accepted), completed_calls=len(reports),
                next_call=next_call, next_plan_index=next_plan,
                input_tokens=input_tokens, output_tokens=output_tokens,
                total_tokens=None, known_total_tokens=total_tokens,
                accounting_complete=False, accounting_error=str(exc)[:500],
                cap_overshoot_tokens=None, last_call=report, updated_utc=common.utc_now(),
            )
            write_json(args.out / "progress.json", progress)
            secure_tree(args.out)
            print(json.dumps({"status": "paused_accounting", "accepted": len(accepted),
                              "call_id": call_id, "error": str(exc)[:500]}), flush=True)
            return 6
        accepted.extend(new_rows)
        input_tokens += call_usage["input_tokens"]
        output_tokens += call_usage["output_tokens"]
        total_tokens += call_usage["total_tokens"]
        reserve_tokens = call_reserve(reports, args.per_call_max_tokens, args.per_call_reserve_tokens)
        output_overage_tokens = max(0, call_usage["output_tokens"] - args.per_call_max_tokens)
        rebuild_accumulated(args.out, accepted)
        current_usage = usage_pct(args.rig_budget)
        cap_pause = token_cap_pause(
            total_tokens, args.max_total_tokens, reserve_tokens
        )
        progress.update(
            status="paused_token_cap" if cap_pause else "running",
            accepted_rows=len(accepted), completed_calls=len(reports),
            next_call=next_call, next_plan_index=next_plan,
            input_tokens=input_tokens, output_tokens=output_tokens, total_tokens=total_tokens,
            accounting_complete=True,
            cap_overshoot_tokens=max(0, total_tokens - args.max_total_tokens),
            per_call_reserve_tokens=reserve_tokens,
            last_call_output_overage_tokens=output_overage_tokens,
            usage_pct=current_usage, last_call=report, updated_utc=common.utc_now(),
        )
        write_json(args.out / "progress.json", progress)
        secure_tree(args.out)
        print(json.dumps({"status": "call", "call_id": call_id, "accepted": len(accepted),
                          "call_accepted": len(new_rows), "call_rejected": report["rows_rejected"],
                          "input_tokens": input_tokens, "output_tokens": output_tokens,
                          "total_tokens": total_tokens, "usage_pct": current_usage}), flush=True)
        if cap_pause is not None:
            print(json.dumps({**cap_pause, "accepted": len(accepted)}), flush=True)
            return 4
        if current_usage >= args.hard_usage_pct:
            progress.update(status="paused_hard_cap", updated_utc=common.utc_now())
            write_json(args.out / "progress.json", progress)
            return 5
        if current_usage >= args.usage_pause_pct:
            progress.update(status="paused_usage", updated_utc=common.utc_now())
            write_json(args.out / "progress.json", progress)
            return 3
    complete = len(accepted) >= args.target_rows
    progress.update(status="complete" if complete else "exhausted", accepted_rows=len(accepted),
                    completed_calls=len(reports), next_call=next_call, next_plan_index=next_plan,
                    input_tokens=input_tokens, output_tokens=output_tokens, total_tokens=total_tokens,
                    accounting_complete=True,
                    cap_overshoot_tokens=max(0, total_tokens - args.max_total_tokens),
                    per_call_reserve_tokens=reserve_tokens, updated_utc=common.utc_now())
    write_json(args.out / "progress.json", progress)
    secure_tree(args.out)
    print(json.dumps({"status": progress["status"], "accepted": len(accepted),
                      "calls": len(reports), "total_tokens": total_tokens}), flush=True)
    return 0 if complete else 2


if __name__ == "__main__":
    raise SystemExit(main())
