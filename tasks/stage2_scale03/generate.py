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

Each array element must have exactly these fields: row_id, domain, reasoning_type, structure, question_stem, options, soft_labels, difficulty. Follow the supplied row plan exactly, including row order, row_id, category assignments, option count, and calibration target.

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


def validate_usage_caps(pause_pct: int, hard_pct: int) -> None:
    if not 0 < pause_pct < hard_pct <= 60:
        raise ValueError("require 0 < usage-pause-pct < hard-usage-pct <= 60")


def load_regression_rows(path: Path | None) -> list[dict]:
    if path is None or not path.is_file():
        raise RuntimeError(f"regression JSONL is missing: {path}")
    rows = common.load_jsonl(path)
    if not rows:
        raise RuntimeError(f"regression JSONL is empty: {path}")
    return rows


def load_completed(root: Path) -> tuple[list[dict], list[dict], int, int, int]:
    """Rebuild resumable state from completed per-call reports and rows."""
    accepted: list[dict] = []
    reports: list[dict] = []
    next_plan = 0
    total_tokens = 0
    max_call = 0
    calls_dir = root / "calls"
    if not calls_dir.exists():
        return accepted, reports, 1, next_plan, total_tokens
    for call_dir in sorted(calls_dir.glob("call-*")):
        match = re.fullmatch(r"call-(\d{4})", call_dir.name)
        if not match:
            continue
        max_call = max(max_call, int(match.group(1)))
        report_path = call_dir / "report.json"
        rows_path = call_dir / "accepted.jsonl"
        if not report_path.exists():
            continue
        report = json.loads(report_path.read_text())
        if report.get("status") not in ("completed", "rejected"):
            continue
        reports.append(report)
        next_plan = max(next_plan, int(report["plan_start_index"] + report["plan_count"]))
        total_tokens += int(report.get("usage", {}).get("total_tokens", 0))
        if rows_path.exists():
            accepted.extend(common.load_jsonl(rows_path))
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
        "The plan fields option_count and calibration are instructions, not output fields.\n"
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
        if returncode != 0:
            raise ValueError(f"vibe exit {returncode}")
        export_info = common.read_export(export_dir / "export.json")
        report["usage"] = export_info["usage"]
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
    parser.add_argument("--per-call-max-tokens", type=int, default=24576)
    parser.add_argument("--time-limit", type=int, default=300)
    parser.add_argument("--vibe", type=Path, default=Path("/home/carlid/.local/bin/vibe"))
    parser.add_argument("--rig-budget", type=Path, default=Path("/home/carlid/dev/m5-rig/rig-budget"))
    args = parser.parse_args(argv)
    os.umask(0o077)
    if not (1 <= args.batch_size <= 64 and 1 <= args.target_rows <= args.batch_size * args.max_calls):
        parser.error("require 1<=batch-size<=64 and 1<=target-rows<=batch-size*max-calls")
    try:
        validate_usage_caps(args.usage_pause_pct, args.hard_usage_pct)
    except ValueError as exc:
        parser.error(str(exc))
    args.out.mkdir(parents=True, mode=0o700, exist_ok=True)
    (args.out / "calls").mkdir(mode=0o700, exist_ok=True)
    accepted, reports, next_call, next_plan, total_tokens = load_completed(args.out)
    if len(accepted) >= args.target_rows:
        print(json.dumps({"status": "complete", "rows": len(accepted), "calls": len(reports)}))
        return 0
    for call_dir in sorted((args.out / "calls").glob("call-*")):
        report_path = call_dir / "report.json"
        valid = False
        if report_path.exists():
            try:
                valid = json.loads(report_path.read_text()).get("status") in ("completed", "rejected")
            except (ValueError, OSError):
                valid = False
        if not valid:
            archive_root = args.out / "interrupted"
            archive_root.mkdir(mode=0o700, exist_ok=True)
            archive = archive_root / f"{call_dir.name}-{time.time_ns()}"
            os.rename(call_dir, archive)
    dedup_rows = []
    dedup_paths = args.dedup_against or [DEFAULT_PRIOR, DEFAULT_SCALA01]
    for path in dedup_paths:
        if path.exists():
            dedup_rows.extend(common.load_jsonl(path))
    dedup_rows.extend(accepted)
    args.dedup_index = common.DedupIndex(dedup_rows)
    od_rows = common.load_jsonl(args.od_jsonl)
    args.od_index = common.ODIndex(od_rows)
    if not args.od_index.positive_control(od_rows):
        raise RuntimeError("OD index positive control did not trigger every channel")
    regression_rows = load_regression_rows(args.regression_jsonl)
    regressions = [screen_regression(regression_rows, args.od_index, "scale01")]
    plan = common.make_plan(args.batch_size * args.max_calls, args.seed)
    initial_usage = usage_pct(args.rig_budget)
    progress = {
        "status": "running", "accepted_rows": len(accepted), "completed_calls": len(reports),
        "next_call": next_call, "next_plan_index": next_plan, "total_tokens": total_tokens,
        "initial_usage_pct": initial_usage, "od_index": args.od_index.aggregate(),
        "regressions": regressions, "updated_utc": common.utc_now(),
    }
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
        if total_tokens + args.per_call_max_tokens > args.max_total_tokens:
            progress.update(status="paused_token_cap", total_tokens=total_tokens, updated_utc=common.utc_now())
            write_json(args.out / "progress.json", progress)
            print(json.dumps({"status": "paused_token_cap", "accepted": len(accepted)}), flush=True)
            return 4
        call_id = f"call-{next_call:04d}"
        call_plan = plan[next_plan:next_plan + args.batch_size]
        new_rows, report = run_call(args, call_id, call_plan)
        accepted.extend(new_rows)
        reports.append(report)
        next_plan += len(call_plan)
        next_call += 1
        total_tokens += int(report.get("usage", {}).get("total_tokens", 0))
        rebuild_accumulated(args.out, accepted)
        current_usage = usage_pct(args.rig_budget)
        progress.update(
            status="running", accepted_rows=len(accepted), completed_calls=len(reports),
            next_call=next_call, next_plan_index=next_plan, total_tokens=total_tokens,
            usage_pct=current_usage, last_call=report, updated_utc=common.utc_now(),
        )
        write_json(args.out / "progress.json", progress)
        secure_tree(args.out)
        print(json.dumps({"status": "call", "call_id": call_id, "accepted": len(accepted),
                          "call_accepted": len(new_rows), "call_rejected": report["rows_rejected"],
                          "total_tokens": total_tokens, "usage_pct": current_usage}), flush=True)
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
                    total_tokens=total_tokens, updated_utc=common.utc_now())
    write_json(args.out / "progress.json", progress)
    secure_tree(args.out)
    print(json.dumps({"status": progress["status"], "accepted": len(accepted),
                      "calls": len(reports), "total_tokens": total_tokens}), flush=True)
    return 0 if complete else 2


if __name__ == "__main__":
    raise SystemExit(main())
