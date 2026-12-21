#!/usr/bin/env python3
"""Run the Phase 0 fixture suite and record aggregate test evidence."""
from __future__ import annotations

import hashlib
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

PHASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(PHASE_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE_DIR))

import phase0  # noqa: E402


def _match(pattern: str, text: str, default: int | None = None) -> int | None:
    match = re.search(pattern, text, re.MULTILINE)
    return int(match.group(1)) if match else default


def main() -> int:
    command = [
        sys.executable,
        "-m",
        "unittest",
        "discover",
        "-s",
        "evals/phase0",
        "-p",
        "test_*.py",
        "-v",
    ]
    started = phase0.utc_now()
    completed = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    finished = phase0.utc_now()
    output = completed.stdout + completed.stderr
    phase0.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (phase0.CACHE_DIR / "test-output.txt").write_text(output, encoding="utf-8")
    tests_run = _match(r"^Ran (\d+) tests?", output)
    failures = _match(r"\bfailures=(\d+)", output, 0)
    errors = _match(r"\berrors=(\d+)", output, 0)
    skipped = _match(r"\bskipped=(\d+)", output, 0)
    ok = completed.returncode == 0 and tests_run is not None and failures == 0 and errors == 0
    result = {
        "ok": ok,
        "started_at": started,
        "finished_at": finished,
        "command": command,
        "shell_command": shlex.join(command),
        "cwd": str(REPO_ROOT),
        "returncode": completed.returncode,
        "tests_run": tests_run,
        "failures": failures,
        "errors": errors,
        "skipped": skipped,
        "test_file": "evals/phase0/test_phase0.py",
        "fixture_files": ["evals/phase0/fixtures/tiny.jsonl", "evals/phase0/fixtures/vocab.json"],
        "output_sha256": hashlib.sha256(output.encode("utf-8")).hexdigest(),
        "output_path": phase0.relative_path(phase0.CACHE_DIR / "test-output.txt"),
        "raw_dataset_rows_in_output": False,
    }
    phase0.write_json(phase0.CACHE_DIR / "test-results.json", result)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
