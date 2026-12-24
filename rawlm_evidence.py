"""Local evidence hashing and frozen-plan helpers for the B-best run."""

import hashlib
import json
import os
from pathlib import Path
import subprocess

FROZEN_BEGIN = b"<!-- FROZEN-PLAN-BEGIN -->"
FROZEN_END = b"<!-- FROZEN-PLAN-END -->"


def sha_bytes(payload):
    return hashlib.sha256(payload).hexdigest()


def sha_file(path):
    digest = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            size += len(block)
            digest.update(block)
    return size, digest.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_exclusive(path, payload):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(payload)
    os.chmod(path, 0o600)


def frozen_plan_bytes(path):
    """Return exactly one marked frozen section, including its marker lines."""
    payload = Path(path).read_bytes()
    lines = payload.splitlines(keepends=True)
    begins = [index for index, line in enumerate(lines) if line.rstrip(b"\r\n") == FROZEN_BEGIN]
    ends = [index for index, line in enumerate(lines) if line.rstrip(b"\r\n") == FROZEN_END]
    if len(begins) != 1 or len(ends) != 1 or begins[0] >= ends[0]:
        raise RuntimeError("plan.md must contain one ordered frozen-plan marker pair")
    return b"".join(lines[begins[0]:ends[0] + 1])


def git_output(worktree, *args):
    result = subprocess.run(
        ["git", "-C", str(worktree), *args],
        check=True, capture_output=True, text=True)
    return result.stdout.strip()


def verify_clean_head(worktree, expected_head):
    head = git_output(worktree, "rev-parse", "HEAD")
    dirty = git_output(worktree, "status", "--porcelain")
    if head != expected_head or dirty:
        raise RuntimeError(f"clean exact HEAD gate failed: head={head} dirty={dirty!r}")
    return head
