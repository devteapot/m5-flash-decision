#!/usr/bin/env python3
"""
od-p2-eval final 8/8 ckpt-inclusive preflight script.

Usage:
    python3 od-p2-eval-final-preflight.py [--worktree PATH] [--checkpoint PATH]

Default worktree: current directory (should be a detached HEAD at 5945f3bc).
Default checkpoint: <worktree>/checkpoint.bin

Verifies (read-only, fail-closed):
  1. Worktree HEAD == 5945f3bc15276c34b18389802b0f0ee0958a6c0c (detached, clean)
  2. All 8 eval inputs by SHA-256:
       - data/meta.json
       - data/odreal_k.bin
       - data/odreal_len.bin
       - data/odreal_outcome.bin
       - data/odreal_target.bin
       - data/odreal_tokens.bin
       - data/vocab.json
       - checkpoint.bin  (expected SHA 644e83ab...d2dac, P2 a88b2ea2)
  3. score.py SHA-256 == 478d14ae...4377 (unmodified)
  4. File modes: data dir 0700, data files 0600, checkpoint 0600, score.py 0600
  5. .gitignore covers data/, checkpoint.bin, evals/phase0/.cache/

Outputs JSON to stdout. Exit 0 = PASS, exit 1 = FAIL.

NO copy. NO submit. NO GPU. Read-only verification only.
"""

import argparse
import hashlib
import json
import os
import stat
import subprocess
import sys

# --- Pinned constants (from reviewed ca6074d3/bfd3fc6a config + P2 a88b2ea2 training) ---

EXPECTED_CODE_SHA = "5945f3bc15276c34b18389802b0f0ee0958a6c0c"
EXPECTED_CHECKPOINT_SHA = "644e83abc07c7fced3f693a6954dd5abfdbad525a2a826b7896570a0d99d2dac"
EXPECTED_CHECKPOINT_SIZE = 12071516
EXPECTED_SCORE_PY_SHA = "478d14ae7a779c72e0dcd6c3225a3462e24faa8d7e8092afb0d6422ff84e4377"
SCORE_PY_REL_PATH = "evals/phase0/.cache/ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe/score.py"

# 8 eval inputs: 7 data files + 1 checkpoint
EXPECTED_INPUTS = {
    "data/meta.json": "5d7972c81c9926fbf3783a3dd1a2eeb7e6f7ae143942fc0734bc1e604b4c23d7",
    "data/odreal_k.bin": "627ad60a410f673e7a5a4f5394f7111a9883c5981d2dc4b395c7c836f9cad052",
    "data/odreal_len.bin": "ba5dabab70a71c7d551fbec21381a58d94b794f3c301a281a0540b235ba9cfd8",
    "data/odreal_outcome.bin": "be7162f0c013e8a6362079f111a555a45372b3ee4c8ef9f26f2aa5bb7470b87a",
    "data/odreal_target.bin": "149676e6c8f379139da8715f65f8efb7960ce48a0053fe982a4ca9d28dc6b7a6",
    "data/odreal_tokens.bin": "924402e2b08489beeed65db161776c0e162ac20cf104116051d4e8a89076e91e",
    "data/vocab.json": "7622e1e37e30d1866d3b4536a9e6c6d796791856522789dac5a9407e5799bdac",
    "checkpoint.bin": EXPECTED_CHECKPOINT_SHA,
}

EXPECTED_MODES = {
    "data": 0o700,
    "data/meta.json": 0o600,
    "data/odreal_k.bin": 0o600,
    "data/odreal_len.bin": 0o600,
    "data/odreal_outcome.bin": 0o600,
    "data/odreal_target.bin": 0o600,
    "data/odreal_tokens.bin": 0o600,
    "data/vocab.json": 0o600,
    "checkpoint.bin": 0o600,
    SCORE_PY_REL_PATH: 0o600,
}

REQUIRED_GITIGNORE_ENTRIES = ["data/", "checkpoint.bin", "evals/phase0/.cache/"]


def sha256_file(path):
    """Compute SHA-256 of a file. Returns None if file doesn't exist."""
    if not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_mode(path):
    """Get file/directory mode as octal int. Returns None if path doesn't exist."""
    if not os.path.exists(path):
        return None
    return stat.S_IMODE(os.stat(path).st_mode)


def git_head(worktree):
    """Get git HEAD SHA."""
    try:
        r = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=worktree, capture_output=True, text=True, timeout=10,
        )
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def git_status_porcelain(worktree):
    """Get git status --porcelain output (tracked files only)."""
    try:
        r = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=worktree, capture_output=True, text=True, timeout=10,
        )
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def git_detached(worktree):
    """Check if HEAD is detached."""
    try:
        r = subprocess.run(
            ["git", "symbolic-ref", "-q", "HEAD"],
            cwd=worktree, capture_output=True, text=True, timeout=10,
        )
        return r.returncode != 0  # symbolic-ref fails when detached
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(description="od-p2-eval final 8/8 preflight")
    parser.add_argument("--worktree", default=".", help="Path to eval worktree")
    parser.add_argument("--checkpoint", default=None, help="Path to checkpoint.bin (default: <worktree>/checkpoint.bin)")
    args = parser.parse_args()

    worktree = os.path.abspath(args.worktree)
    checkpoint_path = args.checkpoint or os.path.join(worktree, "checkpoint.bin")

    checks = []
    all_pass = True

    def check(name, passed, detail=""):
        nonlocal all_pass
        checks.append({"name": name, "pass": bool(passed), "detail": str(detail)})
        if not passed:
            all_pass = False

    # --- 1. Code identity ---
    head = git_head(worktree)
    check("head_equals_5945f3bc", head == EXPECTED_CODE_SHA, f"expected={EXPECTED_CODE_SHA} actual={head}")

    detached = git_detached(worktree)
    check("head_detached", detached is True, f"detached={detached}")

    status = git_status_porcelain(worktree)
    check("tracked_clean", status == "", f"porcelain={status!r}")

    # --- 2. All 8 eval inputs by SHA ---
    for rel_path, expected_sha in EXPECTED_INPUTS.items():
        if rel_path == "checkpoint.bin":
            full_path = checkpoint_path
        else:
            full_path = os.path.join(worktree, rel_path)
        actual_sha = sha256_file(full_path)
        check(
            f"input_sha:{rel_path}",
            actual_sha == expected_sha,
            f"expected={expected_sha} actual={actual_sha} path={full_path}",
        )

    # --- 3. Checkpoint size ---
    ckpt_size = os.path.getsize(checkpoint_path) if os.path.isfile(checkpoint_path) else None
    check(
        "checkpoint_size",
        ckpt_size == EXPECTED_CHECKPOINT_SIZE,
        f"expected={EXPECTED_CHECKPOINT_SIZE} actual={ckpt_size}",
    )

    # --- 4. score.py ---
    score_path = os.path.join(worktree, SCORE_PY_REL_PATH)
    score_sha = sha256_file(score_path)
    check(
        "score_py_sha",
        score_sha == EXPECTED_SCORE_PY_SHA,
        f"expected={EXPECTED_SCORE_PY_SHA} actual={score_sha}",
    )

    # --- 5. File modes ---
    for rel_path, expected_mode in EXPECTED_MODES.items():
        if rel_path == "checkpoint.bin":
            full_path = checkpoint_path
        else:
            full_path = os.path.join(worktree, rel_path)
        actual_mode = get_mode(full_path)
        check(
            f"mode:{rel_path}",
            actual_mode == expected_mode,
            f"expected={oct(expected_mode)} actual={oct(actual_mode) if actual_mode is not None else None}",
        )

    # --- 6. .gitignore coverage ---
    gitignore_path = os.path.join(worktree, ".gitignore")
    gitignore_content = ""
    if os.path.isfile(gitignore_path):
        with open(gitignore_path) as f:
            gitignore_content = f.read()
    for entry in REQUIRED_GITIGNORE_ENTRIES:
        check(
            f"gitignore:{entry}",
            entry in gitignore_content,
            f"entry={entry!r} found={entry in gitignore_content}",
        )

    # --- Result ---
    passed = sum(1 for c in checks if c["pass"])
    total = len(checks)
    result = {
        "schema": "od-p2-eval-final-preflight-v1",
        "package": "od-p2-eval",
        "worktree": worktree,
        "checkpoint_path": checkpoint_path,
        "expected_code_sha": EXPECTED_CODE_SHA,
        "expected_checkpoint_sha": EXPECTED_CHECKPOINT_SHA,
        "inputs_checked": len(EXPECTED_INPUTS),
        "checks": checks,
        "summary": {
            "total": total,
            "passed": passed,
            "failed": total - passed,
            "verdict": "PASS" if all_pass else "FAIL",
        },
        "policy": "read-only; no copy; no submit; no GPU; aggregate-only",
    }

    print(json.dumps(result, indent=2))
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
