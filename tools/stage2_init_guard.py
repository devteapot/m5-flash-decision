#!/usr/bin/env python3
"""stage2_init_guard — fail-closed --init-from enforcement for the real
submit path (seat pod-stage2-prep; lead ruling
private/pod-stage2-prep-evidence/lead-entry-denied-20261228.md SHA256
97570e15353bb7ff2fd0902659fbd515e6a2cad41584c01f93b4bf89788ee8c5, blocker D1).

The independent review proved the real pool/runner/remote path accepted a
quarantined --init-from file because no exact-SHA allowlist existed anywhere
in src/ or the runners. This module is the single enforcement point wired
into: pool/pool.py submit, colab_run.py, modal_run.py, and
tools/nl1_fullcorpus_stage_run.py. Default runs (no --init-from) are
byte-identical unchanged.

Policy (fail closed), in enforcement order:
  - No --init-from in the submit argv  -> allowed (default path unchanged).
  - --init-from present                -> ALL of the following required:
      1. an --init-from-sha256 <64-hex> flag in the same argv;
      2. a allowlist file <worktree>/stage2-init-allowlist.json that parses
         and whose schema matches;
      3. the file exists, is a regular non-symlink file, mode 0600;
      4. the file's content SHA256 is NOT in the allowlist's denied_sha256
         (quarantined/forensic artifacts — always rejected, independent of
         any GO; backstopped at the decode choke point in src/option_roles.h);
      5. an allowlist entry whose "path" equals the --init-from path
         (absolute, exact string) — path AND sha are both pinned — and the
         file's content SHA256 equals the entry's sha256 AND the flag;
      6. the allowlist's "entry_go" is true (defaults to false when the field
         is absent). Per lead direction 2026-12-28 the shipped allowlist keeps
         ZERO entries (empty allowlist / deny-all stays), so every --init-from
         submit is rejected at the pin-match step ("not in allowlist"); the
         entry_go machinery exists so a future lead-GO commit can add pinned
         entries and flip the gate. Denylisted files (point 4) are rejected
         earlier, independent of any GO.
    Any failure rejects the submit before anything is queued/uploaded.

Remote side (authenticated delivery + remote verification before any step):
  rewrite_init_args_for_remote() rewrites --init-from to the shipped
  tarball name (init.bin) and ensures --init-from-sha256 is present; the
  colab/modal runner templates verify the delivered file's SHA256 against
  the expected value BEFORE invoking the training command and print
  INIT_FROM_REMOTE_* markers; src/train.cpp additionally verifies
  --init-from-sha256 inside load_init_from before any training step.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import stat
import subprocess

ALLOWLIST_REL = "stage2-init-allowlist.json"
ALLOWLIST_SCHEMA = "stage2-init-allowlist-v1"
REMOTE_INIT_NAME = "init.bin"

# Code-bound denylist (bind-in-code pattern, same philosophy as the D2
# STRIPPED_INIT pins): known quarantined/forensic checkpoint SHA256s are
# rejected here regardless of the allowlist file's content, so a forged
# allowlist cannot authorize known-bad bytes at the submit path. Mirrors
# src/option_roles.h denylisted_checkpoint_sha256 (decode choke point, T6).
DENIED_SHA256 = frozenset({
    # quarantined nl1-seed101 (held job 69759c0b; same header identity as the
    # verified nl1 source, 28,490,914 decision-body bytes differ)
    "78122bcd617bb5588df35744966caa1e5b837082ae08a45f5b57a2ec1eda299a",
    # reviewer-stage2 forensic artifacts (evidence only, never candidates)
    "5f4cfd969f29d82cba73d4bde56d58f9028f41c07689d911b2193d6619458c68",
    "cb35b233da761ff8ddd88d6e7150e9e902e1411ae0347ae4cc17b551a53ea765",
})


class InitGuardError(ValueError):
    """An --init-from submit violated the fail-closed guard."""


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _iter_arg_tokens(argv_string: str):
    """Yield tokens, descending into quoted --train-args values."""
    try:
        tokens = shlex.split(argv_string)
    except ValueError as e:
        raise InitGuardError(f"unparseable argv: {e}")
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        yield tok
        if tok in ("--train-args", "--extra") and i + 1 < len(tokens):
            # The value is itself an argv string; descend into it.
            try:
                inner = shlex.split(tokens[i + 1])
            except ValueError as e:
                raise InitGuardError(f"unparseable nested argv: {e}")
            for t in inner:
                yield t
            i += 2
            continue
        i += 1


def extract_init_from(argv_string: str) -> dict | None:
    """Return {'path':…, 'sha_flag':…|None} if --init-from is present."""
    tokens = list(_iter_arg_tokens(argv_string))
    path = None
    sha_flag = None
    for i, tok in enumerate(tokens):
        if tok == "--init-from" and i + 1 < len(tokens):
            if path is not None:
                raise InitGuardError("duplicate --init-from flags")
            path = tokens[i + 1]
        elif tok == "--init-from-sha256" and i + 1 < len(tokens):
            if sha_flag is not None:
                raise InitGuardError("duplicate --init-from-sha256 flags")
            sha_flag = tokens[i + 1]
        elif tok.startswith("--init-from="):
            if path is not None:
                raise InitGuardError("duplicate --init-from flags")
            path = tok.split("=", 1)[1]
        elif tok.startswith("--init-from-sha256="):
            if sha_flag is not None:
                raise InitGuardError("duplicate --init-from-sha256 flags")
            sha_flag = tok.split("=", 1)[1]
    if path is None:
        return None
    return {"path": path, "sha_flag": sha_flag}


def load_allowlist(worktree_root: str) -> dict:
    path = os.path.join(worktree_root, ALLOWLIST_REL)
    if not os.path.isfile(path):
        raise InitGuardError(
            f"no init allowlist at {path}; --init-from submits are rejected "
            f"until a lead-GO commit adds one")
    try:
        with open(path) as f:
            doc = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise InitGuardError(f"allowlist unreadable: {e}")
    if doc.get("schema") != ALLOWLIST_SCHEMA:
        raise InitGuardError(f"allowlist schema != {ALLOWLIST_SCHEMA}")
    entry_go = doc.get("entry_go", False)
    if not isinstance(entry_go, bool):
        raise InitGuardError("allowlist entry_go must be a boolean")
    entries = doc.get("entries")
    if not isinstance(entries, list):
        raise InitGuardError("allowlist entries must be a list")
    for e in entries:
        if not isinstance(e, dict) or not isinstance(e.get("path"), str) \
                or not isinstance(e.get("sha256"), str):
            raise InitGuardError("allowlist entry missing path/sha256")
        if len(e["sha256"]) != 64 or any(c not in "0123456789abcdef"
                                         for c in e["sha256"]):
            raise InitGuardError("allowlist entry sha256 not 64-lowercase-hex")
    denied = doc.get("denied_sha256", [])
    if not isinstance(denied, list) or any(
            not isinstance(d, str) or len(d) != 64
            or any(c not in "0123456789abcdef" for c in d) for d in denied):
        raise InitGuardError("allowlist denied_sha256 must be 64-lowercase-hex list")
    return doc


def _require_allowlist_clean(worktree_root: str) -> None:
    """R1 fix (reviewer-stage2 residual): the allowlist is read from the
    SUBMITTING worktree, so require it to be unmodified vs HEAD — tampering is
    blocked, not merely visible in `git status`. Non-git roots (isolated test
    fixtures) skip the check; real submit worktrees are git worktrees. An
    untracked allowlist also fails (porcelain '??') — fail closed."""
    try:
        r = subprocess.run(
            ["git", "-C", worktree_root, "rev-parse", "--is-inside-work-tree"],
            capture_output=True, text=True, timeout=15)
    except Exception as e:
        raise InitGuardError(f"allowlist clean-tree check unavailable: {e}")
    if r.returncode != 0 or r.stdout.strip() != "true":
        return  # not a git worktree (isolated fixture) — nothing to check
    r2 = subprocess.run(
        ["git", "-C", worktree_root, "status", "--porcelain", "--", ALLOWLIST_REL],
        capture_output=True, text=True, timeout=15)
    if r2.returncode != 0:
        raise InitGuardError("allowlist clean-tree check failed (git status error)")
    if r2.stdout.strip():
        raise InitGuardError(
            f"allowlist file {ALLOWLIST_REL} modified vs HEAD "
            f"({r2.stdout.strip()}); tamper-visible changes are rejected — "
            f"land changes via a reviewed lead-GO commit first")


def check_init_submit(worktree_root: str, argv_string: str) -> dict | None:
    """Enforce the init allowlist for one submit argv.

    Returns the matched allowlist entry when an --init-from is present and
    fully verified (pin match AND entry_go true); returns None when no
    --init-from is present (default path unchanged); raises InitGuardError
    on any violation (fail closed). Enforcement order: flag -> allowlist
    parse -> file checks -> denylist -> pin match -> entry_go gate, so the
    rejection reason distinguishes denylisted / unpinned / pin-verified-but-
    GO-withheld (no false positives on verified pins).
    """
    info = extract_init_from(argv_string)
    if info is None:
        return None
    path = os.path.abspath(info["path"])
    sha_flag = info["sha_flag"]
    if not sha_flag:
        raise InitGuardError(
            "--init-from requires --init-from-sha256 <64-hex> in the same argv")
    if len(sha_flag) != 64 or any(c not in "0123456789abcdef" for c in sha_flag.lower()):
        raise InitGuardError("--init-from-sha256 must be 64 hex chars")
    sha_flag = sha_flag.lower()
    doc = load_allowlist(worktree_root)
    _require_allowlist_clean(worktree_root)  # R1: tamper-blocked, not just visible
    if not os.path.isfile(path) or os.path.islink(path):
        raise InitGuardError(f"init file missing or not a regular file: {path}")
    mode = stat.S_IMODE(os.lstat(path).st_mode)
    if mode != 0o600:
        raise InitGuardError(f"init file mode {oct(mode)} != 0600: {path}")
    actual = sha256_file(path)
    denied = doc.get("denied_sha256", [])
    if actual in DENIED_SHA256 or actual in denied:
        raise InitGuardError(
            f"init file SHA256 {actual} is denylisted (quarantined/forensic "
            f"artifact); never a candidate, independent of any entry GO")
    entry = next((e for e in doc["entries"]
                  if os.path.abspath(e["path"]) == path), None)
    if entry is None:
        raise InitGuardError(
            f"init path not in allowlist: {path} (allowlist has "
            f"{len(doc['entries'])} pinned entries)")
    if actual != entry["sha256"]:
        raise InitGuardError(
            f"init file content SHA256 {actual} != allowlist pin "
            f"{entry['sha256']} for {path}")
    if actual != sha_flag:
        raise InitGuardError(
            f"--init-from-sha256 flag {sha_flag} != file SHA256 {actual}")
    if not doc.get("entry_go", False):
        raise InitGuardError(
            f"init pin verified ({entry.get('role', 'pinned')} {actual[:12]}…) "
            f"but entry GO withheld (lead ruling 2026-12-28); no --init-from "
            f"submit is authorized until a lead-GO commit sets entry_go=true")
    return entry


def rewrite_init_args_for_remote(argv_string: str, expect_sha: str) -> str:
    """Rewrite --init-from <local path> to the shipped remote name and ensure
    --init-from-sha256 is present, for the remote command string."""
    info = extract_init_from(argv_string)
    if info is None:
        return argv_string
    tokens = shlex.split(argv_string)
    out = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "--init-from" and i + 1 < len(tokens):
            out.extend(["--init-from", REMOTE_INIT_NAME])
            i += 2
            continue
        if tok.startswith("--init-from="):
            out.append(f"--init-from={REMOTE_INIT_NAME}")
            i += 1
            continue
        out.append(tok)
        i += 1
    if not any(t == "--init-from-sha256" or t.startswith("--init-from-sha256=")
               for t in out):
        out.extend(["--init-from-sha256", expect_sha])
    return shlex.join(out)
