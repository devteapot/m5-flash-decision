#!/usr/bin/env python3
"""hygiene.py — read-only repository/worktree hygiene scanner.

Reports, without modifying anything:
  * registered git worktrees nested inside the main repo
  * registered worktree paths missing on disk
  * untracked top-level directories in the main repo
  * current pool references (pool/queue/*.json, pool/claimed/*/*.json)
    to each registered worktree
  * stale pool/daemon.pid
  * which nested worktrees are safe vs blocked to relocate out of the
    main repo (policy: docs/hygiene.md)

Usage:
    python3 tools/hygiene.py             # human-readable single scan
    python3 tools/hygiene.py --once      # same single scan, explicit
    python3 tools/hygiene.py --json      # machine-readable report
    python3 tools/hygiene.py --repo PATH # scan a different repo

The scanner is single-pass only; --once is accepted for manager/monitor
compatibility and changes nothing. Exit codes: 0 = no findings,
1 = findings present, 2 = scan error.

Stdlib only. Read-only: the only git commands invoked are
`git worktree list --porcelain` and `git status --porcelain`. Missing
files (pool dir, census, daemon.pid, ...) never crash the scan; they are
reported as absent/unknown and treated conservatively (blocked).
"""

import argparse
import datetime as dt
import glob
import json
import os
import re
import subprocess
import sys
import time

CENSUS_MAX_AGE_S = 15 * 60  # census freshness bound from the hygiene policy


# ---------------------------------------------------------------------------
# git helpers (read-only commands only)
# ---------------------------------------------------------------------------

def _run_git(repo, args):
    """Run a read-only git command in `repo`; return stdout.

    Raises RuntimeError on failure. Only ever called with
    `worktree list --porcelain` and `status --porcelain`.
    """
    proc = subprocess.run(["git", "-C", repo] + list(args),
                          capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(
            "git {} failed in {}: {}".format(
                " ".join(args), repo, proc.stderr.strip()))
    return proc.stdout


def parse_worktree_list_porcelain(text):
    """Parse `git worktree list --porcelain` output into a list of dicts."""
    entries = []
    cur = None
    for line in text.splitlines():
        if line.startswith("worktree "):
            cur = {"path": line[len("worktree "):], "head": None,
                   "branch": None, "detached": False,
                   "prunable": False, "locked": False}
            entries.append(cur)
        elif cur is None:
            continue
        elif line.startswith("HEAD "):
            cur["head"] = line[len("HEAD "):]
        elif line.startswith("branch "):
            cur["branch"] = line[len("branch "):]
        elif line == "detached":
            cur["detached"] = True
        elif line.startswith("prunable"):
            cur["prunable"] = True
        elif line.startswith("locked"):
            cur["locked"] = True
    return entries


def list_worktrees(repo):
    """Registered worktrees for `repo` (list of dicts, see parser above)."""
    return parse_worktree_list_porcelain(
        _run_git(repo, ["worktree", "list", "--porcelain"]))


def worktree_git_dirty(path):
    """True if the worktree has uncommitted or untracked content.

    Returns None when the state cannot be determined (e.g. path missing);
    callers must treat None conservatively.
    """
    try:
        out = _run_git(path, ["status", "--porcelain"])
    except (RuntimeError, subprocess.SubprocessError, OSError):
        return None
    return bool(out.strip())


# ---------------------------------------------------------------------------
# path helpers
# ---------------------------------------------------------------------------

def is_nested(path, main_repo):
    """True if `path` lies strictly inside `main_repo`."""
    main = os.path.abspath(main_repo)
    p = os.path.abspath(path)
    return p != main and p.startswith(main + os.sep)


def find_missing_worktrees(worktrees):
    """Registered worktree paths that do not exist on disk."""
    return [w["path"] for w in worktrees if not os.path.isdir(w["path"])]


def untracked_top_level_dirs(repo):
    """Untracked top-level directories in the main repo (from git status).

    Returns None if git status cannot be read.
    """
    try:
        out = _run_git(repo, ["status", "--porcelain"])
    except (RuntimeError, subprocess.SubprocessError, OSError):
        return None
    dirs = []
    for line in out.splitlines():
        if not line.startswith("?? "):
            continue
        p = line[3:]
        if p.endswith("/"):
            p = p[:-1]
        if "/" in p or os.sep in p:
            continue  # not top-level
        if os.path.isdir(os.path.join(repo, p)):
            dirs.append(p)
    return sorted(dirs)


def propose_destination(main_repo, worktree_path):
    """Standard relocation target: sibling of the main repo, same basename."""
    parent = os.path.dirname(os.path.abspath(main_repo))
    return os.path.join(parent, os.path.basename(worktree_path.rstrip("/")))


_FAMILY_RE = re.compile(r"^([A-Za-z]+[0-9]+)")


def worktree_suffix(worktree_path):
    """Basename without the leading 'm5-': m5-loop8g -> loop8g."""
    base = os.path.basename(worktree_path.rstrip("/"))
    return base[3:] if base.startswith("m5-") else base


def family_key(worktree_path):
    """Experiment family for a worktree: m5-loop8g -> loop8, m5-w2a -> w2.

    Trailing variant letters are stripped so that a running 'loop8' agent
    also blocks the 'loop8g' variant worktree (conservative).
    """
    suffix = worktree_suffix(worktree_path)
    m = _FAMILY_RE.match(suffix)
    return m.group(1) if m else suffix


# ---------------------------------------------------------------------------
# pool state (queue / claimed / daemon.pid / census)
# ---------------------------------------------------------------------------

def _iter_pool_job_files(repo):
    """Current pool job files: pool/queue/*.json and pool/claimed/*/*.json.

    Historical pool/done/*.json is deliberately NOT scanned: done logs are
    append-only history and are never rewritten (see docs/hygiene.md).
    """
    pool = os.path.join(repo, "pool")
    for pattern in (os.path.join(pool, "queue", "*.json"),
                    os.path.join(pool, "claimed", "*", "*.json")):
        for path in sorted(glob.glob(pattern)):
            yield path


def _path_mentioned(text, path):
    """True if `path` appears in `text` as a complete path token.

    Boundary-aware so that `/x/m5-loop1` does NOT match a mention of
    `/x/m5-loop12`, and a parent dir does NOT match its children
    (`/x/repo` vs `/x/repo/m5-loop8`). Mentions in any JSON field
    (worktree, desc, ...) count.
    """
    pattern = r"(?<![/\w.-])" + re.escape(path) + r"(?![/\w.-])"
    return re.search(pattern, text) is not None


def pool_references(repo, worktree_paths):
    """Map worktree path -> list of current pool job files referencing it.

    Conservative: any mention of the full path anywhere in the job JSON
    counts as a reference. Missing pool directories and unreadable/invalid
    files are skipped silently.
    """
    refs = {p: [] for p in worktree_paths}
    for job_file in _iter_pool_job_files(repo):
        try:
            with open(job_file, "r", encoding="utf-8") as f:
                text = f.read()
        except OSError:
            continue
        try:
            job_id = json.loads(text).get("id")
        except (ValueError, AttributeError):
            job_id = None
        for p in worktree_paths:
            if p and _path_mentioned(text, p):
                refs[p].append({"file": os.path.relpath(job_file, repo),
                                "id": job_id})
    return refs


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists but owned by someone else
    except OSError:
        return False
    return True


def daemon_pid_status(repo, pid_alive=_pid_alive):
    """Status of pool/daemon.pid: absent | ok | stale (never raises)."""
    path = os.path.join(repo, "pool", "daemon.pid")
    result = {"path": os.path.relpath(path, repo), "present": False,
              "pid": None, "alive": None, "status": "absent", "error": None}
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read().strip()
    except OSError as e:
        result["error"] = str(e)
        return result
    result["present"] = True
    try:
        pid = int(raw)
    except ValueError:
        result["status"] = "stale"
        result["error"] = "unparseable pid: {!r}".format(raw)
        return result
    result["pid"] = pid
    try:
        alive = bool(pid_alive(pid))
    except Exception as e:  # defensive: a broken probe means "unknown"
        result["status"] = "stale"
        result["error"] = "pid probe failed: {}".format(e)
        return result
    result["alive"] = alive
    result["status"] = "ok" if alive else "stale"
    return result


def _parse_iso(ts):
    """Parse an ISO-8601 timestamp to epoch seconds; None on failure."""
    if not isinstance(ts, str):
        return None
    try:
        return dt.datetime.fromisoformat(
            ts.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def census_status(repo, now=None, max_age_s=CENSUS_MAX_AGE_S):
    """Status of pool/agent-census.json (never raises).

    Freshness is conservative: the age is computed from the OLDER of the
    file mtime and the captured_at timestamp, so a census is only fresh if
    both are within max_age_s.
    """
    now = time.time() if now is None else now
    path = os.path.join(repo, "pool", "agent-census.json")
    result = {"path": os.path.relpath(path, repo), "present": False,
              "fresh": False, "age_seconds": None, "captured_at": None,
              "running_agents": [], "error": None}
    try:
        st = os.stat(path)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except OSError as e:
        result["error"] = "unreadable: {}".format(e)
        return result
    except ValueError as e:
        result["present"] = True
        result["error"] = "invalid JSON: {}".format(e)
        return result
    if not isinstance(data, dict):
        result["present"] = True
        result["error"] = "unexpected census structure"
        return result
    result["present"] = True
    result["captured_at"] = data.get("captured_at")
    stamps = [s for s in (_parse_iso(data.get("captured_at")), st.st_mtime)
              if s is not None]
    if stamps:
        age = now - min(stamps)
        result["age_seconds"] = round(age, 3)
        result["fresh"] = age < max_age_s
    agents = data.get("agents")
    if isinstance(agents, list):
        result["running_agents"] = sorted(
            a["name"] for a in agents
            if isinstance(a, dict) and a.get("status") == "running"
            and isinstance(a.get("name"), str))
    return result


# ---------------------------------------------------------------------------
# safety assessment (pure; see docs/hygiene.md for the policy)
# ---------------------------------------------------------------------------

def assess_nested_worktree(main_repo, wt, refs, census, dirty):
    """Assess one nested worktree for relocation out of the main repo.

    Parameters:
      wt     — entry from parse_worktree_list_porcelain
      refs   — list of current pool job files referencing its path
      census — result of census_status
      dirty  — result of worktree_git_dirty (True/False/None=unknown)

    Returns a dict with `safe` and `blocked_reasons`. Any failed or
    unknown check blocks the move (conservative); nothing here mutates
    state.
    """
    path = wt["path"]
    dest = propose_destination(main_repo, path)
    reasons = []
    exists = os.path.isdir(path)
    if not exists:
        reasons.append("registered path missing on disk")
    if refs:
        reasons.append("referenced by current pool job(s): " + ", ".join(
            r["file"] for r in refs))
    if not census.get("present"):
        reasons.append("agent census missing (cannot verify inactivity)")
    elif not census.get("fresh"):
        reasons.append(
            "agent census stale (>= {}s old; cannot verify inactivity)"
            .format(CENSUS_MAX_AGE_S))
    else:
        running = set(census.get("running_agents") or [])
        hits = sorted({n for n in (family_key(path), worktree_suffix(path))
                       if n in running})
        if hits:
            reasons.append("agent(s) running per census: " + ", ".join(hits))
    if dirty is None:
        reasons.append("git state unknown (status failed)")
    elif dirty:
        reasons.append("uncommitted/untracked changes present")
    dest_exists = os.path.exists(dest)
    if dest_exists:
        reasons.append("proposed destination exists: {}".format(dest))
    return {
        "path": path,
        "branch": wt.get("branch"),
        "detached": bool(wt.get("detached")),
        "head": wt.get("head"),
        "family": family_key(path),
        "exists": exists,
        "dirty": dirty,
        "pool_refs": refs,
        "proposed_destination": dest,
        "destination_exists": dest_exists,
        "safe": not reasons,
        "blocked_reasons": reasons,
    }


# ---------------------------------------------------------------------------
# top-level scan
# ---------------------------------------------------------------------------

def scan(repo, now=None):
    """Run a full read-only hygiene scan of `repo`; return a report dict.

    Never raises for missing files; a fatal error (not a git repo) is
    reported as report["error"].
    """
    repo = os.path.abspath(repo)
    now = time.time() if now is None else now
    report = {
        "repo": repo,
        "scanned_at": dt.datetime.fromtimestamp(
            now, dt.timezone.utc).isoformat(),
        "error": None,
        "worktree_count": 0,
        "nested_worktrees": [],
        "missing_worktree_paths": [],
        "untracked_top_level_dirs": None,
        "pool_references": {},
        "daemon_pid": None,
        "census": None,
        "safe_to_move": [],
        "blocked_to_move": [],
        "findings": [],
    }
    try:
        worktrees = list_worktrees(repo)
    except (RuntimeError, subprocess.SubprocessError, OSError) as e:
        report["error"] = str(e)
        return report
    report["worktree_count"] = len(worktrees)

    paths = [w["path"] for w in worktrees]
    report["missing_worktree_paths"] = find_missing_worktrees(worktrees)
    report["untracked_top_level_dirs"] = untracked_top_level_dirs(repo)

    # Pool references are collected for every registered worktree so the
    # report shows current queue/claimed interest in each one.
    try:
        refs = pool_references(repo, paths)
    except Exception as e:  # defensive: pool scan must never kill the scan
        refs = {p: [] for p in paths}
        report["pool_references_error"] = str(e)
    report["pool_references"] = {p: r for p, r in refs.items() if r}

    report["daemon_pid"] = daemon_pid_status(repo)
    census = census_status(repo, now=now)
    report["census"] = census

    for wt in worktrees:
        if not is_nested(wt["path"], repo):
            continue
        dirty = worktree_git_dirty(wt["path"])
        assessment = assess_nested_worktree(
            repo, wt, refs.get(wt["path"], []), census, dirty)
        report["nested_worktrees"].append(assessment)
        if assessment["safe"]:
            report["safe_to_move"].append(assessment["path"])
        else:
            report["blocked_to_move"].append(
                {"path": assessment["path"],
                 "reasons": assessment["blocked_reasons"]})

    if report["nested_worktrees"]:
        report["findings"].append(
            "{} nested registered worktree(s) inside main repo".format(
                len(report["nested_worktrees"])))
    if report["missing_worktree_paths"]:
        report["findings"].append(
            "{} registered worktree path(s) missing on disk".format(
                len(report["missing_worktree_paths"])))
    if report["daemon_pid"]["status"] == "stale":
        report["findings"].append("pool/daemon.pid is stale")
    return report


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------

def print_human(report, out=sys.stdout):
    w = lambda s="": print(s, file=out)
    w("repo: {}".format(report["repo"]))
    w("scanned_at: {}".format(report["scanned_at"]))
    if report.get("error"):
        w("ERROR: {}".format(report["error"]))
        return
    w("")
    w("registered worktrees: {}".format(report["worktree_count"]))
    nested = report["nested_worktrees"]
    w("nested worktrees (inside main repo): {}".format(len(nested)))
    for a in nested:
        tag = "SAFE  " if a["safe"] else "BLOCKED"
        branch = a["branch"] or ("detached@" + (a["head"] or "?")[:7])
        w("  {} {}  [{}]".format(tag, a["path"], branch))
        if a["safe"]:
            w("         -> proposed destination: {}".format(
                a["proposed_destination"]))
        for reason in a["blocked_reasons"]:
            w("         - {}".format(reason))
    missing = report["missing_worktree_paths"]
    w("")
    w("missing worktree paths: {}".format(
        ", ".join(missing) if missing else "none"))
    untracked = report["untracked_top_level_dirs"]
    w("untracked top-level dirs: {}".format(
        ", ".join(untracked) if untracked else
        ("unknown" if untracked is None else "none")))
    w("")
    w("current pool references (queue/claimed):")
    if report["pool_references"]:
        for path, refs in sorted(report["pool_references"].items()):
            w("  {} <- {}".format(path, ", ".join(
                "{} ({})".format(r["file"], r["id"] or "?") for r in refs)))
    else:
        w("  none")
    dp = report["daemon_pid"]
    w("")
    if dp["present"]:
        w("daemon.pid: {} (pid {}{})".format(
            dp["status"], dp["pid"],
            "" if dp["alive"] is None else
            (", alive" if dp["alive"] else ", not running")))
    else:
        w("daemon.pid: absent")
    c = report["census"]
    if c["present"]:
        age = ("{:.1f}s".format(c["age_seconds"])
               if c["age_seconds"] is not None else "unknown age")
        w("census: {} (age {}, captured {})".format(
            "fresh" if c["fresh"] else "STALE", age, c["captured_at"]))
        w("census running agents: {}".format(
            ", ".join(c["running_agents"]) or "none"))
    else:
        w("census: absent ({})".format(c["error"] or "no file"))
    w("")
    if report["findings"]:
        w("findings:")
        for f in report["findings"]:
            w("  - {}".format(f))
    else:
        w("findings: none")


def default_repo():
    """The repo containing this file's tools/ directory."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Read-only worktree/repository hygiene scanner.")
    ap.add_argument("--repo", default=default_repo(),
                    help="repo to scan (default: the repo containing tools/)")
    ap.add_argument("--once", action="store_true",
                    help="run a single scan and exit (the only mode; "
                         "accepted for manager/monitor compatibility)")
    ap.add_argument("--json", action="store_true", dest="as_json",
                    help="emit the report as JSON")
    args = ap.parse_args(argv)

    report = scan(args.repo)
    if report.get("error"):
        print("hygiene: scan error: {}".format(report["error"]),
              file=sys.stderr)
        return 2
    if args.as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print_human(report)
    return 1 if report["findings"] else 0


if __name__ == "__main__":
    sys.exit(main())
