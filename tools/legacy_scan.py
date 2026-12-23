#!/usr/bin/env python3
"""legacy_scan.py — read-only tripwire for legacy content in the MAIN active path.

Part of the legacy-prevention policy in docs/legacy-policy.md. Scans only the
main active path of m5-flash-decision and exits non-zero when defined legacy
patterns are found:

  LEGACY = (a) gridworld-target code/references in the active build or active
  path (the removed gridworld CPU reference model, the gridworld v1
  Model/Dataset API, any non-CUDA model build rule), or (b) superseded
  pre-pivot protocol instructions that contradict the current plain-CUDA/C++
  stack and the canonical 38400-step protocol.

Frozen history (results logs, pivot/reflection/research/decision-log docs, old
experiment worktrees, gitignored runtime state) is allowlisted and never
scanned — see docs/legacy-policy.md section 2. Historical *mentions* of
gridworld inside active files (provenance comments, "old baseline" notes) are
history, not legacy; the rules below target code, build rules, and active
instructions, not historical prose.

Usage:
    python3 tools/legacy_scan.py               # scan main active path (tracked files)
    python3 tools/legacy_scan.py --once         # explicit single pass (CI/cron wrappers)
    python3 tools/legacy_scan.py --json         # machine-readable report on stdout
    python3 tools/legacy_scan.py --all-files    # also walk untracked files (audit mode)
    python3 tools/legacy_scan.py --root DIR     # scan a different tree (test fixtures)
    python3 tools/legacy_scan.py --list-files   # debug: print the scanned file list

The scanner always performs a single read-only pass per invocation; --once is
accepted so CI/cron wrappers can state that explicitly. It never writes to the
scanned tree.

Exit codes: 0 = clean, 1 = legacy findings, 2 = usage/internal error.
Stdlib only.
"""

import argparse
import fnmatch
import json
import os
import re
import subprocess
import sys

VERSION = 5

# ---------------------------------------------------------------------------
# Scope: what is scanned and what is allowlisted (docs/legacy-policy.md)
# ---------------------------------------------------------------------------

# Frozen-history files, skipped entirely (exact repo-relative paths).
ALLOWLIST_EXACT = {
    "results.tsv",              # gridworld experiment history (frozen evidence)
    "results-jev.tsv",          # current-target experiment log (frozen evidence, append-only)
    "docs/pivot-jev-style.md",  # pivot rationale/history
    "docs/reflections.md",      # manager feedback log (history)
    "docs/interface-changes.md",  # interface decision log IC-1..IC-8 (history)
    # Frozen BF16 Stage-0 host-only fixtures, not the active model/build path.
    "tools/bf16_stage0/model_cpu_test.cpp",
    "tools/bf16_stage0/run_model_tests.py",
}

# Frozen-history directory prefixes (repo-relative).
ALLOWLIST_PREFIXES = (
    "docs/research/",           # literature and scout briefs
    "docs/archive/",            # byte-preserved history, not the active path
)

# Enforcement machinery: these files must quote legacy patterns to define the
# rules, so they are exempt from scanning (documented in legacy-policy.md §3).
MACHINERY_EXACT = {
    "tools/legacy_scan.py",
    "tools/test_legacy_scan.py",
    "tools/test_active_path.py",
    "docs/legacy-policy.md",
}

# Narrow provenance-literal exceptions, keyed by (rule, exact repo path). The
# L4 adapter must name the frozen Stage-0 fixture to verify its Git blob, but
# never compiles or executes it. Only the exact full line is exempt for that
# one rule; adjacent lines, other indentation, other files, and all other
# rules remain fully scanned (docs/legacy-policy.md sections 3 and 4).
RULE_LITERAL_ALLOWLIST = {
    ("legacy-model-ref", "tools/bf16_l4_envelope_adapter.py"): frozenset({
        '    "tools/bf16_stage0/model_cpu_test.cpp",',
    }),
}

# Old experiment worktrees and runtime state: never part of the main active
# path. First path component matching any of these excludes the whole tree.
EXCLUDED_FIRST_COMPONENTS = (
    "m5-loop",      # prefix: m5-loop8, m5-loop13, ... old experiment worktrees
    "worktrees",
    "reviews",      # review evidence (runtime state)
    "swarm",        # swarm runtime state (roster etc.)
)

# Directory names excluded at any depth (walk mode; in tracked mode these are
# untracked anyway). The repository-root dataset directory is NOT in this set:
# it is pruned root-only via EXCLUDED_ROOT_DIRS below, so nested docs/data/
# documentation stays scanned (manager disposition, option (c), of the
# docs/evals citation-URL finding recorded in reviews/ALERTS.md). ".cache"
# dirs are runtime download/cache directories holding third-party source/data
# (e.g. evals/phase0/.cache/<sha>/), pruned wherever nested per manager
# disposition option (a); this does NOT authorize DL frameworks in project
# source, and evals/phase0 outside .cache/ remains fully scanned.
EXCLUDED_DIR_NAMES = {
    ".git", "__pycache__", "node_modules", "build", ".cache",
}

# Walk-mode pruning applied ONLY at the repository root (repo-relative dir path
# with no "/"). Holds the root dataset directory; nested directories sharing
# its name (e.g. docs/data/) are active-path docs and must be scanned.
EXCLUDED_ROOT_DIRS = {"data"}

# Repo-relative directory prefixes excluded in walk mode (gitignored runtime
# state of the pool and skills). Mirrors docs/legacy-policy.md section 2 and
# .gitignore: queue, hold, claimed, done, logs are all runtime state.
EXCLUDED_DIR_PREFIXES = (
    "pool/queue/", "pool/hold/", "pool/claimed/", "pool/done/", "pool/logs/",
    ".agents/skills/modal/references/",
)

# File names excluded everywhere (runtime artifacts / binaries).
EXCLUDED_FILE_NAMES = {
    "checkpoint.bin", "run.log", "nohup.out", ".nohup.out",
    "daemon.log", "daemon.pid", "agent-census.json",
}

# ---------------------------------------------------------------------------
# Rules: defined legacy patterns. "presence" rules fire when the pattern is
# NOT found in a matching file that exists in the scanned set. "ignore_urls"
# rules skip matches that fall inside URL spans (see URL_SPAN_RX below):
# citation links are not framework usage.
# ---------------------------------------------------------------------------

RULES = [
    {
        "id": "legacy-model-ref",
        "paths": "*",
        "pattern": r"model_cpu",
        "message": ("reference to the removed gridworld CPU reference model; "
                    "the current target has no CPU model and the build must not "
                    "compile one (docs/legacy-policy.md)"),
    },
    {
        "id": "gridworld-v1-api",
        "paths": "*",
        "pattern": r"\b(?:eval_batch|num_seqs|seq_mask)\b",
        "message": ("gridworld v1 Model/Dataset API in the active path; the v2 "
                    "interface is train_batch(uint16 tokens, lens, ks, targets) / "
                    "eval_probs (docs/interface-changes.md IC-1/IC-3)"),
    },
    {
        "id": "dl-framework",
        "paths": "*",
        "pattern": (r"^\s*(?:import|from)\s+(?:torch|tensorflow|keras|jax|flax|"
                    r"haiku|optax)\b|\b(?:torch|tensorflow|jax)\."),
        "ignore_urls": True,
        "message": ("deep-learning framework reference; the active stack must stay "
                    "plain CUDA/C++ (Python only for data prep, runners, pool, "
                    "monitors — no DL frameworks); matches inside http(s):// or "
                    "www. URL spans are ignored (dataset-catalog citation links "
                    "are not framework usage)"),
    },
    {
        "id": "merge-conflict-marker",
        "paths": "*",
        "pattern": r"^(?:<{7}|>{7})(?: |$)|^={7}$",
        "message": ("unresolved merge-conflict marker in project source/docs "
                    "(line-start seven-< or seven-> followed by a space or "
                    "end-of-line, or a line of exactly seven =); resolve "
                    "conflicts before committing — committed markers were found "
                    "and fixed in docs/interface-changes.md at d57b05b and must "
                    "never recur"),
    },
    {
        "id": "cpu-fallback-build",
        "paths": ["CMakeLists.txt"],
        "pattern": r"add_library\(\s*model_impl\s+STATIC\s+src/(?!model\.cu\b)",
        "message": ("CMake builds model_impl from a non-CUDA source (legacy CPU "
                    "fallback); the only model for the current target is "
                    "src/model.cu and configure must fail clearly without CUDA"),
    },
    {
        "id": "cmake-fail-clearly-missing",
        "paths": ["CMakeLists.txt"],
        "pattern": r"FATAL_ERROR",
        "presence": True,
        "message": ("CMakeLists.txt must fail configure with FATAL_ERROR when CUDA "
                    "is unavailable — never silently build a different/legacy model"),
    },
    {
        "id": "superseded-protocol",
        "paths": ["README.md", "program.md"],
        "pattern": (r"mid-pivot|fixed budget of 300|300 seconds|is in flight|"
                    r"about 5 minutes|exceeds 15 minutes|header row only|"
                    r"do not yet pass|else the CPU reference"),
        "ignorecase": True,
        "message": ("superseded pre-pivot protocol text; the single active protocol "
                    "is canonical 38400 steps submitted as --max-steps 38400 "
                    "--time-budget 7200 (safety cap) with paired seeds"),
    },
    {
        "id": "canonical-steps-missing",
        "paths": ["README.md", "program.md"],
        "pattern": r"38400",
        "presence": True,
        "message": "instruction doc must state the canonical step budget (38400 steps)",
    },
    {
        "id": "canonical-cap-missing",
        "paths": ["README.md", "program.md"],
        "pattern": r"7200",
        "presence": True,
        "message": "instruction doc must state the --time-budget 7200 safety cap",
    },
    {
        "id": "stale-time-budget-default",
        "paths": ["modal_run.py", "colab_run.py", "pool/pool.py"],
        "pattern": r"--time-budget[^\n]*default=300",
        "message": ("runner defaults --time-budget to 300 s (pre-pivot budget); the "
                    "canonical protocol requires explicit --max-steps 38400 "
                    "--time-budget 7200 on every submission"),
    },
    {
        "id": "cmake-infer-missing",
        "paths": ["CMakeLists.txt"],
        "pattern": r"add_executable\(\s*infer\b",
        "presence": True,
        "message": ("CMakeLists.txt must build the v2 infer target "
                    "(add_executable(infer src/infer.cpp) linking model_impl); "
                    "see docs/implementation-spec.md section 7"),
    },
    {
        "id": "infer-v2-interface-missing",
        "paths": ["src/infer.cpp"],
        "pattern": r"eval_probs",
        "presence": True,
        "message": ("src/infer.cpp must use the v2 eval_probs interface "
                    "(batch-1 driver); v1 entry points are flagged separately "
                    "by gridworld-v1-api"),
    },
    {
        "id": "colab-cuda-required-missing",
        "paths": ["colab_run.py"],
        "pattern": r"CUDA is required",
        "presence": True,
        "ignorecase": True,
        "message": ("colab_run.py must reject GPU-less sessions with a clear "
                    "'CUDA is required' error (the build is CUDA-only; --gpu cpu "
                    "must not be accepted)"),
    },
    {
        "id": "cpu-fallback-doc",
        "paths": ["modal_run.py", "colab_run.py", "pool/pool.py"],
        "pattern": r"CPU reference|CPU runtimes|cpu fallback",
        "ignorecase": True,
        "message": ("runner documentation must not describe a CPU fallback; the "
                    "build is CUDA-only (docs/legacy-policy.md)"),
    },
    {
        "id": "program-status-set-incomplete",
        "paths": ["program.md"],
        "pattern": (r"Status is one of"
                    r"(?=[\s\S]{0,160}?\bkeep\b)"
                    r"(?=[\s\S]{0,160}?\bdiscard\b)"
                    r"(?=[\s\S]{0,160}?\bcrash\b)"
                    r"(?=[\s\S]{0,160}?\bdiagnostic\b)"
                    r"(?=[\s\S]{0,160}?\binconclusive\b)"),
        "presence": True,
        "fulltext": True,
        "message": ("program.md must list the full allowed run-status set near "
                    "'Status is one of': keep, discard, crash, diagnostic, "
                    "inconclusive (truncated/noise-band runs are inconclusive, "
                    "never evidence; the results log uses all five)"),
    },
    {
        "id": "train-time-budget-default",
        "paths": ["src/train.cpp"],
        "pattern": r"time_budget_sec\s*=\s*300",
        "message": ("src/train.cpp must not default the training time budget to "
                    "300 s; --time-budget is required explicitly (IC-9)"),
    },
    {
        "id": "train-budget-validation-missing",
        "paths": ["src/train.cpp"],
        "pattern": r"time_budget_set",
        "presence": True,
        "message": ("src/train.cpp must track explicit --time-budget supply "
                    "(time_budget_set) and reject missing/nonpositive values "
                    "during argument parsing (IC-9)"),
    },
    {
        "id": "v1-compat-api-reintroduced",
        "paths": ["src/model.h", "src/model.cu", "src/train.cpp",
                  "src/infer.cpp", "src/common.h"],
        "pattern": (r"\b(?:loss_all|loss_action|num_tokens_all|num_tokens_action|"
                    r"num_correct_action)\b|\bnum_params\s*\(\s*\)"
                    r"|\.accuracy\b|->accuracy\b|(?:float|int|double)\s+accuracy\b"),
        "message": ("removed v1 compatibility APIs must not return: BatchResult "
                    "v1 fields (loss_all/loss_action/accuracy/num_tokens_*) or "
                    "the ModelConfig num_params() method (IC-9); prose uses of "
                    "the word 'accuracy' are not flagged"),
    },
]


def _compile(rule):
    flags = re.IGNORECASE if rule.get("ignorecase") else 0
    return re.compile(rule["pattern"], flags)


COMPILED = [(rule, _compile(rule)) for rule in RULES]

# http(s):// and bare www. URL spans. Rules setting "ignore_urls" skip matches
# inside these spans, so dataset-catalog citations such as
# https://www.tensorflow.org/datasets/... or
# https://github.com/tensorflow/datasets/... do not false-positive, while real
# framework references in prose or code (torch.nn, tensorflow.constant,
# jax.numpy, import torch, ...) — including on the same line as a URL — still
# fire. Boundary: scheme-less bare domains (e.g. "tensorflow.org" with no
# https:// or www. prefix) are NOT treated as URL contexts and still fire.
URL_SPAN_RX = re.compile(r"https?://\S+|www\.\S+")


def _line_match(rx, line, ignore_urls=False):
    """First match of rx on line; when ignore_urls is set, matches overlapping
    an http(s):// or www. URL span are skipped (citation links are not code).
    Returns a match object or None."""
    if not ignore_urls:
        return rx.search(line)
    spans = [m.span() for m in URL_SPAN_RX.finditer(line)]
    if not spans:
        return rx.search(line)
    for m in rx.finditer(line):
        ms, me = m.span()
        if any(ms < ue and me > us for us, ue in spans):
            continue  # inside a URL citation — not a framework reference
        return m
    return None


def _rule_literal_allowed(rule_id, rel, line):
    """Whether this exact full line is a documented provenance exception."""
    return line in RULE_LITERAL_ALLOWLIST.get((rule_id, rel), frozenset())


# ---------------------------------------------------------------------------
# File enumeration
# ---------------------------------------------------------------------------

def _relpath(root, path):
    return os.path.relpath(path, root).replace(os.sep, "/")


def _is_runtime_file(rel):
    """File-level frozen/runtime exclusions, SHARED by both enumeration paths
    (tracked `git ls-files` and walk) via _is_allowlisted in list_files' final
    loop, so the two paths cannot diverge.

    - root-level results*.tsv: frozen experiment evidence. Root only — nested
      files such as src/results-archive.tsv stay active and are scanned.
    - pool/daemon.*: pool daemon runtime state (daemon.log, daemon.pid,
      daemon.lock, ...), any extension.
    EXCLUDED_FILE_NAMES (basename match anywhere) is kept as-is on top.
    """
    name = rel.rsplit("/", 1)[-1]
    if name in EXCLUDED_FILE_NAMES:
        return True
    if "/" not in rel and rel.startswith("results") and rel.endswith(".tsv"):
        return True
    if rel.startswith("pool/daemon."):
        return True
    return False


def _is_allowlisted(rel):
    """Single file-level allowlist decision, applied to BOTH enumeration paths
    (tracked `git ls-files` and walk) in list_files' final loop, so the two
    paths cannot diverge."""
    if rel in ALLOWLIST_EXACT or rel in MACHINERY_EXACT:
        return True
    if any(rel.startswith(p) for p in ALLOWLIST_PREFIXES):
        return True
    if any(rel.startswith(p) for p in EXCLUDED_DIR_PREFIXES):
        return True  # files under pool runtime dirs (walk also prunes the dirs)
    first = rel.split("/", 1)[0]
    if any(first.startswith(c) for c in EXCLUDED_FIRST_COMPONENTS):
        return True
    return _is_runtime_file(rel)


def _is_excluded_dir(rel):
    """Walk-mode directory pruning only (gitignored runtime/build dirs).

    All FILE-level decisions live in _is_allowlisted/_is_runtime_file, which
    both enumeration paths share, so tracked and walk modes cannot diverge.
    """
    name = rel.rsplit("/", 1)[-1]
    if name in EXCLUDED_DIR_NAMES:
        return True
    if rel in EXCLUDED_ROOT_DIRS:
        # root dataset dir only (rel == "data"); nested docs/data/ is scanned
        return True
    return any((rel + "/").startswith(p) for p in EXCLUDED_DIR_PREFIXES)


def list_files(root, all_files=False):
    """Return (files, mode, skipped_allowlist_count).

    files: sorted list of repo-relative paths to scan.
    mode:  "tracked" (git ls-files) or "walk" (filesystem walk).

    Both modes enumerate candidates (tracked: git ls-files; walk: os.walk with
    directory pruning only) and then apply the SAME shared file-level filter
    _is_allowlisted in the final loop below — the paths cannot diverge.
    """
    git_dir = os.path.join(root, ".git")
    if os.path.exists(git_dir) and not all_files:
        try:
            out = subprocess.run(
                ["git", "-C", root, "ls-files", "-z"],
                capture_output=True, timeout=60, check=True,
            ).stdout
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            raise RuntimeError(f"git ls-files failed in {root}: {e}")
        rels = [p for p in out.decode("utf-8", "replace").split("\0") if p]
        mode = "tracked"
    else:
        rels = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames
                           if not _is_excluded_dir(_relpath(root, os.path.join(dirpath, d)))]
            for fn in filenames:
                rels.append(_relpath(root, os.path.join(dirpath, fn)))
        mode = "walk"

    files, skipped = [], 0
    for rel in sorted(rels):
        if _is_allowlisted(rel):
            skipped += 1
            continue
        files.append(rel)
    return files, mode, skipped


def _is_binary(path):
    try:
        with open(path, "rb") as f:
            chunk = f.read(8192)
    except OSError:
        return True
    if b"\0" in chunk:
        return True
    try:
        chunk.decode("utf-8")
    except UnicodeDecodeError:
        return True
    return False


# ---------------------------------------------------------------------------
# Scanning
# ---------------------------------------------------------------------------

def scan(root, all_files=False, list_only=False):
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        raise RuntimeError(f"root is not a directory: {root}")
    files, mode, skipped = list_files(root, all_files=all_files)
    if list_only:
        return {"root": root, "mode": mode, "files": files,
                "allowlisted_skipped": skipped, "findings": []}

    findings = []
    scanned = 0
    for rel in files:
        full = os.path.join(root, rel)
        if not os.path.isfile(full) or _is_binary(full):
            continue
        try:
            with open(full, "r", encoding="utf-8") as f:
                text = f.read()
        except (OSError, UnicodeDecodeError):
            continue
        scanned += 1
        lines = text.splitlines()
        for rule, rx in COMPILED:
            paths = rule["paths"]
            if paths != "*" and not any(fnmatch.fnmatch(rel, p) for p in paths):
                continue
            if rule.get("presence"):
                if rule.get("fulltext"):
                    # whole-file search (pattern may span line breaks via [\s\S])
                    found = bool(rx.search(text))
                else:
                    found = any(_line_match(rx, line, rule.get("ignore_urls"))
                                for line in lines)
                if not found:
                    findings.append({
                        "rule": rule["id"], "file": rel, "line": 0,
                        "match": "", "message": rule["message"],
                    })
                continue
            for i, line in enumerate(lines, 1):
                if _rule_literal_allowed(rule["id"], rel, line):
                    continue
                m = _line_match(rx, line, rule.get("ignore_urls"))
                if m:
                    findings.append({
                        "rule": rule["id"], "file": rel, "line": i,
                        "match": m.group(0)[:120], "message": rule["message"],
                    })
    findings.sort(key=lambda f: (f["file"], f["line"], f["rule"]))
    return {
        "tool": "legacy_scan",
        "version": VERSION,
        "root": root,
        "mode": mode,
        "files_scanned": scanned,
        "allowlisted_skipped": skipped,
        "findings": findings,
        "clean": not findings,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Read-only legacy tripwire for the main active path "
                    "(see docs/legacy-policy.md). Exit 0=clean, 1=findings, 2=error.")
    ap.add_argument("--once", action="store_true",
                    help="explicit single scan pass and exit (the default behavior; "
                         "provided for CI/cron wrappers)")
    ap.add_argument("--json", action="store_true",
                    help="emit a machine-readable JSON report on stdout")
    ap.add_argument("--all-files", action="store_true",
                    help="also walk untracked files (audit mode; runtime state and "
                         "old worktrees stay excluded)")
    ap.add_argument("--root", default=None,
                    help="tree to scan (default: repo root containing this script)")
    ap.add_argument("--list-files", action="store_true",
                    help="debug: print the scanned file list and exit")
    args = ap.parse_args(argv)

    root = args.root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        result = scan(root, all_files=args.all_files, list_only=args.list_files)
    except RuntimeError as e:
        print(f"legacy_scan: error: {e}", file=sys.stderr)
        return 2

    if args.list_files:
        for rel in result["files"]:
            print(rel)
        print(f"# mode={result['mode']} files={len(result['files'])} "
              f"allowlisted_skipped={result['allowlisted_skipped']}", file=sys.stderr)
        return 0

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        findings = result["findings"]
        for f in findings:
            loc = f"{f['file']}:{f['line']}" if f["line"] else f["file"]
            print(f"{loc}: [{f['rule']}] {f['message']}"
                  + (f"  (match: {f['match']!r})" if f["match"] else ""))
        if findings:
            print(f"\nLEGACY FINDINGS: {len(findings)} in "
                  f"{result['files_scanned']} scanned files "
                  f"(mode={result['mode']}, allowlisted_skipped="
                  f"{result['allowlisted_skipped']})")
        else:
            print(f"OK: no legacy findings in {result['files_scanned']} scanned "
                  f"files (mode={result['mode']}, allowlisted_skipped="
                  f"{result['allowlisted_skipped']})")
    return 0 if result["clean"] else 1


if __name__ == "__main__":
    sys.exit(main())
