#!/usr/bin/env python3
"""Shared primitives for NL1 Stage-0 package A (CPU-only input manifests).

Seat: pod-nl-data-pmc (branch rig/pod-nl-data-pmc). Authority:
private/lead-newline-v1/PLAN.md (sha256 2704e130…) + AUTHORITY.md.

Hard rules encoded here:
  - OD reference (opendecisions.jsonl) is EVAL-ONLY, used solely as denial
    structures to exclude contamination; never emitted, never training input.
  - Reports are aggregate-only: no raw rows, IDs, text, tokens, per-unit
    hashes, or shingles. Per-file manifests stay private (0700/0600 root).
  - Fail-closed SHA pins on every input and tool module.
  - Screen channel semantics are VERBATIM copies of the prior accepted
    PMC survivor re-audit wrapper (logs/pod-corpora-pmc-cc0-5g-od-screen.py,
    sha256 4d81423e…) so results are comparable channel-for-channel.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import stat
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

WT = Path(__file__).resolve().parents[2]  # this worktree root
OD_MEASURE = WT / "evals" / "od-measure"

# ---- fail-closed pins (verified before any use) ----------------------------
OD_PATH = Path(
    "/home/carlid/dev/m5-flash-decision/evals/phase0/.cache/"
    "ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe/opendecisions.jsonl")
OD_SHA256 = "78614972006c5e5efbbfc121ce31e15cf576ef6c0cdf24a229b33d34d2bfcda6"
OD_ROWS = 2352

# Pinned screen modules (SHAs from the accepted survivor re-audit record
# logs/pod-corpora-pmc-survivor-reaudit-od-screen-20261223.json sha 13dda8d6…)
MODULE_SHA256 = {
    "measure.py": "76714407be4ae150877b58160fcd6b0be973856d1000d8adddd2dd129f4de2ff",
    "od_external_measure_compat.py": "2e3ed1f24757603e944755f503d46e6c1736c8fc13ba0267c5a7b4b48c50f26c",
    "external_disjoint.py": "6898654d31d6aa36d54bb4d8089c68ab099c2bff8fe9653938e5f26c591eb447",
}

CHANNELS = ("exact_field", "exact_field_np", "exact_stream", "exact_stream_np",
            "shingle", "stream_shingle")
INSUFFICIENT_ALPHA = 24
MAX_UNIT_BYTES = 64 * 1024 * 1024

# Near-duplicate closure parameters (deterministic, documented in reports).
NEARDUP_JACCARD = 0.8
SKETCH_K = 16          # bottom-k uint64 shingle values per unit
SKETCH_DF_CAP = 200    # skip sketch values seen in > cap units (boilerplate)
MAX_CANDIDATE_PAIRS = 2_000_000

VERDICT_PASS = "PASS__OD_DISJOINT_SCREEN_ONLY_NO_USE_AUTHORIZED"
VERDICT_BLOCKED = "BLOCKED__STOP_FOR_LEAD_RULING"
VERDICT_REVIEW = "REVIEW_REQUIRED__STOP_FOR_LEAD_RULING"


class PinFailure(AssertionError):
    pass


def require(cond, msg):
    if not cond:
        raise PinFailure(msg)


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dumps(obj, **kwargs):
    """JSON serialization defaulting to ensure_ascii=False (raw UTF-8) per
    lead directive 2026-12-27: every package JSON writer must not emit \\u
    escapes (C++ \\u decoding is not Unicode-safe)."""
    kwargs.setdefault("ensure_ascii", False)
    return json.dumps(obj, **kwargs)


def sha_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verified_file(path, expected_sha, what):
    path = Path(path)
    require(path.exists(), f"{what} absent: {path}")
    actual = sha_file(path)
    require(actual == expected_sha,
            f"{what} sha mismatch: got {actual} pinned {expected_sha}")
    return path


# ---------------------------------------------------------------------------
# Input type/mode closure + output-directory safety + atomic publication
# (lead P0-PUBLISH-HARDENING-RULING-2026-12-27.md, sha c163e86d…, findings
# 1/3/4). Additive: verified_file above is unchanged for legacy callers.
# ---------------------------------------------------------------------------

def require_private_file_meta(path, what, expect_mode=0o600):
    """lstat-based type/mode closure for private data/evidence files
    (hardening ruling finding 1): reject symlinks, require a regular file,
    require the exact expected mode. Does not follow symlinks, reads no
    content."""
    path = Path(path)
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        raise PinFailure(f"{what} absent: {path}")
    require(not stat.S_ISLNK(st.st_mode), f"{what} is a symlink: {path}")
    require(stat.S_ISREG(st.st_mode), f"{what} is not a regular file: {path}")
    mode = stat.S_IMODE(st.st_mode)
    require(mode == expect_mode,
            f"{what} mode {oct(mode)} != expected {oct(expect_mode)}: {path}")
    return st


def verified_private_file(path, expected_sha, what, expect_mode=0o600):
    """Fail-closed private data/evidence input verification (hardening
    ruling finding 1): lstat type/mode closure BEFORE reading, then
    SHA-256. Private 0600 requirements are enforced exactly."""
    require_private_file_meta(path, what, expect_mode=expect_mode)
    return verified_file(path, expected_sha, what)


def verified_source_file(path, expected_sha, what):
    """Source-code input policy (hardening ruling finding 1): lstat regular
    non-symlink file, not group/other-writable, then SHA-256. This declared
    source-mode policy never weakens private 0600 requirements."""
    path = Path(path)
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        raise PinFailure(f"{what} absent: {path}")
    require(not stat.S_ISLNK(st.st_mode), f"{what} is a symlink: {path}")
    require(stat.S_ISREG(st.st_mode), f"{what} is not a regular file: {path}")
    mode = stat.S_IMODE(st.st_mode)
    require(mode & 0o022 == 0,
            f"{what} source mode {oct(mode)} is group/other-writable: {path}")
    return verified_file(path, expected_sha, what)


def check_no_symlink_ancestors(path, what):
    """lstat every existing ancestor of path up to the filesystem root;
    reject symlink or non-directory ancestors (hardening ruling finding 3).
    Not-yet-existing components are skipped (created later, safely)."""
    path = Path(path).absolute()
    for ancestor in (path, *path.parents):
        try:
            st = os.lstat(ancestor)
        except FileNotFoundError:
            continue
        require(not stat.S_ISLNK(st.st_mode),
                f"{what}: symlink ancestor {ancestor}")
        require(stat.S_ISDIR(st.st_mode),
                f"{what}: non-directory ancestor {ancestor}")


def safe_fresh_output_dir(path, what):
    """Output-directory safety (hardening ruling finding 3): the directory
    must be ABSENT (fresh); lstat-reject final/parent symlinks and unsafe
    ancestors; create with mkdir(mode=0o700) — never chmod a pre-existing
    directory; verify the created directory by lstat."""
    path = Path(path)
    try:
        os.lstat(path)
        raise PinFailure(f"{what}: output directory already exists: {path}")
    except FileNotFoundError:
        pass
    check_no_symlink_ancestors(path.parent, what)
    try:
        path.mkdir(mode=0o700)
    except OSError as exc:
        raise PinFailure(f"{what}: cannot create fresh output dir {path}: {exc}")
    st = os.lstat(path)
    require(stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode),
            f"{what}: created path is not a real directory: {path}")
    require(stat.S_IMODE(st.st_mode) == 0o700,
            f"{what}: created dir mode {oct(stat.S_IMODE(st.st_mode))} != 0700")
    return path


def atomic_publish_dir(staging, final, what):
    """Atomic publication (hardening ruling finding 4): final must be
    absent, staging a real 0700 non-symlink directory on the same
    filesystem; rename atomically; post-rename lstat verification. Never
    overwrites an existing path."""
    staging = Path(staging)
    final = Path(final)
    try:
        os.lstat(final)
        raise PinFailure(f"{what}: final directory already exists: {final}")
    except FileNotFoundError:
        pass
    check_no_symlink_ancestors(final.parent, what)
    st = os.lstat(staging)
    require(stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode),
            f"{what}: staging is not a real directory: {staging}")
    require(stat.S_IMODE(st.st_mode) == 0o700,
            f"{what}: staging mode != 0700: {staging}")
    require(os.lstat(staging).st_dev == os.lstat(final.parent).st_dev,
            f"{what}: staging and final parent on different filesystems")
    os.rename(staging, final)
    st = os.lstat(final)
    require(stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode),
            f"{what}: published dir is not a real directory: {final}")
    require(stat.S_IMODE(st.st_mode) == 0o700,
            f"{what}: published dir mode != 0700: {final}")
    return final


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_pinned_screen_modules():
    """Load the pinned OD screen modules from THIS worktree, SHA-verified.
    Source-mode policy (hardening ruling finding 1): lstat regular
    non-symlink, not group/other-writable, then SHA."""
    for name, expected in MODULE_SHA256.items():
        verified_source_file(OD_MEASURE / name, expected, f"module {name}")
    measure = load_module("nl1_od_measure_compat",
                          OD_MEASURE / "od_external_measure_compat.py")
    external = load_module("nl1_od_external", OD_MEASURE / "external_disjoint.py")
    return measure, external


def git_state(wt: Path):
    head = subprocess.run(["git", "-C", str(wt), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(wt), "status", "--porcelain"],
                           capture_output=True, text=True).stdout.strip()
    return {"head": head, "clean": dirty == ""}


def write_exclusive(path, data: bytes) -> str:
    """Immutable-name write: fails if the path exists. Mode 0600."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    return sha_bytes(data)


def write_json_exclusive(path, obj) -> str:
    # ensure_ascii=False (raw UTF-8) per lead directive 2026-12-27: the C++
    # side's \u decoding is not Unicode-safe, so interchange JSON must never
    # carry \u escapes. ASCII-only content is byte-identical either way.
    data = (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    return write_exclusive(path, data)


def mode_of(path) -> str:
    return oct(stat.S_IMODE(os.lstat(path).st_mode))


def iter_lf_lines(data: bytes):
    """Yield lines from bytes with binary file-iteration semantics: splits
    ONLY on b"\\n". U+2028/U+2029 inside JSON string values are valid and
    must not split records (str.splitlines() would; rig-jsonl-lint forbids
    it). Safe replacement per lead DATA-RULING-2026-12-27."""
    import io
    for line in io.BytesIO(data):
        yield line


def permission_census(root: Path):
    """Aggregate permission census (counts only) under a root."""
    dirs = files = symlinks = other = 0
    bad_dir_modes = Counter()
    bad_file_modes = Counter()
    for dirpath, dirnames, filenames in os.walk(root):
        st = os.lstat(dirpath)
        if stat.S_ISLNK(st.st_mode):
            symlinks += 1
            continue
        if stat.S_ISDIR(st.st_mode):
            dirs += 1
            if stat.S_IMODE(st.st_mode) != 0o700:
                bad_dir_modes[mode_of(dirpath)] += 1
        else:
            other += 1
        for name in filenames:
            p = Path(dirpath) / name
            st = os.lstat(p)
            if stat.S_ISLNK(st.st_mode):
                symlinks += 1
            elif stat.S_ISREG(st.st_mode):
                files += 1
                if stat.S_IMODE(st.st_mode) != 0o600:
                    bad_file_modes[mode_of(p)] += 1
            else:
                other += 1
    return {
        "dirs": dirs, "regular_files": files, "symlinks": symlinks,
        "other_types": other,
        "dirs_not_0700": dict(bad_dir_modes),
        "files_not_0600": dict(bad_file_modes),
    }


# ---------------------------------------------------------------------------
# OD reference index — VERBATIM channel semantics from the accepted wrapper
# (logs/pod-corpora-pmc-cc0-5g-od-screen.py sha 4d81423e…): build_od,
# od_row_fields, text_values, match_fields. Do not modify channel logic.
# ---------------------------------------------------------------------------

def text_values(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from text_values(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from text_values(child)


def od_row_fields(row, measure):
    state, instructions, option_lines, _ = measure.row_parts(row)
    base = [state, instructions, *option_lines]
    extra = [*text_values(row.get("state")), *text_values(row.get("question"))]
    targets = [*text_values({key: row.get(key) for key in
                            ("expected", "labels", "trap_answer")})]
    return base, extra, targets


def load_od_rows():
    # Private data file: lstat type/mode closure (0600) before reading
    # (hardening ruling finding 1).
    verified_private_file(OD_PATH, OD_SHA256, "od reference", expect_mode=0o600)
    rows = []
    with OD_PATH.open("rb") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    require(len(rows) == OD_ROWS, f"OD rows {len(rows)} != {OD_ROWS}")
    return rows


def build_od(measure, external, rows, empty_norm_fix=False):
    """OD denial index. empty_norm_fix=True (lead DATA-RULING-2026-12-27, P0
    quarantine build): degenerate empty normalization is fixed uniformly on
    the index side — fields/streams whose normalized form is empty are NOT
    added, so h128('') can never match. Default False preserves the verbatim
    accepted-wrapper semantics (PMC replay comparability at c76f596)."""
    index = external._ODIndex(rows, external.GENERIC_MAX)
    od = {
        "exact_fields": set(), "exact_fields_np": set(),
        "exact_streams": set(), "exact_streams_np": set(),
        "text_shingles": set(index.shingles),
        "stream_shingles": set(index.stream_shingles),
    }
    for row in rows:
        base, extra, targets = od_row_fields(row, measure)
        for text in [*base, *extra, *targets]:
            if not text:
                continue
            n = measure.norm(text)
            np = external._norm_no_punct(text)
            if n or not empty_norm_fix:
                od["exact_fields"].add(measure.h128(n))
            if np or not empty_norm_fix:
                od["exact_fields_np"].add(measure.h128(np))
            od["text_shingles"].update(
                measure._token_shingles(measure.tokenize(text)))
        stream = "\n".join([*base, *targets])
        sn = measure.norm(stream)
        snp = external._norm_no_punct(stream)
        if sn or not empty_norm_fix:
            od["exact_streams"].add(measure.h128(sn))
        if snp or not empty_norm_fix:
            od["exact_streams_np"].add(measure.h128(snp))
        od["stream_shingles"].update(
            measure._token_shingles(measure.tokenize(stream)))
    return od


def match_fields(fields, measure, external, od, empty_norm_fix=False):
    """VERBATIM six-channel match (prior wrapper) with optional
    empty_norm_fix=True (lead DATA-RULING-2026-12-27): on the candidate side,
    fields/streams whose normalized form is empty are skipped, so they cannot
    match h128(''). Nonempty short matches are NOT waived. Default False
    preserves the verbatim accepted-wrapper semantics."""
    matches = set()
    for text in fields:
        n = measure.norm(text)
        if (n or not empty_norm_fix) and measure.h128(n) in od["exact_fields"]:
            matches.add("exact_field")
        np = external._norm_no_punct(text)
        if (np or not empty_norm_fix) and measure.h128(np) in od["exact_fields_np"]:
            matches.add("exact_field_np")
    stream = "\n".join(fields)
    sn = measure.norm(stream)
    if (sn or not empty_norm_fix) and measure.h128(sn) in od["exact_streams"]:
        matches.add("exact_stream")
    snp = external._norm_no_punct(stream)
    if (snp or not empty_norm_fix) and measure.h128(snp) in od["exact_streams_np"]:
        matches.add("exact_stream_np")
    text_shingles = set()
    for text in fields:
        text_shingles.update(measure._token_shingles(measure.tokenize(text)))
    if text_shingles & od["text_shingles"]:
        matches.add("shingle")
    stream_tokens = measure.tokenize(stream)
    if set(measure._token_shingles(stream_tokens)) & od["stream_shingles"]:
        matches.add("stream_shingle")
    alpha = sum(token.isalpha() for token in stream_tokens)
    return matches, alpha


def shingle_pairs(tokens, measure):
    """Yield (hex, uint64) for each 12-token isalpha shingle.

    hex is byte-identical to measure._token_shingles output (verified by
    unit test); uint64 is the first 8 digest bytes, used ONLY for the
    near-duplicate sketch (never for channel matching).
    """
    words = [t for t in tokens if t.isalpha()]
    width = 12
    for start in range(len(words) - width + 1):
        digest = hashlib.blake2b(
            " ".join(words[start:start + width]).encode("utf-8"),
            digest_size=16).digest()
        yield digest.hex(), int.from_bytes(digest[:8], "big")


# ---------------------------------------------------------------------------
# Exact / near-duplicate transitive closure
# ---------------------------------------------------------------------------

class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x):
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def bottom_k(values, k=SKETCH_K):
    """Deterministic bottom-k sketch of uint64 shingle values."""
    import heapq
    return heapq.nsmallest(k, values)


def candidate_pairs(sketches, df_cap=SKETCH_DF_CAP,
                    max_pairs=MAX_CANDIDATE_PAIRS):
    """Candidate near-dup pairs from bottom-k sketch inverted index.

    sketches: list per unit of sorted uint64 sketch values.
    Returns (pairs, stats) with aggregate-only stats. Pairs are emitted in
    deterministic order (sorted) and capped at max_pairs (truncation is
    recorded in stats and reported as a gap).
    """
    index = defaultdict(set)
    for uid, sketch in enumerate(sketches):
        for value in set(sketch):
            index[value].add(uid)
    df = Counter({v: len(lst) for v, lst in index.items()})
    skipped_values = sum(1 for v, c in df.items() if c > df_cap)
    pairs = set()
    truncated = False
    for value in sorted(index):
        lst = sorted(index[value])
        if len(lst) > df_cap:
            continue
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                a, b = lst[i], lst[j]
                pairs.add((a, b) if a < b else (b, a))
                if len(pairs) > max_pairs:
                    truncated = True
                    break
            if truncated:
                break
        if truncated:
            break
    ordered = sorted(pairs)[:max_pairs]
    stats = {
        "sketch_values_indexed": len(index),
        "sketch_values_skipped_df_cap": skipped_values,
        "candidate_pairs": len(ordered),
        "candidate_pairs_truncated": truncated,
        "df_cap": df_cap,
        "max_pairs_cap": max_pairs,
    }
    return ordered, stats


def jaccard(set_a, set_b):
    if not set_a or not set_b:
        return 0.0
    inter = len(set_a & set_b)
    return inter / (len(set_a) + len(set_b) - inter)


def rss_bytes():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    return 0


def memory_guard(limit=7 * 1024 ** 3):
    rss = rss_bytes()
    if rss > limit:
        raise PinFailure(f"memory guard tripped: rss {rss} > limit {limit}")


def closure_clusters(n_units, content_hashes, sketches, shingle_set_fn,
                     jaccard_threshold=NEARDUP_JACCARD, sizes=None,
                     df_cap=SKETCH_DF_CAP, max_pairs=MAX_CANDIDATE_PAIRS,
                     cache_max_units=1200, max_jaccard_evals=400000):
    """Union-find over exact-dup (content hash) + near-dup (Jaccard) edges.

    shingle_set_fn(uid) -> set of uint64 stream shingles (called only for
    candidate units; bounded cache, deterministic recompute on eviction).
    sizes (optional): per-unit distinct shingle counts; enables the rigorous
    size filter (Jaccard >= t implies min/max size ratio >= t), which skips
    pairs that cannot reach the threshold without computing anything.
    Returns (uf, stats) with aggregate-only stats.
    """
    uf = UnionFind(n_units)
    by_hash = defaultdict(list)
    for uid, h in enumerate(content_hashes):
        by_hash[h].append(uid)
    exact_clusters = sum(1 for lst in by_hash.values() if len(lst) > 1)
    exact_edges = 0
    for lst in by_hash.values():
        for other in lst[1:]:
            uf.union(lst[0], other)
            exact_edges += 1
    pairs, cand_stats = candidate_pairs(sketches, df_cap=df_cap,
                                        max_pairs=max_pairs)
    cache = {}

    def shingles(uid):
        s = cache.get(uid)
        if s is None:
            if len(cache) >= cache_max_units:
                cache.clear()  # bounded memory; deterministic recompute
            s = shingle_set_fn(uid)
            cache[uid] = s
        return s

    near_edges = 0
    evaluated = 0
    size_filtered = 0
    cache_peak = 0
    for a, b in pairs:
        if uf.find(a) == uf.find(b):
            continue
        if sizes is not None:
            sa, sb = sizes[a], sizes[b]
            if sa == 0 or sb == 0:
                size_filtered += 1
                continue
            if min(sa, sb) / max(sa, sb) < jaccard_threshold:
                size_filtered += 1
                continue
        if evaluated >= max_jaccard_evals:
            raise PinFailure(
                f"jaccard evaluation cap {max_jaccard_evals} exceeded "
                f"(candidate pairs {len(pairs)}); fail-closed GAP")
        evaluated += 1
        if jaccard(shingles(a), shingles(b)) >= jaccard_threshold:
            uf.union(a, b)
            near_edges += 1
        cache_peak = max(cache_peak, len(cache))
    cluster_sizes = Counter()
    for uid in range(n_units):
        cluster_sizes[uf.find(uid)] += 1
    stats = {
        "exact_dup_clusters": exact_clusters,
        "exact_dup_edges": exact_edges,
        "near_dup_edges": near_edges,
        "candidate_pairs_evaluated": evaluated,
        "candidate_pairs_size_filtered": size_filtered,
        "jaccard_threshold": jaccard_threshold,
        "jaccard_evaluation_cap": max_jaccard_evals,
        "shingle_cache_max_units": cache_max_units,
        "units_with_cached_shingles_peak": cache_peak,
        "cluster_count": len(cluster_sizes),
        "largest_cluster_units": max(cluster_sizes.values()) if cluster_sizes else 0,
        "multi_unit_clusters": sum(1 for c in cluster_sizes.values() if c > 1),
        **cand_stats,
    }
    return uf, stats


def propagate_matches(uf, direct_matches):
    """Transitive closure: any cluster containing a direct match flags all.

    direct_matches: dict uid -> set(channels).
    Returns (flagged_direct, flagged_transitive_only, cluster_stats).
    """
    cluster_has_match = defaultdict(bool)
    for uid in direct_matches:
        cluster_has_match[uf.find(uid)] = True
    flagged_direct = set(direct_matches)
    flagged_transitive = set()
    matched_clusters = set()
    for uid in range(uf.n if hasattr(uf, "n") else len(uf.parent)):
        root = uf.find(uid)
        if cluster_has_match.get(root):
            matched_clusters.add(root)
            if uid not in flagged_direct:
                flagged_transitive.add(uid)
    stats = {
        "clusters_with_direct_match": len(matched_clusters),
        "units_flagged_direct": len(flagged_direct),
        "units_flagged_transitive_only": len(flagged_transitive),
    }
    return flagged_direct, flagged_transitive, stats


def verdict_for(matched_units, insufficient, unreadable, complete):
    if matched_units:
        return VERDICT_BLOCKED
    if insufficient or unreadable or not complete:
        return VERDICT_REVIEW
    return VERDICT_PASS


# ---------------------------------------------------------------------------
# Positive controls (control universe only; never mixed into real counts)
# ---------------------------------------------------------------------------

_CONTROL_WORDS = (
    "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima "
    "mike november oscar papa quebec romeo sierra tango uniform victor whiskey "
    "xray yankee zulu amber basil cedar daisy ember fern garnet hazel iris "
    "jasper kvetch lotus maple nutmeg olive pebble quince rusty sage topaz "
    "umber violet willow xenon yarrow zephyr".split())


def _salad(rng, n_words):
    return " ".join(rng.choice(_CONTROL_WORDS) for _ in range(n_words))


def _edit_middle_word(text, nonce="qqzxw"):
    """Replace the middle alphabetic word; breaks exact hashes and all
    12-token shingle windows spanning that word."""
    import re
    matches = list(re.finditer(r"[A-Za-z]+", text))
    require(matches, "control edit: no alphabetic word")
    mid = matches[len(matches) // 2]
    return text[:mid.start()] + nonce + text[mid.end():]


def _unit_from_fields(fields, measure, external, od, empty_norm_fix=False):
    """In-memory control unit: direct channels, alpha, sketch, shingle set."""
    stream = "\n".join(fields)
    matches, alpha = match_fields(fields, measure, external, od,
                                 empty_norm_fix=empty_norm_fix)
    tokens = measure.tokenize(stream)
    hexset = set()
    u64s = []
    for hexv, u64 in shingle_pairs(tokens, measure):
        hexset.add(hexv)
        u64s.append(u64)
    return {
        "fields": fields,
        "stream": stream,
        "content_hash": sha_bytes(stream.encode("utf-8")),
        "direct": matches,
        "alpha": alpha,
        "shingle_hex": hexset,
        "shingle_u64": set(u64s),
        "sketch": bottom_k(u64s),
    }


def run_positive_controls(measure, external, od, od_rows, empty_norm_fix=False):
    """All controls run on a synthetic control universe, separate from the
    real input scan. Returns aggregate-only results (booleans + counts)."""
    import random
    results = {}

    # Control 1: known-OD overlap detected on all six channels (verbatim
    # prior-wrapper control).
    examined = 0
    control_row = None
    for row in od_rows:
        examined += 1
        base, _, targets = od_row_fields(row, measure)
        matches, _ = match_fields([*base, *targets], measure, external, od,
                                  empty_norm_fix=empty_norm_fix)
        if set(CHANNELS).issubset(matches):
            control_row = (base, targets)
            break
    require(control_row is not None,
            "no OD positive control triggered every channel")
    results["six_channel_od_control"] = {
        "detected_all_six_channels": True,
        "control_rows_examined": examined,
    }

    # Control 2: short-evidence (alpha < 24) detection.
    _, short_alpha = match_fields(["x", "y"], measure, external, od,
                                  empty_norm_fix=empty_norm_fix)
    require(short_alpha < INSUFFICIENT_ALPHA, "short evidence control failed")
    results["short_evidence_control"] = {"detected": True}

    # Control 3: exact-duplicate closure (identical bytes cluster and are
    # treated identically).
    base, targets = control_row
    doc = "\n".join([*base, *targets])
    u1 = _unit_from_fields([doc], measure, external, od,
                           empty_norm_fix=empty_norm_fix)
    u2 = _unit_from_fields([doc], measure, external, od,
                           empty_norm_fix=empty_norm_fix)
    require(u1["direct"] and u1["direct"] == u2["direct"],
            "exact-dup control: identical units must match identically")
    uf, _ = closure_clusters(
        2, [u1["content_hash"], u2["content_hash"]],
        [u1["sketch"], u2["sketch"]],
        lambda uid: (u1 if uid == 0 else u2)["shingle_u64"])
    require(uf.find(0) == uf.find(1), "exact-dup control: no cluster formed")
    results["exact_dup_closure_control"] = {
        "cluster_formed": True,
        "identical_channel_verdicts": True,
    }

    # Control 4: near-duplicate TRANSITIVE closure. Unit A contains an OD
    # field verbatim (direct match); unit B is a near-duplicate of A whose
    # OD field is edited so B matches NO channel directly; closure must
    # still flag B transitively. Unit C is an unrelated negative control.
    chosen = None
    for row in od_rows:
        base, _, _ = od_row_fields(row, measure)
        for field in base:
            words = [t for t in measure.tokenize(field) if t.isalpha()]
            if 12 <= len(words) <= 23:
                chosen = field
                break
        if chosen:
            break
    require(chosen is not None, "near-dup control: no suitable OD field")
    edited = _edit_middle_word(chosen)
    seeds_tried = 0
    control4 = None
    for seed in range(1000):
        seeds_tried += 1
        rng = random.Random(20261227 + seed)
        p1 = _salad(rng, 200)
        p2 = _salad(rng, 200)
        a = _unit_from_fields([p1, chosen, p2], measure, external, od,
                              empty_norm_fix=empty_norm_fix)
        b = _unit_from_fields([p1, edited, p2], measure, external, od,
                              empty_norm_fix=empty_norm_fix)
        if not a["direct"]:
            continue
        if b["direct"]:
            continue
        jac = jaccard(a["shingle_u64"], b["shingle_u64"])
        if jac < NEARDUP_JACCARD:
            continue
        c = _unit_from_fields([_salad(rng, 200), _salad(rng, 200)],
                              measure, external, od,
                              empty_norm_fix=empty_norm_fix)
        if c["direct"]:
            continue
        control4 = (a, b, c, jac)
        break
    require(control4 is not None, "near-dup control: construction failed")
    a, b, c, jac = control4
    units = [a, b, c]
    uf, cstats = closure_clusters(
        3, [u["content_hash"] for u in units],
        [u["sketch"] for u in units],
        lambda uid: units[uid]["shingle_u64"])
    require(uf.find(0) == uf.find(1), "near-dup control: A/B not clustered")
    require(uf.find(0) != uf.find(2), "near-dup control: negative control clustered")
    direct = {0: a["direct"]}
    flagged_direct, flagged_transitive, _ = propagate_matches(uf, direct)
    require(1 in flagged_transitive and 1 not in flagged_direct,
            "near-dup control: B not flagged transitively")
    require(2 not in flagged_direct and 2 not in flagged_transitive,
            "near-dup control: negative control flagged")
    results["near_dup_transitive_closure_control"] = {
        "direct_match_unit_flagged": True,
        "near_dup_partner_flagged_transitively": True,
        "partner_direct_channels_empty": True,
        "negative_control_unflagged": True,
        "measured_pair_jaccard": round(jac, 4),
        "construction_seeds_tried": seeds_tried,
    }

    # Control 5: near-dup detection mechanics at several similarity levels
    # (synthetic-only pairs; measures sketch recall + threshold behavior).
    rng = random.Random(777)
    base_words = [_salad(rng, 1) for _ in range(400)]
    base_text = " ".join(base_words)

    def variant(n_edits):
        words = list(base_words)
        for i in range(n_edits):
            words[(i * 37 + 11) % len(words)] = "qqzxw"
        return " ".join(words)

    s_unit = _unit_from_fields([base_text], measure, external, od,
                               empty_norm_fix=empty_norm_fix)
    levels = {}
    for name, n_edits in (("jaccard_1_edit", 1), ("jaccard_5_edits", 5),
                          ("jaccard_40_edits", 40)):
        v = _unit_from_fields([variant(n_edits)], measure, external, od,
                              empty_norm_fix=empty_norm_fix)
        jac = jaccard(s_unit["shingle_u64"], v["shingle_u64"])
        units = [s_unit, v]
        uf, _ = closure_clusters(
            2, [u["content_hash"] for u in units],
            [u["sketch"] for u in units],
            lambda uid: units[uid]["shingle_u64"])
        levels[name] = {
            "measured_jaccard": round(jac, 4),
            "clustered": uf.find(0) == uf.find(1),
            "expected_clustered": jac >= NEARDUP_JACCARD,
        }
    for name, entry in levels.items():
        require(entry["clustered"] == entry["expected_clustered"],
                f"near-dup mechanics control failed at {name}")
    results["near_dup_mechanics_control"] = levels
    return results


def run_empty_norm_fix_controls(measure, external, od_rows):
    """Positive controls for the degenerate empty-normalization fix (lead
    DATA-RULING-2026-12-27, P0 quarantine build). Aggregate-only.

    Proves: (1) the unfixed index really contained the degenerate h128('')
    entry (characterization of the defect); (2) punctuation/whitespace-only
    candidate fields matched under the unfixed semantics but do NOT match
    under the fix (both sides fixed uniformly); (3) nonempty short exact
    matches are NOT waived — a verbatim OD field of 1..11 alpha tokens still
    matches under the fix; (4) the six-channel OD control still fires under
    the fix; (5) short-evidence detection is unchanged."""
    od_unfixed = build_od(measure, external, od_rows, empty_norm_fix=False)
    od_fixed = build_od(measure, external, od_rows, empty_norm_fix=True)
    h_empty = measure.h128("")
    degenerate_present_unfixed = (h_empty in od_unfixed["exact_fields_np"]
                                  or h_empty in od_unfixed["exact_fields"])
    degenerate_absent_fixed = (h_empty not in od_fixed["exact_fields_np"]
                               and h_empty not in od_fixed["exact_fields"]
                               and h_empty not in od_fixed["exact_streams_np"]
                               and h_empty not in od_fixed["exact_streams"])
    require(degenerate_present_unfixed,
            "empty-norm control: unfixed index lacks h128('') (defect not reproduced)")
    require(degenerate_absent_fixed,
            "empty-norm control: fixed index still contains h128('')")

    # (2) degenerate candidates: matched unfixed, clean under fix
    degenerate_fields = ["—", "***", "   ", "…"]
    m_unfixed, _ = match_fields(degenerate_fields, measure, external,
                                od_unfixed, empty_norm_fix=False)
    m_fixed, _ = match_fields(degenerate_fields, measure, external,
                              od_fixed, empty_norm_fix=True)
    require(m_unfixed, "empty-norm control: degenerate fields did not match unfixed")
    require(not m_fixed, "empty-norm control: degenerate fields still match under fix")

    # (3) nonempty short match is NOT waived: verbatim OD field, 1..11 alpha tokens
    short_field = None
    for row in od_rows:
        base, _, _ = od_row_fields(row, measure)
        for field in base:
            words = [t for t in measure.tokenize(field) if t.isalpha()]
            if 1 <= len(words) <= 11 and measure.norm(field) and \
                    external._norm_no_punct(field):
                short_field = field
                break
        if short_field is not None:
            break
    require(short_field is not None, "empty-norm control: no short OD field found")
    m_short, _ = match_fields([short_field], measure, external, od_fixed,
                              empty_norm_fix=True)
    require(m_short, "empty-norm control: nonempty short match was waived under fix")

    # (4) six-channel OD control still fires under the fix
    examined = 0
    six_ok = False
    for row in od_rows:
        examined += 1
        base, _, targets = od_row_fields(row, measure)
        matches, _ = match_fields([*base, *targets], measure, external,
                                  od_fixed, empty_norm_fix=True)
        if set(CHANNELS).issubset(matches):
            six_ok = True
            break
    require(six_ok, "empty-norm control: six-channel OD control failed under fix")

    # (5) short-evidence detection unchanged
    _, short_alpha = match_fields(["x", "y"], measure, external, od_fixed,
                                 empty_norm_fix=True)
    require(short_alpha < INSUFFICIENT_ALPHA,
            "empty-norm control: short-evidence detection changed")
    return {
        "degenerate_h128_empty_present_unfixed": degenerate_present_unfixed,
        "degenerate_h128_empty_absent_fixed": degenerate_absent_fixed,
        "degenerate_candidates_matched_unfixed": sorted(m_unfixed),
        "degenerate_candidates_matched_fixed": sorted(m_fixed),
        "nonempty_short_match_still_detected_under_fix": sorted(m_short),
        "six_channel_control_under_fix": six_ok,
        "six_channel_control_rows_examined": examined,
        "short_evidence_control_under_fix": True,
    }
