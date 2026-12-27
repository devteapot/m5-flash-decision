#!/usr/bin/env python3
"""tools/nl1_stage2_containment_common.py — shared constants, helpers, exact
metrics, and scratch access for the WS-B2 PHASE 1 containment-aware
criterion-impact analysis (seat pod-nl1-containment).

Implements exactly the predeclared plan
`private/pod-nl1-containment-evidence/00-ANALYSIS-PLAN.md`.
CPU/host only. No OD access, no tokenizers, no packs, no GPU.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import unicodedata

import numpy as np

# ---------------------------------------------------------------------------
# Predeclared constants (mirror 00-ANALYSIS-PLAN.md exactly)
# ---------------------------------------------------------------------------
WORD_RE = re.compile(r"[a-z0-9]+")
SHINGLE_W = 5
GRAM_W = 64
P_PRIME = (1 << 31) - 1
H31_MASK = 0x7FFFFFFF
MH_TABLES = 2
MH_PERMS = 128
MH_SEED_FMT = "nl1-stage1-contain-v3/table{t}/perm{i}"
BANDINGS = ((8, 16), (4, 32))          # (rows_per_band, n_bands) per table
G1_BUCKET_CAP = 100_000
G1_PAIR_CAP = 20_000_000
C_PERMS = 8
C_SEED_FMT = "nl1-stage1-contain-v3/cperm{i}"
G2_VOTE_MIN = 3
G2_BUCKET_CAP = 5_000
G2_EVENT_CAP = 300_000_000
G3_BUCKET_CAP = 4_096
G3_EVENT_CAP = 200_000_000
G3_CHUNK = 20_000_000
ROLL_BASE = 0x9E3779B97F4A7C15
MASK64 = (1 << 64) - 1
SPAN_J_MAX = 0.80                      # span computed when J < this
SPAN_COV_MAX = 0.95                    # ... and max cov < this
GRID_TJ = (0.70, 0.75, 0.80)
GRID_TC = (0.75, 0.85, 0.90, 0.95)
GRID_TS = (64, 100, 150, 200, 300, 500)
TRAIN_BUCKET_MAX = 90
VAL_MIN, VAL_MAX = 0.08, 0.12
STOP_COMP_CAP = 500
STOP_VAL_LOSS_FRAC = 0.50
STOP_MOVED_FRAC = 0.05
STOP_EXCL_LOSS_FRAC = 0.02
FORBIDDEN_CHARS = ("\x01", "\x02", "\x03")
PROVEN_PAIRS = ((19407, 20671), (38495, 61809), (19425, 20667), (46442, 52943))
NEG_SEED_FMT = "nl1-stage1-contain-v3/negctrl/{k}"
NEG_COUNT = 20
POS_SEED_FMT = "nl1-stage1-contain-v3/posctrl/{kind}/{k}"
POSCTRL_MIN_WORDS = 3000
POSCTRL_REPLACEMENT = "zzqcontrol"

# Expected exact metrics for PROVEN_PAIRS, from the lead's independent
# reproduction `private/lead-nl1-data-review-v1/reproduced-pairs.jsonl`
# SHA256 50544ed55bef5f67b6de39aa1d1787433efdfe062045b1c86546e9be81770c97.
# cov_of[ordinal] = |A∩B| / |shingles(ordinal)|; blocks = top-5 maximal
# exact word block lengths (lead's longest_blocks output).
EXPECTED = {
    (19407, 20671): {
        "j": 0.5777820194693644, "inter": 6054,
        "words": {19407: 10444, 20671: 6197},
        "shingles": {19407: 10371, 20671: 6161},
        "cov_of": {19407: 0.5837431298814001, 20671: 0.9826326894984581},
        "blocks": (1479, 1184, 1031, 984, 696),
    },
    (38495, 61809): {
        "j": 0.7985751295336787, "inter": 1233,
        "words": {38495: 1421, 61809: 1436},
        "shingles": {38495: 1392, 61809: 1385},
        "cov_of": {38495: 0.8857758620689655, 61809: 0.8902527075812274},
        "blocks": (244, 179, 174, 136, 120),
    },
    (19425, 20667): {
        "j": 0.4397851212762494, "inter": 13508,
        "words": {19425: 37649, 20667: 22118},
        "shingles": {19425: 25943, 20667: 18280},
        "cov_of": {19425: 0.5206799522029064, 20667: 0.7389496717724289},
        "blocks": (853, 581, 559, 559, 467),
    },
    (46442, 52943): {
        "j": 0.9926900584795322, "inter": 1358,
        "words": {46442: 1369, 52943: 1369},
        "shingles": {46442: 1363, 52943: 1363},
        "cov_of": {46442: 0.9963316214233309, 52943: 0.9963316214233309},
        "blocks": (1346, 22, 5, 5, 5),
    },
}

SCHEMA = "nl1-stage2-containment-impact-v1"


class AnalysisError(RuntimeError):
    """Fail-closed error with a stable aggregate code."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code


# ---------------------------------------------------------------------------
# Small shared helpers (same conventions as WS-B tools)
# ---------------------------------------------------------------------------

def now_utc() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_exclusive(path: str, data: bytes, mode: int = 0o600) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
    except BaseException:
        try:
            os.unlink(path)
        except OSError:
            pass
        raise
    os.chmod(path, mode)


def fresh_dir(path: str) -> None:
    if os.path.lexists(path):
        raise AnalysisError("OUTPUT_EXISTS", path)
    parent = os.path.dirname(os.path.abspath(path))
    cur = parent
    while True:
        if os.path.lexists(cur):
            st = os.lstat(cur)
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                raise AnalysisError("UNSAFE_ANCESTOR", cur)
            break
        nxt = os.path.dirname(cur)
        if nxt == cur:
            break
        cur = nxt
    os.makedirs(path, mode=0o700, exist_ok=False)
    st = os.lstat(path)
    if not stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode):
        raise AnalysisError("OUTPUT_NOT_DIR", path)
    os.chmod(path, 0o700)


def load_manifest(path: str, expect_sha: str) -> list[dict]:
    actual = sha256_file(path)
    if actual != expect_sha:
        raise AnalysisError("MANIFEST_SHA_MISMATCH", f"got {actual} want {expect_sha}")
    records = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                for key in ("bytes", "path", "sha256"):
                    if key not in rec:
                        raise AnalysisError("MANIFEST_BAD_RECORD", key)
                records.append(rec)
    if not records:
        raise AnalysisError("MANIFEST_EMPTY")
    return records


def log_line(log_path: str, obj: dict) -> None:
    obj = dict(obj)
    obj["utc"] = now_utc()
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, sort_keys=True) + "\n")
    os.chmod(log_path, 0o600)


# ---------------------------------------------------------------------------
# Deterministic coefficient derivation
# ---------------------------------------------------------------------------

def perm_coeffs(seed: str) -> tuple[int, int]:
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    a = (int.from_bytes(digest[:8], "little") | 1) % P_PRIME
    if a == 0:
        a = 1
    b = int.from_bytes(digest[8:16], "little") % P_PRIME
    return a, b


def mh_coeffs() -> np.ndarray:
    """(MH_TABLES, MH_PERMS, 2) uint64."""
    out = np.zeros((MH_TABLES, MH_PERMS, 2), dtype=np.uint64)
    for t in range(MH_TABLES):
        for i in range(MH_PERMS):
            a, b = perm_coeffs(MH_SEED_FMT.format(t=t, i=i))
            out[t, i, 0] = a
            out[t, i, 1] = b
    return out


def cperm_coeffs() -> np.ndarray:
    """(C_PERMS, 2) uint64."""
    out = np.zeros((C_PERMS, 2), dtype=np.uint64)
    for i in range(C_PERMS):
        a, b = perm_coeffs(C_SEED_FMT.format(i=i))
        out[i, 0] = a
        out[i, 1] = b
    return out


# ---------------------------------------------------------------------------
# Text fingerprinting
# ---------------------------------------------------------------------------

def nfc_normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def words_of(nfc_text: str) -> list[str]:
    return WORD_RE.findall(nfc_text.lower())


def word_ids_of(words: list[str], cache: dict) -> np.ndarray:
    """Deterministic uint64 word ids: sha256(word)[:8] little-endian.
    cache is a pure memo (clearing it never changes results)."""
    out = np.empty(len(words), dtype=np.uint64)
    for i, w in enumerate(words):
        v = cache.get(w)
        if v is None:
            v = int.from_bytes(hashlib.sha256(w.encode("utf-8")).digest()[:8], "little")
            if len(cache) >= 1_000_000:
                cache.clear()
            cache[w] = v
        out[i] = v
    return out


def shingle_ids64(words: list[str]) -> np.ndarray:
    """Sorted unique id64 of distinct 5-word shingles."""
    if len(words) < SHINGLE_W:
        return np.zeros(0, dtype=np.uint64)
    n = len(words) - SHINGLE_W + 1
    ids = np.fromiter(
        (int.from_bytes(hashlib.sha256(" ".join(words[i:i + SHINGLE_W]).encode("utf-8")).digest()[:8], "little")
         for i in range(n)),
        dtype=np.uint64, count=n)
    return np.unique(ids)


def prefix_hashes(wids: np.ndarray) -> np.ndarray:
    """P[1..n] with P[i+1] = P[i]*B + w[i] (mod 2^64); P[0] = 0 implicit."""
    n = wids.size
    out = np.empty(n, dtype=np.uint64)
    p = 0
    B = ROLL_BASE
    M = MASK64
    vl = wids.tolist()
    for i in range(n):
        p = (p * B + vl[i]) & M
        out[i] = p
    return out


def window_hashes(P: np.ndarray, L: int, powB_L: int) -> np.ndarray:
    """Hashes of all length-L windows. P stores P[1..n]; window at i is
    P[i+L] - P[i]*B^L (mod 2^64)."""
    n = P.size
    if L <= 0 or L > n:
        return np.zeros(0, dtype=np.uint64)
    Pf = np.empty(n + 1, dtype=np.uint64)
    Pf[0] = 0
    Pf[1:] = P
    return Pf[L:] - Pf[:n - L + 1] * np.uint64(powB_L)


def window_hashes_pf(Pf: np.ndarray, n: int, L: int, powB_L: int) -> np.ndarray:
    """Same as window_hashes but with the leading-zero prefix prebuilt."""
    if L <= 0 or L > n:
        return np.zeros(0, dtype=np.uint64)
    return Pf[L:] - Pf[:n - L + 1] * np.uint64(powB_L)


def pow_base(L: int) -> int:
    """B^L mod 2^64."""
    return pow(ROLL_BASE, L, 1 << 64)


def gram_hashes64(P: np.ndarray) -> np.ndarray:
    """Sorted unique distinct 64-gram rolling hashes of a doc."""
    n = P.size
    if n < GRAM_W:
        return np.zeros(0, dtype=np.uint64)
    h = window_hashes(P, GRAM_W, pow_base(GRAM_W))
    return np.unique(h)


def minhash_signatures(h31: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """h31: uint64 array; coeffs: (T, P, 2). Returns uint32 (T, P)."""
    T, Pn = coeffs.shape[0], coeffs.shape[1]
    if h31.size == 0:
        return np.zeros((T, Pn), dtype=np.uint32)
    h = h31.astype(np.uint64)
    sigs = np.zeros((T, Pn), dtype=np.uint64)
    for t in range(T):
        a = coeffs[t, :, 0][:, None]
        b = coeffs[t, :, 1][:, None]
        vals = (h[None, :] * a + b) % np.uint64(P_PRIME)
        sigs[t] = vals.min(axis=1)
    return sigs.astype(np.uint32)


def verify_source(rec: dict) -> bytes:
    path = rec["path"]
    try:
        st = os.lstat(path)
    except OSError:
        raise AnalysisError("UNREADABLE", path)
    if stat.S_ISLNK(st.st_mode):
        raise AnalysisError("SYMLINK", path)
    if not stat.S_ISREG(st.st_mode):
        raise AnalysisError("NOT_REGULAR", path)
    if st.st_size != rec["bytes"]:
        raise AnalysisError("SIZE_MISMATCH", path)
    with open(path, "rb") as fh:
        raw = fh.read()
    if sha256_bytes(raw) != rec["sha256"]:
        raise AnalysisError("SHA_MISMATCH", path)
    return raw


def doc_text(rec: dict) -> str:
    raw = verify_source(rec)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise AnalysisError("UTF8_DECODE", rec["path"])
    for ch in FORBIDDEN_CHARS:
        if ch in text:
            raise AnalysisError("FORBIDDEN_CHAR", rec["path"])
    return text


# ---------------------------------------------------------------------------
# Exact pair metrics
# ---------------------------------------------------------------------------

def intersect_count(xa: np.ndarray, xb: np.ndarray) -> int:
    """|xa ∩ xb| for sorted-unique uint64 arrays."""
    if xa.size == 0 or xb.size == 0:
        return 0
    if xa.size > xb.size:
        xa, xb = xb, xa
    idx = np.searchsorted(xb, xa)
    ok = idx < xb.size
    idxc = np.minimum(idx, xb.size - 1)
    present = ok & (xb[idxc] == xa)
    return int(present.sum())


def pair_j_cov(na: int, nb: int, inter: int) -> tuple[float, float, float]:
    if na == 0 or nb == 0:
        return 0.0, 0.0, 0.0
    union = na + nb - inter
    j = inter / union if union else 0.0
    return j, inter / na, inter / nb


def _confirm_span(Pf_a: np.ndarray, w_a: np.ndarray,
                  Pf_b: np.ndarray, w_b: np.ndarray, powb, L: int) -> bool:
    """Direct word-id confirmation that a common block of length L exists."""
    na, nb = w_a.size, w_b.size
    ha = window_hashes_pf(Pf_a, na, L, powb(L))
    hb = window_hashes_pf(Pf_b, nb, L, powb(L))
    if ha.size == 0 or hb.size == 0:
        return False
    order = np.argsort(hb, kind="stable")
    hb_sorted = hb[order]
    pos = np.searchsorted(hb_sorted, ha)
    ok = pos < hb.size
    posc = np.minimum(pos, hb.size - 1)
    match = ok & (hb_sorted[posc] == ha)
    for i in np.nonzero(match)[0]:
        j = int(order[posc[i]])
        if np.array_equal(w_a[i:i + L], w_b[j:j + L]):
            return True
    return False


def longest_span(P_a: np.ndarray, w_a: np.ndarray,
                 P_b: np.ndarray, w_b: np.ndarray, powb) -> int:
    """Exact longest common contiguous word-block length.

    Binary search on L using rolling-hash window sets (hash equality has no
    false negatives); the reported length is confirmed by direct word-id
    comparison; on any inconsistency falls back to brute-force seed-and-extend.
    powb: callable L -> B^L mod 2^64.
    """
    la, lb = w_a.size, w_b.size
    if la == 0 or lb == 0:
        return 0
    Pf_a = np.empty(la + 1, dtype=np.uint64)
    Pf_a[0] = 0
    Pf_a[1:] = P_a
    Pf_b = np.empty(lb + 1, dtype=np.uint64)
    Pf_b[0] = 0
    Pf_b[1:] = P_b

    def exists(L: int) -> bool:
        if L <= 0:
            return True
        if L > la or L > lb:
            return False
        ha = window_hashes_pf(Pf_a, la, L, powb(L))
        hb = window_hashes_pf(Pf_b, lb, L, powb(L))
        if ha.size == 0 or hb.size == 0:
            return False
        # np.isin sorts its TEST argument: always pass the smaller array
        # as test_elements to minimize sort cost.
        if ha.size <= hb.size:
            return bool(np.isin(hb, ha).any())
        return bool(np.isin(ha, hb).any())

    lo, hi = 0, min(la, lb)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if exists(mid):
            lo = mid
        else:
            hi = mid - 1
    # direct confirmation (guard against rolling-hash collisions)
    L = lo
    attempts = 0
    while L > 0 and attempts < 8:
        if _confirm_span(Pf_a, w_a, Pf_b, w_b, powb, L):
            return L
        L -= 1
        attempts += 1
    if lo == 0:
        return 0
    return brute_longest_span(w_a, w_b)


def brute_longest_span(w_a: np.ndarray, w_b: np.ndarray) -> int:
    """Brute-force EXACT longest common contiguous block (1-word seeds +
    maximal-left skip + extend). Used for tests, controls, and as the
    fallback path. brute_top_blocks below keeps the lead's 5-word-seed
    semantics for block-list comparison."""
    la, lb = w_a.size, w_b.size
    if la == 0 or lb == 0:
        return 0
    seed = 1
    index: dict[bytes, list[int]] = {}
    wb = w_b.tobytes()
    wsize = w_b.dtype.itemsize
    for j in range(lb - seed + 1):
        key = wb[j * wsize:(j + seed) * wsize]
        index.setdefault(key, []).append(j)
    best = 0
    wa = w_a.tobytes()
    for i in range(la - seed + 1):
        key = wa[i * wsize:(i + seed) * wsize]
        for j in index.get(key, ()):
            if i and j and w_a[i - 1] == w_b[j - 1]:
                continue
            k = seed
            while i + k < la and j + k < lb and w_a[i + k] == w_b[j + k]:
                k += 1
            if k > best:
                best = k
    return best


def brute_top_blocks(w_a: np.ndarray, w_b: np.ndarray, limit: int = 5) -> list[int]:
    """Top maximal exact word block lengths (lead's longest_blocks semantics)."""
    la, lb = w_a.size, w_b.size
    seed = SHINGLE_W
    if la < seed or lb < seed:
        return []
    index: dict[bytes, list[int]] = {}
    wb = w_b.tobytes()
    wsize = w_b.dtype.itemsize
    for j in range(lb - seed + 1):
        key = wb[j * wsize:(j + seed) * wsize]
        index.setdefault(key, []).append(j)
    blocks = []
    wa = w_a.tobytes()
    for i in range(la - seed + 1):
        key = wa[i * wsize:(i + seed) * wsize]
        for j in index.get(key, ()):
            if i and j and w_a[i - 1] == w_b[j - 1]:
                continue
            k = seed
            while i + k < la and j + k < lb and w_a[i + k] == w_b[j + k]:
                k += 1
            blocks.append(k)
    blocks.sort(reverse=True)
    return blocks[:limit]


# ---------------------------------------------------------------------------
# Union-find
# ---------------------------------------------------------------------------

class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        root = x
        parent = self.parent
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


# ---------------------------------------------------------------------------
# Pair packing
# ---------------------------------------------------------------------------

def pack_pair(a, b):
    """Pack unordered pair of doc ordinals (< 2^32) into uint64."""
    a = np.asarray(a)
    b = np.asarray(b)
    lo = np.minimum(a, b).astype(np.uint64)
    hi = np.maximum(a, b).astype(np.uint64)
    return (lo << np.uint64(32)) | hi


def pack_pair_int(a: int, b: int) -> int:
    lo, hi = (a, b) if a < b else (b, a)
    return (lo << 32) | hi


# ---------------------------------------------------------------------------
# Scratch access
# ---------------------------------------------------------------------------

class Scratch:
    def __init__(self, path: str):
        self.path = path
        with open(os.path.join(path, "meta.json"), "r", encoding="utf-8") as fh:
            self.meta = json.load(fh)
        self.n = self.meta["n"]
        self.words_off = np.fromfile(os.path.join(path, "words.off"), dtype=np.int64)
        self.sh_off = np.fromfile(os.path.join(path, "shingles.off"), dtype=np.int64)
        self.g_off = np.fromfile(os.path.join(path, "grams64.off"), dtype=np.int64)
        self.words = np.memmap(os.path.join(path, "words.u64"), dtype=np.uint64, mode="r")
        self.prefix = np.memmap(os.path.join(path, "prefix.u64"), dtype=np.uint64, mode="r")
        self.shingles = np.memmap(os.path.join(path, "shingles.u64"), dtype=np.uint64, mode="r")
        self.grams = np.memmap(os.path.join(path, "grams64.u64"), dtype=np.uint64, mode="r")
        self.sigs = np.memmap(os.path.join(path, "sigs.u32"), dtype=np.uint32, mode="r")
        self.csigs = np.memmap(os.path.join(path, "csigs.u32"), dtype=np.uint32, mode="r")

    def words_of(self, o: int) -> np.ndarray:
        return np.asarray(self.words[self.words_off[o]:self.words_off[o + 1]])

    def prefix_of(self, o: int) -> np.ndarray:
        return np.asarray(self.prefix[self.words_off[o]:self.words_off[o + 1]])

    def shingles_of(self, o: int) -> np.ndarray:
        return np.asarray(self.shingles[self.sh_off[o]:self.sh_off[o + 1]])

    def grams_of(self, o: int) -> np.ndarray:
        return np.asarray(self.grams[self.g_off[o]:self.g_off[o + 1]])

    def sigs_matrix(self) -> np.ndarray:
        return np.asarray(self.sigs).reshape(self.n, MH_TABLES, MH_PERMS)

    def csigs_matrix(self) -> np.ndarray:
        return np.asarray(self.csigs).reshape(self.n, C_PERMS)
