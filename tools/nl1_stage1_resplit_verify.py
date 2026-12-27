#!/usr/bin/env python3
"""tools/nl1_stage1_resplit_verify.py — INDEPENDENT verification of the
NL1 Stage-1 near-duplicate-free resplit (Workstream B).

Separate script, separate code paths from the grouping tool and pack
producer (own normalization, own shingle/MinHash implementation with an
independent third LSH table, own rolling hash with a brute-force
self-test). Fail-closed: any blocking check failure yields overall
ISSUES (exit 2); results are preserved, never retried.

Checks (preregistration section 6):
  1. config + all input/artifact pins re-verified (sha256 recompute)
  2. assignment integrity + full source-group disjointness
  3. exact-raw cross-split disjointness (full scan)
  4. exact-NFC cross-split disjointness (independent full rescan)
  5. exact token/len row disjointness per arm (row-links full scan,
     both builds) + cross-arm assignment consistency + build-a/build-b
     row-links byte identity
  6. near-duplicate cross-split absence at the declared threshold
     (J >= 0.80): independent third LSH table over independently
     recomputed shingles (full scan); every cross-split candidate
     exact-verified; max cross-split J reported; every C3 edge in the
     grouping report re-verified (J >= 0.80, intra-split, same group)
  7. deterministic order: build-a == build-b byte identity (all files,
     both arms; report.json compared on its deterministic subset —
     generated_utc/elapsed_s removed — per the repo
     test_double_build_byte_identity convention, since wall-clock fields
     physically cannot be byte-identical across runs); row-links src
     ordinals non-decreasing per split; shard row ranges contiguous and
     complete
  8. pins/perms: dirs 0700 / files 0600 under the evidence root; shard
     dir bytes <= max_pack_bytes (recomputed)
  9. controls from artifacts: proven pair same group+split; negative
     control pairs in different groups; OD screen report verdict and
     tool pins; OD reference sha unchanged (eval-only)
 10. supplemental NON-BLOCKING: per arm full-scan sliding-window
     rolling-hash (mod 2^64) distinct cross-split shared window-hash
     counts at W=64 and W=256 over all valid row tokens of build-a
     (rolling hash self-tested against brute force before use)

Usage:
  python3 tools/nl1_stage1_resplit_verify.py --config C --config-sha256 S \
      [--jobs 24] [--skip-supplemental]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
import time
import unicodedata
from datetime import datetime, timezone
from itertools import combinations
from multiprocessing import Pool

import numpy as np

# ---------------------------------------------------------------------------
# Predeclared constants (declared metric parameters; code independent)
# ---------------------------------------------------------------------------
WORD_RE = re.compile(r"[a-z0-9]+")
SHINGLE_W = 5
J_THRESHOLD = 0.80
P_PRIME = (1 << 31) - 1
H31_MASK = 0x7FFFFFFF
N_PERMS = 128
BANDS = 16
ROWS_PER_BAND = 8
VERIFY_PERM_SEED_FMT = "nl1-stage1-resplit-verify-v1/table2/perm{i}"
PROVEN_PAIR = (52943, 46442)
NEGCTRL_FMT = "nl1-stage1-neardup-v2/negctrl/{k}"
NEGCTRL_COUNT = 20
NEGCTRL_J_MAX = 0.5
T_SEQ = 4096
ROLL_B = 0x9E3779B97F4A7C15
SUPPLEMENTAL_WIDTHS = (64, 256)
FORBIDDEN_CHARS = ("\x01", "\x02", "\x03")

SCHEMA = "nl1-stage1-resplit-verify-v1"


class VerifyError(RuntimeError):
    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Independent fingerprint code (own implementation of the declared metric)
# ---------------------------------------------------------------------------

def v_words(text: str) -> list[str]:
    return WORD_RE.findall(unicodedata.normalize("NFC", text).lower())


def v_shingles_id64(words: list[str]) -> np.ndarray:
    if len(words) < SHINGLE_W:
        return np.zeros(0, dtype=np.uint64)
    out = np.empty(len(words) - SHINGLE_W + 1, dtype=np.uint64)
    for i in range(out.size):
        gram = " ".join(words[i:i + SHINGLE_W])
        out[i] = int.from_bytes(
            hashlib.sha256(gram.encode("utf-8")).digest()[:8], "little")
    return np.unique(out)


def v_perm_coeffs(i: int) -> tuple[int, int]:
    seed = hashlib.sha256(VERIFY_PERM_SEED_FMT.format(i=i).encode("utf-8")).digest()
    a = (int.from_bytes(seed[:8], "little") | 1) % P_PRIME
    if a == 0:
        a = 1
    return a, int.from_bytes(seed[8:16], "little") % P_PRIME


def v_signatures(id64: np.ndarray) -> np.ndarray:
    """Independent third-table MinHash signatures, shape (N_PERMS,) uint32."""
    if id64.size == 0:
        return np.zeros(N_PERMS, dtype=np.uint32)
    h = (id64 & np.uint64(H31_MASK)).astype(np.uint64)
    sig = np.empty(N_PERMS, dtype=np.uint64)
    for i in range(N_PERMS):
        a, b = v_perm_coeffs(i)
        sig[i] = ((h * np.uint64(a) + np.uint64(b)) % np.uint64(P_PRIME)).min()
    return sig.astype(np.uint32)


def v_band_keys(sig: np.ndarray) -> list[tuple]:
    return [(k, tuple(int(v) for v in sig[k * ROWS_PER_BAND:(k + 1) * ROWS_PER_BAND]))
            for k in range(BANDS)]


def v_jaccard(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return 0.0
    inter = np.intersect1d(a, b, assume_unique=True).size
    union = a.size + b.size - inter
    return inter / union if union else 0.0


def _v_verify_source(rec: dict) -> bytes:
    path = rec["path"]
    try:
        st = os.lstat(path)
    except OSError:
        raise VerifyError("UNREADABLE", path)
    if stat.S_ISLNK(st.st_mode):
        raise VerifyError("SYMLINK", path)
    if not stat.S_ISREG(st.st_mode):
        raise VerifyError("NOT_REGULAR", path)
    if st.st_size != rec["bytes"]:
        raise VerifyError("SIZE_MISMATCH", path)
    with open(path, "rb") as fh:
        raw = fh.read()
    if sha256_bytes(raw) != rec["sha256"]:
        raise VerifyError("SHA_MISMATCH", path)
    return raw


_VW = {}


def _v_init(records_bytes: bytes):
    _VW["records"] = json.loads(records_bytes)


def _v_scan_one(ordinal: int) -> tuple:
    """Full independent rescan of one source: NFC sha + verify-table sigs."""
    rec = _VW["records"][ordinal]
    raw = _v_verify_source(rec)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise VerifyError("UTF8_DECODE", rec["path"])
    for ch in FORBIDDEN_CHARS:
        if ch in text:
            raise VerifyError("FORBIDDEN_CHAR", rec["path"])
    nfc = unicodedata.normalize("NFC", text)
    nfc_sha = sha256_bytes(nfc.encode("utf-8"))
    id64 = v_shingles_id64(v_words(text))
    sig = v_signatures(id64)
    return ordinal, nfc_sha, int(id64.size), sig.tobytes()


# ---------------------------------------------------------------------------
# Rolling hash (supplemental scan), self-tested against brute force
# ---------------------------------------------------------------------------

def _mod_inverse_2_64(b: int) -> int:
    inv = b
    for _ in range(6):
        inv = (inv * (2 - b * inv)) & ((1 << 64) - 1)
    return inv


def _powers(base: int, n: int) -> np.ndarray:
    """powers[m] = base^m mod 2^64 for m in [0, n) (wraparound uint64)."""
    out = np.empty(n, dtype=np.uint64)
    if n == 0:
        return out
    out[0] = 1
    if n > 1:
        np.cumprod(np.full(n - 1, np.uint64(base), dtype=np.uint64),
                   out=out[1:])
    return out


def iter_window_hash_blocks(tokens: np.ndarray, width: int,
                            block: int = 1 << 23):
    """Yields (start, h_block) for sliding window starts in [0, L-width].

    h(i) = sum_{j<width} tokens[i+j] * B^(width-1-j) mod 2^64.
    Blocks are stateless: for a block starting at a, with local slice
    U[m] = tokens[a+m] and local prefix S'[k] = sum_{m<=k} U[m]*inv_b^m,
    the identity h(a+k) = (S'[k+width-1] - S'[k-1]) * B^(width-1+k)
    holds exactly (the a-dependence cancels because inv_b^m = inv_b^(a+m)
    * B^a). Working memory is O(block + width). All arithmetic wraps
    mod 2^64 (uint64 two's complement), matching the brute-force reference.
    """
    L = tokens.size
    n_win = L - width + 1
    if n_win <= 0:
        return
    inv_b = _mod_inverse_2_64(ROLL_B)
    b_w1 = pow(ROLL_B, width - 1, 1 << 64)
    a = 0
    while a < n_win:
        b = min(a + block, n_win)
        n = b - a
        sl = tokens[a : b + width - 1]
        q = sl.astype(np.uint64) * _powers(inv_b, sl.size)
        s = np.cumsum(q)
        del q, sl
        diff = s[width - 1 : width - 1 + n] - np.concatenate(
            (np.zeros(1, dtype=np.uint64), s[: n - 1]))
        del s
        h = diff * _powers(ROLL_B, n)
        h *= np.uint64(b_w1)
        del diff
        yield a, h
        a = b


def rolling_window_hashes(tokens: np.ndarray, width: int,
                          block: int = 1 << 23) -> np.ndarray:
    """Full sliding-window hash array (convenience wrapper; tests)."""
    parts = [h for _a, h in iter_window_hash_blocks(tokens, width, block)]
    if not parts:
        return np.zeros(0, dtype=np.uint64)
    return np.concatenate(parts)


def rolling_window_hashes_brute(tokens: list[int], width: int) -> list[int]:
    mask64 = (1 << 64) - 1
    out = []
    for i in range(len(tokens) - width + 1):
        h = 0
        for j in range(width):
            h = (h * ROLL_B + tokens[i + j]) & mask64
        out.append(h)
    return out


def self_test_rolling_hash() -> bool:
    """Brute-force comparison, exercising MULTI-BLOCK paths (tiny block
    size) as well as the default block size."""
    tokens = [((i * 7 + 3) % 65536) for i in range(600)]
    arr = np.array(tokens, dtype=np.uint16)
    for w in (64, 256):
        slow = rolling_window_hashes_brute(tokens, w)
        for block in (7, 1 << 23):
            fast = rolling_window_hashes(arr, w, block=block)
            if fast.size != len(slow):
                return False
            if any(int(a) != b for a, b in zip(fast.tolist(), slow)):
                return False
    return True


def sorted_unique_inplace(h: np.ndarray) -> np.ndarray:
    """In-place sort + dedup of a uint64 array (bounded extra memory)."""
    h.sort()
    if h.size == 0:
        return h
    keep = np.empty(h.size, dtype=bool)
    keep[0] = True
    np.not_equal(h[1:], h[:-1], out=keep[1:])
    return h[keep]


def sorted_intersect_count(a: np.ndarray, b: np.ndarray,
                           chunk: int = 1 << 26) -> int:
    """Count of common values of two sorted-unique uint64 arrays, computed
    in chunks (bounded extra memory)."""
    if a.size == 0 or b.size == 0:
        return 0
    total = 0
    for i in range(0, a.size, chunk):
        c = a[i : i + chunk]
        idx = np.searchsorted(b, c, side="left")
        np.clip(idx, 0, b.size - 1, out=idx)
        total += int(np.count_nonzero(b[idx] == c))
    return total


# ---------------------------------------------------------------------------
# Pack reading (independent of producer code)
# ---------------------------------------------------------------------------

def read_split_valid_tokens(pack_dir: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Returns (concatenated valid tokens uint16 in row order, row lens
    int64) read directly from shard binaries in shard order."""
    shard_dirs = sorted(d for d in os.listdir(pack_dir)
                        if d.startswith(f"{split}-shard-"))
    all_tokens = []
    all_lens = []
    for sd in shard_dirs:
        d = os.path.join(pack_dir, sd)
        toks = np.fromfile(os.path.join(d, f"{split}_tokens.bin"),
                           dtype=np.uint16)
        lens = np.fromfile(os.path.join(d, f"{split}_len.bin"),
                           dtype=np.int32).astype(np.int64)
        n_rows = lens.size
        if toks.size != n_rows * T_SEQ:
            raise VerifyError("PACK_SHAPE", sd)
        grid = toks.reshape(n_rows, T_SEQ)
        valid = np.arange(T_SEQ)[None, :] < lens[:, None]
        all_tokens.append(grid[valid])
        all_lens.append(lens)
    if not all_tokens:
        return np.zeros(0, dtype=np.uint16), np.zeros(0, dtype=np.int64)
    return np.concatenate(all_tokens), np.concatenate(all_lens)


def invalid_window_starts(lens: np.ndarray, total: int, width: int) -> np.ndarray:
    """Boolean mask over window starts [0, total-width]: True where the
    window would cross a row boundary."""
    n_win = total - width + 1
    if n_win <= 0:
        return np.zeros(0, dtype=bool)
    bad = np.zeros(n_win, dtype=bool)
    ends = np.cumsum(lens)
    for e in ends[:-1]:  # last row end == total, no crossing after it
        lo = max(0, int(e) - width + 1)
        hi = min(int(e), n_win)
        if hi > lo:
            bad[lo:hi] = True
    return bad


# ---------------------------------------------------------------------------
# Main verifier
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    t0 = time.time()
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--config-sha256", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--skip-supplemental", action="store_true")
    args = ap.parse_args(argv)

    checks: list[dict] = []

    def check(name: str, ok: bool, detail) -> bool:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        return bool(ok)

    if sha256_file(args.config) != args.config_sha256:
        print(json.dumps({"error": "CONFIG_SHA_MISMATCH"}), file=sys.stderr)
        return 2
    cfg = json.loads(open(args.config, "r", encoding="utf-8").read())

    # ---- 1. pins ------------------------------------------------------------
    pin_details = {}
    pins_ok = True
    for name, spec in cfg["pins"].items():
        actual = sha256_file(spec["path"])
        ok = actual == spec["sha256"]
        pins_ok = pins_ok and ok
        pin_details[name] = {"path": spec["path"], "expected": spec["sha256"],
                             "actual": actual, "ok": ok}
    check("pins_reverified", pins_ok, pin_details)
    if not pins_ok:
        return _finish(args, checks, t0, "ISSUES")

    manifest_records = [json.loads(l) for l in
                        open(cfg["pins"]["manifest"]["path"], "r",
                             encoding="utf-8") if l.strip()]
    n = len(manifest_records)

    # ---- 2. assignment integrity + group disjointness -----------------------
    assign = [json.loads(l) for l in
              open(cfg["pins"]["assignment"]["path"], "r", encoding="utf-8")
              if l.strip()]
    a_ok = len(assign) == n
    group_split: dict[int, str] = {}
    split_of = [""] * n
    group_of = [0] * n
    for i, rec in enumerate(assign):
        if rec.get("ordinal") != i or rec.get("src_sha256") != manifest_records[i]["sha256"]:
            a_ok = False
            break
        if rec.get("split") not in ("train", "val"):
            a_ok = False
            break
        g = rec.get("group")
        if not isinstance(g, int) or g < 0:
            a_ok = False
            break
        if g in group_split and group_split[g] != rec["split"]:
            a_ok = False
            break
        group_split[g] = rec["split"]
        split_of[i] = rec["split"]
        group_of[i] = g
    check("assignment_integrity", a_ok,
          {"records": len(assign), "manifest_records": n})

    # full source-group disjointness: no group spans splits (re-derived)
    gset: dict[int, set] = {}
    for i in range(n):
        gset.setdefault(group_of[i], set()).add(split_of[i])
    group_disjoint = all(len(s) == 1 for s in gset.values())
    check("source_group_disjointness", group_disjoint and a_ok,
          {"groups": len(gset),
           "groups_spanning_splits": sum(1 for s in gset.values() if len(s) > 1)})

    # ---- 3. exact-raw disjointness ------------------------------------------
    raw_splits: dict[str, set] = {}
    for i, rec in enumerate(manifest_records):
        raw_splits.setdefault(rec["sha256"], set()).add(split_of[i])
    raw_cross = sum(1 for s in raw_splits.values() if len(s) > 1)
    check("exact_raw_disjointness", raw_cross == 0,
          {"distinct_src_sha256": len(raw_splits), "cross_split_keys": raw_cross})

    # ---- 4/6. independent full rescan: NFC sha + verify-table signatures ----
    records_bytes = json.dumps(manifest_records).encode("utf-8")
    nfc_shas = [None] * n
    sigs = np.zeros((n, N_PERMS), dtype=np.uint32)
    n_shingles = [0] * n
    with Pool(processes=args.jobs, initializer=_v_init,
              initargs=(records_bytes,)) as pool:
        for ordinal, nfc_sha, ns, sig_bytes in pool.imap(
                _v_scan_one, range(n), chunksize=8):
            nfc_shas[ordinal] = nfc_sha
            n_shingles[ordinal] = ns
            sigs[ordinal] = np.frombuffer(sig_bytes, dtype=np.uint32)
    if any(s is None for s in nfc_shas):
        check("independent_rescan_complete", False, "incomplete")
        return _finish(args, checks, t0, "ISSUES")
    check("independent_rescan_complete", True,
          {"documents": n, "insufficient_evidence_lt_5_words":
           sum(1 for c in n_shingles if c == 0)})

    nfc_splits: dict[str, set] = {}
    for i, s in enumerate(nfc_shas):
        nfc_splits.setdefault(s, set()).add(split_of[i])
    nfc_cross = sum(1 for s in nfc_splits.values() if len(s) > 1)
    check("exact_nfc_disjointness", nfc_cross == 0,
          {"distinct_nfc_sha256": len(nfc_splits), "cross_split_keys": nfc_cross})

    # ---- 6. near-dup cross-split absence (independent third table) ----------
    band_index: dict[tuple, list[int]] = {}
    for i in range(n):
        for key in v_band_keys(sigs[i]):
            band_index.setdefault(key, []).append(i)
    max_bucket = max((len(v) for v in band_index.values()), default=0)
    cand_pairs: set[tuple[int, int]] = set()
    for members in band_index.values():
        if len(members) < 2:
            continue
        for a, b in combinations(members, 2):
            cand_pairs.add((a, b) if a < b else (b, a))
    cross_cands = [(a, b) for a, b in cand_pairs if split_of[a] != split_of[b]]
    intra_cands = len(cand_pairs) - len(cross_cands)

    id64_cache: dict[int, np.ndarray] = {}

    def id64_of(ordinal: int) -> np.ndarray:
        if ordinal not in id64_cache:
            raw = _v_verify_source(manifest_records[ordinal])
            text = raw.decode("utf-8")
            id64_cache[ordinal] = v_shingles_id64(v_words(text))
        return id64_cache[ordinal]

    max_cross_j = 0.0
    cross_j_ge_threshold = 0
    for a, b in cross_cands:
        j = v_jaccard(id64_of(a), id64_of(b))
        if j > max_cross_j:
            max_cross_j = j
        if j >= J_THRESHOLD:
            cross_j_ge_threshold += 1
    recall_per_table_080 = 1 - (1 - 0.80 ** ROWS_PER_BAND) ** BANDS
    check("neardup_cross_split_absence", cross_j_ge_threshold == 0, {
        "independent_table": VERIFY_PERM_SEED_FMT,
        "candidate_pairs_total": len(cand_pairs),
        "cross_split_candidates": len(cross_cands),
        "intra_split_candidates": intra_cands,
        "max_band_bucket": max_bucket,
        "max_cross_split_jaccard": max_cross_j,
        "cross_split_pairs_at_or_above_0.80": cross_j_ge_threshold,
        "declared_threshold": J_THRESHOLD,
        "theoretical_recall": {
            "verify_table_at_0.80": recall_per_table_080,
            "missed_by_all_3_tables_at_0.80":
                (1 - recall_per_table_080) ** 3,
            "note": ("build-time grouping used 2 tables (recall "
                     "1-(1-J^8)^32 combined); this independent third "
                     "table adds an independent candidate generation "
                     "path; residual per-pair miss probability at "
                     "J=0.80 across all three tables is "
                     "(1-0.9474)^3 ~ 1.5e-4, at J>=0.85 < 2.4e-7; "
                     "empirical recall measured by the preregistered "
                     "controls in the grouping report"),
        },
    })

    # re-verify every C3 edge listed in the grouping report
    edges_path = cfg["pins"]["neardup_edges"]["path"]
    edges = [json.loads(l) for l in open(edges_path, "r", encoding="utf-8")
             if l.strip()]
    edge_ok = True
    edge_detail = {"edges": len(edges), "bad": []}
    for e in edges:
        a, b = e["a"], e["b"]
        j = v_jaccard(id64_of(a), id64_of(b))
        if (j < J_THRESHOLD or abs(j - e["jaccard"]) > 1e-12
                or split_of[a] != split_of[b] or group_of[a] != group_of[b]
                or e["a_sha256"] != manifest_records[a]["sha256"]
                or e["b_sha256"] != manifest_records[b]["sha256"]):
            edge_ok = False
            edge_detail["bad"].append({"a": a, "b": b, "j": j})
    check("grouping_report_edges_reverified", edge_ok, edge_detail)

    # ---- 5. exact token/len row disjointness per arm -------------------------
    row_check = {}
    rows_ok = True
    for arm in ("nl1", "incumbent"):
        for build in ("build-a", "build-b"):
            pack_dir = cfg["packs"][arm][build]
            per_split = {}
            for split in ("train", "val"):
                links_path = os.path.join(pack_dir, f"row-links-{split}.jsonl")
                keys = set()
                srcs = []
                if os.path.exists(links_path):
                    with open(links_path, "r", encoding="utf-8") as fh:
                        for line in fh:
                            if not line.strip():
                                continue
                            rec = json.loads(line)
                            keys.add((rec["row_sha256"], rec["len"]))
                            srcs.append(rec["src"])
                            # cross-arm assignment consistency
                            if split != split_of[rec["src"]]:
                                rows_ok = False
                            if rec.get("group") != group_of[rec["src"]]:
                                rows_ok = False
                per_split[split] = (keys, srcs)
            shared = per_split["train"][0] & per_split["val"][0]
            # deterministic order: src ordinals non-decreasing within split
            order_ok = all(
                per_split[s][1][i] <= per_split[s][1][i + 1]
                for s in ("train", "val")
                for i in range(len(per_split[s][1]) - 1))
            row_check[f"{arm}/{build}"] = {
                "train_rows": len(per_split["train"][0]),
                "val_rows": len(per_split["val"][0]),
                "shared_row_keys_cross_split": len(shared),
                "src_order_nondecreasing": order_ok,
            }
            if shared or not order_ok:
                rows_ok = False
    # build-a vs build-b row-links byte identity
    for arm in ("nl1", "incumbent"):
        for split in ("train", "val"):
            pa = os.path.join(cfg["packs"][arm]["build-a"], f"row-links-{split}.jsonl")
            pb = os.path.join(cfg["packs"][arm]["build-b"], f"row-links-{split}.jsonl")
            same = (os.path.exists(pa) == os.path.exists(pb)
                    and (not os.path.exists(pa)
                         or sha256_file(pa) == sha256_file(pb)))
            row_check[f"{arm}/row-links-{split}-ab-identity"] = same
            if not same:
                rows_ok = False
    check("exact_row_disjointness_and_order", rows_ok, row_check)

    # ---- 7. deterministic order: build-a == build-b byte identity ----------
    def dir_file_shas(root: str) -> dict[str, str]:
        out = {}
        for dirpath, _dirnames, filenames in os.walk(root):
            for f in filenames:
                p = os.path.join(dirpath, f)
                out[os.path.relpath(p, root)] = sha256_file(p)
        return out

    bb_ok = True
    bb_detail = {}
    for arm in ("nl1", "incumbent"):
        da = cfg["packs"][arm]["build-a"]
        db = cfg["packs"][arm]["build-b"]
        sa = dir_file_shas(da)
        sb = dir_file_shas(db)
        # report.json carries wall-clock metadata (generated_utc,
        # elapsed_s) that physically cannot be byte-identical across two
        # runs; per the established repo convention
        # (tools/test_nl1_stage1_lm_pack.py test_double_build_byte_identity)
        # it is compared on its deterministic subset (both keys removed).
        # Every other file is compared byte-wise.
        differing = sorted(k for k in set(sa) | set(sb)
                           if sa.get(k) != sb.get(k))
        non_report = [k for k in differing if k != "report.json"]
        report_det_equal = None
        if "report.json" in sa and "report.json" in sb:
            ra = json.loads(open(os.path.join(da, "report.json"),
                                 "r", encoding="utf-8").read())
            rb = json.loads(open(os.path.join(db, "report.json"),
                                 "r", encoding="utf-8").read())
            for k in ("generated_utc", "elapsed_s"):
                ra.pop(k, None)
                rb.pop(k, None)
            report_det_equal = (ra == rb)
        same = (set(sa) == set(sb) and not non_report
                and report_det_equal is not False)
        bb_detail[arm] = {
            "files_a": len(sa), "files_b": len(sb),
            "byte_identical_except_report_wallclock": same,
            "differing_files": differing,
            "non_report_differing": non_report,
            "report_deterministic_subset_equal": report_det_equal,
            "convention": ("report.json compared on deterministic subset "
                           "(generated_utc/elapsed_s removed) per repo "
                           "test_double_build_byte_identity convention; all "
                           "other files byte-wise"),
        }
        if not same:
            bb_ok = False
    check("double_build_byte_identity", bb_ok, bb_detail)

    # shard contiguity + completeness from row-links
    shard_ok = True
    shard_detail = {}
    for arm in ("nl1", "incumbent"):
        pack_dir = cfg["packs"][arm]["build-a"]
        for split in ("train", "val"):
            links_path = os.path.join(pack_dir, f"row-links-{split}.jsonl")
            expect_row = 0
            expect_shard_row: dict[int, int] = {}
            ok = True
            if os.path.exists(links_path):
                with open(links_path, "r", encoding="utf-8") as fh:
                    for line in fh:
                        if not line.strip():
                            continue
                        rec = json.loads(line)
                        if rec["row"] != expect_row:
                            ok = False
                            break
                        shard = rec["shard"]
                        if rec["row_in_shard"] != expect_shard_row.get(shard, 0):
                            ok = False
                            break
                        expect_shard_row[shard] = rec["row_in_shard"] + 1
                        expect_row += 1
            shard_detail[f"{arm}/{split}"] = {"rows": expect_row, "contiguous": ok}
            if not ok:
                shard_ok = False
    check("shard_contiguity", shard_ok, shard_detail)

    # ---- 8. perms + shard caps ------------------------------------------------
    perm_ok = True
    perm_bad = []
    ev_root = cfg["evidence_root"]
    for dirpath, dirnames, filenames in os.walk(ev_root):
        st = os.lstat(dirpath)
        if stat.S_ISLNK(st.st_mode) or (st.st_mode & 0o777) != 0o700:
            perm_ok = False
            perm_bad.append({"path": dirpath, "mode": oct(st.st_mode & 0o777)})
        for f in filenames:
            p = os.path.join(dirpath, f)
            st = os.lstat(p)
            if stat.S_ISLNK(st.st_mode) or (st.st_mode & 0o777) != 0o600:
                perm_ok = False
                perm_bad.append({"path": p, "mode": oct(st.st_mode & 0o777)})
    max_pack = cfg.get("max_pack_bytes", 768 * 1024 * 1024)
    cap_ok = True
    cap_detail = {}
    for arm in ("nl1", "incumbent"):
        for build in ("build-a", "build-b"):
            pack_dir = cfg["packs"][arm][build]
            for d in sorted(os.listdir(pack_dir)):
                full = os.path.join(pack_dir, d)
                if not os.path.isdir(full):
                    continue
                total = sum(os.path.getsize(os.path.join(full, f))
                            for f in os.listdir(full))
                if total > max_pack:
                    cap_ok = False
                cap_detail[f"{arm}/{build}/{d}"] = total
    check("permissions_0700_0600", perm_ok, {"bad": perm_bad[:20]})
    check("shard_caps", cap_ok, {"max_pack_bytes": max_pack,
                                 "shards": cap_detail})

    # ---- 9. controls from artifacts -------------------------------------------
    pa, pb = PROVEN_PAIR
    p0_ok = (group_of[pa] == group_of[pb] and split_of[pa] == split_of[pb])
    check("control_proven_pair", p0_ok,
          {"ordinals": [pa, pb], "same_group": group_of[pa] == group_of[pb],
           "split": split_of[pa]})

    neg_ok = True
    neg_detail = []
    k = 0
    found = 0
    while found < NEGCTRL_COUNT:
        digest = hashlib.sha256(NEGCTRL_FMT.format(k=k).encode("utf-8")).digest()
        a = int.from_bytes(digest[:4], "little") % n
        b = int.from_bytes(digest[4:8], "little") % n
        k += 1
        if a == b:
            continue
        j = v_jaccard(id64_of(a), id64_of(b))
        if j >= NEGCTRL_J_MAX:
            continue
        found += 1
        ok = group_of[a] != group_of[b]
        neg_detail.append({"ordinals": [a, b], "jaccard": j,
                           "different_groups": ok})
        if not ok:
            neg_ok = False
    check("control_negative_pairs", neg_ok, {"controls": neg_detail})

    od_report = json.loads(open(cfg["pins"]["od_screen_report"]["path"],
                                 "r", encoding="utf-8").read())
    od_ok = (od_report.get("verdict") ==
             "PASS__OD_DISJOINT_SCREEN_ONLY_NO_USE_AUTHORIZED"
             and od_report.get("scan_complete") is True
             and od_report.get("units_scanned") == n
             and od_report.get("total_flagged_units") == 0)
    check("od_screen_verdict", od_ok,
          {"verdict": od_report.get("verdict"),
           "scan_complete": od_report.get("scan_complete"),
           "units_scanned": od_report.get("units_scanned"),
           "total_flagged_units": od_report.get("total_flagged_units"),
           "tool": od_report.get("tool", {})})
    od_ref_actual = sha256_file(cfg["pins"]["od_reference"]["path"])
    check("od_reference_unchanged_eval_only",
          od_ref_actual == cfg["pins"]["od_reference"]["sha256"],
          {"actual": od_ref_actual})

    # ---- 10. supplemental window-hash prevalence (non-blocking) --------------
    # Free the large scan structures before the memory-bounded supplemental.
    del band_index, cand_pairs, sigs, id64_cache
    import gc
    gc.collect()
    supp = {"skipped": bool(args.skip_supplemental)}
    if not args.skip_supplemental:
        st_ok = self_test_rolling_hash()
        supp["rolling_hash_self_test"] = st_ok
        if not st_ok:
            check("supplemental_rolling_hash_self_test", False, "self-test failed")
            return _finish(args, checks, t0, "ISSUES")
        check("supplemental_rolling_hash_self_test", True,
              "brute-force match incl. multi-block paths")

        def split_unique_hashes(pack_dir: str, split: str, width: int):
            toks, lens = read_split_valid_tokens(pack_dir, split)
            total = int(lens.sum())
            bad = invalid_window_starts(lens, total, width)
            del lens
            parts = []
            for a, h in iter_window_hash_blocks(toks, width):
                parts.append(h[~bad[a : a + h.size]])
            del toks, bad
            h = (np.concatenate(parts) if parts
                 else np.zeros(0, dtype=np.uint64))
            del parts
            return sorted_unique_inplace(h)

        for arm in ("nl1", "incumbent"):
            pack_dir = cfg["packs"][arm]["build-a"]
            arm_supp = {}
            for width in SUPPLEMENTAL_WIDTHS:
                u_train = split_unique_hashes(pack_dir, "train", width)
                u_val = split_unique_hashes(pack_dir, "val", width)
                shared = sorted_intersect_count(u_train, u_val)
                arm_supp[f"W{width}"] = {
                    "train_distinct_windows": int(u_train.size),
                    "val_distinct_windows": int(u_val.size),
                    "distinct_shared_cross_split": shared,
                }
                del u_train, u_val
                gc.collect()
            supp[arm] = arm_supp
        supp["blocking"] = False
        supp["note"] = ("distinct sliding-window hash counts shared between "
                        "train and val over ALL valid row tokens of build-a; "
                        "informational prevalence of verbatim overlap below "
                        "the document-level declared threshold; the blocking "
                        "isolation unit is the document-level group; "
                        "chunked rolling hash with O(block) working memory")
    check("supplemental_window_prevalence_reported", True, supp)

    # ---- verdict ---------------------------------------------------------------
    blocking = [c for c in checks if c["check"] != "supplemental_window_prevalence_reported"]
    overall = "PASS" if all(c["ok"] for c in blocking) else "ISSUES"
    return _finish(args, checks, t0, overall)


def _finish(args, checks, t0, overall) -> int:
    report = {
        "schema": SCHEMA,
        "aggregate_only": True,
        "verdict": overall,
        "checks": checks,
        "elapsed_s": round(time.time() - t0, 1),
        "generated_utc": now_utc(),
        "verifier_sha256": sha256_file(os.path.abspath(__file__)),
    }
    out = args.out
    parent = os.path.dirname(os.path.abspath(out))
    os.makedirs(parent, mode=0o700, exist_ok=True)
    os.chmod(parent, 0o700)
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(json.dumps(report, indent=1, sort_keys=True).encode("utf-8"))
    os.chmod(out, 0o600)
    print(json.dumps({"mode": "verify", "verdict": overall,
                      "checks": len(checks),
                      "failed": [c["check"] for c in checks if not c["ok"]],
                      "out": out}))
    return 0 if overall == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
