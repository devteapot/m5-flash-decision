#!/usr/bin/env python3
"""tools/nl1_stage1_neardup_groups.py — deterministic document-level exact +
near-duplicate grouping and whole-group split assignment for the NL1 Stage-1
raw-LM packs (split rule `nl1-stage1-split-v2-groups`).

Implements Workstream B of private/lead-nl1-remediation-v1/PLAN.md and
HOLD-RULING required-item 3: the per-file hash-bucket rule
`nl1-stage1-split-v1` is proven leaky (PMC6962033.1/PMC6884198.1 near-dup
pair crossed splits); this tool regroups the FULL pinned corpus into
deterministic document-level groups and assigns whole groups to train/val.

Channels (all predeclared in the seat preregistration, fail-closed):
  C1 exact-raw      — identical manifest sha256
  C2 exact-normalized — identical sha256 of NFC-normalized UTF-8 text
  C3 near-duplicate — word 5-shingles (ASCII [a-z0-9]+ words on lowercased
                      NFC text), MinHash 2 tables x 128 perms over h31 =
                      id64 & 0x7fffffff with p = 2^31-1, LSH 16 bands x 8
                      rows per table, candidate pairs exact-verified with
                      true Jaccard on id64 sets, edge iff J >= 0.80
  C4 row-collision  — identical (sha256(uint16-LE valid chunk), len) rows
                      under EITHER pinned arm tokenizer (both arms unioned)
                      so exact token/len row disjointness holds by
                      construction in both arms

Groups = union-find components over all edges. group_id = min manifest
ordinal; group_key = sha256 of newline-joined sorted member src_sha256;
split: bucket = int(group_key[:8],16) % 100, < 90 -> train else val
(arm-independent; both arms get the IDENTICAL assignment).

Controls (predeclared, blocking): proven pair ordinals 52943/46442 must
group; synthetic in-memory positive controls at 10 edit levels x 2 seeds
measured-J-keyed recall; 20 deterministic real negative pairs (J < 0.5)
must stay separate; synthetic disjoint-vocab pair must not candidate.

Fail-closed throughout: any pin mismatch, unreadable/non-regular/symlink
source, size/sha mismatch, UTF-8 decode error, forbidden char, empty
encoding, NL1 UNK emission, cap violation (band bucket > 10000, row
bucket > 10000, candidate pairs > 50M), control failure, or val fraction
outside [8%, 12%] stops with a nonzero exit and a stable error code.
Outputs are created 0700/0600 with O_EXCL; existing paths are never
overwritten. Reports are aggregate-only plus ordinals/hashes (same
class as the producer's row-links); no source text is emitted.

Usage:
  python3 tools/nl1_stage1_neardup_groups.py \
    --manifest M --manifest-sha256 S --prereg P --prereg-sha256 PS \
    --nl1-vocab V --nl1-vocab-sha256 VS --nl1-module MP --nl1-module-sha256 MS \
    --inc-vocab IV --inc-vocab-sha256 IVS \
    --inc-module FMT FMTSHA --inc-module F1 F1SHA \
    --out-dir D [--jobs 24]
"""
from __future__ import annotations

import argparse
import array
import hashlib
import importlib.util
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
# Predeclared constants (mirror the seat preregistration exactly)
# ---------------------------------------------------------------------------
T_SEQ = 4096
PAD_ID = 0
SPLIT_RULE = "nl1-stage1-split-v2-groups"
TRAIN_BUCKET_MAX = 90
VAL_FRACTION_MIN = 0.08
VAL_FRACTION_MAX = 0.12
FORBIDDEN_CHARS = ("\x01", "\x02", "\x03")

WORD_RE = re.compile(r"[a-z0-9]+")
SHINGLE_W = 5
J_THRESHOLD = 0.80
P_PRIME = (1 << 31) - 1
H31_MASK = 0x7FFFFFFF
N_TABLES = 2
N_PERMS = 128
BANDS = 16
ROWS_PER_BAND = 8
PERM_SEED_FMT = "nl1-stage1-neardup-v2/table{t}/perm{i}"
BAND_BUCKET_CAP = 10000
ROW_BUCKET_CAP = 10000
CANDIDATE_PAIR_CAP = 50_000_000

PROVEN_PAIR = (52943, 46442)  # PMC6962033.1 / PMC6884198.1 (prereg section 4)
POSCTRL_SEED_FMT = "nl1-stage1-neardup-v2/posctrl/seed/{k}"
POSCTRL_EDIT_LEVELS = (1000, 500, 200, 100, 75, 50, 43, 40, 35, 30)
POSCTRL_MIN_WORDS = 2000
POSCTRL_REPLACEMENT = "zzqcontrol"
NEGCTRL_FMT = "nl1-stage1-neardup-v2/negctrl/{k}"
NEGCTRL_COUNT = 20
NEGCTRL_J_MAX = 0.5
N0_TEXT_A = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet "
             "kilo lima mike november oscar papa quebec romeo sierra tango")
N0_TEXT_B = ("xray yankee zulu wang vista union tango sierra romeo quebec "
             "pokemon alpha2 bravo2 charlie2 delta2 echo2 foxtrot2 golf2")

SCHEMA = "nl1-stage1-neardup-groups-v1"


class GroupError(RuntimeError):
    """Fail-closed grouping error with a stable aggregate code."""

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
        raise GroupError("OUTPUT_EXISTS", path)
    parent = os.path.dirname(os.path.abspath(path))
    cur = parent
    while True:
        if os.path.lexists(cur):
            st = os.lstat(cur)
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                raise GroupError("UNSAFE_ANCESTOR", cur)
            break
        nxt = os.path.dirname(cur)
        if nxt == cur:
            break
        cur = nxt
    os.makedirs(path, mode=0o700, exist_ok=False)
    st = os.lstat(path)
    if not stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode):
        raise GroupError("OUTPUT_NOT_DIR", path)
    os.chmod(path, 0o700)


def load_manifest(path: str, expect_sha: str) -> list[dict]:
    actual = sha256_file(path)
    if actual != expect_sha:
        raise GroupError("MANIFEST_SHA_MISMATCH", f"got {actual} want {expect_sha}")
    records = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                for key in ("bytes", "path", "sha256"):
                    if key not in rec:
                        raise GroupError("MANIFEST_BAD_RECORD", key)
                records.append(rec)
    if not records:
        raise GroupError("MANIFEST_EMPTY")
    return records


# ---------------------------------------------------------------------------
# Deterministic MinHash permutation coefficients
# ---------------------------------------------------------------------------

def perm_coeffs(table: int, i: int) -> tuple[int, int]:
    seed = hashlib.sha256(PERM_SEED_FMT.format(t=table, i=i).encode("utf-8")).digest()
    a = (int.from_bytes(seed[:8], "little") | 1) % P_PRIME
    if a == 0:
        a = 1
    b = int.from_bytes(seed[8:16], "little") % P_PRIME
    return a, b


def all_perm_coeffs() -> np.ndarray:
    """Returns uint64 array shape (N_TABLES, N_PERMS, 2) of (a, b)."""
    out = np.zeros((N_TABLES, N_PERMS, 2), dtype=np.uint64)
    for t in range(N_TABLES):
        for i in range(N_PERMS):
            a, b = perm_coeffs(t, i)
            out[t, i, 0] = a
            out[t, i, 1] = b
    return out


# ---------------------------------------------------------------------------
# Text fingerprinting (shared by workers and by in-memory controls)
# ---------------------------------------------------------------------------

def nfc_normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def words_of(nfc_text: str) -> list[str]:
    return WORD_RE.findall(nfc_text.lower())


def shingle_ids64(words: list[str]) -> np.ndarray:
    """Sorted unique id64 shingle array (uint64)."""
    if len(words) < SHINGLE_W:
        return np.zeros(0, dtype=np.uint64)
    grams = (" ".join(words[i:i + SHINGLE_W])
             for i in range(len(words) - SHINGLE_W + 1))
    ids = np.fromiter(
        (int.from_bytes(hashlib.sha256(g.encode("utf-8")).digest()[:8], "little")
         for g in grams),
        dtype=np.uint64, count=len(words) - SHINGLE_W + 1)
    return np.unique(ids)


def minhash_signatures(h31: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """h31: uint64 array of 31-bit shingle projections.
    coeffs: (N_TABLES, N_PERMS, 2). Returns uint32 array (N_TABLES, N_PERMS)."""
    if h31.size == 0:
        return np.zeros((N_TABLES, N_PERMS), dtype=np.uint32)
    h = h31.astype(np.uint64)
    sigs = np.zeros((N_TABLES, N_PERMS), dtype=np.uint64)
    for t in range(N_TABLES):
        a = coeffs[t, :, 0][:, None]          # (N_PERMS, 1)
        b = coeffs[t, :, 1][:, None]
        vals = (h[None, :] * a + b) % np.uint64(P_PRIME)   # (N_PERMS, n)
        sigs[t] = vals.min(axis=1)
    return sigs.astype(np.uint32)


def band_keys(sigs: np.ndarray) -> list[tuple]:
    """All (table, band, tuple-of-8-values) band keys for one doc."""
    keys = []
    for t in range(N_TABLES):
        row = sigs[t]
        for k in range(BANDS):
            keys.append((t, k, tuple(int(v) for v in row[k * ROWS_PER_BAND:(k + 1) * ROWS_PER_BAND])))
    return keys


def jaccard_sorted(a: np.ndarray, b: np.ndarray) -> float:
    """Exact Jaccard of two sorted-unique uint64 arrays."""
    if a.size == 0 or b.size == 0:
        return 0.0
    inter = np.intersect1d(a, b, assume_unique=True).size
    union = a.size + b.size - inter
    return inter / union if union else 0.0


# ---------------------------------------------------------------------------
# Arm tokenizer loading (mirrors tools/nl1_stage1_lm_pack.py fail-closed pins)
# ---------------------------------------------------------------------------

def _load_module(name: str, path: str, expect_sha: str):
    actual = sha256_file(path)
    if actual != expect_sha:
        raise GroupError("TOKENIZER_MODULE_SHA_MISMATCH",
                         f"{name}: got {actual} want {expect_sha}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_arm_encoders(nl1_vocab: str, nl1_vocab_sha: str,
                      nl1_module: str, nl1_module_sha: str,
                      inc_vocab: str, inc_vocab_sha: str,
                      inc_modules: list[tuple[str, str]]) -> dict:
    """Load both pinned arm encoders with SHA verification. Returns dict
    with 'nl1' and 'incumbent' encode callables plus vocab dicts."""
    if sys.byteorder != "little":
        raise GroupError("UNSUPPORTED_BYTEORDER", sys.byteorder)
    out = {}
    # NL1 arm
    vocab_bytes = open(nl1_vocab, "rb").read()
    if sha256_bytes(vocab_bytes) != nl1_vocab_sha:
        raise GroupError("VOCAB_SHA_MISMATCH", nl1_vocab)
    vocab = json.loads(vocab_bytes.decode("utf-8"))
    if not isinstance(vocab, dict) or len(vocab) != 16543:
        raise GroupError("VOCAB_SHAPE", "nl1")
    mod = _load_module("nl1_groups_tok", nl1_module, nl1_module_sha)
    tok = mod.NlTokenizer(vocab, k_max=8)
    out["nl1"] = {"encode": tok.encode_text, "vocab": vocab}
    # Incumbent arm
    ivocab_bytes = open(inc_vocab, "rb").read()
    if sha256_bytes(ivocab_bytes) != inc_vocab_sha:
        raise GroupError("VOCAB_SHA_MISMATCH", inc_vocab)
    ivocab = json.loads(ivocab_bytes.decode("utf-8"))
    if not isinstance(ivocab, dict) or len(ivocab) != 16543:
        raise GroupError("VOCAB_SHAPE", "incumbent")
    mod_dir = os.path.dirname(os.path.abspath(inc_modules[0][0]))
    for path, expect in inc_modules:
        actual = sha256_file(path)
        if actual != expect:
            raise GroupError("TOKENIZER_MODULE_SHA_MISMATCH",
                             f"{path}: got {actual} want {expect}")
    if mod_dir not in sys.path:
        sys.path.insert(0, mod_dir)
    import format as fmt  # noqa: E402
    import format_nl1 as f1  # noqa: E402
    itok = f1.WordLevelTokenizer(ivocab)
    out["incumbent"] = {"encode": itok.encode_text, "vocab": ivocab}
    return out


# ---------------------------------------------------------------------------
# Worker: verify + fingerprint one source file
# ---------------------------------------------------------------------------

_W = {}


def _init_worker(nl1_vocab, nl1_vocab_sha, nl1_module, nl1_module_sha,
                 inc_vocab, inc_vocab_sha, inc_modules, coeffs_bytes):
    arms = load_arm_encoders(nl1_vocab, nl1_vocab_sha, nl1_module,
                             nl1_module_sha, inc_vocab, inc_vocab_sha,
                             inc_modules)
    _W["arms"] = arms
    _W["coeffs"] = np.frombuffer(coeffs_bytes, dtype=np.uint64).reshape(
        N_TABLES, N_PERMS, 2)
    _W["unk_id"] = {arm: arms[arm]["vocab"].get("[UNK]", -1) for arm in arms}


def _verify_source(rec: dict) -> bytes:
    """Fail-closed source verification; returns exact bytes."""
    path = rec["path"]
    try:
        st = os.lstat(path)
    except OSError:
        raise GroupError("UNREADABLE", path)
    if stat.S_ISLNK(st.st_mode):
        raise GroupError("SYMLINK", path)
    if not stat.S_ISREG(st.st_mode):
        raise GroupError("NOT_REGULAR", path)
    if st.st_size != rec["bytes"]:
        raise GroupError("SIZE_MISMATCH", path)
    with open(path, "rb") as fh:
        raw = fh.read()
    if sha256_bytes(raw) != rec["sha256"]:
        raise GroupError("SHA_MISMATCH", path)
    return raw


def _row_keys(ids: list[int]) -> list[tuple[bytes, int]]:
    """Chunk ids into <= T_SEQ contiguous rows; return (digest, len) keys."""
    keys = []
    start = 0
    while start < len(ids):
        chunk = ids[start:start + T_SEQ]
        keys.append((hashlib.sha256(array.array("H", chunk).tobytes()).digest(),
                     len(chunk)))
        start += len(chunk)
    return keys


def _fingerprint_one(rec: dict) -> dict:
    ordinal = rec["_ordinal"]
    raw = _verify_source(rec)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise GroupError("UTF8_DECODE", rec["path"])
    for ch in FORBIDDEN_CHARS:
        if ch in text:
            raise GroupError("FORBIDDEN_CHAR", rec["path"])
    nfc = nfc_normalize(text)
    nfc_sha = sha256_bytes(nfc.encode("utf-8"))
    words = words_of(nfc)
    ids64 = shingle_ids64(words)
    h31 = (ids64 & np.uint64(H31_MASK)).astype(np.uint64)
    sigs = minhash_signatures(h31, _W["coeffs"])
    row_keys = {}
    unk_counts = {}
    for arm in ("nl1", "incumbent"):
        enc = _W["arms"][arm]["encode"]
        try:
            ids = enc(text)
        except Exception as exc:
            raise GroupError(f"ENCODE_{type(exc).__name__}", rec["path"])
        if not ids:
            raise GroupError("EMPTY_ENCODING", rec["path"])
        if min(ids) < 0 or max(ids) > 65535:
            raise GroupError("TOKEN_RANGE_UINT16", rec["path"])
        unk_token_id = _W["unk_id"][arm]
        unk = sum(1 for i in ids if i == unk_token_id) if unk_token_id >= 0 else 0
        if arm == "nl1" and unk > 0:
            raise GroupError("UNK_UNREACHABLE_VIOLATION", rec["path"])
        unk_counts[arm] = unk
        row_keys[arm] = _row_keys(ids)
    return {
        "ordinal": ordinal,
        "nfc_sha": nfc_sha,
        "n_words": len(words),
        "n_shingles": int(ids64.size),
        "sigs": sigs.tobytes(),
        "row_keys": {arm: [(k[0], k[1]) for k in row_keys[arm]]
                     for arm in row_keys},
        "unk": unk_counts,
    }


# ---------------------------------------------------------------------------
# Union-find
# ---------------------------------------------------------------------------

class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


# ---------------------------------------------------------------------------
# Main grouping driver
# ---------------------------------------------------------------------------

def cmd_group(args) -> int:
    t0 = time.time()
    os.umask(0o077)
    records = load_manifest(args.manifest, args.manifest_sha256)
    n = len(records)
    for i, rec in enumerate(records):
        rec["_ordinal"] = i

    if sha256_file(args.prereg) != args.prereg_sha256:
        raise GroupError("PREREG_SHA_MISMATCH")

    inc_modules = [(p, s) for p, s in args.inc_module]
    coeffs = all_perm_coeffs()
    # Fail-closed pin check of both arms in the main process before output.
    load_arm_encoders(args.nl1_vocab, args.nl1_vocab_sha256,
                      args.nl1_module, args.nl1_module_sha256,
                      args.inc_vocab, args.inc_vocab_sha256, inc_modules)

    fresh_dir(args.out_dir)

    # ---- Phase 1: fingerprint every source file (full scan) ----------------
    fps: list[dict] = [None] * n
    with Pool(processes=args.jobs, initializer=_init_worker,
              initargs=(args.nl1_vocab, args.nl1_vocab_sha256,
                        args.nl1_module, args.nl1_module_sha256,
                        args.inc_vocab, args.inc_vocab_sha256, inc_modules,
                        coeffs.tobytes())) as pool:
        for fp in pool.imap(_fingerprint_one, records, chunksize=8):
            fps[fp["ordinal"]] = fp
    if any(fp is None for fp in fps):
        raise GroupError("FINGERPRINT_INCOMPLETE")

    sigs = np.frombuffer(b"".join(fp["sigs"] for fp in fps),
                         dtype=np.uint32).reshape(n, N_TABLES, N_PERMS)
    nfc_shas = [fp["nfc_sha"] for fp in fps]
    n_shingles = [fp["n_shingles"] for fp in fps]
    insufficient = sum(1 for c in n_shingles if c == 0)
    unk_totals = {arm: sum(fp["unk"][arm] for fp in fps)
                  for arm in ("nl1", "incumbent")}

    uf = UnionFind(n)
    edge_counts = {"C1_exact_raw": 0, "C2_exact_nfc": 0,
                   "C3_neardup_verified": 0, "C4_row_nl1": 0,
                   "C4_row_incumbent": 0}

    def union_bucket(members: list[int], channel: str) -> None:
        first = members[0]
        for other in members[1:]:
            uf.union(first, other)
            edge_counts[channel] += 1

    # C1 exact-raw (from manifest pins)
    by_raw: dict[str, list[int]] = {}
    for i, rec in enumerate(records):
        by_raw.setdefault(rec["sha256"], []).append(i)
    c1_groups = [m for m in by_raw.values() if len(m) > 1]
    for m in c1_groups:
        union_bucket(m, "C1_exact_raw")

    # C2 exact-NFC
    by_nfc: dict[str, list[int]] = {}
    for i, s in enumerate(nfc_shas):
        by_nfc.setdefault(s, []).append(i)
    c2_groups = [m for m in by_nfc.values() if len(m) > 1]
    for m in c2_groups:
        union_bucket(m, "C2_exact_nfc")

    # C3 candidate generation via LSH bands (both tables)
    band_index: dict[tuple, list[int]] = {}
    for i in range(n):
        for key in band_keys(sigs[i]):
            band_index.setdefault(key, []).append(i)
    max_band_bucket = max((len(v) for v in band_index.values()), default=0)
    if max_band_bucket > BAND_BUCKET_CAP:
        raise GroupError("BAND_BUCKET_CAP", str(max_band_bucket))
    candidate_pairs: set[tuple[int, int]] = set()
    for members in band_index.values():
        if len(members) < 2:
            continue
        for a, b in combinations(members, 2):
            candidate_pairs.add((a, b) if a < b else (b, a))
            if len(candidate_pairs) > CANDIDATE_PAIR_CAP:
                raise GroupError("CANDIDATE_PAIR_CAP", str(len(candidate_pairs)))

    # C4 row-collision buckets per arm
    row_buckets = {}
    max_row_bucket = {}
    for arm in ("nl1", "incumbent"):
        index: dict[tuple[bytes, int], list[int]] = {}
        for i, fp in enumerate(fps):
            for key in fp["row_keys"][arm]:
                index.setdefault(key, []).append(i)
        mx = max((len(v) for v in index.values()), default=0)
        max_row_bucket[arm] = mx
        if mx > ROW_BUCKET_CAP:
            raise GroupError("ROW_BUCKET_CAP", f"{arm}:{mx}")
        row_buckets[arm] = index
        for members in index.values():
            if len(members) > 1:
                union_bucket(members, f"C4_row_{arm}")

    # ---- Phase 2: exact verification of C3 candidates -----------------------
    # Re-read only the docs appearing in candidate pairs (fail-closed again).
    cand_docs = sorted({i for pair in candidate_pairs for i in pair})
    ids64_cache: dict[int, np.ndarray] = {}

    def ids64_of(ordinal: int) -> np.ndarray:
        if ordinal not in ids64_cache:
            raw = _verify_source(records[ordinal])
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                raise GroupError("UTF8_DECODE", records[ordinal]["path"])
            for ch in FORBIDDEN_CHARS:
                if ch in text:
                    raise GroupError("FORBIDDEN_CHAR", records[ordinal]["path"])
            ids64_cache[ordinal] = shingle_ids64(words_of(nfc_normalize(text)))
        return ids64_cache[ordinal]

    verified_edges: list[tuple[int, int, float]] = []
    j_hist = {"ge_0.95": 0, "0.90_0.95": 0, "0.85_0.90": 0,
              "0.80_0.85": 0, "lt_0.80": 0}
    for a, b in sorted(candidate_pairs):
        j = jaccard_sorted(ids64_of(a), ids64_of(b))
        if j >= J_THRESHOLD:
            verified_edges.append((a, b, j))
            uf.union(a, b)
            edge_counts["C3_neardup_verified"] += 1
            if j >= 0.95:
                j_hist["ge_0.95"] += 1
            elif j >= 0.90:
                j_hist["0.90_0.95"] += 1
            elif j >= 0.85:
                j_hist["0.85_0.90"] += 1
            else:
                j_hist["0.80_0.85"] += 1
        else:
            j_hist["lt_0.80"] += 1

    # ---- Groups and split assignment ----------------------------------------
    comp_members: dict[int, list[int]] = {}
    for i in range(n):
        comp_members.setdefault(uf.find(i), []).append(i)
    groups = []  # (group_id, members, group_key, split)
    for root, members in comp_members.items():
        members.sort()
        gid = members[0]
        gkey = sha256_bytes("\n".join(
            sorted(records[m]["sha256"] for m in members)).encode("utf-8"))
        bucket = int(gkey[:8], 16) % 100
        split = "train" if bucket < TRAIN_BUCKET_MAX else "val"
        groups.append((gid, members, gkey, split))
    groups.sort(key=lambda g: g[0])

    group_of = [0] * n
    split_of = [""] * n
    gkey_of = [""] * n
    for gid, members, gkey, split in groups:
        for m in members:
            group_of[m] = gid
            split_of[m] = split
            gkey_of[m] = gkey

    n_train = sum(1 for s in split_of if s == "train")
    n_val = n - n_train
    val_fraction = n_val / n
    if not (VAL_FRACTION_MIN <= val_fraction <= VAL_FRACTION_MAX):
        raise GroupError("VAL_FRACTION_OUT_OF_BAND", f"{val_fraction:.4f}")

    # ---- Controls ------------------------------------------------------------
    controls = {}

    # P0 proven pair
    pa, pb = PROVEN_PAIR
    same_group = group_of[pa] == group_of[pb]
    j_proven = jaccard_sorted(ids64_of(pa), ids64_of(pb))
    cand_tables = sorted({t for t in range(N_TABLES)
                          for k in range(BANDS)
                          if tuple(int(v) for v in sigs[pa][t][k*ROWS_PER_BAND:(k+1)*ROWS_PER_BAND])
                          == tuple(int(v) for v in sigs[pb][t][k*ROWS_PER_BAND:(k+1)*ROWS_PER_BAND])})
    controls["P0_proven_pair"] = {
        "ordinals": [pa, pb],
        "src_sha256": [records[pa]["sha256"], records[pb]["sha256"]],
        "same_group": same_group,
        "same_split": split_of[pa] == split_of[pb],
        "measured_jaccard": j_proven,
        "candidate_tables": cand_tables,
        "pass": bool(same_group and split_of[pa] == split_of[pb]
                     and j_proven >= J_THRESHOLD and cand_tables),
    }

    # P-synthetic positive recall controls (in-memory only)
    pos_controls = []
    seed_ordinals = []
    k = 0
    while len(seed_ordinals) < 2:
        digest = hashlib.sha256(POSCTRL_SEED_FMT.format(k=k).encode("utf-8")).digest()
        cand = int.from_bytes(digest[:4], "little") % n
        k += 1
        if cand in seed_ordinals:
            continue
        raw = _verify_source(records[cand])
        text = raw.decode("utf-8")
        if len(words_of(nfc_normalize(text))) < POSCTRL_MIN_WORDS:
            continue
        seed_ordinals.append(cand)
    for si, seed_ord in enumerate(seed_ordinals):
        raw = _verify_source(records[seed_ord])
        seed_text = raw.decode("utf-8")
        seed_nfc = nfc_normalize(seed_text)
        seed_words = words_of(seed_nfc)
        seed_ids64 = shingle_ids64(seed_words)
        seed_h31 = (seed_ids64 & np.uint64(H31_MASK)).astype(np.uint64)
        seed_sigs = minhash_signatures(seed_h31, coeffs)
        for m in POSCTRL_EDIT_LEVELS:
            variant_words = list(seed_words)
            for pos in range(m - 1, len(variant_words), m):
                variant_words[pos] = POSCTRL_REPLACEMENT
            var_ids64 = shingle_ids64(variant_words)
            var_h31 = (var_ids64 & np.uint64(H31_MASK)).astype(np.uint64)
            var_sigs = minhash_signatures(var_h31, coeffs)
            j = jaccard_sorted(seed_ids64, var_ids64)
            cand_tables = sorted({t for t in range(N_TABLES)
                                  for b in range(BANDS)
                                  if tuple(int(v) for v in seed_sigs[t][b*ROWS_PER_BAND:(b+1)*ROWS_PER_BAND])
                                  == tuple(int(v) for v in var_sigs[t][b*ROWS_PER_BAND:(b+1)*ROWS_PER_BAND])})
            is_edge = j >= J_THRESHOLD
            ok = (not is_edge) or (bool(cand_tables) and is_edge)
            pos_controls.append({
                "seed_ordinal": seed_ord, "edit_every_m_th_word": m,
                "measured_jaccard": j, "candidate_tables": cand_tables,
                "verified_edge": is_edge,
                "pass": bool(ok if is_edge else True),
                "blocking_requirement": ("candidate+edge required (J>=0.80)"
                                         if is_edge else
                                         "below threshold; reported only"),
            })
    controls["P_synthetic_positive"] = {
        "seed_ordinals": seed_ordinals,
        "edit_levels": list(POSCTRL_EDIT_LEVELS),
        "controls": pos_controls,
        "pass": all(c["pass"] for c in pos_controls),
    }

    # N-real negative controls
    neg_controls = []
    k = 0
    while len(neg_controls) < NEGCTRL_COUNT:
        digest = hashlib.sha256(NEGCTRL_FMT.format(k=k).encode("utf-8")).digest()
        a = int.from_bytes(digest[:4], "little") % n
        b = int.from_bytes(digest[4:8], "little") % n
        k += 1
        if a == b:
            continue
        j = jaccard_sorted(ids64_of(a), ids64_of(b))
        if j >= NEGCTRL_J_MAX:
            continue
        cand_tables = sorted({t for t in range(N_TABLES)
                              for bb in range(BANDS)
                              if tuple(int(v) for v in sigs[a][t][bb*ROWS_PER_BAND:(bb+1)*ROWS_PER_BAND])
                              == tuple(int(v) for v in sigs[b][t][bb*ROWS_PER_BAND:(bb+1)*ROWS_PER_BAND])})
        neg_controls.append({
            "ordinals": [a, b], "measured_jaccard": j,
            "candidate_tables": cand_tables,
            "different_groups": group_of[a] != group_of[b],
            "pass": bool(group_of[a] != group_of[b]),
        })
    controls["N_real_negative"] = {
        "controls": neg_controls,
        "pass": all(c["pass"] for c in neg_controls),
    }

    # N0 synthetic disjoint control
    wa = words_of(nfc_normalize(N0_TEXT_A))
    wb = words_of(nfc_normalize(N0_TEXT_B))
    ia = shingle_ids64(wa)
    ib = shingle_ids64(wb)
    j0 = jaccard_sorted(ia, ib)
    sa = minhash_signatures((ia & np.uint64(H31_MASK)).astype(np.uint64), coeffs)
    sb = minhash_signatures((ib & np.uint64(H31_MASK)).astype(np.uint64), coeffs)
    shared_bands = sum(1 for t in range(N_TABLES) for bb in range(BANDS)
                       if tuple(int(v) for v in sa[t][bb*ROWS_PER_BAND:(bb+1)*ROWS_PER_BAND])
                       == tuple(int(v) for v in sb[t][bb*ROWS_PER_BAND:(bb+1)*ROWS_PER_BAND]))
    controls["N0_synthetic_disjoint"] = {
        "measured_jaccard": j0, "shared_bands": shared_bands,
        "pass": bool(j0 == 0.0 and shared_bands == 0),
    }

    controls_pass = all(c.get("pass", False) for c in controls.values())

    # ---- Outputs --------------------------------------------------------------
    assign_path = os.path.join(args.out_dir, "split-assignment.jsonl")
    with open(assign_path, "xb") as fh:
        for i in range(n):
            rec = {"ordinal": i, "src_sha256": records[i]["sha256"],
                   "group": group_of[i], "group_key": gkey_of[i],
                   "split": split_of[i]}
            fh.write(json.dumps(rec, sort_keys=True).encode("utf-8") + b"\n")
    os.chmod(assign_path, 0o600)

    edges_path = os.path.join(args.out_dir, "neardup-edges.jsonl")
    with open(edges_path, "xb") as fh:
        for a, b, j in verified_edges:
            rec = {"channel": "C3_neardup_verified", "a": a, "b": b,
                   "a_sha256": records[a]["sha256"],
                   "b_sha256": records[b]["sha256"],
                   "jaccard": j}
            fh.write(json.dumps(rec, sort_keys=True).encode("utf-8") + b"\n")
    os.chmod(edges_path, 0o600)

    multi = [g for g in groups if len(g[1]) > 1]
    size_hist = {}
    for g in groups:
        size_hist[len(g[1])] = size_hist.get(len(g[1]), 0) + 1
    report = {
        "schema": SCHEMA,
        "aggregate_only": True,
        "split_rule": SPLIT_RULE,
        "pins": {
            "manifest_sha256": args.manifest_sha256,
            "manifest_records": n,
            "prereg_sha256": args.prereg_sha256,
            "nl1_vocab_sha256": args.nl1_vocab_sha256,
            "nl1_module_sha256": args.nl1_module_sha256,
            "inc_vocab_sha256": args.inc_vocab_sha256,
            "inc_modules": [{"path": p, "sha256": s} for p, s in inc_modules],
        },
        "params": {
            "word_regex": WORD_RE.pattern,
            "normalization": "NFC",
            "shingle_words": SHINGLE_W,
            "jaccard_threshold": J_THRESHOLD,
            "minhash_tables": N_TABLES,
            "minhash_perms_per_table": N_PERMS,
            "lsh_bands_per_table": BANDS,
            "lsh_rows_per_band": ROWS_PER_BAND,
            "prime": P_PRIME,
            "h31_mask": H31_MASK,
            "perm_seed_format": PERM_SEED_FMT,
            "band_bucket_cap": BAND_BUCKET_CAP,
            "row_bucket_cap": ROW_BUCKET_CAP,
            "candidate_pair_cap": CANDIDATE_PAIR_CAP,
            "train_bucket_max": TRAIN_BUCKET_MAX,
            "val_fraction_band": [VAL_FRACTION_MIN, VAL_FRACTION_MAX],
            "t_seq": T_SEQ,
        },
        "theoretical_recall": {
            "per_table_at_0.80": 1 - (1 - 0.80 ** ROWS_PER_BAND) ** BANDS,
            "combined_2_tables_at_0.80": 1 - (1 - 0.80 ** ROWS_PER_BAND) ** (BANDS * N_TABLES),
            "per_table_at_0.85": 1 - (1 - 0.85 ** ROWS_PER_BAND) ** BANDS,
            "combined_2_tables_at_0.85": 1 - (1 - 0.85 ** ROWS_PER_BAND) ** (BANDS * N_TABLES),
            "per_table_at_0.90": 1 - (1 - 0.90 ** ROWS_PER_BAND) ** BANDS,
            "combined_2_tables_at_0.90": 1 - (1 - 0.90 ** ROWS_PER_BAND) ** (BANDS * N_TABLES),
            "note": ("recall bound 1-(1-J^r)^b per table; 31-bit projection "
                     "collisions only add candidates; banding is the only "
                     "recall gap"),
        },
        "counts": {
            "documents": n,
            "groups": len(groups),
            "multi_doc_groups": len(multi),
            "largest_group_docs": max((len(g[1]) for g in groups), default=0),
            "group_size_histogram": {str(k): v for k, v in sorted(size_hist.items())},
            "edge_counts": edge_counts,
            "c1_exact_raw_groups": len(c1_groups),
            "c2_exact_nfc_groups": len(c2_groups),
            "band_buckets": len(band_index),
            "max_band_bucket": max_band_bucket,
            "candidate_pairs": len(candidate_pairs),
            "candidate_docs": len(cand_docs),
            "verified_neardup_edges": len(verified_edges),
            "jaccard_histogram": j_hist,
            "max_row_bucket": max_row_bucket,
            "insufficient_evidence_docs_lt_5_words": insufficient,
            "unk_totals": unk_totals,
        },
        "splits": {
            "train_docs": n_train,
            "val_docs": n_val,
            "val_fraction": val_fraction,
            "in_band": bool(VAL_FRACTION_MIN <= val_fraction <= VAL_FRACTION_MAX),
        },
        "controls": controls,
        "controls_pass": controls_pass,
        "assignment_sha256": sha256_file(assign_path),
        "neardup_edges_sha256": sha256_file(edges_path),
        "elapsed_s": round(time.time() - t0, 1),
        "generated_utc": now_utc(),
        "producer_sha256": sha256_file(os.path.abspath(__file__)),
        "verdict": "PASS" if controls_pass else "FAIL",
    }
    write_exclusive(os.path.join(args.out_dir, "grouping-report.json"),
                    json.dumps(report, indent=1, sort_keys=True).encode("utf-8"))
    print(json.dumps({
        "mode": "group", "out_dir": args.out_dir,
        "documents": n, "groups": len(groups),
        "multi_doc_groups": len(multi),
        "candidate_pairs": len(candidate_pairs),
        "verified_neardup_edges": len(verified_edges),
        "train_docs": n_train, "val_docs": n_val,
        "val_fraction": round(val_fraction, 5),
        "controls_pass": controls_pass,
        "verdict": report["verdict"],
        "assignment_sha256": report["assignment_sha256"],
    }))
    return 0 if controls_pass else 2


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--prereg", required=True)
    parser.add_argument("--prereg-sha256", required=True)
    parser.add_argument("--nl1-vocab", required=True)
    parser.add_argument("--nl1-vocab-sha256", required=True)
    parser.add_argument("--nl1-module", required=True)
    parser.add_argument("--nl1-module-sha256", required=True)
    parser.add_argument("--inc-vocab", required=True)
    parser.add_argument("--inc-vocab-sha256", required=True)
    parser.add_argument("--inc-module", nargs=2, action="append", required=True,
                        metavar=("PATH", "SHA256"))
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--jobs", type=int, default=24)
    args = parser.parse_args(argv)
    try:
        return cmd_group(args)
    except GroupError as exc:
        print(json.dumps({"error": exc.code, "detail": str(exc)}),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
