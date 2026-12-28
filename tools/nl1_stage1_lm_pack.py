#!/usr/bin/env python3
"""tools/nl1_stage1_lm_pack.py — NL1 Stage-1 deterministic raw-LM pack producer.

Implements the missing normal LM pack producer required by
docs/research/pod-nl1-lm-design-optionA-stage1-20261227.md section 6
(lead ruling R2: separate fail-closed LM path). Emits, per arm and split:

  {split}_tokens.bin  uint16 LE [N*T] PAD-right token ids
  {split}_len.bin     int32 LE [N] valid lengths
  meta.json           lm_mode_required=1 + same-arm option_roles block
  vocab.json          exact pinned arm vocab bytes (not re-serialized)

plus deterministic per-row hash-links (row -> screened source file sha256 +
group id + encoded-token span + row bytes sha256) and aggregate-only reports.

Modes:
  rehash — fail-closed full rehash of every manifest file (lstat regular
           non-symlink + exact size + sha256) against the ordered source
           manifest. Exit 0 only when every record verifies.
  build  — deterministic pack build for one ruled arm (nl1|incumbent) from
           the exact PMC source manifest under the preregistered rules
           (prereg record sha256 required via --prereg-sha256):
             split  nl1-stage1-split-v2-groups: whole document-level
                    near-duplicate groups (built by
                    tools/nl1_stage1_neardup_groups.py) assigned to
                    train/val via the pinned split-assignment file
                    (--split-assignment, sha256-pinned, fail-closed
                    verified against the manifest: coverage, order,
                    src_sha256 chain, group->split consistency).
                    Arm-independent: both arms read the SAME assignment.
             rows   per source file in exact manifest order: rehash-verify
                    bytes, strict UTF-8 decode, forbidden-char check
                    (U+0001/U+0002/U+0003), arm tokenize, contiguous
                    non-overlapping chunks of <= T tokens (last chunk may be
                    shorter), each row PAD-right filled to T with pad_id.
                    No specials added, no truncation, no dropping, no
                    overlap; empty encoding fails closed.
             shard  contiguous row-range shards in row order; each shard
                    pack dir <= --max-pack-bytes (default 768 MiB) including
                    ancillary files (reserve enforced).

Fail-closed throughout: any pin mismatch, unreadable / non-regular / symlink
source, size or sha mismatch, UTF-8 decode error, forbidden char, empty
encoding, or cap violation stops with a nonzero exit and a stable error
code. Outputs are created 0700/0600 with O_EXCL; existing paths are never
overwritten. Reports are aggregate-only: no source text, no source paths,
no token strings. Row-link JSONL carries hashes/ordinals/spans only.

This producer emits no new text serialization: pack binaries are pure ID
arrays, meta/row-link/report JSON carry numbers, hashes, and ordinals only,
and vocab.json is the exact pre-pinned arm bytes (SHA-verified, not
re-serialized).
"""
from __future__ import annotations

import argparse
import array
import hashlib
import importlib.util
import json
import os
import stat
import struct
import sys
import time
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path

T_SEQ = 4096                 # frozen max_seq_len (T4096)
K_MAX = 8                    # frozen k_max
PAD_ID = 0
SPLIT_RULE = "nl1-stage1-split-v2-groups"
DEFAULT_MAX_PACK_BYTES = 768 * 1024 * 1024
ANCILLARY_RESERVE_BYTES = 1024 * 1024
FORBIDDEN_CHARS = ("\x01", "\x02", "\x03")
ROW_BYTES = T_SEQ * 2 + 4    # tokens uint16 + len int32 per row

ARM_PINS = {
    "nl1": {
        "vocab_sha256": "86af9d57073a6885fa055c139b6776a1ea1c5dacdad1c2c0bf95c9d849288c7d",
        "role_image_sha256": "5562ba7b2bb82795e5a182aba848e6f54866c85ff0cf4f82ea017ba925b134f0",
        "unk_id": 1,   # UNK unreachable by construction; label gate fail-closed
    },
    "incumbent": {
        "vocab_sha256": "0d1f53a3ec4c6899430648f6af6d3036c9d05a213df79b242d60e1a59908af00",
        "role_image_sha256": "113f0aa513e7c4211e468a4b9d44a303700bf5762c684881a7eed67063a0a2af",
        # UNK is reachable by construction in the incumbent word-level arm
        # (OOV -> [UNK]); production loaders support unk_id=-1 (no UNK label
        # gate) and the design-doc section 5 fail-closed UNK rationale is
        # explicitly NL1-specific. UNK occurrences are counted and reported
        # as aggregate statistics.
        "unk_id": -1,
    },
}


class PackError(RuntimeError):
    """Fail-closed producer error with a stable aggregate code."""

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
    """Immutable-name write: fails if the path exists. Forced mode."""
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
    """Create a fresh 0700 directory; fail if it exists or ancestors are
    symlinks."""
    if os.path.lexists(path):
        raise PackError("OUTPUT_EXISTS", path)
    parent = os.path.dirname(os.path.abspath(path))
    cur = parent
    while True:
        if os.path.lexists(cur):
            st = os.lstat(cur)
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                raise PackError("UNSAFE_ANCESTOR", cur)
            break
        nxt = os.path.dirname(cur)
        if nxt == cur:
            break
        cur = nxt
    os.makedirs(path, mode=0o700, exist_ok=False)
    st = os.lstat(path)
    if not stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode):
        raise PackError("OUTPUT_NOT_DIR", path)
    os.chmod(path, 0o700)


def load_manifest(path: str, expect_sha: str) -> list[dict]:
    actual = sha256_file(path)
    if actual != expect_sha:
        raise PackError("MANIFEST_SHA_MISMATCH", f"got {actual} want {expect_sha}")
    records = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                for key in ("bytes", "path", "sha256"):
                    if key not in rec:
                        raise PackError("MANIFEST_BAD_RECORD", key)
                records.append(rec)
    if not records:
        raise PackError("MANIFEST_EMPTY")
    return records


def load_split_assignment(path: str, expect_sha: str,
                          records: list[dict]) -> list[tuple[int, str]]:
    """Fail-closed load of the pinned whole-group split assignment
    (rule nl1-stage1-split-v2-groups). Returns per-ordinal (group, split).

    Verifies: file sha256 pin; one JSON record per manifest record in
    exact manifest order; ordinal sequence 0..N-1; src_sha256 chain
    equals the manifest; split in {train, val}; group is a non-negative
    int; group_key is 64 lowercase hex; and group->split consistency
    (one group never spans splits)."""
    actual = sha256_file(path)
    if actual != expect_sha:
        raise PackError("ASSIGNMENT_SHA_MISMATCH",
                        f"got {actual} want {expect_sha}")
    out: list[tuple[int, str]] = []
    group_split: dict[int, str] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            for key in ("ordinal", "src_sha256", "group", "group_key", "split"):
                if key not in rec:
                    raise PackError("ASSIGNMENT_BAD_RECORD", key)
            i = rec["ordinal"]
            if i != len(out):
                raise PackError("ASSIGNMENT_ORDER", f"ordinal {i} at position {len(out)}")
            if i >= len(records):
                raise PackError("ASSIGNMENT_COVERAGE", f"ordinal {i} >= {len(records)}")
            if rec["src_sha256"] != records[i]["sha256"]:
                raise PackError("ASSIGNMENT_SRC_CHAIN", f"ordinal {i}")
            split = rec["split"]
            if split not in ("train", "val"):
                raise PackError("ASSIGNMENT_BAD_SPLIT", f"ordinal {i}")
            group = rec["group"]
            if not isinstance(group, int) or group < 0:
                raise PackError("ASSIGNMENT_BAD_GROUP", f"ordinal {i}")
            gkey = rec["group_key"]
            if (not isinstance(gkey, str) or len(gkey) != 64
                    or any(c not in "0123456789abcdef" for c in gkey)):
                raise PackError("ASSIGNMENT_BAD_GROUP_KEY", f"ordinal {i}")
            if group in group_split and group_split[group] != split:
                raise PackError("ASSIGNMENT_GROUP_SPANS_SPLITS", f"group {group}")
            group_split[group] = split
            out.append((group, split))
    if len(out) != len(records):
        raise PackError("ASSIGNMENT_COVERAGE",
                        f"got {len(out)} want {len(records)}")
    return out


# ---------------------------------------------------------------------------
# probe mode: deterministic probe pack from a built pack dir
# ---------------------------------------------------------------------------

def cmd_probe(args) -> int:
    """Extract a deterministic probe pack from a built pack dir.

    Selects the first --train-rows full-length (len == T) train rows and
    the first --val-rows full-length val rows, in pack row order, and
    writes a complete probe pack dir (train+val+meta+vocab). Every
    selected row's bytes are verified byte-identical to the source shard
    slice (fail closed on any mismatch). Emits an aggregate probe report
    with exact SHAs; no text, no paths beyond the pack-internal names.
    """
    build_dir = args.build_dir
    report = json.loads((Path(build_dir) / "report.json").read_text())
    meta_bytes = None
    vocab_bytes = None
    out_rows = {}
    link_counts = {}
    for split, want in (("train", args.train_rows), ("val", args.val_rows)):
        links_path = Path(build_dir) / f"row-links-{split}.jsonl"
        selected = []
        if links_path.exists():
            with open(links_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    rec = json.loads(line)
                    if rec["len"] != T_SEQ:
                        continue
                    selected.append(rec)
                    if len(selected) >= want:
                        break
        if len(selected) < want:
            raise PackError("PROBE_ROWS_SHORT",
                            f"{split}: got {len(selected)} full rows, want {want}")
        # Verify each selected row byte-identical to its shard slice and
        # collect the row bytes.
        shard_cache = {}
        rows_bytes = []
        lens = []
        for rec in selected:
            shard = rec["shard"]
            if shard not in shard_cache:
                d = Path(build_dir) / f"{split}-shard-{shard:03d}"
                toks = (d / f"{split}_tokens.bin").read_bytes()
                ln = (d / f"{split}_len.bin").read_bytes()
                shard_cache[shard] = (toks, ln, d)
                if meta_bytes is None:
                    meta_bytes = (d / "meta.json").read_bytes()
                    vocab_bytes = (d / "vocab.json").read_bytes()
            toks, ln, d = shard_cache[shard]
            off = rec["row_in_shard"]
            row = toks[off * T_SEQ * 2:(off + 1) * T_SEQ * 2]
            if len(row) != T_SEQ * 2:
                raise PackError("PROBE_SLICE_SHORT", f"{split} row {rec['row']}")
            if struct.unpack("<i", ln[off * 4:(off + 1) * 4])[0] != T_SEQ:
                raise PackError("PROBE_LEN_MISMATCH", f"{split} row {rec['row']}")
            if sha256_bytes(row[:rec["len"] * 2]) != rec["row_sha256"]:
                raise PackError("PROBE_ROW_SHA_MISMATCH",
                                f"{split} row {rec['row']}")
            rows_bytes.append(row)
            lens.append(T_SEQ)
        out_rows[split] = (rows_bytes, lens, selected)
        link_counts[split] = len(selected)

    if meta_bytes is None or vocab_bytes is None:
        raise PackError("PROBE_NO_ROWS")
    if sha256_bytes(vocab_bytes) != report["pins"]["vocab_sha256"]:
        raise PackError("PROBE_VOCAB_MISMATCH")
    if sha256_bytes(meta_bytes) != report["meta_sha256"]:
        raise PackError("PROBE_META_MISMATCH")

    fresh_dir(args.out_dir)
    for split in ("train", "val"):
        rows_bytes, lens, selected = out_rows[split]
        write_exclusive(str(Path(args.out_dir) / f"{split}_tokens.bin"),
                        b"".join(rows_bytes))
        write_exclusive(str(Path(args.out_dir) / f"{split}_len.bin"),
                        b"".join(struct.pack("<i", n) for n in lens))
    write_exclusive(str(Path(args.out_dir) / "meta.json"), meta_bytes)
    write_exclusive(str(Path(args.out_dir) / "vocab.json"), vocab_bytes)

    probe_report = {
        "schema": "nl1-stage1-probe-pack-v1",
        "aggregate_only": True,
        "source_build_dir": str(build_dir),
        "source_build_report_sha256": sha256_file(
            str(Path(build_dir) / "report.json")),
        "arm": report["arm"],
        "pins": report["pins"],
        "selection": ("first N full-length (len==T) rows per split in pack "
                      "row order; byte-identical slices of the full "
                      "deterministic pack (verified per row)"),
        "rows": {split: link_counts[split] for split in ("train", "val")},
        "selected_row_ordinals": {
            split: [r["row"] for r in out_rows[split][2]]
            for split in ("train", "val")},
        "files_sha256": {
            f: sha256_file(str(Path(args.out_dir) / f))
            for f in sorted(os.listdir(args.out_dir))},
        "meta_sha256": sha256_bytes(meta_bytes),
        "vocab_sha256": sha256_bytes(vocab_bytes),
        "generated_utc": now_utc(),
        "producer_sha256": sha256_file(os.path.abspath(__file__)),
    }
    write_exclusive(str(Path(args.out_dir) / "probe-report.json"),
                    json.dumps(probe_report, indent=1, sort_keys=True).encode("utf-8"))
    print(json.dumps({"mode": "probe", "out_dir": args.out_dir,
                      "rows": probe_report["rows"],
                      "files_sha256": probe_report["files_sha256"]}))
    return 0


# ---------------------------------------------------------------------------
# rehash mode
# ---------------------------------------------------------------------------

def _rehash_one(rec: dict) -> tuple:
    """Returns (ok, error_code). Verifies lstat type + size + sha256."""
    path = rec["path"]
    try:
        st = os.lstat(path)
    except OSError:
        return (False, "UNREADABLE")
    if stat.S_ISLNK(st.st_mode):
        return (False, "SYMLINK")
    if not stat.S_ISREG(st.st_mode):
        return (False, "NOT_REGULAR")
    if st.st_size != rec["bytes"]:
        return (False, "SIZE_MISMATCH")
    try:
        if sha256_file(path) != rec["sha256"]:
            return (False, "SHA_MISMATCH")
    except OSError:
        return (False, "UNREADABLE")
    return (True, "")


def cmd_rehash(args) -> int:
    records = load_manifest(args.manifest, args.manifest_sha256)
    t0 = time.time()
    errors: dict[str, int] = {}
    ok = 0
    with Pool(processes=args.jobs) as pool:
        for good, code in pool.imap(_rehash_one, records, chunksize=64):
            if good:
                ok += 1
            else:
                errors[code] = errors.get(code, 0) + 1
    total_bytes = sum(r["bytes"] for r in records)
    report = {
        "schema": "nl1-stage1-rehash-v1",
        "aggregate_only": True,
        "manifest": {"path": args.manifest, "sha256": args.manifest_sha256,
                     "records": len(records)},
        "files_verified": ok,
        "files_failed": len(records) - ok,
        "failure_codes": dict(sorted(errors.items())),
        "total_bytes": total_bytes,
        "elapsed_s": round(time.time() - t0, 1),
        "generated_utc": now_utc(),
        "producer_sha256": sha256_file(os.path.abspath(__file__)),
        "verdict": "PASS" if ok == len(records) else "FAIL",
    }
    # The report file itself must be absent (write_exclusive enforces O_EXCL);
    # the parent must be an existing real directory (never a symlink).
    parent = os.path.dirname(os.path.abspath(args.out))
    st = os.lstat(parent)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise PackError("UNSAFE_OUTPUT_PARENT", parent)
    write_exclusive(args.out, json.dumps(report, indent=1, sort_keys=True).encode("utf-8"))
    print(json.dumps({"mode": "rehash", "verdict": report["verdict"],
                      "verified": ok, "failed": len(records) - ok,
                      "out": args.out}))
    return 0 if ok == len(records) else 2


# ---------------------------------------------------------------------------
# build mode
# ---------------------------------------------------------------------------

# Per-process worker state (initialized by _init_worker).
_W = {}


def _load_module(name: str, path: str, expect_sha: str):
    actual = sha256_file(path)
    if actual != expect_sha:
        raise PackError("TOKENIZER_MODULE_SHA_MISMATCH",
                        f"{name}: got {actual} want {expect_sha}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _init_worker(arm: str, vocab_path: str, vocab_sha: str,
                 tokenizer_modules: list[tuple[str, str]],
                 role_image_sha: str, unk_id: int) -> None:
    """Pool initializer: verify pins and build the arm tokenizer once per
    process."""
    if sys.byteorder != "little":
        raise PackError("UNSUPPORTED_BYTEORDER", sys.byteorder)
    vocab_bytes = open(vocab_path, "rb").read()
    if sha256_bytes(vocab_bytes) != vocab_sha:
        raise PackError("VOCAB_SHA_MISMATCH", vocab_path)
    vocab = json.loads(vocab_bytes.decode("utf-8"))
    if not isinstance(vocab, dict) or len(vocab) != 16543:
        raise PackError("VOCAB_SHAPE", f"size {len(vocab) if isinstance(vocab, dict) else '?'}")

    if arm == "incumbent":
        # format_nl1.py does `import format as fmt`; its directory must be
        # importable BEFORE the pinned modules are imported. SHA-verify each
        # pinned module file, then import normally.
        mod_dir = os.path.dirname(os.path.abspath(tokenizer_modules[0][0]))
        for path, expect in tokenizer_modules:
            actual = sha256_file(path)
            if actual != expect:
                raise PackError("TOKENIZER_MODULE_SHA_MISMATCH",
                                f"{path}: got {actual} want {expect}")
        if mod_dir not in sys.path:
            sys.path.insert(0, mod_dir)
        import format as fmt  # noqa: E402
        import format_nl1 as f1  # noqa: E402
        tok = f1.WordLevelTokenizer(vocab)
        roles = fmt.build_option_roles(vocab, K_MAX)
        encode = tok.encode_text
        _W["encode"] = encode
        _W["unk_id"] = unk_id
        _W["vocab"] = vocab
        _W["roles"] = roles
        return
    modules = [_load_module(f"nl1_pack_mod_{i}", p, s)
               for i, (p, s) in enumerate(tokenizer_modules)]
    if arm == "nl1":
        mod = modules[0]
        tok = mod.NlTokenizer(vocab, k_max=K_MAX)
        roles = mod.derive_roles(vocab, K_MAX)
        encode = tok.encode_text
    else:
        raise PackError("UNKNOWN_ARM", arm)

    if roles.get("role_image_sha256") != role_image_sha:
        raise PackError("ROLE_IMAGE_MISMATCH",
                        f"got {roles.get('role_image_sha256')} want {role_image_sha}")
    _W["encode"] = encode
    _W["unk_id"] = unk_id
    _W["vocab"] = vocab
    _W["roles"] = roles


def _encode_one(rec: dict) -> tuple:
    """Worker: rehash-verify + decode + forbidden-char check + encode one
    source file. Returns (ordinal, ids, unk_count, error_code)."""
    ordinal = rec["_ordinal"]
    path = rec["path"]
    try:
        st = os.lstat(path)
    except OSError:
        return (ordinal, None, 0, "UNREADABLE")
    if stat.S_ISLNK(st.st_mode):
        return (ordinal, None, 0, "SYMLINK")
    if not stat.S_ISREG(st.st_mode):
        return (ordinal, None, 0, "NOT_REGULAR")
    if st.st_size != rec["bytes"]:
        return (ordinal, None, 0, "SIZE_MISMATCH")
    try:
        with open(path, "rb") as fh:
            raw = fh.read()
    except OSError:
        return (ordinal, None, 0, "UNREADABLE")
    if sha256_bytes(raw) != rec["sha256"]:
        return (ordinal, None, 0, "SHA_MISMATCH")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return (ordinal, None, 0, "UTF8_DECODE")
    for ch in FORBIDDEN_CHARS:
        if ch in text:
            return (ordinal, None, 0, "FORBIDDEN_CHAR")
    try:
        ids = _W["encode"](text)
    except Exception as exc:  # tokenizer fail-closed
        return (ordinal, None, 0, f"ENCODE_{type(exc).__name__}")
    if not ids:
        return (ordinal, None, 0, "EMPTY_ENCODING")
    if min(ids) < 0 or max(ids) > 65535:
        return (ordinal, None, 0, "TOKEN_RANGE_UINT16")
    # Always count [UNK] occurrences for aggregate statistics (the NL1 arm
    # must be exactly 0 by construction; the incumbent arm reports its OOV
    # rate). This count is independent of the meta unk_id label gate.
    unk_token_id = _W["vocab"].get("[UNK]", -1)
    unk = sum(1 for i in ids if i == unk_token_id) if unk_token_id >= 0 else 0
    return (ordinal, ids, unk, "")


class ShardWriter:
    """Writes one split's rows into contiguous <=cap shard pack dirs."""

    def __init__(self, build_dir: str, split: str, meta_bytes: bytes,
                 vocab_bytes: bytes, max_pack_bytes: int):
        self.build_dir = build_dir
        self.split = split
        self.meta_bytes = meta_bytes
        self.vocab_bytes = vocab_bytes
        self.cap_rows = (max_pack_bytes - ANCILLARY_RESERVE_BYTES) // ROW_BYTES
        if self.cap_rows < 1:
            raise PackError("CAP_TOO_SMALL")
        self.shard = -1
        self.row_in_shard = 0
        self.rows_total = 0
        self.tok_fh = None
        self.len_fh = None
        self.shard_rows = []      # (shard, rows, tokens_bytes, len_bytes)
        # Shards open lazily on the first row: a split with zero rows emits
        # no shard dir at all (an empty len file would be an invalid pack).

    def _shard_dir(self, idx: int) -> str:
        return os.path.join(self.build_dir, f"{self.split}-shard-{idx:03d}")

    def _open_shard(self, idx: int) -> None:
        self.shard = idx
        self.row_in_shard = 0
        d = self._shard_dir(idx)
        fresh_dir(d)
        write_exclusive(os.path.join(d, "meta.json"), self.meta_bytes)
        write_exclusive(os.path.join(d, "vocab.json"), self.vocab_bytes)
        self.tok_fh = open(os.path.join(d, f"{self.split}_tokens.bin"), "xb")
        self.len_fh = open(os.path.join(d, f"{self.split}_len.bin"), "xb")
        os.chmod(os.path.join(d, f"{self.split}_tokens.bin"), 0o600)
        os.chmod(os.path.join(d, f"{self.split}_len.bin"), 0o600)

    def write_row(self, chunk: list[int]) -> dict:
        """Write one PAD-right row; return its row-link fields (without the
        source-span fields, which the caller adds before emitting the
        complete JSON line)."""
        if self.tok_fh is None:
            self._open_shard(0)
        if self.row_in_shard >= self.cap_rows:
            self._close_shard()
            self._open_shard(self.shard + 1)
        row = array.array("H", chunk)
        if len(row) < T_SEQ:
            row.extend(array.array("H", [PAD_ID] * (T_SEQ - len(row))))
        if len(row) != T_SEQ:
            raise PackError("ROW_SHAPE", str(len(row)))
        self.tok_fh.write(row.tobytes())
        self.len_fh.write(struct.pack("<i", len(chunk)))
        link = {
            "row": self.rows_total,
            "shard": self.shard,
            "row_in_shard": self.row_in_shard,
            "len": len(chunk),
            "row_sha256": sha256_bytes(array.array("H", chunk).tobytes()),
        }
        self.row_in_shard += 1
        self.rows_total += 1
        return link

    def _close_shard(self) -> None:
        if self.tok_fh is None:
            return
        self.tok_fh.close()
        self.len_fh.close()
        self.tok_fh = None
        self.len_fh = None
        d = self._shard_dir(self.shard)
        tok_path = os.path.join(d, f"{self.split}_tokens.bin")
        len_path = os.path.join(d, f"{self.split}_len.bin")
        tok_bytes = os.path.getsize(tok_path)
        len_bytes = os.path.getsize(len_path)
        dir_bytes = sum(os.path.getsize(os.path.join(d, f))
                        for f in sorted(os.listdir(d)))
        self.shard_rows.append({
            "shard": self.shard,
            "rows": self.row_in_shard,
            "tokens_bytes": tok_bytes,
            "len_bytes": len_bytes,
            "dir_bytes": dir_bytes,
            "tokens_sha256": sha256_file(tok_path),
            "len_sha256": sha256_file(len_path),
        })

    def finish(self) -> list[dict]:
        self._close_shard()
        return self.shard_rows


def _emit_meta(arm: str, roles: dict, unk_id: int) -> bytes:
    meta = {
        "vocab_size": 16543,
        "max_seq_len": T_SEQ,
        "k_max": K_MAX,
        "pad_token": PAD_ID,
        "unk_token": unk_id,
        "sep_token": 3,
        "decide_token": 4,
        "lm_mode_required": 1,
        "option_roles": roles,
    }
    return json.dumps(meta, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def cmd_build(args) -> int:
    t0 = time.time()
    arm = args.arm
    pins = ARM_PINS[arm]
    if args.vocab_sha256 != pins["vocab_sha256"]:
        raise PackError("VOCAB_PIN_MISMATCH", arm)
    if args.role_image_sha256 != pins["role_image_sha256"]:
        raise PackError("ROLE_PIN_MISMATCH", arm)
    if args.unk_id != pins["unk_id"]:
        raise PackError("UNK_PIN_MISMATCH", arm)
    records = load_manifest(args.manifest, args.manifest_sha256)
    for i, rec in enumerate(records):
        rec["_ordinal"] = i
    assignment = load_split_assignment(args.split_assignment,
                                       args.split_assignment_sha256, records)

    if args.prereg:
        actual = sha256_file(args.prereg)
        if actual != args.prereg_sha256:
            raise PackError("PREREG_SHA_MISMATCH",
                            f"got {actual} want {args.prereg_sha256}")

    vocab_bytes = open(args.vocab, "rb").read()
    if sha256_bytes(vocab_bytes) != args.vocab_sha256:
        raise PackError("VOCAB_SHA_MISMATCH", args.vocab)

    # Derive roles in the main process too (fail-closed pin check before any
    # output is created).
    _init_worker(arm, args.vocab, args.vocab_sha256,
                 args.tokenizer_module, args.role_image_sha256, args.unk_id)
    roles = _W["roles"]
    meta_bytes = _emit_meta(arm, roles, args.unk_id)

    fresh_dir(args.out_dir)
    links = {}
    writers = {}
    for split in ("train", "val"):
        link_path = os.path.join(args.out_dir, f"row-links-{split}.jsonl")
        links[split] = open(link_path, "xb")
        os.chmod(link_path, 0o600)
        writers[split] = ShardWriter(args.out_dir, split, meta_bytes,
                                     vocab_bytes, args.max_pack_bytes)

    stats = {
        "files": 0, "files_train": 0, "files_val": 0,
        "tokens_total": 0, "unk_total": 0,
        "rows": {"train": 0, "val": 0},
        "full_rows": {"train": 0, "val": 0},
        "len_min": {"train": None, "val": None},
        "len_max": {"train": 0, "val": 0},
        "len_sum": {"train": 0, "val": 0},
    }
    error = None
    try:
        with Pool(processes=args.jobs,
                  initializer=_init_worker,
                  initargs=(arm, args.vocab, args.vocab_sha256,
                            args.tokenizer_module, args.role_image_sha256,
                            args.unk_id)) as pool:
            for ordinal, ids, unk, code in pool.imap(_encode_one, records,
                                                     chunksize=8):
                if code:
                    error = f"{code} at manifest ordinal {ordinal}"
                    break
                if arm == "nl1" and unk > 0:
                    error = (f"UNK_UNREACHABLE_VIOLATION at manifest ordinal "
                             f"{ordinal} (NL1 construction guarantees zero)")
                    break
                rec = records[ordinal]
                group, split = assignment[ordinal]
                w = writers[split]
                stats["files"] += 1
                stats["files_" + split] += 1
                stats["tokens_total"] += len(ids)
                stats["unk_total"] += unk
                start = 0
                while start < len(ids):
                    chunk = ids[start:start + T_SEQ]
                    link = w.write_row(chunk)
                    link["src"] = ordinal
                    link["src_sha256"] = rec["sha256"]
                    link["group"] = group
                    link["tok_start"] = start
                    link["tok_end"] = start + len(chunk)
                    links[split].write(
                        json.dumps(link, sort_keys=True).encode("utf-8") + b"\n")
                    start += len(chunk)
                    n = len(chunk)
                    stats["rows"][split] += 1
                    if n == T_SEQ:
                        stats["full_rows"][split] += 1
                    cur_min = stats["len_min"][split]
                    stats["len_min"][split] = n if cur_min is None else min(cur_min, n)
                    stats["len_max"][split] = max(stats["len_max"][split], n)
                    stats["len_sum"][split] += n
    finally:
        for split in ("train", "val"):
            links[split].close()

    if error:
        raise PackError("BUILD_STOPPED", error)

    shard_info = {}
    for split in ("train", "val"):
        shard_info[split] = writers[split].finish()

    report = {
        "schema": "nl1-stage1-lm-pack-build-v1",
        "aggregate_only": True,
        "arm": arm,
        "pins": {
            "manifest_sha256": args.manifest_sha256,
            "vocab_sha256": args.vocab_sha256,
            "role_image_sha256": args.role_image_sha256,
            "unk_id": args.unk_id,
            "tokenizer_modules": [{"path": p, "sha256": s}
                                   for p, s in args.tokenizer_module],
            "prereg_sha256": args.prereg_sha256,
            "split_rule": SPLIT_RULE,
            "split_assignment_sha256": args.split_assignment_sha256,
            "t_seq": T_SEQ,
            "k_max": K_MAX,
        },
        "counts": {
            "files": stats["files"],
            "files_train": stats["files_train"],
            "files_val": stats["files_val"],
            "tokens_total": stats["tokens_total"],
            "unk_total": stats["unk_total"],
            "rows": stats["rows"],
            "full_rows": stats["full_rows"],
        },
        "len_stats": {
            split: {
                "min": stats["len_min"][split],
                "max": stats["len_max"][split],
                "mean": (stats["len_sum"][split] / stats["rows"][split]
                         if stats["rows"][split] else 0),
            } for split in ("train", "val")
        },
        "shards": shard_info,
        "meta_sha256": sha256_bytes(meta_bytes),
        "vocab_sha256": sha256_bytes(vocab_bytes),
        "row_links_sha256": {
            split: sha256_file(os.path.join(args.out_dir,
                                            f"row-links-{split}.jsonl"))
            for split in ("train", "val")
        },
        "max_pack_bytes": args.max_pack_bytes,
        "elapsed_s": round(time.time() - t0, 1),
        "generated_utc": now_utc(),
        "producer_sha256": sha256_file(os.path.abspath(__file__)),
    }
    write_exclusive(os.path.join(args.out_dir, "report.json"),
                    json.dumps(report, indent=1, sort_keys=True).encode("utf-8"))
    print(json.dumps({"mode": "build", "arm": arm, "out_dir": args.out_dir,
                      "rows": stats["rows"], "files": stats["files"],
                      "tokens": stats["tokens_total"],
                      "unk": stats["unk_total"],
                      "meta_sha256": report["meta_sha256"]}))
    return 0


def main(argv=None) -> int:
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)

    p_re = sub.add_parser("rehash")
    p_re.add_argument("--manifest", required=True)
    p_re.add_argument("--manifest-sha256", required=True)
    p_re.add_argument("--out", required=True)
    p_re.add_argument("--jobs", type=int, default=16)
    p_re.set_defaults(func=cmd_rehash)

    p_b = sub.add_parser("build")
    p_b.add_argument("--arm", required=True, choices=sorted(ARM_PINS))
    p_b.add_argument("--manifest", required=True)
    p_b.add_argument("--manifest-sha256", required=True)
    p_b.add_argument("--vocab", required=True)
    p_b.add_argument("--vocab-sha256", required=True)
    p_b.add_argument("--role-image-sha256", required=True)
    p_b.add_argument("--unk-id", type=int, required=True)
    p_b.add_argument("--tokenizer-module", nargs=2, action="append",
                     required=True, metavar=("PATH", "SHA256"))
    p_b.add_argument("--prereg-sha256", required=True)
    p_b.add_argument("--prereg", default=None,
                     help="preregistration record path; when given, its "
                          "sha256 must equal --prereg-sha256")
    p_b.add_argument("--split-assignment", required=True,
                     help="pinned whole-group split assignment JSONL "
                          "(rule nl1-stage1-split-v2-groups)")
    p_b.add_argument("--split-assignment-sha256", required=True)
    p_b.add_argument("--out-dir", required=True)
    p_b.add_argument("--max-pack-bytes", type=int,
                     default=DEFAULT_MAX_PACK_BYTES)
    p_b.add_argument("--jobs", type=int, default=16)
    p_b.set_defaults(func=cmd_build)

    p_pr = sub.add_parser("probe")
    p_pr.add_argument("--build-dir", required=True)
    p_pr.add_argument("--out-dir", required=True)
    p_pr.add_argument("--train-rows", type=int, default=64)
    p_pr.add_argument("--val-rows", type=int, default=16)
    p_pr.set_defaults(func=cmd_probe)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except PackError as exc:
        print(json.dumps({"error": exc.code, "detail": str(exc)}),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
