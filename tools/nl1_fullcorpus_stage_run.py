#!/usr/bin/env python3
"""tools/nl1_fullcorpus_stage_run.py — opt-in deterministic full-shard staging
delegate for Colab (pod-nl1-fullcorpus-fix, lead assignment
private/lead-nl1-fullcorpus-fix-v1/ASSIGNMENT.md, required fix 2).

Dispatched ONLY from colab_run.py's opt-in --lm-full-corpus-stage parser/dispatch
path (the canonical pool invokes only colab_run.py). Default colab_run.py runs
never reach this module: they neither stage shards nor assemble data.

Why this exists: the approved NL1 Stage-1 LM packs are sharded
(private/pod-nl1-stage1-evidence/packs/{nl1,incumbent}/build-a/ with
train-shard-000, train-shard-001, val-shard-000; each shard dir is a complete
pack dir with meta.json + vocab.json + {split}_tokens.bin + {split}_len.bin).
The assembled train split exceeds the 768MiB per-upload cap, and the default
runners only package direct files in data/ into ONE tarball — so no full-shard
path existed. This delegate uploads EACH existing shard as its own
deterministic tarball within the cap and remotely assembles the complete
train/val data in exact deterministic order (train shard-000 then shard-001
..., row order within each shard unchanged; val is shard-000) by byte-exact
concatenation. Default runner behavior is unchanged; Modal is untouched.

Chunked upload (pod-nl1-upload-chunks, lead assignment
private/lead-nl1-upload-chunks-v1): the canonical colab CLI
(`colab upload`) base64-encodes the WHOLE file into a single PUT
(colab_cli ContentsClient.upload), and a 355529302 B whole-shard tarball PUT
failed twice (private/lead-nl1-upload-chunks-v1/failed-1117763e.log,
failed-f17087c1.log) while 16/64/128 MiB single PUTs all passed with remote
SHA verification (private/lead-nl1-stage1-checkpoint-fix-v1/colab-
diagnostics/SUMMARY.txt). Each deterministic shard tarball is therefore split
locally into ordered part files of at most UPLOAD_CHUNK_BYTES (64MiB =
67108864 B), every part is uploaded via the canonical colab CLI with per-part
and whole-tar cap checks, and the VM runner remotely concatenates the parts
in exact index order into a temporary tar OUTSIDE the extracted shard dir,
verifying per-part size+sha256 AND the whole-tar size+sha256 against the
manifest pins BEFORE any extraction. Missing, extra, corrupt, duplicate, or
misordered parts all fail closed. On any upload failure BOTH process stdout
and stderr are printed (the CLI reports the real error on stdout).

Fail-closed verification (local AND remote, same code path):
  - pack dir / shard dirs / files are regular, non-symlink, 0700/0600;
  - shard set is exactly train-shard-000..N-1 contiguous + val-shard-000
    (missing, extra, misordered, or duplicate shards fail);
  - each shard dir contains exactly meta.json, vocab.json, {split}_tokens.bin,
    {split}_len.bin; per-file size+sha256 pinned in the manifest;
  - meta.json / vocab.json byte-identical across ALL shards (arm identity);
  - row counts exact (len bytes = rows*4, tokens bytes = rows*T*2);
  - report.json (when present) cross-checked field-by-field (shards, pins);
  - every upload (repo tarball, each shard tarball part) <= 768MiB cap, checked
    locally before upload; each shard tarball part additionally <=
    UPLOAD_CHUNK_BYTES (64MiB) per-part cap;
  - remote reconstruction verifies the exact part set (missing/extra/
    duplicate/misnamed fail closed), each part's size+sha256 against its
    manifest pin while streaming in exact index order, and the reconstructed
    whole-tar size+sha256 against its manifest pin BEFORE extraction;
  - remote assembly re-verifies every extracted byte against the manifest,
    assembles by deterministic concatenation, re-verifies the assembled
    size+sha256+row counts, and prints markers the local side compares
    against the locally computed expectations (local/remote byte identity).

The module is import-safe (no side effects, no colab_run import at module
level — the SAME file is shipped to the VM and its assemble_stage() runs
there), so host tests exercise the exact remote code path. main(args) is the
local delegate entry (dispatched from colab_run.py); it imports colab_run
lazily. --stage-manifest-only verifies a pack and emits the deterministic
manifest + all staging SHAs with NO session, NO upload, NO GPU.
"""

import hashlib
import json
import math
import os
import re
import shlex
import stat
import sys
import tarfile

CAP_BYTES = 768 * 1024 * 1024  # 768MiB per-upload cap (805306368 bytes)
UPLOAD_CHUNK_BYTES = 64 * 1024 * 1024  # 67108864 B per uploaded shard-tar part
PART_INDEX_DIGITS = 5  # part names: {shard}.part-{index:05d}
MANIFEST_SCHEMA = "nl1-fullcorpus-stage-manifest-v1"
REPORT_SCHEMA = "nl1-stage1-lm-pack-build-v1"
SHARD_DIR_RE = re.compile(r"^(train|val)-shard-(\d{3})$")
ALLOWED_PACK_EXTRAS = ("report.json", "row-links-train.jsonl",
                       "row-links-val.jsonl")
SHARD_FILES = ("meta.json", "vocab.json")  # + {split}_tokens.bin/{split}_len.bin
MANIFEST_ARCNAME = "stage_manifest.json"
DELEGATE_ARCNAME = "tools/nl1_fullcorpus_stage_run.py"
REMOTE_STAGE_DIR = "/content/m5-fullcorpus-stage"
SPLITS = ("train", "val")


class StageError(Exception):
    """Fail-closed staging error (any verification failure)."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _lstat_mode(path: str) -> int:
    return stat.S_IMODE(os.lstat(path).st_mode)


def _require_real_dir(path: str, what: str, mode: int = 0o700) -> None:
    st = os.lstat(path)
    if not stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode):
        raise StageError(f"{what} is not a regular directory (symlink/reject): {path}")
    if stat.S_IMODE(st.st_mode) != mode:
        raise StageError(f"{what} mode {stat.S_IMODE(st.st_mode):04o} != {mode:04o}: {path}")


def _require_regular_file(path: str, what: str, mode: int = 0o600) -> None:
    st = os.lstat(path)
    if not stat.S_ISREG(st.st_mode) or stat.S_ISLNK(st.st_mode):
        raise StageError(f"{what} is not a regular file (symlink/reject): {path}")
    if stat.S_IMODE(st.st_mode) != mode:
        raise StageError(f"{what} mode {stat.S_IMODE(st.st_mode):04o} != {mode:04o}: {path}")


def _file_record(path: str) -> dict:
    return {"bytes": os.path.getsize(path), "sha256": sha256_file(path)}


def _parse_meta(meta_bytes: bytes) -> dict:
    try:
        meta = json.loads(meta_bytes.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as e:
        raise StageError(f"meta.json unparseable: {e}")
    if not isinstance(meta, dict):
        raise StageError("meta.json is not a JSON object")
    if meta.get("lm_mode_required") != 1:
        raise StageError("meta.json does not declare lm_mode_required=1 (not an LM pack)")
    for field in ("vocab_size", "max_seq_len", "k_max", "pad_token"):
        value = meta.get(field)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise StageError(f"meta.json field {field} missing/invalid")
    if meta["max_seq_len"] < 1 or meta["vocab_size"] < 1:
        raise StageError("meta.json max_seq_len/vocab_size must be >= 1")
    return meta


def verify_pack_dir(pack_dir: str) -> dict:
    """Verify an approved sharded LM pack build dir fail-closed and return the
    deterministic staging manifest dict. No writes, no network."""
    pack_dir = os.path.abspath(pack_dir)
    _require_real_dir(pack_dir, "pack dir")
    entries = sorted(os.listdir(pack_dir))
    shards = {"train": [], "val": []}  # split -> [(index, dir_name)]
    for name in entries:
        full = os.path.join(pack_dir, name)
        m = SHARD_DIR_RE.match(name)
        if m:
            _require_real_dir(full, f"shard dir {name}")
            shards[m.group(1)].append((int(m.group(2)), name))
        elif name in ALLOWED_PACK_EXTRAS:
            _require_regular_file(full, f"pack extra {name}")
        else:
            raise StageError(f"extra entry in pack dir (fail closed): {name}")
    # Exact shard sets: train 0..N-1 contiguous (N >= 1); val exactly [0].
    for split in SPLITS:
        indices = sorted(i for i, _ in shards[split])
        if split == "train":
            if not indices or indices != list(range(len(indices))):
                raise StageError(
                    f"train shards must be exactly shard-000..{len(indices)-1:03d} "
                    f"contiguous (missing/extra/misordered/duplicate); got {indices}")
        else:
            if indices != [0]:
                raise StageError(f"val must be exactly val-shard-000; got {indices}")
    if len(set(n for _, n in shards["train"] + shards["val"])) != \
            len(shards["train"]) + len(shards["val"]):
        raise StageError("duplicate shard dir names (fail closed)")

    # Per-shard verification + arm identity (meta/vocab byte-identical everywhere).
    meta_bytes = vocab_bytes = None
    meta_sha = vocab_sha = None
    max_seq_len = vocab_size = None
    split_manifest = {}
    for split in SPLITS:
        shard_records = []
        for index, name in sorted(shards[split]):
            d = os.path.join(pack_dir, name)
            want_files = sorted(SHARD_FILES + (f"{split}_tokens.bin",
                                               f"{split}_len.bin"))
            got_files = sorted(os.listdir(d))
            if got_files != want_files:
                raise StageError(
                    f"shard {name} file set {got_files} != expected {want_files} "
                    "(missing/extra file, fail closed)")
            files = {}
            for fname in want_files:
                full = os.path.join(d, fname)
                _require_regular_file(full, f"{name}/{fname}")
                files[fname] = _file_record(full)
            if meta_bytes is None:
                with open(os.path.join(d, "meta.json"), "rb") as f:
                    meta_bytes = f.read()
                with open(os.path.join(d, "vocab.json"), "rb") as f:
                    vocab_bytes = f.read()
                meta_sha = sha256_bytes(meta_bytes)
                vocab_sha = sha256_bytes(vocab_bytes)
                meta = _parse_meta(meta_bytes)
                max_seq_len = meta["max_seq_len"]
                vocab_size = meta["vocab_size"]
            else:
                with open(os.path.join(d, "meta.json"), "rb") as f:
                    if f.read() != meta_bytes:
                        raise StageError(f"shard {name} meta.json differs from the "
                                         "other shards (arm meta identity, fail closed)")
                with open(os.path.join(d, "vocab.json"), "rb") as f:
                    if f.read() != vocab_bytes:
                        raise StageError(f"shard {name} vocab.json differs from the "
                                         "other shards (arm vocab identity, fail closed)")
            len_bytes = files[f"{split}_len.bin"]["bytes"]
            tok_bytes = files[f"{split}_tokens.bin"]["bytes"]
            if len_bytes % 4 != 0:
                raise StageError(f"shard {name} len file size {len_bytes} not a "
                                 "multiple of 4")
            rows = len_bytes // 4
            if rows < 1:
                raise StageError(f"shard {name} has zero rows (invalid pack)")
            if tok_bytes != rows * max_seq_len * 2:
                raise StageError(
                    f"shard {name} tokens bytes {tok_bytes} != rows {rows} * T "
                    f"{max_seq_len} * 2 (row shape, fail closed)")
            dir_bytes = sum(rec["bytes"] for rec in files.values())
            if dir_bytes > CAP_BYTES:
                raise StageError(f"shard {name} dir bytes {dir_bytes} exceed the "
                                 f"{CAP_BYTES} cap")
            shard_records.append({"index": index, "dir": name, "rows": rows,
                                  "dir_bytes": dir_bytes, "files": files})
        split_manifest[split] = shard_records

    # report.json cross-check (when present): field-by-field against the
    # producer's own report (corruption/tamper detector + pin collector).
    report_pins = None
    report_path = os.path.join(pack_dir, "report.json")
    if os.path.exists(report_path):
        try:
            with open(report_path, "rb") as f:
                report = json.loads(f.read().decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as e:
            raise StageError(f"report.json unparseable: {e}")
        if report.get("schema") != REPORT_SCHEMA:
            raise StageError(f"report.json schema {report.get('schema')!r} != "
                             f"{REPORT_SCHEMA!r}")
        if report.get("meta_sha256") != meta_sha:
            raise StageError("report.json meta_sha256 != actual meta.json sha256 "
                             "(corrupt/tampered pack, fail closed)")
        if report.get("vocab_sha256") != vocab_sha:
            raise StageError("report.json vocab_sha256 != actual vocab.json sha256 "
                             "(corrupt/tampered pack, fail closed)")
        rep_shards = report.get("shards")
        if not isinstance(rep_shards, dict):
            raise StageError("report.json missing shards map")
        for split in SPLITS:
            rep_list = rep_shards.get(split)
            mine = split_manifest[split]
            if not isinstance(rep_list, list) or len(rep_list) != len(mine):
                raise StageError(f"report.json {split} shard count mismatch "
                                 "(missing/extra shard, fail closed)")
            for rep, rec in zip(rep_list, mine):
                for key in ("shard", "rows", "tokens_bytes", "len_bytes",
                            "tokens_sha256", "len_sha256"):
                    want = {"shard": rec["index"], "rows": rec["rows"],
                            "tokens_bytes": rec["files"][f"{split}_tokens.bin"]["bytes"],
                            "len_bytes": rec["files"][f"{split}_len.bin"]["bytes"],
                            "tokens_sha256": rec["files"][f"{split}_tokens.bin"]["sha256"],
                            "len_sha256": rec["files"][f"{split}_len.bin"]["sha256"]}[key]
                    if rep.get(key) != want:
                        raise StageError(
                            f"report.json {split} shard {rec['index']} field {key} "
                            f"{rep.get(key)!r} != actual {want!r} (corrupt/tampered/"
                            "misordered pack, fail closed)")
        pins = report.get("pins") or {}
        report_pins = {
            "arm": report.get("arm"),
            "role_image_sha256": pins.get("role_image_sha256"),
            "vocab_sha256": pins.get("vocab_sha256"),
            "manifest_sha256": pins.get("manifest_sha256"),
            "split_rule": pins.get("split_rule"),
            "prereg_sha256": pins.get("prereg_sha256"),
            "producer_sha256": report.get("producer_sha256"),
            "row_links_sha256": report.get("row_links_sha256"),
        }

    # Expected assembled records: deterministic concatenation in shard order.
    splits_out = {}
    for split in SPLITS:
        records = split_manifest[split]
        rows_total = sum(r["rows"] for r in records)
        assembled = {}
        for kind in ("tokens", "len"):
            fname = f"{split}_{kind}.bin"
            h = hashlib.sha256()
            total = 0
            for rec in records:
                path = os.path.join(pack_dir, rec["dir"], fname)
                with open(path, "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        h.update(chunk)
                        total += len(chunk)
            assembled[fname] = {"bytes": total, "sha256": h.hexdigest()}
        splits_out[split] = {"shards": records, "rows_total": rows_total,
                             "assembled": assembled}

    return {
        "schema": MANIFEST_SCHEMA,
        "cap_bytes": CAP_BYTES,
        "pack_dir": pack_dir,
        "arm": (report_pins or {}).get("arm"),
        "meta_sha256": meta_sha,
        "vocab_sha256": vocab_sha,
        "max_seq_len": max_seq_len,
        "vocab_size": vocab_size,
        "lm_mode_required": 1,
        "report_pins": report_pins,
        "splits": splits_out,
    }


def manifest_bytes(manifest: dict) -> bytes:
    """Deterministic manifest serialization (same input -> same bytes/SHA)."""
    return (json.dumps(manifest, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=False) + "\n").encode("utf-8")


def write_manifest(manifest: dict, out_path: str) -> str:
    """Write the manifest 0600 (parent dir 0700) and return its sha256."""
    data = manifest_bytes(manifest)
    parent = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(parent, exist_ok=True)
    os.chmod(parent, 0o700)
    with open(out_path, "wb") as f:
        f.write(data)
    os.chmod(out_path, 0o600)
    return sha256_bytes(data)


def _add_tar_file(tar: tarfile.TarFile, full: str, arcname: str, mode: int) -> None:
    st = os.lstat(full)
    info = tarfile.TarInfo(arcname)
    info.size = st.st_size
    info.mtime = 0
    info.mode = mode
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.type = tarfile.REGTYPE
    with open(full, "rb") as f:
        tar.addfile(info, f)


def _add_tar_dir(tar: tarfile.TarFile, arcname: str, mode: int = 0o700) -> None:
    info = tarfile.TarInfo(arcname)
    info.mtime = 0
    info.mode = mode
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.type = tarfile.DIRTYPE
    tar.addfile(info)


def build_deterministic_tarball(dest: str, entries) -> int:
    """Byte-deterministic tar.gz (mtime=0, sorted entries, gzip mtime=0).

    entries: list of (local_abspath, arcname, kind) with kind in
    {"file", "dir"}; files carry their local mode. Returns the byte size.
    """
    import gzip
    with open(dest, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w") as tar:
                for full, arcname, kind in entries:
                    if kind == "dir":
                        _add_tar_dir(tar, arcname)
                    else:
                        _add_tar_file(tar, full, arcname,
                                     _lstat_mode(full) & 0o777)
    return os.path.getsize(dest)


def build_shard_tarball(shard_dir: str, dest: str) -> int:
    """One shard dir -> one deterministic tarball (arcname = shard dir name)."""
    shard_dir = os.path.abspath(shard_dir)
    name = os.path.basename(shard_dir)
    entries = [(shard_dir, name, "dir")]
    for fname in sorted(os.listdir(shard_dir)):
        entries.append((os.path.join(shard_dir, fname), f"{name}/{fname}", "file"))
    return build_deterministic_tarball(dest, entries)


def check_upload_cap(path: str, cap: int = CAP_BYTES) -> None:
    """Fail closed if an upload artifact exceeds the per-upload cap."""
    size = os.path.getsize(path)
    if size > cap:
        raise StageError(f"upload artifact {path} is {size} bytes > cap {cap} "
                         "(fail closed; do not raise the cap without lead approval)")


def chunk_plan(total_bytes: int, chunk_bytes: int = UPLOAD_CHUNK_BYTES) -> list:
    """Ordered part sizes splitting total_bytes into parts of at most
    chunk_bytes. Exact multiples yield NO empty trailing part; a remainder
    yields one final short part. Pure function (no I/O). Fail closed on
    invalid input."""
    if not isinstance(total_bytes, int) or isinstance(total_bytes, bool) \
            or total_bytes < 1:
        raise StageError(f"chunk plan needs a positive byte count, got "
                         f"{total_bytes!r} (fail closed)")
    if not isinstance(chunk_bytes, int) or isinstance(chunk_bytes, bool) \
            or chunk_bytes < 1:
        raise StageError(f"chunk plan needs a positive chunk size, got "
                         f"{chunk_bytes!r} (fail closed)")
    sizes = []
    remaining = total_bytes
    while remaining > 0:
        take = min(chunk_bytes, remaining)
        sizes.append(take)
        remaining -= take
    return sizes


def part_name(shard: str, index: int) -> str:
    """Canonical ordered part file name for one shard tarball part."""
    return f"{shard}.part-{index:0{PART_INDEX_DIGITS}d}"


def check_part_cap(path: str, cap: int = UPLOAD_CHUNK_BYTES) -> None:
    """Fail closed if an upload part exceeds the per-part chunk cap."""
    size = os.path.getsize(path)
    if size > cap:
        raise StageError(f"upload part {path} is {size} bytes > per-part chunk "
                         f"cap {cap} (fail closed)")


def compute_upload_plan(manifest: dict, work_dir: str, write_parts: bool = False,
                        chunk_bytes: int = UPLOAD_CHUNK_BYTES) -> list:
    """Build every shard's existing deterministic tarball in work_dir, split
    each into ordered <= chunk_bytes part files, and pin the whole-tar
    size+sha256 plus the per-part size+sha256 plan into each shard record's
    manifest "upload" metadata (no local paths are serialized). Returns the
    local upload jobs in exact deterministic order (train shards by index,
    then val). No network. Deterministic: same pack -> same pins.

    The whole-tar 768MiB cap (check_upload_cap) and the per-part chunk cap
    (check_part_cap) are both enforced fail-closed here and again in main()
    before every upload.
    """
    pack_dir = manifest.get("pack_dir")
    if not pack_dir:
        raise StageError("manifest lacks pack_dir (fail closed)")
    os.makedirs(work_dir, exist_ok=True)
    parts_dir = os.path.join(work_dir, "parts")
    if write_parts:
        os.makedirs(parts_dir, exist_ok=True)
        os.chmod(parts_dir, 0o700)
    jobs = []
    for split in SPLITS:
        for rec in manifest["splits"][split]["shards"]:
            name = rec["dir"]
            shard_dir = os.path.join(pack_dir, name)
            tar_path = os.path.join(work_dir, f"{name}.tar.gz")
            size = build_shard_tarball(shard_dir, tar_path)
            check_upload_cap(tar_path)  # existing 768MiB whole-tar cap
            tsha = sha256_file(tar_path)
            sizes = chunk_plan(size, chunk_bytes)
            parts = []
            with open(tar_path, "rb") as fi:
                for index, want in enumerate(sizes):
                    data = fi.read(want)
                    if len(data) != want:
                        raise StageError(f"short read splitting {name} part "
                                         f"{index} (fail closed)")
                    prec = {"index": index, "name": part_name(name, index),
                            "bytes": want, "sha256": sha256_bytes(data)}
                    if write_parts:
                        ppath = os.path.join(parts_dir, prec["name"])
                        with open(ppath, "wb") as fo:
                            fo.write(data)
                        os.chmod(ppath, 0o600)
                        check_part_cap(ppath, chunk_bytes)
                        prec["path"] = ppath
                    parts.append(prec)
                if fi.read(1):
                    raise StageError(f"trailing bytes after last part of {name} "
                                     "(fail closed)")
            rec["upload"] = {
                "chunk_bytes": chunk_bytes,
                "tarball": {"bytes": size, "sha256": tsha},
                "parts": [{k: p[k] for k in ("index", "name", "bytes", "sha256")}
                          for p in parts],
            }
            jobs.append({"shard": name, "split": split, "tar_path": tar_path,
                         "tar_bytes": size, "tar_sha256": tsha, "parts": parts})
    return jobs


def _load_stage_manifest(manifest_path: str) -> dict:
    with open(manifest_path, "rb") as f:
        manifest = json.loads(f.read().decode("utf-8"))
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise StageError(f"manifest schema {manifest.get('schema')!r} != "
                         f"{MANIFEST_SCHEMA!r}")
    return manifest


def _validated_upload_meta(rec: dict, cap_bytes: int) -> dict:
    """Fail-closed validation of one shard record's manifest upload metadata."""
    name = rec["dir"]
    up = rec.get("upload")
    if not isinstance(up, dict):
        raise StageError(f"shard {name} lacks upload metadata in the manifest "
                         "(fail closed)")
    chunk_bytes = up.get("chunk_bytes")
    if not isinstance(chunk_bytes, int) or isinstance(chunk_bytes, bool) \
            or chunk_bytes < 1:
        raise StageError(f"shard {name} upload chunk_bytes invalid (fail closed)")
    tar = up.get("tarball")
    if not isinstance(tar, dict):
        raise StageError(f"shard {name} upload tarball pin missing (fail closed)")
    tar_bytes, tar_sha = tar.get("bytes"), tar.get("sha256")
    if not isinstance(tar_bytes, int) or isinstance(tar_bytes, bool) \
            or tar_bytes < 1:
        raise StageError(f"shard {name} upload tarball bytes invalid (fail closed)")
    if not isinstance(tar_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", tar_sha):
        raise StageError(f"shard {name} upload tarball sha256 invalid (fail closed)")
    if tar_bytes > cap_bytes:
        raise StageError(f"shard {name} tarball {tar_bytes} bytes > cap "
                         f"{cap_bytes} (fail closed)")
    parts = up.get("parts")
    if not isinstance(parts, list) or not parts:
        raise StageError(f"shard {name} upload parts missing/empty (fail closed)")
    seen_names = set()
    total = 0
    for position, p in enumerate(parts):
        if not isinstance(p, dict):
            raise StageError(f"shard {name} upload part {position} invalid "
                             "(fail closed)")
        if p.get("index") != position:
            raise StageError(f"shard {name} upload parts misordered at position "
                             f"{position} (fail closed)")
        if p.get("name") != part_name(name, position):
            raise StageError(f"shard {name} upload part {position} name "
                             f"{p.get('name')!r} != canonical (fail closed)")
        if p["name"] in seen_names:
            raise StageError(f"shard {name} duplicate upload part name "
                             f"{p['name']!r} (fail closed)")
        seen_names.add(p["name"])
        pbytes, psha = p.get("bytes"), p.get("sha256")
        if not isinstance(pbytes, int) or isinstance(pbytes, bool) \
                or pbytes < 1 or pbytes > chunk_bytes:
            raise StageError(f"shard {name} upload part {position} bytes "
                             f"{pbytes!r} outside 1..{chunk_bytes} (fail closed)")
        if not isinstance(psha, str) or not re.fullmatch(r"[0-9a-f]{64}", psha):
            raise StageError(f"shard {name} upload part {position} sha256 "
                             "invalid (fail closed)")
        total += pbytes
    if total != tar_bytes:
        raise StageError(f"shard {name} upload parts sum {total} != tarball "
                         f"bytes {tar_bytes} (fail closed)")
    if len(parts) != len(chunk_plan(tar_bytes, chunk_bytes)):
        raise StageError(f"shard {name} upload part count != chunk plan "
                         "(fail closed)")
    return up


def reconstruct_shard_tarballs(stage_dir: str, manifest_path: str) -> list:
    """Remotely (or locally, in tests) reconstruct every shard tarball from
    its uploaded part files, fail-closed, BEFORE any extraction.

    stage_dir holds the flat uploaded part files; the reconstructed temporary
    tars are written to stage_dir/{shard}.tar.gz, OUTSIDE the extracted shard
    dir the caller uses. For each shard in exact manifest order (train shards
    by index, then val):
      - the directory listing must contain exactly the expected part set
        (missing, extra, duplicate-index, or misnamed parts fail closed;
        stale same-name tarballs are overwritten);
      - parts are streamed in exact index order, each part's size+sha256
        verified against its manifest pin (corrupt/misordered parts fail
        closed), and concatenated into the temporary tar;
      - the reconstructed whole-tar size+sha256 is verified against the
        manifest pin BEFORE the caller extracts anything.
    Returns [{"name", "tar_path", "part_paths"}, ...] in manifest order.
    """
    manifest = _load_stage_manifest(manifest_path)
    cap_bytes = manifest.get("cap_bytes")
    if not isinstance(cap_bytes, int) or cap_bytes < 1:
        raise StageError("manifest cap_bytes missing/invalid (fail closed)")
    st = os.lstat(stage_dir)
    if not stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode):
        raise StageError("stage dir is not a real directory (fail closed)")
    ordered = []
    for split in SPLITS:
        for rec in manifest["splits"][split]["shards"]:
            ordered.append(rec)
    ups = {rec["dir"]: _validated_upload_meta(rec, cap_bytes) for rec in ordered}
    expected_parts = {p["name"] for up in ups.values() for p in up["parts"]}
    expected_tars = {f"{name}.tar.gz" for name in ups}

    # Exact part-set check on the directory listing (fail closed).
    got = sorted(os.listdir(stage_dir))
    part_re = re.compile(r"^(?P<shard>.+)\.part-(?P<idx>\d+)$")
    seen = {}
    for entry in got:
        if entry in expected_parts or entry in expected_tars:
            if entry in expected_parts:
                seen[entry] = True
            continue
        m = part_re.match(entry)
        if m and m.group("shard") in ups:
            idx = int(m.group("idx"))
            canonical = part_name(m.group("shard"), idx)
            if canonical in expected_parts:
                raise StageError(f"duplicate/misnamed upload part {entry!r} "
                                 f"(canonical name is {canonical!r}, fail closed)")
            raise StageError(f"extra upload part {entry!r} not in the manifest "
                             "plan (fail closed)")
        raise StageError(f"unexpected entry in stage dir {entry!r} (fail closed)")
    missing = sorted(expected_parts - set(seen))
    if missing:
        raise StageError(f"missing upload parts (fail closed): {missing}")

    # Reconstruct each shard tarball in exact manifest order.
    out = []
    for rec in ordered:
        name = rec["dir"]
        up = ups[name]
        tar_path = os.path.join(stage_dir, f"{name}.tar.gz")
        tmp_path = tar_path + ".tmp"
        h = hashlib.sha256()
        total = 0
        part_paths = []
        with open(tmp_path, "wb") as fo:
            for p in up["parts"]:
                ppath = os.path.join(stage_dir, p["name"])
                part_paths.append(ppath)
                pst = os.lstat(ppath)
                if not stat.S_ISREG(pst.st_mode) or stat.S_ISLNK(pst.st_mode):
                    raise StageError(f"upload part {p['name']} is not a regular "
                                     "file (symlink/reject, fail closed)")
                ph = hashlib.sha256()
                ptotal = 0
                with open(ppath, "rb") as fi:
                    for chunk in iter(lambda: fi.read(1 << 20), b""):
                        fo.write(chunk)
                        ph.update(chunk)
                        h.update(chunk)
                        ptotal += len(chunk)
                        total += len(chunk)
                if ptotal != p["bytes"] or ph.hexdigest() != p["sha256"]:
                    raise StageError(f"upload part {p['name']} size/sha256 "
                                     f"{ptotal}/{ph.hexdigest()} != manifest pin "
                                     f"{p['bytes']}/{p['sha256']} (corrupt or "
                                     "misordered part, fail closed)")
        if total != up["tarball"]["bytes"] or \
                h.hexdigest() != up["tarball"]["sha256"]:
            raise StageError(f"reconstructed {name} tarball size/sha256 "
                             f"{total}/{h.hexdigest()} != manifest pin "
                             f"{up['tarball']['bytes']}/{up['tarball']['sha256']} "
                             "(fail closed BEFORE extraction)")
        os.replace(tmp_path, tar_path)
        out.append({"name": name, "tar_path": tar_path, "part_paths": part_paths})
    return out


def _report_upload_failure(what: str, up) -> None:
    """Print BOTH process streams on upload failure: the canonical colab CLI
    frequently reports the real error on stdout while stderr stays empty."""
    print(f"error: {what} upload failed (rc={up.returncode})", file=sys.stderr)
    print("--- colab stdout ---", file=sys.stderr)
    print(up.stdout if up.stdout else "(empty)", file=sys.stderr)
    print("--- colab stderr ---", file=sys.stderr)
    print(up.stderr if up.stderr else "(empty)", file=sys.stderr)


def _ensure_remote_stage_parent(auth, session, colab_run, tmpdir: str) -> int:
    """Create and verify the remote part-upload parent before any part upload.

    The canonical contents API does not create missing parents (a missing
    parent reproduces HTTP 500). The remote exec must succeed AND print the
    exact readiness marker after verifying a real directory; otherwise fail
    closed with both process streams preserved. Returns 0 on success, 1 on
    failure.
    """
    runner = os.path.join(tmpdir, "create_stage_parent.py")
    with open(runner, "w") as f:
        f.write(
            "import os, stat\n"
            f"path = {REMOTE_STAGE_DIR!r}\n"
            "os.makedirs(path, exist_ok=True)\n"
            "st = os.lstat(path)\n"
            "if not stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode):\n"
            "    raise SystemExit('stage parent is not a real directory')\n"
            "print('STAGE_PARENT_READY=' + path, flush=True)\n"
        )
    up = colab_run.run_colab(
        auth, ["exec", "-s", session, "-f", runner, "--timeout", "60"],
        timeout=120)
    marker = f"STAGE_PARENT_READY={REMOTE_STAGE_DIR}"
    marker_present = marker in (up.stdout or "").splitlines()
    if up.returncode == 0 and marker_present:
        print(f"stage parent ready: {REMOTE_STAGE_DIR}")
        return 0
    print(f"error: stage parent creation fail-closed (rc={up.returncode}, "
          f"expected marker {marker!r}, present={marker_present})",
          file=sys.stderr)
    print("--- colab stdout ---", file=sys.stderr)
    print(up.stdout if up.stdout else "(empty)", file=sys.stderr)
    print("--- colab stderr ---", file=sys.stderr)
    print(up.stderr if up.stderr else "(empty)", file=sys.stderr)
    return 1


def _print_stage_summary(manifest: dict, msha: str) -> None:
    """Print the deterministic staging summary (manifest + upload pins)."""
    print(f"stage manifest sha256={msha}")
    print(f"stage meta_sha256={manifest['meta_sha256']}")
    print(f"stage vocab_sha256={manifest['vocab_sha256']}")
    for split in SPLITS:
        sm = manifest["splits"][split]
        print(f"stage {split}: shards="
              f"{[r['dir'] for r in sm['shards']]} rows_total={sm['rows_total']}")
        for fname, rec in sorted(sm["assembled"].items()):
            print(f"stage assembled {fname}: bytes={rec['bytes']} "
                  f"sha256={rec['sha256']}")
        for rec in sm["shards"]:
            up = rec.get("upload")
            if up:
                print(f"stage shard {rec['dir']}: tarball bytes="
                      f"{up['tarball']['bytes']} sha256={up['tarball']['sha256']} "
                      f"parts={len(up['parts'])} chunk_bytes={up['chunk_bytes']}")
                for p in up["parts"]:
                    print(f"stage shard {rec['dir']} part {p['index']}: "
                          f"name={p['name']} bytes={p['bytes']} "
                          f"sha256={p['sha256']}")


def _verify_extracted_shard(stage_src: str, rec: dict,
                            manifest: dict) -> str:
    """Verify one extracted shard dir against the manifest; return its path.

    Extracted FILES must be regular, non-symlink, exactly 0600 (tarfile
    preserves file modes) with manifest byte identity. Extracted DIRS must be
    real non-symlink dirs with no group/other write bits: tarfile applies the
    process umask to directory modes on extraction (0700 -> 0755 under umask
    022), so the strict 0700 dir check is enforced on the LOCAL pack (the
    authoritative approved data) and on the ASSEMBLED data dir below, while
    the remote extracted copies are checked for hygiene + byte identity.
    """
    name = rec["dir"]
    d = os.path.join(stage_src, name)
    st = os.lstat(d)
    if not stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode):
        raise StageError(f"extracted shard {name} is not a real directory "
                         "(symlink/reject, fail closed)")
    if stat.S_IMODE(st.st_mode) & 0o022:
        raise StageError(f"extracted shard {name} mode "
                         f"{stat.S_IMODE(st.st_mode):04o} has group/other write "
                         "bits (fail closed)")
    want = sorted(rec["files"].keys())
    got = sorted(os.listdir(d))
    if got != want:
        raise StageError(f"extracted shard {name} file set {got} != manifest "
                         f"{want} (missing/extra file, fail closed)")
    for fname in want:
        full = os.path.join(d, fname)
        _require_regular_file(full, f"extracted {name}/{fname}")
        rec_file = rec["files"][fname]
        if os.path.getsize(full) != rec_file["bytes"]:
            raise StageError(f"extracted {name}/{fname} size mismatch vs manifest "
                             "(corrupt upload, fail closed)")
        if sha256_file(full) != rec_file["sha256"]:
            raise StageError(f"extracted {name}/{fname} sha256 mismatch vs manifest "
                             "(corrupt upload, fail closed)")
    if rec["files"]["meta.json"]["sha256"] != manifest["meta_sha256"]:
        raise StageError(f"extracted shard {name} meta.json != manifest pin")
    if rec["files"]["vocab.json"]["sha256"] != manifest["vocab_sha256"]:
        raise StageError(f"extracted shard {name} vocab.json != manifest pin")
    return d


def assemble_stage(stage_src: str, manifest_path: str, data_dir: str) -> dict:
    """Remotely (or locally, in tests) assemble the complete train/val data
    from extracted shard dirs in exact deterministic order, fail-closed.

    stage_src contains the extracted shard dirs; manifest_path is the staging
    manifest; data_dir is created fresh (0700) with the assembled pack files
    (0600). Returns a marker record for the VM runner / local verification.
    """
    with open(manifest_path, "rb") as f:
        manifest = json.loads(f.read().decode("utf-8"))
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise StageError(f"manifest schema {manifest.get('schema')!r} != "
                         f"{MANIFEST_SCHEMA!r}")
    # stage_src hygiene (the VM runner creates it with default umask modes;
    # the strict 0700/0600 checks apply to the local pack and the assembled
    # data dir below).
    st = os.lstat(stage_src)
    if not stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode):
        raise StageError("stage src is not a real directory (fail closed)")
    if stat.S_IMODE(st.st_mode) & 0o022:
        raise StageError("stage src has group/other write bits (fail closed)")

    # Exact extracted shard set (missing/extra/duplicate fail closed), in
    # deterministic order: train shards by index, then val.
    ordered = []
    for split in SPLITS:
        for rec in manifest["splits"][split]["shards"]:
            ordered.append((split, rec))
    want_names = sorted(rec["dir"] for _, rec in ordered)
    got_names = sorted(os.listdir(stage_src))
    if got_names != want_names:
        raise StageError(f"extracted shard set {got_names} != manifest "
                         f"{want_names} (missing/extra/duplicate, fail closed)")

    shard_paths = {}
    for _split, rec in ordered:
        shard_paths[rec["dir"]] = _verify_extracted_shard(stage_src, rec,
                                                         manifest)

    if os.path.exists(data_dir):
        raise StageError(f"data dir already exists (stale data, fail closed): "
                         f"{data_dir}")
    os.makedirs(data_dir, exist_ok=False)
    os.chmod(data_dir, 0o700)

    # Arm files: byte-identical across shards (verified above); copy from the
    # first train shard.
    first_train = manifest["splits"]["train"]["shards"][0]["dir"]
    for fname in ("meta.json", "vocab.json"):
        src = os.path.join(shard_paths[first_train], fname)
        dst = os.path.join(data_dir, fname)
        with open(src, "rb") as fi, open(dst, "wb") as fo:
            for chunk in iter(lambda: fi.read(1 << 20), b""):
                fo.write(chunk)
        os.chmod(dst, 0o600)

    # Deterministic assembly: byte-exact concatenation in shard order
    # (train shard-000 then shard-001 ..., row order within each shard
    # unchanged; val is shard-000).
    markers = []
    for split in SPLITS:
        split_man = manifest["splits"][split]
        for kind in ("tokens", "len"):
            fname = f"{split}_{kind}.bin"
            dst = os.path.join(data_dir, fname)
            h = hashlib.sha256()
            total = 0
            with open(dst, "wb") as fo:
                for rec in split_man["shards"]:
                    src = os.path.join(shard_paths[rec["dir"]], fname)
                    with open(src, "rb") as fi:
                        for chunk in iter(lambda: fi.read(1 << 20), b""):
                            fo.write(chunk)
                            h.update(chunk)
                            total += len(chunk)
            os.chmod(dst, 0o600)
            want = split_man["assembled"][fname]
            if total != want["bytes"] or h.hexdigest() != want["sha256"]:
                raise StageError(
                    f"assembled {fname} size/sha256 {total}/{h.hexdigest()} != "
                    f"manifest {want['bytes']}/{want['sha256']} (assembly "
                    "integrity, fail closed)")
            markers.append((f"STAGE_ASSEMBLED_{split.upper()}_{kind.upper()}_BYTES",
                            total))
            markers.append((f"STAGE_ASSEMBLED_{split.upper()}_{kind.upper()}_SHA256",
                            h.hexdigest()))
        # Exact row counts: len bytes = rows*4, tokens bytes = rows*T*2.
        rows_total = split_man["rows_total"]
        len_bytes = os.path.getsize(os.path.join(data_dir, f"{split}_len.bin"))
        tok_bytes = os.path.getsize(os.path.join(data_dir, f"{split}_tokens.bin"))
        if len_bytes != rows_total * 4:
            raise StageError(f"assembled {split} len bytes {len_bytes} != rows "
                             f"{rows_total} * 4")
        if tok_bytes != rows_total * manifest["max_seq_len"] * 2:
            raise StageError(f"assembled {split} tokens bytes {tok_bytes} != rows "
                             f"{rows_total} * T {manifest['max_seq_len']} * 2")
        markers.append((f"STAGE_ASSEMBLED_{split.upper()}_ROWS", rows_total))
    markers.append(("STAGE_META_SHA256", manifest["meta_sha256"]))
    markers.append(("STAGE_VOCAB_SHA256", manifest["vocab_sha256"]))
    # Post-assembly permission verification (fail closed): the assembled data
    # dir is 0700 and every assembled file is 0600.
    if stat.S_IMODE(os.lstat(data_dir).st_mode) != 0o700:
        raise StageError("assembled data dir mode != 0700 (fail closed)")
    for fname in sorted(os.listdir(data_dir)):
        full = os.path.join(data_dir, fname)
        if stat.S_IMODE(os.lstat(full).st_mode) != 0o600:
            raise StageError(f"assembled {fname} mode != 0600 (fail closed)")
    return {"markers": markers, "data_dir": data_dir}


def expected_markers(manifest: dict) -> dict:
    """Local expectation for every marker assemble_stage prints."""
    out = {}
    for split in SPLITS:
        split_man = manifest["splits"][split]
        for kind in ("tokens", "len"):
            fname = f"{split}_{kind}.bin"
            rec = split_man["assembled"][fname]
            out[f"STAGE_ASSEMBLED_{split.upper()}_{kind.upper()}_BYTES"] = rec["bytes"]
            out[f"STAGE_ASSEMBLED_{split.upper()}_{kind.upper()}_SHA256"] = rec["sha256"]
        out[f"STAGE_ASSEMBLED_{split.upper()}_ROWS"] = split_man["rows_total"]
    out["STAGE_META_SHA256"] = manifest["meta_sha256"]
    out["STAGE_VOCAB_SHA256"] = manifest["vocab_sha256"]
    return out


# ---------------------------------------------------------------------------
# VM runner (executed on the Colab VM via `colab exec -f`). Extracts the repo
# tarball + every shard tarball, runs the SHIPPED copy of this module's
# assemble_stage (the exact code path the host tests exercise), prints the
# assembly markers, then runs the canonical build+train command against the
# assembled data/ directory. String concatenation only where format braces
# would collide.
# ---------------------------------------------------------------------------
VM_RUNNER_TEMPLATE = '''
import hashlib, os, shutil, subprocess, sys, tarfile

WORKDIR = {workdir!r}
REPO_TARBALL = {repo_tarball!r}
STAGE_DIR = {stage_dir!r}
MANIFEST_REL = {manifest_rel!r}
STAGE_SRC = {stage_src!r}
DATA_DIR = {data_dir!r}
RUN_CMD = {run_cmd!r}
WANT_CHECKPOINT = {want_checkpoint!r}

if os.path.isdir(WORKDIR):
    shutil.rmtree(WORKDIR)
os.makedirs(WORKDIR, exist_ok=True)
with tarfile.open(REPO_TARBALL) as t:
    t.extractall(WORKDIR, filter="data")
os.remove(REPO_TARBALL)
os.chdir(WORKDIR)
print("extracted repo to", WORKDIR, flush=True)

# O1 delivery (reviewer residual; hold-permitted iteration): verify the
# shipped init file's SHA256 against the allowlist-pinned value BEFORE any
# build/train step. init.bin arrives inside the repo tarball at WORKDIR root.
INIT_EXPECT_SHA = {init_expect_sha!r}
if INIT_EXPECT_SHA:
    p = os.path.join(WORKDIR, "init.bin")
    if not os.path.isfile(p):
        print("INIT_FROM_REMOTE_ERROR=init.bin missing", flush=True)
        sys.exit(3)
    with open(p, "rb") as f:
        idata = f.read()
    isha = hashlib.sha256(idata).hexdigest()
    print("INIT_FROM_REMOTE_SIZE=" + str(len(idata)), flush=True)
    print("INIT_FROM_REMOTE_SHA256=" + isha, flush=True)
    if isha != INIT_EXPECT_SHA:
        print("INIT_FROM_REMOTE_ERROR=sha256 mismatch", flush=True)
        sys.exit(3)
    print("INIT_FROM_REMOTE_VERIFIED=1", flush=True)

sys.path.insert(0, os.path.join(WORKDIR, "tools"))
import nl1_fullcorpus_stage_run as stage

MANIFEST_PATH = os.path.join(WORKDIR, MANIFEST_REL)

# Reconstruct every shard tarball from its uploaded parts, fail-closed:
# exact part set, per-part size+sha256 against manifest pins, concatenation
# in exact index order, whole-tar size+sha256 verified BEFORE any extraction.
# The temporary tars live in STAGE_DIR, OUTSIDE the extracted shard dir.
try:
    reconstructed = stage.reconstruct_shard_tarballs(STAGE_DIR, MANIFEST_PATH)
except stage.StageError as e:
    print("STAGE_ERROR=" + str(e), flush=True)
    sys.exit(1)
for rec in reconstructed:
    print("reconstructed shard tarball " + rec["name"] + " from "
          + str(len(rec["part_paths"])) + " parts", flush=True)

os.makedirs(STAGE_SRC, exist_ok=True)
for rec in reconstructed:
    with tarfile.open(rec["tar_path"]) as t:
        t.extractall(STAGE_SRC, filter="data")
    os.remove(rec["tar_path"])
    for part_path in rec["part_paths"]:
        os.remove(part_path)
    print("extracted shard tarball " + rec["name"], flush=True)

try:
    record = stage.assemble_stage(STAGE_SRC, MANIFEST_PATH, DATA_DIR)
except stage.StageError as e:
    print("STAGE_ERROR=" + str(e), flush=True)
    sys.exit(1)
for key, value in record["markers"]:
    print(key + "=" + str(value), flush=True)
print("STAGE_OK=1", flush=True)

missing = [t for t in ("cmake", "g++", "make") if shutil.which(t) is None]
if missing:
    print("installing missing build tools:", missing, flush=True)
    subprocess.run(["apt-get", "update", "-qq"], check=False)
    subprocess.run(["apt-get", "install", "-y", "-qq",
                    "cmake", "build-essential"], check=False)

if shutil.which("nvidia-smi"):
    r = subprocess.run(["nvidia-smi"], capture_output=True, text=True,
                       errors="replace")
    print(r.stdout or r.stderr, flush=True)
else:
    print("nvidia-smi not found; no GPU visible", flush=True)

print("running:", RUN_CMD, flush=True)
proc = subprocess.Popen(["bash", "-c", RUN_CMD],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, errors="replace")
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
print("=== REMOTE EXIT: " + str(rc) + " ===", flush=True)

# Optional checkpoint retention: report remote size+sha256 so the local
# delegate can download and verify BEFORE stopping the session. String
# concatenation only: this template is str.format()-ed.
if WANT_CHECKPOINT and rc == 0:
    ckpt = os.path.join(WORKDIR, "checkpoint.bin")
    if os.path.isfile(ckpt):
        with open(ckpt, "rb") as f:
            data = f.read()
        print("CHECKPOINT_REMOTE_SIZE=" + str(len(data)), flush=True)
        print("CHECKPOINT_REMOTE_SHA256=" + hashlib.sha256(data).hexdigest(),
              flush=True)
    else:
        print("CHECKPOINT_REMOTE_ERROR=checkpoint.bin missing after run",
              flush=True)
sys.exit(rc)
'''


def _parse_stage_markers(text: str) -> dict:
    markers = {}
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("STAGE_") and "=" in line:
            key, value = line.split("=", 1)
            markers[key] = value
    return markers


def _retain_checkpoint(args, colab_run, auth, session, text: str) -> int:
    """Download and verify a requested checkpoint before session stop."""
    size, sha = colab_run.parse_remote_checkpoint(text)
    if size is None or sha is None:
        print("error: --checkpoint-out requested but the remote run reported "
              "no checkpoint markers (the save may have failed)", file=sys.stderr)
        return 1
    out_path = os.path.abspath(args.checkpoint_out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    print(f"downloading checkpoint to {out_path} before stopping the session...")
    colab_run.download_checkpoint(auth, session, out_path)
    if not colab_run.verify_checkpoint(out_path, size, sha):
        return 1
    print(f"checkpoint retained at {out_path} (size={size} sha256={sha})")
    return 0


def verify_integrated_probe(text: str, manifest: dict,
                            expected_steps: int):
    """Fail-closed verification of the combined real-data/device probe log.

    Returns (error_or_None, details_or_None). The numeric envelope is the one
    pinned in private/lead-nl1-remediation-v1/PROBE-DESIGN.md before submit.
    """
    try:
        def require(condition, message):
            if not condition:
                raise ValueError(message)

        markers = {}
        device_checks = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if line.startswith(("LM_PROBE_", "LM_SANITY_PROBE_")) and "=" in line:
                key, value = line.split("=", 1)
                require(key not in markers, f"duplicate integrated marker {key}")
                markers[key] = value
            match = re.fullmatch(r"CAUSAL_ATTN_DEVICE_PROBE_OK checks=(\d+)", line)
            if match:
                device_checks.append(int(match.group(1)))
        require(len(device_checks) == 1 and device_checks[0] > 0,
                "exact CAUSAL_ATTN_DEVICE_PROBE_OK device marker required "
                "(host-sim does not count)")
        require(markers.get("LM_SANITY_PROBE_MARKERS_OK") == "1",
                "LM_SANITY_PROBE_MARKERS_OK=1 missing")

        float_keys = (
            "LM_PROBE_INITIAL_TRAIN_NLL", "LM_PROBE_FINAL_TRAIN_NLL",
            "LM_PROBE_INITIAL_VAL_NLL", "LM_PROBE_FINAL_VAL_NLL",
        )
        int_keys = (
            "LM_PROBE_TRAIN_SOURCE_ROW",
            "LM_PROBE_INITIAL_TRAIN_ROWS", "LM_PROBE_FINAL_TRAIN_ROWS",
            "LM_PROBE_INITIAL_TRAIN_PREDICTED", "LM_PROBE_FINAL_TRAIN_PREDICTED",
            "LM_PROBE_INITIAL_VAL_ROWS", "LM_PROBE_FINAL_VAL_ROWS",
            "LM_PROBE_INITIAL_VAL_PREDICTED", "LM_PROBE_FINAL_VAL_PREDICTED",
            "LM_PROBE_INITIAL_VAL_ZERO_ROWS", "LM_PROBE_FINAL_VAL_ZERO_ROWS",
        )
        values = {}
        for key in float_keys:
            require(key in markers, f"missing {key}")
            values[key] = float(markers[key])
            require(math.isfinite(values[key]), f"nonfinite {key}")
        for key in int_keys:
            require(key in markers, f"missing {key}")
            values[key] = int(markers[key])

        def colon_matches(name):
            return re.findall(rf"(?m)^{re.escape(name)}:\s*(\S+)\s*$", text)

        def colon_one(name):
            found = colon_matches(name)
            require(len(found) == 1, f"expected exactly one {name}: metric")
            return found[0]

        steps = int(colon_one("num_steps"))
        require(steps == expected_steps and steps > 0,
                f"num_steps {steps} != expected {expected_steps}")
        final_val_printed = float(colon_one("val_lm_nll"))
        final_train_printed = float(colon_one("train_lm_nll"))
        require(math.isfinite(final_val_printed) and
                math.isfinite(final_train_printed),
                "nonfinite final autoresearch NLL metric")
        require(abs(final_val_printed - values["LM_PROBE_FINAL_VAL_NLL"]) <= 1e-6,
                "val_lm_nll and LM_PROBE_FINAL_VAL_NLL disagree")
        require(int(colon_one("val_predicted")) ==
                values["LM_PROBE_FINAL_VAL_PREDICTED"],
                "val_predicted and final probe counter disagree")

        loaded = re.findall(
            r"(?m)^loaded \(LM\): (\d+) train examples, (\d+) val examples, "
            r"max_seq_len=(\d+)\s*$", text)
        require(len(loaded) == 1, "expected exactly one loaded (LM) identity line")
        train_rows, val_rows, max_seq_len = map(int, loaded[0])
        require(train_rows == manifest["splits"]["train"]["rows_total"] and
                val_rows == manifest["splits"]["val"]["rows_total"] and
                max_seq_len == manifest["max_seq_len"],
                "loaded LM rows/shape differ from the pinned stage manifest")
        require(colon_one("role_image_sha256") ==
                manifest["report_pins"]["role_image_sha256"],
                "role image identity mismatch")
        require(colon_one("vocab_sha256") == manifest["vocab_sha256"],
                "vocab identity mismatch")
        lm_meta = re.findall(r"(?m)^lm_meta: vocab_size=(\d+) ", text)
        require(len(lm_meta) == 1 and int(lm_meta[0]) == manifest["vocab_size"],
                "LM meta vocab_size mismatch")

        require(values["LM_PROBE_TRAIN_SOURCE_ROW"] >= 0 and
                values["LM_PROBE_TRAIN_SOURCE_ROW"] < train_rows,
                "probe train source row out of range")
        require(values["LM_PROBE_INITIAL_TRAIN_ROWS"] == 1 and
                values["LM_PROBE_FINAL_TRAIN_ROWS"] == 1,
                "probe train row counter must be exactly one")
        require(values["LM_PROBE_INITIAL_VAL_ROWS"] == val_rows and
                values["LM_PROBE_FINAL_VAL_ROWS"] == val_rows,
                "initial/final probe val did not visit the full probe pack")
        for split in ("TRAIN", "VAL"):
            initial = values[f"LM_PROBE_INITIAL_{split}_PREDICTED"]
            final = values[f"LM_PROBE_FINAL_{split}_PREDICTED"]
            require(initial > 0 and initial == final,
                    f"initial/final {split.lower()} predicted counter mismatch")
        require(values["LM_PROBE_INITIAL_VAL_ZERO_ROWS"] ==
                values["LM_PROBE_FINAL_VAL_ZERO_ROWS"],
                "initial/final val zero-row counter mismatch")

        initial_val = values["LM_PROBE_INITIAL_VAL_NLL"]
        final_val = values["LM_PROBE_FINAL_VAL_NLL"]
        ln_v = math.log(manifest["vocab_size"])
        lower = max(1.0, 0.10 * ln_v)
        upper = ln_v + 1.0
        require(lower <= final_val <= upper,
                f"final val NLL {final_val} outside [{lower},{upper}]")
        require(final_val >= 0.10 * initial_val,
                f"final val NLL {final_val} collapsed from initial {initial_val}")
        return None, {
            "causal_checks": device_checks[0], "steps": steps,
            "train_rows": train_rows, "val_rows": val_rows,
            "val_predicted": values["LM_PROBE_FINAL_VAL_PREDICTED"],
            "initial_train_nll": values["LM_PROBE_INITIAL_TRAIN_NLL"],
            "final_train_nll": values["LM_PROBE_FINAL_TRAIN_NLL"],
            "initial_val_nll": initial_val, "final_val_nll": final_val,
            "ln_v": ln_v, "envelope_lower": lower, "envelope_upper": upper,
        }
    except (KeyError, TypeError, ValueError) as e:
        return str(e), None


def _validate_args(args) -> str:
    """Delegate validation. Returns an error string, or None when OK."""
    if not getattr(args, "lm_full_corpus_stage", None):
        return "--lm-full-corpus-stage PACK_BUILD_DIR is required"
    if getattr(args, "lm_device_probe", False):
        return "--lm-device-probe and --lm-full-corpus-stage are mutually exclusive"
    if getattr(args, "causal_attn_probe", False):
        if getattr(args, "stage_manifest_only", None):
            return "--causal-attn-probe cannot be combined with manifest-only mode"
        if getattr(args, "checkpoint_out", None):
            return "integrated causal probe does not retain a checkpoint"
        if getattr(args, "max_steps", 0) <= 0:
            return "integrated causal probe requires --max-steps > 0"
        try:
            train_tokens = shlex.split(getattr(args, "train_args", "") or "")
        except ValueError as e:
            return f"invalid --train-args: {e}"
        for flag, want in (("--lm-mode", "1"), ("--lm-sanity-probe", "1")):
            if train_tokens.count(flag) != 1:
                return f"integrated causal probe requires exactly one {flag} {want}"
            index = train_tokens.index(flag)
            if index + 1 >= len(train_tokens) or train_tokens[index + 1] != want:
                return f"integrated causal probe requires {flag} {want}"
        if "--init-from" in train_tokens:
            return "integrated causal probe requires fresh initialization"
        if "--eval-batches" in train_tokens:
            index = train_tokens.index("--eval-batches")
            if index + 1 >= len(train_tokens) or train_tokens[index + 1] != "0":
                return "integrated causal probe requires full probe-pack val"
    for flag in ("infer", "build_only", "eval_only", "role_row_fallback",
                 "a1_pool", "strict_seq_len"):
        if getattr(args, flag, None):
            return (f"--{flag.replace('_', '-')} is not allowed in full-corpus "
                    "staging mode")
    if getattr(args, "probe_out", None):
        return "--probe-out is probe-mode only"
    if (getattr(args, "stage_manifest_only", None) and
            getattr(args, "checkpoint_out", None)):
        return ("--checkpoint-out requires a full-corpus training run, "
                "not manifest-only mode")
    if not getattr(args, "stage_manifest_only", None):
        if args.time_budget is None or args.time_budget <= 0:
            return ("--time-budget is required for a full-corpus staging run "
                    "(the pool's single time budget remains authoritative)")
    # D1 fix (lead ruling 2026-12-28, lead-entry-denied-20261228.md): the
    # reviewer proved plain full-corpus runs left --init-from completely
    # ungated here. Enforce the fail-closed allowlist; default runs (no
    # --init-from) are unchanged.
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import stage2_init_guard
    except ImportError as e:
        if "--init-from" in (getattr(args, "train_args", "") or ""):
            return f"stage2_init_guard unavailable ({e}); --init-from rejected"
        return None
    try:
        entry = stage2_init_guard.check_init_submit(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            getattr(args, "train_args", "") or "")
    except stage2_init_guard.InitGuardError as e:
        return f"init-from submit rejected by stage2_init_guard: {e}"
    if entry is not None:
        # O1 delivery fix (reviewer residual; hold-permitted iteration): the
        # delegate now DELIVERS an allowlist-verified init — stash it for
        # main(), which ships the file as init.bin in the repo tarball and
        # rewrites --init-from to the shipped name with the sha flag; the VM
        # runner verifies the delivered bytes before any build/train step
        # (mirrors the colab_run/modal_run delivery wiring).
        args._init_entry = entry
        info = stage2_init_guard.extract_init_from(
            getattr(args, "train_args", "") or "")
        args._init_local = os.path.abspath(info["path"])
        args.train_args = stage2_init_guard.rewrite_init_args_for_remote(
            getattr(args, "train_args", "") or "", entry["sha256"])
    return None



def _data_dir_guard(worktree: str):
    """Full-run guard: a NON-EMPTY worktree data/ dir is an ambiguous data
    source (the staged shards are the only data source in this mode; the
    delegate tarball never ships data/). An empty dir is harmless. Returns an
    error string, or None when OK."""
    data = os.path.join(worktree, "data")
    if os.path.isdir(data) and os.listdir(data):
        return ("worktree data/ is non-empty; full-corpus staging mode requires "
                "an empty worktree data/ (the staged shards are the only data "
                "source; fail closed)")
    return None


def _git_identity_guard(worktree: str):
    """Full-run guard: clean-commit identity. Returns (head, error-or-None)."""
    import subprocess
    head = subprocess.run(["git", "-C", worktree, "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", worktree, "status", "--porcelain"],
                          capture_output=True, text=True).stdout
    if dirty:
        return head, "worktree is dirty; commit before staging (fail closed)"
    return head, None


def main(args) -> int:
    """Local delegate entry (dispatched from colab_run.py). Returns exit code."""
    import subprocess
    import tempfile

    err = _validate_args(args)
    if err:
        print(f"error: {err}", file=sys.stderr)
        return 2

    # Lazy imports: this module is also shipped to the VM, where colab_run is
    # absent; the VM only calls assemble_stage (no colab_run dependency).
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    import colab_run

    pack_dir = os.path.abspath(args.lm_full_corpus_stage)
    worktree = repo_root

    # 1. Verify the pack fail-closed and build the deterministic manifest.
    try:
        manifest = verify_pack_dir(pack_dir)
    except StageError as e:
        print(f"error: pack verification failed: {e}", file=sys.stderr)
        return 2

    # 2. Manifest-only mode: pure local verification + manifest emit for
    #    review; no session, no upload, no GPU, no worktree guards. The
    #    deterministic upload plan (whole-tar + per-part pins) is computed
    #    locally so the emitted manifest is byte-identical to a full run's.
    if getattr(args, "stage_manifest_only", None):
        tmpdir = tempfile.mkdtemp(prefix="nl1_fullcorpus_stage_manifest_")
        try:
            try:
                compute_upload_plan(manifest, tmpdir, write_parts=False)
            except StageError as e:
                print(f"error: upload plan failed: {e}", file=sys.stderr)
                return 2
            mbytes = manifest_bytes(manifest)
            msha = sha256_bytes(mbytes)
            _print_stage_summary(manifest, msha)
            out_path = os.path.abspath(args.stage_manifest_only)
            try:
                written_sha = write_manifest(manifest, out_path)
            except OSError as e:
                print(f"error: cannot write manifest: {e}", file=sys.stderr)
                return 2
            assert written_sha == msha
            head = subprocess.run(["git", "-C", worktree, "rev-parse", "HEAD"],
                                  capture_output=True, text=True).stdout.strip()
            print(f"LM_FULL_CORPUS_STAGE_MANIFEST_OK path={out_path} "
                  f"sha256={msha} head={head}")
            return 0
        finally:
            subprocess.run(["rm", "-rf", tmpdir], check=False)

    # 3. Full-run guards: unambiguous data source + clean-commit identity.
    guard = _data_dir_guard(worktree)
    if guard:
        print(f"error: {guard}", file=sys.stderr)
        return 2
    head, guard = _git_identity_guard(worktree)
    if guard:
        print(f"error: {guard}", file=sys.stderr)
        return 2
    print(f"stage identity: head={head}")

    tmpdir = tempfile.mkdtemp(prefix="nl1_fullcorpus_stage_")
    auth = args.auth
    session = args.session
    try:
        # 4. Deterministic shard tarballs split into ordered <=64MiB parts,
        #    cap-checked, with whole-tar + per-part pins bound into the
        #    manifest BEFORE it is serialized and shipped.
        try:
            jobs = compute_upload_plan(manifest, tmpdir, write_parts=True)
        except StageError as e:
            print(f"error: upload plan failed: {e}", file=sys.stderr)
            return 2
        mbytes = manifest_bytes(manifest)
        msha = sha256_bytes(mbytes)
        _print_stage_summary(manifest, msha)

        # 5. Repo tarball: FILE_PATHS + this delegate + the manifest.
        repo_tar = os.path.join(tmpdir, "repo.tar.gz")
        entries = []
        for rel in colab_run.FILE_PATHS:
            full = os.path.join(repo_root, rel)
            if not os.path.isfile(full):
                print(f"error: ship-list file missing: {rel}", file=sys.stderr)
                return 2
            entries.append((full, rel, "file"))
        entries.append((os.path.abspath(__file__), DELEGATE_ARCNAME, "file"))
        manifest_local = os.path.join(tmpdir, MANIFEST_ARCNAME)
        with open(manifest_local, "wb") as f:
            f.write(mbytes)
        os.chmod(manifest_local, 0o600)
        entries.append((manifest_local, MANIFEST_ARCNAME, "file"))
        if getattr(args, "_init_local", None):
            # O1 delivery: ship the allowlist-verified init as init.bin in the
            # repo tarball (the VM runner verifies its SHA before any step).
            if not os.path.isfile(args._init_local):
                print("error: init file missing at ship time: "
                      + str(args._init_local), file=sys.stderr)
                return 2
            entries.append((args._init_local, "init.bin", "file"))
            print("shipping allowlist-verified init as init.bin (sha256 "
                  + args._init_entry["sha256"] + ")")
        size = build_deterministic_tarball(repo_tar, entries)
        check_upload_cap(repo_tar)
        print(f"packed repo tarball ({size} bytes) sha256={sha256_file(repo_tar)}")

        # 6. Session + repo upload.
        colab_run.ensure_session(auth, session, args.gpu)
        print("uploading repo tarball...")
        up = colab_run.run_colab(auth, ["upload", "-s", session, repo_tar,
                                        colab_run.REMOTE_TARBALL], timeout=900)
        if up.returncode != 0:
            _report_upload_failure("repo tarball", up)
            return 1

        # 6b. The contents API does not create missing remote parents. Create
        #     and verify REMOTE_STAGE_DIR before ANY part upload, fail-closed.
        rc = _ensure_remote_stage_parent(auth, session, colab_run, tmpdir)
        if rc != 0:
            return rc

        # 7. Per-shard tarball parts, cap-checked, uploaded via the canonical
        #    colab CLI in exact deterministic order (train shards by index,
        #    then val; parts by ascending index within each shard).
        for job in jobs:
            name = job["shard"]
            for part in job["parts"]:
                part_path = part["path"]
                try:
                    check_part_cap(part_path)  # 64MiB per-part cap
                    check_upload_cap(part_path)  # existing 768MiB cap
                except StageError as e:
                    print(f"error: {e}", file=sys.stderr)
                    return 2
                remote = f"{REMOTE_STAGE_DIR}/{part['name']}"
                print(f"uploading shard {name} part {part['name']} "
                      f"({part['bytes']} bytes)...")
                up = colab_run.run_colab(auth, ["upload", "-s", session,
                                                part_path, remote], timeout=900)
                if up.returncode != 0:
                    _report_upload_failure(
                        f"shard {name} part {part['name']}", up)
                    return 1

        # 8. VM runner: reconstruct + verify + assemble + canonical build/train.
        run_cmd = colab_run.build_run_command(args)
        stage_src = colab_run.REMOTE_WORKDIR + "/.stage_src"
        data_dir = colab_run.REMOTE_WORKDIR + "/data"
        runner_src = VM_RUNNER_TEMPLATE.format(
            workdir=colab_run.REMOTE_WORKDIR,
            repo_tarball=colab_run.REMOTE_TARBALL,
            stage_dir=REMOTE_STAGE_DIR,
            manifest_rel=MANIFEST_ARCNAME,
            stage_src=stage_src,
            data_dir=data_dir,
            run_cmd=run_cmd,
            want_checkpoint=bool(args.checkpoint_out),
            init_expect_sha=(args._init_entry["sha256"]
                             if getattr(args, "_init_entry", None) else None),
        )
        runner_path = os.path.join(tmpdir, "vm_runner.py")
        with open(runner_path, "w") as f:
            f.write(runner_src)
        print(f"running full-corpus staged run on Colab session '{session}'...")
        print(f"stage run_cmd: {run_cmd}")
        result = colab_run.run_colab(
            auth, ["exec", "-s", session, "-f", runner_path, "--timeout", "0"],
            timeout=args.exec_timeout)
        print(result.stdout)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        rc = result.returncode

        # 9. Local/remote byte identity: every remote assembly marker must
        #    equal the locally computed expectation from the manifest.
        if rc == 0:
            markers = _parse_stage_markers(result.stdout)
            if markers.get("STAGE_OK") != "1":
                print("error: remote run exited 0 but STAGE_OK=1 is absent "
                      "(fail closed)", file=sys.stderr)
                rc = 1
            else:
                expected = expected_markers(manifest)
                for key, want in expected.items():
                    got = markers.get(key)
                    if got != str(want):
                        print(f"error: remote marker {key}={got!r} != local "
                              f"expectation {want!r} (local/remote byte identity, "
                              "fail closed)", file=sys.stderr)
                        rc = 1
                if rc == 0:
                    print(f"LM_FULL_CORPUS_STAGE_OK head={head} "
                          f"manifest_sha256={msha} markers_verified="
                          f"{len(expected)}")
        if rc == 0 and getattr(args, "causal_attn_probe", False):
            probe_error, details = verify_integrated_probe(
                result.stdout, manifest, args.max_steps)
            if probe_error:
                print(f"error: integrated causal probe verification failed: "
                      f"{probe_error} (fail closed)", file=sys.stderr)
                rc = 1
            else:
                print("LM_INTEGRATED_CAUSAL_PROBE_OK head=" + head +
                      " manifest_sha256=" + msha + " details=" +
                      json.dumps(details, sort_keys=True, separators=(",", ":")))
        # 10. Optional checkpoint retention must finish BEFORE the finally
        #    block stops the session. Missing/mismatched markers fail closed.
        if rc == 0 and getattr(args, "checkpoint_out", None):
            rc = _retain_checkpoint(args, colab_run, auth, session, result.stdout)
        return rc
    finally:
        if not getattr(args, "keep_session", False):
            print(f"stopping session '{session}'...")
            colab_run.run_colab(auth, ["stop", "-s", session], timeout=60)
        subprocess.run(["rm", "-rf", tmpdir], check=False)


if __name__ == "__main__":
    print("error: this delegate is dispatched from colab_run.py "
          "--lm-full-corpus-stage (the canonical pool invokes only colab_run.py)",
          file=sys.stderr)
    sys.exit(2)
