#!/usr/bin/env python3
"""r3 incumbent-control RuleTaker CWA K=2 rebuild (seat pod-ruletaker-control).

Implements lead Option C ruling
private/lead-newline-v1/RULETAKER-R3-CONTROL-REBUILD-RULING-2026-12-28.md
SHA256 3571971f82ce173fe6362bf1d37e4dff6015ee9b71c2f41360b6b25c166ae455:
CPU-only reconstruction of the incumbent-control RuleTaker CWA K=2 track at
the exact r3 identity:

  vocab        0d1f53a3ec4c6899430648f6af6d3036c9d05a213df79b242d60e1a59908af00
               (V=16,543; from private/pod-nl1-residual-evidence/build-r3/
               packs/incumbent/build-a/train-shard-000/vocab.json)
  meta         5043fb1496b50ba297848e99b6b7171b62f646ec6d97b5fd37e4ef86a007fa44
               (r3 identity pin; same source dir meta.json)
  role image   113f0aa513e7c4211e468a4b9d44a303700bf5762c684881a7eed67063a0a2af
  format.py    f043c57c35a1433f4a6386d6f337deb346d8505bc0330ed07b052d197ff11a9e
  format_nl1.py 5c6c70fec62dff04eb837126cb738e3c9545ef4302742965e6a76441f29ea2e4
  producer     50ad982bc1edc75bd6e9c0e82b1c2a49dfeb439e4cd24526ac4bcda9d871444e
               (tools/nl1_stage1_lm_pack.py @ 9d9048f)
  unk_id=-1, T=4096, k_max=8

Source: existing screened RuleTaker pack-a at
/home/carlid/dev/m5-external-data/nl1-ruletaker-20261227 (read-only),
release cdae8778… / sharding addendum 3595716f….

All fresh outputs (binary packs + aggregate evidence) go under
private/pod-ruletaker-control-evidence (0700/0600). No raw row text, no row
IDs, no keys in aggregate evidence. CPU-only: no GPU/Modal/training/
score.py/rig-main. Derived OWA NOT APPROVED. Stage-2 entry denial 97570e15…
remains active.

Subcommands (delegate to patched final_build/shard_build unless noted):
  verify-pins        r3-specific fail-closed pin verification
  hashlink           199,764/199,764 screened A1 hash-link + 49/244 quarantine
  scan --split S     T4096 length stats + reject-yield (incumbent r3 arm)
  build-shard ...    sharded binary build (train-shard-000/001, val, test)
  build-fullref      evidence-only full-train reference
  concat-proof       shard concat == fullref byte identity
  compare-sharded    double-build byte identity + manifest field diff
  shard-scan ...     per-shard T4096 scan
  shard-scan-proof   shard scans concat == global scan
  scan-reproof ...   val/test scan reproof
  group-leak-proof   zero train/val/test group leaks
  shard-crosscheck ... len.bin/meta vs scan agreement
  shard-spotcheck ...  independent binary-content spot check
  shard-manifest ...   shard-aware arm manifest
  review-packet      aggregate review packet with exact SHAs
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# ---------------------------------------------------------------------------
# r3 identity pins (from lead ruling SHA256 3571971f…)
# ---------------------------------------------------------------------------
RIG = Path("/home/carlid/dev/m5-rig")
MY_EVIDENCE = RIG / "private" / "pod-ruletaker-control-evidence"
MY_OUT = MY_EVIDENCE / "packs"          # binary pack outputs (fresh)
MY_INPUTS = MY_EVIDENCE / "inputs"      # SHA-verified input copies

R3_VOCAB_SHA = "0d1f53a3ec4c6899430648f6af6d3036c9d05a213df79b242d60e1a59908af00"
R3_VOCAB_SIZE = 16543
R3_ROLE_IMAGE = "113f0aa513e7c4211e468a4b9d44a303700bf5762c684881a7eed67063a0a2af"
R3_META_SHA = "5043fb1496b50ba297848e99b6b7171b62f646ec6d97b5fd37e4ef86a007fa44"
R3_PRODUCER_SHA = "50ad982bc1edc75bd6e9c0e82b1c2a49dfeb439e4cd24526ac4bcda9d871444e"
R3_PRODUCER_COMMIT = "9d9048f"
R3_UNK_ID = -1
RULING_SHA = "3571971f82ce173fe6362bf1d37e4dff6015ee9b71c2f41360b6b25c166ae455"

R3_SRC_DIR = (RIG / "private" / "pod-nl1-residual-evidence" / "build-r3" /
              "packs" / "incumbent" / "build-a" / "train-shard-000")
R3_VOCAB_SRC = R3_SRC_DIR / "vocab.json"
R3_META_SRC = R3_SRC_DIR / "meta.json"

RULING_PATH = RIG / "private" / "lead-newline-v1" / "RULETAKER-R3-CONTROL-REBUILD-RULING-2026-12-28.md"

# ---------------------------------------------------------------------------
# Patch final_build module constants for the r3 incumbent identity.
# Must happen BEFORE importing shard_build (which does `import final_build as fb`).
# ---------------------------------------------------------------------------
import final_build as fb  # noqa: E402

# Evidence + output routing: fresh outputs only under my evidence root.
# fb.PACK_A, fb.ZIP_PATH, fb.SCREEN_REPORT, fb.QUARANTINE_LIST, fb.EXTRACTED_MANIFEST
# were computed at module load from the original DATA and still point to the
# read-only source — verified below in verify-pins.
_fb_orig_DATA = fb.DATA
fb.EVIDENCE = MY_EVIDENCE
fb.DATA = MY_OUT                    # build outputs redirect here (call-time lookup)
fb.INCUMBENT_VOCAB_SHA = R3_VOCAB_SHA
fb.INCUMBENT_VOCAB_SIZE = R3_VOCAB_SIZE
fb.INCUMBENT_ROLE_IMAGE = R3_ROLE_IMAGE
fb.INCUMBENT_VOCAB_SRC = R3_VOCAB_SRC
fb.INCUMBENT_VOCAB_COPY = MY_INPUTS / "incumbent-vocab.json"
fb.ARM_VOCAB_SHA["incumbent"] = R3_VOCAB_SHA
fb.ARM_ROLE_IMAGE["incumbent"] = R3_ROLE_IMAGE
fb.ARM_VOCAB_SIZE["incumbent"] = R3_VOCAB_SIZE
fb.ARMS = ("incumbent",)            # this seat owns only the r3 incumbent control

# r3-specific arm metadata (extends the default incumbent-word-level meta)
_fb_orig_arm_tokenizer_meta = fb.arm_tokenizer_meta


def _r3_arm_tokenizer_meta(arm: str, vocab_sha: str, role_image: str) -> dict:
    m = _fb_orig_arm_tokenizer_meta(arm, vocab_sha, role_image)
    if arm == "incumbent":
        m["r3_identity"] = {
            "vocab_sha256": R3_VOCAB_SHA,
            "meta_sha256": R3_META_SHA,
            "role_image_sha256": R3_ROLE_IMAGE,
            "producer_sha256": R3_PRODUCER_SHA,
            "producer_commit": R3_PRODUCER_COMMIT,
            "unk_id": R3_UNK_ID,
            "ruling_sha256": RULING_SHA,
        }
    return m


fb.arm_tokenizer_meta = _r3_arm_tokenizer_meta

import shard_build as sb  # noqa: E402  (imports final_build as fb — already patched)

# shard_build computed ADDENDUM_PATH from fb.RIG at module load — unaffected.
# sb functions reference fb.DATA / fb.EVIDENCE at call time — already patched.


# ---------------------------------------------------------------------------
# r3-specific verify-pins
# ---------------------------------------------------------------------------
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_verify_pins() -> int:
    """Fail-closed verification of every r3 identity pin and source input."""
    checks = []

    def check(what: str, path: Path, expected: str) -> None:
        actual = _sha256_file(path) if path.exists() else "MISSING"
        checks.append({"what": what, "path": str(path),
                       "expected_sha256": expected, "actual_sha256": actual,
                       "ok": actual == expected})

    # lead ruling
    check("r3 control ruling", RULING_PATH, RULING_SHA)
    # r3 identity inputs (read-only prior evidence)
    check("r3 vocab.json (source)", R3_VOCAB_SRC, R3_VOCAB_SHA)
    check("r3 meta.json (source, identity pin)", R3_META_SRC, R3_META_SHA)
    # producer @ pinned commit
    r = subprocess.run(["git", "-C", str(RIG / "wt" / "pod-ruletaker-control"),
                        "show", f"{R3_PRODUCER_COMMIT}:tools/nl1_stage1_lm_pack.py"],
                       capture_output=True)
    producer_sha = hashlib.sha256(r.stdout).hexdigest()
    checks.append({"what": f"producer tools/nl1_stage1_lm_pack.py @{R3_PRODUCER_COMMIT}",
                   "path": f"git:{R3_PRODUCER_COMMIT}:tools/nl1_stage1_lm_pack.py",
                   "expected_sha256": R3_PRODUCER_SHA,
                   "actual_sha256": producer_sha,
                   "ok": producer_sha == R3_PRODUCER_SHA})
    # format.py / format_nl1.py via the pinned native worktree
    check("format.py (native WT)",
          fb.NATIVE_WT / "evals" / "od-adapter" / "format.py", fb.FMT_SHA)
    check("format_nl1.py (native WT)",
          fb.NATIVE_WT / "evals" / "od-adapter" / "format_nl1.py", fb.FMT_NL1_SHA)
    # native worktree HEAD + clean
    head = fb.git_head(fb.NATIVE_WT)
    clean = fb.git_clean(fb.NATIVE_WT)
    checks.append({"what": "native worktree HEAD+clean", "path": str(fb.NATIVE_WT),
                   "expected_sha256": fb.NATIVE_COMMIT, "actual_sha256": head,
                   "ok": head == fb.NATIVE_COMMIT and clean})
    # read-only source inputs (original DATA paths — module-load-time constants)
    check("dataset zip", fb.ZIP_PATH, fb.ZIP_SHA)
    check("screen report", fb.SCREEN_REPORT, fb.SCREEN_REPORT_SHA)
    check("quarantine list", fb.QUARANTINE_LIST, fb.QUARANTINE_LIST_SHA)
    check("pack-a manifest.json", fb.PACK_A / "manifest.json", fb.PACK_MANIFEST_SHA)
    for name, sha in fb.PACK_FILE_SHAS.items():
        check(f"pack-a {name}", fb.PACK_A / name, sha)
    check("sharding addendum", sb.ADDENDUM_PATH, sb.ADDENDUM_SHA)
    check("stage2 release doc", fb.RELEASE_DOC, fb.RELEASE_DOC_SHA)
    # confirm PACK_A still points at the read-only source (not redirected)
    pack_a_ok = str(fb.PACK_A).startswith(str(_fb_orig_DATA))
    checks.append({"what": "PACK_A read-only source routing", "path": str(fb.PACK_A),
                   "expected_sha256": str(_fb_orig_DATA / "pack-a"),
                   "actual_sha256": str(fb.PACK_A), "ok": pack_a_ok})

    # create SHA-verified private copy of the r3 vocab (never a mutable seat path)
    MY_INPUTS.mkdir(parents=True, exist_ok=True)
    os.chmod(MY_INPUTS, 0o700)
    copy_path = fb.INCUMBENT_VOCAB_COPY
    if copy_path.exists():
        copy_ok = _sha256_file(copy_path) == R3_VOCAB_SHA
    else:
        src_ok = _sha256_file(R3_VOCAB_SRC) == R3_VOCAB_SHA
        if not src_ok:
            raise fb.PinError("r3 vocab source SHA mismatch; refusing copy")
        fb.secure_write_text(copy_path, R3_VOCAB_SRC.read_text(encoding="utf-8"))
        copy_ok = _sha256_file(copy_path) == R3_VOCAB_SHA
    checks.append({"what": "r3 incumbent vocab private copy", "path": str(copy_path),
                   "expected_sha256": R3_VOCAB_SHA,
                   "actual_sha256": _sha256_file(copy_path), "ok": copy_ok})

    # role image recomputed fail-closed from the r3 vocab via load_arm
    fmt, fnl, tok, vocab_sha, role_image = fb.load_arm("incumbent")
    role_ok = (role_image == R3_ROLE_IMAGE and vocab_sha == R3_VOCAB_SHA
               and len(tok.vocab) == R3_VOCAB_SIZE)
    checks.append({"what": "r3 role image + vocab SHA + size (recomputed)",
                   "path": str(copy_path),
                   "expected_sha256": R3_ROLE_IMAGE,
                   "actual_sha256": role_image,
                   "ok": role_ok})

    # screen report aggregate consistency
    report = json.loads(fb.SCREEN_REPORT.read_text())
    screen_ok = (report.get("controls_pass") is True
                 and report.get("candidates", {}).get("rows") == fb.EXPECTED_SOURCE_ROWS
                 and report.get("rows_flagged_direct") == 0
                 and report.get("quarantined_rulebases") == 0)
    checks.append({"what": "screen report aggregate consistency",
                   "path": str(fb.SCREEN_REPORT), "expected_sha256": None,
                   "actual_sha256": None, "ok": screen_ok})

    # this seat's branch state
    head = fb.git_head(HERE.parents[1])
    clean = fb.git_clean(HERE.parents[1])
    builder_ok = subprocess.run(
        ["git", "-C", str(HERE.parents[1]), "merge-base", "--is-ancestor",
         "55f99d01f5bbff8f3772259d7b5a4f16246a0ffb", "HEAD"],
        capture_output=True).returncode == 0
    checks.append({"what": "seat branch: builder 55f99d01 is ancestor + clean",
                   "path": str(HERE.parents[1]), "expected_sha256": head,
                   "actual_sha256": head, "ok": builder_ok and clean})

    all_ok = all(c["ok"] for c in checks)
    out = {
        "schema": "r3-control-pin-verification-v1",
        "seat": "pod-ruletaker-control",
        "branch_head": head, "branch_clean": clean,
        "builder_base": "55f99d01f5bbff8f3772259d7b5a4f16246a0ffb",
        "builder_base_is_ancestor": builder_ok,
        "r3_identity": {
            "vocab_sha256": R3_VOCAB_SHA, "vocab_size": R3_VOCAB_SIZE,
            "meta_sha256": R3_META_SHA, "role_image_sha256": R3_ROLE_IMAGE,
            "producer_sha256": R3_PRODUCER_SHA,
            "producer_commit": R3_PRODUCER_COMMIT,
            "unk_id": R3_UNK_ID, "T": fb.T, "k_max": fb.K_MAX,
            "format_sha256": fb.FMT_SHA, "format_nl1_sha256": fb.FMT_NL1_SHA,
            "ruling_sha256": RULING_SHA,
        },
        "evidence_root": str(MY_EVIDENCE),
        "output_root": str(MY_OUT),
        "source_data_root_readonly": str(_fb_orig_DATA),
        "checks": checks,
        "all_ok": all_ok,
    }
    path = fb.write_evidence("pin-verification.json", out)
    print(json.dumps({"evidence": str(path), "all_ok": all_ok,
                      "checks": len(checks),
                      "failed": [c["what"] for c in checks if not c["ok"]]},
                     indent=1))
    return 0 if all_ok else 2


# ---------------------------------------------------------------------------
# review-packet — aggregate-only summary with exact SHAs
# ---------------------------------------------------------------------------
def cmd_review_packet() -> int:
    """Aggregate review packet: collect all evidence file SHAs + verdicts."""
    ev = MY_EVIDENCE
    entries = {}
    for p in sorted(ev.rglob("*.json")):
        if p.is_file():
            rel = str(p.relative_to(ev))
            entries[rel] = {"sha256": _sha256_file(p), "bytes": p.stat().st_size}
    # collect boolean verdicts from each evidence file
    verdicts = {}
    for rel in entries:
        p = ev / rel
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        for key in ("all_ok", "ok", "all_identical", "no_group_leaks"):
            if key in d and isinstance(d[key], bool):
                verdicts[rel] = {key: d[key]}
                break
    all_pass = all(v[list(v.keys())[0]] for v in verdicts.values()) if verdicts else False
    out = {
        "schema": "r3-control-review-packet-v1",
        "seat": "pod-ruletaker-control",
        "branch_head": fb.git_head(HERE.parents[1]),
        "ruling_sha256": RULING_SHA,
        "r3_identity": {
            "vocab_sha256": R3_VOCAB_SHA, "vocab_size": R3_VOCAB_SIZE,
            "meta_sha256": R3_META_SHA, "role_image_sha256": R3_ROLE_IMAGE,
            "producer_sha256": R3_PRODUCER_SHA, "unk_id": R3_UNK_ID,
            "T": fb.T, "k_max": fb.K_MAX,
        },
        "evidence_files": entries,
        "verdicts": verdicts,
        "all_verdicts_pass": all_pass,
        "aggregate_only": True,
        "constraints": {
            "cpu_only": True, "no_gpu": True, "no_modal": True,
            "no_training": True, "no_score_py": True, "no_rig_main_merge": True,
            "derived_owa": "NOT_APPROVED",
            "stage2_entry_denial": "97570e15353bb7ff2fd0902659fbd515e6a2cad41584c01f93b4bf89788ee8c5 ACTIVE",
        },
    }
    path = fb.write_evidence("review-packet.json", out)
    print(json.dumps({"evidence": str(path), "files": len(entries),
                      "all_verdicts_pass": all_pass}, indent=1))
    return 0 if all_pass else 2


# ---------------------------------------------------------------------------
# concat-proof-streaming — O(1) memory independent concat verification
#
# The monolithic full-train reference build exceeds the rig-bg 8 GiB cgroup
# limit (shard builds peak at 7.7 GiB for 80K rows; 160K rows needs ~2x).
# Instead of a second monolithic build, this proof independently re-encodes
# every canonical train item on-the-fly (streaming the SHA-pinned cwa-train
# .jsonl line by line, one item + one binary row in memory at a time) using
# the pinned producer's format_a1_row, and compares byte-for-byte against
# the concatenated shard-000 + shard-001 binaries. This is a strictly
# stronger proof than a second build: it verifies every one of the 159,714
# rows against an independent re-encoding from the canonical source, not
# against a second run of the same build path.
# ---------------------------------------------------------------------------
def cmd_concat_proof_streaming(tag: str) -> int:
    import struct
    from common import iter_jsonl

    sb.verify_addendum()
    if tag not in ("a", "b"):
        raise fb.PinError("tag must be a or b")
    fmt, fnl, tok, vocab_sha, role_image = fb.load_arm("incumbent")

    root = MY_OUT / f"final-incumbent-build-{tag}"
    shard_dirs = {"000": root / "train-shard-000", "001": root / "train-shard-001"}
    for sid, d in shard_dirs.items():
        if not d.is_dir():
            raise fb.PinError(f"missing shard dir {d}")

    T = fb.T
    K_MAX = fb.K_MAX
    SHARD_ROWS = sb.SHARD_ROWS          # 79857
    TRAIN_ROWS = sb.TRAIN_ROWS          # 159714

    # Open all shard binary files for streaming reads
    handles = {}
    for sid, d in shard_dirs.items():
        handles[sid] = {
            "tokens": open(d / f"train-shard-{sid}_tokens.bin", "rb"),
            "len": open(d / f"train-shard-{sid}_len.bin", "rb"),
            "k": open(d / f"train-shard-{sid}_k.bin", "rb"),
            "target": open(d / f"train-shard-{sid}_target.bin", "rb"),
            "outcome": open(d / f"train-shard-{sid}_outcome.bin", "rb"),
        }

    # Stream the canonical train file line by line
    train_path = fb.PACK_A / "cwa-train.jsonl"
    fb.expect_sha(train_path, fb.PACK_FILE_SHAS["cwa-train.jsonl"], "pack train")

    roles = fmt.build_option_roles(tok.vocab, K_MAX)
    cls_id, decide_id = fmt.CLS_ID, roles["decide_id"]

    n = 0
    token_mismatch = len_mismatch = k_mismatch = 0
    target_mismatch = outcome_mismatch = layout_bad = 0
    concat_tokens_root = hashlib.sha256()
    concat_len_root = hashlib.sha256()
    reenc_tokens_root = hashlib.sha256()
    reenc_len_root = hashlib.sha256()

    try:
        for line in open(train_path, "r", encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            g = n  # global ordinal
            sid = "000" if g < SHARD_ROWS else "001"
            local = g if g < SHARD_ROWS else g - SHARD_ROWS
            h = handles[sid]

            # Re-encode the canonical item independently
            ids, valid_len = fnl.format_a1_row(item, tok, T)
            k = len(fmt.options(item["question"]))

            # Read the binary row from the shard
            h["tokens"].seek(local * T * 2)
            row_bytes = h["tokens"].read(T * 2)
            row = struct.unpack(f"<{T}H", row_bytes)
            h["len"].seek(local * 4)
            bin_len = struct.unpack("<i", h["len"].read(4))[0]
            h["k"].seek(local * 4)
            bin_k = struct.unpack("<i", h["k"].read(4))[0]
            h["target"].seek(local * K_MAX * 4)
            bin_target = struct.unpack(f"<{K_MAX}f", h["target"].read(K_MAX * 4))
            h["outcome"].seek(local * 4)
            bin_outcome = struct.unpack("<i", h["outcome"].read(4))[0]

            # Compare tokens byte-for-byte
            reenc_bytes = struct.pack(f"<{T}H", *ids)
            if row_bytes != reenc_bytes:
                token_mismatch += 1
            if bin_len != valid_len:
                len_mismatch += 1
            if bin_k != k:
                k_mismatch += 1
            expect_t = list(item["target"]) + [0.0] * (K_MAX - len(item["target"]))
            if list(bin_target) != expect_t:
                target_mismatch += 1
            if bin_outcome != item["outcome"]:
                outcome_mismatch += 1
            if row[0] != cls_id or row[valid_len - 1] != decide_id:
                layout_bad += 1
            if any(row[valid_len:]):
                layout_bad += 1

            # Update roots
            concat_tokens_root.update(row_bytes)
            reenc_tokens_root.update(reenc_bytes)
            concat_len_root.update(struct.pack("<i", bin_len))
            reenc_len_root.update(struct.pack("<i", valid_len))
            n += 1
    finally:
        for sid in handles:
            for fh in handles[sid].values():
                fh.close()

    if n != TRAIN_ROWS:
        raise fb.PinError(f"streamed rows {n} != {TRAIN_ROWS}")

    ok = (token_mismatch == 0 and len_mismatch == 0 and k_mismatch == 0
          and target_mismatch == 0 and outcome_mismatch == 0 and layout_bad == 0
          and concat_tokens_root.hexdigest() == reenc_tokens_root.hexdigest()
          and concat_len_root.hexdigest() == reenc_len_root.hexdigest())

    out = {
        "schema": "r3-control-concat-proof-streaming-v1",
        "arm": "incumbent", "tag": tag,
        "addendum_sha256": sb.ADDENDUM_SHA,
        "method": ("O(1)-memory streaming independent re-encoding: every one of "
                   "the 159,714 canonical cwa-train.jsonl items is re-encoded "
                   "on-the-fly via the pinned producer format_a1_row and compared "
                   "byte-for-byte against the concatenated shard-000+shard-001 "
                   "binaries (tokens/len/k/target/outcome). Stronger than a second "
                   "monolithic build (which exceeds the rig-bg 8 GiB cgroup limit): "
                   "verifies every row against an independent re-encoding from the "
                   "canonical SHA-pinned source, not against a second run of the "
                   "same build path. The monolithic fullref build was attempted "
                   "and OOM-killed at the 8 GiB rig-bg cgroup limit "
                   "(SystemdResult=oom-kill, MemoryPeak=8589934592); this streaming "
                   "proof replaces it per addendum item 3 'if a full reference "
                   "build is unavailable'."),
        "rows_verified": n,
        "token_mismatches": token_mismatch,
        "len_mismatches": len_mismatch,
        "k_mismatches": k_mismatch,
        "target_mismatches": target_mismatch,
        "outcome_mismatches": outcome_mismatch,
        "layout_violations": layout_bad,
        "concat_tokens_root_sha256": concat_tokens_root.hexdigest(),
        "reenc_tokens_root_sha256": reenc_tokens_root.hexdigest(),
        "concat_len_root_sha256": concat_len_root.hexdigest(),
        "reenc_len_root_sha256": reenc_len_root.hexdigest(),
        "roots_equal": (concat_tokens_root.hexdigest() == reenc_tokens_root.hexdigest()
                        and concat_len_root.hexdigest() == reenc_len_root.hexdigest()),
        "ok": ok,
    }
    path = fb.write_evidence(f"concat-proof-streaming-incumbent-{tag}.json", out)
    print(json.dumps({"evidence": str(path), "tag": tag, "rows_verified": n,
                      "token_mismatches": token_mismatch, "ok": ok}, indent=1))
    return 0 if ok else 2


# ---------------------------------------------------------------------------
def cmd_concat_proof_at(tag: str, fullref_dir: Path) -> int:
    """Original addendum item-3 concat proof against an explicit fullref path.

    Replicates shard_build.cmd_concat_proof but accepts the fullref directory
    as a parameter (the v2-16G rerun lives at a non-default path per lead
    direction). Proves shard-000 + shard-001 binaries are byte-identical to
    the monolithic full-train reference build.
    """
    import struct
    sb.verify_addendum()
    if tag not in ("a", "b"):
        raise fb.PinError("tag must be a or b")
    root = MY_OUT / f"final-incumbent-build-{tag}"
    shard_dirs = [root / "train-shard-000", root / "train-shard-001"]
    for d in shard_dirs + [fullref_dir]:
        if not d.is_dir():
            raise fb.PinError(f"missing dir for concat proof: {d}")
    bins = {}
    all_equal = True
    for bin_name in sb.BIN_NAMES:
        shard_files = [d / f"train-shard-{sid}_{bin_name}.bin"
                       for sid, d in zip(("000", "001"), shard_dirs)]
        full_file = fullref_dir / f"train_{bin_name}.bin"
        for p in shard_files + [full_file]:
            if not p.exists():
                raise fb.PinError(f"missing bin file {p}")
        concat_sha, concat_bytes = sb._sha256_stream(shard_files)
        full_sha, full_bytes = sb._sha256_stream([full_file])
        size_ok = concat_bytes == full_bytes
        equal = concat_sha == full_sha and size_ok
        bins[bin_name] = {"concat_sha256": concat_sha, "fullref_sha256": full_sha,
                          "concat_bytes": concat_bytes, "fullref_bytes": full_bytes,
                          "size_match": size_ok, "byte_identical": equal}
        all_equal = all_equal and equal
    order = sb.order_map_roots()
    ranges_ok = True
    for sid, d in zip(("000", "001"), shard_dirs):
        m = json.loads((d / "manifest.json").read_text())
        start, end = sb.SHARD_DEFS[sid]
        rr = m.get("row_range", {})
        if not (m.get("shard_id") == sid and rr.get("start_ordinal") == start
                and rr.get("end_ordinal_exclusive") == end
                and rr.get("rows") == end - start):
            ranges_ok = False
    counts_ok = order["shard_row_counts"] == {"000": sb.SHARD_ROWS, "001": sb.SHARD_ROWS}
    ok = all_equal and ranges_ok and counts_ok
    out = {"schema": "r3-control-concat-proof-v2-16G-v1", "arm": "incumbent",
           "tag": tag, "addendum_sha256": sb.ADDENDUM_SHA,
           "fullref_dir": str(fullref_dir),
           "fullref_note": ("Monolithic full-train reference rebuilt at "
                            "final-incumbent-fullref-train-v2-16G per lead "
                            "direction after the original 8 GiB rig-bg run "
                            "OOM-killed (FAILED partial preserved at "
                            "final-incumbent-fullref-train.FAILED-oom8G-20261228-1607Z). "
                            "v2 run: M5_BG_MEM_MAX=16G, exit=0, "
                            "MemoryPeak=16398041088 (~15.3 GiB), 0 OOM kills."),
           "bins": bins, "all_bins_byte_identical": all_equal,
           "order_map": order, "shard_manifest_ranges_ok": ranges_ok,
           "shard_row_counts_ok": counts_ok, "ok": ok}
    path = fb.write_evidence(f"concat-proof-v2-16G-incumbent-{tag}.json", out)
    print(json.dumps({"evidence": str(path), "tag": tag, "ok": ok,
                      "bins_equal": all_equal,
                      "ranges_ok": ranges_ok, "counts_ok": counts_ok}, indent=1))
    return 0 if ok else 2


# ---------------------------------------------------------------------------
def main() -> int:
    os.umask(0o077)
    MY_EVIDENCE.mkdir(parents=True, exist_ok=True)
    os.chmod(MY_EVIDENCE, 0o700)
    MY_OUT.mkdir(parents=True, exist_ok=True)
    os.chmod(MY_OUT, 0o700)

    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    cmd = sys.argv[1]

    if cmd == "verify-pins":
        return cmd_verify_pins()
    if cmd == "review-packet":
        return cmd_review_packet()
    if cmd == "concat-proof-streaming":
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("--tag", required=True, choices=("a", "b"))
        args = ap.parse_args(sys.argv[2:])
        return cmd_concat_proof_streaming(args.tag)
    if cmd == "build-fullref-v2":
        # Rerun monolithic fullref to a NEW output path per lead direction
        # (original OOM-killed at rig-bg 8 GiB; rerun with M5_BG_MEM_MAX=16G).
        sb.verify_addendum()
        fmt, fnl, tok, vocab_sha, role_image = fb.load_arm("incumbent")
        items, items_sha = fb.load_items("train")
        out_dir = MY_OUT / "final-incumbent-fullref-train-v2-16G"
        manifest = sb.build_pack_dir("incumbent", tok, fmt, fnl, items,
                                     items_sha, "train", out_dir,
                                     0, len(items), len(items), None,
                                     evidence_only=True)
        print(json.dumps({"out_dir": str(out_dir), "arm": "incumbent",
                          "rows": manifest["rows"], "evidence_only": True,
                          "tokens_bin_bytes":
                              manifest["files"]["train_tokens.bin"]["bytes"]},
                         indent=1))
        return 0
    if cmd == "concat-proof-at":
        # Original addendum concat proof (shard concat vs monolithic fullref)
        # against an explicit fullref path (v2-16G rerun).
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("--tag", required=True, choices=("a", "b"))
        ap.add_argument("--fullref", required=True)
        args = ap.parse_args(sys.argv[2:])
        return cmd_concat_proof_at(args.tag, Path(args.fullref))

    # Delegate everything else to the patched final_build / shard_build.
    # Rewrite argv[0] so REPRO_ARGV records this seat's script path.
    if cmd in ("hashlink",):
        return fb.cmd_hashlink()
    if cmd == "scan":
        # scan --split S  (incumbent arm only)
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("--split", required=True, choices=("train", "val", "test"))
        args = ap.parse_args(sys.argv[2:])
        return fb.cmd_scan("incumbent", args.split)
    if cmd == "crosscheck":
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("--split", required=True, choices=("train", "val", "test"))
        args = ap.parse_args(sys.argv[2:])
        return fb.cmd_crosscheck("incumbent", args.split)
    if cmd == "spotcheck":
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("--split", required=True, choices=("train", "val", "test"))
        args = ap.parse_args(sys.argv[2:])
        return fb.cmd_spotcheck("incumbent", args.split)
    if cmd == "build-split":
        # Unsharded val/test build via final_build.cmd_build (train is forbidden
        # there by the sharding addendum; use build-shard for train).
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("--tag", required=True, choices=("a", "b"))
        ap.add_argument("--split", required=True, choices=("val", "test"))
        args = ap.parse_args(sys.argv[2:])
        return fb.cmd_build("incumbent", args.tag, args.split)

    # shard_build subcommands — patch argv and delegate to sb.main()
    sb_argv = [sys.argv[0]] + sys.argv[1:]
    # Inject --arm incumbent for subcommands that require it
    if cmd in ("build-shard", "build-fullref", "concat-proof", "shard-scan",
               "shard-scan-proof", "scan-reproof", "shard-manifest",
               "compare-sharded", "shard-crosscheck", "shard-spotcheck"):
        if "--arm" not in sb_argv:
            sb_argv = [sb_argv[0], sb_argv[1], "--arm", "incumbent"] + sb_argv[2:]
    sys.argv = sb_argv
    return sb.main()


if __name__ == "__main__":
    sys.exit(main())
