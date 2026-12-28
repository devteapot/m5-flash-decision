#!/usr/bin/env python3
"""pod-stage2-prep wrapper around the pinned pod-nl-rule-final verification
suite (branch rig/pod-nl-rule-final @ 55f99d01f5bbff8f3772259d7b5a4f16246a0ffb).

Lead CPU GO (board 2026-12-28 15:25:10Z): final RuleTaker CWA K=2 packs under
release cdae8778…, double-build both arms, prove 199764 hash-link, 49/244
quarantine, depth0+1, reject-yield manifests; return SHAs+packet. CPU only.

This wrapper runs the suite's own cmd_* functions UNMODIFIED (every input pin
is still SHA-verified fail-closed by the commands themselves). The ONLY
change is the evidence OUTPUT root: fb.EVIDENCE (and the derived
INCUMBENT_VOCAB_COPY) are redirected to the pod-stage2-prep evidence root so
the retired seat's prior evidence in private/pod-nl-rule-final-evidence stays
byte-untouched (rig rule: preserve prior evidence; no overwrites).

Also adds `verify-arm-manifest`: an independent re-verification of the
existing top-level arm manifests (written post-handoff by an untracked
process; shard-manifest itself has a fresh-write rule and cannot re-run).

Usage: python3 tools/stage2_ruletaker_verify.py <cmd> [args...]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # keep the restored rule worktree clean
os.umask(0o077)

RULE_WT = Path("/home/carlid/dev/m5-rig/wt/pod-nl-rule-final")
TASKS = RULE_WT / "tasks" / "nl1_ruletaker"
MY_EV = Path("/home/carlid/dev/m5-rig/private/pod-stage2-prep-evidence/ruletaker-final")

sys.path.insert(0, str(TASKS))

import final_build as fb  # noqa: E402
import shard_build as sb  # noqa: E402


def redirect_evidence() -> None:
    MY_EV.mkdir(parents=True, exist_ok=True)
    os.chmod(MY_EV, 0o700)
    fb.EVIDENCE = MY_EV
    fb.INCUMBENT_VOCAB_COPY = MY_EV / "inputs" / "incumbent-vocab.json"


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_arm_manifest(arm: str, tag: str) -> int:
    """Independently re-verify an existing top-level arm manifest.

    The manifest was written post-handoff by an untracked process, so every
    claim in it is recomputed here from the pack binaries and pinned
    constants: per-entry file SHAs/bytes, row counts from len.bin, shard row
    ranges, total rows, pins, consumption order, and the items_sha256 chain
    back to the SHA-pinned pack-a item files (the hash-link anchor).
    """
    sb.verify_addendum()
    root = fb.DATA / f"final-{arm}-build-{tag}"
    mpath = root / "manifest.json"
    if not mpath.is_file():
        raise fb.PinError(f"missing arm manifest {mpath}")
    m = json.loads(mpath.read_text())
    problems: list[str] = []

    def check(cond: bool, what: str) -> None:
        if not cond:
            problems.append(what)

    check(m.get("schema") == "nl1-ruletaker-shard-arm-manifest-v1", "schema")
    check(m.get("arm") == arm, "arm field")
    check(m.get("build_tag") == tag, "build_tag field")
    check(m.get("addendum_sha256") == sb.ADDENDUM_SHA, "addendum sha")
    order = ["train-shard-000", "train-shard-001", "val", "test"]
    check(m.get("consumption_order") == order, "consumption_order")
    check(m.get("build_dir") == str(root), "build_dir")

    entries = {e["entry"]: e for e in m.get("entries", [])}
    check(sorted(entries) == sorted(order), "entry set")
    total = 0
    for name in order:
        d = root / name
        e = entries.get(name, {})
        if not d.is_dir():
            problems.append(f"missing entry dir {name}")
            continue
        # per-entry file SHAs/bytes recomputed
        actual_files = {}
        for p in sorted(d.iterdir()):
            if p.is_file():
                actual_files[p.name] = {"sha256": _sha(p), "bytes": p.stat().st_size}
        check(e.get("files") == actual_files, f"{name} files map")
        # rows from len.bin
        len_name = f"{name}_len.bin" if name.startswith("train-shard") else f"{name}_len.bin"
        len_path = d / len_name
        if len_path.is_file():
            n = len_path.stat().st_size // 4
            check(e.get("rows") == n, f"{name} rows vs len.bin ({e.get('rows')} vs {n})")
            total += n
        # shard identity / row range
        sm = json.loads((d / "manifest.json").read_text())
        check(sm.get("items", {}).get("sha256") == fb.PACK_FILE_SHAS[
            fb.SPLIT_FILE["train" if name.startswith("train") else name]],
            f"{name} items_sha256 chain to pack-a")
        if name.startswith("train-shard"):
            sid = name.rsplit("-", 1)[1]
            start, end = sb.SHARD_DEFS[sid]
            rr = sm.get("row_range", {})
            check(sm.get("shard_id") == sid, f"{name} shard_id")
            check(rr.get("start_ordinal") == start
                  and rr.get("end_ordinal_exclusive") == end
                  and rr.get("rows") == end - start, f"{name} row_range")
            check(e.get("row_range") == rr, f"{name} manifest row_range echo")
    check(total == fb.EXPECTED_PACK_ROWS, f"total rows {total}")
    check(m.get("total_rows") == total, "manifest total_rows")
    pins = m.get("pins", {})
    check(pins.get("native_commit") == fb.NATIVE_COMMIT, "pins native_commit")
    check(pins.get("format_nl1_sha256") == fb.FMT_NL1_SHA, "pins format_nl1")
    check(pins.get("format_sha256") == fb.FMT_SHA, "pins format")
    tok = pins.get("tokenizer", {})
    check(tok.get("vocab_sha256") == fb.ARM_VOCAB_SHA[arm], "pins vocab sha")
    check(tok.get("role_image_sha256") == fb.ARM_ROLE_IMAGE[arm], "pins role image")
    check(tok.get("vocab_size") == fb.ARM_VOCAB_SIZE[arm], "pins vocab size")
    fullref = fb.DATA / f"final-{arm}-fullref-train"
    check(m.get("full_reference_evidence_only_dir") == str(fullref)
          and fullref.is_dir(), "fullref dir")

    out = {"schema": "pod-stage2-prep-arm-manifest-verify-v1", "arm": arm,
           "tag": tag, "manifest": str(mpath), "manifest_sha256": _sha(mpath),
           "recomputed_total_rows": total, "problems": problems,
           "ok": not problems}
    path = fb.write_evidence(f"verify-arm-manifest-{arm}-{tag}.json", out)
    print(json.dumps({"evidence": str(path), "arm": arm, "tag": tag,
                      "ok": not problems, "problems": problems}, indent=1))
    return 0 if not problems else 2


COMMANDS = {
    "verify-pins": lambda a: fb.cmd_verify_pins(),
    "hashlink": lambda a: fb.cmd_hashlink(),
    "group-leak-proof": lambda a: sb.cmd_group_leak_proof(),
    "scan": lambda a: fb.cmd_scan(a.arm, a.split),
    "shard-scan": lambda a: sb.cmd_shard_scan(a.arm, a.shard),
    "shard-scan-proof": lambda a: sb.cmd_shard_scan_proof(a.arm),
    "scan-reproof": lambda a: sb.cmd_scan_reproof(a.arm, a.split),
    "concat-proof": lambda a: sb.cmd_concat_proof(a.arm, a.tag),
    "compare-sharded": lambda a: sb.cmd_compare_sharded(a.arm),
    "shard-crosscheck": lambda a: sb.cmd_shard_crosscheck(a.arm, a.shard, a.tag),
    "shard-spotcheck": lambda a: sb.cmd_shard_spotcheck(a.arm, a.shard, a.tag),
    "crosscheck": lambda a: fb.cmd_crosscheck(a.arm, a.split),
    "spotcheck": lambda a: fb.cmd_spotcheck(a.arm, a.split),
    "verify-arm-manifest": lambda a: verify_arm_manifest(a.arm, a.tag),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=sorted(COMMANDS))
    ap.add_argument("--arm", choices=("nl1", "incumbent"))
    ap.add_argument("--split", choices=("train", "val", "test"))
    ap.add_argument("--shard", choices=("000", "001"))
    ap.add_argument("--tag", choices=("a", "b"))
    args = ap.parse_args()
    redirect_evidence()
    rc = COMMANDS[args.cmd](args)
    print(f"WRAPPER_RC cmd={args.cmd} rc={rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
