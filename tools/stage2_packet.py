#!/usr/bin/env python3
"""Assemble the RuleTaker final-pack verification packet (seat pod-stage2-prep).

Walks the fresh proof set in private/pod-stage2-prep-evidence/ruletaker-final/
(produced by tools/stage2_ruletaker_verify.py under lead's CPU GO), collects
every proof JSON with its SHA256 and ok/verdict fields, adds the stripped-init
manifests and key pins, and emits PACKET.md (aggregate-only, no raw rows).

Usage: python3 tools/stage2_packet.py [evidence_dir] [out_path]
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

EV_DEFAULT = Path("/home/carlid/dev/m5-rig/private/pod-stage2-prep-evidence")
RT = "ruletaker-final"

PROOF_FILES = [
    "pin-verification.json", "hashlink.json", "group-leak-proof.json",
    "scan-nl1-train.json", "scan-nl1-val.json", "scan-nl1-test.json",
    "scan-incumbent-train.json", "scan-incumbent-val.json", "scan-incumbent-test.json",
    "scan-shard-nl1-000.json", "scan-shard-nl1-001.json",
    "scan-shard-incumbent-000.json", "scan-shard-incumbent-001.json",
    "shard-scan-proof-nl1.json", "shard-scan-proof-incumbent.json",
    "scan-reproof-nl1-val.json", "scan-reproof-nl1-test.json",
    "scan-reproof-incumbent-val.json", "scan-reproof-incumbent-test.json",
    "concat-proof-nl1-a.json", "concat-proof-nl1-b.json",
    "concat-proof-incumbent-a.json", "concat-proof-incumbent-b.json",
    "double-build-sharded-nl1.json", "double-build-sharded-incumbent.json",
    "crosscheck-nl1-val.json", "crosscheck-nl1-test.json",
    "crosscheck-incumbent-val.json", "crosscheck-incumbent-test.json",
    "spotcheck-nl1-val.json", "spotcheck-nl1-test.json",
    "spotcheck-incumbent-val.json", "spotcheck-incumbent-test.json",
    "crosscheck-shard-nl1-000-a.json", "crosscheck-shard-nl1-001-a.json",
    "crosscheck-shard-nl1-000-b.json", "crosscheck-shard-nl1-001-b.json",
    "crosscheck-shard-incumbent-000-a.json", "crosscheck-shard-incumbent-001-a.json",
    "crosscheck-shard-incumbent-000-b.json", "crosscheck-shard-incumbent-001-b.json",
    "spotcheck-shard-nl1-000-a.json", "spotcheck-shard-nl1-001-a.json",
    "spotcheck-shard-nl1-000-b.json", "spotcheck-shard-nl1-001-b.json",
    "spotcheck-shard-incumbent-000-a.json", "spotcheck-shard-incumbent-001-a.json",
    "spotcheck-shard-incumbent-000-b.json", "spotcheck-shard-incumbent-001-b.json",
    "verify-arm-manifest-nl1-a.json", "verify-arm-manifest-nl1-b.json",
    "verify-arm-manifest-incumbent-a.json", "verify-arm-manifest-incumbent-b.json",
]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verdict(obj: dict) -> str:
    for key in ("ok", "all_ok", "all_identical", "no_group_leaks"):
        if key in obj:
            return "PASS" if obj[key] else "FAIL"
    ry = obj.get("reject_yield")
    if isinstance(ry, dict) and "accepted" in ry and "rows_total" in ry:
        return "PASS" if ry["accepted"] == ry["rows_total"] else "FAIL"
    return "recorded"


def brief(name: str, obj: dict) -> str:
    """One-line aggregate summary per proof schema (no raw rows/ids)."""
    schema = obj.get("schema", "?")
    if "pin-verification" in schema:
        failed = [c["what"] for c in obj.get("checks", []) if not c.get("ok")]
        return f"checks={len(obj.get('checks', []))} failed={failed} all_ok={obj.get('all_ok')}"
    if schema == "nl1-ruletaker-final-hashlink-v1" or "hashlink" in name:
        pb = obj.get("pack_binding", {})
        q = obj.get("quarantine_preservation", {})
        return (f"matched={pb.get('matched')} all_ok={obj.get('all_ok')} "
                f"quarantine_ok={q.get('ok')} excluded_rows={q.get('excluded_rows')} "
                f"excluded_rulebases={q.get('excluded_rulebases')}")
    if "group-leak" in schema:
        return (f"ok={obj.get('ok')} total_rows={obj.get('total_rows')} "
                f"distinct_rulebases={obj.get('total_distinct_rulebases')} "
                f"no_group_leaks={obj.get('no_group_leaks')}")
    if "scan" in schema and "reject_yield" in obj:
        ry = obj["reject_yield"]
        il = obj.get("inflated_length", {})
        return (f"rows={il.get('rows')} max_len={il.get('max')} gt4096={il.get('gt4096')} "
                f"accepted={ry.get('accepted')} rejection_yield={ry.get('rejection_yield')}")
    if "concat-proof" in schema:
        return f"ok={obj.get('ok')} bins_equal={obj.get('all_bins_byte_identical')}"
    if "double-build" in schema:
        bad = [k for k, v in obj.get("per_file", {}).items() if not v.get("identical")]
        return (f"all_identical={obj.get('all_identical')} files={obj.get('files_compared')} "
                f"non_identical={bad}")
    if "crosscheck" in schema:
        return f"ok={obj.get('ok')} len_bin_equals_scan={obj.get('len_bin_equals_scan')}"
    if "spotcheck" in schema:
        return f"ok={obj.get('ok')} rows_checked={obj.get('rows_checked')}"
    if "arm-manifest-verify" in schema:
        return f"ok={obj.get('ok')} problems={obj.get('problems')} rows={obj.get('recomputed_total_rows')}"
    if "scan-reproof" in schema or "shard-scan-proof" in schema:
        return f"ok={obj.get('ok')}"
    return f"keys={sorted(obj.keys())[:6]}"


def main() -> int:
    ev = Path(sys.argv[1]) if len(sys.argv) > 1 else EV_DEFAULT
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ev / "PACKET.md"
    rt = ev / RT
    lines = []
    lines.append("# RuleTaker CWA K=2 final-pack verification packet — pod-stage2-prep")
    lines.append("")
    lines.append("Lead CPU GO 2026-12-28 15:25:10Z. Suite: pinned pod-nl-rule-final tooling")
    lines.append("(rig/pod-nl-rule-final @ 55f99d01f5bbff8f3772259d7b5a4f16246a0ffb), run by")
    lines.append("pod-stage2-prep via tools/stage2_ruletaker_verify.py with the evidence output")
    lines.append("root redirected here (retired seat's prior evidence left byte-untouched).")
    lines.append("Aggregate-only; no raw rows, no row IDs, no keys. CPU only; no GPU/OD/Modal.")
    lines.append("")
    lines.append("## Proof inventory (fresh, this seat)")
    lines.append("")
    lines.append("| proof | SHA256 | verdict | summary |")
    lines.append("|---|---|---|---|")
    n_pass = n_fail = n_missing = 0
    for name in PROOF_FILES:
        p = rt / name
        if not p.is_file():
            lines.append(f"| `{name}` | — | MISSING | not produced |")
            n_missing += 1
            continue
        obj = json.loads(p.read_text())
        v = verdict(obj)
        n_pass += v == "PASS"
        n_fail += v == "FAIL"
        lines.append(f"| `{name}` | `{sha(p)}` | {v} | {brief(name, obj)} |")
    lines.append("")
    lines.append(f"Totals: PASS={n_pass} FAIL={n_fail} MISSING={n_missing}")
    lines.append("")
    # stripped init manifests
    lines.append("## Stripped Stage-2 init artifacts (derived; entry only via lead GO)")
    lines.append("")
    lines.append("| arm | file | SHA256 | manifest SHA256 |")
    lines.append("|---|---|---|---|")
    for arm in ("nl1", "incumbent"):
        b = ev / "stripped" / f"{arm}-seed101-stage2init.bin"
        m = ev / "stripped" / f"{arm}-seed101-transfer-manifest.json"
        if b.is_file() and m.is_file():
            lines.append(f"| {arm} | `stripped/{b.name}` | `{sha(b)}` | `{sha(m)}` |")
    lines.append("")
    # status files
    lines.append("## Stream status tails")
    lines.append("")
    for st in sorted(rt.glob("status-stream*.txt")):
        tail = [l for l in st.read_text().splitlines() if l.startswith(("END", "ALLDONE"))]
        lines.append(f"- `{st.name}`: {len(tail)} completions; last: `{tail[-1] if tail else '—'}`")
    lines.append("")
    out.write_text("\n".join(lines) + "\n")
    import os
    os.chmod(out, 0o600)
    print(f"packet written: {out} ({out.stat().st_size} bytes) "
          f"PASS={n_pass} FAIL={n_fail} MISSING={n_missing}")
    return 0 if n_fail == 0 and n_missing == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
