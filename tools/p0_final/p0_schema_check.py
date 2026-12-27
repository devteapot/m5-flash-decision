#!/usr/bin/env python3
"""p0_schema_check.py — prove P0 input schema compatibility BEFORE building.

P0-FINAL-ASSIGNMENT.md item 3: "Prove schema compatibility before building;
mismatch means STOP/ISSUES with no substitute."

Checks every authorized row against the exact production format contract
(format.py / format_nl1.py at base 28a8ab1e):
  - required keys/types (state, question{instructions,type,criteria}, group)
  - fmt.options() construction succeeds; K in [1, k_max]; description prefix
    property required by a1_option_spans holds
  - state_text/instructions extraction succeeds
  - G10 text domain: no U+0001/U+0002/U+0003, no lone surrogates
  - both arms construct fail-closed (vocab pins, role images, protocol)
  - incumbent control vocab fits the uint16 interface

Output: aggregate-only JSON report (counts only, no raw text/IDs/tokens).
Exit 0 iff compatible; exit 3 on any incompatibility (STOP/ISSUES).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p0_common as C  # noqa: E402

FORBIDDEN_CHARS = ("\x01", "\x02", "\x03")


def domain_violations(text: str) -> int:
    """Count G10 domain violations in one text (namespace chars/surrogates)."""
    bad = 0
    for ch in text:
        if ch in FORBIDDEN_CHARS or 0xD800 <= ord(ch) <= 0xDFFF:
            bad += 1
    return bad


def main() -> int:
    fmt, f1 = C.load_format_modules()
    report = {
        "schema": "p0-final-schema-compat-v1",
        "assignment_sha256": C.ASSIGNMENT_SHA256,
        "base_commit": C.BASE_COMMIT,
        "max_seq_len": C.MAX_SEQ_LEN,
        "k_max": C.K_MAX,
        "splits": {},
        "compatible": True,
        "defects": [],
    }

    all_rows = {}
    for split in C.SPLITS:
        rows = C.read_items_jsonl(split)
        all_rows[split] = rows
        spec = C.INPUTS[split]
        keyset = Counter()
        qkeyset = Counter()
        qtypes = Counter()
        kdist = Counter()
        state_types = Counter()
        criteria_types = Counter()
        domain_bad_rows = 0
        domain_bad_chars = 0
        options_ok = 0
        prefix_ok = 0
        extract_ok = 0
        group_present = 0
        for _raw, row in rows:
            keyset[tuple(sorted(row.keys()))] += 1
            q = row.get("question")
            if not isinstance(q, dict):
                report["compatible"] = False
                report["defects"].append(f"{split}: question not an object")
                continue
            qkeyset[tuple(sorted(q.keys()))] += 1
            qtypes[str(q.get("type"))] += 1
            state_types[type(row.get("state")).__name__] += 1
            crit = q.get("criteria")
            criteria_types[type(crit).__name__] += 1
            if isinstance(row.get("group"), str):
                group_present += 1
            # text domain (G10) over every formatted text part
            texts = []
            try:
                texts.append(fmt.state_text(row["state"]))
                texts.append(str(q["instructions"]))
                extract_ok += 1
            except Exception:
                report["compatible"] = False
                report["defects"].append(f"{split}: state/instructions extract failed")
            try:
                opts = fmt.options(q)
                options_ok += 1
                kdist[len(opts)] += 1
                for opt in opts:
                    texts.append(opt["description"])
                    prefix = f"{opt['id']}: "
                    if opt["description"].startswith(prefix):
                        prefix_ok += 1
            except Exception:
                report["compatible"] = False
                report["defects"].append(f"{split}: fmt.options failed")
            bad = sum(domain_violations(t) for t in texts)
            if bad:
                domain_bad_rows += 1
                domain_bad_chars += bad
        split_report = {
            "rows": len(rows),
            "input_sha256": spec["sha256"],
            "row_keysets": {",".join(k): v for k, v in keyset.items()},
            "question_keysets": {",".join(k): v for k, v in qkeyset.items()},
            "question_types": dict(qtypes),
            "k_distribution": {str(k): v for k, v in sorted(kdist.items())},
            "state_types": dict(state_types),
            "criteria_types": dict(criteria_types),
            "group_present_rows": group_present,
            "options_construct_ok": options_ok,
            "description_prefix_ok": prefix_ok,
            "text_extract_ok": extract_ok,
            "g10_domain_violation_rows": domain_bad_rows,
            "g10_domain_violation_chars": domain_bad_chars,
        }
        # hard compatibility requirements
        total_options = sum(k * v for k, v in kdist.items())
        if options_ok != len(rows) or extract_ok != len(rows):
            report["compatible"] = False
            report["defects"].append(f"{split}: options/extract not total")
        if any(k < 1 or k > C.K_MAX for k in kdist):
            report["compatible"] = False
            report["defects"].append(f"{split}: K outside [1,{C.K_MAX}]")
        if prefix_ok != total_options:
            report["compatible"] = False
            report["defects"].append(f"{split}: option description prefix broken")
        split_report["total_options"] = total_options
        if domain_bad_rows:
            report["compatible"] = False
            report["defects"].append(
                f"{split}: {domain_bad_rows} rows violate G10 text domain")
        if group_present != len(rows):
            report["compatible"] = False
            report["defects"].append(f"{split}: group missing on some rows")
        report["splits"][split] = split_report

    # --- arm construction (vocab pins, role images, protocol, uint16 cap) ---
    train_rows = [row for _raw, row in all_rows["train"]]
    try:
        arms = C.build_arms(train_rows, fmt, f1)
        report["arms"] = {
            name: {
                "vocab_sha256": a["vocab_sha256"],
                "vocab_size": a["vocab_size"],
                "role_image_sha256": a["role_image_sha256"],
                "module_sha256": a["module_sha256"],
                "module_path": a["module_path"],
                "protocol_valid": True,
            }
            for name, a in arms.items()
        }
        for name, a in arms.items():
            f1.validate_tokenizer_protocol(a["tokenizer"])
            if a["vocab_size"] > 65536:
                report["compatible"] = False
                report["defects"].append(f"{name}: vocab exceeds uint16 cap")
        if arms["final-nl1"]["role_image_sha256"] != C.ROLE_IMAGE_SHA256:
            report["compatible"] = False
            report["defects"].append("final-nl1 role image pin mismatch")
    except Exception as exc:
        report["compatible"] = False
        report["defects"].append(f"arm construction failed: {exc}")

    # --- source manifest pin -------------------------------------------------
    C.verify_pinned_file(C.SOURCE_MANIFEST_PATH, C.SOURCE_MANIFEST_SHA256,
                         "source manifest")
    report["source_manifest_sha256"] = C.SOURCE_MANIFEST_SHA256

    out = C.EVIDENCE_ROOT / "reports" / "schema-compat-report.json"
    sha = C.write_json_aggregate(out, report)
    print(json.dumps({"report": str(out), "sha256": sha,
                      "compatible": report["compatible"],
                      "defects": report["defects"]}, indent=2))
    return 0 if report["compatible"] else 3


if __name__ == "__main__":
    sys.exit(main())
