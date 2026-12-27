#!/usr/bin/env python3
"""p0_control_preregister.py — preregister incumbent-control rebuild capacity.

P0-COMPARABILITY-RULING-2026-12-27.md (SHA-256 ad5855dac0e0…) item 3:
BEFORE counting/building, record base = fmt.build_vocab([], include_option_roles=True,
k_max=8) and target_size=16543 (exactly the released NL1 vocab entry count).

Writes an aggregate preregistration record to the evidence root. Must be run
before p0_control_count.py / p0_control_build_vocab.py; the build script
fail-closed verifies its base SHA and target against this record.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p0_common as C  # noqa: E402

RULING_SHA256 = "ad5855dac0e0078a21713fd99b9a841567f7cfd54ff0e411fab56e14509ab7e7"
RULING_PATH = Path(
    "/home/carlid/dev/m5-rig/private/lead-newline-v1/"
    "P0-COMPARABILITY-RULING-2026-12-27.md")
PMC_MANIFEST_PATH = Path(
    "/home/carlid/dev/m5-rig/private/lead-newline-v1/"
    "pmc-tokenizer-input-manifest.json")
PMC_MANIFEST_SHA256 = "8b92ca859ebfee03e93801c0da96a38434fceffe7e186834b7fe00d203fd3fff"
TARGET_SIZE = 16543  # released NL1 vocab entry count (vocab 86af9d57…)
RANKING_RULE = ("canonical fmt.expand_vocab: preserve supplied IDs; rank "
                "candidates by descending occurrence count, ascending "
                "BLAKE2b-128 token hash, then token spelling; no frequency "
                "threshold; no post-hoc target adjustment")


def main() -> int:
    fmt, _f1 = C.load_format_modules()
    C.verify_pinned_file(RULING_PATH, RULING_SHA256, "comparability ruling")
    C.verify_pinned_file(PMC_MANIFEST_PATH, PMC_MANIFEST_SHA256,
                         "PMC tokenizer-input manifest")

    base = fmt.build_vocab([], include_option_roles=True, k_max=C.K_MAX)
    fmt._validate_od_vocab(base)
    base_sha = C.sha256_bytes(C.canonical_vocab_bytes(base))

    record = {
        "schema": "p0-control-rebuild-preregistration-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seat_head_commit": C.git_head(C.REPO_ROOT),
        "base_commit": C.BASE_COMMIT,
        "ruling_path": str(RULING_PATH),
        "ruling_sha256": RULING_SHA256,
        "pmc_manifest_path": str(PMC_MANIFEST_PATH),
        "pmc_manifest_sha256": PMC_MANIFEST_SHA256,
        "base_vocab": base,
        "base_vocab_sha256": base_sha,
        "base_vocab_size": len(base),
        "base_definition": ("fmt.build_vocab([], include_option_roles=True, "
                            "k_max=8) — specials 0-4 + option role tokens"),
        "target_size": TARGET_SIZE,
        "target_size_source": ("released NL1 vocab entry count "
                               "(vocab.json 86af9d57…, 16,543 contiguous IDs)"),
        "ranking_rule": RANKING_RULE,
        "k_max": C.K_MAX,
        "max_seq_len": C.MAX_SEQ_LEN,
        "constraints": ("no frequency threshold; no val/test P0 text in vocab; "
                        "no OD information; no post-hoc target adjustment; "
                        "PMC use authorized for incumbent vocab construction "
                        "only (not PMC decision-row use)"),
        "aggregate_only": True,
    }
    out = C.EVIDENCE_ROOT / "reports" / "control-rebuild-preregistration.json"
    sha = C.write_json_aggregate(out, record)
    print(json.dumps({"preregistration": str(out), "sha256": sha,
                      "base_vocab_sha256": base_sha,
                      "base_vocab_size": len(base),
                      "target_size": TARGET_SIZE}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
