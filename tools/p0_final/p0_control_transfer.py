#!/usr/bin/env python3
"""p0_control_transfer.py — updated native transfer proof for the rebuilt control.

P0-COMPARABILITY-RULING-2026-12-27.md item 5: "Update the native transfer
proof and Stage-1 control plan so the incumbent arm uses the identical new
vocab in Stage 1 and Stage 2."

Runs the production evals/od-repr/nl1_transfer_proof.py proof matrix
(unmodified) with a custom two-arm set:
  - incumbent-control: the REBUILT pinned vocab (PMC od-token-counts-v1 +
    canonical fmt.expand_vocab @ target 16543) with the word-level incumbent
    tokenizer;
  - nl1-reference: the released final vocab 86af9d57… with the published
    reference module tools/nl_tokenizer.py @31b1f46 (swap-in path).

Both arms x {plain, ASan/UBSan}; newly generated synthetic checkpoints only;
proves identical Stage-1/Stage-2 vocab within each arm, transfer round-trip,
and fail-closed negatives incl. cross-arm decode rejection. CPU-only.

Also emits the updated Stage-1 control plan (aggregate pins only).

Usage: p0_control_transfer.py --incumbent-vocab PATH --incumbent-vocab-sha SHA
       --out RECORD.json --work-dir DIR --plan PLAN.md
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "evals" / "od-repr"))
import p0_common as C  # noqa: E402
import nl1_transfer_proof as proof  # noqa: E402
import format as fmt  # noqa: E402
import format_nl1 as f1  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--incumbent-vocab", required=True)
    parser.add_argument("--incumbent-vocab-sha", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--plan", required=True)
    args = parser.parse_args()

    inc_vocab_path = Path(args.incumbent_vocab)
    out_path = Path(args.out)
    work_dir = Path(args.work_dir)
    plan_path = Path(args.plan)
    for p in (out_path, work_dir, plan_path):
        if p.exists():
            raise SystemExit(f"refuse to overwrite existing path: {p}")

    # --- fail-closed pins ----------------------------------------------------
    C.verify_pinned_file(inc_vocab_path, args.incumbent_vocab_sha,
                         "rebuilt incumbent vocab")
    C.verify_pinned_file(C.FINAL_VOCAB_PATH, C.FINAL_VOCAB_SHA256, "final vocab")
    C.verify_pinned_file(C.TOKENIZER_MODULE, C.TOKENIZER_MODULE_SHA256,
                         "reference tokenizer module")
    if C.git_head(C.TOKENIZER_WORKTREE) != C.TOKENIZER_COMMIT:
        raise SystemExit("tokenizer worktree HEAD != pinned commit")
    inc_vocab = fmt.load_vocab_json(inc_vocab_path)
    final_vocab = fmt.load_vocab_json(C.FINAL_VOCAB_PATH)

    arms = {
        "incumbent-control": {
            "vocab": inc_vocab,
            "tokenizer_kind": ("word-level-regex (incumbent type; canonical "
                               "fmt.expand_vocab over PMC od-token-counts-v1 "
                               "@ target 16543, comparability ruling "
                               "ad5855da…)"),
            "make_tokenizer": lambda v: f1.WordLevelTokenizer(v),
        },
        "nl1-reference": {
            "vocab": final_vocab,
            "tokenizer_kind": ("pod-nl-tokenizer reference @ 31b1f46 "
                               "(published interface, swap-in path)"),
            "make_tokenizer": lambda v: f1.load_tokenizer_module(
                C.TOKENIZER_MODULE, v),
        },
    }

    record = proof.run_proof(work_dir, out_path, arms=arms)

    # --- fail-closed post-checks ---------------------------------------------
    problems = []
    if record.get("verdict") != "PASS" or record.get("failed_checks") != 0:
        problems.append(f"proof verdict={record.get('verdict')} "
                        f"failed={record.get('failed_checks')}")
    for name, expected_sha in (("incumbent-control", args.incumbent_vocab_sha),
                               ("nl1-reference", C.FINAL_VOCAB_SHA256)):
        arm = record["arms"].get(name, {})
        if arm.get("vocab_sha256") != expected_sha:
            problems.append(f"{name} vocab_sha256 != pin")
        if not arm.get("stage1_stage2_vocab_identical"):
            problems.append(f"{name} stage1/stage2 vocab not identical")
        if arm.get("stage1_vocab_sha256") != arm.get("stage2_vocab_sha256"):
            problems.append(f"{name} stage1 != stage2 vocab SHA")
    summary = {
        "record": str(out_path),
        "record_sha256": C.sha256_file(out_path),
        "verdict": record.get("verdict"),
        "total_checks": record.get("total_checks"),
        "failed_checks": record.get("failed_checks"),
        "arms": {name: {"vocab_sha256": record["arms"][name].get("vocab_sha256"),
                        "vocab_size": record["arms"][name].get("vocab_size"),
                        "role_image_sha256_python":
                            record["arms"][name].get("role_image_sha256_python"),
                        "stage1_stage2_vocab_identical":
                            record["arms"][name].get("stage1_stage2_vocab_identical")}
                for name in record.get("arms", {})},
        "problems": problems,
    }

    # --- updated Stage-1 control plan (aggregate pins only) -------------------
    inc_arm = record["arms"]["incumbent-control"]
    plan = f"""# Stage-1 control plan v2 — rebuilt incumbent arm (pod-nl-p0-final)

Generated: {datetime.now(timezone.utc).isoformat()}
Authority: P0-COMPARABILITY-RULING-2026-12-27.md SHA-256 ad5855dac0e0078a21713fd99b9a841567f7cfd54ff0e411fab56e14509ab7e7
Seat head: {C.git_head(C.REPO_ROOT)} (base {C.BASE_COMMIT})

## Bound pins (incumbent-control arm)

- Stage-1 vocab SHA-256 == Stage-2 vocab SHA-256 == `{inc_arm.get('vocab_sha256')}`
  (identical within arm; proven by transfer record `{out_path.name}` SHA-256 `{C.sha256_file(out_path)}`)
- Vocab size: {inc_arm.get('vocab_size')} (target 16543, exactly matching the released NL1 vocab entry count)
- Role image SHA-256 (Python == production C++ derive_roles): `{inc_arm.get('role_image_sha256_python')}`
- Vocab construction: canonical `fmt.expand_vocab` over structured `od-token-counts-v1`
  manifest (source_data_sha256 = PMC tokenizer-input manifest `8b92ca859ebfee03e93801c0da96a38434fceffe7e186834b7fe00d203fd3fff`,
  source_rows = 8,561,980), base = `fmt.build_vocab([], include_option_roles=True, k_max=8)`
  (SHA-256 `43d25294ba1d1c3e3614f20fc667c622035908f64b7c6ade847f13c5fbc5ae85`),
  target_size = 16543, preregistered BEFORE counting (preregistration SHA-256
  `7e0c1540370ca4dff145b72b3aee9398454a81937fc141ab68461329cff7d5ae`).
- Tokenizer: incumbent word-level regex (pinned pretokenization, OOV -> [UNK]).

## Frozen envelope (unchanged; no GPU authorized)

- Architecture D256/H8/L4/F1024 (transfer proof ARCH pin), k_max=8, FP32.
- T=4096 / B=1 / init-batch1 remains the conservative candidate, NOT a training authorization.
- Preregistered seeds 101, 202, 303 (PLAN.md §2); three matched pairs required for endpoint claims.
- Stage-2 init-from: fresh-process only, optimizer step0; stepped load/resume forbidden (G1/G3).
- P0 packs remain scan/format-only (eval-only, no target/outcome) until a separate
  label-mapping lead addendum; no fabricated labels.
- NO GPU/pool submit, model training, shape probe, score.py/OD eval, or rig/main merge
  is authorized by this plan.

## Treatment arm (unchanged)

- final-nl1: vocab `86af9d57073a6885fa055c139b6776a1ea1c5dacdad1c2c0bf95c9d849288c7d`
  (16,543 IDs) + reference module `tools/nl_tokenizer.py` @ `31b1f46f74ad4e71c0346fc4346eec21e91bb0e1`;
  identical Stage-1/Stage-2 vocab within arm (same transfer record).
"""
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(plan, encoding="utf-8")
    summary["plan"] = str(plan_path)
    summary["plan_sha256"] = C.sha256_file(plan_path)
    print(json.dumps(summary, indent=2))
    return 0 if not problems else 6


if __name__ == "__main__":
    sys.exit(main())
