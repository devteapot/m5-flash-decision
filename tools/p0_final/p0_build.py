#!/usr/bin/env python3
"""p0_build.py — dual-arm deterministic double-build of the P0 A1 packs.

Per arm x split, runs the PRODUCTION CLI evals/od-adapter/format_nl1.py
(unmodified, SHA-pinned at base 28a8ab1e) twice into two fresh output
directories (build-1, build-2) at T=4096 / k_max=8 / eval-only (the
authorized rows carry no label fields; no target/outcome is fabricated),
then proves byte identity of every output file across the two builds.

Arms:
  final-nl1         --tokenizer-module <read-only worktree>@31b1f46
                      tools/nl_tokenizer.py --vocab build-a/vocab.json
  incumbent-control --tokenizer-module tools/p0_final/
                      incumbent_wordlevel_tokenizer.py --vocab <fresh
                      control vocab.json materialized here in canonical
                      producer form>

Fail-closed: any CLI failure, vocab-byte mismatch, meta invalidity, size
mismatch, or byte-identity failure is recorded as a defect; no rows are
dropped, truncated, or substituted. Writes per-arm/per-split manifests
(suitable for later native format_nl1.py --reject-yield-json and
incumbent-equivalent scans, with exact reproduction argv) and an aggregate
double-build report. Aggregate-only manifest content (SHAs/counts only).
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p0_common as C  # noqa: E402


def shas_of_dir(directory: Path) -> dict:
    out = {}
    for path in sorted(directory.iterdir()):
        if path.is_file():
            out[path.name] = {"sha256": C.sha256_file(path),
                              "bytes": path.stat().st_size}
    return out


def run_cli(argv: list[str], log_path: Path) -> tuple[int, str]:
    try:
        proc = subprocess.run([sys.executable] + argv, cwd=str(C.REPO_ROOT),
                              capture_output=True, text=True, timeout=3600)
        code, stderr = proc.returncode, proc.stderr
        stdout = proc.stdout
    except subprocess.TimeoutExpired as exc:
        code, stderr, stdout = 124, f"TIMEOUT after 3600s: {exc}", ""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        "ARGV: " + " ".join(argv) + "\n\nSTDOUT:\n" + stdout
        + "\nSTDERR:\n" + stderr, encoding="utf-8")
    return code, stderr


def main() -> int:
    fmt, f1 = C.load_format_modules()
    head = C.git_head(C.REPO_ROOT)
    created = datetime.now(timezone.utc).isoformat()

    # scan-index (from p0_scan.py) binds the reject-yield report SHAs
    scan_index_path = C.EVIDENCE_ROOT / "reports" / "scan-index.json"
    scan_index = json.loads(scan_index_path.read_bytes().decode("utf-8"))

    all_rows = {split: C.read_items_jsonl(split) for split in C.SPLITS}
    train_rows = [row for _raw, row in all_rows["train"]]
    arms = C.build_arms(train_rows, fmt, f1)

    packs_root = C.EVIDENCE_ROOT / "packs"
    logs_root = C.EVIDENCE_ROOT / "logs"
    manifests_dir = C.EVIDENCE_ROOT / "manifests"

    # --- materialize the incumbent-control vocab (canonical producer form) --
    inc = arms["incumbent-control"]
    inc_vocab_dir = packs_root / "incumbent-control"
    inc_vocab_dir.mkdir(parents=True, exist_ok=True)
    inc_vocab_path = inc_vocab_dir / "vocab.json"
    vocab_bytes = C.canonical_vocab_bytes(inc["vocab"])
    inc_vocab_path.write_bytes(vocab_bytes)
    inc_vocab_sha = C.sha256_bytes(vocab_bytes)
    if inc_vocab_sha != inc["vocab_sha256"]:
        raise ValueError("incumbent vocab materialization SHA mismatch")
    inc["vocab_path"] = str(inc_vocab_path)
    # fail-closed reload through the production loader
    reloaded = fmt.load_vocab_json(inc_vocab_path)
    if reloaded != inc["vocab"]:
        raise ValueError("incumbent vocab reload mismatch")

    report = {
        "schema": "p0-final-double-build-report-v1",
        "base_commit": C.BASE_COMMIT,
        "seat_head_commit": head,
        "created_utc": created,
        "max_seq_len": C.MAX_SEQ_LEN,
        "k_max": C.K_MAX,
        "eval_only": True,
        "eval_only_reason": ("authorized P0 rows carry no label fields "
                             "(key census in schema-compat-report.json); no "
                             "target/outcome is fabricated"),
        "incumbent_control_vocab": {
            "path": str(inc_vocab_path),
            "sha256": inc_vocab_sha,
            "vocab_size": inc["vocab_size"],
            "role_image_sha256": inc["role_image_sha256"],
            "source": inc["vocab_source"],
        },
        "combos": {},
        "defects": [],
        "aggregate_only": True,
    }

    format_nl1_path = C.OD_ADAPTER_DIR / "format_nl1.py"
    overall_ok = True

    for arm in C.ARMS:
        arm_info = arms[arm]
        for split in C.SPLITS:
            combo_key = f"{arm}/{split}"
            input_path = C.INPUT_DIR / C.INPUTS[split]["file"]
            C.verify_pinned_file(input_path, C.INPUTS[split]["sha256"],
                                 f"items[{split}]")
            module_path = arm_info["module_path"]
            vocab_path = arm_info["vocab_path"]
            base_argv = [
                str(format_nl1_path),
                "--items", str(input_path),
                "--tokenizer-module", module_path,
                "--vocab", vocab_path,
                "--max-seq-len", str(C.MAX_SEQ_LEN),
                "--split", split,
                "--k-max", str(C.K_MAX),
                "--eval-only",
            ]
            builds = {}
            combo_ok = True
            defect = None
            for tag in ("build-1", "build-2"):
                out_dir = packs_root / arm / split / tag
                if out_dir.exists():
                    raise ValueError(f"fresh-dir violation: {out_dir} exists")
                log_path = logs_root / f"build-{arm}-{split}-{tag}.log"
                argv = base_argv + ["--out", str(out_dir)]
                code, stderr = run_cli(argv, log_path)
                entry = {"dir": str(out_dir), "exit_code": code,
                         "log": str(log_path),
                         "log_sha256": C.sha256_file(log_path)}
                if code != 0:
                    combo_ok = False
                    defect = (f"CLI exit {code}; see log; stderr tail: "
                              f"{stderr.strip()[-300:]}")
                    entry["files"] = (shas_of_dir(out_dir)
                                      if out_dir.exists() else {})
                    builds[tag] = entry
                    break
                files = shas_of_dir(out_dir)
                entry["files"] = files
                # fail-closed output checks
                n = C.INPUTS[split]["rows"]
                expected = {
                    f"{split}_tokens.bin": n * C.MAX_SEQ_LEN * 2,
                    f"{split}_len.bin": n * 4,
                    f"{split}_k.bin": n * 4,
                    "vocab.json": None,
                    "meta.json": None,
                }
                if set(files) != set(expected):
                    combo_ok = False
                    defect = f"unexpected file set: {sorted(files)}"
                for name, size in expected.items():
                    if size is not None and name in files \
                            and files[name]["bytes"] != size:
                        combo_ok = False
                        defect = f"{name} size {files[name]['bytes']} != {size}"
                if "vocab.json" in files and \
                        files["vocab.json"]["sha256"] != arm_info["vocab_sha256"]:
                    combo_ok = False
                    defect = "emitted vocab.json SHA != arm vocab pin"
                if "meta.json" in files:
                    meta = json.loads(
                        (out_dir / "meta.json").read_bytes().decode("utf-8"))
                    try:
                        fmt.validate_metadata(meta, arm_info["vocab"], C.K_MAX)
                    except Exception as exc:
                        combo_ok = False
                        defect = f"written meta.json invalid: {exc}"
                    entry["meta_summary"] = {
                        "num_examples": meta.get("num_examples"),
                        "min_observed_len": meta.get("min_observed_len"),
                        "max_observed_len": meta.get("max_observed_len"),
                        "k_values": meta.get("k_values"),
                        "nl1_span_count": meta.get("nl1_span_count"),
                        "nl1_spans_sha256": meta.get("nl1_spans_sha256"),
                        "a1_pool_required": meta.get("a1_pool_required"),
                        "guard_intersection": meta.get("guard_intersection"),
                        "max_seq_len": meta.get("max_seq_len"),
                    }
                builds[tag] = entry
            byte_identity = None
            if combo_ok and len(builds) == 2:
                f1_files = builds["build-1"]["files"]
                f2_files = builds["build-2"]["files"]
                byte_identity = (f1_files == f2_files)
                if not byte_identity:
                    combo_ok = False
                    defect = "build-1/build-2 byte identity FAILED"
            combo = {
                "arm": arm,
                "split": split,
                "input_path": str(input_path),
                "input_sha256": C.INPUTS[split]["sha256"],
                "rows": C.INPUTS[split]["rows"],
                "items_map": scan_index["splits"][split],
                "tokenizer": {
                    "module_path": module_path,
                    "module_sha256": arm_info["module_sha256"],
                    "module_commit": arm_info["module_commit"],
                    "vocab_path": vocab_path,
                    "vocab_sha256": arm_info["vocab_sha256"],
                    "vocab_size": arm_info["vocab_size"],
                    "role_image_sha256": arm_info["role_image_sha256"],
                },
                "format": {
                    "format_nl1_py_sha256": C.FORMAT_NL1_PY_SHA256,
                    "format_py_sha256": C.FORMAT_PY_SHA256,
                    "max_seq_len": C.MAX_SEQ_LEN,
                    "k_max": C.K_MAX,
                    "eval_only": True,
                    "guard_intersection":
                        "reference_row_mask_and_piece_guard",
                },
                "builds": builds,
                "byte_identity": byte_identity,
                "reject_yield_report":
                    scan_index["arms"][arm]["reports"][split],
                "reproduction": {
                    "build_argv": base_argv + ["--out", "<FRESH-DIR>"],
                    "reject_yield_argv": [
                        str(format_nl1_path),
                        "--items", str(input_path),
                        "--tokenizer-module", module_path,
                        "--vocab", vocab_path,
                        "--max-seq-len", str(C.MAX_SEQ_LEN),
                        "--k-max", str(C.K_MAX),
                        "--reject-yield-json", "<OUT.json>",
                    ],
                },
                "verdict": "PASS" if combo_ok else f"FAIL: {defect}",
            }
            if not combo_ok:
                overall_ok = False
                report["defects"].append(f"{combo_key}: {defect}")
            report["combos"][combo_key] = combo

            # per-arm/per-split manifest
            manifest = dict(combo)
            manifest.update({
                "schema": "p0-final-arm-split-manifest-v1",
                "base_commit": C.BASE_COMMIT,
                "seat_head_commit": head,
                "created_utc": created,
                "assignment_sha256": C.ASSIGNMENT_SHA256,
                "suitable_for": ("native format_nl1.py --reject-yield-json "
                                 "scan and incumbent-equivalent scan via the "
                                 "exact reproduction argv above"),
                "aggregate_only": True,
                "raw_text_or_ids_emitted": False,
            })
            mpath = manifests_dir / f"manifest-{arm}-{split}.json"
            msha = C.write_json_aggregate(mpath, manifest)
            combo["manifest"] = {"path": str(mpath), "sha256": msha}
            print(f"{combo_key}: verdict={combo['verdict']} "
                  f"byte_identity={byte_identity}", file=sys.stderr)

    report["verdict"] = "PASS" if overall_ok else "ISSUES"
    out = C.EVIDENCE_ROOT / "reports" / "double-build-report.json"
    sha = C.write_json_aggregate(out, report)
    print(json.dumps({"report": str(out), "sha256": sha,
                      "verdict": report["verdict"],
                      "defects": report["defects"]}, indent=2))
    return 0 if overall_ok else 4


if __name__ == "__main__":
    sys.exit(main())
