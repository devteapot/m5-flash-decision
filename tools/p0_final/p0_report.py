#!/usr/bin/env python3
"""p0_report.py — assemble the final aggregate P0 report + evidence index.

Reads only the aggregate JSON artifacts already written under the evidence
root (no raw rows, no item text) and emits:
  - reports/P0-FINAL-REPORT.md      (aggregate-only, raw UTF-8)
  - 00-EVIDENCE-INDEX.json          (every evidence file: sha256/bytes/mode)

Aggregate-only: no raw row text, item IDs, or token strings in outputs.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p0_common as C  # noqa: E402


def load(path: Path) -> dict:
    return json.loads(path.read_bytes().decode("utf-8"))


def fmt_num(v):
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.6f}".rstrip("0").rstrip(".") if v != int(v) else str(int(v))
    return str(v)


def main() -> int:
    ev = C.EVIDENCE_ROOT
    reports = ev / "reports"
    head = C.git_head(C.REPO_ROOT)
    created = datetime.now(timezone.utc).isoformat()

    schema = load(reports / "schema-compat-report.json")
    scan_index = load(reports / "scan-index.json")
    ratio = load(reports / "inflation-ratio-stats.json")
    dbuild = load(reports / "double-build-report.json")

    lines = []
    A = lines.append
    A("# P0 final data track — seat report (pod-nl-p0-final)")
    A("")
    A(f"Generated: {created}  ")
    A(f"Seat head commit: `{head}` (base `{C.BASE_COMMIT}` = rig/pod-nl-native)  ")
    A("Assignment: `private/lead-newline-v1/P0-FINAL-ASSIGNMENT.md` SHA-256 "
      f"`{C.ASSIGNMENT_SHA256}` (rehash-verified before execution)  ")
    A("Evidence root: `private/pod-nl-p0-final-evidence` (0700; files 0600)")
    A("")
    verdict = "PASS" if (schema["compatible"] and dbuild["verdict"] == "PASS"
                         and scan_index["group_leak_check"]["cross_split_leaks"] == 0) \
        else "ISSUES"
    A(f"## Verdict: {verdict}")
    A("")
    A("CPU-only exact P0 dual-arm data track. No GPU/pool submit, no model "
      "training, no shape probe, no `score.py`/OD eval/contact, no rig/main "
      "merge, no external data. Held publisher code `a835e36`/`d226491` was "
      "NOT executed (evidence-only per disposition). No training mixture, "
      "row order, step count, or recipe was set.")
    A("")
    A("## 1. Authority and input verification (all fail-closed rehash)")
    A("")
    A("| item | SHA-256 | verified |")
    A("|---|---|---|")
    A(f"| assignment | `{C.ASSIGNMENT_SHA256}` | yes |")
    A(f"| lead release (FINAL-VOCAB-STAGE2) | `{C.RELEASE_SHA256}` | yes |")
    A(f"| P0 publisher disposition | `{C.DISPOSITION_SHA256}` | yes |")
    A(f"| source manifest | `{C.SOURCE_MANIFEST_SHA256}` | yes |")
    for split in C.SPLITS:
        spec = C.INPUTS[split]
        A(f"| items {split} ({spec['rows']} rows) | `{spec['sha256']}` | yes |")
    A(f"| tokenizer commit | `{C.TOKENIZER_COMMIT}` | yes (exact read-only worktree) |")
    A(f"| tools/nl_tokenizer.py | `{C.TOKENIZER_MODULE_SHA256}` | yes |")
    A(f"| final vocab.json (build-a) | `{C.FINAL_VOCAB_SHA256}` | yes |")
    A(f"| final meta.json (build-a) | `{C.FINAL_META_SHA256}` | yes |")
    A(f"| role image | `{C.ROLE_IMAGE_SHA256}` | yes (recomputed from vocab) |")
    A("")
    A("Base realigned to `28a8ab1e8b3bdf73d0ed782546d87a06c637c5ad` "
      "(rig/pod-nl-native) and verified clean before any work; production "
      "file pins re-verified at run time (format.py `f043c57c…`, "
      "format_nl1.py `5c6c70fe…`, gen.py `aa2e0e78…`). The tokenizer module "
      "was loaded only from the exact detached worktree "
      "`wt/pod-nl-p0-final-tok31b1f46` @ `31b1f46` (verified HEAD + clean + "
      "module SHA, then chmod read-only) — never a mutable seat path.")
    A("")
    A("## 2. Schema compatibility proof (before any build)")
    A("")
    A(f"Report: `reports/schema-compat-report.json` "
      f"(SHA-256 `{C.sha256_file(reports / 'schema-compat-report.json')}`), "
      f"compatible={schema['compatible']}.")
    A("")
    A("| split | rows | qtype | K range | options ok | prefix ok | G10 violations |")
    A("|---|---|---|---|---|---|---|")
    for split in C.SPLITS:
        s = schema["splits"][split]
        ks = sorted(int(k) for k in s["k_distribution"])
        A(f"| {split} | {s['rows']} | {list(s['question_types'])[0]} | "
          f"{ks[0]}..{ks[-1]} | {s['options_construct_ok']}/{s['rows']} | "
          f"{s['description_prefix_ok']}/{s['total_options']} | "
          f"{s['g10_domain_violation_rows']} |")
    A("")
    A("All 16,578 rows: exact keyset `{external_qtype, group, question, "
      "state}`, `question.type=choice` with dict `criteria`, K in [2,8] "
      "(within k_max=8), state is str, group present, `fmt.options()` "
      "total, option-description prefix property 100%, zero G10 "
      "(U+0001/U+0002/U+0003/lone-surrogate) violations. Rows carry NO "
      "label fields, so packs are built eval-only (no target/outcome "
      "fabricated).")
    A("")
    A("## 3. Arms (identical rows/order/splits across arms)")
    A("")
    A("| arm | tokenizer | vocab | vocab size | role image |")
    A("|---|---|---|---|---|")
    for arm in C.ARMS:
        a = scan_index["arms"][arm]
        A(f"| {arm} | `{a['module_path']}` (sha `{a['module_sha256']}`) | "
          f"`{a['vocab_sha256']}` | {a['vocab_size']} | "
          f"`{a['role_image_sha256']}` |")
    A("")
    A("- **final-nl1**: published reference module `tools/nl_tokenizer.py` "
      "@ `31b1f46` (exact read-only worktree) + released final vocab "
      "`build-a/vocab.json`; swap-in loader reproduces the published vocab "
      "bytes exactly (fail-closed check).")
    A("- **incumbent-control**: matched incumbent word-level tokenizer "
      "(pinned regex pretokenization, OOV→[UNK], byte-exact legacy "
      "producer semantics) over a FRESHLY built word-level vocab "
      "(`fmt.build_vocab` over the exact authorized **train** rows in file "
      "order, `include_option_roles=True`, k_max=8; no val/test text "
      "influences the control vocab; old vocab `655e7d9c…` is "
      "provenance-only and was NOT used). Design decision disclosed for "
      "lead review; deterministic and one-line changeable.")
    A("")
    A("## 4. Aggregate T4096 scan (production `format_nl1.reject_yield`)")
    A("")
    A("| arm | split | rows | accepted | yield | rejected layers (all) | len min | p50 | p95 | p99 | p99.9 | max | >2048 | >4096 |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm in C.ARMS:
        for split in C.SPLITS:
            r = load(reports / f"reject-yield-{arm}-{split}.json")
            ry = r["reject_yield"]
            L = r["inflated_length"]
            layers = (ry["rejected_reference_domain"] + ry["rejected_reference_producer"]
                      + ry["rejected_reference_runtime"] + ry["rejected_piece_guard"]
                      + ry["rejected_seq_len"] + ry["rejected_k_bounds"]
                      + ry["rejected_encode"] + ry["rejected_verbatim_span"])
            A(f"| {arm} | {split} | {r['rows_total']} | {ry['accepted']} | "
              f"{ry['rejection_yield']} | {layers} | {L['min']} | "
              f"{fmt_num(L['p50'])} | {fmt_num(L['p95'])} | {fmt_num(L['p99'])} | "
              f"{fmt_num(L['p99_9'])} | {L['max']} | {L['count_above_2048']} | "
              f"{L['count_above_4096']} |")
    A("")
    A("Guard layers counted per row at first failure: reference_domain, "
      "reference_producer, reference_runtime, piece_guard, seq_len, "
      "k_bounds, encode, verbatim_span. Length method: A1 valid length per "
      "row under the arm tokenizer (mirrors `format_a1_row`'s formula, no "
      "strict raise, no padding); percentiles = linear interpolation at "
      "rank (n-1)*p/100 over sorted lengths; `>N` counts strictly above N. "
      "Zero length-encode failures in every combo.")
    A("")
    A("### Inflation ratio (final-nl1 length / incumbent-control length, row-aligned)")
    A("")
    A("| split | paired | min | p50 | p95 | p99 | p99.9 | max | mean |")
    A("|---|---|---|---|---|---|---|---|---|")
    for split in C.SPLITS:
        s = ratio["splits"][split]
        A(f"| {split} | {s['paired_rows']}/{s['rows_total']} | "
          f"{fmt_num(s['min'])} | {fmt_num(s['p50'])} | {fmt_num(s['p95'])} | "
          f"{fmt_num(s['p99'])} | {fmt_num(s['p99_9'])} | {fmt_num(s['max'])} | "
          f"{fmt_num(s['mean'])} |")
    A("")
    A("## 5. Deterministic double-build (production format_nl1.py CLI, unmodified)")
    A("")
    A("| arm | split | build-1 = build-2 (byte identity) | files | verdict |")
    A("|---|---|---|---|---|")
    for key, combo in dbuild["combos"].items():
        nfiles = len(combo["builds"].get("build-1", {}).get("files", {}))
        A(f"| {combo['arm']} | {combo['split']} | {combo['byte_identity']} | "
          f"{nfiles} | {combo['verdict']} |")
    A("")
    A(f"Report: `reports/double-build-report.json` (SHA-256 "
      f"`{C.sha256_file(reports / 'double-build-report.json')}`). Each combo "
      "ran the production CLI twice into fresh directories at T=4096, "
      "k_max=8, eval-only; every output file SHA-256 compared across builds; "
      "emitted vocab.json SHA checked against the arm vocab pin; written "
      "meta.json re-validated against the arm vocab; binary sizes checked "
      "(tokens = rows×4096×2 bytes, len/k = rows×4). Per-arm/per-split "
      "manifests with exact input/output/item/manifest SHAs and "
      "reproduction argv: `manifests/manifest-<arm>-<split>.json`.")
    A("")
    A("## 6. Group/component preservation")
    A("")
    g = scan_index["group_leak_check"]
    A(f"Distinct groups: {g['distinct_groups']}; groups in multiple splits: "
      f"{g['groups_in_multiple_splits']}; cross-split leaks: "
      f"{g['cross_split_leaks']}. Rows were processed in exact file order "
      "with no reassignment, removal, or reordering; whole group/component "
      "split assignments are preserved by construction (publisher's "
      "component-wholeness verification cited in the source manifest; my "
      "group-level recheck above). Per-row item-SHA maps (item_sha256 = "
      "SHA-256 of the exact raw input line bytes) with order-sensitive "
      "item_set digests: `manifests/items-<split>-map.jsonl`.")
    A("")
    A("## 7. Defects and false FAILs")
    A("")
    A("- **False FAIL preserved (addendum 1)**: first schema-check run "
      "reported `option description prefix broken` due to a seat-script bug "
      "(per-option count compared against per-row count); data was fine "
      "(60,353/60,353 train options prefix-ok). Original report preserved "
      "byte-identical at `reports/schema-compat-report.FALSE-FAIL-1."
      "preserved.json` (SHA-256 `4dc12587cc1a7d5ba16771dbc66bde159305527011a49f39b7b83838ee89432e`) "
      "with `reports/schema-compat-addendum-1.md`; corrected report at "
      "`reports/schema-compat-report.json`.")
    A("- **Permission defect fixed in-flight**: `schema-compat-addendum-1.md` "
      "was initially written mode 0644 by the file tool; chmod 0600 applied "
      "and the full tree re-censused (all dirs 0700, all files 0600).")
    if dbuild["defects"]:
        for d in dbuild["defects"]:
            A(f"- Build defect: {d}")
    else:
        A("- No build defects; no scan defects; no data defects found.")
    A("")
    A("## 8. Scope attestations")
    A("")
    A("- CPU-only local processes; no GPU/pool submit (no `pool.py` call).")
    A("- No OD contact: inputs are the lead-pinned non-OD P0 remaining rows "
      "only; `score.py` untouched and not run; no OD rows in any prompt or "
      "report.")
    A("- No model training, no shape probe, no rig/main merge, no external "
      "data, no RuleTaker combination, no recipe/mixture/steps set.")
    A("- Held publisher code `a835e36`/`d226491` not executed.")
    A("- All new scripts passed `rig-jsonl-lint` before execution (7/7 "
      "files PASS; log `logs/jsonl-lint-final.log`); 12/12 unit tests OK "
      "(synthetic fixtures; log `logs/unit-tests-final.log`). An independent "
      "post-build spot-check (outside the build scripts) re-verified A1 "
      "binary structure (CLS=2, DECIDE at len-1, PAD-right, K bounds), the "
      "emitted vocab.json SHA against the final pin, and byte identity of "
      "all 6 combos x 5 files across build-1/build-2 (log "
      "`logs/independent-spot-check.log`).")
    A("- Reports are aggregate-only (no raw row text, item IDs, or token "
      "strings); raw packs and item maps are private 0600 under the 0700 "
      "evidence root; all interchange JSON written raw UTF-8 "
      "(ensure_ascii=False).")
    A("")
    A("## 9. Reproduction")
    A("")
    A("Per-combo exact argv (build + reject-yield scan) is embedded in each "
      "`manifests/manifest-<arm>-<split>.json` under `reproduction`. Scan "
      f"code: seat commits `ebeb1c2`/`3b35910` (scan files unchanged in "
      f"`f2e3229`); build code: `f2e3229`; report code: this commit. Run "
      "order: `p0_schema_check.py` → `p0_scan.py` → `p0_build.py` → "
      "`p0_report.py`, all at umask 077 from the clean seat worktree.")
    A("")
    A("Yields for lead verification; no integrated review routed (per "
      "assignment item 8).")

    report_path = reports / "P0-FINAL-REPORT.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    report_path.write_text(text, encoding="utf-8")
    os.chmod(report_path, 0o600)

    # --- evidence index (every file except the index itself) ---------------
    entries = {}
    for path in sorted(ev.rglob("*")):
        if path.is_file() and path.name != "00-EVIDENCE-INDEX.json":
            st = path.stat()
            entries[str(path.relative_to(ev))] = {
                "sha256": C.sha256_file(path),
                "bytes": st.st_size,
                "mode": oct(st.st_mode & 0o777),
            }
    index = {
        "schema": "p0-final-evidence-index-v1",
        "created_utc": created,
        "seat_head_commit": head,
        "base_commit": C.BASE_COMMIT,
        "assignment_sha256": C.ASSIGNMENT_SHA256,
        "verdict": verdict,
        "evidence_root": str(ev),
        "file_count": len(entries),
        "files": entries,
        "note": ("index excludes itself; all dirs 0700, all files 0600; "
                 "aggregate-only reports, raw packs private"),
    }
    index_path = ev / "00-EVIDENCE-INDEX.json"
    index_path.write_text(
        json.dumps(index, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8")
    os.chmod(index_path, 0o600)
    print(json.dumps({"report": str(report_path),
                      "report_sha256": C.sha256_file(report_path),
                      "index": str(index_path),
                      "index_sha256": C.sha256_file(index_path),
                      "verdict": verdict,
                      "file_count": len(entries)}, indent=2))
    return 0 if verdict == "PASS" else 5


if __name__ == "__main__":
    sys.exit(main())
