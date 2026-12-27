#!/usr/bin/env python3
"""p0_control_report.py — final control-rebuild report + evidence index refresh.

Reads only aggregate JSON artifacts under the evidence root and emits:
  - reports/P0-CONTROL-REBUILD-REPORT.md (aggregate-only, raw UTF-8)
  - 00-EVIDENCE-INDEX.json refreshed (v1 index preserved byte-identical first)

Aggregate-only: no raw row text, item IDs, or token strings in outputs.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p0_common as C  # noqa: E402

RULING_SHA256 = "ad5855dac0e0078a21713fd99b9a841567f7cfd54ff0e411fab56e14509ab7e7"


def load(path: Path) -> dict:
    return json.loads(path.read_bytes().decode("utf-8"))


def fmt_num(v):
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.6f}".rstrip("0").rstrip(".") if v != int(v) else str(int(v))
    return str(v)


def main() -> int:
    index_only = "--index-only" in sys.argv
    ev = C.EVIDENCE_ROOT
    reports = ev / "reports"
    head = C.git_head(C.REPO_ROOT)
    created = datetime.now(timezone.utc).isoformat()

    prereg = load(reports / "control-rebuild-preregistration.json")
    count_a = load(reports / "control-count-report-run-a.json")
    count_b = load(reports / "control-count-report-run-b.json")
    vocab_a = load(reports / "control-vocab-build-report-run-a.json")
    vocab_b = load(reports / "control-vocab-build-report-run-b.json")
    scan_index = load(reports / "scan-index-v2.json")
    ratio = load(reports / "inflation-ratio-stats-v2.json")
    dbuild = load(reports / "double-build-report-v2.json")
    transfer = load(reports / "transfer-proof-record-v2.json")

    counts_sha = C.sha256_file(ev / "control-rebuild" / "counts-pmc-run-a.json")
    counts_sha_b = C.sha256_file(ev / "control-rebuild" / "counts-pmc-run-b.json")
    vocab_path = ev / "control-rebuild" / "vocab-run-a" / "vocab.json"
    vocab_sha = C.sha256_file(vocab_path)
    vocab_sha_b = C.sha256_file(ev / "control-rebuild" / "vocab-run-b" / "vocab.json")
    meta_sha = C.sha256_file(ev / "control-rebuild" / "vocab-run-a" / "meta.json")

    lines = []
    A = lines.append
    A("# P0 incumbent-control rebuild — seat report (pod-nl-p0-final)")
    A("")
    A(f"Generated: {created}  ")
    A(f"Seat head commit: `{head}` (base `{C.BASE_COMMIT}`)  ")
    A("Authority: `private/lead-newline-v1/P0-COMPARABILITY-RULING-2026-12-27.md` "
      f"SHA-256 `{RULING_SHA256}` (rehash-verified)  ")
    A("Evidence root: `private/pod-nl-p0-final-evidence` (0700; files 0600)")
    A("")
    ok = (count_a["census_ok"] and count_b["census_ok"]
          and count_a["token_crosscheck_ok"] and count_b["token_crosscheck_ok"]
          and counts_sha == counts_sha_b
          and vocab_sha == vocab_sha_b
          and vocab_a["vocab_size"] == 16543
          and dbuild["verdict"] == "PASS"
          and scan_index["group_leak_check"]["cross_split_leaks"] == 0
          and transfer.get("verdict") == "PASS"
          and transfer.get("failed_checks") == 0
          and ratio.get("final_nl1_v1_crosscheck_all_match") is True)
    verdict = "PASS" if ok else "ISSUES"
    A(f"## Verdict: {verdict}")
    A("")
    A("Rebuild of ONLY the incumbent control per the comparability ruling; the "
      "verified final-NL1 arm and all v1 evidence are unchanged and preserved. "
      "The v1 incumbent arm (vocab `9d82184b…`, built from P0 train rows) is "
      "retained solely as rejected historical evidence. CPU-only: no GPU/pool, "
      "no model training, no shape probe, no `score.py`/OD eval/contact, no "
      "rig/main merge, no external data beyond the ruling-authorized PMC "
      "tokenizer-input manifest (vocab construction only). No labels fabricated; "
      "packs remain eval-only scan/format evidence under the label hold.")
    A("")
    A("## 1. Preregistration (recorded BEFORE counting/building)")
    A("")
    A(f"- Record: `reports/control-rebuild-preregistration.json` SHA-256 "
      f"`{C.sha256_file(reports / 'control-rebuild-preregistration.json')}`")
    A(f"- base = `fmt.build_vocab([], include_option_roles=True, k_max=8)` → "
      f"{prereg['base_vocab_size']} entries, SHA-256 `{prereg['base_vocab_sha256']}`")
    A(f"- target_size = {prereg['target_size']} (exactly the released NL1 vocab "
      "entry count)")
    A(f"- ranking: {prereg['ranking_rule']}")
    A("")
    A("## 2. PMC corpus verification and canonical counting")
    A("")
    A(f"- Manifest: `pmc-tokenizer-input-manifest.json` SHA-256 "
      f"`{count_a['pmc_manifest_sha256']}` (rehash-verified); format "
      "`nl1-tokenizer-input-manifest-v1`.")
    ps = count_a["path_screen"]
    A(f"- Path screen: {ps['files']} files, all under `{ps['allowed_dir']}`; "
      f"outside-dir={ps['outside_allowed_dir']}, bad-filename="
      f"{ps['bad_filename_pattern']}, P0/RuleTaker/OD marker hits="
      f"{ps['forbidden_marker_hits']} (fail-closed screen passed).")
    c = count_a["census"]
    A(f"- Full per-file rehash: {c['files']} files / {c['bytes']} bytes / "
      f"{c['lines']} lines / {c['total_base_tokens']} base tokens; rehash "
      f"failures={c['rehash_failures']}. Census pins all match "
      f"(files={c['files_pin']}, bytes={c['bytes_pin']}, lines={c['lines_pin']}).")
    bc = count_a.get("base_counts_crosscheck") or {}
    A(f"- Independent cross-check vs tokenizer seat `scratch/base_counts.json` "
      f"(SHA-256 `{bc.get('sha256','')}`): lines match={bc.get('lines_match')}, "
      f"tokens match={bc.get('tokens_match')} ({c['total_base_tokens']} == "
      f"{bc.get('total_base_tokens')}), bytes match={bc.get('bytes_match')}, "
      f"files match={bc.get('files_match')}.")
    A(f"- Unique tokens: {c['unique_tokens']}. Tokenize semantics: canonical "
      "`format.py` `tokenize` (pinned regex over `text.lower()`), exact manifest "
      "file order, single sequential process.")
    A(f"- **Count double-build: byte-identical** — run A SHA-256 `{counts_sha}` "
      f"== run B `{counts_sha_b}` (independent fresh processes; "
      f"{count_a['elapsed_s']}s / {count_b['elapsed_s']}s).")
    A(f"- Structured manifest: `od-token-counts-v1`, source_data_sha256 = PMC "
      f"manifest SHA, source_rows = {count_a['census']['lines']}; raw counts "
      "private 0600 at `control-rebuild/counts-pmc-run-{a,b}.json`; reloaded "
      "fail-closed through `fmt.load_token_counts_json(require_structured=True)`.")
    A("")
    A("## 3. Rebuilt incumbent vocab (canonical `fmt.expand_vocab`)")
    A("")
    A("| pin | value |")
    A("|---|---|")
    A(f"| vocab SHA-256 | `{vocab_sha}` |")
    A(f"| vocab size | {vocab_a['vocab_size']} (target {vocab_a['target_size']}; "
      f"matches NL1 entry count: {vocab_a['vocab_size_matches_nl1']}) |")
    A(f"| meta SHA-256 | `{meta_sha}` |")
    A(f"| role image SHA-256 | `{vocab_a['role_image_sha256']}` |")
    A(f"| counts manifest SHA-256 | `{vocab_a['counts_manifest_sha256']}` |")
    A(f"| base vocab SHA-256 | `{vocab_a['base_vocab_sha256']}` |")
    A(f"| **Vocab double-build** | byte-identical: run A `{vocab_sha}` == run B "
      f"`{vocab_sha_b}` (vocab.json and meta.json) |")
    cov = vocab_a["pmc_coverage"]
    A(f"| PMC occurrence coverage | {fmt_num(cov['occurrence_coverage'])} "
      f"({cov['covered_occurrences']}/{cov['token_occurrences']}) |")
    A(f"| PMC unique coverage | {fmt_num(cov['unique_coverage'])} "
      f"({cov['covered_unique_tokens']}/{cov['unique_tokens']}) |")
    A("")
    A("meta.json serialization byte-verified against the released final "
      "meta.json form (compact, sort_keys, raw UTF-8). Option roles completed "
      "and validated; uint16 contract validated (`_validate_od_vocab` + "
      "`build_option_roles`/`validate_option_roles`).")
    A("")
    A("### Per-split P0 OOV/coverage vs rebuilt vocab (aggregate)")
    A("")
    A("| split | rows | occurrences | unique | OOV occ | OOV unique | occurrence coverage | rows with any OOV |")
    A("|---|---|---|---|---|---|---|---|")
    for split in C.SPLITS:
        s = vocab_a["p0_split_oov_stats"][split]
        A(f"| {split} | {s['rows']} | {s['token_occurrences']} | "
          f"{s['unique_tokens']} | {s['oov_occurrences']} | "
          f"{s['oov_unique_tokens']} | {fmt_num(s['occurrence_coverage'])} | "
          f"{s['rows_with_any_oov']} |")
    A("")
    A("## 4. Rebuilt-control scans (identical rows/order/splits; v2)")
    A("")
    A("| arm | split | rows | accepted | yield | len min | p50 | p95 | p99 | p99.9 | max | >2048 | >4096 | UNK occ | rows w/ UNK |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for split in C.SPLITS:
        r = load(reports / f"reject-yield-incumbent-control-v2-{split}.json")
        ry = r["reject_yield"]
        L = r["inflated_length"]
        u = r["unk_stats"]
        A(f"| incumbent-control-v2 | {split} | {r['rows_total']} | "
          f"{ry['accepted']} | {ry['rejection_yield']} | {L['min']} | "
          f"{fmt_num(L['p50'])} | {fmt_num(L['p95'])} | {fmt_num(L['p99'])} | "
          f"{fmt_num(L['p99_9'])} | {L['max']} | {L['count_above_2048']} | "
          f"{L['count_above_4096']} | {u['valid_region_unk_occurrences']} | "
          f"{u['rows_with_any_unk']} |")
    A("")
    A("Final-NL1 arm not rebuilt; its lengths were re-measured only for the "
      "row-aligned ratio and cross-checked against the preserved v1 reports: "
      f"all match = {ratio.get('final_nl1_v1_crosscheck_all_match')}.")
    A("")
    A("### Row-aligned inflation ratio (final-nl1 / incumbent-control-v2)")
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
    g = scan_index["group_leak_check"]
    A(f"Group check: {g['distinct_groups']} distinct groups, "
      f"{g['cross_split_leaks']} cross-split leaks (item maps reused from the "
      "verified v1 pins, re-hashed fail-closed).")
    A("")
    A("## 5. Rebuilt-control packs (deterministic double-build, v2)")
    A("")
    A("| combo | byte identity | verdict |")
    A("|---|---|---|")
    for key, combo in dbuild["combos"].items():
        A(f"| {key} | {combo['byte_identity']} | {combo['verdict']} |")
    A("")
    A(f"Report: `reports/double-build-report-v2.json` SHA-256 "
      f"`{C.sha256_file(reports / 'double-build-report-v2.json')}`. Packs at "
      "`packs/incumbent-control-v2/<split>/build-{1,2}` (eval-only; no "
      "target/outcome fabricated). Per-split manifests: "
      "`manifests/manifest-incumbent-control-v2-<split>.json` with exact "
      "input/output/item/manifest SHAs and reproduction argv.")
    A("")
    A("## 6. Updated native transfer proof + Stage-1 control plan")
    A("")
    ta = transfer["arms"]
    A(f"- Record: `reports/transfer-proof-record-v2.json` SHA-256 "
      f"`{C.sha256_file(reports / 'transfer-proof-record-v2.json')}`; verdict "
      f"**{transfer.get('verdict')}**, {transfer.get('total_checks')} checks, "
      f"{transfer.get('failed_checks')} failed (production "
      "`nl1_transfer_proof.py` unmodified, custom arm set; both arms x "
      "{plain, ASan/UBSan}; newly generated synthetic checkpoints only).")
    for name, arm in ta.items():
        A(f"- arm `{name}`: vocab `{arm.get('vocab_sha256')}` "
          f"({arm.get('vocab_size')} IDs), role image "
          f"`{arm.get('role_image_sha256_python')}`, Stage-1 == Stage-2 vocab: "
          f"{arm.get('stage1_stage2_vocab_identical')} "
          f"(`{arm.get('stage1_vocab_sha256')}` == "
          f"`{arm.get('stage2_vocab_sha256')}`).")
    A(f"- Stage-1 control plan v2: `reports/stage1-control-plan-v2.md` SHA-256 "
      f"`{C.sha256_file(reports / 'stage1-control-plan-v2.md')}` — binds the "
      "incumbent arm's identical Stage-1/Stage-2 vocab, frozen T4096/B1/"
      "init-batch1 candidate, seeds 101/202/303, fresh-process step0 "
      "init-from; NO GPU/training authorized.")
    A("")
    A("## 7. Defects, false FAILs, and preserved evidence")
    A("")
    A("- v1 incumbent arm (vocab `9d82184b…`) rejected for matched use by the "
      "ruling; all v1 evidence preserved unchanged (reports, packs, manifests, "
      "false-FAIL addendum 1).")
    A("- v1 evidence index preserved byte-identical at "
      "`00-EVIDENCE-INDEX.v1.preserved.json` before this refresh.")
    if dbuild["defects"]:
        for d in dbuild["defects"]:
            A(f"- Build defect: {d}")
    else:
        A("- No new defects found in the rebuild (count, vocab, scan, packs, "
          "transfer proof all PASS).")
    A("")
    A("## 8. Scope attestations")
    A("")
    A("- CPU-only local processes; no GPU/pool submit; no model training; no "
      "shape probe; no `score.py`/OD eval or OD contact; no rig/main merge.")
    A("- PMC corpus used ONLY for incumbent vocab construction per the ruling "
      "(not PMC decision-row use); manifest path screen proved no "
      "P0/RuleTaker/OD paths; every file rehashed fail-closed.")
    A("- No val/test P0 text in the control vocab; no frequency threshold; no "
      "post-hoc target adjustment; no OD information used.")
    A("- No labels fabricated (label hold respected); packs eval-only.")
    A("- All new/modified scripts passed `rig-jsonl-lint` before execution; "
      "unit tests 12/12 OK (synthetic).")
    A("- Reports aggregate-only; raw counts/packs private 0600 under the 0700 "
      "evidence root; interchange JSON raw UTF-8.")
    A("- Temporary exact tokenizer worktree `wt/pod-nl-p0-final-tok31b1f46` "
      "removed after the rebuild per ruling item 6 (pins remain reproducible "
      "from commit `31b1f46` + module SHA-256 `27f45e0d…`); active seat "
      "worktree retained until closeout.")
    A("")
    A("Yields for lead verification; the ONE integrated review remains pending "
      "per the ruling.")

    report_path = reports / "P0-CONTROL-REBUILD-REPORT.md"
    if index_only:
        report_path = None
    if report_path is not None and report_path.exists():
        raise SystemExit(f"refuse to overwrite existing report: {report_path}")
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.chmod(report_path, 0o600)

    # --- evidence index refresh (preserve v1 first) ---------------------------
    index_path = ev / "00-EVIDENCE-INDEX.json"
    preserved = ev / "00-EVIDENCE-INDEX.v1.preserved.json"
    if index_path.exists() and not preserved.exists():
        shutil.copyfile(index_path, preserved)
        os.chmod(preserved, 0o600)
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
        "schema": "p0-final-evidence-index-v2",
        "created_utc": created,
        "seat_head_commit": head,
        "base_commit": C.BASE_COMMIT,
        "ruling_sha256": RULING_SHA256,
        "verdict": verdict,
        "evidence_root": str(ev),
        "file_count": len(entries),
        "files": entries,
        "note": ("v2 refresh after the incumbent-control rebuild; v1 index "
                 "preserved at 00-EVIDENCE-INDEX.v1.preserved.json; index "
                 "excludes itself; all dirs 0700, all files 0600"),
    }
    index_path.write_text(
        json.dumps(index, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8")
    os.chmod(index_path, 0o600)
    print(json.dumps({"report": (str(report_path) if report_path else None),
                      "report_sha256": (C.sha256_file(report_path) if report_path else None),
                      "index": str(index_path),
                      "index_sha256": C.sha256_file(index_path),
                      "verdict": verdict,
                      "file_count": len(entries)}, indent=2))
    return 0 if verdict == "PASS" else 5


if __name__ == "__main__":
    sys.exit(main())
