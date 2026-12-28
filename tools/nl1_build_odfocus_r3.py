#!/usr/bin/env python3
"""WS-B2 build-r3: focused OD screens on changed inputs (lead ruling
WSB2-R3-RULING.md item 2: same mechanical checks as r2). r3 variant of
tools/nl1_build_odfocus_r2.py (r2 tool untouched so its sealed evidence chain
keeps its producer pin).

The unchanged 20-minute full-corpus source OD screen is NOT rerun; reuse by
exact manifest/source/tool/scope SHA identity. Changed input = split routing
(r3 assignment vs the reference-only rejected baseline); moved docs get a
verbatim sub-manifest screened by the CANONICAL screen tool.

Usage:
  python3 tools/nl1_build_odfocus_r3.py prep <r3-assign.jsonl> <r3-assign-sha>
  python3 tools/nl1_build_odfocus_r3.py post <r3-assign.jsonl> <r3-assign-sha>
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nl1_stage2_containment_common as C  # noqa: E402

EVID = "/home/carlid/dev/m5-rig/private/pod-nl1-residual-evidence"
B3 = f"{EVID}/build-r3"
ODF = f"{B3}/odfocus"
MANIFEST = "/home/carlid/dev/m5-rig/private/pod-nl-data-pmc-v1/pmc-source-manifest.jsonl"
MANIFEST_SHA = "42bdc05924413a81e661c6d1efc4f50852de39155e55b5430a0d59e33ff60b70"
REF_ASSIGN = ("/home/carlid/dev/m5-rig/private/pod-nl1-data-resplit-evidence"
              "/groups/split-assignment.jsonl")
REF_ASSIGN_SHA = "8a6ba81f5386a75f13fc6b2a68d601b6a0913208095fd54075d3d2217b3eddc3"
OLD_SCREEN = ("/home/carlid/dev/m5-rig/private/pod-nl1-data-resplit-evidence"
              "/screen-rerun/report.json")
OLD_SCREEN_SHA = "dc1915e04453bae12ea229021dac4eb691fee2b2a8b1b918493faea09435d31d"
QUARANTINE_LIST = ("/home/carlid/dev/m5-external-data/scout-cycle02-20261223"
                   "/pmc-cc0-5g-survivor-reaudit-20261223/manifest/"
                   "quarantine-exclusion-sha256.txt")
QUARANTINE_LIST_SHA = "8bcf057d335f31bbc9aaa1d8806202134d0f26fc0cf2e1ee8abf7223bc8acd6e"
OD_REFERENCE = ("/home/carlid/dev/m5-flash-decision/evals/phase0/.cache/"
                "ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe/opendecisions.jsonl")
OD_REFERENCE_SHA = "78614972006c5e5efbbfc121ce31e15cf576ef6c0cdf24a229b33d34d2bfcda6"
SOURCE_REVERIFY = f"{EVID}/build-r1/source-reverify-report.json"
SOURCE_REVERIFY_SHA = "91130917273bec33021b8584b11cd9957996282d1309a3d41468fcc82c4dae2f"
SCREEN_TOOL = ("/home/carlid/dev/m5-rig/private/pod-nl1-stage1-evidence"
               "/screen-tool/tools/nl1-stage0/screen_inputs.py")
SCREEN_TOOL_SHA = "afdf8e692cea06fceab28c0eb893ebe0c287c36d7bb80d1d86722760d49323a4"
RULING_R3 = ("/home/carlid/dev/m5-rig/private/lead-nl1-data-review-v1"
             "/WSB2-R3-RULING.md")
RULING_R3_SHA = "24ff1d079e2a5ddeac8ad403965b9f0593ed66d8fbec6054ca836c40f14a3cd7"
AUG_R3 = f"{B3}/augmentation-r3.jsonl"
AUG_R3_SHA = "1f8bdafc3ba7981dd3146d3ac011081157e45dd1dbe9d52a8056dd48e16631ec"
PACKS = f"{B3}/packs"

PINS = [(MANIFEST, MANIFEST_SHA), (REF_ASSIGN, REF_ASSIGN_SHA),
        (OLD_SCREEN, OLD_SCREEN_SHA), (QUARANTINE_LIST, QUARANTINE_LIST_SHA),
        (OD_REFERENCE, OD_REFERENCE_SHA), (SOURCE_REVERIFY, SOURCE_REVERIFY_SHA),
        (SCREEN_TOOL, SCREEN_TOOL_SHA), (RULING_R3, RULING_R3_SHA),
        (AUG_R3, AUG_R3_SHA)]


def write_0600(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(data)


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main():
    if len(sys.argv) != 4 or sys.argv[1] not in ("prep", "post"):
        print("usage: odfocus_r3 prep|post <r3-assign.jsonl> <r3-assign-sha>")
        return 2
    phase, assign_path, assign_sha = sys.argv[1], sys.argv[2], sys.argv[3]
    for path, want in PINS + [(assign_path, assign_sha)]:
        got = C.sha256_file(path)
        if got != want:
            print(f"FATAL pin mismatch {path}: {got} != {want}")
            return 2
    records = load_jsonl(MANIFEST)
    n = len(records)
    src_set = {r["sha256"] for r in records}
    src_sha = [r["sha256"] for r in records]
    assign = load_jsonl(assign_path)
    ref = load_jsonl(REF_ASSIGN)
    quarantine = {l.strip() for l in open(QUARANTINE_LIST, encoding="utf-8") if l.strip()}
    os.makedirs(ODF, exist_ok=True)
    os.chmod(ODF, 0o700)

    if phase == "prep":
        moved = []
        t2v = v2t = 0
        for i in range(n):
            if assign[i]["split"] != ref[i]["split"]:
                moved.append(i)
                if ref[i]["split"] == "train" and assign[i]["split"] == "val":
                    t2v += 1
                else:
                    v2t += 1
        assign_src = [a["src_sha256"] for a in assign]
        src_set_ok = (len(assign) == n and set(assign_src) == src_set
                      and all(assign[i]["src_sha256"] == src_sha[i] for i in range(n)))
        quar_hits = sorted(set(assign_src) & quarantine)
        sub_path = f"{ODF}/moved-docs-sub-manifest.jsonl"
        write_0600(sub_path, "\n".join(
            json.dumps(records[i], sort_keys=True) for i in moved) + "\n")
        sub_sha = C.sha256_file(sub_path)
        old = json.loads(open(OLD_SCREEN).read())
        report = {
            "schema": "nl1-build-odfocus-prep-v1",
            "phase": "prep",
            "build": "build-r3 (73-pair augmentation per WSB2-R3-RULING.md)",
            "reuse_basis": {
                "old_full_screen_report": OLD_SCREEN,
                "old_full_screen_sha256": OLD_SCREEN_SHA,
                "old_screen_verdict": old.get("verdict"),
                "old_screen_units_scanned": old.get("units_scanned"),
                "old_screen_total_flagged": old.get("total_flagged_units"),
                "manifest_sha256_identical": True,
                "sources_reverified_byte_exact": SOURCE_REVERIFY,
                "sources_reverify_sha256": SOURCE_REVERIFY_SHA,
                "tool_pins_identical": True,
                "scope": "all 77,812 manifest sources; unit set byte-identical",
                "note": "unchanged 20-minute source OD screen NOT rerun; reused "
                        "by exact manifest/source/tool/scope SHA identity",
            },
            "od_reference": {"path": OD_REFERENCE, "sha256": OD_REFERENCE_SHA,
                             "role": "eval_only_denial_reference_screen_tool_only"},
            "changed_input": {
                "what_changed": "split routing (r3 whole-group assignment)",
                "reference_baseline": {"path": REF_ASSIGN,
                                       "sha256": REF_ASSIGN_SHA,
                                       "role": "reference_only_never_build_input"},
                "moved_docs": len(moved),
                "train_to_val": t2v,
                "val_to_train": v2t,
            },
            "assignment_denial_checks": {
                "src_set_equals_manifest": bool(src_set_ok),
                "quarantine_list_hits": quar_hits,
                "quarantine_list_size": len(quarantine),
            },
            "canonical_screen_argv": [
                "python3", SCREEN_TOOL, "--pkg", "pmc",
                "--manifest", sub_path, "--manifest-sha256", sub_sha,
                "--out", f"{ODF}/moved-screen-report.json"],
            "sub_manifest": {"path": sub_path, "sha256": sub_sha,
                             "records": len(moved)},
            "pins": {p: C.sha256_file(p) for p, _ in PINS},
            "r3_assignment": {"path": assign_path, "sha256": assign_sha},
            "producer_sha256": C.sha256_file(os.path.abspath(__file__)),
            "generated_utc": C.now_utc(),
        }
        ok = src_set_ok and not quar_hits and len(moved) > 0
        report["verdict"] = "PASS__PREP" if ok else "ISSUES__PREP"
        write_0600(f"{ODF}/odfocus-prep-report.json",
                   json.dumps(report, indent=1, sort_keys=True) + "\n")
        print(json.dumps({"verdict": report["verdict"], "moved": len(moved),
                          "train_to_val": t2v, "val_to_train": v2t,
                          "sub_manifest_sha256": sub_sha,
                          "src_set_ok": bool(src_set_ok),
                          "quarantine_hits": len(quar_hits),
                          "report_sha256": C.sha256_file(
                              f"{ODF}/odfocus-prep-report.json")}, indent=1))
        return 0 if ok else 1

    # ---- post phase: pack row-link denial checks ------------------------------
    post = {"schema": "nl1-build-odfocus-post-v1", "phase": "post",
            "build": "build-r3",
            "pins": {p: C.sha256_file(p) for p, _ in PINS},
            "r3_assignment": {"path": assign_path, "sha256": assign_sha},
            "producer_sha256": C.sha256_file(os.path.abspath(__file__)),
            "packs": {}}
    all_ok = True
    assign_by_ord = {a["ordinal"]: a for a in assign}
    for arm in ("nl1", "incumbent"):
        for build in ("build-a", "build-b"):
            d = f"{PACKS}/{arm}/{build}"
            entry = {"dir": d}
            if not os.path.isdir(d):
                entry["error"] = "missing pack dir"
                all_ok = False
                post["packs"][f"{arm}/{build}"] = entry
                continue
            bad_src = bad_quar = bad_group = bad_split = rows = 0
            examples = []
            for split in ("train", "val"):
                p = f"{d}/row-links-{split}.jsonl"
                if not os.path.exists(p):
                    entry[f"missing_row_links_{split}"] = True
                    all_ok = False
                    continue
                for line in open(p, encoding="utf-8"):
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    rows += 1
                    a = assign_by_ord.get(r["src"])
                    if r["src_sha256"] not in src_set:
                        bad_src += 1
                    if r["src_sha256"] in quarantine:
                        bad_quar += 1
                        if len(examples) < 10:
                            examples.append({"src": r["src"], "split": split})
                    if a is None or a["group"] != r["group"]:
                        bad_group += 1
                    if a is None or a["split"] != split:
                        bad_split += 1
            entry.update({"rows": rows, "bad_src": bad_src,
                          "quarantine_hits": bad_quar, "bad_group": bad_group,
                          "bad_split": bad_split, "examples": examples})
            ok = rows > 0 and not (bad_src or bad_quar or bad_group or bad_split)
            entry["pass"] = bool(ok)
            all_ok = all_ok and ok
            post["packs"][f"{arm}/{build}"] = entry
    post["verdict"] = "PASS__POST" if all_ok else "ISSUES__POST"
    post["generated_utc"] = C.now_utc()
    write_0600(f"{ODF}/odfocus-post-report.json",
               json.dumps(post, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"verdict": post["verdict"],
                      "report_sha256": C.sha256_file(
                          f"{ODF}/odfocus-post-report.json")}, indent=1))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
