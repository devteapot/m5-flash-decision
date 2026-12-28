#!/usr/bin/env python3
"""WS-B2 build: focused OD screens on changed inputs (ruling item 4).

Reuse basis (disclosed, exact-SHA): the canonical full-corpus OD screen
(private/pod-nl1-data-resplit-evidence/screen-rerun/report.json, verdict
PASS__OD_DISJOINT_SCREEN_ONLY_NO_USE_AUTHORIZED, 77,812/77,812 units,
0 flagged) screened exactly the pinned source manifest
(42bdc059…) over the same input root with the same tool pins. This build's
unit set is byte-identical (same manifest SHA; every source file
re-verified byte-exact by build-r1/source-reverify-report.json), so the
unchanged 20-minute source OD screen is NOT rerun; that evidence is reused
by exact manifest/source/tool/scope SHA identity.

Changed inputs get focused screens instead:
  prep phase (before pack builds):
    - derive the moved-document set (split routing changed vs the
      reference-only rejected baseline assignment 8a6ba81f…; the baseline
      is read ONLY to identify changed routing, never used as input to
      any build) and emit a verbatim sub-manifest of those records for
      the CANONICAL screen tool (same tool pins as the full screen);
    - denial checks on the NEW assignment: src set == manifest src set
      exactly; no src_sha256 in the quarantine exclusion list.
  post phase (after pack builds):
    - denial checks on all four pack dirs' row-links: every row src_sha256
      in the manifest set and not in the quarantine exclusion list;
      group/split consistent with the pinned assignment; row counts.

OD reference (opendecisions.jsonl) remains eval-only: this tool never
opens it; only the canonical screen tool reads it as a denial reference.

Usage:
  python3 tools/nl1_build_odfocus.py prep
  python3 tools/nl1_build_odfocus.py post
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nl1_stage2_containment_common as C  # noqa: E402

EVID = "/home/carlid/dev/m5-rig/private/pod-nl1-residual-evidence"
BUILD = f"{EVID}/build-r1"
ODF = f"{BUILD}/odfocus"
MANIFEST = "/home/carlid/dev/m5-rig/private/pod-nl-data-pmc-v1/pmc-source-manifest.jsonl"
MANIFEST_SHA = "42bdc05924413a81e661c6d1efc4f50852de39155e55b5430a0d59e33ff60b70"
ASSIGN = f"{BUILD}/groups/split-assignment.jsonl"
ASSIGN_SHA = "0114933e1ccf92c3a536d781210961dbf30d70e95355b3f2d4bbb769686290c4"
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
SOURCE_REVERIFY = f"{BUILD}/source-reverify-report.json"
SOURCE_REVERIFY_SHA = "91130917273bec33021b8584b11cd9957996282d1309a3d41468fcc82c4dae2f"
SCREEN_TOOL = ("/home/carlid/dev/m5-rig/private/pod-nl1-stage1-evidence"
               "/screen-tool/tools/nl1-stage0/screen_inputs.py")
SCREEN_TOOL_SHA = "afdf8e692cea06fceab28c0eb893ebe0c287c36d7bb80d1d86722760d49323a4"
PACKS = f"{BUILD}/packs"


def write_0600(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(data)


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main():
    phase = sys.argv[1] if len(sys.argv) > 1 else ""
    if phase not in ("prep", "post"):
        print("usage: nl1_build_odfocus.py prep|post")
        return 2
    os.umask(0o077)
    pins = [(MANIFEST, MANIFEST_SHA), (ASSIGN, ASSIGN_SHA),
            (REF_ASSIGN, REF_ASSIGN_SHA), (OLD_SCREEN, OLD_SCREEN_SHA),
            (QUARANTINE_LIST, QUARANTINE_LIST_SHA), (OD_REFERENCE, OD_REFERENCE_SHA),
            (SOURCE_REVERIFY, SOURCE_REVERIFY_SHA), (SCREEN_TOOL, SCREEN_TOOL_SHA)]
    for path, want in pins:
        got = C.sha256_file(path)
        if got != want:
            print(f"FATAL pin mismatch {path}: {got} want {want}")
            return 2

    records = load_jsonl(MANIFEST)
    n = len(records)
    src_sha = [r["sha256"] for r in records]
    src_set = set(src_sha)
    assign = load_jsonl(ASSIGN)
    ref = load_jsonl(REF_ASSIGN)
    quarantine = set()
    for line in open(QUARANTINE_LIST, encoding="utf-8"):
        line = line.strip()
        if line:
            quarantine.add(line.split()[0])

    os.makedirs(ODF, exist_ok=True)
    os.chmod(ODF, 0o700)

    if phase == "prep":
        # moved docs: split routing changed vs reference-only baseline
        moved = []
        t2v = v2t = 0
        for i in range(n):
            if assign[i]["split"] != ref[i]["split"]:
                moved.append(i)
                if ref[i]["split"] == "train" and assign[i]["split"] == "val":
                    t2v += 1
                else:
                    v2t += 1
        # denial checks on the NEW assignment
        assign_src = [a["src_sha256"] for a in assign]
        src_set_ok = (len(assign) == n and set(assign_src) == src_set
                      and all(assign[i]["src_sha256"] == src_sha[i] for i in range(n)))
        quar_hits = sorted(set(assign_src) & quarantine)
        # verbatim sub-manifest of moved records for the canonical screen
        sub_path = f"{ODF}/moved-docs-sub-manifest.jsonl"
        write_0600(sub_path, "\n".join(
            json.dumps(records[i], sort_keys=True) for i in moved) + "\n")
        sub_sha = C.sha256_file(sub_path)
        report = {
            "schema": "nl1-build-odfocus-prep-v1",
            "phase": "prep",
            "reuse_basis": {
                "old_full_screen_report": OLD_SCREEN,
                "old_full_screen_sha256": OLD_SCREEN_SHA,
                "old_screen_verdict": json.loads(open(OLD_SCREEN).read()).get("verdict"),
                "old_screen_units_scanned":
                    json.loads(open(OLD_SCREEN).read()).get("units_scanned"),
                "old_screen_total_flagged":
                    json.loads(open(OLD_SCREEN).read()).get("total_flagged_units"),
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
                "what_changed": "split routing (new whole-group assignment)",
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
            "pins": {p: C.sha256_file(p) for p, _ in pins},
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
            "pins": {p: C.sha256_file(p) for p, _ in pins},
            "producer_sha256": C.sha256_file(os.path.abspath(__file__)),
            "packs": {}}
    all_ok = True
    for arm in ("nl1", "incumbent"):
        for build in ("build-a", "build-b"):
            d = f"{PACKS}/{arm}/{build}"
            entry = {"dir": d}
            if not os.path.isdir(d):
                entry["error"] = "MISSING_PACK_DIR"
                all_ok = False
                post["packs"][f"{arm}/{build}"] = entry
                continue
            rows = 0
            bad_src = 0
            bad_quar = 0
            bad_chain = 0
            bad_group = 0
            per_split = {"train": 0, "val": 0}
            for split in ("train", "val"):
                rl = f"{d}/row-links-{split}.jsonl"
                if not os.path.isfile(rl):
                    entry["error"] = f"MISSING row-links-{split}.jsonl"
                    all_ok = False
                    continue
                for line in open(rl, encoding="utf-8"):
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    rows += 1
                    per_split[split] += 1
                    o = r["src"]
                    if r["src_sha256"] != src_sha[o]:
                        bad_chain += 1
                    if r["src_sha256"] not in src_set:
                        bad_src += 1
                    if r["src_sha256"] in quarantine:
                        bad_quar += 1
                    if (r.get("group") != assign[o]["group"]
                            or split != assign[o]["split"]):
                        bad_group += 1
            entry.update({"rows": rows, "per_split": per_split,
                          "bad_src_chain": bad_chain, "bad_src_not_in_manifest": bad_src,
                          "bad_quarantine_hits": bad_quar,
                          "bad_group_split_consistency": bad_group})
            if bad_src or bad_quar or bad_chain or bad_group:
                all_ok = False
            rp = f"{d}/report.json"
            if os.path.isfile(rp):
                entry["pack_report_sha256"] = C.sha256_file(rp)
            post["packs"][f"{arm}/{build}"] = entry
    post["verdict"] = "PASS__POST" if all_ok else "ISSUES__POST"
    post["generated_utc"] = C.now_utc()
    write_0600(f"{ODF}/odfocus-post-report.json",
               json.dumps(post, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"verdict": post["verdict"],
                      "packs": {k: {kk: vv for kk, vv in v.items()
                                    if kk != "dir"}
                                for k, v in post["packs"].items()},
                      "report_sha256": C.sha256_file(
                          f"{ODF}/odfocus-post-report.json")}, indent=1, default=str))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
