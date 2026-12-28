#!/usr/bin/env python3
"""WS-B2 build: mechanical exact (row_sha256,len) cross-split disjointness
checks on pack build dirs (ruling item 4 / lead scope reset: mechanical
triage + exact row/OD checks only).

For each build dir:
  - verify row-links-{train,val}.jsonl SHA256 equals report.json pins;
  - extract the exact key (row_sha256, len) per row; assert the train and
    val key sets are DISJOINT (exact cross-split row disjointness);
  - denial checks: every row src_sha256 in the pinned manifest set and not
    in the quarantine exclusion list; row group/split consistent with the
    pinned whole-group assignment;
  - determinism: pairwise row-links SHA equality across the given dirs
    (build-a vs build-b of the same arm+assignment must be identical).

Usage:
  python3 tools/nl1_build_rowcheck.py <out-report.json> \
      <assignment.jsonl> <assignment-sha256> <build-dir> [<build-dir> ...]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nl1_stage2_containment_common as C  # noqa: E402

MANIFEST = "/home/carlid/dev/m5-rig/private/pod-nl-data-pmc-v1/pmc-source-manifest.jsonl"
MANIFEST_SHA = "42bdc05924413a81e661c6d1efc4f50852de39155e55b5430a0d59e33ff60b70"
QUARANTINE_LIST = ("/home/carlid/dev/m5-external-data/scout-cycle02-20261223"
                   "/pmc-cc0-5g-survivor-reaudit-20261223/manifest/"
                   "quarantine-exclusion-sha256.txt")
QUARANTINE_LIST_SHA = "8bcf057d335f31bbc9aaa1d8806202134d0f26fc0cf2e1ee8abf7223bc8acd6e"


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main():
    if len(sys.argv) < 5:
        print("usage: nl1_build_rowcheck.py <out.json> <assign> <assign-sha> <dir>...")
        return 2
    out_path, assign_path, assign_sha = sys.argv[1], sys.argv[2], sys.argv[3]
    dirs = sys.argv[4:]
    for path, want in ((MANIFEST, MANIFEST_SHA), (QUARANTINE_LIST, QUARANTINE_LIST_SHA),
                       (assign_path, assign_sha)):
        got = C.sha256_file(path)
        if got != want:
            print(f"FATAL pin mismatch {path}: {got} != {want}")
            return 2
    records = load_jsonl(MANIFEST)
    src_set = {r["sha256"] for r in records}
    manifest_sha_by_ord = [r["sha256"] for r in records]
    quarantine = {l.strip() for l in open(QUARANTINE_LIST, encoding="utf-8") if l.strip()}
    assign = {a["ordinal"]: a for a in load_jsonl(assign_path)}

    report = {"schema": "nl1-build-rowcheck-v1",
              "assignment": {"path": assign_path, "sha256": assign_sha},
              "manifest_sha256": MANIFEST_SHA,
              "quarantine_list_sha256": QUARANTINE_LIST_SHA,
              "producer_sha256": C.sha256_file(os.path.abspath(__file__)),
              "generated_utc": C.now_utc(),
              "builds": {}, "determinism": {}}
    all_ok = True
    link_shas = {}
    for d in dirs:
        name = d.rstrip("/").split("/")[-3] + "/" + d.rstrip("/").split("/")[-2] + "/" + d.rstrip("/").split("/")[-1]
        entry = {"dir": d}
        rep_path = os.path.join(d, "report.json")
        if not os.path.exists(rep_path):
            entry["error"] = "missing report.json"
            all_ok = False
            report["builds"][name] = entry
            continue
        rep = json.loads(open(rep_path).read())
        entry["arm"] = rep.get("arm")
        entry["pins"] = rep.get("pins")
        entry["counts"] = rep.get("counts")
        keys = {}
        ok = True
        for split in ("train", "val"):
            p = os.path.join(d, f"row-links-{split}.jsonl")
            if not os.path.exists(p):
                entry[f"missing_row_links_{split}"] = True
                ok = False
                continue
            actual = C.sha256_file(p)
            want = (rep.get("row_links_sha256") or {}).get(split)
            if actual != want:
                entry[f"row_links_sha_mismatch_{split}"] = {"got": actual, "want": want}
                ok = False
            link_shas.setdefault(name, {})[split] = actual
            s = set()
            bad_src = bad_quar = bad_group = bad_split = bad_chain = 0
            examples = []
            n_rows = 0
            for line in open(p, encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                n_rows += 1
                s.add((r["row_sha256"], r["len"]))
                if r["src_sha256"] not in src_set:
                    bad_src += 1
                if r["src_sha256"] in quarantine:
                    bad_quar += 1
                    if len(examples) < 10:
                        examples.append({"src": r["src"], "split": split,
                                         "reason": "quarantine"})
                a = assign.get(r["src"])
                if a is None or a["group"] != r["group"]:
                    bad_group += 1
                if a is None or a["split"] != split:
                    bad_split += 1
                if r["src"] < len(manifest_sha_by_ord) and \
                        r["src_sha256"] != manifest_sha_by_ord[r["src"]]:
                    bad_chain += 1
            keys[split] = s
            entry[f"rows_{split}"] = n_rows
            entry[f"distinct_keys_{split}"] = len(s)
            entry[f"bad_src_{split}"] = bad_src
            entry[f"quarantine_hits_{split}"] = bad_quar
            entry[f"bad_group_{split}"] = bad_group
            entry[f"bad_split_{split}"] = bad_split
            entry[f"bad_src_chain_{split}"] = bad_chain
            if bad_src or bad_quar or bad_group or bad_split or bad_chain:
                ok = False
                entry[f"denial_examples_{split}"] = examples
        if "train" in keys and "val" in keys:
            inter = keys["train"] & keys["val"]
            entry["cross_split_key_intersection"] = len(inter)
            entry["intersection_examples"] = [
                {"row_sha256": k[0], "len": k[1]} for k in sorted(inter)[:20]]
            if inter:
                ok = False
        entry["pass"] = bool(ok)
        all_ok = all_ok and ok
        report["builds"][name] = entry

    # determinism matrix on row-links SHAs
    names = sorted(link_shas)
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            same = all(link_shas[x].get(s) == link_shas[y].get(s)
                       for s in ("train", "val") if s in link_shas[x] and s in link_shas[y])
            report["determinism"][f"{x} vs {y}"] = {
                "row_links_identical": bool(same),
                "x": link_shas[x], "y": link_shas[y]}

    report["all_pass"] = bool(all_ok)
    report["verdict"] = "PASS__MECHANICAL" if all_ok else "ISSUES__MECHANICAL"
    fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"verdict": report["verdict"],
                      "all_pass": report["all_pass"],
                      "report_sha256": C.sha256_file(out_path),
                      "builds": {k: {"pass": v.get("pass"),
                                     "intersection": v.get("cross_split_key_intersection")}
                                 for k, v in report["builds"].items()},
                      "determinism": {k: v["row_links_identical"]
                                      for k, v in report["determinism"].items()}},
                     indent=1))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
