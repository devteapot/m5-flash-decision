#!/usr/bin/env python3
"""WS-B2 build-r3: mechanical re-pin of the existing fourth-path scan results
to the r3 assignment (lead ruling WSB2-R3-RULING.md items 2-3). NO scan
re-run, NO qualitative review.

Recomputes under r3: moved docs vs r2; disposition of the existing flagged /
generation-miss / recall-gap lists; EVERY sealed-table pair touching the
moved documents (ruling item 3) with cross-split status vs r2 and r3; newly
cross-split pairs vs r2 with pod content classes (existing review
classification + the 73-pair r3 augmentation list). Hard stop on any
cross-split non-edge pair classed substantive/mixed, or any augmented pair
still cross-split.

Usage:
  python3 tools/nl1_build_scanrepin_r3.py <r3-assign.jsonl> <r3-assign-sha> <r3-edges.jsonl> <r3-edges-sha>

Outputs (O_EXCL, 0600): build-r3/scan/repin-report.json,
build-r3/scan/repin-disposition.jsonl
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nl1_stage2_containment_common as C  # noqa: E402

EVID = "/home/carlid/dev/m5-rig/private/pod-nl1-residual-evidence"
B1, B2, B3 = f"{EVID}/build-r1", f"{EVID}/build-r2", f"{EVID}/build-r3"
NPZ = "/home/carlid/dev/m5-rig/private/pod-nl1-containment-evidence/03-verified.r1.npz"
MANIFEST = "/home/carlid/dev/m5-rig/private/pod-nl-data-pmc-v1/pmc-source-manifest.jsonl"
RULING_R3 = ("/home/carlid/dev/m5-rig/private/lead-nl1-data-review-v1"
             "/WSB2-R3-RULING.md")
RULING_R3_SHA = "24ff1d079e2a5ddeac8ad403965b9f0593ed66d8fbec6054ca836c40f14a3cd7"
AUG_R3 = f"{B3}/augmentation-r3.jsonl"
AUG_R3_SHA = "1f8bdafc3ba7981dd3146d3ac011081157e45dd1dbe9d52a8056dd48e16631ec"

PINS = [
    (MANIFEST, "42bdc05924413a81e661c6d1efc4f50852de39155e55b5430a0d59e33ff60b70"),
    (NPZ, "384567e3ad0c89f0663d8c6ff16c492edabd4a5f5b72af09baed9209839f9ed9"),
    (f"{B1}/groups/split-assignment.jsonl", "0114933e1ccf92c3a536d781210961dbf30d70e95355b3f2d4bbb769686290c4"),
    (f"{B2}/groups/split-assignment.jsonl", "195ea4423c6d14d4a9e40b660cfa3d85ceaf560f4bf7acc2a55dd27aea6c5648"),
    (f"{B1}/scan/fourthpath-flagged.jsonl", "33ef3b947ad91e9d1aa5583bf742f85f99e2803c27b4b0a3ad35c756a44d454b"),
    (f"{B1}/scan/fourthpath-report.json", "3a096dface338a448b0c021f4cac57da8da03596c38a4ac978d95cb6f6ede311"),
    (f"{B1}/review/review-classification.jsonl", "3b9bc14be17a28e58586e4de67df2091dfe20a38e0b50e884f8439b7986bda57"),
    (AUG_R3, AUG_R3_SHA),
    (RULING_R3, RULING_R3_SHA),
]

RANK = {"substantive": 3, "mixed": 2, "boilerplate": 1}
# lead classifications recorded from WSB2-R3-RULING.md (reviewer must reproduce)
LEAD_CLASS = {(17764, 19590): "boilerplate", (17764, 20669): "boilerplate"}


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def write_0600(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(data)


def main():
    if len(sys.argv) != 5:
        print("usage: scanrepin_r3 <assign> <assign-sha> <edges> <edges-sha>")
        return 2
    assign_path, assign_sha, edges_path, edges_sha = sys.argv[1:5]
    for path, want in PINS + [(assign_path, assign_sha), (edges_path, edges_sha)]:
        got = C.sha256_file(path)
        if got != want:
            print(f"FATAL pin mismatch {path}: {got} != {want}")
            return 2
    os.makedirs(f"{B3}/scan", exist_ok=True)
    os.chmod(f"{B3}/scan", 0o700)

    a2 = {r["ordinal"]: r for r in load_jsonl(f"{B2}/groups/split-assignment.jsonl")}
    a3 = {r["ordinal"]: r for r in load_jsonl(assign_path)}
    edges3 = set()
    for r in load_jsonl(edges_path):
        edges3.add((min(r["a"], r["b"]), max(r["a"], r["b"])))
    scan_rep = json.loads(open(f"{B1}/scan/fourthpath-report.json").read())
    flagged = load_jsonl(f"{B1}/scan/fourthpath-flagged.jsonl")

    cls = {}
    for r in load_jsonl(f"{B1}/review/review-classification.jsonl"):
        k = (min(r["a"], r["b"]), max(r["a"], r["b"]))
        c = r.get("class")
        if c in RANK and (k not in cls or RANK[c] > RANK[cls[k]]):
            cls[k] = c
    aug = {}
    for r in load_jsonl(AUG_R3):
        k = (min(r["a"], r["b"]), max(r["a"], r["b"]))
        c = r.get("class")
        if c in RANK and (k not in cls or RANK.get(c, 0) >= RANK.get(cls.get(k), 0)):
            cls[k] = c
        aug[k] = r

    def split3(o):
        return a3[o]["split"]

    def split2(o):
        return a2[o]["split"]

    def klass(k):
        return cls.get(k, "unreviewed")

    def disposition(a, b, source):
        k = (min(a, b), max(a, b))
        is_edge = k in edges3
        cross = (split3(a) != split3(b)) if (a in a3 and b in a3) else None
        c = klass(k)
        if is_edge:
            disp = "edge_r3_intra" if not cross else "edge_r3_CROSS_SPLIT_VIOLATION"
        else:
            disp = "cross_split_nonedge" if cross else "intra_split_nonedge"
        stop = (disp == "cross_split_nonedge" and c in ("substantive", "mixed"))
        return {"a": a, "b": b, "source": source, "in_r3_edges": is_edge,
                "cross_split_r2": (split2(a) != split2(b)) if (a in a2 and b in a2) else None,
                "cross_split_r3": cross, "class": c,
                "lead_class": LEAD_CLASS.get(k),
                "augmented": k in aug, "disposition": disp, "hard_stop": stop}

    records = []
    for r in flagged:
        records.append(disposition(r["a"], r["b"], "flagged"))
    for r in scan_rep["generation_miss_pairs"]:
        records.append(disposition(r["a"], r["b"], "generation_miss"))
    for row in scan_rep["sealed_table"]["cross_split_flagged_miss_examples"]:
        records.append(disposition(int(row[0]), int(row[1]), "recall_gap"))

    # moved docs r2 -> r3 and EVERY sealed-table pair touching them (ruling item 3)
    moved = [o for o in range(len(a2)) if a2[o]["split"] != a3[o]["split"]]
    t2v = sum(1 for o in moved if a2[o]["split"] == "train")
    v2t = len(moved) - t2v
    z = np.load(NPZ)
    ZA, ZB = z["a"], z["b"]
    ZJ, ZSPAN, ZCA, ZCB = z["j"], z["span"], z["cov_ab"], z["cov_ba"]
    moved_arr = np.array(sorted(moved), dtype=ZA.dtype)
    mask = np.isin(ZA, moved_arr) | np.isin(ZB, moved_arr)
    idx = np.nonzero(mask)[0]
    moved_pair_records = []
    newly_cross = []
    for i in idx:
        x, y = int(ZA[i]), int(ZB[i])
        if x not in a2 or y not in a2:
            continue
        k = (min(x, y), max(x, y))
        cross2 = a2[x]["split"] != a2[y]["split"]
        cross3 = a3[x]["split"] != a3[y]["split"]
        is_edge = k in edges3
        c = klass(k)
        rec = {"a": x, "b": y, "source": "moved_doc_pair",
               "moved_doc": x if x in moved else y,
               "cross_split_r2": cross2, "cross_split_r3": cross3,
               "in_r3_edges": is_edge, "class": c,
               "lead_class": LEAD_CLASS.get(k), "augmented": k in aug,
               "j": float(ZJ[i]), "span": int(ZSPAN[i]),
               "maxcov": float(max(ZCA[i], ZCB[i]))}
        if cross3 and not cross2 and not is_edge:
            rec["newly_cross_split_under_r3"] = True
            newly_cross.append(rec)
            rec["hard_stop"] = c in ("substantive", "mixed")
        moved_pair_records.append(rec)
    records.extend(moved_pair_records)

    # every previously confirmed substantive/mixed pair must remain intra-split
    confirmed = [k for k, c in cls.items() if c in ("substantive", "mixed")]
    confirmed_still_cross = [
        {"a": k[0], "b": k[1], "class": cls[k]}
        for k in confirmed
        if k[0] in a3 and k[1] in a3 and split3(k[0]) != split3(k[1])]

    stops = [r for r in records if r.get("hard_stop")]
    flagged_recs = [r for r in records if r["source"] == "flagged"]
    report = {
        "schema": "nl1-build-scanrepin-v1",
        "build": "build-r3",
        "ruling": "WSB2-R3-RULING.md items 2-3 (mechanical re-pin; no scan re-run)",
        "pins": {p: C.sha256_file(p) for p, _ in PINS},
        "r3_assignment": {"path": assign_path, "sha256": assign_sha},
        "r3_edges": {"path": edges_path, "sha256": edges_sha},
        "producer_sha256": C.sha256_file(os.path.abspath(__file__)),
        "generated_utc": C.now_utc(),
        "moved_docs_r2_to_r3": {"total": len(moved), "train_to_val": t2v,
                                 "val_to_train": v2t,
                                 "docs": [{"ordinal": o, "from": a2[o]["split"],
                                           "to": a3[o]["split"]} for o in moved]},
        "flagged_list_size": len(flagged),
        "flagged_under_r3": {
            "edge_r3": sum(1 for r in flagged_recs if r["in_r3_edges"]),
            "cross_split_nonedge": sum(1 for r in flagged_recs
                                       if r["disposition"] == "cross_split_nonedge"),
            "cross_split_nonedge_by_class": {
                c: sum(1 for r in flagged_recs
                       if r["disposition"] == "cross_split_nonedge" and r["class"] == c)
                for c in ("substantive", "mixed", "boilerplate", "unreviewed")},
            "intra_split_nonedge": sum(1 for r in flagged_recs
                                       if r["disposition"] == "intra_split_nonedge"),
        },
        "moved_doc_pairs": {
            "sealed_table_pairs_touching_moved_docs": len(moved_pair_records),
            "newly_cross_split_under_r3": len(newly_cross),
            "newly_cross_split_by_class": {
                c: sum(1 for r in newly_cross if r["class"] == c)
                for c in ("substantive", "mixed", "boilerplate", "unreviewed")},
            "newly_cross_split_pairs": [
                {k: r[k] for k in ("a", "b", "moved_doc", "class", "lead_class",
                                   "j", "span", "maxcov")} for r in newly_cross],
        },
        "confirmed_substantive_mixed_pairs_total": len(confirmed),
        "confirmed_pairs_still_cross_split_under_r3": confirmed_still_cross,
        "skipped_lookups_disposition": {
            "fp3_skipped_lookups": scan_rep["channels"]["FP3"]["skipped_lookups"],
            "action": "not re-run (ruling); limitation carried",
        },
        "hard_stop_pairs": stops,
        "hard_stop_count": len(stops) + len(confirmed_still_cross),
        "limitation": "unsampled populations and skipped scan buckets are not "
                      "proven content-clean; packs are NOT labeled accepted or clean",
    }
    ok = (not stops) and (not confirmed_still_cross)
    report["verdict"] = ("PASS__REPIN_R3__NO_CONFIRMED_SUBSTANTIVE_CROSS_SPLIT"
                         if ok else "STOP__CONFIRMED_SUBSTANTIVE_CROSS_SPLIT")
    write_0600(f"{B3}/scan/repin-disposition.jsonl",
               "".join(json.dumps(r, sort_keys=True) + "\n" for r in records))
    write_0600(f"{B3}/scan/repin-report.json",
               json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps({
        "verdict": report["verdict"],
        "moved": len(moved), "t2v": t2v, "v2t": v2t,
        "moved_docs": [d["ordinal"] for d in report["moved_docs_r2_to_r3"]["docs"]],
        "flagged_under_r3": report["flagged_under_r3"],
        "moved_doc_pairs": len(moved_pair_records),
        "newly_cross_split_under_r3": len(newly_cross),
        "newly_cross_pairs": [[r["a"], r["b"], r["class"], r["lead_class"]]
                              for r in newly_cross],
        "confirmed_pairs_still_cross": len(confirmed_still_cross),
        "hard_stop_count": report["hard_stop_count"],
        "report_sha256": C.sha256_file(f"{B3}/scan/repin-report.json"),
        "disposition_sha256": C.sha256_file(f"{B3}/scan/repin-disposition.jsonl"),
    }, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
