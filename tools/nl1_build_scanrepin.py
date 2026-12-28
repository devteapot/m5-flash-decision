#!/usr/bin/env python3
"""WS-B2 build-r2: mechanical re-pin of the existing fourth-path scan results
to the adopted build-r2 assignment (lead ruling WSB2-R2-PACK-RULING-20261228
item 3). NO scan re-run, NO qualitative review: recompute cross-split status
under build-r2 for the existing flagged / generation-miss / recall-gap lists
and for all sealed-table pairs of the 73 documents moved from build-r1, join
with the existing content classification, and disposition mechanically.

Hard stop (ruling): any newly confirmed substantive or mixed cross-split pair
under build-r2 -> verdict STOP__NEW_SUBSTANTIVE_CROSS_SPLIT.

Usage: python3 tools/nl1_build_scanrepin.py
Outputs (O_EXCL, 0600): build-r2/scan/repin-report.json,
build-r2/scan/repin-disposition.jsonl
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nl1_stage2_containment_common as C  # noqa: E402

EVID = "/home/carlid/dev/m5-rig/private/pod-nl1-residual-evidence"
B1, B2 = f"{EVID}/build-r1", f"{EVID}/build-r2"
NPZ = "/home/carlid/dev/m5-rig/private/pod-nl1-containment-evidence/03-verified.r1.npz"
MANIFEST = "/home/carlid/dev/m5-rig/private/pod-nl-data-pmc-v1/pmc-source-manifest.jsonl"

PINS = [
    (MANIFEST, "42bdc05924413a81e661c6d1efc4f50852de39155e55b5430a0d59e33ff60b70"),
    (NPZ, "384567e3ad0c89f0663d8c6ff16c492edabd4a5f5b72af09baed9209839f9ed9"),
    (f"{B1}/groups/split-assignment.jsonl", "0114933e1ccf92c3a536d781210961dbf30d70e95355b3f2d4bbb769686290c4"),
    (f"{B2}/groups/split-assignment.jsonl", "195ea4423c6d14d4a9e40b660cfa3d85ceaf560f4bf7acc2a55dd27aea6c5648"),
    (f"{B2}/groups/edges.jsonl", "473a35e5be0081cd0cb9afe3aa9069c566ccc50b0e4a70c2a4154eca413c9682"),
    (f"{B1}/scan/fourthpath-flagged.jsonl", "33ef3b947ad91e9d1aa5583bf742f85f99e2803c27b4b0a3ad35c756a44d454b"),
    (f"{B1}/scan/fourthpath-report.json", "3a096dface338a448b0c021f4cac57da8da03596c38a4ac978d95cb6f6ede311"),
    (f"{B1}/review/review-classification.jsonl", "3b9bc14be17a28e58586e4de67df2091dfe20a38e0b50e884f8439b7986bda57"),
    (f"{B1}/review/substantive-pairs-augmentation.jsonl", "6c26bfa1910c43c91ecceff6ea85dad0d37d3ca03230242e07c5c45e39ca329a"),
]

RANK = {"substantive": 3, "mixed": 2, "boilerplate": 1}


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def write_0600(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(data)


def main():
    for path, want in PINS:
        got = C.sha256_file(path)
        if got != want:
            print(f"FATAL pin mismatch {path}: {got} != {want}")
            return 2
    os.makedirs(f"{B2}/scan", exist_ok=True)
    os.chmod(f"{B2}/scan", 0o700)

    a1 = {r["ordinal"]: r for r in load_jsonl(f"{B1}/groups/split-assignment.jsonl")}
    a2 = {r["ordinal"]: r for r in load_jsonl(f"{B2}/groups/split-assignment.jsonl")}
    edges2 = set()
    for r in load_jsonl(f"{B2}/groups/edges.jsonl"):
        edges2.add((min(r["a"], r["b"]), max(r["a"], r["b"])))
    scan_rep = json.loads(open(f"{B1}/scan/fourthpath-report.json").read())
    flagged = load_jsonl(f"{B1}/scan/fourthpath-flagged.jsonl")

    # content classes from the existing review (worst class per distinct pair)
    cls = {}
    for r in load_jsonl(f"{B1}/review/review-classification.jsonl"):
        k = (min(r["a"], r["b"]), max(r["a"], r["b"]))
        c = r.get("class")
        if c in RANK and (k not in cls or RANK[c] > RANK[cls[k]]):
            cls[k] = c
    aug = {(min(r["a"], r["b"]), max(r["a"], r["b"]))
           for r in load_jsonl(f"{B1}/review/substantive-pairs-augmentation.jsonl")}

    def split2(o):
        return a2[o]["split"]

    def disposition(a, b, source):
        k = (min(a, b), max(a, b))
        is_edge = k in edges2
        cross = (split2(a) != split2(b)) if (a in a2 and b in a2) else None
        c = cls.get(k, "unreviewed")
        if is_edge:
            disp = "edge_r2_intra" if not cross else "edge_r2_CROSS_SPLIT_VIOLATION"
        else:
            disp = "cross_split_nonedge" if cross else "intra_split_nonedge"
        stop = (disp == "cross_split_nonedge" and c in ("substantive", "mixed"))
        return {"a": a, "b": b, "source": source, "in_r2_edges": is_edge,
                "cross_split_r2": cross, "class": c, "augmented": k in aug,
                "disposition": disp, "hard_stop": stop}

    records = []
    # 1) existing flagged list (3,782)
    for r in flagged:
        records.append(disposition(r["a"], r["b"], "flagged"))
    # 2) generation misses (21; subset of flagged but dispositioned separately)
    for r in scan_rep["generation_miss_pairs"]:
        records.append(disposition(r["a"], r["b"], "generation_miss"))
    # 3) recall-gap pairs (11)
    for row in scan_rep["sealed_table"]["cross_split_flagged_miss_examples"]:
        records.append(disposition(int(row[0]), int(row[1]), "recall_gap"))

    # 4) moved docs (r1 -> r2) and all their sealed-table pairs
    moved = [o for o in range(len(a1)) if a1[o]["split"] != a2[o]["split"]]
    t2v = sum(1 for o in moved if a1[o]["split"] == "train")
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
        if x not in a1 or y not in a1:
            continue
        cross1 = a1[x]["split"] != a1[y]["split"]
        cross2 = a2[x]["split"] != a2[y]["split"]
        k = (min(x, y), max(x, y))
        is_edge = k in edges2
        c = cls.get(k, "unreviewed")
        rec = {"a": x, "b": y, "source": "moved_doc_pair",
               "moved_doc": x if x in moved else y,
               "cross_split_r1": cross1, "cross_split_r2": cross2,
               "in_r2_edges": is_edge, "class": c, "augmented": k in aug,
               "j": float(ZJ[i]), "span": int(ZSPAN[i]),
               "maxcov": float(max(ZCA[i], ZCB[i]))}
        if cross2 and not cross1 and not is_edge:
            rec["newly_cross_split_under_r2"] = True
            newly_cross.append(rec)
            rec["hard_stop"] = c in ("substantive", "mixed")
        moved_pair_records.append(rec)
    records.extend(moved_pair_records)

    # ---- aggregate ----
    def agg(recs):
        out = {}
        for r in recs:
            key = (r["source"], r["disposition"] if "disposition" in r else
                   ("newly_cross" if r.get("newly_cross_split_under_r2") else
                    ("edge_r2" if r["in_r2_edges"] else
                     ("cross_r2" if r["cross_split_r2"] else "intra_r2"))),
                   r["class"])
            out[key] = out.get(key, 0) + 1
        return {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in sorted(out.items())}

    stops = [r for r in records if r.get("hard_stop")]
    flagged_recs = [r for r in records if r["source"] == "flagged"]
    report = {
        "schema": "nl1-build-scanrepin-v1",
        "ruling": "WSB2-R2-PACK-RULING-20261228 item 3 (mechanical re-pin; no scan re-run)",
        "pins": {p: C.sha256_file(p) for p, _ in PINS},
        "producer_sha256": C.sha256_file(os.path.abspath(__file__)),
        "generated_utc": C.now_utc(),
        "moved_docs_r1_to_r2": {"total": len(moved), "train_to_val": t2v,
                                "val_to_train": v2t,
                                "expected_per_grouping_report": 73},
        "flagged_list_size": len(flagged),
        "disposition_counts": agg(records),
        "flagged_under_r2": {
            "edge_r2": sum(1 for r in flagged_recs if r["in_r2_edges"]),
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
            "newly_cross_split_under_r2": len(newly_cross),
            "newly_cross_split_by_class": {
                c: sum(1 for r in newly_cross if r["class"] == c)
                for c in ("substantive", "mixed", "boilerplate", "unreviewed")},
            "newly_cross_split_examples": [
                {k: r[k] for k in ("a", "b", "moved_doc", "class", "j", "span", "maxcov")}
                for r in newly_cross[:20]],
        },
        "skipped_lookups_disposition": {
            "fp3_skipped_lookups": scan_rep["channels"]["FP3"]["skipped_lookups"],
            "fp3_max_lookup_bucket": scan_rep["channels"]["FP3"]["max_lookup_bucket"],
            "action": "not re-run (ruling item 3); limitation carried: pairs "
                      "detectable only via skipped universal-boilerplate buckets "
                      "remain undetected by the scan; sealed table + targeted "
                      "review remain the authoritative residual inventory",
        },
        "hard_stop_pairs": stops,
        "hard_stop_count": len(stops),
        "limitation": "unsampled populations and skipped scan buckets are not "
                      "proven content-clean; packs are NOT labeled accepted or "
                      "clean pending scoped independent review and lead replay",
    }
    report["verdict"] = ("STOP__NEW_SUBSTANTIVE_CROSS_SPLIT" if stops
                         else "PASS__REPIN__NO_NEW_CONFIRMED_SUBSTANTIVE_CROSS_SPLIT")
    write_0600(f"{B2}/scan/repin-disposition.jsonl",
               "".join(json.dumps(r, sort_keys=True) + "\n" for r in records))
    write_0600(f"{B2}/scan/repin-report.json",
               json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps({
        "verdict": report["verdict"],
        "moved": len(moved), "t2v": t2v, "v2t": v2t,
        "flagged_under_r2": report["flagged_under_r2"],
        "moved_doc_pairs": report["moved_doc_pairs"]["sealed_table_pairs_touching_moved_docs"],
        "newly_cross_split_under_r2": len(newly_cross),
        "newly_cross_by_class": report["moved_doc_pairs"]["newly_cross_split_by_class"],
        "hard_stop_count": len(stops),
        "report_sha256": C.sha256_file(f"{B2}/scan/repin-report.json"),
        "disposition_sha256": C.sha256_file(f"{B2}/scan/repin-disposition.jsonl"),
    }, indent=1))
    return 1 if stops else 0


if __name__ == "__main__":
    sys.exit(main())
