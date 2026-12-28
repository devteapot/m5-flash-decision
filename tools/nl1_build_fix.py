#!/usr/bin/env python3
"""WS-B2 build: deterministic fix for confirmed substantive cross-split
residuals (ruling item 3: "Make one deterministic fix for any substantive
finding and report it").

Mechanism (no threshold change, no policy search): explicit edge
augmentation. Every reviewed pair confirmed to share substantive content
cross-split (build-r1/review/substantive-pairs-augmentation.jsonl, 71 pairs,
sha256-pinned) is added as an edge to the adopted policy's edge set; the
whole-group assignment is re-derived with the IDENTICAL split rule
(nl1-stage1-split-v2-groups). build-r1 is preserved untouched; all fix
outputs go to build-r2/.

The fix deviates from the ruling's pinned measured candidate (28,494 edges /
75,123 components / largest 431 / 694 moved / 70,149 train / 7,663 val);
every deviation is measured and disclosed in the report, together with the
binding stop evaluation. Pack construction is NOT performed here: pack
acceptance remains blocked pending lead replay of this fix (ruling stop
semantics + acceptance boundary).

Usage: python3 tools/nl1_build_fix.py <labels_sha256>
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nl1_stage2_containment_common as C  # noqa: E402

EVID = "/home/carlid/dev/m5-rig/private/pod-nl1-residual-evidence"
B1 = f"{EVID}/build-r1"
B2 = f"{EVID}/build-r2"
G2 = f"{B2}/groups"
MANIFEST = "/home/carlid/dev/m5-rig/private/pod-nl-data-pmc-v1/pmc-source-manifest.jsonl"
MANIFEST_SHA = "42bdc05924413a81e661c6d1efc4f50852de39155e55b5430a0d59e33ff60b70"
BASELINE = ("/home/carlid/dev/m5-rig/private/pod-nl1-data-resplit-evidence"
            "/groups/split-assignment.jsonl")
BASELINE_SHA = "8a6ba81f5386a75f13fc6b2a68d601b6a0913208095fd54075d3d2217b3eddc3"
VERIFIED_NPZ = ("/home/carlid/dev/m5-rig/private/pod-nl1-containment-evidence"
                "/03-verified.r1.npz")
VERIFIED_NPZ_SHA = "384567e3ad0c89f0663d8c6ff16c492edabd4a5f5b72af09baed9209839f9ed9"
RULING = ("/home/carlid/dev/m5-rig/private/lead-nl1-data-review-v1"
          "/WSB2-BUILD-RULING-20261228.md")
RULING_SHA = "1a0f1f904f959c2ee65a37064bbacd0518c45a299eb2cbf85b60eb2c8ab7515d"
CLASSIFIED_151 = f"{EVID}/11-cross-journal-residual-151.r1.jsonl"
CLASSIFIED_151_SHA = "a7819a497db43c958abf3d7d8555c020c9825bd53c0997a76c671a4acd0c88c2"
LABELS = f"{B1}/journal-labels.jsonl"
ASSIGN_R1 = f"{B1}/groups/split-assignment.jsonl"
ASSIGN_R1_SHA = "0114933e1ccf92c3a536d781210961dbf30d70e95355b3f2d4bbb769686290c4"
AUG = f"{B1}/review/substantive-pairs-augmentation.jsonl"
AUG_SHA = "6c26bfa1910c43c91ecceff6ea85dad0d37d3ca03230242e07c5c45e39ca329a"
SCAN_FLAGGED = f"{EVID}/build-r1/scan/fourthpath-flagged.jsonl"
SCAN_FLAGGED_SHA = "33ef3b947ad91e9d1aa5583bf742f85f99e2803c27b4b0a3ad35c756a44d454b"

T_J, T_S, T_C_SAME, T_C_CROSS = 0.70, 150, 0.85, 0.75

# ruling-pinned measured candidate (journal_aware[0]) — deviations disclosed
EXPECT = {
    "edges": 28494, "components": 75123, "largest_component": 431,
    "moved_total": 694, "train_docs": 70149, "val_docs": 7663,
    "val_fraction_rounded10": 0.0984809541,
}


def write_0600(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(data)


def main():
    t0 = time.time()
    os.umask(0o077)
    labels_sha = sys.argv[1] if len(sys.argv) > 1 else None
    for path, want in ((MANIFEST, MANIFEST_SHA), (BASELINE, BASELINE_SHA),
                       (VERIFIED_NPZ, VERIFIED_NPZ_SHA), (RULING, RULING_SHA),
                       (CLASSIFIED_151, CLASSIFIED_151_SHA),
                       (ASSIGN_R1, ASSIGN_R1_SHA), (AUG, AUG_SHA),
                       (SCAN_FLAGGED, SCAN_FLAGGED_SHA)):
        got = C.sha256_file(path)
        if got != want:
            print(f"FATAL pin mismatch {path}: {got} want {want}")
            return 2
    if not labels_sha or C.sha256_file(LABELS) != labels_sha:
        print("FATAL labels sha mismatch (pass expected sha as argv[1])")
        return 2

    records = [json.loads(l) for l in open(MANIFEST, encoding="utf-8") if l.strip()]
    n = len(records)
    src_sha = [r["sha256"] for r in records]

    labels = {}
    with open(LABELS, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                labels[r["ordinal"]] = r["journal_key"]
    assert len(labels) == n

    base = [json.loads(l) for l in open(BASELINE, encoding="utf-8") if l.strip()]
    base_split = [b["split"] for b in base]
    base_val = sum(1 for s in base_split if s == "val")
    r1 = [json.loads(l) for l in open(ASSIGN_R1, encoding="utf-8") if l.strip()]
    r1_split = [x["split"] for x in r1]
    r1_group = [x["group"] for x in r1]

    aug = [json.loads(l) for l in open(AUG, encoding="utf-8") if l.strip()]
    scan_flagged = {}
    for line in open(SCAN_FLAGGED, encoding="utf-8"):
        if line.strip():
            f = json.loads(line)
            scan_flagged[(min(f["a"], f["b"]), max(f["a"], f["b"]))] = f

    z = np.load(VERIFIED_NPZ)
    a = z["a"].astype(np.int64); b = z["b"].astype(np.int64)
    j = z["j"]; cov_ab = z["cov_ab"]; cov_ba = z["cov_ba"]
    span = z["span"].astype(np.int64)
    maxcov = np.maximum(cov_ab, cov_ba)
    m = a.size
    a_list = a.tolist(); b_list = b.tolist()
    lab = [labels[i] for i in range(n)]
    same = np.array([(lab[x] is not None) and (lab[x] == lab[y])
                     for x, y in zip(a_list, b_list)])

    edge = ((j >= T_J) | ((span >= T_S) & (span >= 0)) |
            (same & (maxcov >= T_C_SAME)) |
            (~same & (maxcov >= T_C_CROSS)))
    eidx = np.nonzero(edge)[0]

    # metric lookup for augmented pairs (sealed table first, scan fallback)
    packed_all = C.pack_pair(a.astype(np.uint32), b.astype(np.uint32))
    order = np.argsort(packed_all, kind="stable")
    sorted_packed = packed_all[order]

    def sealed_metrics(x, y):
        key = C.pack_pair_int(x, y)
        idx = int(np.searchsorted(sorted_packed, np.uint64(key)))
        if idx < m and int(sorted_packed[idx]) == key:
            row = int(order[idx])
            return {"j": float(j[row]), "cov_ab": float(cov_ab[row]),
                    "cov_ba": float(cov_ba[row]), "span": int(span[row]),
                    "source": "sealed_verified_table"}
        f = scan_flagged.get((min(x, y), max(x, y)))
        if f is not None:
            return {"j": f["j"], "cov_ab": f["cov_ab"], "cov_ba": f["cov_ba"],
                    "span": 150 if f["span_confirmed_ge150"] else None,
                    "source": "fourthpath_scan_exact_verify"}
        return None

    # ---- edges: sealed-table policy edges + augmentation ---------------------
    uf = C.UnionFind(n)
    for x, y in zip(a[eidx].tolist(), b[eidx].tolist()):
        uf.union(x, y)
    n_policy_edges = int(eidx.size)

    aug_records = []
    n_aug_new = 0
    for rec in aug:
        x, y = rec["a"], rec["b"]
        met = sealed_metrics(x, y)
        if met is None:
            print(f"FATAL no metrics for augmented pair {x}x{y}")
            return 2
        already = uf.find(x) == uf.find(y)
        if not already:
            n_aug_new += 1
        uf.union(x, y)
        aug_records.append({**rec, "metrics": met,
                            "already_same_group_under_policy": bool(already)})

    roots = [uf.find(i) for i in range(n)]
    comp = {}
    for i, r in enumerate(roots):
        comp.setdefault(r, []).append(i)
    groups = list(comp.values())

    # assignment (identical rule nl1-stage1-split-v2-groups)
    split_of = [""] * n
    group_of = [0] * n
    gkey_of = [""] * n
    n_train = 0
    for g in groups:
        gid = min(g)
        gkey = C.sha256_bytes("\n".join(sorted(src_sha[x] for x in g)).encode("utf-8"))
        bucket = int(gkey[:8], 16) % 100
        sp = "train" if bucket < C.TRAIN_BUCKET_MAX else "val"
        for x in g:
            split_of[x] = sp
            group_of[x] = gid
            gkey_of[x] = gkey
        if sp == "train":
            n_train += len(g)
    n_val = n - n_train
    val_frac = n_val / n
    largest = max(len(g) for g in groups)
    multi = [g for g in groups if len(g) > 1]

    moved_fix_t2v = sum(1 for i in range(n) if r1_split[i] == "train" and split_of[i] == "val")
    moved_fix_v2t = sum(1 for i in range(n) if r1_split[i] == "val" and split_of[i] == "train")
    moved_base_t2v = sum(1 for i in range(n) if base_split[i] == "train" and split_of[i] == "val")
    moved_base_v2t = sum(1 for i in range(n) if base_split[i] == "val" and split_of[i] == "train")

    # ---- residual populations on the NEW assignment --------------------------
    # high-overlap: cross-split non-edge (sealed metrics) with span>=150 or maxcov>=0.75
    cross_new = np.array([split_of[x] != split_of[y] for x, y in zip(a_list, b_list)])
    edge_arr = edge.copy()
    # augmented pairs are edges now; mark them in the edge array for residual calc
    aug_keys = set((min(r["a"], r["b"]), max(r["a"], r["b"])) for r in aug)
    nonedge = ~edge
    ho = cross_new & nonedge & (((span >= T_S) & (span >= 0)) | (maxcov >= 0.75))
    # exclude augmented pairs (they are edges now) from the residual population
    ho_list = []
    for i in np.nonzero(ho)[0].tolist():
        x, y = a_list[i], b_list[i]
        if (min(x, y), max(x, y)) in aug_keys:
            continue
        ho_list.append({"a": x, "b": y, "j": float(j[i]), "maxcov": float(maxcov[i]),
                        "span": int(span[i]),
                        "same_journal": bool(same[i])})
    # any augmented pair still cross-split? (must be none: they are unioned)
    aug_still_cross = [r["a"] for r in aug_records
                       if split_of[r["a"]] != split_of[r["b"]]]

    # classified-151 residual check on the new assignment
    classified = [json.loads(l) for l in open(CLASSIFIED_151, encoding="utf-8") if l.strip()]
    def pair_edge_sealed(x, y):
        key = C.pack_pair_int(x, y)
        idx = int(np.searchsorted(sorted_packed, np.uint64(key)))
        if idx < m and int(sorted_packed[idx]) == key:
            return bool(edge[int(order[idx])])
        return None
    residual_151 = [p["rank"] for p in classified
                    if pair_edge_sealed(p["a"], p["b"]) is not True
                    and (min(p["a"], p["b"]), max(p["a"], p["b"])) not in aug_keys]
    aug_in_151 = [p["rank"] for p in classified
                  if (min(p["a"], p["b"]), max(p["a"], p["b"])) in aug_keys]

    req = {}
    for pr in C.PROVEN_PAIRS:
        req[f"{pr[0]}x{pr[1]}"] = {"same_group": group_of[pr[0]] == group_of[pr[1]],
                                   "same_split": split_of[pr[0]] == split_of[pr[1]]}

    os.makedirs(G2, exist_ok=True)
    os.chmod(G2, 0o700)
    os.makedirs(B2, exist_ok=True)
    os.chmod(B2, 0o700)

    # ---- emit assignment + edges ---------------------------------------------
    lines = []
    for i in range(n):
        lines.append(json.dumps({
            "ordinal": i, "src_sha256": src_sha[i], "group": group_of[i],
            "group_key": gkey_of[i], "split": split_of[i],
        }, sort_keys=True))
    assign_path = f"{G2}/split-assignment.jsonl"
    write_0600(assign_path, "\n".join(lines) + "\n")

    elines = []
    for i in eidx.tolist():
        x, y = a_list[i], b_list[i]
        tags = []
        if j[i] >= T_J: tags.append("J")
        if (span[i] >= T_S) and (span[i] >= 0): tags.append("span")
        if same[i] and maxcov[i] >= T_C_SAME: tags.append("same_cov")
        if (not same[i]) and maxcov[i] >= T_C_CROSS: tags.append("cross_cov")
        elines.append(json.dumps({
            "a": x, "b": y, "a_sha256": src_sha[x], "b_sha256": src_sha[y],
            "channels": tags, "j": float(j[i]), "cov_ab": float(cov_ab[i]),
            "cov_ba": float(cov_ba[i]), "maxcov": float(maxcov[i]),
            "span": int(span[i]), "same_journal": bool(same[i]),
            "journal_key_a": lab[x], "journal_key_b": lab[y],
            "origin": "adopted_policy",
        }, sort_keys=True))
    for rec in aug_records:
        x, y = rec["a"], rec["b"]
        met = rec["metrics"]
        elines.append(json.dumps({
            "a": x, "b": y, "a_sha256": src_sha[x], "b_sha256": src_sha[y],
            "channels": ["augmented_substantive_fix"],
            "j": met["j"], "cov_ab": met["cov_ab"], "cov_ba": met["cov_ba"],
            "maxcov": max(met["cov_ab"], met["cov_ba"]), "span": met["span"],
            "same_journal": rec["same_journal"],
            "journal_key_a": lab[x], "journal_key_b": lab[y],
            "origin": "deterministic_fix_augmentation",
            "fix_class": rec["class"], "fix_relationship": rec["relationship"],
            "metrics_source": met["source"],
        }, sort_keys=True))
    write_0600(f"{G2}/edges.jsonl", "\n".join(elines) + "\n")
    write_0600(f"{G2}/residual-high-overlap.jsonl",
               "\n".join(json.dumps(r, sort_keys=True) for r in ho_list) + "\n")

    total_edges = n_policy_edges + len(aug_records)
    deviations = {
        "edges": {"ruling_measured": EXPECT["edges"], "fixed": total_edges,
                  "delta": total_edges - EXPECT["edges"]},
        "components": {"ruling_measured": EXPECT["components"], "fixed": len(groups),
                       "delta": len(groups) - EXPECT["components"]},
        "largest_component": {"ruling_measured": EXPECT["largest_component"],
                              "fixed": largest,
                              "delta": largest - EXPECT["largest_component"]},
        "train_docs": {"ruling_measured": EXPECT["train_docs"], "fixed": n_train,
                       "delta": n_train - EXPECT["train_docs"]},
        "val_docs": {"ruling_measured": EXPECT["val_docs"], "fixed": n_val,
                     "delta": n_val - EXPECT["val_docs"]},
        "val_fraction_rounded10": {"ruling_measured": EXPECT["val_fraction_rounded10"],
                                   "fixed": round(val_frac, 10)},
        "moved_vs_reference_baseline": {"ruling_measured": EXPECT["moved_total"],
                                        "fixed": moved_base_t2v + moved_base_v2t},
    }
    stops = {
        "giant_component_over_500Binding": bool(largest > C.STOP_COMP_CAP),
        "total_moved_over_5pctBinding": bool((moved_base_t2v + moved_base_v2t) > C.STOP_MOVED_FRAC * n),
        "val_fraction_outside_bandBinding": bool(not (C.VAL_MIN <= val_frac <= C.VAL_MAX)),
        "val_loss_over_50pct_of_baseline_valBinding": bool(moved_base_v2t > C.STOP_VAL_LOSS_FRAC * base_val),
        "substantive_or_mixed_cross_split_residualBlocking":
            "71 confirmed pairs fixed by augmentation; unsampled population members not pair-by-pair classified (disclosed limitation)",
    }
    report = {
        "schema": "nl1-build-fix-grouping-report-v1",
        "aggregate_only": True,
        "fix": {
            "mechanism": "explicit edge augmentation (no threshold change, no policy search)",
            "augmentation_list": AUG,
            "augmentation_sha256": AUG_SHA,
            "augmented_pairs": len(aug_records),
            "augmented_pairs_newly_merged": n_aug_new,
            "augmented_pairs_still_cross_split": aug_still_cross,
            "augmented_pairs_in_classified_151": aug_in_151,
        },
        "policy": {"t_j": T_J, "t_s": T_S, "t_c_same": T_C_SAME,
                   "t_c_cross": T_C_CROSS,
                   "null_label_rule": "fail closed to cross-journal channel",
                   "split_rule": "nl1-stage1-split-v2-groups",
                   "deletion": "zero (whole-group assignment)"},
        "pins": {"manifest_sha256": MANIFEST_SHA, "verified_npz_sha256": VERIFIED_NPZ_SHA,
                 "labels_sha256": labels_sha, "baseline_sha256_reference_only": BASELINE_SHA,
                 "ruling_sha256": RULING_SHA, "assign_r1_sha256": ASSIGN_R1_SHA,
                 "augmentation_sha256": AUG_SHA, "scan_flagged_sha256": SCAN_FLAGGED_SHA,
                 "producer_sha256": C.sha256_file(os.path.abspath(__file__))},
        "counts": {"verified_pairs": int(m), "policy_edges": n_policy_edges,
                   "augmented_edges": len(aug_records), "total_edges": total_edges,
                   "components": len(groups), "multi_doc_components": len(multi),
                   "largest_component": largest, "train_docs": n_train,
                   "val_docs": n_val, "val_fraction": val_frac},
        "deviations_from_ruling_measured_candidate": deviations,
        "moved_vs_build_r1_assignment": {"train_to_val": moved_fix_t2v,
                                         "val_to_train": moved_fix_v2t,
                                         "total": moved_fix_t2v + moved_fix_v2t},
        "moved_vs_reference_baseline": {"train_to_val": moved_base_t2v,
                                        "val_to_train": moved_base_v2t,
                                        "total": moved_base_t2v + moved_base_v2t,
                                        "net_val_delta": n_val - base_val,
                                        "note": "reference-only baseline; rejected for "
                                                "training/eval/probes/promotion"},
        "stop_evaluation": stops,
        "required_pairs": req,
        "classified_151_residual_ranks_after_fix": residual_151,
        "residual_high_overlap_after_fix": len(ho_list),
        "artifacts": {
            "split_assignment_sha256": C.sha256_file(assign_path),
            "edges_sha256": C.sha256_file(f"{G2}/edges.jsonl"),
            "residual_high_overlap_sha256": C.sha256_file(f"{G2}/residual-high-overlap.jsonl"),
        },
        "elapsed_s": round(time.time() - t0, 1),
        "generated_utc": C.now_utc(),
        "verdict": "FIX_EMITTED__DEVIATIONS_DISCLOSED__STOP_FOR_LEAD_REPLAY",
        "note": "pack construction NOT performed: pack acceptance remains blocked "
                "pending lead replay of this fix (ruling stop semantics and "
                "acceptance boundary); unsampled residual-population members were "
                "not pair-by-pair content-classified (disclosed limitation)",
    }
    write_0600(f"{G2}/grouping-report.json",
               json.dumps(report, indent=1, sort_keys=True, default=str) + "\n")
    print(json.dumps({
        "verdict": report["verdict"],
        "total_edges": total_edges, "components": len(groups), "largest": largest,
        "train": n_train, "val": n_val, "val_fraction": round(val_frac, 10),
        "moved_vs_r1": moved_fix_t2v + moved_fix_v2t,
        "moved_vs_baseline": moved_base_t2v + moved_base_v2t,
        "stops": stops,
        "residual_high_overlap_after_fix": len(ho_list),
        "aug_still_cross_split": aug_still_cross,
        "classified_151_residual_after_fix": len(residual_151),
        "assignment_sha256": report["artifacts"]["split_assignment_sha256"],
        "report_sha256": C.sha256_file(f"{G2}/grouping-report.json"),
        "elapsed_s": report["elapsed_s"],
    }, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
