#!/usr/bin/env python3
"""WS-B2 build-r3: deterministic fix per lead ruling WSB2-R3-RULING.md
(sha256 24ff1d079e2a5ddeac8ad403965b9f0593ed66d8fbec6054ca836c40f14a3cd7).

r2 was hard-stopped: lead confirmed 53627x53756 and 17179x33835 as newly
confirmed substantive cross-split pairs. r3 = the adopted policy edge set +
the 73-pair augmentation list (the r2 71 pairs, byte-identical, plus exactly
these 2 lead-confirmed pairs). No threshold change, no deletion, no keep-one
exclusion. build-r2 and its packs are preserved untouched (read-only inputs);
all r3 outputs go to build-r3/.

The tool reproduces lead's closure-analysis predictions and STOPS (exit 3,
artifacts still emitted for lead review) on any mismatch:
  components 75,052; largest 431; train 70,202; val 7,610;
  val fraction 0.0977998252; moved vs r2 = 4 docs (17764, 33835, 53613,
  53756, all val->train); newly cross-split sealed pairs vs r2 =
  {17764x19590, 17764x20669}.

Usage: python3 tools/nl1_build_fix_r3.py <labels_sha256>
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
B3 = f"{EVID}/build-r3"
G3 = f"{B3}/groups"
MANIFEST = "/home/carlid/dev/m5-rig/private/pod-nl-data-pmc-v1/pmc-source-manifest.jsonl"
MANIFEST_SHA = "42bdc05924413a81e661c6d1efc4f50852de39155e55b5430a0d59e33ff60b70"
BASELINE = ("/home/carlid/dev/m5-rig/private/pod-nl1-data-resplit-evidence"
            "/groups/split-assignment.jsonl")
BASELINE_SHA = "8a6ba81f5386a75f13fc6b2a68d601b6a0913208095fd54075d3d2217b3eddc3"
VERIFIED_NPZ = ("/home/carlid/dev/m5-rig/private/pod-nl1-containment-evidence"
                "/03-verified.r1.npz")
VERIFIED_NPZ_SHA = "384567e3ad0c89f0663d8c6ff16c492edabd4a5f5b72af09baed9209839f9ed9"
RULING_R3 = ("/home/carlid/dev/m5-rig/private/lead-nl1-data-review-v1"
             "/WSB2-R3-RULING.md")
RULING_R3_SHA = "24ff1d079e2a5ddeac8ad403965b9f0593ed66d8fbec6054ca836c40f14a3cd7"
RULING_R2 = ("/home/carlid/dev/m5-rig/private/lead-nl1-data-review-v1"
             "/WSB2-R2-PACK-RULING-20261228.md")
RULING_R2_SHA = "edaebfe316743910148c8e46fd7eb7f93a75d5eecc2a7ad1dec037e59fe696ad"
CLASSIFIED_151 = f"{EVID}/11-cross-journal-residual-151.r1.jsonl"
CLASSIFIED_151_SHA = "a7819a497db43c958abf3d7d8555c020c9825bd53c0997a76c671a4acd0c88c2"
LABELS = f"{B1}/journal-labels.jsonl"
ASSIGN_R1 = f"{B1}/groups/split-assignment.jsonl"
ASSIGN_R1_SHA = "0114933e1ccf92c3a536d781210961dbf30d70e95355b3f2d4bbb769686290c4"
ASSIGN_R2 = f"{B2}/groups/split-assignment.jsonl"
ASSIGN_R2_SHA = "195ea4423c6d14d4a9e40b660cfa3d85ceaf560f4bf7acc2a55dd27aea6c5648"
AUG = f"{B3}/augmentation-r3.jsonl"
AUG_SHA = "1f8bdafc3ba7981dd3146d3ac011081157e45dd1dbe9d52a8056dd48e16631ec"
SCAN_FLAGGED = f"{B1}/scan/fourthpath-flagged.jsonl"
SCAN_FLAGGED_SHA = "33ef3b947ad91e9d1aa5583bf742f85f99e2803c27b4b0a3ad35c756a44d454b"

T_J, T_S, T_C_SAME, T_C_CROSS = 0.70, 150, 0.85, 0.75

# lead closure-analysis predictions (WSB2-R3-RULING.md) — must reproduce exactly
LEAD_EXPECT = {
    "components": 75052,
    "largest_component": 431,
    "train_docs": 70202,
    "val_docs": 7610,
    "val_fraction_rounded10": 0.0977998252,
    "moved_vs_r2_total": 4,
    "moved_vs_r2_docs_val_to_train": [17764, 33835, 53613, 53756],
    "newly_cross_split_pairs_vs_r2": [[17764, 19590], [17764, 20669]],
}
# r2 measured candidate (for deviation disclosure)
R2_MEASURED = {"edges": 28565, "components": 75054, "largest_component": 431,
               "train_docs": 70198, "val_docs": 7614,
               "val_fraction_rounded10": 0.0978512312, "moved_vs_baseline": 753}


def write_0600(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(data)


def main():
    t0 = time.time()
    os.umask(0o077)
    labels_sha = sys.argv[1] if len(sys.argv) > 1 else None
    for path, want in ((MANIFEST, MANIFEST_SHA), (BASELINE, BASELINE_SHA),
                       (VERIFIED_NPZ, VERIFIED_NPZ_SHA), (RULING_R3, RULING_R3_SHA),
                       (RULING_R2, RULING_R2_SHA),
                       (CLASSIFIED_151, CLASSIFIED_151_SHA),
                       (ASSIGN_R1, ASSIGN_R1_SHA), (ASSIGN_R2, ASSIGN_R2_SHA),
                       (AUG, AUG_SHA), (SCAN_FLAGGED, SCAN_FLAGGED_SHA)):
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
    r2 = [json.loads(l) for l in open(ASSIGN_R2, encoding="utf-8") if l.strip()]
    r2_split = [x["split"] for x in r2]

    aug = [json.loads(l) for l in open(AUG, encoding="utf-8") if l.strip()]
    assert len(aug) == 73, f"augmentation list must have 73 pairs, got {len(aug)}"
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

    # ---- edges: sealed-table policy edges + 73 augmentations -----------------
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

    moved_r1_t2v = sum(1 for i in range(n) if r1_split[i] == "train" and split_of[i] == "val")
    moved_r1_v2t = sum(1 for i in range(n) if r1_split[i] == "val" and split_of[i] == "train")
    moved_base_t2v = sum(1 for i in range(n) if base_split[i] == "train" and split_of[i] == "val")
    moved_base_v2t = sum(1 for i in range(n) if base_split[i] == "val" and split_of[i] == "train")
    moved_r2 = [{"ordinal": i, "from": r2_split[i], "to": split_of[i]}
                for i in range(n) if r2_split[i] != split_of[i]]
    moved_r2_t2v = sum(1 for d in moved_r2 if d["from"] == "train")
    moved_r2_v2t = sum(1 for d in moved_r2 if d["from"] == "val")

    # newly cross-split sealed pairs vs r2 (non-edge under r3)
    cross_r3 = np.array([split_of[x] != split_of[y] for x, y in zip(a_list, b_list)])
    cross_r2 = np.array([r2_split[x] != r2_split[y] for x, y in zip(a_list, b_list)])
    aug_keys = set((min(r["a"], r["b"]), max(r["a"], r["b"])) for r in aug)
    newly = []
    for i in np.nonzero(cross_r3 & ~cross_r2 & ~edge)[0].tolist():
        x, y = a_list[i], b_list[i]
        if (min(x, y), max(x, y)) in aug_keys:
            continue
        newly.append({"a": x, "b": y, "j": float(j[i]), "maxcov": float(maxcov[i]),
                      "span": int(span[i]), "same_journal": bool(same[i])})

    # residual populations on the NEW assignment
    nonedge = ~edge
    ho = cross_r3 & nonedge & (((span >= T_S) & (span >= 0)) | (maxcov >= 0.75))
    ho_list = []
    for i in np.nonzero(ho)[0].tolist():
        x, y = a_list[i], b_list[i]
        if (min(x, y), max(x, y)) in aug_keys:
            continue
        ho_list.append({"a": x, "b": y, "j": float(j[i]), "maxcov": float(maxcov[i]),
                        "span": int(span[i]), "same_journal": bool(same[i])})
    aug_still_cross = [r["a"] for r in aug_records
                       if split_of[r["a"]] != split_of[r["b"]]]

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

    os.makedirs(G3, exist_ok=True)
    os.chmod(G3, 0o700)
    os.makedirs(B3, exist_ok=True)
    os.chmod(B3, 0o700)

    # ---- emit assignment + edges ---------------------------------------------
    lines = []
    for i in range(n):
        lines.append(json.dumps({
            "ordinal": i, "src_sha256": src_sha[i], "group": group_of[i],
            "group_key": gkey_of[i], "split": split_of[i],
        }, sort_keys=True))
    assign_path = f"{G3}/split-assignment.jsonl"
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
    write_0600(f"{G3}/edges.jsonl", "\n".join(elines) + "\n")
    write_0600(f"{G3}/residual-high-overlap.jsonl",
               "\n".join(json.dumps(r, sort_keys=True) for r in ho_list) + "\n")

    total_edges = n_policy_edges + len(aug_records)

    # ---- lead prediction reproduction (mismatch => stop for lead review) -----
    newly_pairs = sorted([[r["a"], r["b"]] for r in newly])
    expect_pairs = sorted(LEAD_EXPECT["newly_cross_split_pairs_vs_r2"])
    moved_r2_docs_v2t = sorted(d["ordinal"] for d in moved_r2 if d["from"] == "val")
    reproduction = {
        "components": {"predicted": LEAD_EXPECT["components"], "actual": len(groups),
                       "match": len(groups) == LEAD_EXPECT["components"]},
        "largest_component": {"predicted": LEAD_EXPECT["largest_component"], "actual": largest,
                              "match": largest == LEAD_EXPECT["largest_component"]},
        "train_docs": {"predicted": LEAD_EXPECT["train_docs"], "actual": n_train,
                       "match": n_train == LEAD_EXPECT["train_docs"]},
        "val_docs": {"predicted": LEAD_EXPECT["val_docs"], "actual": n_val,
                     "match": n_val == LEAD_EXPECT["val_docs"]},
        "val_fraction_rounded10": {"predicted": LEAD_EXPECT["val_fraction_rounded10"],
                                   "actual": round(val_frac, 10),
                                   "match": round(val_frac, 10) == LEAD_EXPECT["val_fraction_rounded10"]},
        "moved_vs_r2_total": {"predicted": LEAD_EXPECT["moved_vs_r2_total"],
                              "actual": len(moved_r2),
                              "match": len(moved_r2) == LEAD_EXPECT["moved_vs_r2_total"]},
        "moved_vs_r2_docs_val_to_train": {"predicted": LEAD_EXPECT["moved_vs_r2_docs_val_to_train"],
                                          "actual": moved_r2_docs_v2t,
                                          "match": moved_r2_docs_v2t == LEAD_EXPECT["moved_vs_r2_docs_val_to_train"]},
        "newly_cross_split_pairs_vs_r2": {"predicted": expect_pairs, "actual": newly_pairs,
                                           "match": newly_pairs == expect_pairs},
    }
    reproduction["all_match"] = all(v["match"] for v in reproduction.values())

    deviations = {
        "edges": {"r2_measured": R2_MEASURED["edges"], "r3": total_edges,
                  "delta": total_edges - R2_MEASURED["edges"]},
        "components": {"r2_measured": R2_MEASURED["components"], "r3": len(groups),
                       "delta": len(groups) - R2_MEASURED["components"]},
        "largest_component": {"r2_measured": R2_MEASURED["largest_component"], "r3": largest,
                              "delta": largest - R2_MEASURED["largest_component"]},
        "train_docs": {"r2_measured": R2_MEASURED["train_docs"], "r3": n_train,
                       "delta": n_train - R2_MEASURED["train_docs"]},
        "val_docs": {"r2_measured": R2_MEASURED["val_docs"], "r3": n_val,
                     "delta": n_val - R2_MEASURED["val_docs"]},
        "val_fraction_rounded10": {"r2_measured": R2_MEASURED["val_fraction_rounded10"],
                                   "r3": round(val_frac, 10)},
        "moved_vs_reference_baseline": {"r2_measured": R2_MEASURED["moved_vs_baseline"],
                                        "r3": moved_base_t2v + moved_base_v2t},
    }
    stops = {
        "giant_component_over_500Binding": bool(largest > C.STOP_COMP_CAP),
        "total_moved_over_5pctBinding": bool((moved_base_t2v + moved_base_v2t) > C.STOP_MOVED_FRAC * n),
        "val_fraction_outside_bandBinding": bool(not (C.VAL_MIN <= val_frac <= C.VAL_MAX)),
        "val_loss_over_50pct_of_baseline_valBinding": bool(moved_base_v2t > C.STOP_VAL_LOSS_FRAC * base_val),
        "augmented_pairs_still_cross_splitBlocking": bool(aug_still_cross),
        "substantive_or_mixed_cross_split_residualBlocking":
            "73 confirmed pairs fixed by augmentation (71 r2 + 2 lead-confirmed r3); "
            "unsampled population members not pair-by-pair classified (disclosed limitation)",
    }
    report = {
        "schema": "nl1-build-fix-grouping-report-v1",
        "aggregate_only": True,
        "fix": {
            "mechanism": "explicit edge augmentation (no threshold change, no deletion, no keep-one)",
            "ruling": "WSB2-R3-RULING.md",
            "augmentation_list": AUG,
            "augmentation_sha256": AUG_SHA,
            "augmented_pairs": len(aug_records),
            "augmented_pairs_newly_merged": n_aug_new,
            "augmented_pairs_still_cross_split": aug_still_cross,
            "augmented_pairs_in_classified_151": aug_in_151,
            "r2_preservation": "build-r2 and its packs untouched (read-only inputs)",
        },
        "policy": {"t_j": T_J, "t_s": T_S, "t_c_same": T_C_SAME,
                   "t_c_cross": T_C_CROSS,
                   "null_label_rule": "fail closed to cross-journal channel",
                   "split_rule": "nl1-stage1-split-v2-groups",
                   "deletion": "zero (whole-group assignment)"},
        "pins": {"manifest_sha256": MANIFEST_SHA, "verified_npz_sha256": VERIFIED_NPZ_SHA,
                 "labels_sha256": labels_sha, "baseline_sha256_reference_only": BASELINE_SHA,
                 "ruling_r3_sha256": RULING_R3_SHA, "ruling_r2_sha256": RULING_R2_SHA,
                 "assign_r1_sha256": ASSIGN_R1_SHA, "assign_r2_sha256": ASSIGN_R2_SHA,
                 "augmentation_sha256": AUG_SHA, "scan_flagged_sha256": SCAN_FLAGGED_SHA,
                 "producer_sha256": C.sha256_file(os.path.abspath(__file__))},
        "counts": {"verified_pairs": int(m), "policy_edges": n_policy_edges,
                   "augmented_edges": len(aug_records), "total_edges": total_edges,
                   "components": len(groups), "multi_doc_components": len(multi),
                   "largest_component": largest, "train_docs": n_train,
                   "val_docs": n_val, "val_fraction": val_frac},
        "lead_prediction_reproduction": reproduction,
        "deviations_from_r2_measured_candidate": deviations,
        "moved_vs_build_r2_assignment": {"total": len(moved_r2),
                                         "train_to_val": moved_r2_t2v,
                                         "val_to_train": moved_r2_v2t,
                                         "docs": moved_r2},
        "moved_vs_build_r1_assignment": {"train_to_val": moved_r1_t2v,
                                         "val_to_train": moved_r1_v2t,
                                         "total": moved_r1_t2v + moved_r1_v2t},
        "moved_vs_reference_baseline": {"train_to_val": moved_base_t2v,
                                        "val_to_train": moved_base_v2t,
                                        "total": moved_base_t2v + moved_base_v2t,
                                        "net_val_delta": n_val - base_val,
                                        "note": "reference-only baseline; rejected for "
                                                "training/eval/probes/promotion"},
        "newly_cross_split_sealed_pairs_vs_r2": newly,
        "stop_evaluation": stops,
        "required_pairs": req,
        "classified_151_residual_ranks_after_fix": residual_151,
        "residual_high_overlap_after_fix": len(ho_list),
        "artifacts": {
            "split_assignment_sha256": C.sha256_file(assign_path),
            "edges_sha256": C.sha256_file(f"{G3}/edges.jsonl"),
            "residual_high_overlap_sha256": C.sha256_file(f"{G3}/residual-high-overlap.jsonl"),
        },
        "elapsed_s": round(time.time() - t0, 1),
        "generated_utc": C.now_utc(),
        "verdict": ("FIX_R3_EMITTED__LEAD_PREDICTIONS_REPRODUCED"
                    if reproduction["all_match"] and not aug_still_cross
                    else "MISMATCH__STOP_FOR_LEAD_REVIEW"),
        "note": "r3 candidate grouping emitted; pack construction gated on lead "
                "prediction reproduction + r3 preregistration; r2 preserved",
    }
    write_0600(f"{G3}/grouping-report.json",
               json.dumps(report, indent=1, sort_keys=True, default=str) + "\n")
    ok = reproduction["all_match"] and not aug_still_cross
    print(json.dumps({
        "verdict": report["verdict"],
        "total_edges": total_edges, "components": len(groups), "largest": largest,
        "train": n_train, "val": n_val, "val_fraction": round(val_frac, 10),
        "moved_vs_r2": len(moved_r2), "moved_vs_r2_docs": moved_r2,
        "newly_cross_split_vs_r2": newly_pairs,
        "lead_prediction_reproduction": {k: v["match"] for k, v in reproduction.items()
                                          if isinstance(v, dict) and "match" in v},
        "all_match": reproduction["all_match"],
        "stops": stops,
        "residual_high_overlap_after_fix": len(ho_list),
        "aug_still_cross_split": aug_still_cross,
        "classified_151_residual_after_fix": len(residual_151),
        "assignment_sha256": report["artifacts"]["split_assignment_sha256"],
        "edges_sha256": report["artifacts"]["edges_sha256"],
        "report_sha256": C.sha256_file(f"{G3}/grouping-report.json"),
        "elapsed_s": report["elapsed_s"],
    }, indent=1, default=str))
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
