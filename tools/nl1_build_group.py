#!/usr/bin/env python3
"""WS-B2 build: adopt the ruled journal-aware whole-group policy and emit the
split assignment + grouping report.

Policy (lead ruling WSB2-BUILD-RULING-20261228.md, journal_aware[0] of
17-policy-analysis.r1.json): edge iff any of
  1. J >= 0.70
  2. verbatim span >= 150 tokens
  3. same-journal max directional coverage >= 0.85
  4. cross-journal max directional coverage >= 0.75
Null/missing journal labels fail closed to the cross-journal channel.
Whole-group assignment, zero deletion, rule nl1-stage1-split-v2-groups
(group_id = min ordinal; group_key = sha256 of newline-joined sorted member
src_sha256; bucket = int(key[:8],16) % 100; train iff < 90).

Metrics come from the SEALED phase-1 verified-pairs table (reuse condition:
manifest bytes + sources exact-SHA identical — established by
build-r1/source-reverify-report.json — tool pins identical, scope identical).
The independent fourth-path scan (separate tool) covers generation misses.

Fail-closed: reproduces the ruling's pinned measured candidate exactly
(28,494 edges / 75,123 components / largest 431 / 694 moved / 70,149 train /
7,663 val / val 0.0984809541 / 4-of-4 mandatory pairs / zero residual on the
classified 151). Any mismatch = FAIL, no assignment emitted.

Outputs (build-r1/groups/, 0700/0600):
  split-assignment.jsonl   WS-B producer format, manifest order
  edges.jsonl             every edge with metrics + channel tags
  grouping-report.json    counts, stops, required pairs, assertions
  residual-high-overlap.jsonl        cross-split non-edge high-overlap pairs
  residual-low-overlap-samples.jsonl targeted samples from low bands
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nl1_stage2_containment_common as C  # noqa: E402

EVID = "/home/carlid/dev/m5-rig/private/pod-nl1-residual-evidence"
BUILD = f"{EVID}/build-r1"
GROUPS = f"{BUILD}/groups"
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
LABELS = f"{BUILD}/journal-labels.jsonl"

T_J, T_S, T_C_SAME, T_C_CROSS = 0.70, 150, 0.85, 0.75

# ruling-pinned measured candidate (journal_aware[0])
EXPECT = {
    "edges": 28494, "components": 75123, "largest_component": 431,
    "moved_total": 694, "train_docs": 70149, "val_docs": 7663,
    "val_fraction_rounded10": 0.0984809541, "required_pairs": 4,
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
                       (CLASSIFIED_151, CLASSIFIED_151_SHA)):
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
    assert len(set(src_sha)) == n  # C1 exact-raw: 0 edges

    labels = {}
    n_null = 0
    with open(LABELS, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            labels[r["ordinal"]] = r["journal_key"]
            if r["journal_key"] is None:
                n_null += 1
    assert len(labels) == n

    base = [json.loads(l) for l in open(BASELINE, encoding="utf-8") if l.strip()]
    assert len(base) == n
    base_split = [b["split"] for b in base]
    for i, b in enumerate(base):
        assert b["ordinal"] == i and b["src_sha256"] == src_sha[i]
    base_val = sum(1 for s in base_split if s == "val")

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

    # channel tags per edge
    ch_j = j >= T_J
    ch_span = (span >= T_S) & (span >= 0)
    ch_same = same & (maxcov >= T_C_SAME)
    ch_cross = (~same) & (maxcov >= T_C_CROSS)

    uf = C.UnionFind(n)
    for x, y in zip(a[eidx].tolist(), b[eidx].tolist()):
        uf.union(x, y)
    roots = [uf.find(i) for i in range(n)]
    comp = {}
    for i, r in enumerate(roots):
        comp.setdefault(r, []).append(i)
    groups = list(comp.values())

    # assignment (rule nl1-stage1-split-v2-groups)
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
    moved_t2v = sum(1 for i in range(n) if base_split[i] == "train" and split_of[i] == "val")
    moved_v2t = sum(1 for i in range(n) if base_split[i] == "val" and split_of[i] == "train")
    moved_total = moved_t2v + moved_v2t
    largest = max(len(g) for g in groups)
    multi = [g for g in groups if len(g) > 1]
    excl_info = sum(len(g) - 1 for g in multi)

    os.makedirs(GROUPS, exist_ok=True)
    os.chmod(GROUPS, 0o700)

    # ---- assertion vs ruling-pinned measured candidate ------------------------
    classified = [json.loads(l) for l in open(CLASSIFIED_151, encoding="utf-8") if l.strip()]
    packed_all = C.pack_pair(a.astype(np.uint32), b.astype(np.uint32))
    order = np.argsort(packed_all, kind="stable")
    sorted_packed = packed_all[order]

    def pair_edge(x, y):
        key = C.pack_pair_int(x, y)
        idx = int(np.searchsorted(sorted_packed, np.uint64(key)))
        if idx < m and int(sorted_packed[idx]) == key:
            return bool(edge[int(order[idx])])
        return None  # not in verified table

    residual_151 = [p["rank"] for p in classified if pair_edge(p["a"], p["b"]) is not True]
    req = {}
    for pr in C.PROVEN_PAIRS:
        e = pair_edge(pr[0], pr[1])
        req[f"{pr[0]}x{pr[1]}"] = {"edge": e}
    req_ok = sum(1 for v in req.values() if v["edge"] is True)

    assertions = {
        "edges": (int(eidx.size), EXPECT["edges"]),
        "components": (len(groups), EXPECT["components"]),
        "largest_component": (largest, EXPECT["largest_component"]),
        "moved_total": (moved_total, EXPECT["moved_total"]),
        "train_docs": (n_train, EXPECT["train_docs"]),
        "val_docs": (n_val, EXPECT["val_docs"]),
        "val_fraction_rounded10": (round(val_frac, 10), EXPECT["val_fraction_rounded10"]),
        "required_pairs_grouped": (req_ok, EXPECT["required_pairs"]),
        "classified_151_residual": (len(residual_151), 0),
    }
    failed = {k: v for k, v in assertions.items() if v[0] != v[1]}
    report_base = {
        "schema": "nl1-build-grouping-report-v1",
        "aggregate_only": True,
        "policy": {"t_j": T_J, "t_s": T_S, "t_c_same": T_C_SAME,
                   "t_c_cross": T_C_CROSS,
                   "null_label_rule": "fail closed to cross-journal channel",
                   "split_rule": "nl1-stage1-split-v2-groups",
                   "deletion": "zero (whole-group assignment)"},
        "pins": {"manifest_sha256": MANIFEST_SHA, "verified_npz_sha256": VERIFIED_NPZ_SHA,
                 "labels_sha256": labels_sha, "baseline_sha256_reference_only": BASELINE_SHA,
                 "ruling_sha256": RULING_SHA,
                 "producer_sha256": C.sha256_file(os.path.abspath(__file__))},
        "counts": {"verified_pairs": int(m), "edges": int(eidx.size),
                   "components": len(groups), "multi_doc_components": len(multi),
                   "largest_component": largest, "train_docs": n_train,
                   "val_docs": n_val, "val_fraction": val_frac,
                   "null_journal_labels": n_null},
        "moved_vs_reference_baseline": {"train_to_val": moved_t2v,
                                        "val_to_train": moved_v2t,
                                        "total": moved_total,
                                        "net_val_delta": n_val - base_val,
                                        "note": "reference-only baseline; rejected "
                                                "for training/eval/probes/promotion"},
        "exclusion_loss_keep_one_informational": excl_info,
        "stop_evaluation": {
            "giant_component_over_500Binding": bool(largest > C.STOP_COMP_CAP),
            "total_moved_over_5pctBinding": bool(moved_total > C.STOP_MOVED_FRAC * n),
            "val_fraction_outside_bandBinding": bool(not (C.VAL_MIN <= val_frac <= C.VAL_MAX)),
            "val_loss_over_50pct_of_baseline_valBinding": bool(
                moved_v2t > C.STOP_VAL_LOSS_FRAC * base_val),
            "exclusion_loss_over_2pct": "informational while policy deletes zero "
                                        "documents (ruling stop semantics)",
        },
        "required_pairs": req,
        "classified_151_residual_ranks": residual_151,
        "ruling_assertions": {k: {"got": v[0], "expected": v[1], "pass": v[0] == v[1]}
                              for k, v in assertions.items()},
        "ruling_assertions_all_pass": not failed,
        "elapsed_s": round(time.time() - t0, 1),
        "generated_utc": C.now_utc(),
        "verdict": "PASS" if not failed else "FAIL",
    }
    if failed:
        write_0600(f"{GROUPS}/grouping-report.json",
                   json.dumps(report_base, indent=1, sort_keys=True, default=str) + "\n")
        print(json.dumps({"verdict": "FAIL", "failed_assertions": failed}, indent=1))
        return 1

    # ---- emit assignment (WS-B producer format, manifest order) ----------------
    lines = []
    for i in range(n):
        lines.append(json.dumps({
            "ordinal": i, "src_sha256": src_sha[i], "group": group_of[i],
            "group_key": gkey_of[i], "split": split_of[i],
        }, sort_keys=True))
    assign_path = f"{GROUPS}/split-assignment.jsonl"
    write_0600(assign_path, "\n".join(lines) + "\n")

    # ---- emit edges ------------------------------------------------------------
    elines = []
    for i in eidx.tolist():
        x, y = a_list[i], b_list[i]
        tags = []
        if ch_j[i]: tags.append("J")
        if ch_span[i]: tags.append("span")
        if ch_same[i]: tags.append("same_cov")
        if ch_cross[i]: tags.append("cross_cov")
        elines.append(json.dumps({
            "a": x, "b": y, "a_sha256": src_sha[x], "b_sha256": src_sha[y],
            "channels": tags, "j": float(j[i]), "cov_ab": float(cov_ab[i]),
            "cov_ba": float(cov_ba[i]), "maxcov": float(maxcov[i]),
            "span": int(span[i]), "same_journal": bool(same[i]),
            "journal_key_a": lab[x], "journal_key_b": lab[y],
        }, sort_keys=True))
    write_0600(f"{GROUPS}/edges.jsonl", "\n".join(elines) + "\n")

    # ---- residual populations for targeted review -------------------------------
    # cross-split (NEW assignment) non-edge pairs
    cross_new = np.array([split_of[x] != split_of[y] for x, y in zip(a_list, b_list)])
    nonedge = ~edge
    ho = cross_new & nonedge & (((span >= 150) & (span >= 0)) | (maxcov >= 0.75))
    ho_idx = np.nonzero(ho)[0]
    ho_lines = []
    for i in ho_idx.tolist():
        x, y = a_list[i], b_list[i]
        ho_lines.append(json.dumps({
            "a": x, "b": y, "j": float(j[i]), "maxcov": float(maxcov[i]),
            "span": int(span[i]), "same_journal": bool(same[i]),
            "journal_key_a": lab[x], "journal_key_b": lab[y],
            "split_a": split_of[x], "split_b": split_of[y],
            "band": ("span>=150" if span[i] >= 150 else "") +
                    (" maxcov>=0.75" if maxcov[i] >= 0.75 else ""),
        }, sort_keys=True))
    write_0600(f"{GROUPS}/residual-high-overlap.jsonl", "\n".join(ho_lines) + "\n")

    # low-overlap bands: counts + deterministic targeted samples
    bands = {
        "j_[0.50,0.70)": cross_new & nonedge & (j >= 0.50) & (j < T_J),
        "maxcov_[0.50,0.75)": cross_new & nonedge & (maxcov >= 0.50) & (maxcov < 0.75),
        "span_[64,150)": cross_new & nonedge & (span >= 64) & (span < T_S),
    }
    rng = np.random.default_rng(20261228)
    sample_lines = []
    band_counts = {}
    for name, mask in bands.items():
        idx = np.nonzero(mask)[0]
        band_counts[name] = int(idx.size)
        if idx.size == 0:
            continue
        # top 25 by the band's metric + 75 seeded random
        metric = {"j_[0.50,0.70)": j, "maxcov_[0.50,0.75)": maxcov,
                  "span_[64,150)": span.astype(np.float64)}[name]
        top = idx[np.argsort(-metric[idx], kind="stable")[:25]]
        rand = rng.choice(idx, size=min(75, idx.size), replace=False)
        for i in np.concatenate([top, rand]).tolist():
            x, y = a_list[i], b_list[i]
            sample_lines.append(json.dumps({
                "band": name, "a": x, "b": y, "j": float(j[i]),
                "maxcov": float(maxcov[i]), "span": int(span[i]),
                "same_journal": bool(same[i]),
                "journal_key_a": lab[x], "journal_key_b": lab[y],
                "split_a": split_of[x], "split_b": split_of[y],
            }, sort_keys=True))
    write_0600(f"{GROUPS}/residual-low-overlap-samples.jsonl",
               "\n".join(sample_lines) + "\n")

    report_base["residual_populations"] = {
        "high_overlap_cross_split_nonedge": int(ho_idx.size),
        "high_overlap_same_journal": int((ho & same).sum()),
        "high_overlap_cross_journal": int((ho & ~same).sum()),
        "low_overlap_band_counts": band_counts,
        "low_overlap_sample_count": len(sample_lines),
        "note": "targeted review populations per ruling authorized-work item 3",
    }
    report_base["artifacts"] = {
        "split_assignment_sha256": C.sha256_file(assign_path),
        "edges_sha256": C.sha256_file(f"{GROUPS}/edges.jsonl"),
        "residual_high_overlap_sha256": C.sha256_file(f"{GROUPS}/residual-high-overlap.jsonl"),
        "residual_low_overlap_samples_sha256": C.sha256_file(
            f"{GROUPS}/residual-low-overlap-samples.jsonl"),
    }
    write_0600(f"{GROUPS}/grouping-report.json",
               json.dumps(report_base, indent=1, sort_keys=True, default=str) + "\n")
    print(json.dumps({
        "verdict": "PASS", "edges": int(eidx.size), "components": len(groups),
        "largest": largest, "moved": moved_total, "train": n_train, "val": n_val,
        "val_fraction": val_frac, "required": req_ok,
        "residual_151": len(residual_151),
        "high_overlap_residual": int(ho_idx.size),
        "assignment_sha256": report_base["artifacts"]["split_assignment_sha256"],
        "report_sha256": C.sha256_file(f"{GROUPS}/grouping-report.json"),
        "elapsed_s": report_base["elapsed_s"],
    }, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
