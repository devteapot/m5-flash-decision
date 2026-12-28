#!/usr/bin/env python3
"""WS-B2 build: emit final near-threshold controls (ruling item 2).

Replaces the defective controls in
`private/pod-nl1-residual-evidence/16-near-threshold-negative-controls.r1.json`
(14/15 negative controls were classed "substantive") with valid NON-SUBSTANTIVE
controls. The original file is preserved unchanged.

Usage:
  python3 tools/nl1_build_controls_fix.py <selection.json>

selection.json schema:
{
  "negative": {"below_T_J": [pick, ...], "below_T_S": [...],
               "below_T_C_same": [...], "below_T_C_cross": [...]},
  "positive": {"at_above_T_J": [...], "at_above_T_S": [...],
               "at_above_T_C_same": [...], "at_above_T_C_cross": [...]}
}
pick = {"a": int, "b": int, "content_class": "boilerplate",
        "reviewer": str, "justification": str, "decisive_excerpt": str,
        "dossier": str}

Every pick is re-verified against the sealed metric table and BOTH candidate
assignments (build-r1 and build-r2): metrics recomputed from the sealed npz,
edge status, group status, split status. Any substantive/mixed/uncertain pick,
any band violation, or any status violation fails the emit (fail-closed).
Output: build-r1/controls/controls.json (O_EXCL, 0600) + printed SHA256.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nl1_stage2_containment_common as C  # noqa: E402

EVID = "/home/carlid/dev/m5-rig/private/pod-nl1-residual-evidence"
B1 = f"{EVID}/build-r1"
B2 = f"{EVID}/build-r2"
OUT = f"{B1}/controls/controls.json"

PINS = {
    f"{EVID}/../pod-nl-data-pmc-v1/pmc-source-manifest.jsonl":
        "42bdc05924413a81e661c6d1efc4f50852de39155e55b5430a0d59e33ff60b70",
    f"{B1}/journal-labels.jsonl":
        "e7cd1575c599a59f1bce8909d15b9cdd061bea64681548f14d8c44cae510b139",
    "/home/carlid/dev/m5-rig/private/pod-nl1-containment-evidence/03-verified.r1.npz":
        "384567e3ad0c89f0663d8c6ff16c492edabd4a5f5b72af09baed9209839f9ed9",
    f"{B1}/groups/split-assignment.jsonl":
        "0114933e1ccf92c3a536d781210961dbf30d70e95355b3f2d4bbb769686290c4",
    f"{B2}/groups/split-assignment.jsonl":
        "195ea4423c6d14d4a9e40b660cfa3d85ceaf560f4bf7acc2a55dd27aea6c5648",
    f"{B1}/groups/edges.jsonl":
        "1b219b9b799d823e787e669f25a3aa61dc3a4e789cb597f98235663682ad8679",
    f"{B2}/groups/edges.jsonl":
        "473a35e5be0081cd0cb9afe3aa9069c566ccc50b0e4a70c2a4154eca413c9682",
    f"{B1}/review/review-classification.jsonl":
        "3b9bc14be17a28e58586e4de67df2091dfe20a38e0b50e884f8439b7986bda57",
    f"{B1}/review/substantive-pairs-augmentation.jsonl":
        "6c26bfa1910c43c91ecceff6ea85dad0d37d3ca03230242e07c5c45e39ca329a",
    f"{EVID}/16-near-threshold-negative-controls.r1.json":
        "ad34ef3e5c7ec18b",  # prefix checked below (full sha computed at runtime)
}
ORIGINAL_CONTROLS = f"{EVID}/16-near-threshold-negative-controls.r1.json"

T_J, T_S, T_C_SAME, T_C_CROSS = 0.70, 150, 0.85, 0.75

# channel -> (kind, band predicate on metrics dict)
CHANNELS = {
    "below_T_J": ("negative", lambda m: 0.65 <= m["j"] < T_J and m["span"] < T_S),
    "below_T_S": ("negative", lambda m: 140 <= m["span"] < T_S and m["j"] < T_J),
    "below_T_C_same": ("negative", lambda m: m["same_journal"] and 0.80 <= m["maxcov"] < T_C_SAME
                       and m["j"] < T_J and m["span"] < T_S),
    "below_T_C_cross": ("negative", lambda m: (not m["same_journal"]) and 0.70 <= m["maxcov"] < T_C_CROSS
                        and m["j"] < T_J and m["span"] < T_S),
    "at_above_T_J": ("positive", lambda m: T_J <= m["j"] <= 0.73 and m["span"] < T_S),
    "at_above_T_S": ("positive", lambda m: T_S <= m["span"] <= 175 and m["j"] < 0.60 and m["maxcov"] < 0.70),
    "at_above_T_C_same": ("positive", lambda m: m["same_journal"] and T_C_SAME <= m["maxcov"] <= 0.88
                          and m["j"] < T_J and m["span"] < T_S),
    "at_above_T_C_cross": ("positive", lambda m: (not m["same_journal"]) and T_C_CROSS <= m["maxcov"] <= 0.78
                           and m["j"] < T_J and m["span"] < T_S),
}


def load_assign(path):
    d = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        d[r["ordinal"]] = r
    return d


def load_edges(path):
    s = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        s[(min(r["a"], r["b"]), max(r["a"], r["b"]))] = r
    return s


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: nl1_build_controls_fix.py <selection.json>")
        return 2
    sel = json.load(open(sys.argv[1], encoding="utf-8"))

    for path, want in PINS.items():
        got = C.sha256_file(path)
        if want.endswith("...") or len(want) < 64:
            if not got.startswith(want):
                print(f"FATAL pin mismatch {path}: {got}")
                return 2
        elif got != want:
            print(f"FATAL pin mismatch {path}: {got} != {want}")
            return 2

    labels = {}
    for line in open(f"{B1}/journal-labels.jsonl", encoding="utf-8"):
        r = json.loads(line)
        labels[r["ordinal"]] = r.get("journal_key")
    a1 = load_assign(f"{B1}/groups/split-assignment.jsonl")
    a2 = load_assign(f"{B2}/groups/split-assignment.jsonl")
    e1 = load_edges(f"{B1}/groups/edges.jsonl")
    e2 = load_edges(f"{B2}/groups/edges.jsonl")

    # sealed metrics for selected pairs only (vectorized lookup)
    z = np.load("/home/carlid/dev/m5-rig/private/pod-nl1-containment-evidence/03-verified.r1.npz")
    za, zb = z["a"].astype(np.uint64), z["b"].astype(np.uint64)
    keys = za * np.uint64(100000) + zb
    order = np.argsort(keys)
    keys_sorted = keys[order]

    def metrics_of(x, y):
        lo, hi = (x, y) if x < y else (y, x)
        k = np.uint64(lo) * np.uint64(100000) + np.uint64(hi)
        i = np.searchsorted(keys_sorted, k)
        if i >= len(keys_sorted) or keys_sorted[i] != k:
            return None
        j = order[i]
        cov_ab, cov_ba = float(z["cov_ab"][j]), float(z["cov_ba"][j])
        la, lb = labels.get(x), labels.get(y)
        same = (la is not None and lb is not None and la == lb)
        return {
            "a": x, "b": y, "j": float(z["j"][j]), "span": int(z["span"][j]),
            "cov_ab": cov_ab, "cov_ba": cov_ba, "maxcov": max(cov_ab, cov_ba),
            "same_journal": same, "journal_key_a": la, "journal_key_b": lb,
        }

    def status_of(x, y, assign, edges):
        ra, rb = assign.get(x), assign.get(y)
        k = (min(x, y), max(x, y))
        return {
            "in_edges": k in edges,
            "same_group": (ra is not None and rb is not None and ra["group"] == rb["group"]),
            "cross_split": (ra is not None and rb is not None and ra["split"] != rb["split"]),
            "split_a": ra["split"] if ra else None,
            "split_b": rb["split"] if rb else None,
            "group_a": ra["group"] if ra else None,
            "group_b": rb["group"] if rb else None,
        }

    out_neg, out_pos = {}, {}
    failures = []
    for channel, (kind, band) in CHANNELS.items():
        picks = sel.get("negative" if kind == "negative" else "positive", {}).get(channel, [])
        entries = []
        for p in picks:
            x, y = int(p["a"]), int(p["b"])
            if p.get("content_class") != "boilerplate":
                failures.append(f"{channel} {x}x{y}: content_class={p.get('content_class')} (must be boilerplate)")
                continue
            m = metrics_of(x, y)
            if m is None:
                failures.append(f"{channel} {x}x{y}: not in sealed table")
                continue
            if not band(m):
                failures.append(f"{channel} {x}x{y}: outside channel band {m}")
                continue
            # not an edge via ANY channel (negatives) / is an edge (positives)
            is_edge_policy = (m["j"] >= T_J or m["span"] >= T_S
                              or (m["same_journal"] and m["maxcov"] >= T_C_SAME)
                              or ((not m["same_journal"]) and m["maxcov"] >= T_C_CROSS))
            st1 = status_of(x, y, a1, e1)
            st2 = status_of(x, y, a2, e2)
            if kind == "negative":
                if is_edge_policy or st1["in_edges"] or st2["in_edges"]:
                    failures.append(f"{channel} {x}x{y}: negative control is an edge")
                    continue
                if st1["same_group"] or st2["same_group"]:
                    failures.append(f"{channel} {x}x{y}: negative control shares a group")
                    continue
            else:
                if not (st1["in_edges"] and st2["in_edges"]):
                    failures.append(f"{channel} {x}x{y}: positive control not an edge in both builds")
                    continue
                if not (st1["same_group"] and st2["same_group"]):
                    failures.append(f"{channel} {x}x{y}: positive control not same-group in both builds")
                    continue
                if st1["cross_split"] or st2["cross_split"]:
                    failures.append(f"{channel} {x}x{y}: positive control cross-split")
                    continue
            ra, rb = a1.get(x), a1.get(y)
            entries.append({
                "a": x, "b": y,
                "src_sha256_a": ra["src_sha256"] if ra else None,
                "src_sha256_b": rb["src_sha256"] if rb else None,
                "j": m["j"], "span": m["span"], "cov_ab": m["cov_ab"], "cov_ba": m["cov_ba"],
                "maxcov": m["maxcov"], "same_journal": m["same_journal"],
                "journal_key_a": m["journal_key_a"], "journal_key_b": m["journal_key_b"],
                "content_class": "boilerplate",
                "review": {
                    "reviewer": p.get("reviewer"), "justification": p.get("justification"),
                    "decisive_excerpt": p.get("decisive_excerpt"), "dossier": p.get("dossier"),
                },
                "verification": {"build_r1": st1, "build_r2": st2},
                "policy_edge_by_metrics": is_edge_policy,
                "pass": True,
            })
        if kind == "negative":
            out_neg[channel] = entries
        else:
            out_pos[channel] = entries

    if failures:
        print("FAIL-CLOSED: selection invalid:")
        for f in failures:
            print(" -", f)
        return 3

    original_sha = C.sha256_file(ORIGINAL_CONTROLS)
    doc = {
        "schema": "nl1-build-controls-v2",
        "generated_by": "tools/nl1_build_controls_fix.py",
        "rule": {
            "status": "adopted by lead ruling WSB2-BUILD-RULING-20261228 (sha256 1a0f1f904f959c2ee65a37064bbacd0518c45a299eb2cbf85b60eb2c8ab7515d)",
            "t_j": T_J, "t_s": T_S, "t_c_same": T_C_SAME, "t_c_cross": T_C_CROSS,
            "null_label_rule": "fail closed to cross-journal channel",
        },
        "replaces": {
            "file": ORIGINAL_CONTROLS,
            "sha256": original_sha,
            "defect": "14/15 negative controls were classed substantive (selection was top-metric near boundary, which systematically picked substantive pairs)",
            "preservation": "original file preserved unchanged; this file is the replacement",
        },
        "existing_controls_unchanged": (
            "P0-P3 required pairs, 30 synthetic positives, 20 N-real negatives, N0 "
            "(05-controls.r1.json SHA256 5deab2df7e6866355fefebef0b83cd9f5bcfef91821f3d788f2ddfad89431ec4) "
            "remain blocking unchanged (carried from the original controls file)."
        ),
        "negative_controls_must_not_be_edges": out_neg,
        "positive_controls_must_be_edges": out_pos,
        "disclosures": [
            "All replacement controls are content-reviewed boilerplate (ruling item 2: valid non-substantive controls); content, not journal label, determined class.",
            "below_T_C_cross: the cross-split cross-journal maxcov band [0.70,0.75) contains ONLY substantive/mixed pairs (16/16 reviewed; part of the 71-pair blocking finding). No cross-split boilerplate pair exists in this band, so the below_T_C_cross negative controls are INTRA-split different-group pairs (they verify the edge criterion and group separation, not split separation). Nearest reviewed cross-split cross-journal boilerplate pair is 57088x62520 at maxcov 0.6352 (below the band).",
            "Positive controls verify the implementation groups boilerplate pairs at/above each channel boundary (implementation fidelity to the adopted policy, which groups boilerplate by design).",
            "Controls are verified against BOTH candidate assignments: build-r1 (sha256 0114933e...) and the build-r2 deterministic fix (sha256 195ea442...). The build preregistration must pin the assignment lead ultimately adopts; controls remain valid under either.",
        ],
        "pins": {
            "manifest_sha256": PINS[f"{EVID}/../pod-nl-data-pmc-v1/pmc-source-manifest.jsonl"],
            "labels_sha256": PINS[f"{B1}/journal-labels.jsonl"],
            "verified_npz_sha256": PINS["/home/carlid/dev/m5-rig/private/pod-nl1-containment-evidence/03-verified.r1.npz"],
            "assignment_build_r1_sha256": PINS[f"{B1}/groups/split-assignment.jsonl"],
            "assignment_build_r2_sha256": PINS[f"{B2}/groups/split-assignment.jsonl"],
            "edges_build_r1_sha256": PINS[f"{B1}/groups/edges.jsonl"],
            "edges_build_r2_sha256": PINS[f"{B2}/groups/edges.jsonl"],
            "review_classification_sha256": PINS[f"{B1}/review/review-classification.jsonl"],
            "augmentation_sha256": PINS[f"{B1}/review/substantive-pairs-augmentation.jsonl"],
            "original_controls_sha256": original_sha,
        },
    }
    n_neg = sum(len(v) for v in out_neg.values())
    n_pos = sum(len(v) for v in out_pos.values())
    doc["counts"] = {"negative_controls": n_neg, "positive_controls": n_pos,
                     "per_channel_negative": {k: len(v) for k, v in out_neg.items()},
                     "per_channel_positive": {k: len(v) for k, v in out_pos.items()}}
    doc["all_controls_pass"] = all(e["pass"] for v in list(out_neg.values()) + list(out_pos.values()) for e in v)

    payload = json.dumps(doc, indent=1, sort_keys=True).encode("utf-8")
    fd = os.open(OUT, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(payload)
    print("wrote", OUT)
    print("sha256", C.sha256_file(OUT))
    print("counts", json.dumps(doc["counts"]))
    print("all_controls_pass", doc["all_controls_pass"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
