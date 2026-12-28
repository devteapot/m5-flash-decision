#!/usr/bin/env python3
"""WS-B2 build: replace the defective round-1 controls (16-near-threshold-
negative-controls.r1.json — selected as non-edges under the superseded plain
rule and drawn from substantive pairs) with VALID NON-SUBSTANTIVE controls
under the ADOPTED journal-aware policy. Original file preserved untouched.

Adopted policy edge iff: J>=0.70 OR span>=150 OR (same-journal AND
maxcov>=0.85) OR (cross-journal AND maxcov>=0.75); null label -> cross.

Negative controls (blocking: MUST NOT be edges): deterministic cross-split
(non-edge under adopted policy) pairs at each channel boundary, content
verified non-substantive (boilerplate) via emitted excerpts:
  NC_same_cov : same-journal, maxcov in [0.80,0.85) top-5, span<150, J<0.70
  NC_cross_cov: cross-journal, maxcov in [0.70,0.75) top-5, span<150, J<0.70
  NC_j        : J in [0.65,0.70) top-5, maxcov below channel, span<150
  NC_span     : span in [140,150) top-5, J<0.70, maxcov below channel
Positive boundary controls (blocking: MUST be edges):
  PC_j        : lowest-5 J>=0.70 cross-split
  PC_span     : lowest-5 span>=150 cross-split
  PC_same_cov : same-journal lowest-5 maxcov>=0.85 cross-split
  PC_cross_cov: cross-journal lowest-5 maxcov>=0.75 cross-split
  PC_required : P0-P3 mandatory pairs (must be edges + same group)
Plus N-real negatives from sealed 05-controls re-checked against the NEW
assignment (must be in different groups).

Emits build-r1/controls/controls-draft.json (with excerpts for review) and
build-r1/controls/controls-excerpts.md. Final controls.json is sealed after
seat review of the excerpts.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nl1_stage2_containment_common as C  # noqa: E402
from nl1_residual_excerpts import maximal_blocks, token_offsets, slice_words  # noqa: E402

EVID = "/home/carlid/dev/m5-rig/private/pod-nl1-residual-evidence"
BUILD = f"{EVID}/build-r1"
GROUPS = f"{BUILD}/groups"
CTRL = f"{BUILD}/controls"
MANIFEST = "/home/carlid/dev/m5-rig/private/pod-nl-data-pmc-v1/pmc-source-manifest.jsonl"
MANIFEST_SHA = "42bdc05924413a81e661c6d1efc4f50852de39155e55b5430a0d59e33ff60b70"
VERIFIED_NPZ = ("/home/carlid/dev/m5-rig/private/pod-nl1-containment-evidence"
                "/03-verified.r1.npz")
VERIFIED_NPZ_SHA = "384567e3ad0c89f0663d8c6ff16c492edabd4a5f5b72af09baed9209839f9ed9"
LABELS = f"{BUILD}/journal-labels.jsonl"
LABELS_SHA = "e7cd1575c599a59f1bce8909d15b9cdd061bea64681548f14d8c44cae510b139"
ASSIGN = f"{GROUPS}/split-assignment.jsonl"
ASSIGN_SHA = "0114933e1ccf92c3a536d781210961dbf30d70e95355b3f2d4bbb769686290c4"
SEALED_CONTROLS = ("/home/carlid/dev/m5-rig/private/pod-nl1-containment-evidence"
                   "/05-controls.r1.json")
SEALED_CONTROLS_SHA = "5deab2df7e6866355fefebef0b83cd9f5bcfef91821f3d788f2ddfad89431ec4"

T_J, T_S, T_C_SAME, T_C_CROSS = 0.70, 150, 0.85, 0.75


def write_0600(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(data)


def main():
    for path, want in ((MANIFEST, MANIFEST_SHA), (VERIFIED_NPZ, VERIFIED_NPZ_SHA),
                       (LABELS, LABELS_SHA), (ASSIGN, ASSIGN_SHA),
                       (SEALED_CONTROLS, SEALED_CONTROLS_SHA)):
        got = C.sha256_file(path)
        if got != want:
            print(f"FATAL pin mismatch {path}: {got} want {want}")
            return 2

    records = [json.loads(l) for l in open(MANIFEST, encoding="utf-8") if l.strip()]
    n = len(records)
    src_sha = [r["sha256"] for r in records]

    labels = {}
    for line in open(LABELS, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            labels[r["ordinal"]] = r["journal_key"]

    assign = [json.loads(l) for l in open(ASSIGN, encoding="utf-8") if l.strip()]
    assert len(assign) == n
    split_of = [a["split"] for a in assign]
    group_of = [a["group"] for a in assign]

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
    cross_split = np.array([split_of[x] != split_of[y] for x, y in zip(a_list, b_list)])

    packed_all = C.pack_pair(a.astype(np.uint32), b.astype(np.uint32))
    order = np.argsort(packed_all, kind="stable")
    sorted_packed = packed_all[order]

    def pair_idx(x, y):
        key = C.pack_pair_int(x, y)
        idx = int(np.searchsorted(sorted_packed, np.uint64(key)))
        if idx < m and int(sorted_packed[idx]) == key:
            return int(order[idx])
        return None

    def rec(i):
        x, y = a_list[i], b_list[i]
        return {"a": x, "b": y, "a_sha256": src_sha[x], "b_sha256": src_sha[y],
                "j": float(j[i]), "cov_ab": float(cov_ab[i]),
                "cov_ba": float(cov_ba[i]), "maxcov": float(maxcov[i]),
                "span": int(span[i]), "same_journal": bool(same[i]),
                "journal_key_a": lab[x], "journal_key_b": lab[y],
                "split_a": split_of[x], "split_b": split_of[y],
                "group_a": group_of[x], "group_b": group_of[y],
                "is_edge_adopted": bool(edge[i])}

    def top(mask, metric, k, highest=True):
        idx = np.nonzero(mask)[0]
        if idx.size == 0:
            return []
        order_ = np.argsort(-metric[idx] if highest else metric[idx], kind="stable")
        return idx[order_[:k]].tolist()

    nonedge_cs = cross_split & ~edge

    neg = {
        "NC_same_cov": top(nonedge_cs & same & (maxcov >= 0.80) & (maxcov < T_C_SAME)
                           & (span < T_S) & (j < T_J), maxcov, 25),
        "NC_cross_cov": top(nonedge_cs & ~same & (maxcov >= 0.50) & (maxcov < T_C_CROSS)
                            & (span < T_S) & (j < T_J), maxcov, 25),
        "NC_j": top(nonedge_cs & (j >= 0.65) & (j < T_J) & (span < T_S)
                    & ~(same & (maxcov >= T_C_SAME)) & ~((~same) & (maxcov >= T_C_CROSS)),
                    j, 25),
        "NC_span": top(nonedge_cs & (span >= 120) & (span < T_S) & (j < T_J)
                       & ~(same & (maxcov >= T_C_SAME)) & ~((~same) & (maxcov >= T_C_CROSS)),
                       span.astype(np.float64), 25),
    }
    # positives: edge pairs at each channel boundary (whole-group assignment
    # makes every edge same-split by construction; assert membership in the
    # build edge set + same group + same split)
    pos = {
        "PC_j": top(edge & (j >= T_J), j, 5, highest=False),
        "PC_span": top(edge & (span >= T_S) & (span >= 0), span.astype(np.float64), 5,
                       highest=False),
        "PC_same_cov": top(edge & same & (maxcov >= T_C_SAME), maxcov, 5, highest=False),
        "PC_cross_cov": top(edge & ~same & (maxcov >= T_C_CROSS), maxcov, 5, highest=False),
    }
    pos["PC_required"] = [pair_idx(*pr) for pr in C.PROVEN_PAIRS]

    # build-artifact validation set (edges.jsonl from the grouping run)
    build_edge_keys = set()
    edges_path = f"{GROUPS}/edges.jsonl"
    if os.path.exists(edges_path):
        with open(edges_path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    build_edge_keys.add(C.pack_pair_int(r["a"], r["b"]))

    def validate(r, must_be_edge):
        key = C.pack_pair_int(r["a"], r["b"])
        in_build = key in build_edge_keys
        same_group = r["group_a"] == r["group_b"]
        same_split = r["split_a"] == r["split_b"]
        if must_be_edge:
            r["pass"] = bool(in_build and same_group and same_split)
        else:
            r["pass"] = bool(not in_build)
        r["in_build_edges"] = in_build
        r["same_group"] = same_group
        r["same_split"] = same_split
        return r

    # excerpt machinery for content verification
    doc_cache = {}

    def load_doc(o):
        if o not in doc_cache:
            rec = records[o]
            text = C.doc_text(rec)
            nfc = C.nfc_normalize(text)
            words = C.words_of(nfc)
            wids = C.word_ids_of(words, {})
            offsets, etext = token_offsets(nfc, words)
            doc_cache[o] = {"words": words, "wids": wids, "offsets": offsets,
                            "etext": etext}
        return doc_cache[o]

    def excerpt(x, y):
        dx, dy = load_doc(x), load_doc(y)
        blocks = [bl for bl in maximal_blocks(dx["wids"], dy["wids"]) if bl[2] >= 24]
        blocks.sort(key=lambda t: -t[2])
        if not blocks:
            return None
        i0, j0, k = blocks[0]
        ex, _ = (slice_words(dx["offsets"], dx["etext"], i0, i0 + k, cap=500, ctx=100)
                 if dx["offsets"] else (" ".join(dx["words"][i0:i0 + k])[:500], True))
        return {"top_block_words": k, "excerpt_a": ex}

    os.makedirs(CTRL, exist_ok=True)
    os.chmod(CTRL, 0o700)

    draft = {"schema": "nl1-build-controls-draft-v1",
             "policy": {"t_j": T_J, "t_s": T_S, "t_c_same": T_C_SAME,
                        "t_c_cross": T_C_CROSS},
             "pins": {"manifest_sha256": MANIFEST_SHA,
                      "verified_npz_sha256": VERIFIED_NPZ_SHA,
                      "labels_sha256": LABELS_SHA, "assignment_sha256": ASSIGN_SHA,
                      "sealed_controls_sha256": SEALED_CONTROLS_SHA,
                      "producer_sha256": C.sha256_file(os.path.abspath(__file__))},
             "note": "DRAFT pending seat content review of excerpts; final "
                     "controls.json sealed after review. Original "
                     "16-near-threshold-negative-controls.r1.json preserved "
                     "untouched (defective: selected under superseded plain rule, "
                     "drawn from substantive pairs).",
             "negative_controls_must_not_be_edges": {},
             "positive_controls_must_be_edges": {}}
    md = ["# Build controls — excerpt review draft\n"]
    for name, idxs in neg.items():
        entries = []
        for i in idxs:
            if i is None:
                continue
            r = validate(rec(i), must_be_edge=False)
            r["excerpt"] = excerpt(r["a"], r["b"])
            r["content_class"] = "PENDING_SEAT_REVIEW"
            entries.append(r)
            md.append(f"\n## {name} {r['a']}x{r['b']} j={r['j']:.4f} "
                      f"maxcov={r['maxcov']:.4f} span={r['span']} "
                      f"same={r['same_journal']} in_build_edges={r['in_build_edges']} "
                      f"pass={r['pass']}")
            if r["excerpt"]:
                md.append(f"  block={r['excerpt']['top_block_words']}w: "
                          f"{r['excerpt']['excerpt_a']!r}")
        draft["negative_controls_must_not_be_edges"][name] = entries
    for name, idxs in pos.items():
        entries = []
        for i in idxs:
            if i is None:
                entries.append({"error": "pair not in verified table", "pass": False})
                continue
            r = validate(rec(i), must_be_edge=True)
            if name != "PC_required":
                r["excerpt"] = excerpt(r["a"], r["b"])
            entries.append(r)
            md.append(f"\n## {name} {r['a']}x{r['b']} j={r['j']:.4f} "
                      f"maxcov={r['maxcov']:.4f} span={r['span']} "
                      f"same={r['same_journal']} in_build_edges={r['in_build_edges']} "
                      f"same_group={r['same_group']} pass={r['pass']}")
        draft["positive_controls_must_be_edges"][name] = entries

    # N-real negatives from sealed controls, re-checked vs NEW assignment
    sealed = json.load(open(SEALED_CONTROLS))
    nreal_checked = []
    for entry in sealed.get("negative_controls", []):
        pr = entry.get("pair")
        if not pr or len(pr) != 2:
            continue
        x, y = int(pr[0]), int(pr[1])
        i = pair_idx(x, y)
        nreal_checked.append({
            "a": x, "b": y,
            "different_groups_new_assignment": group_of[x] != group_of[y],
            "in_build_edges": (C.pack_pair_int(x, y) in build_edge_keys),
            "sealed_edge_at_proposed": entry.get("edge_at_proposed"),
            "pass": bool(group_of[x] != group_of[y]
                         and C.pack_pair_int(x, y) not in build_edge_keys),
        })
    draft["n_real_rechecked_new_assignment"] = nreal_checked
    md.append(f"\n## N-real rechecked: {len(nreal_checked)} pairs; "
              f"all_pass={all(c['pass'] for c in nreal_checked)}")

    draft["all_controls_pass_preliminary"] = all(
        e.get("pass", False)
        for grp in (draft["negative_controls_must_not_be_edges"],
                    draft["positive_controls_must_be_edges"])
        for e in grp.values() for e in e) and all(
        c["pass"] for c in nreal_checked)

    write_0600(f"{CTRL}/controls-draft.json",
               json.dumps(draft, indent=1, sort_keys=True, default=str) + "\n")
    write_0600(f"{CTRL}/controls-excerpts.md", "\n".join(md) + "\n")
    print(json.dumps({
        "negative_counts": {k: len(v) for k, v in
                            draft["negative_controls_must_not_be_edges"].items()},
        "positive_counts": {k: len(v) for k, v in
                            draft["positive_controls_must_be_edges"].items()},
        "n_real_checked": len(nreal_checked),
        "n_real_all_pass": all(c["pass"] for c in nreal_checked),
        "all_controls_pass_preliminary": draft["all_controls_pass_preliminary"],
        "draft_sha256": C.sha256_file(f"{CTRL}/controls-draft.json"),
        "excerpts_sha256": C.sha256_file(f"{CTRL}/controls-excerpts.md"),
    }, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
