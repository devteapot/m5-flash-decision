#!/usr/bin/env python3
"""WS-B2 amendment round 2: alternative policy analysis from SEALED artifacts
only (lead directive: corrective addendum + alternative policy analysis; DO NOT
build). CPU/host only; no grouping finalization, no split assignment artifact,
no packs, no GPU. All outputs are aggregate impact measurements + inspection
samples for policy choice, mirroring sealed phase-1 grid practice.

Method:
1. Fail-closed SHA pins on every input.
2. REPLICATE all 72 sealed grid rows exactly (edges/components/largest/moved/
   val/excl/stops/required/top5/size_histogram) from the sealed npz + manifest
   + baseline, asserting byte-exact equality with 02-impact-grid.r1.json.
   C1/C2 contribute 0 edges (raw src_sha256 all distinct, verified here; NFC
   distinctness per sealed phase-1 measurement, impact report section 1).
3. Measure alternative policies on the validated code path:
   a. off-grid threshold sweep;
   b. journal-aware containment channel (cross-journal vs same-journal T_C);
   c. giant-component inspection (membership, journals, inside-edge excerpts);
   d. illustrative keep-one deletion policy cost.
4. For every policy: sealed stop flags + residual classification counts on the
   classified 151 cross-journal pairs + required-pairs check.

Outputs (evidence root, 0600):
  17-policy-analysis.r1.json
  18-giant-component-inspection.r1.md
"""
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nl1_stage2_containment_common as C  # noqa: E402
from nl1_stage2_containment_impact import size_bucket, load_baseline  # noqa: E402
from nl1_residual_journal_key import doc_journal  # noqa: E402
from nl1_residual_excerpts import maximal_blocks, token_offsets, slice_words  # noqa: E402

EVID = "/home/carlid/dev/m5-rig/private/pod-nl1-residual-evidence"
CONTAIN = "/home/carlid/dev/m5-rig/private/pod-nl1-containment-evidence"
MANIFEST = "/home/carlid/dev/m5-rig/private/pod-nl-data-pmc-v1/pmc-source-manifest.jsonl"
BASELINE = ("/home/carlid/dev/m5-rig/private/pod-nl1-data-resplit-evidence"
            "/groups/split-assignment.jsonl")

PINS = {
    MANIFEST: "42bdc05924413a81e661c6d1efc4f50852de39155e55b5430a0d59e33ff60b70",
    BASELINE: "8a6ba81f5386a75f13fc6b2a68d601b6a0913208095fd54075d3d2217b3eddc3",
    f"{CONTAIN}/03-verified.r1.npz":
        "384567e3ad0c89f0663d8c6ff16c492edabd4a5f5b72af09baed9209839f9ed9",
    f"{CONTAIN}/02-impact-grid.r1.json":
        "8cfa275b704cb2c83614dc56b4d5c6c6ccba71bfb3d268432f8cd153384ceab4",
    f"{EVID}/11-cross-journal-residual-151.r1.jsonl":
        "a7819a497db43c958abf3d7d8555c020c9825bd53c0997a76c671a4acd0c88c2",
    f"{EVID}/14-residual-classification.r1.jsonl":
        "4196bddeef46b32e0320aed939de8cd8282106be388e22acc21b64c76649dd62",
}

PROVEN = C.PROVEN_PAIRS
TRAIN_BUCKET_MAX = C.TRAIN_BUCKET_MAX
VAL_MIN, VAL_MAX = C.VAL_MIN, C.VAL_MAX
STOP_COMP_CAP = C.STOP_COMP_CAP
STOP_VAL_LOSS_FRAC = C.STOP_VAL_LOSS_FRAC
STOP_MOVED_FRAC = C.STOP_MOVED_FRAC
STOP_EXCL_LOSS_FRAC = C.STOP_EXCL_LOSS_FRAC


def write_0600(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(data)


# module-level search structures for pair lookup (set in main)
sorted_packed_global = None
order_global = None
m_global = 0


def pair_index_get(x, y):
    key = C.pack_pair_int(x, y)
    idx = int(np.searchsorted(sorted_packed_global, np.uint64(key)))
    if idx < m_global and int(sorted_packed_global[idx]) == key:
        return int(order_global[idx])
    return -1


def main():
    for path, want in PINS.items():
        got = C.sha256_file(path)
        if got != want:
            print(f"FATAL pin mismatch {path}: {got}")
            return 2

    records = [json.loads(l) for l in open(MANIFEST, encoding="utf-8") if l.strip()]
    n = len(records)
    src_sha = [r["sha256"] for r in records]
    assert len(set(src_sha)) == n, "C1 raw shas not distinct"
    base_splits, base_groups = load_baseline(BASELINE, PINS[BASELINE])
    assert len(base_splits) == n
    base_val = sum(1 for s in base_splits if s == "val")

    z = np.load(f"{CONTAIN}/03-verified.r1.npz")
    a = z["a"].astype(np.int64); b = z["b"].astype(np.int64)
    j = z["j"]; cov_ab = z["cov_ab"]; cov_ba = z["cov_ba"]
    span = z["span"].astype(np.int64)
    maxcov = np.maximum(cov_ab, cov_ba)
    g1 = z["g1"].astype(bool); g2 = z["g2"].astype(bool); g3 = z["g3"].astype(bool)
    m = a.size

    sealed_grid = json.load(open(f"{CONTAIN}/02-impact-grid.r1.json"))
    pairs151 = [json.loads(l) for l in open(f"{EVID}/11-cross-journal-residual-151.r1.jsonl")]
    cls151 = {c["rank"]: c for c in
              (json.loads(l) for l in open(f"{EVID}/14-residual-classification.r1.jsonl"))}

    # required-pair indices (replicates cmd_analyze)
    packed_all = C.pack_pair(a.astype(np.uint32), b.astype(np.uint32))
    order = np.argsort(packed_all, kind="stable")
    sorted_packed = packed_all[order]
    global sorted_packed_global, order_global, m_global
    sorted_packed_global = sorted_packed
    order_global = order
    m_global = m
    pair_index = {}
    for pr in PROVEN:
        key = C.pack_pair_int(pr[0], pr[1])
        idx = int(np.searchsorted(sorted_packed, np.uint64(key)))
        pair_index[pr] = int(order[idx]) if (idx < m and int(sorted_packed[idx]) == key) else -1

    a_list = a.tolist(); b_list = b.tolist()

    def analyze(edge):
        """Replicates cmd_analyze per-combo computation exactly."""
        eidx = np.nonzero(edge)[0]
        uf = C.UnionFind(n)
        for x, y in zip(a[eidx].tolist(), b[eidx].tolist()):
            uf.union(x, y)
        roots = [uf.find(i) for i in range(n)]
        comp = {}
        for i, r in enumerate(roots):
            comp.setdefault(r, []).append(i)
        groups = list(comp.values())
        multi = [g for g in groups if len(g) > 1]
        hist = {}
        for g in groups:
            bkt = size_bucket(len(g))
            hist[bkt] = hist.get(bkt, 0) + 1
        top = sorted(((len(g), g) for g in groups), key=lambda t: -t[0])[:5]
        top5 = [{"size": s, "members_head": g[:20],
                 "members_sha256": C.sha256_bytes(
                     "\n".join(str(x) for x in g).encode())}
                for s, g in top]
        split_of = [""] * n
        n_train = 0
        for g in groups:
            gkey = C.sha256_bytes("\n".join(sorted(src_sha[x] for x in g)).encode("utf-8"))
            bucket = int(gkey[:8], 16) % 100
            sp = "train" if bucket < TRAIN_BUCKET_MAX else "val"
            for x in g:
                split_of[x] = sp
            if sp == "train":
                n_train += len(g)
        n_val = n - n_train
        val_frac = n_val / n
        moved_t2v = sum(1 for i in range(n) if base_splits[i] == "train" and split_of[i] == "val")
        moved_v2t = sum(1 for i in range(n) if base_splits[i] == "val" and split_of[i] == "train")
        excl_loss = sum(len(g) - 1 for g in multi)
        largest = max((len(g) for g in groups), default=0)
        stops = {
            "giant_component_over_500": bool(largest > STOP_COMP_CAP),
            "val_loss_over_50pct_of_baseline_val": bool(moved_v2t > STOP_VAL_LOSS_FRAC * base_val),
            "total_moved_over_5pct_corpus": bool((moved_t2v + moved_v2t) > STOP_MOVED_FRAC * n),
            "exclusion_loss_over_2pct_corpus": bool(excl_loss > STOP_EXCL_LOSS_FRAC * n),
            "val_fraction_outside_band": bool(not (VAL_MIN <= val_frac <= VAL_MAX)),
        }
        req = {}
        for pr, pi in pair_index.items():
            name = f"{pr[0]}x{pr[1]}"
            req[name] = ({"in_verified_table": False, "edge": False} if pi < 0 else
                         {"in_verified_table": True, "edge": bool(edge[pi]),
                          "j": float(j[pi]), "maxcov": float(maxcov[pi]),
                          "span": int(span[pi])})
        return {
            "edges": int(eidx.size),
            "edges_by_channel": {"g1": int((edge & g1).sum()),
                                 "g2": int((edge & g2).sum()),
                                 "g3": int((edge & g3).sum())},
            "components": len(groups), "multi_doc_components": len(multi),
            "size_histogram": hist, "largest_component": largest,
            "top5_components": top5,
            "train_docs": n_train, "val_docs": n_val, "val_fraction": val_frac,
            "val_in_band": bool(VAL_MIN <= val_frac <= VAL_MAX),
            "moved_train_to_val": moved_t2v, "moved_val_to_train": moved_v2t,
            "net_val_delta": n_val - base_val,
            "exclusion_loss_keep_one_policy": excl_loss,
            "stop_flags": stops, "any_stop": any(stops.values()),
            "required_pairs": req,
            "_groups": groups,  # internal, stripped before output
        }

    def residual151(edge):
        out = {"substantive": [], "mixed": [], "boilerplate": []}
        for p in pairs151:
            i = None
            # find index via packed search
            key = C.pack_pair_int(p["a"], p["b"])
            idx = int(np.searchsorted(sorted_packed, np.uint64(key)))
            if idx < m and int(sorted_packed[idx]) == key:
                i = int(order[idx])
            is_edge = bool(edge[i]) if i is not None else False
            if not is_edge:
                out[cls151[p["rank"]]["class"]].append(p["rank"])
        return {k: {"count": len(v), "ranks": v} for k, v in out.items()}

    def strip(row):
        return {k: v for k, v in row.items() if not k.startswith("_")}

    # ---- step 1: replicate all 72 sealed rows --------------------------------
    print("replicating 72 sealed grid rows...", flush=True)
    repl_fail = []
    for srow in sealed_grid["grid"]:
        tj, tc, ts = srow["t_j"], srow["t_c"], srow["t_s"]
        edge = (j >= tj) | (maxcov >= tc) | ((span >= ts) & (span >= 0))
        row = analyze(edge)
        checks = {
            "edges": row["edges"] == srow["edges"],
            "edges_by_channel": row["edges_by_channel"] == srow["edges_by_channel"],
            "components": row["components"] == srow["components"],
            "multi_doc_components": row["multi_doc_components"] == srow["multi_doc_components"],
            "size_histogram": row["size_histogram"] == srow["size_histogram"],
            "largest_component": row["largest_component"] == srow["largest_component"],
            "top5_sizes": [t["size"] for t in row["top5_components"]] ==
                          [t["size"] for t in srow["top5_components"]],
            "top5_members_sha256": [t["members_sha256"] for t in row["top5_components"]] ==
                                   [t["members_sha256"] for t in srow["top5_components"]],
            "train_docs": row["train_docs"] == srow["train_docs"],
            "val_docs": row["val_docs"] == srow["val_docs"],
            "val_fraction": row["val_fraction"] == srow["val_fraction"],
            "moved_train_to_val": row["moved_train_to_val"] == srow["moved_train_to_val"],
            "moved_val_to_train": row["moved_val_to_train"] == srow["moved_val_to_train"],
            "net_val_delta": row["net_val_delta"] == srow["net_val_delta"],
            "exclusion_loss": row["exclusion_loss_keep_one_policy"] == srow["exclusion_loss_keep_one_policy"],
            "stop_flags": row["stop_flags"] == srow["stop_flags"],
            "any_stop": row["any_stop"] == srow["any_stop"],
            "required_pairs": row["required_pairs"] == srow["required_pairs"],
        }
        bad = [k for k, v in checks.items() if not v]
        if bad:
            repl_fail.append({"combo": [tj, tc, ts], "failed_fields": bad})
        print(f"  [{tj},{tc},{ts}] {'OK' if not bad else 'FAIL ' + str(bad)}", flush=True)
    replication_ok = not repl_fail
    print(f"replication_ok={replication_ok}", flush=True)
    if not replication_ok:
        print(json.dumps(repl_fail, indent=1))
        return 3

    # ---- step 2: off-grid threshold sweep ------------------------------------
    print("off-grid sweep...", flush=True)
    sweep = []
    for tj in (0.70, 0.75):
        for tc in (0.7532, 0.76, 0.78, 0.80, 0.82):
            for ts in (120, 130, 140, 150, 200):
                edge = (j >= tj) | (maxcov >= tc) | ((span >= ts) & (span >= 0))
                row = analyze(edge)
                res = residual151(edge)
                req_ok = all(v.get("edge") for v in row["required_pairs"].values())
                sweep.append({
                    "policy": "off_grid_threshold", "t_j": tj, "t_c": tc, "t_s": ts,
                    **strip(row), "residual151": res, "required_4of4": req_ok,
                    "admissible_strict": (not row["any_stop"]) and
                                         res["substantive"]["count"] == 0 and
                                         res["mixed"]["count"] == 0 and req_ok,
                })
                print(f"  [{tj},{tc},{ts}] edges={row['edges']} largest={row['largest_component']} "
                      f"any_stop={row['any_stop']} subRes={res['substantive']['count']} "
                      f"mixRes={res['mixed']['count']} req={req_ok}", flush=True)

    # ---- step 3: journal-aware containment channel ----------------------------
    print("journal-aware policies...", flush=True)
    mc_mask = maxcov >= 0.75
    docs_needed = np.unique(np.concatenate([a[mc_mask], b[mc_mask]])).tolist()
    jkey = {}
    jnull = 0
    for o in docs_needed:
        info = doc_journal(records[o]["path"])
        jkey[o] = info["journal_key"]
        if info["journal_key"] is None:
            jnull += 1
    same = np.array([jkey.get(x) == jkey.get(y) for x, y in zip(a_list, b_list)])
    # pairs outside the maxcov>=0.75 universe never use the C channel below
    # 0.75, so same[] is only consulted where maxcov>=0.75; default True there.
    print(f"  journal keys computed for {len(docs_needed)} docs, null keys={jnull}", flush=True)

    jaw = []
    for tc_same in (0.85, 0.90):
        for tc_cross in (0.75, 0.7532, 0.76, 0.78, 0.80):
            tj, ts = 0.70, 150
            edge = ((j >= tj) | ((span >= ts) & (span >= 0)) |
                    (same & (maxcov >= tc_same)) |
                    (~same & (maxcov >= tc_cross)))
            row = analyze(edge)
            res = residual151(edge)
            req_ok = all(v.get("edge") for v in row["required_pairs"].values())
            jaw.append({
                "policy": "journal_aware_containment",
                "t_j": tj, "t_s": ts, "t_c_same": tc_same, "t_c_cross": tc_cross,
                **strip(row), "residual151": res, "required_4of4": req_ok,
                "admissible_strict": (not row["any_stop"]) and
                                     res["substantive"]["count"] == 0 and
                                     res["mixed"]["count"] == 0 and req_ok,
            })
            print(f"  [same={tc_same},cross={tc_cross}] edges={row['edges']} "
                  f"largest={row['largest_component']} any_stop={row['any_stop']} "
                  f"subRes={res['substantive']['count']} mixRes={res['mixed']['count']} "
                  f"req={req_ok}", flush=True)

    # ---- step 4: giant-component inspection -----------------------------------
    print("giant-component inspection...", flush=True)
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
                            "etext": etext, "n": len(words),
                            "header": text[:300],
                            "journal": doc_journal(rec["path"])["journal_key"]}
        return doc_cache[o]

    inspect_md = ["# Giant-component inspection (analysis only, sealed artifacts)\n"]
    inspect_data = {}
    for (tj, tc, ts) in ((0.70, 0.75, 150), (0.70, 0.85, 150), (0.75, 0.90, 300)):
        edge = (j >= tj) | (maxcov >= tc) | ((span >= ts) & (span >= 0))
        row = analyze(edge)
        groups = row["_groups"]
        top = sorted(((len(g), g) for g in groups), key=lambda t: -t[0])[:3]
        inspect_md.append(f"\n## rule ({tj},{tc},{ts}) — top-3 components")
        comp_info = []
        for size, g in top:
            gset = set(g)
            journals = {}
            for o in g:
                jk = jkey.get(o) or doc_journal(records[o]["path"])["journal_key"]
                jkey[o] = jk
                journals[jk] = journals.get(jk, 0) + 1
            # inside edges (both endpoints in g, edge true) — iterate edge idx only
            eidx = np.nonzero(edge)[0]
            inside = [(int(a[i]), int(b[i])) for i in eidx
                      if int(a[i]) in gset and int(b[i]) in gset]
            comp_info.append({"size": size, "journals": journals,
                              "members_head": g[:25], "n_inside_edges": len(inside)})
            inspect_md.append(f"\n### component size={size} journals={journals} "
                             f"inside_edges={len(inside)}")
            inspect_md.append(f"members head: {g[:25]}")
            # word counts + headers for up to 8 deterministic members
            sample = [g[i] for i in range(0, len(g), max(1, len(g) // 8))][:8]
            for o in sample:
                d = load_doc(o)
                inspect_md.append(f"- ord {o} words={d['n']} journal={d['journal']}: "
                                  f"{d['header'][:160]!r}")
            # inside-edge excerpt samples (up to 8, evenly spaced)
            if inside:
                step = max(1, len(inside) // 8)
                for (x, y) in inside[::step][:8]:
                    dx, dy = load_doc(x), load_doc(y)
                    blocks = [bl for bl in maximal_blocks(dx["wids"], dy["wids"]) if bl[2] >= 24]
                    blocks.sort(key=lambda t: -t[2])
                    if not blocks:
                        continue
                    i0, j0, k = blocks[0]
                    ex, _ = (slice_words(dx["offsets"], dx["etext"], i0, i0 + k, cap=400, ctx=80)
                             if dx["offsets"] else (" ".join(dx["words"][i0:i0 + k])[:400], True))
                    inspect_md.append(f"  inside edge {x}x{y} topblock={k}w: {ex[:400]!r}")
        inspect_data[f"{tj},{tc},{ts}"] = comp_info
        print(f"  [{tj},{tc},{ts}] inspected top-3 (sizes {[s for s, _ in top]})", flush=True)

    # ---- step 5: illustrative keep-one deletion policy ------------------------
    print("keep-one illustrative policy...", flush=True)
    keepone = []
    for (tj, tc, ts) in ((0.70, 0.85, 150), (0.70, 0.75, 150)):
        edge = (j >= tj) | (maxcov >= tc) | ((span >= ts) & (span >= 0))
        row = analyze(edge)
        groups = row["_groups"]
        # illustrative deterministic keep rule: keep min-ordinal member
        kept = set(min(g) for g in groups)
        deleted = n - len(kept)
        split_of = [""] * n
        for g in groups:
            gkey = C.sha256_bytes("\n".join(sorted(src_sha[x] for x in g)).encode("utf-8"))
            sp = "train" if int(gkey[:8], 16) % 100 < TRAIN_BUCKET_MAX else "val"
            for x in g:
                split_of[x] = sp
        k_train = sum(1 for i in kept if split_of[i] == "train")
        k_val = len(kept) - k_train
        keepone.append({
            "rule": [tj, tc, ts], "keep_rule": "min-ordinal member per component (illustrative)",
            "docs_deleted": deleted, "kept_train": k_train, "kept_val": k_val,
            "kept_val_fraction": k_val / len(kept) if kept else 0.0,
            "excl_loss_matches_grid": deleted == row["exclusion_loss_keep_one_policy"],
        })
        print(f"  [{tj},{tc},{ts}] deleted={deleted} kept_val_frac={k_val / max(1, len(kept)):.5f}",
              flush=True)

    # ---- emit ------------------------------------------------------------------
    out = {
        "replication_of_sealed_72_rows": {"ok": replication_ok, "failures": repl_fail},
        "method": "cmd_analyze replication validated byte-exact against sealed "
                  "02-impact-grid.r1.json before any alternative measurement; "
                  "C1/C2 = 0 edges (raw distinct verified; NFC per sealed phase-1)",
        "off_grid_sweep": sweep,
        "journal_aware": jaw,
        "journal_key_notes": {"docs_computed": len(docs_needed), "null_keys": jnull,
                               "rule": "pair is same-journal iff phase-1 journal "
                                       "labels equal; null label != any label (cross)"},
        "giant_component_inspection": inspect_data,
        "keep_one_illustrative": keepone,
        "classified_151_source": "14-residual-classification.r1.jsonl",
        "disclosure": "analysis only; no assignment artifact emitted; no build",
    }
    write_0600(f"{EVID}/17-policy-analysis.r1.json",
               json.dumps(out, indent=1, sort_keys=True, default=str) + "\n")
    write_0600(f"{EVID}/18-giant-component-inspection.r1.md",
               "\n".join(inspect_md) + "\n")
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
