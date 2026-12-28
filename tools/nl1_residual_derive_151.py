#!/usr/bin/env python3
"""WS-B2 amendment B1: derive the full 151 cross-journal high-overlap residual
pair list from SEALED phase-1 artifacts only (no candidate regeneration, no
rehash). Fail-closed on every input SHA256. Validates against every count
sealed in 07-residual-inspection.r1.json and 02-impact-grid.r1.json before
emitting anything.

Definition (phase-1, impact report section 6 / prereg section 7):
  residual        = cross-split (WS-B reference baseline assignment) verified
                    pair that is NOT an edge at the proposal
                    (J < 0.75 AND maxcov < 0.90 AND span < 300)
  high-overlap    = span >= 150 OR maxcov >= 0.75
  cross-journal   = phase-1 journal label of a != journal label of b
                    (label = "abbreviation" + next 3 normalized header words;
                    replicated in tools/nl1_residual_journal_key.py, validated
                    104/104 against sealed labels)

Outputs (evidence root, 0600):
  11-cross-journal-residual-151.r1.jsonl  full list, sorted by (a,b)
  11-derivation-validation.r1.json        every validation check + result
"""
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nl1_residual_journal_key import doc_journal  # noqa: E402

EVID = "/home/carlid/dev/m5-rig/private/pod-nl1-residual-evidence"
CONTAIN = "/home/carlid/dev/m5-rig/private/pod-nl1-containment-evidence"
MANIFEST = "/home/carlid/dev/m5-rig/private/pod-nl-data-pmc-v1/pmc-source-manifest.jsonl"
BASELINE = ("/home/carlid/dev/m5-rig/private/pod-nl1-data-resplit-evidence"
            "/groups/split-assignment.jsonl")

PINS = {
    MANIFEST: "42bdc05924413a81e661c6d1efc4f50852de39155e55b5430a0d59e33ff60b70",
    BASELINE: "8a6ba81f5386a75f13fc6b2a68d601b6a0913208095fd54075d3d2217b3eddc3",
    f"{CONTAIN}/03-verified-pairs.r1.jsonl":
        "8093295d812a9cd00472ea4a408ddace64dcaa8dd5108d446938030b173134cc",
    f"{CONTAIN}/03-verified.r1.npz":
        "384567e3ad0c89f0663d8c6ff16c492edabd4a5f5b72af09baed9209839f9ed9",
    f"{CONTAIN}/07-residual-inspection.r1.json":
        "43e9af362cba946b7e06833b80ed14ea2d7e0e209d18abb49b57391041aa9a19",
    f"{CONTAIN}/02-impact-grid.r1.json":
        "8cfa275b704cb2c83614dc56b4d5c6c6ccba71bfb3d268432f8cd153384ceab4",
}

T_J, T_C, T_S = 0.75, 0.90, 300  # the proposal under amendment review


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_0600(path: str, data: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(data)


def main() -> int:
    checks: dict[str, object] = {}

    # ---- fail-closed input pins -------------------------------------------
    for path, want in PINS.items():
        got = sha256_file(path)
        if got != want:
            print(f"FATAL pin mismatch {path}: {got} != {want}")
            return 2
    checks["input_pins"] = "all 6 SHA256 match"

    # ---- manifest + baseline ------------------------------------------------
    records = [json.loads(l) for l in open(MANIFEST, encoding="utf-8") if l.strip()]
    n_docs = len(records)
    base = [json.loads(l) for l in open(BASELINE, encoding="utf-8") if l.strip()]
    assert len(base) == n_docs == 77812, (len(base), n_docs)
    split_of = [0] * n_docs  # 0 train, 1 val
    for i, (rec, b) in enumerate(zip(records, base)):
        assert b["ordinal"] == i, (b["ordinal"], i)
        assert b["src_sha256"] == rec["sha256"], f"src sha mismatch at {i}"
        split_of[i] = 1 if b["split"] == "val" else 0
    checks["manifest_baseline_consistency"] = "77812 ordinals, src_sha256 identical"

    sealed07 = json.load(open(f"{CONTAIN}/07-residual-inspection.r1.json"))
    grid = json.load(open(f"{CONTAIN}/02-impact-grid.r1.json"))

    # ---- stream the sealed verified-pairs jsonl (primary artifact) ----------
    total = 0
    cross_split_total = 0
    residual = []          # (a, b, j, cov_ab, cov_ba, span, inter, na, nb)
    band = {  # mirrors 07 residual_breakdown
        "j": [0, 0, 0, 0],          # [0,.30) [.30,.50) [.50,.70) [.70,.75)
        "maxcov": [0, 0, 0, 0, 0],   # [0,.30) [.30,.50) [.50,.75) [.75,.90) [.90,1.01)
        "span": [0, 0, 0, 0],        # [0,63] [64,149] [150,299] [300,inf]
    }
    cross_edges = 0
    with open(f"{CONTAIN}/03-verified-pairs.r1.jsonl", "rb") as fh:
        for line in fh:
            if not line.strip():
                continue
            d = json.loads(line)
            total += 1
            a, b = d["a"], d["b"]
            if split_of[a] == split_of[b]:
                continue
            cross_split_total += 1
            j = d["j"]
            cov_ab, cov_ba = d["cov_ab"], d["cov_ba"]
            maxcov = cov_ab if cov_ab >= cov_ba else cov_ba
            span = d["span"]
            if j >= T_J or maxcov >= T_C or span >= T_S:
                cross_edges += 1
                continue
            # residual cross-split non-edge
            assert span >= 0, f"residual pair with uncomputed span: {a}x{b}"
            residual.append((a, b, j, cov_ab, cov_ba, span,
                             d["inter"], d["na"], d["nb"]))
            if j < 0.30: band["j"][0] += 1
            elif j < 0.50: band["j"][1] += 1
            elif j < 0.70: band["j"][2] += 1
            else: band["j"][3] += 1
            if maxcov < 0.30: band["maxcov"][0] += 1
            elif maxcov < 0.50: band["maxcov"][1] += 1
            elif maxcov < 0.75: band["maxcov"][2] += 1
            elif maxcov < 0.90: band["maxcov"][3] += 1
            else: band["maxcov"][4] += 1
            if span < 64: band["span"][0] += 1
            elif span < 150: band["span"][1] += 1
            elif span < 300: band["span"][2] += 1
            else: band["span"][3] += 1

    checks["total_verified_pairs"] = {"got": total, "want": 7175302,
                                      "pass": total == 7175302}
    checks["cross_split_verified"] = {
        "got": cross_split_total,
        "want": grid["anchors"]["cross_split_verified_pairs"],
        "pass": cross_split_total == grid["anchors"]["cross_split_verified_pairs"]}
    checks["cross_split_edges_at_proposal"] = {
        "got": cross_edges, "want": sealed07["cross_split_edges_at_proposal"],
        "pass": cross_edges == sealed07["cross_split_edges_at_proposal"]}
    checks["residual_cross_split_total"] = {
        "got": len(residual), "want": sealed07["residual_cross_split_total"],
        "pass": len(residual) == sealed07["residual_cross_split_total"]}

    rb = sealed07["residual_breakdown"]
    want_bands = {
        "j": [rb["j_[0.00,0.30)"], rb["j_[0.30,0.50)"], rb["j_[0.50,0.70)"],
              rb["j_[0.70,0.75)"]],
        "maxcov": [rb["maxcov_[0.00,0.30)"], rb["maxcov_[0.30,0.50)"],
                   rb["maxcov_[0.50,0.75)"], rb["maxcov_[0.75,0.90)"],
                   rb["maxcov_[0.90,1.01)"]],
        "span": [rb["span_[0,63]"], rb["span_[64,149]"], rb["span_[150,299]"],
                 rb["span_[300,inf]"]],
    }
    checks["residual_bands"] = {
        k: {"got": band[k], "want": want_bands[k], "pass": band[k] == want_bands[k]}
        for k in band}

    # ---- high-overlap residual subset ---------------------------------------
    ho = [r for r in residual if r[5] >= 150 or max(r[3], r[4]) >= 0.75]
    checks["high_overlap_residual_pairs"] = {
        "got": len(ho), "want": sealed07["high_overlap_residual_pairs"],
        "pass": len(ho) == sealed07["high_overlap_residual_pairs"]}

    # ---- journal labels for distinct docs in high-overlap residual ----------
    docs = sorted({r[0] for r in ho} | {r[1] for r in ho})
    jinfo = {}
    for o in docs:
        rec = records[o]
        info = doc_journal(rec["path"])
        pmc = os.path.basename(rec["path"])
        jinfo[o] = {**info, "pmc": pmc, "src_sha256": rec["sha256"],
                    "bytes": rec["bytes"]}

    same_j, cross_j = [], []
    for r in ho:
        (cross_j if jinfo[r[0]]["journal_key"] != jinfo[r[1]]["journal_key"]
         else same_j).append(r)
    checks["high_overlap_residual_same_journal"] = {
        "got": len(same_j), "want": sealed07["high_overlap_residual_same_journal"],
        "pass": len(same_j) == sealed07["high_overlap_residual_same_journal"]}
    checks["high_overlap_residual_cross_journal"] = {
        "got": len(cross_j), "want": sealed07["high_overlap_residual_cross_journal"],
        "pass": len(cross_j) == sealed07["high_overlap_residual_cross_journal"]}

    # ---- validate sealed examples and top lists against derived set ----------
    derived = {(r[0], r[1]): r for r in residual}
    example_checks = []
    for e in sealed07["cross_journal_residual_examples"]:
        r = derived.get((e["a"], e["b"]))
        ok = (r is not None and r[2] == e["j"] and r[5] == e["span"]
              and max(r[3], r[4]) == e["maxcov"]
              and jinfo[e["a"]]["journal_key"] == e["journal_a"]
              and jinfo[e["b"]]["journal_key"] == e["journal_b"]
              and jinfo[e["a"]]["pmc"] == e["pmc_a"]
              and jinfo[e["b"]]["pmc"] == e["pmc_b"]
              and (e["a"], e["b"]) in {(x[0], x[1]) for x in cross_j})
        example_checks.append({"pair": f"{e['a']}x{e['b']}", "pass": bool(ok)})
    checks["sealed_15_examples_reproduced"] = {
        "pass": all(c["pass"] for c in example_checks), "detail": example_checks}

    top_checks = []
    for key in ("top_residual_by_j", "top_residual_by_maxcov", "top_residual_by_span"):
        for e in sealed07[key]:
            r = derived.get((e["a"], e["b"]))
            ok = (r is not None and r[2] == e["j"] and r[5] == e["span"]
                  and max(r[3], r[4]) == e["maxcov"])
            top_checks.append({"list": key, "pair": f"{e['a']}x{e['b']}",
                               "pass": bool(ok)})
    checks["sealed_top_lists_reproduced"] = {
        "pass": all(c["pass"] for c in top_checks), "n": len(top_checks),
        "failures": [c for c in top_checks if not c["pass"]]}

    # ---- independent cross-validation against the sealed npz -----------------
    z = np.load(f"{CONTAIN}/03-verified.r1.npz")
    za, zb = z["a"], z["b"]
    zj, zcab,zcba, zspan = z["j"], z["cov_ab"], z["cov_ba"], z["span"]
    zmaxcov = np.maximum(zcab, zcba)
    zsplit = np.array(split_of, dtype=np.int8)
    zcross = zsplit[za] != zsplit[zb]
    zedge = (zj >= T_J) | (zmaxcov >= T_C) | (zspan >= T_S)
    zres = zcross & ~zedge
    zho = zres & ((zspan >= 150) | (zmaxcov >= 0.75))
    npz_counts = {
        "total": int(len(za)),
        "cross_split": int(zcross.sum()),
        "residual": int(zres.sum()),
        "high_overlap_residual": int(zho.sum()),
    }
    checks["npz_cross_validation_counts"] = {
        "got": npz_counts,
        "want": {"total": 7175302,
                 "cross_split": grid["anchors"]["cross_split_verified_pairs"],
                 "residual": sealed07["residual_cross_split_total"],
                 "high_overlap_residual": sealed07["high_overlap_residual_pairs"]},
        "pass": (npz_counts["total"] == 7175302
                 and npz_counts["cross_split"] == grid["anchors"]["cross_split_verified_pairs"]
                 and npz_counts["residual"] == sealed07["residual_cross_split_total"]
                 and npz_counts["high_overlap_residual"] == sealed07["high_overlap_residual_pairs"])}
    # per-pair metric equality npz vs jsonl for all 151 cross-journal pairs
    npz_index = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(za, zb))}
    npz_pair_ok = True
    for r in cross_j:
        i = npz_index.get((r[0], r[1]))
        if i is None or not (zj[i] == r[2] and zcab[i] == r[3] and zcba[i] == r[4]
                             and zspan[i] == r[5]):
            npz_pair_ok = False
    checks["npz_vs_jsonl_151_pair_metrics"] = {"pass": bool(npz_pair_ok)}

    # ---- emit the full 151 list ----------------------------------------------
    cross_j.sort(key=lambda r: (r[0], r[1]))
    lines = []
    for rank, r in enumerate(cross_j, 1):
        a, b, j, cov_ab, cov_ba, span, inter, na, nb = r
        ia, ib = jinfo[a], jinfo[b]
        lines.append(json.dumps({
            "rank": rank, "a": a, "b": b,
            "j": j, "cov_ab": cov_ab, "cov_ba": cov_ba,
            "maxcov": max(cov_ab, cov_ba), "span": span,
            "inter": inter, "na": na, "nb": nb,
            "journal_key_a": ia["journal_key"], "journal_key_b": ib["journal_key"],
            "nlm_journal_id_a": ia["nlm_journal_id"],
            "nlm_journal_id_b": ib["nlm_journal_id"],
            "nlm_title_abbrev_a": ia["nlm_title_abbreviation"],
            "nlm_title_abbrev_b": ib["nlm_title_abbreviation"],
            "pmc_a": ia["pmc"], "pmc_b": ib["pmc"],
            "src_sha256_a": ia["src_sha256"], "src_sha256_b": ib["src_sha256"],
            "split_a": "val" if split_of[a] else "train",
            "split_b": "val" if split_of[b] else "train",
        }, sort_keys=True))
    out_pairs = f"{EVID}/11-cross-journal-residual-151.r1.jsonl"
    write_0600(out_pairs, "\n".join(lines) + "\n")

    all_pass = all(c.get("pass", True) for c in checks.values()
                   if isinstance(c, dict))
    checks["ALL_CHECKS_PASS"] = bool(all_pass)
    checks["definition"] = {
        "residual": "cross-split (WS-B baseline) verified pair, not edge at "
                    "proposal J<0.75 AND maxcov<0.90 AND span<300",
        "high_overlap": "span>=150 OR maxcov>=0.75",
        "cross_journal": "phase-1 journal label differs (label derivation "
                         "validated 104/104 vs sealed labels)",
        "proposal": {"t_j": T_J, "t_c": T_C, "t_s": T_S},
    }
    out_val = f"{EVID}/11-derivation-validation.r1.json"
    write_0600(out_val, json.dumps(checks, indent=1, sort_keys=True) + "\n")

    print(json.dumps({"all_pass": all_pass,
                      "cross_journal": len(cross_j),
                      "same_journal": len(same_j),
                      "high_overlap": len(ho),
                      "residual": len(residual),
                      "outputs": [out_pairs, out_val],
                      "failed_checks": [k for k, c in checks.items()
                                        if isinstance(c, dict) and not c.get("pass", True)]},
                     indent=1))
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
