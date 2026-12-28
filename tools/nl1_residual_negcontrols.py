#!/usr/bin/env python3
"""WS-B2 amendment: near-threshold negative (and positive boundary) controls
derived deterministically from SEALED artifacts only
(11-cross-journal-residual-151.r1.jsonl + 14-residual-classification.r1.jsonl
in this evidence root, themselves derived from the sealed phase-1
03-verified-pairs.r1.jsonl). No new corpus scan.

Controls are pinned to the RECOMMENDED rule (T_J=0.70, T_C=0.85, T_S=150);
the deterministic procedure is recorded so phase 2 can regenerate the same
control set for any other rule lead approves.

Output: 16-near-threshold-negative-controls.r1.json (0600)
"""
import json
import os

EVID = "/home/carlid/dev/m5-rig/private/pod-nl1-residual-evidence"
TJ, TC, TS = 0.70, 0.85, 150  # recommended rule (pending lead final ruling)


def write_0600(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(data)


def main():
    pairs = [json.loads(l) for l in open(f"{EVID}/11-cross-journal-residual-151.r1.jsonl")]
    cls = {c["rank"]: c for c in
           (json.loads(l) for l in open(f"{EVID}/14-residual-classification.r1.jsonl"))}

    def edge(p):
        return p["j"] >= TJ or p["maxcov"] >= TC or p["span"] >= TS

    def rec(p):
        return {"rank": p["rank"], "a": p["a"], "b": p["b"], "j": p["j"],
                "maxcov": p["maxcov"], "span": p["span"],
                "class": cls[p["rank"]]["class"],
                "pmc_a": p["pmc_a"], "pmc_b": p["pmc_b"],
                "src_sha256_a": p["src_sha256_a"],
                "src_sha256_b": p["src_sha256_b"]}

    # negative controls: just below each threshold on that channel AND not
    # edges via any other channel (true boundary negatives)
    neg_j = sorted([p for p in pairs if p["j"] < TJ and not edge(p)],
                   key=lambda p: -p["j"])[:5]
    neg_c = sorted([p for p in pairs if p["maxcov"] < TC and not edge(p)],
                   key=lambda p: -p["maxcov"])[:5]
    neg_s = sorted([p for p in pairs if p["span"] < TS and not edge(p)],
                   key=lambda p: -p["span"])[:5]
    # positive boundary controls: just above each threshold (must be edges)
    pos_j = sorted([p for p in pairs if p["j"] >= TJ], key=lambda p: p["j"])[:5]
    pos_c = sorted([p for p in pairs if p["maxcov"] >= TC],
                   key=lambda p: p["maxcov"])[:5]
    pos_s = sorted([p for p in pairs if p["span"] >= TS],
                   key=lambda p: p["span"])[:5]

    out = {
        "rule": {"t_j": TJ, "t_c": TC, "t_s": TS,
                 "status": "RECOMMENDED, pending lead final ruling"},
        "procedure": "from sealed 11-cross-journal-residual-151.r1.jsonl: "
                     "negatives = 5 highest-metric pairs strictly below the "
                     "channel threshold AND not edges via any other channel; "
                     "positives = 5 lowest-metric pairs at/above the channel "
                     "threshold. Deterministic; regenerate identically for any "
                     "other approved rule.",
        "negative_controls_must_not_be_edges": {
            "below_T_J": [rec(p) for p in neg_j],
            "below_T_C": [rec(p) for p in neg_c],
            "below_T_S": [rec(p) for p in neg_s],
        },
        "positive_boundary_controls_must_be_edges": {
            "at_above_T_J": [rec(p) for p in pos_j],
            "at_above_T_C": [rec(p) for p in pos_c],
            "at_above_T_S": [rec(p) for p in pos_s],
        },
        "existing_controls_unchanged": "P0-P3 required pairs, 30 synthetic "
            "positives, 20 N-real negatives, N0 (05-controls.r1.json SHA256 "
            "5deab2df7e6866355fefebef0b83cd9f5bcfef91821f3d788f2ddfad89431ec4) "
            "remain blocking unchanged.",
        "source_artifacts": {
            "11-cross-journal-residual-151.r1.jsonl": "this evidence root",
            "14-residual-classification.r1.jsonl": "this evidence root",
            "03-verified-pairs.r1.jsonl": "8093295d812a9cd00472ea4a408ddace64dcaa8dd5108d446938030b173134cc",
        },
    }
    write_0600(f"{EVID}/16-near-threshold-negative-controls.r1.json",
               json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({
        "neg_below_T_J": [(p["rank"], round(p["j"], 4)) for p in neg_j],
        "neg_below_T_C": [(p["rank"], round(p["maxcov"], 4)) for p in neg_c],
        "neg_below_T_S": [(p["rank"], p["span"]) for p in neg_s],
        "pos_at_T_J": [(p["rank"], round(p["j"], 4)) for p in pos_j],
        "pos_at_T_C": [(p["rank"], round(p["maxcov"], 4)) for p in pos_c],
        "pos_at_T_S": [(p["rank"], p["span"]) for p in pos_s],
    }, indent=1))


if __name__ == "__main__":
    main()
