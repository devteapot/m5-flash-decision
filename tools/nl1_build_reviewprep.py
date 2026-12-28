#!/usr/bin/env python3
"""WS-B2 build: targeted residual review prep (ruling authorized-work item 3).
Emits deterministic samples with content excerpts from every targeted residual
population (cross-split under the NEW assignment, non-edge under the adopted
policy), for content classification (boilerplate vs substantive).

Populations:
  A same-journal high-overlap (from grouping residual-high-overlap.jsonl)
  B cross-journal maxcov [0.50,0.75), span<150, J<0.70
  C J in [0.50,0.70), maxcov<0.75, span<150 (any journal)
  D span in [64,150), J<0.70, maxcov<0.75 (any journal)
  E same-journal maxcov [0.50,0.75), span<150, J<0.70
Sampling (deterministic, seed 20261228): top-40 by the population's metric
plus a seeded random sample; population counts always emitted in full.

Outputs (build-r1/review/, 0700/0600):
  review-samples.jsonl   one record per sampled pair (metrics + labels + excerpt)
  review-populations.json  population counts + sampling design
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
REVIEW = f"{BUILD}/review"
MANIFEST = "/home/carlid/dev/m5-rig/private/pod-nl-data-pmc-v1/pmc-source-manifest.jsonl"
MANIFEST_SHA = "42bdc05924413a81e661c6d1efc4f50852de39155e55b5430a0d59e33ff60b70"
VERIFIED_NPZ = ("/home/carlid/dev/m5-rig/private/pod-nl1-containment-evidence"
                "/03-verified.r1.npz")
VERIFIED_NPZ_SHA = "384567e3ad0c89f0663d8c6ff16c492edabd4a5f5b72af09baed9209839f9ed9"
LABELS = f"{BUILD}/journal-labels.jsonl"
LABELS_SHA = "e7cd1575c599a59f1bce8909d15b9cdd061bea64681548f14d8c44cae510b139"
ASSIGN = f"{GROUPS}/split-assignment.jsonl"
ASSIGN_SHA = "0114933e1ccf92c3a536d781210961dbf30d70e95355b3f2d4bbb769686290c4"

T_J, T_S, T_C_SAME, T_C_CROSS = 0.70, 150, 0.85, 0.75
SEED = 20261228
N_RANDOM = {"A_same_high_overlap": 180, "B_cross_cov_band": 160,
            "C_j_band": 110, "D_span_band": 110, "E_same_cov_band": 110}
N_TOP = 40


def write_0600(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(data)


def main():
    for path, want in ((MANIFEST, MANIFEST_SHA), (VERIFIED_NPZ, VERIFIED_NPZ_SHA),
                       (LABELS, LABELS_SHA), (ASSIGN, ASSIGN_SHA)):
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
    split_of = [x["split"] for x in assign]

    z = np.load(VERIFIED_NPZ)
    a = z["a"].astype(np.int64); b = z["b"].astype(np.int64)
    j = z["j"]; cov_ab = z["cov_ab"]; cov_ba = z["cov_ba"]
    span = z["span"].astype(np.int64)
    maxcov = np.maximum(cov_ab, cov_ba)
    a_list = a.tolist(); b_list = b.tolist()
    lab = [labels[i] for i in range(n)]
    same = np.array([(lab[x] is not None) and (lab[x] == lab[y])
                     for x, y in zip(a_list, b_list)])
    edge = ((j >= T_J) | ((span >= T_S) & (span >= 0)) |
            (same & (maxcov >= T_C_SAME)) |
            (~same & (maxcov >= T_C_CROSS)))
    cross_split = np.array([split_of[x] != split_of[y] for x, y in zip(a_list, b_list)])
    nonedge_cs = cross_split & ~edge

    pops = {
        "A_same_high_overlap": nonedge_cs & same
                               & (((span >= T_S) & (span >= 0)) | (maxcov >= 0.75)),
        "B_cross_cov_band": nonedge_cs & ~same & (maxcov >= 0.50) & (maxcov < T_C_CROSS)
                            & (span < T_S) & (j < T_J),
        "C_j_band": nonedge_cs & (j >= 0.50) & (j < T_J) & (maxcov < 0.75) & (span < T_S),
        "D_span_band": nonedge_cs & (span >= 64) & (span < T_S) & (j < T_J)
                       & (maxcov < 0.75),
        "E_same_cov_band": nonedge_cs & same & (maxcov >= 0.50) & (maxcov < 0.75)
                           & (span < T_S) & (j < T_J),
    }
    metrics = {"A_same_high_overlap": maxcov, "B_cross_cov_band": maxcov,
               "C_j_band": j, "D_span_band": span.astype(np.float64),
               "E_same_cov_band": maxcov}

    rng = np.random.default_rng(SEED)
    pop_info = {}
    sample_idx = {}
    for name, mask in pops.items():
        idx = np.nonzero(mask)[0]
        pop_info[name] = int(idx.size)
        if idx.size == 0:
            sample_idx[name] = []
            continue
        met = metrics[name]
        top = idx[np.argsort(-met[idx], kind="stable")[:N_TOP]]
        k = min(N_RANDOM[name], idx.size)
        rand = rng.choice(idx, size=k, replace=False)
        sample_idx[name] = np.concatenate([top, rand]).tolist()

    # excerpt machinery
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
        ex, _ = (slice_words(dx["offsets"], dx["etext"], i0, i0 + k, cap=450, ctx=80)
                 if dx["offsets"] else (" ".join(dx["words"][i0:i0 + k])[:450], True))
        return {"top_block_words": k, "excerpt_a": ex}

    os.makedirs(REVIEW, exist_ok=True)
    os.chmod(REVIEW, 0o700)

    lines = []
    md = ["# Targeted residual review — sample excerpts\n"]
    for name, idxs in sample_idx.items():
        md.append(f"\n# population {name} (count {pop_info[name]}, sampled {len(idxs)})")
        for i in idxs:
            x, y = a_list[i], b_list[i]
            r = {"population": name, "a": x, "b": y,
                 "a_sha256": src_sha[x], "b_sha256": src_sha[y],
                 "j": float(j[i]), "maxcov": float(maxcov[i]), "span": int(span[i]),
                 "same_journal": bool(same[i]),
                 "journal_key_a": lab[x], "journal_key_b": lab[y],
                 "split_a": split_of[x], "split_b": split_of[y],
                 "excerpt": excerpt(x, y),
                 "content_class": "PENDING_REVIEW"}
            lines.append(json.dumps(r, sort_keys=True))
            md.append(f"\n## {name} {x}x{y} j={r['j']:.4f} maxcov={r['maxcov']:.4f} "
                      f"span={r['span']} same={r['same_journal']} "
                      f"{r['split_a']}x{r['split_b']}")
            if r["excerpt"]:
                md.append(f"  block={r['excerpt']['top_block_words']}w: "
                          f"{r['excerpt']['excerpt_a']!r}")

    write_0600(f"{REVIEW}/review-samples.jsonl", "\n".join(lines) + "\n")
    write_0600(f"{REVIEW}/review-excerpts.md", "\n".join(md) + "\n")
    pop_report = {
        "schema": "nl1-build-review-populations-v1",
        "seed": SEED,
        "design": "top-40 by population metric + seeded random sample per population; "
                  "counts emitted in full",
        "populations": pop_info,
        "sample_counts": {k: len(v) for k, v in sample_idx.items()},
        "pins": {"manifest_sha256": MANIFEST_SHA, "verified_npz_sha256": VERIFIED_NPZ_SHA,
                 "labels_sha256": LABELS_SHA, "assignment_sha256": ASSIGN_SHA,
                 "producer_sha256": C.sha256_file(os.path.abspath(__file__))},
        "artifacts": {
            "review_samples_sha256": C.sha256_file(f"{REVIEW}/review-samples.jsonl"),
            "review_excerpts_sha256": C.sha256_file(f"{REVIEW}/review-excerpts.md"),
        },
    }
    write_0600(f"{REVIEW}/review-populations.json",
               json.dumps(pop_report, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"populations": pop_info,
                      "sample_counts": pop_report["sample_counts"],
                      "samples_sha256": pop_report["artifacts"]["review_samples_sha256"]},
                     indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
