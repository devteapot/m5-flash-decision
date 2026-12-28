#!/usr/bin/env python3
"""WS-B2 build: full-context inspection dossiers for targeted residual review
pairs (ruling item 3). Adapted from tools/nl1_residual_fullcontext.py (phase-1
named-7 dossiers); reads pairs from build-r1/review/review-samples.jsonl (or an
explicit pair list file) and journal keys from the pinned labels file.

Usage:
  python3 tools/nl1_build_fullcontext.py <out.md> [--samples] [--pairs a1xb1 a2xb2 ...]

--samples: dossier every sample in review-samples.jsonl whose record field
"content_class" is PENDING_REVIEW and whose population/metric match the
optional --only-population/--min-maxcov filters.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nl1_stage2_containment_common as C  # noqa: E402
from nl1_residual_excerpts import maximal_blocks, token_offsets, slice_words  # noqa: E402

EVID = "/home/carlid/dev/m5-rig/private/pod-nl1-residual-evidence"
BUILD = f"{EVID}/build-r1"
MANIFEST = "/home/carlid/dev/m5-rig/private/pod-nl-data-pmc-v1/pmc-source-manifest.jsonl"
MANIFEST_SHA = "42bdc05924413a81e661c6d1efc4f50852de39155e55b5430a0d59e33ff60b70"
LABELS = f"{BUILD}/journal-labels.jsonl"
LABELS_SHA = "e7cd1575c599a59f1bce8909d15b9cdd061bea64681548f14d8c44cae510b139"
SAMPLES = f"{BUILD}/review/review-samples.jsonl"

CTX = 1000
BLOCK_CAP = 6000
SAMPLE_CAP = 700


def main() -> int:
    out_path = sys.argv[1]
    args = sys.argv[2:]
    want = []
    only_pop = None
    min_maxcov = 0.0
    i = 0
    while i < len(args):
        if args[i] == "--samples":
            only_pop = "*"
        elif args[i] == "--only-population":
            i += 1
            only_pop = args[i]
        elif args[i] == "--min-maxcov":
            i += 1
            min_maxcov = float(args[i])
        elif args[i] == "--pairs":
            i += 1
            while i < len(args) and not args[i].startswith("--"):
                a, b = args[i].split("x")
                want.append((int(a), int(b)))
                i += 1
            continue
        i += 1

    for path, want_sha in ((MANIFEST, MANIFEST_SHA), (LABELS, LABELS_SHA)):
        if C.sha256_file(path) != want_sha:
            print(f"FATAL pin mismatch {path}")
            return 2
    records = [json.loads(l) for l in open(MANIFEST, encoding="utf-8") if l.strip()]
    labels = {}
    for line in open(LABELS, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            labels[r["ordinal"]] = r["journal_key"]

    meta = {}
    if only_pop:
        for line in open(SAMPLES, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if only_pop != "*" and r["population"] != only_pop:
                continue
            if r["maxcov"] < min_maxcov:
                continue
            want.append((r["a"], r["b"]))
            meta[(r["a"], r["b"])] = r

    cache: dict[int, dict] = {}

    def load_doc(o: int) -> dict:
        if o in cache:
            return cache[o]
        rec = records[o]
        text = C.doc_text(rec)
        nfc = C.nfc_normalize(text)
        words = C.words_of(nfc)
        wids = C.word_ids_of(words, {})
        P = C.prefix_hashes(wids)
        offsets, excerpt_text = token_offsets(nfc, words)
        d = {"ord": o, "rec": rec, "text": text, "words": words, "wids": wids,
             "P": P, "offsets": offsets, "excerpt_text": excerpt_text,
             "n_words": len(words)}
        cache[o] = d
        return d

    md = ["# Full-context inspection dossiers — WS-B2 build targeted review\n"]
    for (a, b) in want:
        p = meta.get((a, b), {})
        da, db = load_doc(a), load_doc(b)
        sa = C.shingle_ids64(da["words"])
        sb = C.shingle_ids64(db["words"])
        inter = C.intersect_count(sa, sb)
        j, cov_ab, cov_ba = C.pair_j_cov(sa.size, sb.size, inter)
        span = C.longest_span(da["P"], da["wids"], db["P"], db["wids"], C.pow_base)
        blocks = [bl for bl in maximal_blocks(da["wids"], db["wids"]) if bl[2] >= 24]
        blocks.sort(key=lambda t: -t[2])

        md.append(f"\n## pair {a}x{b} "
                  f"{da['rec']['path'].split('/')[-1]} x {db['rec']['path'].split('/')[-1]}")
        md.append(f"sample: pop={p.get('population')} j={p.get('j')} "
                  f"maxcov={p.get('maxcov')} span={p.get('span')} "
                  f"same={p.get('same_journal')} splits={p.get('split_a')}x{p.get('split_b')}")
        md.append(f"reverified: j={j:.6f} maxcov={max(cov_ab, cov_ba):.6f} "
                  f"span={span} inter={inter} na={sa.size} nb={sb.size}")
        md.append(f"journals: A=[{labels.get(a)}] B=[{labels.get(b)}]")
        md.append(f"words: A={da['n_words']} B={db['n_words']}")
        md.append(f"top-10 maximal blocks (len, a_start, b_start): "
                  f"{[(bl[2], bl[0], bl[1]) for bl in blocks[:10]]}")
        total_block_words = sum(bl[2] for bl in blocks)
        md.append(f"blocks>=24 words: {len(blocks)}, total block words {total_block_words} "
                  f"({100.0 * total_block_words / max(1, min(da['n_words'], db['n_words'])):.1f}% "
                  f"of smaller doc)")

        for label, d in (("A", da), ("B", db)):
            md.append(f"\n### doc {label} ord={d['ord']} {d['rec']['path'].split('/')[-1]} "
                      f"words={d['n_words']} sha={d['rec']['sha256'][:16]}…")
            md.append(f"HEADER (first 500 chars):\n{d['text'][:500]}")
            n = d["n_words"]
            for frac in (0.25, 0.5, 0.75):
                i2 = int(n * frac)
                if d["offsets"]:
                    s = max(0, d["offsets"][i2][0] - 100)
                    e = min(len(d["excerpt_text"]),
                            d["offsets"][min(n - 1, i2 + 60)][1] + 100)
                    seg = d["excerpt_text"][s:e]
                else:
                    seg = " ".join(d["words"][i2:i2 + 60])
                md.append(f"SAMPLE @{frac:.0%} (word {i2}):\n{seg[:SAMPLE_CAP]}")

        for bi, (i2, j2, k) in enumerate(blocks[:4]):
            md.append(f"\n### shared block {bi}: len={k} words, "
                      f"A@{i2} ({i2 / max(1, da['n_words']):.1%} of A), "
                      f"B@{j2} ({j2 / max(1, db['n_words']):.1%} of B)")
            for label, d, st in (("A", da, i2), ("B", db, j2)):
                if d["offsets"]:
                    seg, trunc = slice_words(d["offsets"], d["excerpt_text"],
                                             st, st + k, cap=BLOCK_CAP, ctx=CTX)
                else:
                    seg = " ".join(d["words"][st:st + k])[:BLOCK_CAP]
                    trunc = True
                md.append(f"--- block {bi} in doc {label} "
                          f"(ctx {CTX} chars each side){' [truncated]' if trunc else ''}:\n{seg}")

    fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"wrote {out_path} ({os.path.getsize(out_path)} bytes, {len(want)} pairs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
