#!/usr/bin/env python3
"""Full-context inspection dossiers for named residual pairs (WS-B2 amendment).
Emits generous-context excerpts plus doc structure samples so a reviewer can
judge boilerplate vs substantive by content.

Usage: nl1_residual_fullcontext.py <out.md> <a>x<b> [<a>x<b> ...]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nl1_stage2_containment_common as C  # noqa: E402
from nl1_residual_excerpts import maximal_blocks, token_offsets, slice_words  # noqa: E402

EVID = "/home/carlid/dev/m5-rig/private/pod-nl1-residual-evidence"
MANIFEST = "/home/carlid/dev/m5-rig/private/pod-nl-data-pmc-v1/pmc-source-manifest.jsonl"
MANIFEST_SHA = "42bdc05924413a81e661c6d1efc4f50852de39155e55b5430a0d59e33ff60b70"
PAIRS = f"{EVID}/11-cross-journal-residual-151.r1.jsonl"

CTX = 1000
BLOCK_CAP = 6000
SAMPLE_CAP = 700


def main() -> int:
    out_path = sys.argv[1]
    want = []
    for spec in sys.argv[2:]:
        a, b = spec.split("x")
        want.append((int(a), int(b)))
    if C.sha256_file(MANIFEST) != MANIFEST_SHA:
        print("FATAL manifest pin mismatch")
        return 2
    records = [json.loads(l) for l in open(MANIFEST, encoding="utf-8") if l.strip()]
    pairs = {(p["a"], p["b"]): p for p in
             (json.loads(l) for l in open(PAIRS, encoding="utf-8") if l.strip())}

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

    md = [f"# Full-context inspection dossiers\n"]
    for (a, b) in want:
        p = pairs.get((a, b))
        if p is None:
            md.append(f"\n## {a}x{b}: NOT in the 151 cross-journal list\n")
            continue
        da, db = load_doc(a), load_doc(b)
        sa = C.shingle_ids64(da["words"])
        sb = C.shingle_ids64(db["words"])
        inter = C.intersect_count(sa, sb)
        j, cov_ab, cov_ba = C.pair_j_cov(sa.size, sb.size, inter)
        span = C.longest_span(da["P"], da["wids"], db["P"], db["wids"], C.pow_base)
        blocks = [bl for bl in maximal_blocks(da["wids"], db["wids"]) if bl[2] >= 24]
        blocks.sort(key=lambda t: -t[2])

        md.append(f"\n## pair {a}x{b} — {p['pmc_a']} x {p['pmc_b']}")
        md.append(f"sealed: j={p['j']:.6f} maxcov={p['maxcov']:.6f} span={p['span']} "
                  f"cov_ab={p['cov_ab']:.6f} cov_ba={p['cov_ba']:.6f}")
        md.append(f"reverified: j={j:.6f} maxcov={max(cov_ab, cov_ba):.6f} "
                  f"span={span} inter={inter} na={sa.size} nb={sb.size} "
                  f"match={j == p['j'] and span == p['span'] and inter == p['inter']}")
        md.append(f"journals: A=[{p['journal_key_a']}] nlm={p['nlm_journal_id_a']} "
                  f"({p['nlm_title_abbrev_a']}); B=[{p['journal_key_b']}] "
                  f"nlm={p['nlm_journal_id_b']} ({p['nlm_title_abbrev_b']})")
        md.append(f"words: A={da['n_words']} B={db['n_words']}; "
                  f"splits: {p['split_a']} x {p['split_b']}")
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
                i = int(n * frac)
                if d["offsets"]:
                    s = max(0, d["offsets"][i][0] - 100)
                    e = min(len(d["excerpt_text"]), d["offsets"][min(n - 1, i + 60)][1] + 100)
                    seg = d["excerpt_text"][s:e]
                else:
                    seg = " ".join(d["words"][i:i + 60])
                md.append(f"SAMPLE @{frac:.0%} (word {i}):\n{seg[:SAMPLE_CAP]}")

        for bi, (i, j2, k) in enumerate(blocks[:4]):
            md.append(f"\n### shared block {bi}: len={k} words, "
                      f"A@{i} ({i / max(1, da['n_words']):.1%} of A), "
                      f"B@{j2} ({j2 / max(1, db['n_words']):.1%} of B)")
            for label, d, st in (("A", da, i), ("B", db, j2)):
                if d["offsets"]:
                    seg, trunc = slice_words(d["offsets"], d["excerpt_text"],
                                             st, st + k, cap=BLOCK_CAP, ctx=CTX)
                else:
                    seg = " ".join(d["words"][st:st + k])[:BLOCK_CAP]
                    trunc = True
                md.append(f"--- block {bi} in doc {label} "
                          f"(ctx {CTX} chars each side){' [truncated]' if trunc else ''}:\n{seg}")

    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    os.chmod(out_path, 0o600)
    print(f"wrote {out_path} ({os.path.getsize(out_path)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
