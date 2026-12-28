#!/usr/bin/env python3
"""WS-B2 amendment B1: supporting text excerpts for all 151 cross-journal
residual pairs. Re-verifies every pair's sealed metrics directly from the
SHA-pinned sources (fail-closed per file: lstat/size/sha256/UTF-8/forbidden
chars — same verify_source path as phase 1, applied only to the ~200 distinct
docs involved, NOT a corpus rehash), locates the exact longest common word
block positions, and emits excerpt records for classification.

Outputs (evidence root, 0600):
  12-residual-excerpts.r1.jsonl        machine record, one line per pair
  12-residual-excerpts-review.r1.md     human-readable rendering for review
"""
import json
import os
import re
import sys
import unicodedata

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nl1_stage2_containment_common as C  # noqa: E402

EVID = "/home/carlid/dev/m5-rig/private/pod-nl1-residual-evidence"
MANIFEST = "/home/carlid/dev/m5-rig/private/pod-nl-data-pmc-v1/pmc-source-manifest.jsonl"
MANIFEST_SHA = "42bdc05924413a81e661c6d1efc4f50852de39155e55b5430a0d59e33ff60b70"
PAIRS = f"{EVID}/11-cross-journal-residual-151.r1.jsonl"

BLOCK_MIN = 24          # record maximal blocks >= this many words
EXTRA_BLOCK_MIN = 100   # additional distinct blocks excerpted if >= this
EXCERPT_CAP = 1200      # chars of block text shown
CTX = 150               # chars of context on each side
HEADER_CAP = 350

WORD_RE = C.WORD_RE


def write_0600(path: str, data: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(data)


def maximal_blocks(w_a: np.ndarray, w_b: np.ndarray, seed: int = 5):
    """All maximal common contiguous word blocks (leftmost-anchored,
    right-extended) with positions. Exact; mirrors brute_top_blocks semantics
    but keeps (i, j, length)."""
    la, lb = w_a.size, w_b.size
    if la < seed or lb < seed:
        return []
    index: dict[bytes, list[int]] = {}
    wb = w_b.tobytes()
    wsize = w_b.dtype.itemsize
    for j in range(lb - seed + 1):
        key = wb[j * wsize:(j + seed) * wsize]
        index.setdefault(key, []).append(j)
    blocks = []
    wa = w_a.tobytes()
    for i in range(la - seed + 1):
        key = wa[i * wsize:(i + seed) * wsize]
        for j in index.get(key, ()):
            if i and j and w_a[i - 1] == w_b[j - 1]:
                continue  # not the leftmost anchor of a maximal block
            k = seed
            while i + k < la and j + k < lb and w_a[i + k] == w_b[j + k]:
                k += 1
            blocks.append((i, j, k))
    return blocks


def token_offsets(nfc_text: str, words: list[str]):
    """Char offsets (in nfc_text) for each normalized word, or None if the
    original-case token stream does not align 1:1 with the lowered stream."""
    lowered = nfc_text.lower()
    if len(lowered) != len(nfc_text):
        return None, lowered
    toks = [(m.group().lower(), m.start(), m.end())
            for m in re.finditer(WORD_RE, nfc_text)]
    if [t[0] for t in toks] != words:
        return None, lowered
    return [(t[1], t[2]) for t in toks], lowered


def slice_words(offsets, text, i0, i1, cap=EXCERPT_CAP, ctx=CTX):
    """Original-text slice covering words [i0, i1) plus context chars."""
    s = max(0, offsets[i0][0] - ctx)
    e = min(len(text), offsets[i1 - 1][1] + ctx)
    seg = text[s:e]
    truncated = False
    if len(seg) > cap + 2 * ctx:
        seg = seg[:cap] + " […]"
        truncated = True
    return seg, truncated


def main() -> int:
    if C.sha256_file(MANIFEST) != MANIFEST_SHA:
        print("FATAL manifest pin mismatch")
        return 2
    records = [json.loads(l) for l in open(MANIFEST, encoding="utf-8") if l.strip()]
    pairs = [json.loads(l) for l in open(PAIRS, encoding="utf-8") if l.strip()]
    assert len(pairs) == 151

    doc_cache: dict[int, dict] = {}

    def load_doc(o: int) -> dict:
        if o in doc_cache:
            return doc_cache[o]
        rec = records[o]
        text = C.doc_text(rec)  # fail-closed verify_source inside
        nfc = C.nfc_normalize(text)
        words = C.words_of(nfc)
        wids = C.word_ids_of(words, {})
        P = C.prefix_hashes(wids)
        offsets, excerpt_text = token_offsets(nfc, words)
        d = {
            "ord": o, "rec": rec, "text": text, "nfc": nfc, "words": words,
            "wids": wids, "P": P, "offsets": offsets,
            "excerpt_text": excerpt_text,
            "original_case": offsets is not None,
            "n_words": len(words),
            "header": text[:HEADER_CAP],
        }
        doc_cache[o] = d
        return d

    out_lines = []
    md = []
    md.append("# WS-B2 amendment — excerpt record for all 151 cross-journal "
              "residual pairs\n")
    md.append("Metrics re-verified from SHA-pinned sources; block positions "
              "are exact maximal common word blocks. `frac` = block start word "
              "index / doc word count (near 0 = front matter).\n")

    n_reverify_fail = 0
    for p in pairs:
        a, b = p["a"], p["b"]
        da, db = load_doc(a), load_doc(b)
        # ---- re-verify sealed metrics from source --------------------------
        sa = C.shingle_ids64(da["words"])
        sb = C.shingle_ids64(db["words"])
        inter = C.intersect_count(sa, sb)
        j, cov_ab, cov_ba = C.pair_j_cov(sa.size, sb.size, inter)
        span = C.longest_span(da["P"], da["wids"], db["P"], db["wids"],
                              C.pow_base)
        reverify = {
            "j": j == p["j"], "cov_ab": cov_ab == p["cov_ab"],
            "cov_ba": cov_ba == p["cov_ba"], "span": span == p["span"],
            "inter": inter == p["inter"], "na": sa.size == p["na"],
            "nb": sb.size == p["nb"],
        }
        if not all(reverify.values()):
            n_reverify_fail += 1

        # ---- maximal common blocks with positions ---------------------------
        blocks = maximal_blocks(da["wids"], db["wids"])
        blocks = [bl for bl in blocks if bl[2] >= BLOCK_MIN]
        blocks.sort(key=lambda t: -t[2])
        top5 = [bl[2] for bl in blocks[:5]]
        span_pos_ok = bool(blocks) and blocks[0][2] == p["span"]

        # excerpt the top block plus up to 2 extra distinct blocks >= 100 words
        chosen = blocks[:1]
        for bl in blocks[1:]:
            if len(chosen) >= 3:
                break
            if bl[2] >= EXTRA_BLOCK_MIN and all(
                    abs(bl[0] - c[0]) > bl[2] or abs(bl[1] - c[1]) > bl[2]
                    for c in chosen):
                chosen.append(bl)

        block_recs = []
        for (i, j2, k) in chosen:
            ea, ta = (slice_words(da["offsets"], da["excerpt_text"], i, i + k)
                      if da["offsets"] else
                      (" ".join(da["words"][i:i + k])[:EXCERPT_CAP], True))
            eb, tb = (slice_words(db["offsets"], db["excerpt_text"], j2, j2 + k)
                      if db["offsets"] else
                      (" ".join(db["words"][j2:j2 + k])[:EXCERPT_CAP], True))
            block_recs.append({
                "len_words": k,
                "a_word_start": i, "b_word_start": j2,
                "a_frac": round(i / max(1, da["n_words"]), 4),
                "b_frac": round(j2 / max(1, db["n_words"]), 4),
                "excerpt_a": ea, "excerpt_a_truncated": ta,
                "excerpt_b": eb, "excerpt_b_truncated": tb,
            })

        rec_out = {
            "rank": p["rank"], "a": a, "b": b,
            "j": p["j"], "maxcov": p["maxcov"], "span": p["span"],
            "cov_ab": p["cov_ab"], "cov_ba": p["cov_ba"],
            "journal_key_a": p["journal_key_a"],
            "journal_key_b": p["journal_key_b"],
            "nlm_journal_id_a": p["nlm_journal_id_a"],
            "nlm_journal_id_b": p["nlm_journal_id_b"],
            "pmc_a": p["pmc_a"], "pmc_b": p["pmc_b"],
            "src_sha256_a": p["src_sha256_a"],
            "src_sha256_b": p["src_sha256_b"],
            "words_a": da["n_words"], "words_b": db["n_words"],
            "split_a": p["split_a"], "split_b": p["split_b"],
            "metric_reverify": reverify,
            "top5_block_lengths": top5,
            "longest_block_matches_sealed_span": span_pos_ok,
            "blocks": block_recs,
            "header_a": da["header"], "header_b": db["header"],
            "original_case_a": da["original_case"],
            "original_case_b": db["original_case"],
        }
        out_lines.append(json.dumps(rec_out, sort_keys=True))

        # ---- human-readable rendering ----------------------------------------
        md.append(f"\n--- rank {p['rank']}: {a}x{b} "
                  f"({p['pmc_a']} x {p['pmc_b']}) ---")
        md.append(f"j={p['j']:.4f} maxcov={p['maxcov']:.4f} span={p['span']} "
                  f"words={da['n_words']}x{db['n_words']} "
                  f"split={p['split_a']}x{p['split_b']}")
        md.append(f"journals: [{p['journal_key_a']}] ({p['nlm_journal_id_a']}) "
                  f"X [{p['journal_key_b']}] ({p['nlm_journal_id_b']})")
        md.append(f"reverify={all(reverify.values())} "
                  f"top5blocks={top5} span_pos_ok={span_pos_ok}")
        for bi, br in enumerate(block_recs):
            md.append(f"  block{bi} len={br['len_words']} "
                      f"a@{br['a_word_start']}({br['a_frac']}) "
                      f"b@{br['b_word_start']}({br['b_frac']})")
            md.append(f"  A: {br['excerpt_a']}")
            md.append(f"  B: {br['excerpt_b']}")

    write_0600(f"{EVID}/12-residual-excerpts.r1.jsonl",
               "\n".join(out_lines) + "\n")
    write_0600(f"{EVID}/12-residual-excerpts-review.r1.md", "\n".join(md) + "\n")
    print(json.dumps({
        "pairs": len(pairs),
        "distinct_docs": len(doc_cache),
        "metric_reverify_failures": n_reverify_fail,
        "span_position_mismatches": sum(
            1 for l in out_lines
            if not json.loads(l)["longest_block_matches_sealed_span"]),
        "outputs": [f"{EVID}/12-residual-excerpts.r1.jsonl",
                    f"{EVID}/12-residual-excerpts-review.r1.md"],
    }, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
