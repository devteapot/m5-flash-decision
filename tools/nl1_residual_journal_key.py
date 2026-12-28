#!/usr/bin/env python3
"""Journal-key derivation for WS-B2 amendment (pod-nl1-residual).

Replicates the phase-1 journal label derivation used in
07-residual-inspection.r1.json so the full 151 cross-journal residual list can
be re-derived from sealed artifacts. Validated against every sealed example.

Hypothesis (validated below against sealed labels): normalize a prefix of the
source text with the phase-1 word regex, find the first occurrence of the word
"abbreviation" (from the "NLM Title Abbreviation:" header line), and take that
word plus the next 3 words, joined by single spaces.
"""
import json
import re
import sys

WORD_RE = re.compile(r"[a-z0-9]+")
PREFIX_BYTES = 8192


def words_of(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def journal_key_from_words(words: list[str]) -> str | None:
    for i, w in enumerate(words):
        if w == "abbreviation":
            return " ".join(words[i:i + 4])
    return None


def nlm_journal_id(text_prefix: str) -> str | None:
    m = re.search(r"NLM Journal ID:\s*([0-9A-Za-z]+)", text_prefix)
    return m.group(1) if m else None


def nlm_title_abbreviation(text_prefix: str) -> str | None:
    m = re.search(r"NLM Title Abbreviation:\s*([^\n]+)", text_prefix)
    return m.group(1).strip() if m else None


def doc_journal(path: str) -> dict:
    with open(path, "rb") as fh:
        raw = fh.read(PREFIX_BYTES)
    text = raw.decode("utf-8", errors="replace")
    words = words_of(text)
    return {
        "journal_key": journal_key_from_words(words),
        "nlm_journal_id": nlm_journal_id(text),
        "nlm_title_abbreviation": nlm_title_abbreviation(text),
    }


def main() -> int:
    manifest_path = sys.argv[1]
    sealed_path = sys.argv[2]
    records = [json.loads(l) for l in open(manifest_path, encoding="utf-8") if l.strip()]
    sealed = json.load(open(sealed_path, encoding="utf-8"))

    # collect every ordinal referenced anywhere in the sealed residual file
    ords: set[int] = set()
    expect: dict[int, str] = {}

    def note(a: int, b: int, ja: str, jb: str) -> None:
        ords.add(a); ords.add(b)
        expect[a] = ja; expect[b] = jb

    for e in sealed["cross_journal_residual_examples"]:
        note(e["a"], e["b"], e["journal_a"], e["journal_b"])
    for key in ("top_residual_by_j", "top_residual_by_maxcov", "top_residual_by_span"):
        for e in sealed[key]:
            note(e["a"], e["b"], e["journal_a"], e["journal_b"])
    for m in sealed["largest_component"]["sample_members"]:
        ords.add(m["ord"]); expect[m["ord"]] = m["journal"]

    bad = []
    for o in sorted(ords):
        rec = records[o]
        got = doc_journal(rec["path"])
        if got["journal_key"] != expect[o]:
            bad.append({"ord": o, "path": rec["path"], "expect": expect[o],
                        "got": got["journal_key"],
                        "nlm_id": got["nlm_journal_id"],
                        "nlm_abbrev": got["nlm_title_abbreviation"]})
    print(json.dumps({"checked": len(ords), "mismatches": bad}, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
