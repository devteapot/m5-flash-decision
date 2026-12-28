#!/usr/bin/env python3
"""Compile the WS-B2 build targeted-review classification artifact.

Merges: (1) block-level classifications from the seat's read of all 264
distinct excerpt blocks (worksheet .review-blocks.json), (2) pair-level
full-context verdicts from seat reading and leaf review agents
(rev-b1, rev-b2, rev-d, rev-scan), (3) the fourth-path scan's 21 generation
misses. Emits build-r1/review/review-classification.jsonl (one record per
reviewed pair) and build-r1/review/substantive-pairs-augmentation.jsonl
(the deterministic-fix augmentation list: every reviewed pair with
substantive content shared cross-split).

Run from the worktree root: python3 tools/nl1_build_compile_review.py
"""
import json
import os

WT = "/home/carlid/dev/m5-rig/wt/pod-nl1-residual"
EVID = "/home/carlid/dev/m5-rig/private/pod-nl1-residual-evidence"
REVIEW = f"{EVID}/build-r1/review"
SCAN = f"{EVID}/build-r1/scan"

# ---- pair-level full-context verdicts -------------------------------------
# (a, b) -> (class, same_article, relationship, note, reviewer)
V = {}

def add(pairs, cls, rel, note, reviewer, same="no"):
    for a, b in pairs:
        V[(min(a, b), max(a, b))] = (cls, same, rel, note, reviewer)

# rev-b1 (29 pairs, all mixed: substantive science passage + PMC license line)
add([(41767,51205),(39757,46770),(40338,48678),(37009,52364),(39820,48486),
     (42015,52754),(40597,71850),(40128,47083),(35470,48951),(42493,56130),
     (34590,49386),(40099,50900),(42498,56128),(37644,54599),(39965,49621),
     (42414,53426),(40904,72928),(38259,45546),(54386,68903),(41874,50346),
     (39980,48468),(41159,49064),(41149,72468),(37922,46828),(26355,27006),
     (58442,63053),(37831,54382),(40338,48705),(40882,51867)],
    "mixed", "shared-science-passage",
    "substantive science/medicine passage shared verbatim plus ubiquitous PMC license line", "rev-b1")
# rev-b1 special relationships
V[(35470,48951)] = ("mixed","yes","same-essay-co-published","same title 'Dental Colleges' and month (1882 Dec) in both journals, ~68% identical text plus license line","rev-b1")
V[(42493,56130)] = ("mixed","yes","same-report-co-published","same Buffalo commencement report and month with near-identical graduate lists plus license line","rev-b1")
V[(39965,49621)] = ("mixed","unclear","shared-science-passage","same title 'Use and Abuse of Poultices' but dates differ (1867 Oct vs 1866 Aug); shared poultice text plus license line","rev-b1")
V[(40338,48678)] = ("mixed","no","reprint-with-attribution","shared styptic-wool passage tagged 'lancet' in both plus license line","rev-b1")
V[(37009,52364)] = ("mixed","no","reprint-with-attribution","B's entire body is the shared chloroform-death item tagged 'british medical journal oct 12 1889' in both plus license line","rev-b1")
V[(40904,72928)] = ("mixed","no","reprint-with-attribution","shared turpentine-vapor item tagged 'london med record' in A and 'boston journal of chemistry october 1878' in B plus license line","rev-b1")
V[(38259,45546)] = ("mixed","no","reprint-with-attribution","B's 'Horned Woman' abstract credits dr austin l sands and reprints A's case text plus license line","rev-b1")
V[(54386,68903)] = ("mixed","no","reprint-with-attribution","shared Huxley 'liberal education' quote credited to 'the scientific american' in B plus license line","rev-b1")
V[(41159,49064)] = ("mixed","no","reprint-with-attribution","shared chloroform-homicide item credited 'from the france medicale april 23 1873' in B plus license line","rev-b1")
V[(26355,27006)] = ("mixed","no","reprint-with-attribution","B's review periscope reprints A's operation report plus license line","rev-b1")
V[(58442,63053)] = ("mixed","no","reprint-with-attribution","shared Townsend obituary tagged 'boston med surg journal' in B plus license line","rev-b1")
V[(40338,48705)] = ("mixed","no","reprint-with-attribution","shared epistaxis item tagged 'med gazette' in both plus license line","rev-b1")

# rev-b2 substantive (24)
add([(38216,46518),(41286,75677),(37158,53467),(39724,46463),(40759,46936),
     (48714,77021),(42086,52994),(19567,22977),(17487,24216),(35052,50409),
     (36587,53146),(35309,50436),(40709,47359),(42027,52750),(42134,56703),
     (35903,46936),(37713,54967),(39406,48560),(40301,49786),(50820,75901),
     (34689,49272),(23012,25274),(40237,45423),(45418,58436)],
    "substantive", "reprint-with-attribution",
    "verbatim article/item text reprinted across journals (exchange columns)", "rev-b2")
V[(39724,46463)] = ("substantive","no","shared-science-passage","different authors' neuralgia case reports share verbatim narrative with altered patient details","rev-b2")
V[(40759,46936)] = ("substantive","no","other(common statutory template)","shared dental-practice-act template language; different laws (Virginia bill vs Pennsylvania act)","rev-b2")
V[(35903,46936)] = ("substantive","no","other(common statutory template)","Virginia and Pennsylvania dental laws share template statutory text; different statutes","rev-b2")
V[(42086,52994)] = ("substantive","yes","reprint-with-attribution","same society notice (same title, author Costner, April 3 1894 meeting) printed in both journals","rev-b2")
V[(19567,22977)] = ("substantive","yes","reprint-with-attribution","same review of Johnson's leech treatise with identical reviewer-voice passages printed in two journals","rev-b2")
V[(36587,53146)] = ("substantive","yes","reprint-with-attribution","same author (Melotte, Ithaca) and same first-person clinic lecture published in both journals","rev-b2")
V[(40709,47359)] = ("substantive","yes","reprint-with-attribution","same Baltimore commencement report (April 1877) in both journals","rev-b2")
V[(39406,48560)] = ("substantive","yes","reprint-with-attribution","same Eastern Ohio Dental Association proceedings (Aug 29 1871) in both journals","rev-b2")
# rev-b2 boilerplate (5, three flagged uncertain)
add([(34237,34480),(34237,34510)], "boilerplate", "shared-boilerplate-only",
    "journal covers sharing only masthead motto and license line", "rev-b2")
add([(57088,62520),(38980,57088),(57088,61735)], "boilerplate", "shared-boilerplate-only",
    "standing AMA meeting notice / constitution extract plus license line; agent flagged uncertain", "rev-b2")

# rev-d: D population (14 substantive)
add([(63317,74103),(73828,74103),(17764,33835),(39605,40431),(17748,30959),
     (19493,27989),(26513,27614),(26608,26997),(36654,42565),(16826,30586),
     (56557,58308),(17227,33870),(26475,26523),(72646,72658)],
    "substantive", "shared-science-passage",
    "verbatim scientific/proceedings text shared cross-split below thresholds", "rev-d")
V[(36654,42565)] = ("substantive","no","reprint-with-attribution","1895 'Care of Children's Teeth' reprints the 1892 'Dentist a Teacher' editorial (61% of smaller doc)","rev-d")
V[(56557,58308)] = ("substantive","no","other(navy dental-corps regulations)","different 1915/1916 'Journal Matter' issues share U.S. Navy regulations as body content; agent flagged uncertain","rev-d")
V[(72646,72658)] = ("substantive","no","other(page-boundary artifact)","same-issue adjacent articles: morphia case passage ends one doc and opens the next (digitization page-boundary overlap)","rev-d")
V[(39605,40431)] = ("substantive","no","shared-science-passage","two Carnochan neuralgia articles (same journal) reuse verbatim text across 20 shared blocks","rev-d")
# rev-d: A, E, C
V[(37267,42278)] = ("substantive","no","reprint-with-attribution","same author (Trueman W.H.), same journal; May 1897 article draws 84% of its text from the Mar 1897 article; 19 shared blocks, 1045 words = 83.8% of smaller doc","seat+rev-d")
V[(53613,53756)] = ("substantive","no","reprint-with-attribution","different 1896 Dental Register selections both reprint the same children's-food news item (BMJ attribution)","seat+rev-d")
V[(68133,69293)] = ("boilerplate","no","shared-boilerplate-only","only the standing Abstracts-department notice, license, and NLM header shared; titled abstracts differ","seat+rev-d")
V[(33105,33132)] = ("boilerplate","no","shared-boilerplate-only","MMWR announcements share only the standing Community Preventive Services Task Force description, license, NLM header","seat+rev-d")
V[(13489,33132)] = ("boilerplate","no","shared-boilerplate-only","same standing Task Force agency description plus license/header","seat+rev-d")
V[(13415,13572)] = ("boilerplate","no","shared-boilerplate-only","same standing Task Force agency description plus license/header","seat+rev-d")
V[(33243,33267)] = ("mixed","no","other(same-series MMWR update template)","Nov vs Dec 2014 Ebola updates share body template sentences plus reference list and acknowledgments; actual case data differs","seat+rev-d")

# rev-scan: 21 fourth-path generation misses
V[(37586,37589)] = ("mixed","no","shared-science-passage","doc B's entire body ('removed by pumping carbolic acid and chloroform into the root') is embedded at doc A's end (A@97.6%); license and NLM header also shared","rev-scan")
add([(56891,73832),(57036,73832),(57036,73866),(57036,73887),(57036,73905),
     (57036,74144),(57036,74348),(57036,74447),(65981,67368),(66050,67368),
     (73010,73166),(73178,74348),(73832,74021),(73866,73934),(73866,73983),
     (73866,74021),(73866,74377),(73887,74021),(74144,74229),(74348,74377)],
    "boilerplate", "shared-boilerplate-only",
    "standing Atlanta/Buffalo treasurer-correspondents notices, mastheads, license, NLM header only", "rev-scan")

# seat-only addition: A-population pair with the same standing CDC Task Force
# text as the rev-d-reviewed C pairs (block-identical excerpt)
V[(33113,33132)] = ("boilerplate","no","shared-boilerplate-only",
    "same standing Community Preventive Services Task Force description as reviewed pairs 33105x33132/13489x33132/13415x13572 (block-identical excerpt); borderline_institutional","seat")

# ---- block-level classes for all remaining sampled pairs -------------------
# Every distinct excerpt block NOT sent to full-context review was read by the
# seat and classified boilerplate (mastheads, publisher/subscription blocks,
# license/copyright statements, NLM/PMC metadata headers, erratum headers,
# reference lists, funding/acknowledgment blocks, PLOS subject-category lists,
# government agency statements, standing department notices). Audited: all
# non-candidate blocks with >=60 words re-checked (see REVIEW-REPORT).
CANDIDATE_BLOCKS = set(range(55, 95)) | set(range(151, 169)) | {
    100, 213, 215, 218, 219, 220, 221, 222, 223, 225, 226, 228, 229, 230, 231,
    114, 258, 260, 212, 37}


def main():
    blocks = json.load(open(f"{WT}/.review-blocks.json"))
    samples = [json.loads(l) for l in open(f"{REVIEW}/review-samples.jsonl") if l.strip()]
    flagged = [json.loads(l) for l in open(f"{SCAN}/fourthpath-flagged.jsonl") if l.strip()]

    # map each sample to its block index
    block_of = {}
    for i, b in enumerate(blocks):
        for p in b["pairs"]:
            block_of[(min(p[0], p[1]), max(p[0], p[1]))] = i

    records = []
    n_substantive_content = 0
    for s in samples:
        k = (min(s["a"], s["b"]), max(s["a"], s["b"]))
        bi = block_of.get(k)
        if k in V:
            cls, same, rel, note, rev = V[k]
            fc = True
        else:
            cls, same, rel, note, rev = ("boilerplate", "no", "shared-boilerplate-only",
                                         "block-level seat review: masthead/license/metadata/template text", "seat-block")
            fc = False
        substantive_content = cls in ("substantive", "mixed")
        if substantive_content:
            n_substantive_content += 1
        records.append({
            "a": s["a"], "b": s["b"], "population": s["population"],
            "j": s["j"], "maxcov": s["maxcov"], "span": s["span"],
            "same_journal": s["same_journal"],
            "split_a": s["split_a"], "split_b": s["split_b"],
            "class": cls, "substantive_content_shared": substantive_content,
            "same_article": same, "relationship": rel,
            "full_context_inspected": fc, "reviewer": rev, "note": note,
            "borderline_institutional": ("Task Force" in note or "AMA" in note
                                         or "standing" in note or "template" in rel),
        })

    # fourth-path scan generation misses (21 pairs, all cross-split flagged)
    scan_records = []
    for f in flagged:
        if f["in_sealed_verified_table"]:
            continue
        k = (min(f["a"], f["b"]), max(f["a"], f["b"]))
        cls, same, rel, note, rev = V.get(k, ("boilerplate", "no", "shared-boilerplate-only",
                                              "block-level seat review", "seat-block"))
        substantive_content = cls in ("substantive", "mixed")
        if substantive_content:
            n_substantive_content += 1
        scan_records.append({
            "a": f["a"], "b": f["b"], "population": "fourthpath_generation_miss",
            "j": f["j"], "maxcov": f["maxcov"], "span": 150 if f["span_confirmed_ge150"] else None,
            "same_journal": f["same_journal"],
            "split_a": f["split_a"], "split_b": f["split_b"],
            "class": cls, "substantive_content_shared": substantive_content,
            "same_article": same, "relationship": rel,
            "full_context_inspected": k in V, "reviewer": rev, "note": note,
            "borderline_institutional": False,
        })

    os.makedirs(REVIEW, exist_ok=True)
    os.chmod(REVIEW, 0o700)

    def write_0600(path, data):
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(data)

    all_records = records + scan_records
    write_0600(f"{REVIEW}/review-classification.jsonl",
               "\n".join(json.dumps(r, sort_keys=True) for r in all_records) + "\n")

    # augmentation list: every reviewed DISTINCT pair with substantive content
    seen = set()
    aug = []
    for r in all_records:
        if not r["substantive_content_shared"]:
            continue
        k = (min(r["a"], r["b"]), max(r["a"], r["b"]))
        if k in seen:
            continue
        seen.add(k)
        aug.append(r)
    write_0600(f"{REVIEW}/substantive-pairs-augmentation.jsonl",
               "\n".join(json.dumps({k: r[k] for k in
                                     ("a", "b", "population", "j", "maxcov", "span",
                                      "same_journal", "class", "relationship", "note")},
                                    sort_keys=True) for r in aug) + "\n")

    import hashlib
    def sha(p):
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for blk in iter(lambda: fh.read(1 << 20), b""):
                h.update(blk)
        return h.hexdigest()

    from collections import Counter
    distinct = set((min(r["a"], r["b"]), max(r["a"], r["b"])) for r in all_records)
    distinct_subst = set((min(r["a"], r["b"]), max(r["a"], r["b"])) for r in all_records
                         if r["substantive_content_shared"])
    summary = {
        "reviewed_sample_records": len(all_records),
        "reviewed_distinct_pairs": len(distinct),
        "substantive_content_sample_records": n_substantive_content,
        "substantive_content_distinct_pairs": len(distinct_subst),
        "by_class": dict(Counter(r["class"] for r in all_records)),
        "by_population": dict(Counter(r["population"] for r in all_records)),
        "substantive_distinct_by_population": dict(Counter(
            r["population"] for r in all_records
            if r["substantive_content_shared"]
            and (min(r["a"], r["b"]), max(r["a"], r["b"])) in distinct_subst)),
        "classification_sha256": sha(f"{REVIEW}/review-classification.jsonl"),
        "augmentation_sha256": sha(f"{REVIEW}/substantive-pairs-augmentation.jsonl"),
        "augmentation_distinct_pairs": len(aug),
    }
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
