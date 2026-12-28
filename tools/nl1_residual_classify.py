#!/usr/bin/env python3
"""WS-B2 amendment B1/B2: finalize per-pair classifications for all 151
cross-journal residual pairs and compute, for every measured grid rule, how
many substantive pairs remain residual (non-edge).

Classification rubric (content-based, disclosed):
- boilerplate: publisher/journal apparatus (metadata headers, licenses,
  funding/acknowledgments, subject taxonomies, book advertisements) and pure
  event logistics (roll calls, attendance, schedules, treasurer reports,
  orders of business, committee appointments, social announcements).
- substantive: authored intellectual content (clinical, historical,
  argumentative, review, letters, obituaries/eulogies) AND reprinted
  primary/institutional documents (statutes, practice acts, pardons, bylaws,
  regulations, policy resolutions, memorials) — any verbatim text that is
  readable content rather than apparatus. Pairs whose shared text is
  institutional legal text are additionally flagged borderline_institutional
  so lead can re-rule them either way; counts are reported both ways.
- mixed: meaningful amounts of both.

First-pass classifications by 6 read-only leaf subagents (chunk files under
evidence root chunks/); named pairs and all borderline pairs re-inspected
directly by the amendment seat (full-context dossiers 13-*.md).

Outputs (evidence root, 0600):
  14-residual-classification.r1.jsonl   one line per pair
  15-rule-residual-analysis.r1.json     per-grid-rule substantive residual counts
"""
import json
import os

EVID = "/home/carlid/dev/m5-rig/private/pod-nl1-residual-evidence"
GRID = ("/home/carlid/dev/m5-rig/private/pod-nl1-containment-evidence"
        "/02-impact-grid.r1.json")
GRID_SHA = "8cfa275b704cb2c83614dc56b4d5c6c6ccba71bfb3d268432f8cd153384ceab4"

# rank: (class, same_article, note, borderline_institutional, full_context_by_seat)
CLS = {
 1:("boilerplate",False,"PLOS CC-public-domain license + PAGE/WHI funding acknowledgments",0,0),
 2:("boilerplate",False,"NHGRI PAGE program funding block (MEC/WHI/CALICO)",0,0),
 3:("boilerplate",False,"CC public-domain license + NCI contract funding statement",0,0),
 4:("boilerplate",False,"PLOS subject taxonomy list (front matter)",0,0),
 5:("boilerplate",False,"PLOS article-version/subjects + taxonomy furniture",0,0),
 6:("boilerplate",False,"PLOS subject taxonomy (cell biology/T cells/SIV)",0,0),
 7:("substantive",False,"clinical prose (dr hull cases, cruritis) article body reprint",0,0),
 8:("substantive",False,"3 verbatim case narratives (mercury treatment)",0,0),
 9:("substantive",False,"ergot-in-labour clinical guidance body text",0,0),
 10:("substantive",False,"iritis treatment (belladonna) reprinted in short B",0,0),
 11:("substantive",False,"calomel practice + dog experiments (methods/results)",0,0),
 12:("substantive",False,"ophthalmia treatment (nitrate of silver collyrium)",0,0),
 13:("substantive",False,"verbatim ophthalmia symptom/treatment passages, 3 blocks",0,0),
 14:("substantive",False,"operative case (saw applied, bone divided)",0,0),
 15:("substantive",False,"lithotomy debate body text",0,0),
 16:("substantive",False,"case + post-mortem (vertebrae of neck)",0,0),
 17:("substantive",False,"scrofula/iodine review commentary (Lugol)",0,0),
 18:("substantive",False,"essay argument (punishing suicide as crime)",0,0),
 19:("substantive",False,"hydatid case report (comb maker, dr duncan)",0,0),
 20:("substantive",False,"post-mortem/operative passages, 3 blocks",0,0),
 21:("substantive",False,"case report (pneumonic symptoms, bronchial glands)",0,0),
 22:("substantive",False,"governor's pardon proclamation reprinted as content",0,0),
 23:("substantive",False,"essay (suicide not a crime; solecism in legislation)",0,0),
 24:("substantive",False,"tic douloureux case narratives, 3 blocks",0,0),
 25:("substantive",False,"uterine inflammation clinical text, 3 blocks",0,0),
 26:("substantive",False,"post-mortem (polypus in heart)",0,0),
 27:("substantive",False,"college by-law suspension/removal provisions (institutional legal text)",1,0),
 28:("substantive",None,"operative case narrative (semilunar cut)",0,0),
 29:("substantive",False,"chemical methods (oily matter, pearly scales)",0,0),
 30:("substantive",False,"physiology argument (nerve of motion vs sensation), 3 blocks",0,0),
 31:("substantive",False,"case report (sinapisms, laudanum)",0,0),
 32:("substantive",False,"materia medica review (tartar emetic)",0,0),
 33:("substantive",False,"clinical signs (hysterical tenderness)",0,0),
 34:("substantive",False,"fever nosology body text",0,0),
 35:("substantive",False,"pathology prose (nervous energy)",0,0),
 36:("substantive",True,"same operation case in both docs (ten minutes)",0,0),
 37:("substantive",False,"clinical discussion (cervix uteri vs carcinoma)",0,0),
 38:("substantive",False,"clinical argument (consumptive cases), 3 blocks",0,0),
 39:("substantive",True,"same review commentary (hypochondriac hermit)",0,0),
 40:("substantive",False,"quoted essay (miseries of poverty)",0,0),
 41:("substantive",True,"same campaign narrative (chartered bodies 1827)",0,0),
 42:("substantive",False,"mesmerism cases, 3 blocks",0,0),
 43:("substantive",True,"same knee operation case in both",0,0),
 44:("substantive",False,"examination regulations (institutional legal text)",1,0),
 45:("substantive",False,"laryngitis cases (tracheotomy, limpitlaw), 3 blocks",0,0),
 46:("substantive",False,"mortality argument review commentary",0,0),
 47:("substantive",False,"phlebitis pathology, 3 blocks",0,0),
 48:("substantive",True,"same consumption cases (rode daily through winter)",0,0),
 49:("substantive",False,"surgical treatise (brain injury extraction)",0,0),
 50:("substantive",False,"pathology description (adhesions), 3 blocks",0,0),
 51:("substantive",False,"ophthalmic treatise (iris motions)",0,0),
 52:("substantive",False,"physiology argument (serpentine artery motion), 3 blocks",0,0),
 53:("boilerplate",False,"PLOS subject taxonomy (microbiology/HIV)",0,0),
 54:("boilerplate",False,"PLOS category furniture (HIV/antibodies)",0,0),
 55:("boilerplate",False,"PLOS metadata fields (article version/subjects)",0,0),
 56:("boilerplate",False,"PLOS category block shared with 5 partner docs",0,0),
 57:("boilerplate",False,"PLOS category taxonomy furniture",0,0),
 58:("boilerplate",False,"PLOS subject-list apparatus",0,0),
 59:("boilerplate",False,"PLOS metadata block, fifth partner doc",0,0),
 60:("boilerplate",False,"PLOS taxonomy (animals/vertebrates/macaque/SIV)",0,0),
 61:("boilerplate",False,"PLOS subject-area hierarchy, 234 words",0,0),
 62:("substantive",None,"clinical case narrative (livid colour), 3 blocks",0,0),
 63:("substantive",None,"review commentary (Spurzheim criticism)",0,0),
 64:("substantive",None,"body passage on geophagy (rock butter)",0,0),
 65:("substantive",None,"galvanic treatment methods (silver plate)",0,0),
 66:("substantive",None,"letter content (B C Brodie sign-off), 3 blocks",0,0),
 67:("substantive",None,"first-person case report (leg and thigh swelled)",0,0),
 68:("substantive",None,"review argument (ulcer care pressure)",0,0),
 69:("substantive",None,"methods protocol (blood analysis) reprinted in short B",0,0),
 70:("substantive",None,"same galvanic methods passage as rank 65",0,0),
 71:("substantive",None,"clinical description (ulceration epiglottis), 3 blocks",0,0),
 72:("substantive",None,"operative method (needle depth)",0,0),
 73:("substantive",None,"editorial argument (crime of mischief making); named pair 27088x59624",0,1),
 74:("boilerplate",False,"PLOS category list (same as rank 54)",0,0),
 75:("substantive",None,"article body on ward ventilation, 3 blocks",0,0),
 76:("substantive",None,"case/letter content (carbolic acid)",0,0),
 77:("substantive",None,"essay body on tobacco",0,0),
 78:("substantive",None,"pharmacology methods (iodide of potassium) in 410-word B",0,0),
 79:("substantive",True,"same article: dental education essay (Tomes); named pair 35015x51445",0,1),
 80:("substantive",True,"same article: Alveolar Abscess (Finley); named pair 35283x51229",0,1),
 81:("substantive",False,"book-review commentary (extremely far fetched)",0,0),
 82:("substantive",True,"same article: Barnum rubber-dam priority narrative",0,0),
 83:("substantive",False,"state dental practice act reprinted (institutional legal text)",1,0),
 84:("substantive",False,"clinical query (parotid case, duct of Stenson)",0,0),
 85:("substantive",True,"same article: pulp-capping technique (vulcanite)",0,0),
 86:("substantive",False,"crown-and-post technique (agate cement)",0,0),
 87:("boilerplate",False,"society meeting announcement + excursion social text (logistics)",0,0),
 88:("substantive",False,"argumentative address (national degree)",0,0),
 89:("substantive",False,"historical essay (dentistry infantile steps)",0,0),
 90:("substantive",True,"same article: unified dental/medical education essay",0,0),
 91:("substantive",False,"antisepsis essay",0,0),
 92:("substantive",True,"same article: Dr Harris obituary",0,0),
 93:("substantive",True,"same Harris obituary (B doc duplicates rank-92 B)",0,0),
 94:("substantive",True,"same letter: air cavity vs clasps (Baltimore editors)",0,0),
 95:("substantive",False,"association policy resolutions on education standards",1,0),
 96:("substantive",False,"committee report content: list of reputable colleges",1,0),
 97:("substantive",False,"memorial resolutions for Dr Homer Judd (commemorative content)",1,0),
 98:("substantive",False,"congress rules (membership, lecture limits); institutional document",1,0),
 99:("substantive",True,"same essay: sciences are the food of the mind",0,0),
 100:("substantive",True,"same article: electro-dentistry paper with discussion",0,0),
 101:("substantive",False,"essay on professional temperament (lion's heart)",0,0),
 102:("substantive",False,"Hugenschmidt experiment summary (leucocytes)",0,0),
 103:("substantive",True,"same article: galvanic-action essay (Count Rumford)",0,0),
 104:("substantive",True,"same article: root-filling technique (oil of eucalyptus)",0,0),
 105:("substantive",True,"same article: alloy/impression technique (j=0.69)",0,0),
 106:("boilerplate",False,"society business minutes: appointments, treasurer, order of business",0,0),
 107:("substantive",False,"294-word verbatim clinical argument (fillings give way); named pair 38025x45595",0,1),
 108:("substantive",False,"verbatim ethics oratory (spirit of quackery)",0,0),
 109:("substantive",False,"recorded deliberative speech (republic of dental literature)",0,0),
 110:("substantive",False,"governor's pardon proclamation reprinted (same document as rank 22)",0,0),
 111:("substantive",False,"pharmacy statute reprinted as article body (institutional legal text)",1,0),
 112:("substantive",False,"bridge-soldering method (liquid flux)",0,0),
 113:("boilerplate",False,"society meeting announcement (schedule, place, fee bill)",0,0),
 114:("substantive",False,"memorial obituary resolutions for Dr Somerby (commemorative)",0,0),
 115:("substantive",False,"operative-dentistry essay/foil technique (burnisher)",0,0),
 116:("substantive",False,"carbuncle case review (carbolic acid)",0,0),
 117:("substantive",True,"same article: diet/physiology argument (phosphate of lime)",0,0),
 118:("substantive",True,"same article: arsenic method (~86% contained)",0,0),
 119:("substantive",True,"same article: fatal-case report (bad dentistry)",0,0),
 120:("substantive",True,"same article: pregnancy-toothache case report + discussion",0,0),
 121:("substantive",True,"same article: editorial appeal (dentists of New York)",0,0),
 122:("substantive",True,"same article: surgical case report (trephined ramus); named pair 40769x47521",0,1),
 123:("substantive",False,"chloroform-safety argument, 3 blocks",0,0),
 124:("substantive",False,"association bylaws (chairman presides); institutional legal text",1,0),
 125:("mixed",True,"bylaws block (apparatus) + organizational essay argument blocks",0,0),
 126:("substantive",True,"same article: clinical diagnostic text (malarial poison)",0,0),
 127:("substantive",True,"same article: Wells-Morton priority argument",0,0),
 128:("substantive",False,"biographical sketch of Dr Hamlin (quackery unmasked)",0,0),
 129:("substantive",False,"letter content (celluloid patent infringement, Josiah Bacon)",0,0),
 130:("boilerplate",False,"meeting announcement re 1876 ADA delegates (logistics)",0,0),
 131:("substantive",False,"Ohio dental practice act sec 1 (institutional legal text)",1,0),
 132:("substantive",False,"Ohio dental practice act secs 11-15 (institutional legal text)",1,0),
 133:("substantive",True,"same article: histology method (picric acid)",0,0),
 134:("substantive",False,"long verbatim body passage (alveolar arthritis), 3 blocks",0,0),
 135:("substantive",False,"authored eulogy (Dr J R Walker), 3 blocks",0,0),
 136:("substantive",True,"same article: treatment/diet body text, 3 aligned blocks",0,0),
 137:("substantive",False,"essay passage (tobacco smoking effects)",0,0),
 138:("substantive",False,"proceedings: memorial to national association of dental examiners + policy resolutions",0,0),
 139:("substantive",False,"pediatric dentistry body text (first molar), 3 blocks",0,0),
 140:("substantive",False,"experimental body text (silver disks, pus cultures)",0,0),
 141:("substantive",True,"same report: Japanese dentistry (shikwa igaku sodan)",0,0),
 142:("substantive",True,"same article: Schleich method (muriate of cocaine)",0,0),
 143:("substantive",True,"same Schleich method passage (chloride of ethyl spray)",0,0),
 144:("substantive",True,"same article: case report (antrum), 3 aligned blocks",0,0),
 145:("substantive",True,"same article + identical byline (H E Dennett DDS Boston)",0,0),
 146:("mixed",True,"meeting report: roll call (logistics) + policy resolutions on examinations/diplomas",0,0),
 147:("substantive",True,"same article: eulogy in memoriam (Dr Samuel S White)",0,0),
 148:("substantive",False,"pharmacology commentary (iron compound)",0,0),
 149:("substantive",False,"clinical discussion (65 cases mercurol, Bellevue)",0,0),
 150:("boilerplate",False,"publisher book-notice listings/advertisements; named pair 44865x65316",0,1),
 151:("substantive",False,"actual letter content (Dr J Petrie, safe anesthesia); named pair 46858x77066",0,1),
}

NAMED = {40769: 47521, 35283: 51229, 44865: 65316, 35015: 51445,
         46858: 77066, 38025: 45595, 27088: 59624}


def write_0600(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(data)


def main():
    import hashlib
    h = hashlib.sha256(open(GRID, "rb").read()).hexdigest()
    assert h == GRID_SHA, h
    pairs = [json.loads(l) for l in open(f"{EVID}/11-cross-journal-residual-151.r1.jsonl")]
    assert len(pairs) == 151 and set(CLS) == {p["rank"] for p in pairs}

    # ---- classification artifact --------------------------------------------
    lines = []
    for p in pairs:
        cls, same, note, borderline, fullctx = CLS[p["rank"]]
        named = (p["a"], p["b"]) in {(a, b) for a, b in NAMED.items()}
        lines.append(json.dumps({
            "rank": p["rank"], "a": p["a"], "b": p["b"],
            "j": p["j"], "maxcov": p["maxcov"], "span": p["span"],
            "class": cls, "same_article": same,
            "borderline_institutional": bool(borderline),
            "named_pair": named,
            "full_context_inspected_by_seat": bool(fullctx),
            "note": note,
            "excerpt_record": "12-residual-excerpts.r1.jsonl rank %d" % p["rank"],
            "pmc_a": p["pmc_a"], "pmc_b": p["pmc_b"],
            "src_sha256_a": p["src_sha256_a"], "src_sha256_b": p["src_sha256_b"],
        }, sort_keys=True))
    write_0600(f"{EVID}/14-residual-classification.r1.jsonl", "\n".join(lines) + "\n")

    counts = {}
    for p in pairs:
        c = CLS[p["rank"]][0]
        counts[c] = counts.get(c, 0) + 1
    borderline_n = sum(1 for p in pairs if CLS[p["rank"]][3])

    # ---- per-grid-rule residual analysis --------------------------------------
    grid = json.load(open(GRID))
    rules = []
    for r in grid["grid"]:
        tj, tc, ts = r["t_j"], r["t_c"], r["t_s"]
        res_sub = res_sub_strict = res_mixed = res_bp = 0
        res_sub_pairs = []
        for p in pairs:
            edge = p["j"] >= tj or p["maxcov"] >= tc or p["span"] >= ts
            if edge:
                continue
            cls = CLS[p["rank"]][0]
            if cls == "substantive":
                res_sub += 1
                res_sub_pairs.append(p["rank"])
                if not CLS[p["rank"]][3]:
                    res_sub_strict += 1
            elif cls == "mixed":
                res_mixed += 1
            else:
                res_bp += 1
        rules.append({
            "t_j": tj, "t_c": tc, "t_s": ts,
            "edges": r["edges"], "components": r["components"],
            "largest_component": r["largest_component"],
            "val_fraction": r["val_fraction"],
            "moved_total": r["moved_train_to_val"] + r["moved_val_to_train"],
            "exclusion_loss_keep_one_hypothetical": r["exclusion_loss_keep_one_policy"],
            "any_stop_flag": r["any_stop"],
            "required_pairs_grouped": sum(1 for v in r["required_pairs"].values() if v["edge"]),
            "substantive_residual": res_sub,
            "substantive_residual_excl_borderline": res_sub_strict,
            "mixed_residual": res_mixed,
            "boilerplate_residual": res_bp,
            "substantive_residual_ranks": res_sub_pairs,
        })
    rules.sort(key=lambda x: (x["substantive_residual"], x["edges"]))

    out = {
        "classification_counts": counts,
        "borderline_institutional_count": borderline_n,
        "substantive_excl_borderline": counts.get("substantive", 0) - borderline_n,
        "named_pairs": {f"{a}x{b}": CLS[[p["rank"] for p in pairs
                                         if p["a"] == a and p["b"] == b][0]][0]
                        for a, b in NAMED.items()},
        "rubric": "boilerplate = publisher/journal apparatus + pure event logistics; "
                  "substantive = authored content + reprinted primary/institutional "
                  "documents; mixed = both. Borderline institutional-legal pairs "
                  "flagged for lead re-ruling; counts reported both ways.",
        "rules_sorted_by_substantive_residual": rules,
    }
    write_0600(f"{EVID}/15-rule-residual-analysis.r1.json",
               json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({
        "counts": counts, "borderline": borderline_n,
        "best_rules": [{k: r[k] for k in ("t_j", "t_c", "t_s", "substantive_residual",
                                          "substantive_residual_excl_borderline",
                                          "edges", "largest_component", "moved_total",
                                          "exclusion_loss_keep_one_hypothetical",
                                          "any_stop_flag", "required_pairs_grouped")}
                       for r in rules[:12]],
    }, indent=1))


if __name__ == "__main__":
    main()
