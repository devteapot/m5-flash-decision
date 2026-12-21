#!/usr/bin/env python3
"""
evals/od-measure/measure.py — aggregate-only tokenizer + leakage measurement
for the pinned OpenDecisions cache (Gate-B evidence, pod-data external track).

Manager-directed (lead, 2026-12-21): "aggregate-only tokenizer + leakage plan;
resolve Gate B V/T/licenses". Builds on evals/phase0 (pinned fetch, schema
facts). OpenDecisions is EVAL-ONLY: no training, no conversion, no packing.

Pre-registered conventions (frozen before execution):
- Tokenizer: verbatim prepare.py regex (TOKEN_RE, lowercase, punctuation
  split). Special IDs [PAD]=0 [UNK]=1 [CLS]=2 [SEP]=3 [DECIDE]=4.
- Layout A1 per row: [CLS] state_text [SEP] instructions [SEP]
  (option_line [SEP])*K [DECIDE]  =>  K+4 non-PAD special IDs.
  state_text = canonical JSON (sort_keys, compact separators,
  ensure_ascii=False) when state is a JSON object, else the raw string.
- option_line = "<id>: <description>" from predict_letters.py options()
  (copied verbatim; provenance hash recorded).
- V grid {162,256,512,1024,2048,4096,8192,16384,32768,65536}; top-V by
  (-count, blake2b-128 token hash) deterministic tie-break.
- T grid {256,512,1024,2048,4096,8192}; rows-over-T strict >.
- Percentiles: linear interpolation at (n-1)*p.
- Truncation policy P1 (simulated, not applied): keep instructions + all
  option lines + specials; truncate state tokens to fit T. Infeasible rows
  (non-state part alone > T) counted separately.
- Split rule: union-find co-assignment on group_key (always), exact_key
  (always), template_key (always), optionset_key (only if the option set
  appears in <= GENERIC_MAX=100 distinct groups). Component cap 5% of rows
  (abort above). Assignment h = blake2b-256(pin: salt : rep) mod 10000;
  train <8000, val <9000, else test; salt increments until each split is
  within +/-2.0 pp of 80/10/10 (max 100 salts, else abort).
- Leakage metrics: L1 exact_key in >=2 splits (must be 0), L2 group_key
  in >=2 splits (must be 0), L3 template_key in >=2 splits (must be 0),
  L4 optionset_key in >=2 splits, non-generic (must be 0) and generic
  (informational). All keys exclude outcome fields (expected, trap_answer,
  target_probs, panel, label_source).
- Output: aggregate JSON only. No raw text, token strings, row IDs, group
  IDs, or key hashes emitted. Raw-derived count maps omit cells with
  0 < count < SMALL_CELL=5. Provenance carries pin + SHA-256 of inputs.

Usage:
  python3 evals/od-measure/measure.py all [--current-vocab data/vocab.json]
  python3 evals/od-measure/measure.py measure | split
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

PHASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PHASE_DIR.parent.parent
PIN = "ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe"
CACHE_DIR = REPO_ROOT / "evals" / "phase0" / ".cache" / PIN
JSONL = CACHE_DIR / "opendecisions.jsonl"
JSONL_SHA256 = "78614972006c5e5efbbfc121ce31e15cf576ef6c0cdf24a229b33d34d2bfcda6"
PREDICT_SHA256 = "53e60b4a992cf1433e0ff5bdb4f31554f8e0431b8f5bda977ef3395255f70aa8"

# Pre-registered grids and parameters
V_GRID = [162, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
T_GRID = [256, 512, 1024, 2048, 4096, 8192]
GENERIC_MAX = 100
COMPONENT_CAP = 0.05
SPLIT_TOL_PP = 2.0
MAX_SALTS = 100
SMALL_CELL = 5
OUTCOME_FIELDS = ("expected", "trap_answer", "target_probs", "panel", "label_source")

# Verbatim prepare.py tokenizer
TOKEN_RE = re.compile(r"[a-z0-9]+|[^\sa-z0-9]")


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


def norm(s):
    return " ".join(str(s).lower().split())


def h128(s):
    return hashlib.blake2b(s.encode("utf-8"), digest_size=16).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def percentile(sorted_vals, p):
    """Linear interpolation at sorted position (n-1)*p (phase-0 convention)."""
    n = len(sorted_vals)
    if n == 0:
        return None
    if n == 1:
        return float(sorted_vals[0])
    pos = (n - 1) * p
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac)


def length_stats(vals):
    s = sorted(vals)
    return {
        "min": int(s[0]), "p50": percentile(s, 0.50), "p90": percentile(s, 0.90),
        "p95": percentile(s, 0.95), "p99": percentile(s, 0.99),
        "max": int(s[-1]), "mean": sum(vals) / len(vals),
    }


# ---------------------------------------------------------------------------
# Verbatim predict_letters.py options() (pinned file, sha256 in provenance)
# ---------------------------------------------------------------------------
def options(question):
    """Option ids and descriptions of one question, in prompt order."""
    qtype, criteria = question["type"], question["criteria"]
    if qtype == "noul":
        opts = [(key, criteria.get(key, f"The proposition is {key}."))
                for key in ("true", "false")]
    elif qtype == "choice" and isinstance(criteria, dict):
        opts = [(key, text or key) for key, text in criteria.items()]
    elif qtype == "choice":                           # a bare list of option ids
        opts = [(str(key), str(key)) for key in criteria]
    else:
        opts = [(str(i), text) for i, text in enumerate(criteria)]
    return [{"id": key, "description": f"{key}: {text}"} for key, text in opts]


def state_text(state):
    if isinstance(state, dict):
        return json.dumps(state, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False)
    return str(state)


def row_parts(row):
    """Pre-registered A1 serialization parts for one row."""
    st = state_text(row["state"])
    instr = str(row["question"]["instructions"])
    opts = options(row["question"])
    opt_lines = [o["description"] for o in opts]
    return st, instr, opt_lines, opts


def id_seq_len(row):
    st, instr, opt_lines, opts = row_parts(row)
    K = len(opts)
    n = (1 + len(tokenize(st)) + 1 + len(tokenize(instr)) + 1
         + sum(len(tokenize(line)) + 1 for line in opt_lines) + 1)
    return n, K  # includes K+4 non-PAD specials


# ---------------------------------------------------------------------------
# Streaming row iteration with hash verification
# ---------------------------------------------------------------------------
def iter_rows(path=JSONL, verify=True):
    if verify:
        actual = sha256_file(path)
        if actual != JSONL_SHA256:
            raise RuntimeError(f"pinned jsonl sha256 mismatch: {actual}")
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


# ---------------------------------------------------------------------------
# M1-M8 + license aggregates (single streaming pass)
# ---------------------------------------------------------------------------
def cmd_measure(args, rows=None):
    t0 = time.time()
    if rows is None:
        rows = iter_rows()
    token_counts = Counter()          # blake2b-128 hash -> occurrences
    total_occ = 0
    cv = None
    if args.current_vocab:
        with open(args.current_vocab) as f:
            cv = set(json.load(f).keys())
    cv_occ = 0                        # occurrences inside current vocab
    cv_oov_uniq = set()               # unique tokens outside current vocab
    all_uniq = set()
    id_lens, state_lens, instr_lens, opt_lens_all = [], [], [], []
    k_counts = Counter()
    over_t = {t: 0 for t in T_GRID}
    nonascii_occ = 0
    nonascii_rows = 0
    nonascii_len_bucket = {0: [], 1: []}
    dict_state = 0
    qtype_counts = Counter()
    qtype_k = defaultdict(Counter)
    opt_vs_label_mismatch = Counter()     # qtype -> rows
    noul_label_mismatch = 0
    score_int_expected = 0
    target_rows = 0
    target_omitted_keys = 0
    lic_counts = Counter()
    lic_qtype = defaultdict(Counter)
    trunc_need = {t: 0 for t in T_GRID}          # rows needing state truncation
    trunc_drop = {t: [] for t in T_GRID}         # state tokens dropped
    trunc_infeasible = {t: 0 for t in T_GRID}    # non-state part alone > T
    n = 0

    for row in rows:
        n += 1
        st, instr, opt_lines, opts = row_parts(row)
        K = len(opts)
        qtype = row["question"]["type"]
        qtype_counts[qtype] += 1
        qtype_k[qtype][K] += 1
        k_counts[K] += 1
        if isinstance(row["state"], dict):
            dict_state += 1

        st_toks = tokenize(st)
        instr_toks = tokenize(instr)
        opt_toks = [tokenize(line) for line in opt_lines]
        state_lens.append(len(st_toks))
        instr_lens.append(len(instr_toks))
        opt_lens_all.extend(len(t) for t in opt_toks)

        row_has_nonascii = False
        for toks in [st_toks, instr_toks] + opt_toks:
            for tok in toks:
                total_occ += 1
                token_counts[h128(tok)] += 1
                all_uniq.add(tok)
                if cv is not None:
                    if tok in cv:
                        cv_occ += 1
                    else:
                        cv_oov_uniq.add(tok)
                if len(tok) == 1 and ord(tok) > 127:
                    nonascii_occ += 1
                    row_has_nonascii = True
        if row_has_nonascii:
            nonascii_rows += 1

        total_len = (1 + len(st_toks) + 1 + len(instr_toks) + 1
                     + sum(len(t) + 1 for t in opt_toks) + 1)
        id_lens.append(total_len)
        nonascii_len_bucket[1 if row_has_nonascii else 0].append(total_len)
        for t in T_GRID:
            if total_len > t:
                over_t[t] += 1
            # P1 truncation simulation: non-state part = specials + instr + opts
            nonstate = total_len - len(st_toks)
            if nonstate > t:
                trunc_infeasible[t] += 1
            elif total_len > t:
                trunc_need[t] += 1
                trunc_drop[t].append(total_len - t)

        # M8 adapter facts
        labels = row.get("labels") or []
        if len(opts) != len(labels):
            opt_vs_label_mismatch[qtype] += 1
        if qtype == "noul":
            opt_ids = {o["id"] for o in opts}
            if set(labels) != opt_ids:
                noul_label_mismatch += 1
        if qtype == "score" and isinstance(row.get("expected"), int):
            score_int_expected += 1
        tp = row.get("target_probs")
        if isinstance(tp, dict):
            target_rows += 1
            if set(tp.keys()) != set(labels):
                target_omitted_keys += 1

        lic = (row.get("provenance") or {}).get("license", "null")
        lic_counts[lic] += 1
        lic_qtype[lic][qtype] += 1

    # M1 frequency distribution (log2 histogram over distinct tokens)
    freqs = sorted(token_counts.values(), reverse=True)
    log2_hist = Counter()
    for c in freqs:
        j = c.bit_length() - 1
        log2_hist[j] += 1

    # M2 coverage curve at V grid
    coverage = []
    cum = 0
    uniq_cum = 0
    for i, c in enumerate(freqs, start=1):
        cum += c
        uniq_cum += 1
        if i in V_GRID or i == len(freqs):
            coverage.append({
                "V": i, "occurrence_coverage": cum / total_occ,
                "occurrence_oov": 1.0 - cum / total_occ,
                "unique_coverage": uniq_cum / len(freqs),
                "unique_oov": 1.0 - uniq_cum / len(freqs),
                "vth_token_freq": c,
            })
    # ensure every grid point appears (V beyond unique count = full coverage)
    have = {c["V"] for c in coverage}
    for v in V_GRID:
        if v not in have:
            coverage.append({"V": v, "occurrence_coverage": 1.0,
                             "occurrence_oov": 0.0, "unique_coverage": 1.0,
                             "unique_oov": 0.0, "vth_token_freq": 0,
                             "note": "V exceeds unique token count"})
    coverage.sort(key=lambda c: c["V"])

    # current-vocab OOV (optional; phase-0 re-verification), computed in-pass
    current_vocab_oov = None
    if cv is not None:
        current_vocab_oov = {
            "vocab_size": len(cv),
            "occurrence_oov": 1.0 - cv_occ / total_occ,
            "unique_oov": len(cv_oov_uniq) / len(all_uniq),
        }

    def small_cell(counter):
        return {str(k): v for k, v in sorted(counter.items(), key=lambda kv: str(kv[0]))
                if v >= SMALL_CELL or v == 0}

    result = {
        "command": "measure",
        "rows": n,
        "M1_token_freq": {
            "total_occurrences": total_occ,
            "unique_tokens": len(freqs),
            "log2_freq_histogram": {str(j): log2_hist[j] for j in sorted(log2_hist)},
        },
        "M2_coverage_at_V": coverage,
        "M2_current_vocab_oov": current_vocab_oov,
        "M3_id_seq_lengths": length_stats(id_lens),
        "M3_rows_over_T": {str(t): over_t[t] for t in T_GRID},
        "M4_components": {
            "state_tokens": length_stats(state_lens),
            "instructions_tokens": length_stats(instr_lens),
            "option_tokens_aggregate": length_stats(opt_lens_all),
            "K_distribution": {str(k): k_counts[k] for k in sorted(k_counts)},
        },
        "M5_nonascii": {
            "single_char_nonascii_occurrences": nonascii_occ,
            "occurrence_fraction": nonascii_occ / total_occ,
            "rows_with_nonascii": nonascii_rows,
            "id_len_by_bucket": {str(b): length_stats(v) for b, v in
                                 nonascii_len_bucket.items() if v},
        },
        "M6_state_dict_rows": dict_state,
        "M7_truncation_policy_P1": {
            str(t): {
                "rows_needing_state_truncation": trunc_need[t],
                "fraction": trunc_need[t] / n,
                "mean_state_tokens_dropped": (sum(trunc_drop[t]) / len(trunc_drop[t])
                                              if trunc_drop[t] else 0.0),
                "infeasible_rows_nonstate_over_T": trunc_infeasible[t],
            } for t in T_GRID
        },
        "M8_adapter_facts": {
            "qtype_counts": dict(qtype_counts),
            "qtype_K": {q: {str(k): c for k, c in sorted(ks.items())}
                        for q, ks in qtype_k.items()},
            "options_vs_labels_mismatch_rows": dict(opt_vs_label_mismatch),
            "noul_label_set_vs_option_ids_mismatch_rows": noul_label_mismatch,
            "score_integer_expected_rows": score_int_expected,
            "target_probs_rows": target_rows,
            "target_probs_omitted_label_keys_rows": target_omitted_keys,
        },
        "licenses": {
            "per_item_counts": small_cell(lic_counts),
            "by_qtype": {lic: small_cell(c) for lic, c in sorted(lic_qtype.items())},
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    return result


# ---------------------------------------------------------------------------
# Leakage-safe group-aware split (pre-registered)
# ---------------------------------------------------------------------------
class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def cmd_split(args, rows=None, tol_pp=SPLIT_TOL_PP, max_salts=MAX_SALTS,
              generic_max=GENERIC_MAX, component_cap=COMPONENT_CAP):
    """Pre-registered split rule. Parameters have frozen defaults; tests may
    pass explicit values on small synthetic fixtures. The CLI never exposes
    overrides, so production runs always use the frozen constants."""
    t0 = time.time()
    if rows is None:
        rows = list(iter_rows())
    else:
        rows = list(rows)
    n = len(rows)

    group_key, exact_key, template_key, optionset_key = [], [], [], []
    for row in rows:
        st, instr, opt_lines, opts = row_parts(row)
        g = row.get("group")
        group_key.append(h128(norm(g)) if g is not None else None)
        # exact identity excludes outcome fields
        ident = {"state_text": norm(st), "instructions": norm(instr),
                 "options": [norm(l) for l in opt_lines],
                 "qtype": row["question"]["type"]}
        exact_key.append(h128(json.dumps(ident, sort_keys=True)))
        template_key.append(h128(norm(instr) + "|" + "|".join(norm(l) for l in opt_lines)))
        optionset_key.append(h128("|".join(sorted(norm(l) for l in opt_lines))))

    # generic optionsets: appear in > GENERIC_MAX distinct groups
    set_groups = defaultdict(set)
    for i in range(n):
        set_groups[optionset_key[i]].add(group_key[i] if group_key[i] else f"row{i}")
    generic_sets = {k for k, gs in set_groups.items() if len(gs) > generic_max}

    uf = UnionFind(n)
    def merge_by(keys, skip_generic=False):
        first = {}
        for i, k in enumerate(keys):
            if k is None:
                continue
            if skip_generic and k in generic_sets:
                continue
            if k in first:
                uf.union(i, first[k])
            else:
                first[k] = i
    merge_by(group_key)
    merge_by(exact_key)
    merge_by(template_key)
    merge_by(optionset_key, skip_generic=True)

    comps = defaultdict(list)
    for i in range(n):
        comps[uf.find(i)].append(i)
    cap = component_cap * n
    biggest = max(len(v) for v in comps.values())
    if biggest > cap:
        raise RuntimeError(f"component cap exceeded: biggest {biggest} > {cap}")

    # deterministic hash assignment with salt search
    reps = {root: min(members) for root, members in comps.items()}
    assignment = None
    salt_used = None
    for salt in range(max_salts + 1):
        assign = {}
        for root, rep in reps.items():
            h = int(hashlib.blake2b(
                f"{PIN}:{salt}:{rep}".encode(), digest_size=32).hexdigest(), 16) % 10000
            assign[root] = "train" if h < 8000 else ("val" if h < 9000 else "test")
        counts = Counter(assign[uf.find(i)] for i in range(n))
        ok = all(abs(counts.get(s, 0) / n * 100 - target) <= tol_pp
                 for s, target in (("train", 80.0), ("val", 10.0), ("test", 10.0)))
        if ok:
            assignment, salt_used = assign, salt
            break
    if assignment is None:
        raise RuntimeError(f"no salt satisfies split tolerance within {max_salts} tries")

    split_of = [assignment[uf.find(i)] for i in range(n)]

    def cross_split_count(keys, skip=None):
        seen = defaultdict(set)
        for i, k in enumerate(keys):
            if k is None or (skip and k in skip):
                continue
            seen[k].add(split_of[i])
        return sum(1 for k, ss in seen.items() if len(ss) >= 2)

    l1 = cross_split_count(exact_key)
    l2 = cross_split_count(group_key)
    l3 = cross_split_count(template_key)
    l4_nongeneric = cross_split_count(optionset_key, skip=generic_sets)
    l4_generic = sum(1 for k in generic_sets
                     if len({split_of[i] for i in range(n)
                             if optionset_key[i] == k}) >= 2)

    split_rows = Counter(split_of)
    split_comps = Counter(assignment[r] for r in reps)
    dup_rows = n - len(set(exact_key))

    result = {
        "command": "split",
        "rows": n,
        "components": len(comps),
        "biggest_component_rows": biggest,
        "component_cap_rows": cap,
        "generic_optionsets": len(generic_sets),
        "salt_used": salt_used,
        "split_rows": dict(split_rows),
        "split_components": dict(split_comps),
        "split_row_ratios_pct": {s: round(split_rows.get(s, 0) / n * 100, 3)
                                 for s in ("train", "val", "test")},
        "leakage_metrics": {
            "L1_exact_key_cross_split": l1,
            "L2_group_key_cross_split": l2,
            "L3_template_key_cross_split": l3,
            "L4_optionset_cross_split_nongeneric": l4_nongeneric,
            "L4_optionset_cross_split_generic_informational": l4_generic,
        },
        "duplicate_exact_rows": dup_rows,
        "grouped_rows": sum(1 for k in group_key if k is not None),
        "distinct_groups": len({k for k in group_key if k is not None}),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    return result


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def provenance(command):
    return {
        "dataset": "jgeuter/OpenDecisions",
        "pin": PIN,
        "jsonl_sha256": JSONL_SHA256,
        "predict_letters_sha256": PREDICT_SHA256,
        "measure_py_sha256": sha256_file(Path(__file__).resolve()),
        "command": command,
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version.split()[0],
        "cache_statement": "ignored local cache under evals/phase0/.cache; not published",
        "aggregate_only": True,
        "raw_text_or_ids_emitted": False,
    }


def write_json_atomic(path, obj):
    tmp = str(path) + ".part"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["measure", "split", "all"])
    ap.add_argument("--current-vocab", default=None,
                    help="optional path to current data/vocab.json for OOV re-verification")
    ap.add_argument("--out", default=str(PHASE_DIR / "results.json"))
    args = ap.parse_args()

    if not JSONL.exists():
        raise SystemExit(f"pinned cache missing: {JSONL} (run evals/phase0/phase0.py fetch)")

    out = {"provenance": provenance(args.command)}
    if args.command in ("measure", "all"):
        out["measure"] = cmd_measure(args)
        print(f"measure: rows={out['measure']['rows']} "
              f"unique_tokens={out['measure']['M1_token_freq']['unique_tokens']} "
              f"p95_len={out['measure']['M3_id_seq_lengths']['p95']}")
    if args.command in ("split", "all"):
        out["split"] = cmd_split(args)
        lm = out["split"]["leakage_metrics"]
        print(f"split: rows={out['split']['rows']} salt={out['split']['salt_used']} "
              f"L1={lm['L1_exact_key_cross_split']} L2={lm['L2_group_key_cross_split']} "
              f"L3={lm['L3_template_key_cross_split']} "
              f"L4ng={lm['L4_optionset_cross_split_nongeneric']}")
    write_json_atomic(args.out, out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
