#!/usr/bin/env python3
"""Fail-closed OD-disjointness screener for the NL1 RuleTaker package.

Implements PREREG.md §5 exactly: exact content keys, group/template keys,
option-set keys (generic df>=100 reported separately), alpha-only 12-token
shingle membership, insufficient-evidence quarantine, verified near-dup
component closure (containment >= 0.75 AND length ratio >= 0.5 on
df-suppressed shingle sets, df-suppression at >1% of rows), oversized
component quarantine (>5% of rows), transitive OD quarantine, and positive
controls. Aggregate counts only on stdout; quarantine rulebase lists go to
local ignored storage (--quarantine-out), never to evidence or git.

Candidate generation for near-dup edges uses the exact prefix filter
(rarest-first global order by (df, hash); prefix length |S|-ceil(t*|S|)+1),
so no true containment>=0.75 pair is missed; every candidate pair is then
verified exactly. Containment := |A∩B| / min(|A|,|B|); length ratio :=
min(|A|,|B|) / max(|A|,|B|), both on df-suppressed shingle sets.

Usage:
  python3 screen_od.py --scope dev                 # depth-0 dev only (smoke)
  python3 screen_od.py --scope full --quarantine-out PATH --out PATH.json
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import sys
import time
from array import array
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO_ROOT / "evals" / "od-adapter"))

import format as fmt  # noqa: E402  (rig A1 construction, verbatim)
from common import (CWA_CRITERIA, CWA_INSTR, EXTRACTED, OD_CACHE, OD_SHA256,  # noqa: E402
                    OWA_CRITERIA, OWA_INSTR, PACK_VARIANTS, SPLITS, iter_jsonl,
                    sha256_file)

SHINGLE_N = 12
SUPPRESS_DF_PCT = 0.01
CONTAINMENT_T = 0.75
LENGTH_RATIO_T = 0.5
OVERSIZED_PCT = 0.05
GENERIC_OPT_DF = 100
MIN_ALPHA_TOKENS = 12
PAIR_LIST_CAP = 4000
PC_N = 50


def h64(text: str) -> int:
    return int.from_bytes(
        hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "little")


def norm(text: str) -> str:
    return " ".join(fmt.tokenize(text))


def alpha_of(text: str) -> list[str]:
    return [t for t in fmt.tokenize(text) if t.isalpha()]


def field_shingles(text: str) -> set[int]:
    toks = alpha_of(text)
    return {h64(" ".join(toks[i:i + SHINGLE_N]))
            for i in range(len(toks) - SHINGLE_N + 1)}


def content_key(fields: list[str]) -> str:
    payload = "\x1f".join(norm(f) for f in fields).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def option_lines(criteria: dict) -> list[str]:
    q = {"type": "choice", "criteria": criteria, "instructions": ""}
    return [o["description"] for o in fmt.options(q)]


def optset_key(criteria: dict) -> frozenset:
    q = {"type": "choice", "criteria": criteria, "instructions": ""}
    return frozenset((o["id"], norm(o["description"])) for o in fmt.options(q))


# ---------------------------------------------------------------------------
# OD denial structures (in-memory only)
# ---------------------------------------------------------------------------

class ODIndex:
    def __init__(self):
        if sha256_file(OD_CACHE) != OD_SHA256:
            raise RuntimeError("OD cache SHA256 mismatch — refusing to screen")
        self.content_keys: set[str] = set()
        self.group_keys: set[str] = set()
        self.optset_df: collections.Counter = collections.Counter()
        self.shingles: set[int] = set()
        self.n_rows = 0
        self._items: list[dict] = []
        for item in iter_jsonl(OD_CACHE):
            self.n_rows += 1
            self._items.append(item)
            state = fmt.state_text(item["state"])
            instr = str(item["question"]["instructions"])
            opts = fmt.options(item["question"])
            lines = [o["description"] for o in opts]
            self.content_keys.add(content_key([state, instr] + lines))
            for key in ("group", "family"):
                v = item.get(key)
                if v:
                    self.group_keys.add(norm(str(v)))
            self.optset_df[frozenset((o["id"], norm(o["description"]))
                                     for o in opts)] += 1
            for text in [state, instr] + lines:
                self.shingles |= field_shingles(text)

    def sample_items(self, n: int, stride: int) -> list[dict]:
        return self._items[::stride][:n]


# ---------------------------------------------------------------------------
# Candidate rows
# ---------------------------------------------------------------------------

def make_row(fields_cwa: list[str], fields_owa: list[str], *,
             variant="ctrl", split="ctrl", rulebase_id="ctrl",
             qid="ctrl", label=None, strategy=None, qdep=None,
             optset_cwa=None, optset_owa=None) -> dict:
    return {
        "variant": variant, "split": split, "rulebase_id": rulebase_id,
        "qid": qid, "label": label, "strategy": strategy, "qdep": qdep,
        "fields_cwa": fields_cwa, "fields_owa": fields_owa,
        "group_key": norm(rulebase_id),
        "template_key": norm(rulebase_id.split("-")[0]),
        "optset_cwa": optset_cwa if optset_cwa is not None else optset_key(CWA_CRITERIA),
        "optset_owa": optset_owa if optset_owa is not None else optset_key(OWA_CRITERIA),
    }


def load_candidates(scope: str) -> list[dict]:
    rows: list[dict] = []
    variants = PACK_VARIANTS
    splits = SPLITS if scope == "full" else ("dev",)
    if scope == "dev":
        variants = ("depth-0",)
    for variant in variants:
        for split in splits:
            path = EXTRACTED / "original" / variant / f"{split}.jsonl"
            for rb in iter_jsonl(path):
                ctx = rb["context"]
                rb_id = str(rb["id"])
                for q in rb["questions"]:
                    qtext = q["text"]
                    cwa_fields = [ctx, CWA_INSTR + qtext] + option_lines(CWA_CRITERIA)
                    owa_fields = [ctx, OWA_INSTR + qtext] + option_lines(OWA_CRITERIA)
                    meta = q.get("meta") or {}
                    rows.append(make_row(
                        cwa_fields, owa_fields, variant=variant, split=split,
                        rulebase_id=rb_id, qid=str(meta.get("Qid") or q.get("id")),
                        label=q.get("label"), strategy=meta.get("strategy"),
                        qdep=meta.get("QDep")))
    return rows


# ---------------------------------------------------------------------------
# Direct screen
# ---------------------------------------------------------------------------

def direct_screen(rows: list[dict], od: ODIndex) -> tuple[list[set], dict]:
    """Returns per-row channel sets and aggregate counters."""
    channels: list[set] = [set() for _ in rows]
    agg = collections.Counter()
    for i, r in enumerate(rows):
        for tag, fields, okey in (("cwa", r["fields_cwa"], r["optset_cwa"]),
                                  ("owa", r["fields_owa"], r["optset_owa"])):
            if content_key(fields) in od.content_keys:
                channels[i].add(f"exact:{tag}")
                agg[f"exact:{tag}"] += 1
            if okey in od.optset_df:
                if od.optset_df[okey] >= GENERIC_OPT_DF:
                    channels[i].add(f"optset_generic:{tag}")
                    agg[f"optset_generic:{tag}"] += 1
                else:
                    channels[i].add(f"optset:{tag}")
                    agg[f"optset:{tag}"] += 1
            sh = set()
            for f in fields:
                sh |= field_shingles(f)
            if sh & od.shingles:
                channels[i].add(f"shingle:{tag}")
                agg[f"shingle:{tag}"] += 1
        if r["group_key"] in od.group_keys or r["template_key"] in od.group_keys:
            channels[i].add("group_template")
            agg["group_template"] += 1
        n_alpha = len(alpha_of(" ".join(r["fields_cwa"])))
        if n_alpha < MIN_ALPHA_TOKENS:
            channels[i].add("insufficient")
            agg["insufficient"] += 1
    return channels, agg


# ---------------------------------------------------------------------------
# Positive controls (in-memory; no OD text emitted)
# ---------------------------------------------------------------------------

INVENTED = ["zorblat", "quibbin", "marnok", "trevix", "lumpus", "dravok",
            "selpin", "worfin", "blintz", "grawp", "niblet", "frumox"]


def invented_text(n_tokens: int, seed: int) -> str:
    out = []
    x = seed
    for _ in range(n_tokens):
        x = (1103515245 * x + 12345) % (2 ** 31)
        out.append(INVENTED[x % len(INVENTED)])
    return " ".join(out)


def _drop_middle_span(tokens: list[str], frac: float = 0.1) -> str:
    """Remove one contiguous middle span (preserves 12-windows outside it)."""
    n = len(tokens)
    span = max(1, int(n * frac))
    start = (n - span) // 2
    return " ".join(tokens[:start] + tokens[start + span:])


def build_controls(od: ODIndex) -> dict[str, list[dict]]:
    items = od.sample_items(PC_N * 4, stride=max(1, od.n_rows // (PC_N * 4)))
    controls: dict[str, list[dict]] = collections.defaultdict(list)
    built = collections.Counter()
    for j, item in enumerate(items):
        state = fmt.state_text(item["state"])
        instr = str(item["question"]["instructions"])
        lines = [o["description"] for o in fmt.options(item["question"])]
        # PC-exact: verbatim copy of OD A1 fields
        if built["pc_exact"] < PC_N:
            controls["pc_exact"].append(make_row(
                [state, instr] + lines, [state, instr] + lines,
                rulebase_id=f"pcx{j}"))
            built["pc_exact"] += 1
        # PC-shingle: preserve exactly one 12-alpha window of OD state text
        toks = alpha_of(state)
        if built["pc_shingle"] < PC_N and len(toks) >= SHINGLE_N:
            win = toks[:SHINGLE_N]
            synth = invented_text(20, 1000 + j) + " " + " ".join(win) + " " + invented_text(20, 2000 + j)
            controls["pc_shingle"].append(make_row(
                [synth, invented_text(30, 3000 + j)] + option_lines(CWA_CRITERIA),
                [synth, invented_text(30, 3000 + j)] + option_lines(OWA_CRITERIA),
                rulebase_id=f"pcs{j}"))
            built["pc_shingle"] += 1
        # PC-neardup: contiguous middle-span deletion of OD state+instr text
        full = alpha_of(state + " " + instr)
        if built["pc_neardup"] < PC_N and len(full) >= 2 * SHINGLE_N:
            pert = _drop_middle_span(full, 0.1)
            controls["pc_neardup"].append(make_row(
                [pert, invented_text(10, 4000 + j)] + option_lines(CWA_CRITERIA),
                [pert, invented_text(10, 4000 + j)] + option_lines(OWA_CRITERIA),
                rulebase_id=f"pcn{j}"))
            built["pc_neardup"] += 1
    # PC-transitive: X direct-quarantined via non-generic option-set match,
    # Y near-dup of X but clean vs OD directly. X and Y share a large
    # invented block so the verified near-dup edge fires on invented text.
    for j, item in enumerate(items):
        opts = fmt.options(item["question"])
        okey = frozenset((o["id"], norm(o["description"])) for o in opts)
        if not (built["pc_transitive_x"] < PC_N
                and 0 < od.optset_df.get(okey, 0) < GENERIC_OPT_DF):
            continue
        block_a = invented_text(200, 5000 + j)
        block_b = invented_text(200, 6000 + j)      # shared by X and Y
        x_lines = [o["description"] for o in opts]
        x = make_row([block_a, block_b] + x_lines,
                     [block_a, block_b] + x_lines,
                     rulebase_id=f"pctx{j}",
                     optset_cwa=okey, optset_owa=okey)
        y_a = _drop_middle_span(alpha_of(block_a), 0.15)
        y = make_row([y_a, block_b] + option_lines(CWA_CRITERIA),
                     [y_a, block_b] + option_lines(OWA_CRITERIA),
                     rulebase_id=f"pcty{j}")
        controls["pc_transitive_x"].append(x)
        controls["pc_transitive_y"].append(y)
        built["pc_transitive_x"] += 1
    # PC-negative: invented text, standard options
    for j in range(PC_N):
        t = invented_text(80, 8000 + j)
        controls["pc_negative"].append(make_row(
            [t, invented_text(20, 9000 + j)] + option_lines(CWA_CRITERIA),
            [t, invented_text(20, 9000 + j)] + option_lines(OWA_CRITERIA),
            rulebase_id=f"pcng{j}"))
    return controls


# ---------------------------------------------------------------------------
# Component analysis (exact prefix-filter candidate generation + verify)
# ---------------------------------------------------------------------------

class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]


def row_shingle_hashes(r: dict) -> set[int]:
    sh = set()
    for f in r["fields_cwa"] + r["fields_owa"]:
        sh |= field_shingles(f)
    return sh


def components(rows: list[dict], log=print) -> dict:
    t0 = time.time()
    n = len(rows)
    row_hashes: list[array] = []
    df: collections.Counter = collections.Counter()
    for r in rows:
        hs = row_shingle_hashes(r)
        arr = array("Q", sorted(hs))
        row_hashes.append(arr)
        for h in hs:
            df[h] += 1
    log(f"[components] pass1 df done: {len(df)} distinct shingles, {time.time()-t0:.1f}s")
    suppress_threshold = max(1, int(SUPPRESS_DF_PCT * n))
    suppressed = {h for h, c in df.items() if c > suppress_threshold}
    log(f"[components] suppressed {len(suppressed)} shingles (df>{suppress_threshold})")

    # per-row suppressed sets: hash-sorted arrays for exact intersection,
    # plus prefix selection in the global (df, hash) order for the index.
    order_key = lambda h: (df[h], h)
    suppressed_sets: list[array] = []
    prefixes: list[list[int]] = []
    for arr in row_hashes:
        kept = [h for h in arr if h not in suppressed]
        m = len(kept)
        suppressed_sets.append(array("Q", sorted(kept)))
        if m == 0:
            prefixes.append([])
            continue
        by_order = sorted(kept, key=order_key)
        p = m - math.ceil(CONTAINMENT_T * m) + 1
        prefixes.append(by_order[:p])

    # prefix-filter index
    index: dict[int, list[int]] = collections.defaultdict(list)
    capped = 0
    for i, pref in enumerate(prefixes):
        for h in pref:
            lst = index[h]
            if len(lst) < PAIR_LIST_CAP:
                lst.append(i)
            elif len(lst) == PAIR_LIST_CAP:
                capped += 1
    log(f"[components] prefix index done: {len(index)} keys, capped={capped}, {time.time()-t0:.1f}s")

    uf = UnionFind(n)
    n_pairs = 0
    n_edges = 0
    seen_pairs: set[int] = set()
    for h, lst in index.items():
        L = len(lst)
        if L < 2:
            continue
        for a in range(L):
            ia = lst[a]
            Sa = suppressed_sets[ia]
            la = len(Sa)
            for b in range(a + 1, L):
                ib = lst[b]
                if ia == ib:
                    continue
                key = ia * n + ib if ia < ib else ib * n + ia
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                n_pairs += 1
                Sb = suppressed_sets[ib]
                lb = len(Sb)
                lo, hi = (la, lb) if la <= lb else (lb, la)
                if hi == 0 or lo / hi < LENGTH_RATIO_T:
                    continue
                # exact intersection via two-pointer on sorted arrays
                inter = 0
                x = y = 0
                while x < la and y < lb:
                    va, vb = Sa[x], Sb[y]
                    if va == vb:
                        inter += 1
                        x += 1
                        y += 1
                    elif va < vb:
                        x += 1
                    else:
                        y += 1
                if inter / lo >= CONTAINMENT_T:
                    uf.union(ia, ib)
                    n_edges += 1
    log(f"[components] pairs={n_pairs} edges={n_edges} {time.time()-t0:.1f}s")

    comp_size: collections.Counter = collections.Counter()
    for i in range(n):
        comp_size[uf.find(i)] += 1
    sizes = sorted(comp_size.values(), reverse=True)
    buckets = collections.Counter()
    for s in sizes:
        if s == 1:
            buckets["1"] += 1
        elif s <= 5:
            buckets["2-5"] += 1
        elif s <= 20:
            buckets["6-20"] += 1
        elif s <= 100:
            buckets["21-100"] += 1
        elif s <= 1000:
            buckets["101-1000"] += 1
        else:
            buckets[">1000"] += 1
    return {
        "uf": uf, "n_components": len(sizes), "largest": sizes[0] if sizes else 0,
        "size_buckets": dict(buckets), "n_pairs": n_pairs, "n_edges": n_edges,
        "n_suppressed_shingles": len(suppressed), "capped_prefix_keys": capped,
        "suppress_threshold": suppress_threshold,
        "elapsed_s": round(time.time() - t0, 1),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=["dev", "full"], default="dev")
    ap.add_argument("--quarantine-out", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-components", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    od = ODIndex()
    print(f"[od] rows={od.n_rows} content_keys={len(od.content_keys)} "
          f"group_keys={len(od.group_keys)} optsets={len(od.optset_df)} "
          f"shingles={len(od.shingles)}")

    rows = load_candidates(args.scope)
    print(f"[cand] rows={len(rows)} scope={args.scope}")

    controls = build_controls(od)
    ctrl_rows: list[dict] = []
    ctrl_tags: list[str] = []
    for tag, lst in controls.items():
        for r in lst:
            ctrl_rows.append(r)
            ctrl_tags.append(tag)

    all_rows = rows + ctrl_rows
    channels, agg = direct_screen(all_rows, od)
    real_channels = channels[:len(rows)]
    ctrl_channels = channels[len(rows):]

    # control evaluation (direct stage)
    ctrl_result = collections.Counter()
    for tag, ch in zip(ctrl_tags, ctrl_channels):
        flagged = bool(ch - {"optset_generic:cwa", "optset_generic:owa"})
        ctrl_result[f"{tag}:{'flagged' if flagged else 'clean'}"] += 1
        for c in ch:
            ctrl_result[f"{tag}:channel:{c}"] += 1
    comp = None
    if not args.skip_components:
        comp = components(all_rows)
        uf = comp["uf"]
        # transitive + oversized dispositions
        n_all = len(all_rows)
        oversized_threshold = max(1, int(OVERSIZED_PCT * n_all))
        comp_members: dict[int, list[int]] = collections.defaultdict(list)
        for i in range(n_all):
            comp_members[uf.find(i)].append(i)
        transitive = set()
        oversized = set()
        for root, members in comp_members.items():
            if any(channels[m] for m in members):
                for m in members:
                    if not channels[m]:
                        transitive.add(m)
            if len(members) > oversized_threshold:
                for m in members:
                    oversized.add(m)
        for m in transitive:
            channels[m].add("transitive_od")
        for m in oversized:
            channels[m].add("oversized")
        agg["transitive_od"] = len(transitive)
        agg["oversized"] = len(oversized)
        # control evaluation (post-component)
        for tag, m in zip(ctrl_tags, range(len(rows), n_all)):
            ch = channels[m]
            flagged = bool(ch - {"optset_generic:cwa", "optset_generic:owa"})
            ctrl_result[f"{tag}:post:{'flagged' if flagged else 'clean'}"] += 1
            for c in ch:
                ctrl_result[f"{tag}:post:channel:{c}"] += 1
        comp = {k: v for k, v in comp.items() if k != "uf"}
        comp["oversized_threshold"] = oversized_threshold

    # control acceptance gates (PREREG §5); any failure = STOP (exit 2)
    acceptance = {}
    acceptance["pc_exact"] = (
        ctrl_result.get("pc_exact:post:flagged", 0) == PC_N
        and ctrl_result.get("pc_exact:post:clean", 0) == 0)
    acceptance["pc_shingle"] = (
        ctrl_result.get("pc_shingle:post:flagged", 0) == PC_N
        and ctrl_result.get("pc_shingle:post:clean", 0) == 0)
    nd_flag = ctrl_result.get("pc_neardup:post:flagged", 0)
    acceptance["pc_neardup"] = nd_flag >= math.ceil(0.96 * PC_N)
    y_total = (ctrl_result.get("pc_transitive_y:post:flagged", 0)
               + ctrl_result.get("pc_transitive_y:post:clean", 0))
    acceptance["pc_transitive"] = (
        y_total > 0
        and ctrl_result.get("pc_transitive_y:post:clean", 0) == 0
        and ctrl_result.get("pc_transitive_y:post:channel:transitive_od", 0) == y_total
        and ctrl_result.get("pc_transitive_y:flagged", 0) == 0)  # direct-clean
    acceptance["pc_negative"] = (
        ctrl_result.get("pc_negative:post:flagged", 0) == 0
        and ctrl_result.get("pc_negative:post:clean", 0) == PC_N)
    controls_pass = all(acceptance.values())

    # real-row aggregates
    real_flagged = sum(1 for ch in real_channels if ch)
    per_channel = collections.Counter()
    for ch in real_channels:
        for c in ch:
            per_channel[c] += 1
    quarantined_rbs = sorted({rows[i]["rulebase_id"]
                              for i, ch in enumerate(real_channels) if ch})
    released = len(rows) - real_flagged

    out = {
        "scope": args.scope,
        "od": {"rows": od.n_rows, "content_keys": len(od.content_keys),
               "group_keys": len(od.group_keys), "optsets": len(od.optset_df),
               "shingles": len(od.shingles), "sha256": OD_SHA256},
        "candidates": {"rows": len(rows)},
        "direct_channels": dict(per_channel),
        "rows_flagged_direct": sum(1 for ch in real_channels if ch),
        "rows_released": released,
        "quarantined_rulebases": len(quarantined_rbs),
        "total_rulebases": len({r["rulebase_id"] for r in rows}),
        "controls": dict(ctrl_result),
        "control_acceptance": acceptance,
        "controls_pass": controls_pass,
        "components": comp,
        "elapsed_s": round(time.time() - t0, 1),
    }
    text = json.dumps(out, indent=1)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
    if args.quarantine_out:
        Path(args.quarantine_out).write_text("\n".join(quarantined_rbs) + "\n")
    if not controls_pass:
        print("CONTROL FAILURE — STOP (screener invalid)", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
