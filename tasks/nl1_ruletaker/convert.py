#!/usr/bin/env python3
"""Deterministic CWA K=2 / OWA K=3 conversion for the NL1 RuleTaker package.

Implements PREREG.md §4/§6/§7/§8. Fail-closed inputs:
  --screen-report: screen_od.py full-scope JSON; must show controls_pass=true
  --quarantine:    screen_od.py quarantined-rulebases list (local storage)
Prover gate P1/P2 runs inline over the official meta files; rulebases that
are ambiguous or mismatch official CWA labels are quarantined from BOTH
packs; >5% prover-quarantine = STOP (exit 3). OWA labels are derived only
from the independent prover's provable sets (PREREG §6) and marked
provenance.label_provenance="derived-owa-v1".

Outputs (all 0600, deterministic byte content):
  <out>/cwa-{train,val,test}.jsonl, <out>/owa-{train,val,test}.jsonl
  <out>/manifest.json (aggregate counts + SHA256 only)
Aggregate JSON on stdout. No row text on stdout.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import (CWA_CRITERIA, CWA_INSTR, EXTRACTED, OWA_CRITERIA,  # noqa: E402
                    OWA_INSTR, PACK_VARIANTS, REPO_COMMIT, SPLITS, SPLIT_SEED,
                    ZIP_SHA256, iter_jsonl, secure_write_text, sha256_file)
from prover import prove  # noqa: E402

PROVER_STOP_PCT = 0.05


def item_id(q: dict) -> str:
    return "rt-" + str(q["id"])


def build_item(q: dict, ctx: str, rb: dict, variant: str, split: str,
               kind: str, expected: str, target: list[float], outcome: int,
               label_prov: str) -> dict:
    if kind == "cwa":
        instr, criteria = CWA_INSTR, CWA_CRITERIA
    else:
        instr, criteria = OWA_INSTR, OWA_CRITERIA
    meta = q.get("meta") or {}
    return {
        "id": item_id(q),
        "state": ctx,
        "question": {
            "type": "choice",
            "instructions": instr + q["text"],
            "criteria": dict(criteria),
        },
        "labels": list(criteria.keys()),
        "expected": expected,
        "tier": f"ruletaker-{variant}",
        "target": target,
        "outcome": outcome,
        "provenance": {
            "source": "allenai/ruletaker rule-reasoning-dataset-V2020.2.5",
            "repo_commit": REPO_COMMIT,
            "zip_sha256": ZIP_SHA256,
            "variant": variant,
            "rulebase_id": str(rb["id"]),
            "official_split": split,
            "strategy": meta.get("strategy"),
            "qdep": meta.get("QDep"),
            "label_provenance": label_prov,
        },
    }


def one_hot(idx: int, k: int) -> list[float]:
    return [1.0 if j == idx else 0.0 for j in range(k)]


def assign_splits(rulebase_ids: list[str]) -> dict[str, str]:
    """Deterministic 80/10/10 by rulebase ID (PREREG §7)."""
    order = sorted(rulebase_ids, key=lambda rb: hashlib.sha256(
        f"{SPLIT_SEED}:{rb}".encode()).hexdigest())
    out = {}
    for pos, rb_id in enumerate(order):
        out[rb_id] = ("train" if pos % 10 < 8
                      else "val" if pos % 10 == 8 else "test")
    return out


def serialize_items(items: list[dict]) -> str:
    """Canonical deterministic serialization (double-build byte identity)."""
    return "".join(json.dumps(it, sort_keys=True, separators=(",", ":"),
                              ensure_ascii=False) + "\n" for it in items)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--screen-report", required=True)
    ap.add_argument("--quarantine", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t0 = time.time()

    report = json.loads(Path(args.screen_report).read_text())
    if not report.get("controls_pass"):
        print("REFUSING: screen controls did not pass", file=sys.stderr)
        return 2
    if report.get("scope") != "full":
        print("REFUSING: screen scope is not full", file=sys.stderr)
        return 2
    screen_quarantine = set(Path(args.quarantine).read_text().split())

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- phase 1: prover gate over all pack-scope rulebases -------------
    stats = collections.Counter()
    rb_results: dict[str, dict] = {}   # rulebase_id -> prover summary
    files = [(v, s) for v in PACK_VARIANTS for s in SPLITS]
    total_rbs = 0
    for variant, split in files:
        meta_path = EXTRACTED / "original" / variant / f"meta-{split}.jsonl"
        for meta_row in iter_jsonl(meta_path):
            total_rbs += 1
            rb_id = str(meta_row["id"])
            r = prove(meta_row)
            rb_results[rb_id] = {
                "status": r.status, "reason": r.reason,
                "cwa_mismatch": r.cwa_mismatch, "cwa_match": r.cwa_match,
                "owa_labels": r.owa_labels,
                "strategy_agree": r.strategy_agree,
                "strategy_disagree": r.strategy_disagree,
            }
            stats[f"prover:{r.status}"] += 1
            if r.status != "ok":
                stats[f"prover_reason:{r.reason}"] += 1
            if r.cwa_mismatch:
                stats["prover:cwa_mismatch_rulebases"] += 1
                stats["prover:cwa_mismatch_questions"] += r.cwa_mismatch
    prover_quarantined = {
        rb_id for rb_id, r in rb_results.items()
        if r["status"] != "ok" or r["cwa_mismatch"] > 0
    }
    stats["prover_quarantined_rulebases"] = len(prover_quarantined)
    stats["total_rulebases"] = total_rbs
    if len(prover_quarantined) > PROVER_STOP_PCT * total_rbs:
        print(f"STOP: prover quarantine {len(prover_quarantined)}/{total_rbs} "
              f"> {PROVER_STOP_PCT:.0%}", file=sys.stderr)
        return 3

    # ---- phase 2: build items -------------------------------------------
    excluded = screen_quarantine | prover_quarantined
    stats["screen_quarantined_rulebases"] = len(screen_quarantine)
    stats["excluded_rulebases_total"] = len(excluded)

    surviving: dict[str, dict] = {}   # rb_id -> {variant, split, rows...}
    join_problems = 0
    for variant, split in files:
        main_path = EXTRACTED / "original" / variant / f"{split}.jsonl"
        meta_path = EXTRACTED / "original" / variant / f"meta-{split}.jsonl"
        meta_by_id = {str(m["id"]): m for m in iter_jsonl(meta_path)}
        for rb in iter_jsonl(main_path):
            rb_id = str(rb["id"])
            if rb_id in excluded:
                stats["excluded_rows"] += len(rb["questions"])
                continue
            meta_row = meta_by_id.get(rb_id)
            if meta_row is None:
                join_problems += 1
                continue
            res = rb_results[rb_id]
            meta_questions = meta_row.get("questions") or {}
            entries = []
            ok = True
            for q in rb["questions"]:
                qid = str((q.get("meta") or {}).get("Qid"))
                mq = meta_questions.get(qid)
                if mq is None:
                    ok = False
                    break
                if bool(mq.get("answer")) != bool(q.get("label")):
                    ok = False
                    break
                entries.append((q, qid, mq))
            if not ok:
                join_problems += 1
                stats["join_problem_rulebases"] += 1
                continue
            surviving[rb_id] = {
                "variant": variant, "split": split, "rb": rb,
                "entries": entries, "owa": res["owa_labels"],
                "strategy_agree": res["strategy_agree"],
                "strategy_disagree": res["strategy_disagree"],
            }
    stats["join_problems"] = join_problems
    stats["surviving_rulebases"] = len(surviving)

    # ---- phase 3: deterministic group split ------------------------------
    split_of = assign_splits(list(surviving.keys()))

    # ---- phase 4: emit packs ---------------------------------------------
    packs = {"cwa": collections.defaultdict(list),
             "owa": collections.defaultdict(list)}
    owa_dist = collections.Counter()
    strategy_agree = strategy_disagree = 0
    for rb_id in sorted(surviving.keys(), key=lambda rb: hashlib.sha256(
            f"{SPLIT_SEED}:{rb}".encode()).hexdigest()):   # deterministic order
        info = surviving[rb_id]
        split = split_of[rb_id]
        variant = info["variant"]
        ctx = info["rb"]["context"]
        for q, qid, mq in info["entries"]:
            label = bool(q["label"])
            # CWA K=2 from official label
            exp_cwa = "1" if label else "2"
            outcome_cwa = 0 if label else 1
            packs["cwa"][split].append(build_item(
                q, ctx, info["rb"], variant, info["split"], "cwa",
                exp_cwa, one_hot(outcome_cwa, 2), outcome_cwa, "official-cwa"))
            # OWA K=3 from derived label
            owa = info["owa"].get(qid)
            if owa is None:
                stats["owa_missing"] += 1
                continue
            owa_dist[owa] += 1
            exp_owa = {"true": "1", "false": "2", "unknown": "3"}[owa]
            outcome_owa = {"true": 0, "false": 1, "unknown": 2}[owa]
            packs["owa"][split].append(build_item(
                q, ctx, info["rb"], variant, info["split"], "owa",
                exp_owa, one_hot(outcome_owa, 3), outcome_owa,
                "derived-owa-v1"))
        strategy_agree += info["strategy_agree"]
        strategy_disagree += info["strategy_disagree"]

    manifest = {
        "generated_by": "tasks/nl1_ruletaker/convert.py",
        "repo_commit": REPO_COMMIT,
        "zip_sha256": ZIP_SHA256,
        "screen_report_sha256": sha256_file(Path(args.screen_report)),
        "quarantine_list_sha256": sha256_file(Path(args.quarantine)),
        "split_seed": SPLIT_SEED,
        "stats": dict(stats),
        "owa_label_dist": dict(owa_dist),
        "owa_strategy_agree": strategy_agree,
        "owa_strategy_disagree": strategy_disagree,
        "splits": {},
        "files": {},
    }
    for kind in ("cwa", "owa"):
        for split in ("train", "val", "test"):
            items = packs[kind][split]
            manifest["splits"][f"{kind}-{split}"] = len(items)
            body = serialize_items(items)
            path = out_dir / f"{kind}-{split}.jsonl"
            secure_write_text(path, body)
            manifest["files"][path.name] = {
                "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
                "bytes": len(body.encode("utf-8")),
                "rows": len(items),
            }
    mbody = json.dumps(manifest, indent=1, sort_keys=True) + "\n"
    secure_write_text(out_dir / "manifest.json", mbody)
    manifest["files"]["manifest.json"] = {
        "sha256": hashlib.sha256(mbody.encode()).hexdigest(),
        "bytes": len(mbody.encode()),
    }
    out = {"out_dir": str(out_dir), "manifest": manifest,
           "elapsed_s": round(time.time() - t0, 1)}
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
