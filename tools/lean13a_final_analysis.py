#!/usr/bin/env python3
"""Final analysis for the loop13-A lean path screen (run ONLY after all six
full runs complete; frozen in docs/research/loop13a-lean-prereg.md, commit
80cd063 (was bcb8ff1; archive ref archive/prereg-bcb8ff1). Paired per-seed deltas (treatment a8eee29 minus reference f547fc9)
on the gated metrics val_nll/val_brier/val_kl/val_acc plus val_ece diagnostic,
against the frozen PASS bar:
  1. per-seed val_nll delta < 0 on all three fresh seeds;
  2. 3-seed mean val_brier delta <= 0;
  3. 3-seed mean val_kl delta <= 0;
  4. 3-seed mean val_acc delta >= 0.
val_ece is diagnostic only. Lead owns the final merge call.
Run validity (pre-reg: count only at exactly 38400 steps with exit 0 and
commit matching; lead release conditions 19:45:34Z/19:48:35Z): num_steps==38400,
metrics exit_code==0, local_exit==0 (worker process exit - independent check,
added pre-results after reviewer catch; no results had landed), commit pinned.

Usage: python3 tools/lean13a_final_analysis.py [done_dir]
"""
import json
import os
import sys

SEEDS = ["208110201", "116257912", "365081740"]
# job ids filled in at submission time (see board message / scratchpad)
TREAT_JOBS = {"208110201": "TREAT_208110201", "116257912": "TREAT_116257912", "365081740": "TREAT_365081740"}
REF_JOBS = {"208110201": "REF_208110201", "116257912": "REF_116257912", "365081740": "REF_365081740"}
FIELDS = ["val_nll", "val_brier", "val_kl", "val_acc", "val_ece"]
GATED = ["val_nll", "val_brier", "val_kl", "val_acc"]


def load(done_dir, jid):
    with open(os.path.join(done_dir, jid + ".json")) as f:
        return json.load(f)


def main():
    done_dir = sys.argv[1] if len(sys.argv) > 1 else "/home/carlid/dev/m5-flash-decision/pool/done"
    # allow job ids via env override file
    ids_file = os.environ.get("LEAN13A_JOBIDS")
    global TREAT_JOBS, REF_JOBS
    if ids_file and os.path.exists(ids_file):
        m = json.load(open(ids_file))
        TREAT_JOBS = m["treat"]
        REF_JOBS = m["ref"]

    print("loop13-A lean path FINAL ANALYSIS (pre-reg 80cd063, was bcb8ff1)")
    print("treatment a8eee29 vs reference f547fc9, fresh seeds", SEEDS)
    print("=" * 72)
    ok = True
    deltas = {f: [] for f in FIELDS}
    for seed in SEEDS:
        tjid, rjid = TREAT_JOBS[seed], REF_JOBS[seed]
        try:
            td, tm = load(done_dir, tjid), None
            td = load(done_dir, tjid)
            tm = td.get("metrics", {})
            rd = load(done_dir, rjid)
            rm = rd.get("metrics", {})
        except FileNotFoundError as e:
            print(f"seed {seed}: missing job file ({e})")
            ok = False
            continue
        tvalid = (tm.get("num_steps") == 38400 and tm.get("exit_code") == 0
                  and td.get("local_exit") == 0
                  and td.get("commit") == "a8eee29")
        rvalid = (rm.get("num_steps") == 38400 and rm.get("exit_code") == 0
                  and rd.get("local_exit") == 0
                  and rd.get("commit") == "f547fc9")
        print(f"seed {seed}: TREAT {tjid} commit={td.get('commit')} steps={tm.get('num_steps')} "
              f"exit={tm.get('exit_code')} lexit={td.get('local_exit')} {'VALID' if tvalid else 'INVALID'} | "
              f"REF {rjid} commit={rd.get('commit')} steps={rm.get('num_steps')} "
              f"exit={rm.get('exit_code')} lexit={rd.get('local_exit')} {'VALID' if rvalid else 'INVALID'}")
        if not (tvalid and rvalid):
            ok = False
            continue
        print(f"  {'metric':10s} {'treat':>10s} {'ref':>10s} {'delta':>10s}")
        for f in FIELDS:
            t, r = tm.get(f), rm.get(f)
            if t is None or r is None:
                print(f"  {f:10s} MISSING")
                ok = False
                continue
            d = t - r
            deltas[f].append(d)
            print(f"  {f:10s} {t:10.6f} {r:10.6f} {d:+10.6f}")
    if not ok or any(len(v) != 3 for v in deltas.values()):
        print("ANALYSIS INCOMPLETE — not all six runs valid/done. No conclusions.")
        return 1
    print("-" * 72)
    means = {f: sum(v) / 3.0 for f, v in deltas.items()}
    print("3-seed mean deltas (treatment - reference):")
    for f in FIELDS:
        tag = "GATE" if f in GATED else "diagnostic"
        print(f"  {f:10s} {means[f]:+.6f}  ({tag})")
    nll_per_seed_ok = all(d < 0 for d in deltas["val_nll"])
    bar = (nll_per_seed_ok and means["val_brier"] <= 0
           and means["val_kl"] <= 0 and means["val_acc"] >= 0)
    print("-" * 72)
    print(f"PASS bar check: per-seed nll<0 all 3 = {nll_per_seed_ok}; "
          f"mean brier<=0 = {means['val_brier'] <= 0}; mean kl<=0 = {means['val_kl'] <= 0}; "
          f"mean acc>=0 = {means['val_acc'] >= 0}")
    print(f"SCREEN {'PASS' if bar else 'NON-PASS'} per frozen bar (lead owns final merge call).")
    print("val_ece diagnostic only; no pooling with historical runs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
