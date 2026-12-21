#!/usr/bin/env python3
"""Final descriptive analysis for the loop14 combo screen (run AFTER all three
full runs complete; frozen in docs/research/loop14-combo-plan.md section 6).

Compares treatment jobs (commit d9c70ed) vs the public a8eee29 reference jobs
on identical seeds and invocation format. Facts only: per-seed deltas and
3-seed means on val_nll / val_brier / val_kl / val_acc / val_ece. No verdict,
no merge recommendation, no continuation decision.
Run validity: num_steps==38400, metrics exit_code==0, local_exit==0 (worker
process exit - independent check added pre-results after reviewer catch; no
results had landed), commit d9c70ed.

Usage: python3 tools/loop14_final_analysis.py <done_dir>
"""
import json
import os
import sys

TREATMENT = {"42": "8ba7e7de", "123": "dbe3826b", "456": "dd42b67b"}
REFERENCE = {  # public a8eee29 full runs (ledger rows, all gates passed)
    "42": ("8add7baa", 0.697339, 0.001209, 0.003291, 0.974400, 0.016966),
    "123": ("9d2ec9e8", 0.696981, 0.001127, 0.002933, 0.981000, 0.018401),
    "456": ("12153bc9", 0.696960, 0.001248, 0.002912, 0.977400, 0.019291),
}
FIELDS = ["val_nll", "val_brier", "val_kl", "val_acc", "val_ece"]


def load(done_dir, jid):
    with open(os.path.join(done_dir, jid + ".json")) as f:
        d = json.load(f)
    m = d.get("metrics", {})
    return d, m


def main():
    done_dir = sys.argv[1] if len(sys.argv) > 1 else "/home/carlid/dev/m5-flash-decision/pool/done"
    print("loop14 combo FINAL DESCRIPTIVE ANALYSIS (commit d9c70ed vs a8eee29 refs)")
    print("=" * 72)
    ok = True
    means_t = {f: 0.0 for f in FIELDS}
    means_r = {f: 0.0 for f in FIELDS}
    for seed in ("42", "123", "456"):
        tjid = TREATMENT[seed]
        rjid, rnll, rbrier, rkl, racc, rece = REFERENCE[seed]
        try:
            td, tm = load(done_dir, tjid)
        except FileNotFoundError:
            print(f"seed {seed}: treatment job {tjid} NOT DONE yet")
            ok = False
            continue
        steps = tm.get("num_steps")
        exitc = tm.get("exit_code")
        lexit = td.get("local_exit")
        commit = td.get("commit")
        valid = (steps == 38400 and exitc == 0 and lexit == 0
                 and commit == "d9c70ed")
        print(f"seed {seed}: job {tjid} commit={commit} steps={steps} exit={exitc} "
              f"lexit={lexit} {'VALID' if valid else 'INVALID — exclude from analysis'}")
        if not valid:
            ok = False
            continue
        tv = [tm.get(f) for f in FIELDS]
        rv = [rnll, rbrier, rkl, racc, rece]
        print(f"  {'metric':10s} {'treatment':>10s} {'reference':>10s} {'delta':>10s}")
        for f, t, r in zip(FIELDS, tv, rv):
            if t is None:
                print(f"  {f:10s} MISSING")
                ok = False
                continue
            print(f"  {f:10s} {t:10.6f} {r:10.6f} {t - r:+10.6f}")
            means_t[f] += t / 3.0
            means_r[f] += r / 3.0
    if ok:
        print("-" * 72)
        print("3-seed means (descriptive):")
        for f in FIELDS:
            print(f"  {f:10s} treatment {means_t[f]:.6f}  reference {means_r[f]:.6f}  "
                  f"delta {means_t[f] - means_r[f]:+.6f}")
        print("Reference 3-seed mean val_nll 0.697093; stored-target floor 0.694048.")
        print("Descriptive only — no verdict, no merge claim (plan section 6).")
    else:
        print("ANALYSIS INCOMPLETE — not all runs valid/done. Do not draw conclusions.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
