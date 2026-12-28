#!/usr/bin/env python3
"""ab_dtype_compare.py — pod-t4-fp16 --ab-mode 2 (dtype ABAB) gate tool.

Parses one same-runtime interleaved dtype-ABAB run log (arm A = fp32, arm B =
fp16, v1 speed flags pinned ON in both arms) and applies the PREDECLARED
gates (pinned in private/pod-t4-fp16-evidence/ before any submit):

  Structure (fail-closed, mirroring src/ab_compare.h parsing rules):
    - exactly one AB_DONE naming the full block count, arms=2
    - AB_BLOCK indices arrive 0..total-1 in order, one per block
    - per block: exactly warmup+measured AB_STEP lines covering step indices
      0..n-1 with measured == (step >= warmup); exactly one AB_BLOCK_END with
      n == measured; remote exit 0

  G1 predicted exact equality (integer, arithmetic-independent): for every
     block pair (2i arm A, 2i+1 arm B) and every step s, predicted must be
     IDENTICAL across arms (both arms draw the identical row sequence from
     the per-block RNG reset; predicted counts valid positions only).

  G2 loss tolerance at each pair's FIRST step (s = 0): both blocks of a pair
     start from bit-identical trainer state (matched-control snapshot/
     restore) and draw the identical first batch, so the loss_sum difference
     is pure dtype arithmetic on one step. Predeclared bound:
     |loss_B - loss_A| <= LOSS_TOL * max(1, |loss_A|) with LOSS_TOL = 0.02.

  G3 bit-identity vs a reference log (only where deterministic): at
     (block 0, step 0) — the only block that starts from fresh init — arm A
     (fp32 + flags ON) must byte-match the reference log's (block 0, step 0)
     arm-A line (loss_sum string and predicted). With the proven 594b5702
     log as reference this validates FP32 default-off preservation, the v1
     flags' bit-identity at step 0, pack regeneration, and toolchain
     determinism in one shot. Skipped when --reference is not given.

  G4 speed (reported with a predeclared threshold): pooled median of measured
     step ms per arm; ratio = B_median / A_median; PASS when
     ratio <= SPEED_THRESHOLD (default 0.90). Per-block medians reported.

  G5 VRAM (nvidia-smi-measured): parses VRAM_BEFORE / VRAM_SAMPLE /
     VRAM_AFTER lines (colab_run.py runner markers) and peak_vram_mb;
     reports the max observed MiB. Higher-batch probes are authorized only
     when max observed VRAM <= VRAM_CAP_MIB (default 8192 = 50% of the T4's
     16 GiB).

Usage:
  python3 tools/ab_dtype_compare.py <run.log> <blocks_per_arm> <warmup>
      <measured> [--reference REF.log] [--loss-tol 0.02]
      [--speed-threshold 0.90] [--vram-cap-mib 8192]

Exit 0 = AB_DTYPE_VERDICT PASS, 1 = ISSUES (any gate failed), 2 = usage.
"""

import re
import sys

LOSS_TOL_DEFAULT = 0.02
SPEED_THRESHOLD_DEFAULT = 0.90
VRAM_CAP_DEFAULT_MIB = 8192.0

STEP_RE = re.compile(
    r"^AB_STEP (\d+) (\d+) (\d+) ([01]) loss_sum=(\S+) predicted=(-?\d+) "
    r"ms=([\d.]+)$")
BLOCK_RE = re.compile(r"^AB_BLOCK (\d+) (\d+) rng_seed=(\d+) warmup=(\d+) "
                      r"measured=(\d+)$")
BLOCK_END_RE = re.compile(r"^AB_BLOCK_END (\d+) (\d+) median_ms=([\d.]+) n=(\d+)$")
DONE_RE = re.compile(r"^AB_DONE blocks=(\d+) arms=(\d+)")
# nvidia-smi --format=csv,noheader,nounits emits "<used>, <total>" (comma +
# space); the runner joins multi-line output with spaces.
VRAM_RE = re.compile(r"^VRAM_(BEFORE|SAMPLE|AFTER) (\d+),\s*(\d+)")
PEAK_RE = re.compile(r"^peak_vram_mb:\s*([\d.]+)", re.M)
EXIT_RE = re.compile(r"REMOTE EXIT: (\d+)|REMOTE_EXIT_CODE=(\d+)")


def fail(gates, name, detail):
    gates.append((name, False, detail))
    print(f"AB_DTYPE_GATE {name} FAIL {detail}")


def pass_gate(gates, name, detail):
    gates.append((name, True, detail))
    print(f"AB_DTYPE_GATE {name} PASS {detail}")


def main(argv):
    if len(argv) < 5:
        print(__doc__)
        return 2
    log_path = argv[1]
    blocks_per_arm = int(argv[2])
    warmup = int(argv[3])
    measured = int(argv[4])
    reference = None
    loss_tol = LOSS_TOL_DEFAULT
    speed_threshold = SPEED_THRESHOLD_DEFAULT
    vram_cap = VRAM_CAP_DEFAULT_MIB
    i = 5
    while i < len(argv):
        if argv[i] == "--reference":
            reference = argv[i + 1]
            i += 2
        elif argv[i] == "--loss-tol":
            loss_tol = float(argv[i + 1])
            i += 2
        elif argv[i] == "--speed-threshold":
            speed_threshold = float(argv[i + 1])
            i += 2
        elif argv[i] == "--vram-cap-mib":
            vram_cap = float(argv[i + 1])
            i += 2
        else:
            print(f"unknown argument: {argv[i]}")
            return 2

    with open(log_path, errors="replace") as f:
        text = f.read()
    lines = text.splitlines()

    gates = []
    total_blocks = 2 * blocks_per_arm
    steps_per_block = warmup + measured

    # ---- structure -------------------------------------------------------
    steps = {}       # (block, step) -> (arm, measured_flag, loss_str, predicted, ms)
    block_arms = {}  # block -> arm
    block_ends = {}  # block -> (arm, median_ms, n)
    done_blocks = None
    block_order = []
    for line in lines:
        m = STEP_RE.match(line)
        if m:
            blk, arm, step, meas = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
            key = (blk, step)
            if key in steps:
                fail(gates, "structure", f"duplicate AB_STEP block={blk} step={step}")
                print("AB_DTYPE_VERDICT ISSUES")
                return 1
            steps[key] = (arm, meas, m.group(5), int(m.group(6)), float(m.group(7)))
            continue
        m = BLOCK_RE.match(line)
        if m:
            blk, arm = int(m.group(1)), int(m.group(2))
            block_order.append(blk)
            block_arms[blk] = arm
            if int(m.group(4)) != warmup or int(m.group(5)) != measured:
                fail(gates, "structure",
                     f"AB_BLOCK {blk} warmup/measured mismatch vs argv")
            continue
        m = BLOCK_END_RE.match(line)
        if m:
            blk = int(m.group(1))
            block_ends[blk] = (int(m.group(2)), float(m.group(3)), int(m.group(4)))
            continue
        m = DONE_RE.match(line)
        if m:
            if done_blocks is not None:
                fail(gates, "structure", "duplicate AB_DONE")
            done_blocks = (int(m.group(1)), int(m.group(2)))

    structure_ok = True
    if done_blocks != (total_blocks, 2):
        fail(gates, "structure",
             f"AB_DONE blocks/arms = {done_blocks}, expected ({total_blocks}, 2)")
        structure_ok = False
    if block_order != list(range(total_blocks)):
        fail(gates, "structure", f"AB_BLOCK order {block_order} != 0..{total_blocks - 1}")
        structure_ok = False
    for blk in range(total_blocks):
        arm = block_arms.get(blk)
        if arm != blk % 2:
            fail(gates, "structure", f"block {blk} arm {arm} != expected {blk % 2}")
            structure_ok = False
        seen = sorted(s for (b, s) in steps if b == blk)
        if seen != list(range(steps_per_block)):
            fail(gates, "structure",
                 f"block {blk} step indices {seen[:5]}... != 0..{steps_per_block - 1}")
            structure_ok = False
            continue
        for s in range(steps_per_block):
            arm_s, meas, _, _, _ = steps[(blk, s)]
            if arm_s != arm or meas != (1 if s >= warmup else 0):
                fail(gates, "structure", f"block {blk} step {s} arm/measured flag wrong")
                structure_ok = False
        be = block_ends.get(blk)
        if be is None or be[0] != arm or be[2] != measured:
            fail(gates, "structure", f"block {blk} AB_BLOCK_END missing/wrong")
            structure_ok = False
    m = EXIT_RE.search(text)
    if not m or int(m.group(1) or m.group(2)) != 0:
        fail(gates, "structure", "remote exit code missing or nonzero")
        structure_ok = False
    if structure_ok:
        pass_gate(gates, "structure",
                  f"blocks={total_blocks} steps_per_block={steps_per_block} exit=0")
    else:
        print("AB_DTYPE_VERDICT ISSUES")
        return 1

    # ---- G1 predicted exact equality across arms --------------------------
    g1_bad = []
    for i in range(blocks_per_arm):
        a_blk, b_blk = 2 * i, 2 * i + 1
        for s in range(steps_per_block):
            pa = steps[(a_blk, s)][3]
            pb = steps[(b_blk, s)][3]
            if pa != pb:
                g1_bad.append((i, s, pa, pb))
    if g1_bad:
        fail(gates, "G1_predicted_exact", f"{len(g1_bad)} mismatches, first {g1_bad[0]}")
    else:
        pass_gate(gates, "G1_predicted_exact",
                  f"predicted identical across arms at all {blocks_per_arm * steps_per_block} paired steps")

    # ---- G2 loss tolerance at each pair's first step -----------------------
    g2_worst = 0.0
    g2_bad = []
    for i in range(blocks_per_arm):
        a_blk, b_blk = 2 * i, 2 * i + 1
        la = float(steps[(a_blk, 0)][2])
        lb = float(steps[(b_blk, 0)][2])
        denom = max(1.0, abs(la))
        rel = abs(lb - la) / denom
        g2_worst = max(g2_worst, rel)
        if rel > loss_tol:
            g2_bad.append((i, la, lb, rel))
    if g2_bad:
        fail(gates, "G2_loss_tolerance",
             f"pair step-0 rel diff exceeds {loss_tol}: {g2_bad[0]}")
    else:
        pass_gate(gates, "G2_loss_tolerance",
                  f"worst pair step-0 rel diff {g2_worst:.3g} <= {loss_tol}")

    # ---- G3 bit-identity vs reference log at (block 0, step 0) -------------
    if reference:
        with open(reference, errors="replace") as f:
            ref_text = f.read()
        ref_line = None
        for line in ref_text.splitlines():
            m = STEP_RE.match(line)
            if m and int(m.group(1)) == 0 and int(m.group(3)) == 0:
                ref_line = m
                break
        if ref_line is None:
            fail(gates, "G3_reference_bitidentity", "reference log has no (0,0) AB_STEP")
        else:
            cur = steps[(0, 0)]
            ref_loss, ref_pred = ref_line.group(5), int(ref_line.group(6))
            if cur[2] == ref_loss and cur[3] == ref_pred:
                pass_gate(gates, "G3_reference_bitidentity",
                          f"(0,0) arm-A loss_sum={cur[2]} predicted={cur[3]} "
                          f"byte-identical to reference")
            else:
                fail(gates, "G3_reference_bitidentity",
                     f"(0,0) arm-A loss_sum={cur[2]} predicted={cur[3]} != reference "
                     f"loss_sum={ref_loss} predicted={ref_pred}")

    # ---- G4 speed -----------------------------------------------------------
    med = {}
    for arm in (0, 1):
        samples = [steps[(blk, s)][4]
                   for blk in range(total_blocks) if block_arms[blk] == arm
                   for s in range(warmup, steps_per_block)]
        samples.sort()
        n = len(samples)
        med[arm] = samples[n // 2] if n % 2 else 0.5 * (samples[n // 2 - 1] + samples[n // 2])
    ratio = med[1] / med[0] if med[0] > 0 else float("inf")
    per_block = {blk: block_ends[blk][1] for blk in range(total_blocks)}
    print(f"AB_DTYPE_SPEED A_median={med[0]:.3f}ms B_median={med[1]:.3f}ms "
          f"ratio={ratio:.3f} threshold={speed_threshold} "
          f"per_block_medians={per_block}")
    if ratio <= speed_threshold:
        pass_gate(gates, "G4_speed", f"ratio {ratio:.3f} <= {speed_threshold}")
    else:
        fail(gates, "G4_speed", f"ratio {ratio:.3f} > {speed_threshold}")

    # ---- G5 VRAM (nvidia-smi-measured) --------------------------------------
    vram_samples = [(m.group(1), int(m.group(2)), int(m.group(3)))
                    for m in (VRAM_RE.match(l) for l in lines) if m]
    peak = PEAK_RE.search(text)
    peak_mib = float(peak.group(1)) if peak else None
    max_sample = max((s[1] for s in vram_samples), default=None)
    total_mib = vram_samples[0][2] if vram_samples else None
    print(f"AB_DTYPE_VRAM samples={len(vram_samples)} max_used_mib={max_sample} "
          f"total_mib={total_mib} peak_vram_mb={peak_mib} cap_mib={vram_cap}")
    observed = max(x for x in (max_sample, peak_mib) if x is not None) \
        if (max_sample is not None or peak_mib is not None) else None
    if observed is None:
        fail(gates, "G5_vram", "no VRAM measurements found in log")
    elif observed <= vram_cap:
        pass_gate(gates, "G5_vram",
                  f"max observed {observed} MiB <= cap {vram_cap} MiB "
                  f"(higher-batch probe authorized)")
    else:
        fail(gates, "G5_vram",
             f"max observed {observed} MiB > cap {vram_cap} MiB "
             f"(NO higher-batch probe)")

    verdict = "PASS" if all(g[1] for g in gates) else "ISSUES"
    print(f"AB_DTYPE_VERDICT {verdict}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
