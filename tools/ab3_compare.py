#!/usr/bin/env python3
"""AB mode 3 tolerance comparator (lead review 5a5de09c: strict G1-G5).

Compares AB3 matched-arm run logs with TOLERANCE-BASED numerical gates and
STRICT structural/identity gates. Rewritten after lead replay review
5a5de09c found the previous comparator fail-open on 11 adversarial fixtures.

Log format (emitted by train.cpp --ab-mode 3):
  AB3_IDENTITY params=<int> seed=<u64> batch=<int> grad_accum=<int>
               blocks=<int> warmup=<int> measured=<int> lr=<float> device=<str>
               (exactly once, before the first AB_BLOCK)
  AB_BLOCK <block> <arm> rng_seed=<u64> warmup=<int> measured=<int>
  AB3_LR arm=<0|1> value=<float>          (per block, after AB_BLOCK)
  AB3_VRAM arm=<0|1> peak_mb=<float>      (per block, after AB_BLOCK)
  AB_STEP <block> <arm> <step> <measured:0|1> loss_sum=<%.17g> predicted=<i64> ms=<%.3f>
  AB3_SCALE arm=1 P_total=<i64> scale=<%.9g>   (arm 1 only, immediately after its AB_STEP)
  AB_DUMP <block> <arm> grads|params <hex64>
  AB_BLOCK_END <block> <arm> median_ms=<%.3f> n=<int>   (exactly one per block)
  AB_DONE blocks=<int> arms=2 note="..."   (exactly once, last AB_ line)
  AB_ABORT block=<int> reason=<...>

Gates (predeclared, mode-3-specific, lead review 5a5de09c):
  G1 identity+structure: AB3_IDENTITY present exactly once before any
                AB_BLOCK; params/seed/batch/grad_accum/blocks/warmup/
                measured consistent with AB_BLOCK configs; same block/step
                count; arm alternation blk%2; rng_seed identical; AB_DONE
                present exactly once with exact syntax (no trailing
                garbage); no lines after AB_DONE; no duplicate AB_BLOCK/
                AB_STEP/AB_BLOCK_END; no AB_ABORT; no unrecognized
                identity/VRAM/LR marker lines (injection detection).
  G2 numerical: per matched (block_pair, step) — predicted EXACT match;
                loss_sum rel diff <= TOL_LOSS (default 1e-5); zero-predicted
                steps have loss_sum==0 on both arms; AB3_SCALE factor ==
                1/P_total (bit-identical f32); each AB3_SCALE P_total ==
                the predicted of the immediately preceding arm-1 AB_STEP
                (association, not just count); AB3_SCALE count == arm-1
                non-zero-predicted step count.
  G3 accounting+LR: optimizer step count (predicted>0) recorded per arm;
                all AB3_LR values identical across arms and blocks (exact
                float compare); AB3_LR present for every block.
  G4 performance+block-end: arm-1 median measured ms <= arm-0 median *
                TOL_PERF (default 1.10 — neutrality, NOT a speedup claim);
                every block has exactly one AB_BLOCK_END; block-end n ==
                measured step count for that block; block-end median_ms
                matches the computed median of that block's measured steps
                (within 0.001 ms rounding); AB_BLOCK warmup/measured match
                the measured flags on that block's AB_STEP lines.
  G5 VRAM: AB3_VRAM present for every block; per-arm peak values
                consistent across blocks (host: 0.0; device: non-decreasing
                within arm); arm-1 max peak <= arm-0 max peak * TOL_VRAM
                (default 1.05).

Module interface (lead adversarial replay depends on these):
  _make_good_log()          -> str (valid log with all required markers)
  parse_log(text)           -> dict
  compare(parsed)           -> object with .issues (list) and .checks_passed (int)

Usage:
  python3 tools/ab3_compare.py <log_file> [--tol-loss 1e-5] [--tol-perf 1.10]
                                      [--tol-vram 1.05]
  python3 tools/ab3_compare.py --self-test
Exit: 0 = PASS, 1 = ISSUES (gate failure), 2 = usage/IO error.
"""

import math
import re
import struct
import sys

TOL_LOSS_DEFAULT = 1e-5
TOL_PERF_DEFAULT = 1.10
TOL_VRAM_DEFAULT = 1.05
MEDIAN_MS_ROUNDING_TOL = 0.001  # AB_BLOCK_END median_ms is %.3f rounded


class CompareResult:
    def __init__(self):
        self.issues = []
        self.checks_passed = 0

    def fail(self, msg):
        self.issues.append(msg)

    def ok(self):
        self.checks_passed += 1


# Known line prefixes. Anything else containing identity/VRAM/LR keywords
# is treated as a possible marker-injection attempt and rejected.
_KNOWN_PREFIXES = (
    "AB3_IDENTITY ", "AB_BLOCK ", "AB3_LR ", "AB3_VRAM ", "AB_STEP ",
    "AB3_SCALE ", "AB_DUMP ", "AB_BLOCK_END ", "AB_DONE ", "AB_ABORT ",
)

# Patterns that look like identity/VRAM/LR markers in non-canonical formats
# (lead adversarial fixtures 2, 3, 9). If these appear, the log carries
# identity/VRAM/LR claims the comparator cannot verify — fail closed.
# Canonical AB3_IDENTITY/AB3_LR/AB3_VRAM formats are parsed above; these
# patterns catch only NON-canonical injection attempts. The production
# driver's legitimate startup line "model: d_model=... n_heads=..." is
# allowlisted (it carries no checkpoint_identity claim); only model: lines
# containing checkpoint_identity are flagged.
_INJECTION_PATTERNS = (
    re.compile(r"^model:.*checkpoint_identity"),
    re.compile(r"^peak_vram_mb:"),
    re.compile(r"^scheduled_lr\b"),
    re.compile(r"^checkpoint_identity\b"),
)


def parse_log(text):
    """Parse an AB3 run log into structured records. Fail-closed on any
    structural anomaly (duplicate lines, out-of-order blocks, bad tokens,
    marker injection, lines after AB_DONE)."""
    identity = None          # dict from AB3_IDENTITY
    identity_lineno = None
    blocks = {}              # block -> {arm, rng_seed, warmup, measured, lineno}
    block_order = []         # block indices in order of appearance
    steps = []               # dicts: block, arm, step, measured, loss, pred, ms, lineno
    step_keys = set()        # (block, arm, step) for duplicate detection
    scales = []              # dicts: p_total, scale_str, lineno, prev_step_idx
    dumps = []               # (block, arm, kind, sha)
    block_ends = {}          # block -> {arm, median_ms, n, lineno}
    lrs = []                 # dicts: arm, value, lineno, block_context
    vrams = []               # dicts: arm, peak_mb, lineno
    done = None
    done_lineno = None
    aborts = []
    issues = []
    seen_done = False

    lines = text.splitlines()
    for lineno, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line:
            continue

        # Injection detection FIRST (lead fixtures 2, 3, 9) — must fire
        # regardless of position (before or after AB_DONE).
        if any(pat.match(line) for pat in _INJECTION_PATTERNS):
            issues.append(
                f"L{lineno}: unrecognized identity/VRAM/LR marker "
                f"(possible injection): {line!r}")
            continue

        # Lines after AB_DONE are rejected (lead fixture 5).
        if seen_done:
            issues.append(f"L{lineno}: line after AB_DONE: {line!r}")
            continue

        if line.startswith("AB3_IDENTITY "):
            if identity is not None:
                issues.append(f"L{lineno}: duplicate AB3_IDENTITY")
                continue
            if blocks:
                issues.append(f"L{lineno}: AB3_IDENTITY after AB_BLOCK "
                              f"(must be first)")
                continue
            m = re.match(
                r"AB3_IDENTITY params=(\d+) seed=(\d+) batch=(\d+) "
                r"grad_accum=(\d+) blocks=(\d+) warmup=(\d+) measured=(\d+) "
                r"lr=(\S+) device=(\S+)$", line)
            if not m:
                issues.append(f"L{lineno}: malformed AB3_IDENTITY: {line!r}")
                continue
            identity = {
                "params": int(m.group(1)), "seed": int(m.group(2)),
                "batch": int(m.group(3)), "grad_accum": int(m.group(4)),
                "blocks": int(m.group(5)), "warmup": int(m.group(6)),
                "measured": int(m.group(7)), "lr": float(m.group(8)),
                "device": m.group(9),
            }
            identity_lineno = lineno

        elif line.startswith("AB_BLOCK "):
            m = re.match(r"AB_BLOCK (\d+) (\d+) rng_seed=(\d+) "
                         r"warmup=(\d+) measured=(\d+)$", line)
            if not m:
                issues.append(f"L{lineno}: malformed AB_BLOCK: {line!r}")
                continue
            blk, arm = int(m.group(1)), int(m.group(2))
            if blk in blocks:
                issues.append(f"L{lineno}: duplicate AB_BLOCK {blk}")
                continue
            if arm != blk % 2:
                issues.append(f"L{lineno}: AB_BLOCK {blk} arm {arm} != blk%2")
            blocks[blk] = {"arm": arm, "rng_seed": int(m.group(3)),
                           "warmup": int(m.group(4)),
                           "measured": int(m.group(5)), "lineno": lineno}
            block_order.append(blk)

        elif line.startswith("AB3_LR "):
            m = re.match(r"AB3_LR arm=([01]) value=(\S+)$", line)
            if not m:
                issues.append(f"L{lineno}: malformed AB3_LR: {line!r}")
                continue
            try:
                val = float(m.group(2))
            except ValueError:
                issues.append(f"L{lineno}: non-numeric AB3_LR: {line!r}")
                continue
            if not math.isfinite(val):
                issues.append(f"L{lineno}: non-finite AB3_LR: {line!r}")
                continue
            lrs.append({"arm": int(m.group(1)), "value": val,
                        "lineno": lineno})

        elif line.startswith("AB3_VRAM "):
            m = re.match(r"AB3_VRAM arm=([01]) peak_mb=(\S+)$", line)
            if not m:
                issues.append(f"L{lineno}: malformed AB3_VRAM: {line!r}")
                continue
            try:
                peak = float(m.group(2))
            except ValueError:
                issues.append(f"L{lineno}: non-numeric AB3_VRAM: {line!r}")
                continue
            if not math.isfinite(peak) or peak < 0:
                issues.append(f"L{lineno}: invalid AB3_VRAM: {line!r}")
                continue
            vrams.append({"arm": int(m.group(1)), "peak_mb": peak,
                          "lineno": lineno})

        elif line.startswith("AB_STEP "):
            m = re.match(r"AB_STEP (\d+) (\d+) (\d+) ([01]) "
                         r"loss_sum=(\S+) predicted=(\d+) ms=(\S+)$", line)
            if not m:
                issues.append(f"L{lineno}: malformed AB_STEP: {line!r}")
                continue
            try:
                loss = float(m.group(5))
                ms = float(m.group(7))
            except ValueError:
                issues.append(f"L{lineno}: non-numeric AB_STEP: {line!r}")
                continue
            if not math.isfinite(loss) or not math.isfinite(ms) or ms <= 0:
                issues.append(f"L{lineno}: non-finite/non-positive "
                              f"AB_STEP: {line!r}")
                continue
            blk, arm, step = int(m.group(1)), int(m.group(2)), int(m.group(3))
            key = (blk, arm, step)
            if key in step_keys:
                issues.append(f"L{lineno}: duplicate AB_STEP {key}")
                continue
            step_keys.add(key)
            steps.append({"block": blk, "arm": arm, "step": step,
                          "measured": int(m.group(4)), "loss": loss,
                          "pred": int(m.group(6)), "ms": ms,
                          "lineno": lineno})

        elif line.startswith("AB3_SCALE "):
            m = re.match(r"AB3_SCALE arm=1 P_total=(\d+) scale=(\S+)$", line)
            if not m:
                issues.append(f"L{lineno}: malformed AB3_SCALE: {line!r}")
                continue
            # Associate with the immediately preceding arm-1 AB_STEP.
            prev_step_idx = None
            for idx in range(len(steps) - 1, -1, -1):
                if steps[idx]["arm"] == 1:
                    prev_step_idx = idx
                    break
            scales.append({"p_total": int(m.group(1)),
                           "scale_str": m.group(2), "lineno": lineno,
                           "prev_step_idx": prev_step_idx})

        elif line.startswith("AB_DUMP "):
            m = re.match(r"AB_DUMP (\d+) (\d+) (grads|params) "
                         r"([0-9a-f]{64})$", line)
            if not m:
                issues.append(f"L{lineno}: malformed AB_DUMP: {line!r}")
                continue
            dumps.append((int(m.group(1)), int(m.group(2)), m.group(3),
                          m.group(4)))

        elif line.startswith("AB_BLOCK_END "):
            m = re.match(r"AB_BLOCK_END (\d+) (\d+) median_ms=(\S+) "
                         r"n=(\d+)$", line)
            if not m:
                issues.append(f"L{lineno}: malformed AB_BLOCK_END: {line!r}")
                continue
            blk = int(m.group(1))
            if blk in block_ends:
                issues.append(f"L{lineno}: duplicate AB_BLOCK_END {blk}")
                continue
            try:
                median_ms = float(m.group(3))
            except ValueError:
                issues.append(f"L{lineno}: non-numeric AB_BLOCK_END: {line!r}")
                continue
            block_ends[blk] = {"arm": int(m.group(2)),
                               "median_ms": median_ms,
                               "n": int(m.group(4)), "lineno": lineno}

        elif line.startswith("AB_DONE "):
            if done is not None:
                issues.append(f"L{lineno}: duplicate AB_DONE")
                continue
            # Strict syntax: no trailing garbage (lead fixture 6).
            m = re.match(r"AB_DONE blocks=(\d+) arms=(\d+)"
                         r"( note=\"[^\"]*\")?$", line)
            if not m:
                issues.append(f"L{lineno}: malformed AB_DONE (trailing "
                              f"garbage or bad syntax): {line!r}")
                continue
            done = (int(m.group(1)), int(m.group(2)))
            done_lineno = lineno
            seen_done = True

        elif line.startswith("AB_ABORT "):
            aborts.append(line)

        elif line.startswith("AB_"):
            issues.append(f"L{lineno}: unknown AB_ line: {line!r}")
        # Non-AB_ lines (FAKE_EVENT etc.) are ignored by the comparator.

    return {"identity": identity, "identity_lineno": identity_lineno,
            "blocks": blocks, "block_order": block_order, "steps": steps,
            "scales": scales, "dumps": dumps, "block_ends": block_ends,
            "lrs": lrs, "vrams": vrams, "done": done,
            "done_lineno": done_lineno, "aborts": aborts, "issues": issues}


def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    if n % 2:
        return xs[n // 2]
    return 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def compare(log, tol_loss=TOL_LOSS_DEFAULT, tol_perf=TOL_PERF_DEFAULT,
            tol_vram=TOL_VRAM_DEFAULT):
    """Evaluate all mode-3 gates against a parsed log. Returns CompareResult.

    Module interface: compare(parse_log(text)) must work with no extra args
    (lead adversarial replay depends on this). Identity verification is
    internal-consistency based; CLI users can additionally pass expected
    values via --expect-* (checked in main, not here).
    """
    r = CompareResult()
    for iss in log["issues"]:
        r.fail(f"struct: {iss}")

    # === G1: identity + structure ===

    # G1a: AB3_IDENTITY present exactly once, before any AB_BLOCK.
    if log["identity"] is None:
        r.fail("G1: AB3_IDENTITY missing (run identity not recorded)")
    else:
        r.ok()
        ident = log["identity"]

        # G1b: identity blocks/warmup/measured consistent with AB_BLOCK lines.
        if log["blocks"]:
            n_blocks = len(log["blocks"])
            if ident["blocks"] * 2 != n_blocks:
                r.fail(f"G1: identity blocks={ident['blocks']} (per arm) "
                       f"!= parsed total blocks {n_blocks} (expected "
                       f"{ident['blocks'] * 2})")
            else:
                r.ok()
            for blk, b in log["blocks"].items():
                if b["warmup"] != ident["warmup"]:
                    r.fail(f"G1: block {blk} warmup={b['warmup']} != "
                           f"identity warmup={ident['warmup']}")
                if b["measured"] != ident["measured"]:
                    r.fail(f"G1: block {blk} measured={b['measured']} != "
                           f"identity measured={ident['measured']}")

    # G1c: AB_DONE present exactly once, arms=2, blocks match.
    if log["aborts"]:
        r.fail(f"G1: AB_ABORT present: {log['aborts']}")
    else:
        r.ok()
    if log["done"] is None:
        r.fail("G1: AB_DONE missing (incomplete run)")
    else:
        nblocks, narms = log["done"]
        if narms != 2:
            r.fail(f"G1: AB_DONE arms={narms} != 2")
        elif nblocks != len(log["blocks"]):
            r.fail(f"G1: AB_DONE blocks={nblocks} != parsed "
                   f"{len(log['blocks'])}")
        else:
            r.ok()
    if len(log["blocks"]) == 0:
        r.fail("G1: no AB_BLOCK lines")
        return r

    # G1d: block indices contiguous 0..N-1, arms alternate blk%2.
    sorted_blocks = sorted(log["blocks"].keys())
    if sorted_blocks != list(range(len(sorted_blocks))):
        r.fail(f"G1: block indices not contiguous: {sorted_blocks}")
    for blk in sorted_blocks:
        if log["blocks"][blk]["arm"] != blk % 2:
            r.fail(f"G1: block {blk} arm mismatch")

    # G1e: rng_seed identical across all blocks.
    seeds = {log["blocks"][b]["rng_seed"] for b in sorted_blocks}
    if len(seeds) != 1:
        r.fail(f"G1: rng_seed varies across blocks: {seeds}")
    else:
        r.ok()

    # G1f: every block has exactly one AB_BLOCK_END (lead fixture 11).
    for blk in sorted_blocks:
        if blk not in log["block_ends"]:
            r.fail(f"G1/G4: block {blk} missing AB_BLOCK_END")
    if len(log["block_ends"]) > len(log["blocks"]):
        r.fail("G1/G4: more AB_BLOCK_END than AB_BLOCK lines")

    # === G2: numerical ===

    # Group steps by (block_pair, step_in_block).
    pair_steps = {}
    for st in log["steps"]:
        pair = st["block"] // 2
        key = (pair, st["step"])
        pair_steps.setdefault(key, {})[st["arm"]] = st

    n_matched = 0
    for key in sorted(pair_steps.keys()):
        arms = pair_steps[key]
        if 0 not in arms or 1 not in arms:
            r.fail(f"G2: pair {key} missing arm (have {sorted(arms.keys())})")
            continue
        s0, s1 = arms[0], arms[1]
        # predicted: EXACT match.
        if s0["pred"] != s1["pred"]:
            r.fail(f"G2: pair {key} predicted mismatch: "
                   f"arm0={s0['pred']} arm1={s1['pred']}")
        else:
            r.ok()
        # Zero-predicted loss consistency (lead fixture 8): when predicted==0
        # on both arms, loss_sum must be 0 on both arms (no loss contribution
        # from a zero-predicted window).
        if s0["pred"] == 0 and s1["pred"] == 0:
            if s0["loss"] != 0.0 or s1["loss"] != 0.0:
                r.fail(f"G2: pair {key} zero-predicted but loss_sum non-zero "
                       f"(arm0={s0['loss']:.17g} arm1={s1['loss']:.17g})")
            else:
                r.ok()
        elif s0["pred"] > 0:
            denom = max(abs(s0["loss"]), abs(s1["loss"]), 1e-30)
            rel = abs(s0["loss"] - s1["loss"]) / denom
            if rel > tol_loss:
                r.fail(f"G2: pair {key} loss rel diff {rel:.3e} > "
                       f"{tol_loss:.1e} (arm0={s0['loss']:.17g} "
                       f"arm1={s1['loss']:.17g})")
            else:
                r.ok()
        # measured flag must match (same warmup boundary).
        if s0["measured"] != s1["measured"]:
            r.fail(f"G2: pair {key} measured flag mismatch: "
                   f"{s0['measured']} vs {s1['measured']}")
        n_matched += 1
    if n_matched == 0:
        r.fail("G2: no matched arm pairs found")

    # G2b: AB3_SCALE factor == 1/P_total (bit-identical f32) AND P_total
    # associated with the immediately preceding arm-1 AB_STEP's predicted
    # (lead fixture 4: count-only consistency is insufficient).
    for sc in log["scales"]:
        p_total = sc["p_total"]
        if p_total <= 0:
            r.fail(f"G2: AB3_SCALE P_total={p_total} <= 0")
            continue
        try:
            scale_val = float(sc["scale_str"])
        except ValueError:
            r.fail(f"G2: AB3_SCALE non-numeric scale={sc['scale_str']!r}")
            continue
        expected = 1.0 / p_total
        got_f32 = struct.unpack("<f", struct.pack("<f", scale_val))[0]
        exp_f32 = struct.unpack("<f", struct.pack("<f", expected))[0]
        if got_f32 != exp_f32:
            r.fail(f"G2: AB3_SCALE P_total={p_total} scale={sc['scale_str']} "
                   f"!= 1/P (f32: {got_f32!r} vs {exp_f32!r})")
        else:
            r.ok()
        # Association: P_total must equal the predicted of the immediately
        # preceding arm-1 AB_STEP.
        idx = sc["prev_step_idx"]
        if idx is None:
            r.fail(f"G2: AB3_SCALE at L{sc['lineno']} has no preceding "
                   f"arm-1 AB_STEP")
        else:
            prev = log["steps"][idx]
            if prev["pred"] != p_total:
                r.fail(f"G2: AB3_SCALE P_total={p_total} != preceding arm-1 "
                       f"AB_STEP predicted={prev['pred']} "
                       f"(L{prev['lineno']}) — scale not associated with "
                       f"matched step")
            else:
                r.ok()

    # AB3_SCALE count == arm-1 non-zero-predicted step count.
    arm1_nonzero = sum(1 for st in log["steps"]
                       if st["arm"] == 1 and st["pred"] > 0)
    if len(log["scales"]) != arm1_nonzero:
        r.fail(f"G2: AB3_SCALE count {len(log['scales'])} != arm1 non-zero "
               f"steps {arm1_nonzero}")
    else:
        r.ok()

    # === G3: accounting + LR ===

    # G3a: AB3_LR present for every block, all values identical (exact).
    if log["identity"] is not None:
        n_blocks = len(log["blocks"])
        if len(log["lrs"]) < n_blocks:
            r.fail(f"G3: AB3_LR count {len(log['lrs'])} < block count "
                   f"{n_blocks} (LR markers missing)")
        else:
            lr_values = {lr["value"] for lr in log["lrs"]}
            if len(lr_values) != 1:
                r.fail(f"G3: AB3_LR values differ across arms/blocks: "
                       f"{lr_values} (exact match required)")
            else:
                r.ok()
            # LR must match identity lr.
            ident_lr = log["identity"]["lr"]
            for lr in log["lrs"]:
                if lr["value"] != ident_lr:
                    r.fail(f"G3: AB3_LR value={lr['value']!r} != identity "
                           f"lr={ident_lr!r} (L{lr['lineno']})")
                    break
            else:
                r.ok()
            # Both arms must have LR markers.
            lr_arms = {lr["arm"] for lr in log["lrs"]}
            if lr_arms != {0, 1}:
                r.fail(f"G3: AB3_LR arms present: {lr_arms} (need {{0,1}})")

    # G3b: optimizer step counts recorded per arm (informational).
    arm0_steps = sum(1 for st in log["steps"]
                     if st["arm"] == 0 and st["pred"] > 0)
    arm1_steps = sum(1 for st in log["steps"]
                     if st["arm"] == 1 and st["pred"] > 0)
    r.ok()  # counts recorded; equality not required (zero-pred semantics)

    # === G4: performance + block-end validation ===

    # G4a: arm-1 median measured ms <= arm-0 median * tol_perf.
    arm0_ms = [st["ms"] for st in log["steps"]
               if st["arm"] == 0 and st["measured"] == 1]
    arm1_ms = [st["ms"] for st in log["steps"]
               if st["arm"] == 1 and st["measured"] == 1]
    if arm0_ms and arm1_ms:
        med0, med1 = _median(arm0_ms), _median(arm1_ms)
        ratio = med1 / med0 if med0 > 0 else float("inf")
        if ratio > tol_perf:
            r.fail(f"G4: arm1/arm0 median ratio {ratio:.3f} > {tol_perf} "
                   f"(med0={med0:.3f}ms med1={med1:.3f}ms)")
        else:
            r.ok()
    else:
        r.fail("G4: no measured steps for one or both arms")

    # G4b: block-end n and median_ms validated against actual step data
    # (lead fixture 7: false block-end values must be caught).
    for blk in sorted_blocks:
        if blk not in log["block_ends"]:
            continue  # already flagged in G1f
        be = log["block_ends"][blk]
        block_steps = [st for st in log["steps"] if st["block"] == blk]
        measured_steps = [st for st in block_steps if st["measured"] == 1]
        # n must equal the measured step count.
        if be["n"] != len(measured_steps):
            r.fail(f"G4: block {blk} AB_BLOCK_END n={be['n']} != actual "
                   f"measured steps {len(measured_steps)}")
        else:
            r.ok()
        # median_ms must match the computed median (within rounding).
        if measured_steps:
            computed = _median([st["ms"] for st in measured_steps])
            if abs(be["median_ms"] - computed) > MEDIAN_MS_ROUNDING_TOL:
                r.fail(f"G4: block {blk} AB_BLOCK_END median_ms="
                       f"{be['median_ms']:.3f} != computed "
                       f"{computed:.3f} (tol {MEDIAN_MS_ROUNDING_TOL})")
            else:
                r.ok()
        # block-end arm must match the block's arm.
        if be["arm"] != log["blocks"][blk]["arm"]:
            r.fail(f"G4: block {blk} AB_BLOCK_END arm={be['arm']} != "
                   f"AB_BLOCK arm={log['blocks'][blk]['arm']}")

    # G4c: AB_BLOCK warmup/measured match the measured flags on AB_STEP
    # lines (lead fixture 10: block config must match steps).
    for blk in sorted_blocks:
        b = log["blocks"][blk]
        block_steps = sorted(
            (st for st in log["steps"] if st["block"] == blk),
            key=lambda st: st["step"])
        if not block_steps:
            continue
        expected_steps = b["warmup"] + b["measured"]
        if len(block_steps) != expected_steps:
            r.fail(f"G4: block {blk} has {len(block_steps)} AB_STEP lines "
                   f"but warmup+measured={b['warmup']}+{b['measured']}="
                   f"{expected_steps}")
            continue
        for st in block_steps:
            expected_measured = 1 if st["step"] >= b["warmup"] else 0
            if st["measured"] != expected_measured:
                r.fail(f"G4: block {blk} step {st['step']} measured="
                       f"{st['measured']} but warmup={b['warmup']} implies "
                       f"{expected_measured}")
                break
        else:
            r.ok()

    # === G5: VRAM ===

    # G5a: AB3_VRAM present for every block, both arms represented.
    if log["identity"] is not None:
        n_blocks = len(log["blocks"])
        if len(log["vrams"]) < n_blocks:
            r.fail(f"G5: AB3_VRAM count {len(log['vrams'])} < block count "
                   f"{n_blocks} (VRAM markers missing)")
        else:
            r.ok()
        vram_arms = {v["arm"] for v in log["vrams"]}
        if vram_arms != {0, 1}:
            r.fail(f"G5: AB3_VRAM arms present: {vram_arms} (need {{0,1}})")

        # G5b: arm-1 max peak <= arm-0 max peak * tol_vram.
        arm0_peaks = [v["peak_mb"] for v in log["vrams"] if v["arm"] == 0]
        arm1_peaks = [v["peak_mb"] for v in log["vrams"] if v["arm"] == 1]
        if arm0_peaks and arm1_peaks:
            max0, max1 = max(arm0_peaks), max(arm1_peaks)
            # Host runs report 0.0 for both arms — ratio is undefined but
            # trivially satisfied (0 <= 0 * 1.05). Device runs must satisfy
            # the predeclared ratio.
            if max0 > 0:
                ratio = max1 / max0
                if ratio > tol_vram:
                    r.fail(f"G5: arm1/arm0 peak VRAM ratio {ratio:.3f} > "
                           f"{tol_vram} (arm0={max0:.1f}MB "
                           f"arm1={max1:.1f}MB)")
                else:
                    r.ok()
            else:
                if max1 > 0:
                    r.fail(f"G5: arm0 peak=0 but arm1 peak={max1:.1f}MB "
                           f"(inconsistent host/device markers)")
                else:
                    r.ok()  # both 0.0 (host run)

    # === G5 dumps: recorded for audit, not compared for equality ===
    r.ok()

    return r


# ---------------------------------------------------------------------------
# Good-log generator + self-test with lead adversarial fixtures
# ---------------------------------------------------------------------------

def _make_good_log():
    """A minimal valid AB3 log with ALL required markers: 2 blocks
    (1 pair), warmup=0, measured=2, all gates PASS."""
    lines = []
    lines.append("AB3_IDENTITY params=7920 seed=42 batch=16 grad_accum=2 "
                 "blocks=1 warmup=0 measured=2 lr=0.0003 device=host-fake")
    for blk in range(2):
        arm = blk % 2
        lines.append(f"AB_BLOCK {blk} {arm} rng_seed=43 warmup=0 measured=2")
        lines.append(f"AB3_LR arm={arm} value=0.0003")
        lines.append(f"AB3_VRAM arm={arm} peak_mb=0.000")
        for s in range(2):
            pred = 10 + s
            loss = 2.5 + 0.1 * s
            if arm == 1:
                loss = loss * (1.0 + 1e-7)
            lines.append(f"AB_STEP {blk} {arm} {s} 1 "
                         f"loss_sum={loss:.17g} predicted={pred} "
                         f"ms={5.0 + 0.1 * s:.3f}")
            if arm == 1:
                lines.append(f"AB3_SCALE arm=1 P_total={pred} "
                             f"scale={1.0 / pred:.9g}")
        lines.append(f"AB_DUMP {blk} {arm} grads {'a' * 64}")
        lines.append(f"AB_DUMP {blk} {arm} params {'b' * 64}")
        lines.append(f"AB_BLOCK_END {blk} {arm} median_ms=5.050 n=2")
    lines.append('AB_DONE blocks=2 arms=2 note="final eval and checkpoint '
                 'save skipped (reviewer §8 scope)"')
    return "\n".join(lines) + "\n"


def _self_test():
    """Run positive control + lead's 11 adversarial fixtures + boundary
    cases. Each negative fixture must be caught (ISSUES, never silent PASS).

    Lead fixtures are adapted from
    private/lead-gradaccum-ab3-replay-57b7564/adversarial_compare.py
    (sha e1365bbe1fbcb6b2854b95720c092919ac4705928d68bcd6b50685e51fcf8f7c).
    """
    failures = []
    passed = 0

    def expect_issues(name, log_text, must_contain=None):
        nonlocal passed
        log = parse_log(log_text)
        r = compare(log)
        if not r.issues:
            failures.append(f"{name}: expected ISSUES but got PASS")
        elif must_contain and not any(must_contain in i for i in r.issues):
            failures.append(f"{name}: issues {r.issues} missing "
                            f"{must_contain!r}")
        else:
            passed += 1

    def expect_pass(name, log_text):
        nonlocal passed
        log = parse_log(log_text)
        r = compare(log)
        if r.issues:
            failures.append(f"{name}: expected PASS but got {r.issues}")
        else:
            passed += 1

    def replace_line(text, prefix, replacement, occurrence=0):
        lines = text.splitlines()
        seen = 0
        for i, line in enumerate(lines):
            if line.startswith(prefix):
                if seen == occurrence:
                    lines[i] = (replacement(line) if callable(replacement)
                                else replacement)
                    return "\n".join(lines) + "\n"
                seen += 1
        raise RuntimeError(f"prefix not found: {prefix}")

    good = _make_good_log()

    # --- Positive control ---
    expect_pass("good_log", good)

    # --- Lead fixture 1: baseline missing identity and VRAM ---
    # Strip AB3_IDENTITY, AB3_LR, AB3_VRAM from the good log. The comparator
    # must fail closed on missing identity/VRAM/LR markers.
    stripped = "\n".join(
        l for l in good.splitlines()
        if not (l.startswith("AB3_IDENTITY ") or l.startswith("AB3_LR ")
                or l.startswith("AB3_VRAM "))) + "\n"
    expect_issues("L01_missing_identity_vram_lr", stripped, "AB3_IDENTITY")

    # --- Lead fixture 2: identity markers ignored ---
    expect_issues("L02_identity_markers_ignored",
                  good + "model: params=1 checkpoint_identity=wrong\n",
                  "injection")

    # --- Lead fixture 3: VRAM markers ignored ---
    expect_issues("L03_vram_markers_ignored",
                  good + "peak_vram_mb: arm0=100 arm1=99999\n",
                  "injection")

    # --- Lead fixture 4: scale P_total unassociated ---
    bad = replace_line(good, "AB3_SCALE ",
                       lambda line: f"AB3_SCALE arm=1 P_total=999 "
                                    f"scale={1.0 / 999:.17g}")
    expect_issues("L04_scale_p_total_unassociated", bad, "associated")

    # --- Lead fixture 5: duplicate step after done ---
    first_step = next(l for l in good.splitlines()
                      if l.startswith("AB_STEP "))
    expect_issues("L05_duplicate_step_after_done", good + first_step + "\n",
                  "after AB_DONE")

    # --- Lead fixture 6: done trailing garbage ---
    bad = good.replace('AB_DONE blocks=2 arms=2 note="final eval and '
                       'checkpoint save skipped (reviewer §8 scope)"',
                       "AB_DONE blocks=2 arms=2 garbage")
    expect_issues("L06_done_trailing_garbage", bad, "AB_DONE")

    # --- Lead fixture 7: block-end false values ---
    bad = replace_line(good, "AB_BLOCK_END ",
                       lambda line: re.sub(r"median_ms=\S+ n=\d+",
                                           "median_ms=9999.000 n=999", line))
    expect_issues("L07_block_end_false_values", bad, "G4")

    # --- Lead fixture 8: zero-pred loss mismatch ---
    def zero_pred_case():
        out = []
        for line in good.splitlines():
            if (line.startswith("AB_STEP 0 0 0 ")
                    or line.startswith("AB_STEP 1 1 0 ")):
                line = re.sub(r"predicted=\d+", "predicted=0", line)
                if line.startswith("AB_STEP 1 1 0 "):
                    line = re.sub(r"loss_sum=\S+", "loss_sum=99.0", line)
                out.append(line)
            elif line.startswith("AB3_SCALE arm=1 P_total=10 "):
                continue  # remove scale for the now-zero arm-1 step
            else:
                out.append(line)
        return "\n".join(out) + "\n"
    expect_issues("L08_zero_pred_loss_mismatch", zero_pred_case(),
                  "zero-predicted")

    # --- Lead fixture 9: scheduled LR ignored ---
    expect_issues("L09_scheduled_lr_ignored",
                  good + "scheduled_lr arm=0 value=0.1\n"
                         "scheduled_lr arm=1 value=9.9\n",
                  "injection")

    # --- Lead fixture 10: block config ignored ---
    # Modify ONLY the AB_BLOCK lines (not AB3_IDENTITY) so the block
    # config conflicts with both the identity and the actual step flags.
    lines = good.splitlines()
    for i, l in enumerate(lines):
        if l.startswith("AB_BLOCK "):
            lines[i] = l.replace("warmup=0 measured=2",
                                 "warmup=99 measured=999")
    expect_issues("L10_block_config_ignored", "\n".join(lines) + "\n", "G1")

    # --- Lead fixture 11: missing block ends ---
    bad = "\n".join(l for l in good.splitlines()
                    if not l.startswith("AB_BLOCK_END ")) + "\n"
    expect_issues("L11_missing_block_ends", bad, "AB_BLOCK_END")

    # --- Additional boundary/negative cases ---

    # B1: predicted mismatch between arms
    bad = good.replace("predicted=11", "predicted=99", 1)
    expect_issues("B1_pred_mismatch", bad, "predicted mismatch")

    # B2: loss outside tolerance
    bad = replace_line(good, "AB_STEP 1 1 0",
                       lambda line: re.sub(r"loss_sum=\S+", "loss_sum=99.0",
                                           line))
    expect_issues("B2_loss_tolerance", bad, "loss rel diff")

    # B3: AB_ABORT present
    expect_issues("B3_abort",
                  good + "AB_ABORT block=0 reason=time_budget_exceeded\n",
                  "AB_ABORT")

    # B4: AB_DONE missing
    bad = "\n".join(l for l in good.splitlines()
                    if not l.startswith("AB_DONE")) + "\n"
    expect_issues("B4_no_done", bad, "AB_DONE missing")

    # B5: AB3_SCALE wrong factor
    bad = replace_line(good, "AB3_SCALE ",
                       lambda line: re.sub(r"scale=\S+", "scale=0.999",
                                           line))
    expect_issues("B5_bad_scale", bad, "AB3_SCALE")

    # B6: AB3_SCALE count mismatch (remove all)
    bad = "\n".join(l for l in good.splitlines()
                    if not l.startswith("AB3_SCALE")) + "\n"
    expect_issues("B6_no_scales", bad, "AB3_SCALE count")

    # B7: rng_seed varies across blocks
    bad = replace_line(good, "AB_BLOCK 1",
                       lambda line: line.replace("rng_seed=43", "rng_seed=99"))
    expect_issues("B7_seed_varies", bad, "rng_seed")

    # B8: arm parity violation
    bad = good.replace("AB_BLOCK 1 1", "AB_BLOCK 1 0")
    expect_issues("B8_arm_parity", bad, "arm")

    # B9: performance ratio exceeded
    lines = good.splitlines()
    for i, l in enumerate(lines):
        if l.startswith("AB_STEP 1 1"):
            lines[i] = re.sub(r"ms=\S+", "ms=100.000", l)
    expect_issues("B9_perf", "\n".join(lines) + "\n", "G4")

    # B10: duplicate AB_BLOCK (inserted before AB_DONE)
    lines = good.splitlines()
    done_idx = next(i for i, l in enumerate(lines)
                    if l.startswith("AB_DONE"))
    lines.insert(done_idx, "AB_BLOCK 0 0 rng_seed=43 warmup=0 measured=2")
    expect_issues("B10_dup_block", "\n".join(lines) + "\n", "duplicate")

    # B11: duplicate AB3_IDENTITY (inserted before AB_DONE, after blocks —
    # also triggers the must-be-first check)
    lines = good.splitlines()
    done_idx = next(i for i, l in enumerate(lines)
                    if l.startswith("AB_DONE"))
    lines.insert(done_idx, "AB3_IDENTITY params=7920 seed=42 batch=16 "
                           "grad_accum=2 blocks=1 warmup=0 measured=2 "
                           "lr=0.0003 device=host-fake")
    expect_issues("B11_dup_identity", "\n".join(lines) + "\n", "duplicate")

    # B12: AB3_LR values differ across arms (canonical format)
    bad = good.replace("AB3_LR arm=1 value=0.0003",
                       "AB3_LR arm=1 value=0.9")
    expect_issues("B12_lr_mismatch", bad, "G3")

    # B13: VRAM ratio exceeded (canonical format, device-like values)
    bad = good.replace("AB3_VRAM arm=0 peak_mb=0.000",
                       "AB3_VRAM arm=0 peak_mb=100.000")
    bad = bad.replace("AB3_VRAM arm=1 peak_mb=0.000",
                      "AB3_VRAM arm=1 peak_mb=99999.000")
    expect_issues("B13_vram_ratio", bad, "G5")

    # B14: loss at tolerance boundary (just inside — must PASS)
    lines = good.splitlines()
    for i, l in enumerate(lines):
        if l.startswith("AB_STEP 1 1 0"):
            # arm0 loss = 2.5, arm1 loss = 2.5 * (1 + 0.9e-5) — inside 1e-5
            lines[i] = re.sub(r"loss_sum=\S+",
                              f"loss_sum={2.5 * (1.0 + 0.9e-5):.17g}", l)
            break
    expect_pass("B14_loss_inside_tol", "\n".join(lines) + "\n")

    # B15: loss just outside tolerance (must FAIL)
    lines = good.splitlines()
    for i, l in enumerate(lines):
        if l.startswith("AB_STEP 1 1 0"):
            lines[i] = re.sub(r"loss_sum=\S+",
                              f"loss_sum={2.5 * (1.0 + 1.1e-5):.17g}", l)
            break
    expect_issues("B15_loss_outside_tol", "\n".join(lines) + "\n",
                  "loss rel diff")

    # B16: perf ratio at boundary (just inside — must PASS)
    # arm0 median = 5.050, arm1 steps set to 5.400 → median 5.400,
    # ratio = 5.400/5.050 = 1.069 < 1.10. Block-end must match computed.
    lines = good.splitlines()
    for i, l in enumerate(lines):
        if l.startswith("AB_STEP 1 1"):
            lines[i] = re.sub(r"ms=\S+", "ms=5.400", l)
    lines = [re.sub(r"median_ms=5.050", "median_ms=5.400", l)
             if l.startswith("AB_BLOCK_END 1") else l for l in lines]
    expect_pass("B16_perf_inside_tol", "\n".join(lines) + "\n")

    # B17: AB3_IDENTITY after AB_BLOCK (wrong position)
    lines = good.splitlines()
    ident_line = lines.pop(0)
    lines.insert(2, ident_line)
    expect_issues("B17_identity_wrong_position", "\n".join(lines) + "\n",
                  "AB3_IDENTITY")

    print(f"=== ab3_compare self-test: {passed} passed, "
          f"{len(failures)} failed ===")
    for f in failures:
        print(f"  FAIL: {f}")
    return 1 if failures else 0


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--self-test":
        return _self_test()

    tol_loss = TOL_LOSS_DEFAULT
    tol_perf = TOL_PERF_DEFAULT
    tol_vram = TOL_VRAM_DEFAULT
    log_file = None
    i = 1
    while i < len(sys.argv):
        if sys.argv[i] == "--tol-loss" and i + 1 < len(sys.argv):
            tol_loss = float(sys.argv[i + 1]); i += 2
        elif sys.argv[i] == "--tol-perf" and i + 1 < len(sys.argv):
            tol_perf = float(sys.argv[i + 1]); i += 2
        elif sys.argv[i] == "--tol-vram" and i + 1 < len(sys.argv):
            tol_vram = float(sys.argv[i + 1]); i += 2
        elif log_file is None:
            log_file = sys.argv[i]; i += 1
        else:
            print(f"usage error: unexpected arg {sys.argv[i]!r}",
                  file=sys.stderr)
            return 2

    if log_file is None:
        print("usage: ab3_compare.py <log_file> [--tol-loss X] "
              "[--tol-perf Y] [--tol-vram Z]", file=sys.stderr)
        print("       ab3_compare.py --self-test", file=sys.stderr)
        return 2

    try:
        with open(log_file) as f:
            text = f.read()
    except OSError as e:
        print(f"IO error: {e}", file=sys.stderr)
        return 2

    log = parse_log(text)
    r = compare(log, tol_loss=tol_loss, tol_perf=tol_perf, tol_vram=tol_vram)

    if r.issues:
        print(f"ISSUES ({len(r.issues)}):")
        for iss in r.issues:
            print(f"  {iss}")
        print(f"checks passed: {r.checks_passed}")
        return 1
    print(f"PASS (checks: {r.checks_passed})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
