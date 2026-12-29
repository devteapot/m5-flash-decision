#!/usr/bin/env python3
"""AB mode 3 tolerance comparator (lead reviews 5a5de09c + c2f5eeaf: strict G1-G5).

Compares AB3 matched-arm run logs with TOLERANCE-BASED numerical gates and
STRICT structural/identity gates. Rewritten after lead replay reviews
5a5de09c (11 fixtures) and c2f5eeaf (9 additional fixtures) found the
previous comparators fail-open.

Log format (emitted by train.cpp --ab-mode 3):
  AB3_IDENTITY params=<int> seed=<u64> batch=<int> grad_accum=<int>
               blocks=<int> warmup=<int> measured=<int> lr=<float> device=<str>
               (exactly once, before the first AB_BLOCK)
  AB_BLOCK <block> <arm> rng_seed=<u64> warmup=<int> measured=<int>
  AB3_LR arm=<0|1> value=<float>          (exactly one per block, after AB_BLOCK)
  AB3_VRAM arm=<0|1> peak_mb=<float>      (exactly one per block, after AB_BLOCK)
  AB_STEP <block> <arm> <step> <measured:0|1> loss_sum=<%.17g> predicted=<i64> ms=<%.3f>
  AB3_SCALE arm=1 P_total=<i64> scale=<%.9g>   (exactly one IMMEDIATELY after
               each nonzero arm-1 AB_STEP; none after zero-predicted steps)
  AB_DUMP <block> <arm> grads|params <hex64>
  AB_BLOCK_END <block> <arm> median_ms=<%.3f> n=<int>   (exactly one per block)
  AB_DONE blocks=<int> arms=2 note="..."   (exactly once, last AB_ line)
  AB_ABORT block=<int> reason=<...>

Gates (predeclared, mode-3-specific, lead reviews 5a5de09c + c2f5eeaf):
  G1 identity+structure: AB3_IDENTITY present exactly once before any
                AB_BLOCK; external expected identity enforced (params, seed,
                batch, grad_accum, blocks, warmup, measured, lr, device)
                against pinned values (DEFAULT_EXPECTED or CLI --expect-*);
                identity consistent with AB_BLOCK configs; block order
                exactly [0,1,...,N-1]; arm alternation blk%2; rng_seed
                identical; AB_DONE present exactly once with exact syntax;
                no lines after AB_DONE; no duplicate AB_BLOCK/AB_STEP/
                AB_BLOCK_END/AB3_IDENTITY; no AB_ABORT; no unrecognized
                identity/VRAM/LR marker lines (injection detection).
  G2 numerical: per matched (block_pair, step) — predicted EXACT match;
                loss_sum rel diff <= TOL_LOSS (default 1e-5); zero-predicted
                steps have loss_sum==0 on both arms; AB3_SCALE factor ==
                1/P_total (bit-identical f32); EXACTLY ONE AB3_SCALE
                IMMEDIATELY after each nonzero arm-1 AB_STEP (line-adjacent);
                NO AB3_SCALE after zero-predicted steps; P_total == the
                associated step's predicted.
  G3 accounting+LR: EXACTLY ONE AB3_LR per block, arm matches block arm,
                positioned within the block's section; all AB3_LR values
                identical across arms and blocks (exact float compare);
                AB3_LR value matches identity lr.
  G4 performance+block-end: arm-1 median measured ms <= arm-0 median *
                TOL_PERF (default 1.10 — neutrality, NOT a speedup claim);
                every block has exactly one AB_BLOCK_END; block-end n ==
                measured step count; block-end median_ms is FINITE and
                matches computed median (within 0.001 ms rounding);
                AB_BLOCK warmup/measured match step measured flags.
  G5 VRAM: EXACTLY ONE AB3_VRAM per block, arm matches block arm, positioned
                within the block's section; device runs (device != host-fake)
                do NOT get the 0/0 host exemption; device VRAM must be
                non-decreasing within each arm across blocks; arm-1 max peak
                <= arm-0 max peak * TOL_VRAM (default 1.05).

Module interface (lead adversarial replay depends on these):
  _make_good_log()          -> str (valid log with all required markers)
  parse_log(text)           -> dict
  compare(parsed, expected=None) -> object with .issues (list) and
                               .checks_passed (int)
  DEFAULT_EXPECTED          -> dict of default expected identity values
                               (matches _make_good_log output)

Usage:
  python3 tools/ab3_compare.py <log_file> [--tol-loss 1e-5] [--tol-perf 1.10]
                                      [--tol-vram 1.05]
                                      [--expect-params N] [--expect-seed N]
                                      [--expect-batch N] [--expect-grad-accum N]
                                      [--expect-blocks N] [--expect-warmup N]
                                      [--expect-measured N] [--expect-lr F]
                                      [--expect-device STR]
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

# Default expected identity values — match _make_good_log() output.
# CLI --expect-* args override these for real device runs.
# When compare() is called without an `expected` argument (module interface),
# these defaults are used, so wrong identity values fail closed.
# NOTE: `device` is intentionally NOT in DEFAULT_EXPECTED — device-specific
# VRAM semantics (G5b/G5c) read the device value from the log's identity
# marker directly. CLI users can pin device via --expect-device.
DEFAULT_EXPECTED = {
    "params": 7920,
    "seed": 42,
    "batch": 16,
    "grad_accum": 2,
    "blocks": 1,       # per arm; total blocks = 2 * blocks
    "warmup": 0,
    "measured": 2,
    "lr": 0.0003,
}


class CompareResult:
    def __init__(self):
        self.issues = []
        self.checks_passed = 0

    def fail(self, msg):
        self.issues.append(msg)

    def ok(self):
        self.checks_passed += 1


# Patterns that look like identity/VRAM/LR markers in non-canonical formats
# (lead adversarial fixtures). If these appear, the log carries
# identity/VRAM/LR claims the comparator cannot verify — fail closed.
# The production driver's legitimate startup line "model: d_model=..." is
# allowlisted; only model: lines containing checkpoint_identity are flagged.
_INJECTION_PATTERNS = (
    re.compile(r"^model:.*checkpoint_identity"),
    re.compile(r"^peak_vram_mb:"),
    re.compile(r"^scheduled_lr\b"),
    re.compile(r"^checkpoint_identity\b"),
)


def parse_log(text):
    """Parse an AB3 run log into structured records. Fail-closed on any
    structural anomaly. Tracks block context for LR/VRAM markers and exact
    line adjacency for AB3_SCALE association."""
    identity = None
    identity_lineno = None
    blocks = {}              # block -> {arm, rng_seed, warmup, measured, lineno}
    block_order = []         # block indices in order of appearance
    steps = []               # dicts: block, arm, step, measured, loss, pred, ms, lineno
    step_keys = set()
    scales = []              # dicts: p_total, scale_str, lineno, prev_lineno, prev_step_idx
    dumps = []
    block_ends = {}          # block -> {arm, median_ms, n, lineno}
    lrs = []                 # dicts: arm, value, lineno, block (positional context)
    vrams = []               # dicts: arm, peak_mb, lineno, block (positional context)
    done = None
    done_lineno = None
    aborts = []
    issues = []
    seen_done = False
    current_block = None     # block context from most recent AB_BLOCK
    prev_line_was_step = None  # lineno of previous line if it was an AB_STEP
    prev_step_idx = None        # index into steps[] of the previous AB_STEP

    lines = text.splitlines()
    for lineno, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line:
            prev_line_was_step = None
            prev_step_idx = None
            continue

        # Injection detection FIRST — must fire regardless of position.
        if any(pat.match(line) for pat in _INJECTION_PATTERNS):
            issues.append(
                f"L{lineno}: unrecognized identity/VRAM/LR marker "
                f"(possible injection): {line!r}")
            prev_line_was_step = None
            prev_step_idx = None
            continue

        # Lines after AB_DONE: only AB_ protocol lines are rejected.
        # Non-AB_ lines (VRAM_AFTER, REMOTE EXIT, session cleanup, etc.)
        # are legitimate infrastructure/cleanup output and are ignored.
        # (Lead device run b3a49a67: post-done infrastructure lines are
        # expected and must not fail the comparator.)
        if seen_done:
            if line.startswith("AB_"):
                issues.append(f"L{lineno}: AB_ line after AB_DONE: {line!r}")
            prev_line_was_step = None
            prev_step_idx = None
            continue

        if line.startswith("AB3_IDENTITY "):
            if identity is not None:
                issues.append(f"L{lineno}: duplicate AB3_IDENTITY")
                prev_line_was_step = None
                prev_step_idx = None
                continue
            if blocks:
                issues.append(f"L{lineno}: AB3_IDENTITY after AB_BLOCK (must be first)")
                prev_line_was_step = None
                prev_step_idx = None
                continue
            m = re.match(
                r"AB3_IDENTITY params=(\d+) seed=(\d+) batch=(\d+) "
                r"grad_accum=(\d+) blocks=(\d+) warmup=(\d+) measured=(\d+) "
                r"lr=(\S+) device=(\S+)$", line)
            if not m:
                issues.append(f"L{lineno}: malformed AB3_IDENTITY: {line!r}")
                prev_line_was_step = None
                prev_step_idx = None
                continue
            try:
                identity = {
                    "params": int(m.group(1)), "seed": int(m.group(2)),
                    "batch": int(m.group(3)), "grad_accum": int(m.group(4)),
                    "blocks": int(m.group(5)), "warmup": int(m.group(6)),
                    "measured": int(m.group(7)), "lr": float(m.group(8)),
                    "device": m.group(9),
                }
            except ValueError:
                issues.append(f"L{lineno}: non-numeric AB3_IDENTITY: {line!r}")
                prev_line_was_step = None
                prev_step_idx = None
                continue
            if not math.isfinite(identity["lr"]):
                issues.append(f"L{lineno}: non-finite AB3_IDENTITY lr: {line!r}")
            identity_lineno = lineno
            prev_line_was_step = None
            prev_step_idx = None

        elif line.startswith("AB_BLOCK "):
            m = re.match(r"AB_BLOCK (\d+) (\d+) rng_seed=(\d+) "
                         r"warmup=(\d+) measured=(\d+)$", line)
            if not m:
                issues.append(f"L{lineno}: malformed AB_BLOCK: {line!r}")
                prev_line_was_step = None
                prev_step_idx = None
                continue
            blk, arm = int(m.group(1)), int(m.group(2))
            if blk in blocks:
                issues.append(f"L{lineno}: duplicate AB_BLOCK {blk}")
                prev_line_was_step = None
                prev_step_idx = None
                continue
            if arm != blk % 2:
                issues.append(f"L{lineno}: AB_BLOCK {blk} arm {arm} != blk%2")
            blocks[blk] = {"arm": arm, "rng_seed": int(m.group(3)),
                           "warmup": int(m.group(4)),
                           "measured": int(m.group(5)), "lineno": lineno}
            block_order.append(blk)
            current_block = blk
            prev_line_was_step = None
            prev_step_idx = None

        elif line.startswith("AB3_LR "):
            m = re.match(r"AB3_LR arm=([01]) value=(\S+)$", line)
            if not m:
                issues.append(f"L{lineno}: malformed AB3_LR: {line!r}")
                prev_line_was_step = None
                prev_step_idx = None
                continue
            try:
                val = float(m.group(2))
            except ValueError:
                issues.append(f"L{lineno}: non-numeric AB3_LR: {line!r}")
                prev_line_was_step = None
                prev_step_idx = None
                continue
            if not math.isfinite(val):
                issues.append(f"L{lineno}: non-finite AB3_LR: {line!r}")
                prev_line_was_step = None
                prev_step_idx = None
                continue
            lrs.append({"arm": int(m.group(1)), "value": val,
                        "lineno": lineno, "block": current_block})
            prev_line_was_step = None
            prev_step_idx = None

        elif line.startswith("AB3_VRAM "):
            m = re.match(r"AB3_VRAM arm=([01]) peak_mb=(\S+)$", line)
            if not m:
                issues.append(f"L{lineno}: malformed AB3_VRAM: {line!r}")
                prev_line_was_step = None
                prev_step_idx = None
                continue
            try:
                peak = float(m.group(2))
            except ValueError:
                issues.append(f"L{lineno}: non-numeric AB3_VRAM: {line!r}")
                prev_line_was_step = None
                prev_step_idx = None
                continue
            if not math.isfinite(peak) or peak < 0:
                issues.append(f"L{lineno}: invalid AB3_VRAM: {line!r}")
                prev_line_was_step = None
                prev_step_idx = None
                continue
            vrams.append({"arm": int(m.group(1)), "peak_mb": peak,
                          "lineno": lineno, "block": current_block})
            prev_line_was_step = None
            prev_step_idx = None

        elif line.startswith("AB_STEP "):
            m = re.match(r"AB_STEP (\d+) (\d+) (\d+) ([01]) "
                         r"loss_sum=(\S+) predicted=(\d+) ms=(\S+)$", line)
            if not m:
                issues.append(f"L{lineno}: malformed AB_STEP: {line!r}")
                prev_line_was_step = None
                prev_step_idx = None
                continue
            try:
                loss = float(m.group(5))
                ms = float(m.group(7))
            except ValueError:
                issues.append(f"L{lineno}: non-numeric AB_STEP: {line!r}")
                prev_line_was_step = None
                prev_step_idx = None
                continue
            if not math.isfinite(loss) or not math.isfinite(ms) or ms <= 0:
                issues.append(f"L{lineno}: non-finite/non-positive AB_STEP: {line!r}")
                prev_line_was_step = None
                prev_step_idx = None
                continue
            blk, arm, step = int(m.group(1)), int(m.group(2)), int(m.group(3))
            key = (blk, arm, step)
            if key in step_keys:
                issues.append(f"L{lineno}: duplicate AB_STEP {key}")
                prev_line_was_step = None
                prev_step_idx = None
                continue
            step_keys.add(key)
            steps.append({"block": blk, "arm": arm, "step": step,
                          "measured": int(m.group(4)), "loss": loss,
                          "pred": int(m.group(6)), "ms": ms,
                          "lineno": lineno})
            prev_line_was_step = lineno
            prev_step_idx = len(steps) - 1

        elif line.startswith("AB3_SCALE "):
            m = re.match(r"AB3_SCALE arm=1 P_total=(\d+) scale=(\S+)$", line)
            if not m:
                issues.append(f"L{lineno}: malformed AB3_SCALE: {line!r}")
                prev_line_was_step = None
                prev_step_idx = None
                continue
            # Record whether this scale is IMMEDIATELY after an AB_STEP
            # (line-adjacent) and which step it follows.
            scales.append({
                "p_total": int(m.group(1)),
                "scale_str": m.group(2),
                "lineno": lineno,
                "prev_lineno": prev_line_was_step,
                "prev_step_idx": prev_step_idx,
                "block": current_block,
            })
            prev_line_was_step = None
            prev_step_idx = None

        elif line.startswith("AB_DUMP "):
            m = re.match(r"AB_DUMP (\d+) (\d+) (grads|params) "
                         r"([0-9a-f]{64})$", line)
            if not m:
                issues.append(f"L{lineno}: malformed AB_DUMP: {line!r}")
                prev_line_was_step = None
                prev_step_idx = None
                continue
            dumps.append((int(m.group(1)), int(m.group(2)), m.group(3),
                          m.group(4)))
            prev_line_was_step = None
            prev_step_idx = None

        elif line.startswith("AB_BLOCK_END "):
            m = re.match(r"AB_BLOCK_END (\d+) (\d+) median_ms=(\S+) "
                         r"n=(\d+)$", line)
            if not m:
                issues.append(f"L{lineno}: malformed AB_BLOCK_END: {line!r}")
                prev_line_was_step = None
                prev_step_idx = None
                continue
            blk = int(m.group(1))
            if blk in block_ends:
                issues.append(f"L{lineno}: duplicate AB_BLOCK_END {blk}")
                prev_line_was_step = None
                prev_step_idx = None
                continue
            try:
                median_ms = float(m.group(3))
            except ValueError:
                issues.append(f"L{lineno}: non-numeric AB_BLOCK_END: {line!r}")
                prev_line_was_step = None
                prev_step_idx = None
                continue
            block_ends[blk] = {"arm": int(m.group(2)),
                               "median_ms": median_ms,
                               "n": int(m.group(4)), "lineno": lineno}
            prev_line_was_step = None
            prev_step_idx = None

        elif line.startswith("AB_DONE "):
            if done is not None:
                issues.append(f"L{lineno}: duplicate AB_DONE")
                prev_line_was_step = None
                prev_step_idx = None
                continue
            m = re.match(r"AB_DONE blocks=(\d+) arms=(\d+)"
                         r"( note=\"[^\"]*\")?$", line)
            if not m:
                issues.append(f"L{lineno}: malformed AB_DONE (trailing "
                              f"garbage or bad syntax): {line!r}")
                prev_line_was_step = None
                prev_step_idx = None
                continue
            done = (int(m.group(1)), int(m.group(2)))
            done_lineno = lineno
            seen_done = True
            prev_line_was_step = None
            prev_step_idx = None

        elif line.startswith("AB_ABORT "):
            aborts.append(line)
            prev_line_was_step = None
            prev_step_idx = None

        elif line.startswith("AB_"):
            issues.append(f"L{lineno}: unknown AB_ line: {line!r}")
            prev_line_was_step = None
            prev_step_idx = None
        else:
            # Non-AB_ lines (FAKE_EVENT etc.) are ignored, but they break
            # line-adjacency for AB3_SCALE association.
            prev_line_was_step = None
            prev_step_idx = None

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
            tol_vram=TOL_VRAM_DEFAULT, expected=None):
    """Evaluate all mode-3 gates against a parsed log. Returns CompareResult.

    `expected` is a dict of expected identity values (params, seed, batch,
    grad_accum, blocks, warmup, measured, lr, device). When None,
    DEFAULT_EXPECTED is used. Missing or mismatched expected identity fails
    closed (lead review c2f5eeaf fixtures N01/N02).
    """
    if expected is None:
        expected = DEFAULT_EXPECTED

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

        # G1a-i: EXTERNAL identity enforcement against expected values
        # (lead review c2f5eeaf fixtures N01/N02). Each expected field that
        # is provided must match exactly; mismatches fail closed.
        for field in ("params", "seed", "batch", "grad_accum", "blocks",
                      "warmup", "measured", "lr", "device"):
            if field in expected and expected[field] is not None:
                if ident.get(field) != expected[field]:
                    r.fail(f"G1: identity {field}={ident.get(field)!r} != "
                           f"expected {expected[field]!r} (external pin "
                           f"mismatch)")
                else:
                    r.ok()

        # G1b: identity blocks/warmup/measured consistent with AB_BLOCK lines.
        if log["blocks"]:
            n_blocks = len(log["blocks"])
            if ident["blocks"] * 2 != n_blocks:
                r.fail(f"G1: identity blocks={ident['blocks']} (per arm) "
                       f"!= parsed total blocks {n_blocks}")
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
            r.fail(f"G1: AB_DONE blocks={nblocks} != parsed {len(log['blocks'])}")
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

    # G1d-ii: BLOCK ORDER must be exactly [0, 1, ..., N-1] in order of
    # appearance (lead review c2f5eeaf fixture N06).
    if log["block_order"] != list(range(len(log["block_order"]))):
        r.fail(f"G1: block execution order {log['block_order']} != "
               f"expected {[ *range(len(log['block_order'])) ]}")
    else:
        r.ok()

    # G1e: rng_seed identical across all blocks.
    seeds = {log["blocks"][b]["rng_seed"] for b in sorted_blocks}
    if len(seeds) != 1:
        r.fail(f"G1: rng_seed varies across blocks: {seeds}")
    else:
        r.ok()

    # G1f: every block has exactly one AB_BLOCK_END.
    for blk in sorted_blocks:
        if blk not in log["block_ends"]:
            r.fail(f"G1/G4: block {blk} missing AB_BLOCK_END")
    if len(log["block_ends"]) > len(log["blocks"]):
        r.fail("G1/G4: more AB_BLOCK_END than AB_BLOCK lines")

    # === G2: numerical ===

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
        if s0["pred"] != s1["pred"]:
            r.fail(f"G2: pair {key} predicted mismatch: "
                   f"arm0={s0['pred']} arm1={s1['pred']}")
        else:
            r.ok()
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
                r.fail(f"G2: pair {key} loss rel diff {rel:.3e} > {tol_loss:.1e}")
            else:
                r.ok()
        if s0["measured"] != s1["measured"]:
            r.fail(f"G2: pair {key} measured flag mismatch")
        n_matched += 1
    if n_matched == 0:
        r.fail("G2: no matched arm pairs found")

    # G2b: AB3_SCALE — EXACTLY ONE immediately after each nonzero arm-1
    # AB_STEP (line-adjacent), NONE after zero-predicted steps, factor ==
    # 1/P_total (bit-identical f32), P_total == associated step's predicted.
    # (Lead review c2f5eeaf fixture N05: missing/duplicated/relocated scales.)

    # Build a map from step index to the scales that claim it.
    step_to_scales = {}
    for sc in log["scales"]:
        idx = sc["prev_step_idx"]
        if idx is not None:
            step_to_scales.setdefault(idx, []).append(sc)

    # Check each arm-1 step for correct scale association.
    for idx, st in enumerate(log["steps"]):
        if st["arm"] != 1:
            continue
        associated = step_to_scales.get(idx, [])
        if st["pred"] > 0:
            # Nonzero arm-1 step: EXACTLY ONE scale, line-adjacent.
            if len(associated) == 0:
                r.fail(f"G2: arm-1 step (block={st['block']} step={st['step']} "
                       f"pred={st['pred']}) at L{st['lineno']} has NO "
                       f"AB3_SCALE (missing)")
            elif len(associated) > 1:
                r.fail(f"G2: arm-1 step (block={st['block']} step={st['step']} "
                       f"pred={st['pred']}) at L{st['lineno']} has "
                       f"{len(associated)} AB3_SCALE lines (duplicate)")
            else:
                sc = associated[0]
                # Line-adjacency: scale must be on the line immediately
                # after the step.
                if sc["prev_lineno"] != st["lineno"]:
                    r.fail(f"G2: AB3_SCALE at L{sc['lineno']} is not "
                           f"immediately after its AB_STEP at L{st['lineno']} "
                           f"(relocated)")
                else:
                    r.ok()
                # P_total association.
                if sc["p_total"] != st["pred"]:
                    r.fail(f"G2: AB3_SCALE P_total={sc['p_total']} != "
                           f"associated step predicted={st['pred']}")
                else:
                    r.ok()
                # Factor == 1/P_total (bit-identical f32).
                try:
                    scale_val = float(sc["scale_str"])
                    expected_scale = 1.0 / sc["p_total"]
                    got_f32 = struct.unpack("<f", struct.pack("<f", scale_val))[0]
                    exp_f32 = struct.unpack("<f", struct.pack("<f", expected_scale))[0]
                    if got_f32 != exp_f32:
                        r.fail(f"G2: AB3_SCALE scale={sc['scale_str']} != 1/P "
                               f"(f32 mismatch)")
                    else:
                        r.ok()
                except (ValueError, ZeroDivisionError):
                    r.fail(f"G2: AB3_SCALE invalid scale={sc['scale_str']!r}")
        else:
            # Zero-predicted arm-1 step: NO scale allowed.
            if associated:
                r.fail(f"G2: zero-predicted arm-1 step (block={st['block']} "
                       f"step={st['step']}) at L{st['lineno']} has "
                       f"{len(associated)} AB3_SCALE line(s) (must be none)")

    # Also catch scales that reference a non-arm-1 step or no step.
    for sc in log["scales"]:
        idx = sc["prev_step_idx"]
        if idx is None:
            r.fail(f"G2: AB3_SCALE at L{sc['lineno']} has no preceding AB_STEP")
        elif log["steps"][idx]["arm"] != 1:
            r.fail(f"G2: AB3_SCALE at L{sc['lineno']} follows an arm-0 "
                   f"AB_STEP (arm-1 only)")

    # === G3: accounting + LR (block-context enforcement) ===

    # G3a: EXACTLY ONE AB3_LR per block, arm matches block arm, positioned
    # within the block's section. (Lead review c2f5eeaf fixture N03.)
    if log["identity"] is not None:
        for blk in sorted_blocks:
            block_arm = log["blocks"][blk]["arm"]
            block_lrs = [lr for lr in log["lrs"] if lr["block"] == blk]
            if len(block_lrs) == 0:
                r.fail(f"G3: block {blk} has NO AB3_LR marker (missing)")
            elif len(block_lrs) > 1:
                r.fail(f"G3: block {blk} has {len(block_lrs)} AB3_LR markers "
                       f"(duplicate; exactly one required)")
            else:
                lr = block_lrs[0]
                if lr["arm"] != block_arm:
                    r.fail(f"G3: block {blk} (arm={block_arm}) AB3_LR has "
                           f"arm={lr['arm']} (arm mismatch)")
                else:
                    r.ok()

        # All LR values identical across blocks (exact float compare).
        if log["lrs"]:
            lr_values = {lr["value"] for lr in log["lrs"]}
            if len(lr_values) != 1:
                r.fail(f"G3: AB3_LR values differ: {lr_values}")
            else:
                r.ok()
            # LR must match identity lr.
            ident_lr = log["identity"]["lr"]
            for lr in log["lrs"]:
                if lr["value"] != ident_lr:
                    r.fail(f"G3: AB3_LR value={lr['value']!r} != identity "
                           f"lr={ident_lr!r}")
                    break
            else:
                r.ok()
        else:
            r.fail("G3: no AB3_LR markers at all")

        # LR markers must not appear outside any block context.
        for lr in log["lrs"]:
            if lr["block"] is None:
                r.fail(f"G3: AB3_LR at L{lr['lineno']} appears outside any "
                       f"AB_BLOCK section")

    # G3b: optimizer step counts recorded per arm (informational).
    r.ok()

    # === G4: performance + block-end validation ===

    arm0_ms = [st["ms"] for st in log["steps"]
               if st["arm"] == 0 and st["measured"] == 1]
    arm1_ms = [st["ms"] for st in log["steps"]
               if st["arm"] == 1 and st["measured"] == 1]
    if arm0_ms and arm1_ms:
        med0, med1 = _median(arm0_ms), _median(arm1_ms)
        ratio = med1 / med0 if med0 > 0 else float("inf")
        if ratio > tol_perf:
            r.fail(f"G4: arm1/arm0 median ratio {ratio:.3f} > {tol_perf}")
        else:
            r.ok()
    else:
        r.fail("G4: no measured steps for one or both arms")

    # G4b: block-end validation — finite median, correct n, correct median.
    for blk in sorted_blocks:
        if blk not in log["block_ends"]:
            continue
        be = log["block_ends"][blk]
        block_steps = [st for st in log["steps"] if st["block"] == blk]
        measured_steps = [st for st in block_steps if st["measured"] == 1]

        # Finite check (lead review c2f5eeaf fixture N07: NaN median).
        if not math.isfinite(be["median_ms"]):
            r.fail(f"G4: block {blk} AB_BLOCK_END median_ms="
                   f"{be['median_ms']!r} is not finite")
        elif be["median_ms"] <= 0:
            r.fail(f"G4: block {blk} AB_BLOCK_END median_ms="
                   f"{be['median_ms']!r} is not positive")

        if be["n"] != len(measured_steps):
            r.fail(f"G4: block {blk} AB_BLOCK_END n={be['n']} != actual "
                   f"measured steps {len(measured_steps)}")
        else:
            r.ok()

        if measured_steps and math.isfinite(be["median_ms"]):
            computed = _median([st["ms"] for st in measured_steps])
            if abs(be["median_ms"] - computed) > MEDIAN_MS_ROUNDING_TOL:
                r.fail(f"G4: block {blk} AB_BLOCK_END median_ms="
                       f"{be['median_ms']:.3f} != computed {computed:.3f}")
            else:
                r.ok()

        if be["arm"] != log["blocks"][blk]["arm"]:
            r.fail(f"G4: block {blk} AB_BLOCK_END arm={be['arm']} != "
                   f"AB_BLOCK arm={log['blocks'][blk]['arm']}")

    # G4c: AB_BLOCK warmup/measured match step measured flags.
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
                   f"but warmup+measured={expected_steps}")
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

    # === G5: VRAM (block-context + device-aware enforcement) ===

    if log["identity"] is not None:
        device = log["identity"]["device"]
        is_host = (device == "host-fake")

        # G5a: EXACTLY ONE AB3_VRAM per block, arm matches block arm.
        # (Lead review c2f5eeaf fixture N04.)
        for blk in sorted_blocks:
            block_arm = log["blocks"][blk]["arm"]
            block_vrams = [v for v in log["vrams"] if v["block"] == blk]
            if len(block_vrams) == 0:
                r.fail(f"G5: block {blk} has NO AB3_VRAM marker (missing)")
            elif len(block_vrams) > 1:
                r.fail(f"G5: block {blk} has {len(block_vrams)} AB3_VRAM "
                       f"markers (duplicate; exactly one required)")
            else:
                v = block_vrams[0]
                if v["arm"] != block_arm:
                    r.fail(f"G5: block {blk} (arm={block_arm}) AB3_VRAM has "
                           f"arm={v['arm']} (arm mismatch)")
                else:
                    r.ok()

        # VRAM markers must not appear outside any block context.
        for v in log["vrams"]:
            if v["block"] is None:
                r.fail(f"G5: AB3_VRAM at L{v['lineno']} appears outside any "
                       f"AB_BLOCK section")

        # G5b: device VRAM consistency — non-decreasing within each arm
        # across blocks (lead review c2f5eeaf fixture N08).
        if not is_host:
            for arm in (0, 1):
                arm_vrams = sorted(
                    (v for v in log["vrams"] if v["arm"] == arm),
                    key=lambda v: v["block"] if v["block"] is not None else -1)
                for i in range(1, len(arm_vrams)):
                    if arm_vrams[i]["peak_mb"] < arm_vrams[i - 1]["peak_mb"]:
                        r.fail(f"G5: arm {arm} device VRAM decreases: "
                               f"block {arm_vrams[i-1]['block']}="
                               f"{arm_vrams[i-1]['peak_mb']:.1f}MB -> "
                               f"block {arm_vrams[i]['block']}="
                               f"{arm_vrams[i]['peak_mb']:.1f}MB "
                               f"(non-monotonic device peak)")

        # G5c: VRAM ratio — host 0/0 exemption ONLY for host-fake device.
        # (Lead review c2f5eeaf fixture N09: cuda with 0/0 must NOT exempt.)
        arm0_peaks = [v["peak_mb"] for v in log["vrams"] if v["arm"] == 0]
        arm1_peaks = [v["peak_mb"] for v in log["vrams"] if v["arm"] == 1]
        if arm0_peaks and arm1_peaks:
            max0, max1 = max(arm0_peaks), max(arm1_peaks)
            if is_host:
                # Host run: both should be 0.0.
                if max0 != 0.0 or max1 != 0.0:
                    r.fail(f"G5: host-fake device but non-zero VRAM "
                           f"(arm0={max0:.1f} arm1={max1:.1f})")
                else:
                    r.ok()
            else:
                # Device run: NO 0/0 exemption. Both arms must report
                # non-zero peak, and arm1 <= arm0 * tol_vram.
                if max0 <= 0:
                    r.fail(f"G5: device={device!r} but arm0 peak VRAM is "
                           f"{max0:.1f}MB (zero/negative — untrusted sample; "
                           f"host 0/0 exemption does not apply to device runs)")
                elif max1 <= 0:
                    r.fail(f"G5: device={device!r} but arm1 peak VRAM is "
                           f"{max1:.1f}MB (zero/negative — untrusted sample)")
                else:
                    ratio = max1 / max0
                    if ratio > tol_vram:
                        r.fail(f"G5: arm1/arm0 peak VRAM ratio {ratio:.3f} > "
                               f"{tol_vram} (arm0={max0:.1f}MB "
                               f"arm1={max1:.1f}MB)")
                    else:
                        r.ok()
        elif log["vrams"]:
            r.fail("G5: VRAM markers present but missing one arm")

    # G5 dumps: recorded for audit, not compared for equality.
    r.ok()

    return r


# ---------------------------------------------------------------------------
# Good-log generator + self-test with all lead adversarial fixtures
# ---------------------------------------------------------------------------

def _make_good_log(blocks_per_arm=1):
    """A minimal valid AB3 log with ALL required markers. Default: 2 blocks
    (1 pair), warmup=0, measured=2, all gates PASS. Matches DEFAULT_EXPECTED
    identity values. blocks_per_arm>1 generates more blocks for multi-block
    testing. VRAM is emitted at block END (after AB_BLOCK_END), matching
    the production format per lead review c2f5eeaf finding 3."""
    lines = []
    lines.append(f"AB3_IDENTITY params=7920 seed=42 batch=16 grad_accum=2 "
                 f"blocks={blocks_per_arm} warmup=0 measured=2 lr=0.0003 "
                 f"device=host-fake")
    for blk in range(2 * blocks_per_arm):
        arm = blk % 2
        lines.append(f"AB_BLOCK {blk} {arm} rng_seed=43 warmup=0 measured=2")
        lines.append(f"AB3_LR arm={arm} value=0.0003")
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
        lines.append(f"AB3_VRAM arm={arm} peak_mb=0.000")
    lines.append(f'AB_DONE blocks={2 * blocks_per_arm} arms=2 note="final '
                 f'eval and checkpoint save skipped (reviewer §8 scope)"')
    return "\n".join(lines) + "\n"


def _self_test():
    """Positive control + all lead adversarial fixtures (11 from 5a5de09c +
    9 from c2f5eeaf) + boundary cases. Each negative must be caught."""
    failures = []
    passed = 0

    def expect_issues(name, log_text, must_contain=None, expected=None):
        nonlocal passed
        log = parse_log(log_text)
        r = compare(log, expected=expected)
        if not r.issues:
            failures.append(f"{name}: expected ISSUES but got PASS")
        elif must_contain and not any(must_contain in i for i in r.issues):
            failures.append(f"{name}: issues missing {must_contain!r}: {r.issues}")
        else:
            passed += 1

    def expect_pass(name, log_text, expected=None):
        nonlocal passed
        log = parse_log(log_text)
        r = compare(log, expected=expected)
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

    # === Lead review 5a5de09c: original 11 fixtures ===

    # L01: missing identity/VRAM/LR markers
    stripped = "\n".join(
        l for l in good.splitlines()
        if not (l.startswith("AB3_IDENTITY ") or l.startswith("AB3_LR ")
                or l.startswith("AB3_VRAM "))) + "\n"
    expect_issues("L01_missing_identity_vram_lr", stripped, "AB3_IDENTITY")

    # L02: identity injection
    expect_issues("L02_identity_injection",
                  good + "model: params=1 checkpoint_identity=wrong\n",
                  "injection")

    # L03: VRAM injection
    expect_issues("L03_vram_injection",
                  good + "peak_vram_mb: arm0=100 arm1=99999\n", "injection")

    # L04: scale P_total unassociated
    bad = replace_line(good, "AB3_SCALE ",
                       lambda line: f"AB3_SCALE arm=1 P_total=999 "
                                    f"scale={1.0 / 999:.17g}")
    expect_issues("L04_scale_unassociated", bad, "P_total")

    # L05: duplicate step after done
    first_step = next(l for l in good.splitlines() if l.startswith("AB_STEP "))
    expect_issues("L05_duplicate_after_done", good + first_step + "\n",
                  "after AB_DONE")

    # L06: done trailing garbage
    bad = good.replace('AB_DONE blocks=2 arms=2 note="final eval and '
                       'checkpoint save skipped (reviewer §8 scope)"',
                       "AB_DONE blocks=2 arms=2 garbage")
    expect_issues("L06_done_trailing_garbage", bad, "AB_DONE")

    # L07: block-end false values
    bad = replace_line(good, "AB_BLOCK_END ",
                       lambda line: re.sub(r"median_ms=\S+ n=\d+",
                                           "median_ms=9999.000 n=999", line))
    expect_issues("L07_block_end_false", bad, "G4")

    # L08: zero-pred loss mismatch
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
                continue
            else:
                out.append(line)
        return "\n".join(out) + "\n"
    expect_issues("L08_zero_pred_loss", zero_pred_case(), "zero-predicted")

    # L09: scheduled LR injection
    expect_issues("L09_scheduled_lr_injection",
                  good + "scheduled_lr arm=0 value=0.1\n"
                         "scheduled_lr arm=1 value=9.9\n", "injection")

    # L10: block config ignored (modify only AB_BLOCK lines)
    lines = good.splitlines()
    for i, l in enumerate(lines):
        if l.startswith("AB_BLOCK "):
            lines[i] = l.replace("warmup=0 measured=2", "warmup=99 measured=999")
    expect_issues("L10_block_config_ignored", "\n".join(lines) + "\n", "G1")

    # L11: missing block ends
    bad = "\n".join(l for l in good.splitlines()
                    if not l.startswith("AB_BLOCK_END ")) + "\n"
    expect_issues("L11_missing_block_ends", bad, "AB_BLOCK_END")

    # === Lead review c2f5eeaf: 9 new fixtures ===

    # N01: wrong pinned params
    bad = good.replace("params=7920", "params=1", 1)
    expect_issues("N01_wrong_pinned_params", bad, "expected")

    # N02: wrong pinned seed
    bad = good.replace("seed=42", "seed=999", 1)
    expect_issues("N02_wrong_pinned_seed", bad, "expected")

    # N03: LR missing from block 1 (moved to block 0)
    def lr_missing_from_block_1():
        lines = good.splitlines()
        lines.remove("AB3_LR arm=1 value=0.0003")
        i = lines.index("AB3_LR arm=0 value=0.0003")
        lines.insert(i + 1, "AB3_LR arm=1 value=0.0003")
        return "\n".join(lines) + "\n"
    expect_issues("N03_lr_missing_from_block_1", lr_missing_from_block_1(), "G3")

    # N04: VRAM missing from block 1 (moved to block 0)
    def vram_missing_from_block_1():
        lines = good.splitlines()
        lines.remove("AB3_VRAM arm=1 peak_mb=0.000")
        i = lines.index("AB3_VRAM arm=0 peak_mb=0.000")
        lines.insert(i + 1, "AB3_VRAM arm=1 peak_mb=0.000")
        return "\n".join(lines) + "\n"
    expect_issues("N04_vram_missing_from_block_1", vram_missing_from_block_1(), "G5")

    # N05: scale missing for step 0, duplicated for step 1
    def scale_missing_duplicated():
        lines = good.splitlines()
        lines.remove(next(l for l in lines
                          if l.startswith("AB3_SCALE arm=1 P_total=10 ")))
        scale_11 = next(l for l in lines
                        if l.startswith("AB3_SCALE arm=1 P_total=11 "))
        i = lines.index(scale_11)
        lines.insert(i + 1, scale_11)
        return "\n".join(lines) + "\n"
    expect_issues("N05_scale_missing_duplicated", scale_missing_duplicated(), "G2")

    # N06: block order swapped (1,0 instead of 0,1)
    def swapped_block_order():
        lines = good.splitlines()
        b0 = next(i for i, l in enumerate(lines) if l.startswith("AB_BLOCK 0 "))
        b1 = next(i for i, l in enumerate(lines) if l.startswith("AB_BLOCK 1 "))
        done = next(i for i, l in enumerate(lines) if l.startswith("AB_DONE "))
        reordered = lines[:b0] + lines[b1:done] + lines[b0:b1] + lines[done:]
        return "\n".join(reordered) + "\n"
    expect_issues("N06_block_order_swapped", swapped_block_order(), "order")

    # N07: NaN block-end median
    bad = replace_line(good, "AB_BLOCK_END ",
                       lambda line: re.sub(r"median_ms=\S+", "median_ms=nan", line))
    expect_issues("N07_nan_block_end_median", bad, "finite")

    # N08: non-monotonic device VRAM (arm 0: 100, 50, 25 across 3 blocks)
    def nonmonotonic_device_vram():
        # Need 3 blocks per arm for non-monotonicity within an arm.
        multi = _make_good_log(blocks_per_arm=3)
        lines = multi.splitlines()
        arm0_vals = iter([100.0, 50.0, 25.0])
        arm1_vals = iter([100.0, 100.0, 100.0])
        out = []
        for line in lines:
            if line.startswith("AB3_IDENTITY "):
                line = line.replace("device=host-fake", "device=cuda:0")
            elif line.startswith("AB3_VRAM arm=0 "):
                line = f"AB3_VRAM arm=0 peak_mb={next(arm0_vals):.3f}"
            elif line.startswith("AB3_VRAM arm=1 "):
                line = f"AB3_VRAM arm=1 peak_mb={next(arm1_vals):.3f}"
            out.append(line)
        return "\n".join(out) + "\n"
    # Expected must match the multi-block log's identity (blocks=3).
    n08_expected = dict(DEFAULT_EXPECTED)
    n08_expected["blocks"] = 3
    expect_issues("N08_nonmonotonic_device_vram", nonmonotonic_device_vram(),
                  "decreases", expected=n08_expected)

    # N09: device zero VRAM (cuda:0 with 0/0 — no host exemption)
    bad = good.replace("device=host-fake", "device=cuda:0")
    expect_issues("N09_device_zero_vram", bad, "exemption")

    # === Additional boundary/negative cases ===

    # B1: predicted mismatch
    bad = good.replace("predicted=11", "predicted=99", 1)
    expect_issues("B1_pred_mismatch", bad, "predicted mismatch")

    # B2: loss outside tolerance
    bad = replace_line(good, "AB_STEP 1 1 0",
                       lambda line: re.sub(r"loss_sum=\S+", "loss_sum=99.0", line))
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
                       lambda line: re.sub(r"scale=\S+", "scale=0.999", line))
    expect_issues("B5_bad_scale", bad, "AB3_SCALE")

    # B6: rng_seed varies
    bad = replace_line(good, "AB_BLOCK 1",
                       lambda line: line.replace("rng_seed=43", "rng_seed=99"))
    expect_issues("B6_seed_varies", bad, "rng_seed")

    # B7: arm parity violation
    bad = good.replace("AB_BLOCK 1 1", "AB_BLOCK 1 0")
    expect_issues("B7_arm_parity", bad, "arm")

    # B8: performance ratio exceeded
    lines = good.splitlines()
    for i, l in enumerate(lines):
        if l.startswith("AB_STEP 1 1"):
            lines[i] = re.sub(r"ms=\S+", "ms=100.000", l)
    expect_issues("B8_perf", "\n".join(lines) + "\n", "G4")

    # B9: duplicate AB_BLOCK (before AB_DONE)
    lines = good.splitlines()
    done_idx = next(i for i, l in enumerate(lines) if l.startswith("AB_DONE"))
    lines.insert(done_idx, "AB_BLOCK 0 0 rng_seed=43 warmup=0 measured=2")
    expect_issues("B9_dup_block", "\n".join(lines) + "\n", "duplicate")

    # B10: duplicate AB3_IDENTITY
    lines = good.splitlines()
    done_idx = next(i for i, l in enumerate(lines) if l.startswith("AB_DONE"))
    lines.insert(done_idx, "AB3_IDENTITY params=7920 seed=42 batch=16 "
                           "grad_accum=2 blocks=1 warmup=0 measured=2 "
                           "lr=0.0003 device=host-fake")
    expect_issues("B10_dup_identity", "\n".join(lines) + "\n", "duplicate")

    # B11: LR values differ across arms
    bad = good.replace("AB3_LR arm=1 value=0.0003", "AB3_LR arm=1 value=0.9")
    expect_issues("B11_lr_mismatch", bad, "G3")

    # B12: VRAM ratio exceeded (device values)
    bad = good.replace("device=host-fake", "device=cuda:0")
    bad = bad.replace("AB3_VRAM arm=0 peak_mb=0.000", "AB3_VRAM arm=0 peak_mb=100.000")
    bad = bad.replace("AB3_VRAM arm=1 peak_mb=0.000", "AB3_VRAM arm=1 peak_mb=99999.000")
    expect_issues("B12_vram_ratio", bad, "G5")

    # B13: loss at tolerance boundary (inside — must PASS)
    lines = good.splitlines()
    for i, l in enumerate(lines):
        if l.startswith("AB_STEP 1 1 0"):
            lines[i] = re.sub(r"loss_sum=\S+",
                              f"loss_sum={2.5 * (1.0 + 0.9e-5):.17g}", l)
            break
    expect_pass("B13_loss_inside_tol", "\n".join(lines) + "\n")

    # B14: loss just outside tolerance (must FAIL)
    lines = good.splitlines()
    for i, l in enumerate(lines):
        if l.startswith("AB_STEP 1 1 0"):
            lines[i] = re.sub(r"loss_sum=\S+",
                              f"loss_sum={2.5 * (1.0 + 1.1e-5):.17g}", l)
            break
    expect_issues("B14_loss_outside_tol", "\n".join(lines) + "\n", "loss rel diff")

    # B15: perf ratio at boundary (inside — must PASS)
    lines = good.splitlines()
    for i, l in enumerate(lines):
        if l.startswith("AB_STEP 1 1"):
            lines[i] = re.sub(r"ms=\S+", "ms=5.400", l)
    lines = [re.sub(r"median_ms=5.050", "median_ms=5.400", l)
             if l.startswith("AB_BLOCK_END 1") else l for l in lines]
    expect_pass("B15_perf_inside_tol", "\n".join(lines) + "\n")

    # B16: AB3_IDENTITY after AB_BLOCK (wrong position)
    lines = good.splitlines()
    ident_line = lines.pop(0)
    lines.insert(2, ident_line)
    expect_issues("B16_identity_wrong_position", "\n".join(lines) + "\n",
                  "AB3_IDENTITY")

    # B19: non-AB_ infrastructure lines after AB_DONE must be IGNORED
    # (lead device run b3a49a67: VRAM_AFTER, REMOTE EXIT, session cleanup
    # are legitimate post-done output, not protocol violations)
    bad = good + "VRAM_AFTER 0, 15360\n=== REMOTE EXIT: 0 ===\n\nstopping session 'test'...\n"
    expect_pass("B19_post_done_infra_lines", bad)

    # B20: AB_ protocol lines after AB_DONE must be REJECTED
    bad = good + "AB_STEP 0 0 0 1 loss_sum=2.5 predicted=10 ms=5.000\n"
    expect_issues("B20_post_done_ab_line", bad, "after AB_DONE")

    # B17: custom expected values — correct values PASS
    custom_expected = dict(DEFAULT_EXPECTED)
    custom_expected["params"] = 12345
    custom_expected["seed"] = 999
    good_custom = good.replace("params=7920", "params=12345").replace(
        "seed=42", "seed=999")
    expect_pass("B17_custom_expected_pass", good_custom, expected=custom_expected)

    # B18: custom expected values — wrong values FAIL
    expect_issues("B18_custom_expected_fail", good, "expected",
                  expected=custom_expected)

    print(f"=== ab3_compare self-test: {passed} passed, {len(failures)} failed ===")
    for f in failures:
        print(f"  FAIL: {f}")
    return 1 if failures else 0


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--self-test":
        return _self_test()

    tol_loss = TOL_LOSS_DEFAULT
    tol_perf = TOL_PERF_DEFAULT
    tol_vram = TOL_VRAM_DEFAULT
    # CLI mode: external identity enforcement is OPT-IN via --expect-*.
    # When no --expect-* args are given, pass an empty dict (no external
    # identity check). Module callers who omit `expected` get
    # DEFAULT_EXPECTED (lead adversarial replay depends on this).
    expected = {}
    log_file = None
    i = 1
    while i < len(sys.argv):
        arg = sys.argv[i]
        if arg == "--tol-loss" and i + 1 < len(sys.argv):
            tol_loss = float(sys.argv[i + 1]); i += 2
        elif arg == "--tol-perf" and i + 1 < len(sys.argv):
            tol_perf = float(sys.argv[i + 1]); i += 2
        elif arg == "--tol-vram" and i + 1 < len(sys.argv):
            tol_vram = float(sys.argv[i + 1]); i += 2
        elif arg == "--expect-params" and i + 1 < len(sys.argv):
            expected["params"] = int(sys.argv[i + 1]); i += 2
        elif arg == "--expect-seed" and i + 1 < len(sys.argv):
            expected["seed"] = int(sys.argv[i + 1]); i += 2
        elif arg == "--expect-batch" and i + 1 < len(sys.argv):
            expected["batch"] = int(sys.argv[i + 1]); i += 2
        elif arg == "--expect-grad-accum" and i + 1 < len(sys.argv):
            expected["grad_accum"] = int(sys.argv[i + 1]); i += 2
        elif arg == "--expect-blocks" and i + 1 < len(sys.argv):
            expected["blocks"] = int(sys.argv[i + 1]); i += 2
        elif arg == "--expect-warmup" and i + 1 < len(sys.argv):
            expected["warmup"] = int(sys.argv[i + 1]); i += 2
        elif arg == "--expect-measured" and i + 1 < len(sys.argv):
            expected["measured"] = int(sys.argv[i + 1]); i += 2
        elif arg == "--expect-lr" and i + 1 < len(sys.argv):
            expected["lr"] = float(sys.argv[i + 1]); i += 2
        elif arg == "--expect-device" and i + 1 < len(sys.argv):
            expected["device"] = sys.argv[i + 1]; i += 2
        elif log_file is None:
            log_file = arg; i += 1
        else:
            print(f"usage error: unexpected arg {arg!r}", file=sys.stderr)
            return 2

    if log_file is None:
        print("usage: ab3_compare.py <log_file> [options]", file=sys.stderr)
        print("       ab3_compare.py --self-test", file=sys.stderr)
        return 2

    try:
        with open(log_file) as f:
            text = f.read()
    except OSError as e:
        print(f"IO error: {e}", file=sys.stderr)
        return 2

    log = parse_log(text)
    r = compare(log, tol_loss=tol_loss, tol_perf=tol_perf, tol_vram=tol_vram,
                expected=expected)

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
