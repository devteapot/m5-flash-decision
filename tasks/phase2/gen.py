#!/usr/bin/env python3
"""
tasks/phase2/gen.py — phase-2 harder/larger exact-posterior decision-task generator.

Wave 2 directive (lead 03:45Z, user steering): "Harder/larger synthetic
benchmarks on Colab NOW (scale + adversarial mixes)."

Builds on tasks/phase1/gen.py (reviewer-2 GO'd, on rig/main) by overriding
module-level constants — same generative process, same exact-posterior targets,
same binary output format, same V=180 vocab. Phase-1 code is NOT modified.

Harder via (all within MAX_SEQ_LEN=256 — more missing entries actually
SHORTEN sequences since 'unknown' is 1 token vs 3 for a cents value):
  - SIGMA [0.15, 0.70] (was [0.05, 0.50]): noisier observations → targets
    closer to uniform → smaller learnable gap
  - RHO [0.60, 0.95] (was [0.30, 0.90]): stronger cluster coupling →
    stronger IIA violations / decoy effects
  - MISS [0.25, 0.55] (was [0.05, 0.30]): more unknown entries → less
    information per example (and shorter sequences)
  - P_CLUSTER 0.8 (was 0.5), P_DISTRACTOR 0.8 (was 0.5): adversarial mixes
    more frequent
  - CLUSTER_MAX 6 (was 4): larger correlated clusters

Larger via:
  - NUM_TRAIN 24000 (was 12000), NUM_VAL 4000 (was 2000), NUM_CAL 4000
    (was 2000): 2x scale

K_GEN_MAX stays 6 and A_MAX stays 3 to respect MAX_SEQ_LEN=256
(phase-1 max observed len was 242; phase-2's higher miss rate reduces
per-option text, offsetting the extra distractor line).

Usage:
  python3 tasks/phase2/gen.py                     # full splits into tasks/phase2/data/
  python3 tasks/phase2/gen.py --train 64 --val 16 --cal 16 --out /tmp/p2smoke
  python3 tasks/phase2/gen.py --verify-lengths    # check max len <= 256
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Import phase-1 generator module (same directory tree)
sys.path.insert(0, str(Path(__file__).parent.parent / "phase1"))
import gen as phase1  # noqa: E402

# --- Phase-2 constant overrides (harder + larger) ---
phase1.SIGMA_MIN_CENTS = 15       # was 5  → [0.15, 0.70]
phase1.SIGMA_MAX_CENTS = 70       # was 50
phase1.RHO_MIN_CENTS = 60         # was 30 → [0.60, 0.95]
phase1.RHO_MAX_CENTS = 95         # was 90
phase1.MISS_MIN_CENTS = 25        # was 5  → [0.25, 0.55]
phase1.MISS_MAX_CENTS = 55        # was 30
phase1.P_CLUSTER = 0.8            # was 0.5
phase1.P_DISTRACTOR = 0.8         # was 0.5
phase1.CLUSTER_MAX = 6            # was 4
phase1.NUM_TRAIN = 24000          # was 12000 (2x)
phase1.NUM_VAL = 4000             # was 2000  (2x)
phase1.NUM_CAL = 4000             # was 2000  (2x)
# K_GEN_MAX (6), A_MAX (3), K_MAX (8), MAX_SEQ_LEN (256) unchanged.

# Distinct seeds for phase-2 (disjoint from phase-1's 42/123/456)
phase1.SEED_TRAIN = 7042
phase1.SEED_VAL = 7123
phase1.SEED_CAL = 7456


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=int, default=None)
    parser.add_argument("--val", type=int, default=None)
    parser.add_argument("--cal", type=int, default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--verify-lengths", action="store_true",
                        help="generate small sample and report max sequence length")
    parser.add_argument("--no-clusters", action="store_true")
    parser.add_argument("--no-missing", action="store_true")
    parser.add_argument("--no-distractors", action="store_true")
    parser.add_argument("--no-hetero", action="store_true")
    args = parser.parse_args()

    if args.verify_lengths:
        # Generate a small sample and check max sequence length
        import numpy as np
        flags = phase1.Flags(
            clusters=not args.no_clusters,
            missing=not args.no_missing,
            distractors=not args.no_distractors,
            hetero=not args.no_hetero,
        )
        vocab = phase1.build_vocab()
        rng = np.random.default_rng(99999)
        max_len = 0
        for _ in range(500):
            params = phase1.sample_params(rng, flags)
            text = phase1.render_state(params)
            n = len(phase1.tokenize(text)) + 5  # +CLS/SEP/DECIDE overhead approx
            max_len = max(max_len, n)
        print(f"phase-2 max estimated seq len over 500 samples: {max_len}")
        print(f"MAX_SEQ_LEN limit: {phase1.MAX_SEQ_LEN}")
        if max_len > phase1.MAX_SEQ_LEN:
            print("WARNING: exceeds MAX_SEQ_LEN!", file=sys.stderr)
            return 1
        print("OK: within limit")
        return 0

    # Delegate to phase-1's main with overridden constants
    sys.argv = [sys.argv[0]] + [
        a for a in sys.argv[1:]
        if a not in ("--verify-lengths",)
    ]
    # Map our args to phase-1's arg names
    new_argv = [sys.argv[0]]
    for i, a in enumerate(sys.argv[1:]):
        new_argv.append(a)
    sys.argv = new_argv

    # Set default output to tasks/phase2/data/
    if args.out is None:
        default_out = str(Path(__file__).parent / "data")
        sys.argv.extend(["--out", default_out])

    # Call phase-1's generation functions directly
    flags = phase1.Flags(
        clusters=not args.no_clusters,
        missing=not args.no_missing,
        distractors=not args.no_distractors,
        hetero=not args.no_hetero,
    )
    out_dir = Path(args.out) if args.out else Path(__file__).parent / "data"
    vocab = phase1.build_vocab()

    n_train = args.train if args.train is not None else phase1.NUM_TRAIN
    n_val = args.val if args.val is not None else phase1.NUM_VAL
    n_cal = args.cal if args.cal is not None else phase1.NUM_CAL

    phase1.generate_split("train", n_train, phase1.SEED_TRAIN, vocab, out_dir, flags)
    phase1.generate_split("val", n_val, phase1.SEED_VAL, vocab, out_dir, flags)
    phase1.generate_split("cal", n_cal, phase1.SEED_CAL, vocab, out_dir, flags)
    # Write vocab.json (phase1 main() does this at :592; phase2 bypasses main)
    import json
    with open(out_dir / "vocab.json", "w") as fhl:
        json.dump(vocab, fhl)
    phase1.write_meta(out_dir, vocab,
                      (n_train, n_val, n_cal),
                      (phase1.SEED_TRAIN, phase1.SEED_VAL, phase1.SEED_CAL), flags)
    # Patch meta.json generator field to identify phase-2
    meta_path = out_dir / "meta.json"
    with open(meta_path) as f:
        meta = json.load(f)
    meta["generator"] = ("tasks/phase2/gen.py — phase-2 harder/larger exact-posterior "
                         "decision task (Wave 2, builds on phase-1 via constant overrides)")
    meta["phase"] = 2
    meta["base"] = "tasks/phase1/gen.py (constant overrides, see gen.py docstring)"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"phase-2 data written to {out_dir}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
