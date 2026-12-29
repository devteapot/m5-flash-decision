#!/usr/bin/env python3
"""line3_synthetic_fixture.py — synthetic CPU fixture for the Line-3 V16645
official score.py eval path (pod-eval-line3; NO real OD rows, ever).

Generates a hermetic, deterministic fixture that exercises the FULL eval
path on CPU without a GPU, a checkpoint, or any OpenDecisions content:

  1. Synthetic OD-format items (choice / noul / score x tiers
     easy/standard/judge/hard) in the exact schema score.py (478d14ae…)
     and evals/od-adapter/format.py consume. All text is drawn from a
     fixed synthetic word list; item ids are `syn3-*` (never `jb16-*`).
  2. A synthetic word-level vocab covering every token the items emit
     (0 UNK by construction) plus the phase-1 option-role tokens, and the
     matching arm meta (max_seq_len = trained max T, lm_mode_required=1,
     option_roles from fmt.build_option_roles).
  3. A deterministic SYNTHETIC emission writer (M5LPEMIT1 format:
     17-byte header + 12-byte LE records [int32 row, int32 t, float32
     gold_lp], strictly ascending (row, t)) that stands in for the CUDA
     runner's `--lm-gold-eval` output on CPU. Log-probs are hash-derived
     (seeded, reproducible), quantized through float32 exactly as the
     runner writes them, and optionally biased toward the gold option's
     description scoring positions (--gold-bonus) so the end-to-end smoke
     produces above-chance synthetic metrics. lp_provenance is always
     "synthetic"; these emissions can NEVER satisfy canonical evidence.

Hard invariants honored: no real OD rows are read, generated, or embedded;
score.py is only ever invoked by tools/line3_score_driver.py on synthetic
predictions + synthetic data; nothing here submits, spends Modal, or
promotes.

Usage:
  python3 tools/line3_synthetic_fixture.py --out-dir DIR \
      [--items N] [--seed S] [--trained-max-t T] [--eval-t T] \
      [--gold-bonus F] [--emit PATH]
Writes (mode 0600, O_EXCL; dir 0700): items.jsonl, vocab.json,
arm_meta.json, synth_tokenizer.py (word-level tokenizer module implementing
the NL1 protocol, for aggregator host tests), fixture_report.json;
optionally emission.bin when --emit is given together with a built pack
dir (--pack DIR).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

TOOLS_DIR = Path(__file__).resolve().parent
WORKTREE = TOOLS_DIR.parent
sys.path.insert(0, str(TOOLS_DIR))

import line3_eval_common as C

fmt, fnl, adapter_mod, ADAPTER_DIR = C.load_formatter(WORKTREE, verify_pins=False)

# Fixed synthetic vocabulary of discourse words. Every item text is built
# exclusively from these words (plus digits and option-role tokens), so the
# word-level tokenizer maps every valid-region token to a real vocab entry
# (0 UNK by construction — the pack builder fail-closed UNK gates stay
# exercisable with deliberately-broken fixtures instead).
WORDS = [
    "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta",
    "state", "note", "report", "metric", "signal", "budget", "schedule",
    "team", "vendor", "client", "order", "stock", "price", "volume",
    "choose", "pick", "select", "mark", "rate", "level", "count", "sum",
    "true", "false", "yes", "no", "option", "result", "value", "check",
]
TIERS = ("easy", "standard", "judge", "hard")

# Synthetic word-level tokenizer MODULE source (implements the NL1 tokenizer
# protocol: build_tokenizer(vocab) -> object with .vocab/.base_tokenize/
# .encode_text). Written into the fixture dir as synth_tokenizer.py so the
# aggregator can load it via fnl.load_tokenizer_module exactly like the
# production module path (the real char-BPE module rejects synthetic
# word-level vocabs by design). Mirrors the Line-2 aggregator test pattern.
SYNTH_TOKENIZER_SRC = '''\
import re
TOKEN_RE = re.compile(r"[a-z0-9]+|[^\\sa-z0-9]")


class _Tok:
    def __init__(self, vocab):
        self.vocab = dict(vocab)

    def base_tokenize(self, text):
        return TOKEN_RE.findall(text.lower())

    def encode_text(self, text):
        return [self.vocab.get(t, 1) for t in self.base_tokenize(text)]


def build_tokenizer(vocab=None):
    return _Tok(vocab)
'''


def _words(rng: "random.Random", n: int) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(n))


def generate_items(n_choice: int, n_noul: int, n_score: int, seed: int) -> list[dict]:
    """Deterministic synthetic OD-format items (schema-compatible with
    score.py + format.py; NO real OD content)."""
    import random
    rng = random.Random(seed)
    items: list[dict] = []

    for i in range(n_choice):
        k = 2 + (i % 3)                      # K in {2,3,4}
        labels = [chr(ord("a") + j) for j in range(k)]
        criteria = {lab: f"{_words(rng, 2)} {lab}" for lab in labels}
        items.append({
            "id": f"syn3-choice-{i:04d}",
            "family": "synthetic",
            "tier": TIERS[i % len(TIERS)],
            "language": "en",
            "state": _words(rng, 3 + (i % 4)),
            "question": {
                "type": "choice",
                "instructions": f"{_words(rng, 2)} choose",
                "criteria": criteria,
            },
            "labels": labels,
            "expected": labels[(i * 7 + 1) % k],
        })

    for i in range(n_noul):
        criteria = {
            "true": f"{_words(rng, 2)} holds",
            "false": f"{_words(rng, 2)} fails",
        }
        items.append({
            "id": f"syn3-noul-{i:04d}",
            "family": "synthetic",
            "tier": TIERS[(i + 1) % len(TIERS)],
            "language": "en",
            "state": _words(rng, 3 + (i % 3)),
            "question": {
                "type": "noul",
                "instructions": f"{_words(rng, 2)} decide",
                "criteria": criteria,
            },
            "labels": ["no", "yes"],
            "expected": "yes" if i % 2 == 0 else "no",
        })

    for i in range(n_score):
        k = 3 + (i % 3)                      # levels 0..K-1, K in {3,4,5}
        criteria = [f"{_words(rng, 2)} level {j}" for j in range(k)]
        items.append({
            "id": f"syn3-score-{i:04d}",
            "family": "synthetic",
            "tier": TIERS[(i + 2) % len(TIERS)],
            "language": "en",
            "state": _words(rng, 2 + (i % 3)),
            "question": {
                "type": "score",
                "instructions": f"{_words(rng, 2)} rate",
                "criteria": criteria,
            },
            "labels": [str(j) for j in range(k)],
            "expected": (i * 3 + 1) % k,
        })

    return items


def build_synthetic_vocab(items: list[dict]) -> dict[str, int]:
    """Word-level vocab covering every token the items emit (0 UNK by
    construction) plus specials, digits, and the phase-1 option-role tokens."""
    vocab: dict[str, int] = {t: i for i, t in enumerate(fmt.SPECIAL_TOKENS)}
    tokens: set[str] = set()
    for it in items:
        tokens.update(fmt.tokenize(fmt.state_text(it["state"])))
        tokens.update(fmt.tokenize(str(it["question"]["instructions"])))
        for opt in fmt.options(it["question"]):
            tokens.update(fmt.tokenize(opt["description"]))
    for tok in sorted(tokens):
        if tok not in vocab:
            vocab[tok] = len(vocab)
    for d in range(10):                      # digit tokens incl "0" (score ids)
        if str(d) not in vocab:
            vocab[str(d)] = len(vocab)
    return fmt.complete_option_roles_vocab(vocab, fmt.K_MAX)


def build_arm_meta(vocab: dict[str, int], roles: dict, trained_max_t: int) -> dict:
    """Arm meta mirroring the Line-3 training pack meta contract
    (pack train-shard-000/meta.json): same root fields, synthetic vocab size."""
    return {
        "decide_token": C.DECIDE_ID,
        "k_max": fmt.K_MAX,
        "lm_mode_required": 1,
        "max_seq_len": trained_max_t,
        "option_roles": roles,
        "pad_token": C.PAD_ID,
        "sep_token": C.SEP_ID,
        "unk_token": C.UNK_ID,
        "vocab_size": len(vocab),
    }


def gold_option_index(item: dict) -> int:
    """Index of the gold option in fmt.options() prompt order."""
    qtype = item["question"]["type"]
    if qtype == "noul":
        # options() emits [true, false]; labels are ["no","yes"].
        return 0 if item["expected"] == "yes" else 1
    if qtype == "score":
        return int(item["expected"])
    return list(item["labels"]).index(item["expected"])


def _hash_uniform(seed: int, row: int, t: int) -> float:
    """Deterministic uniform in [0,1) from (seed,row,t); reproducible across
    runs and platforms (sha256-based, no PRNG state)."""
    digest = hashlib.sha256(f"{seed}:{row}:{t}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") / float(1 << 64)


def _f32(x: float) -> float:
    """Quantize through float32 exactly as the runner's emission write does."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def synthetic_logprob(seed: int, row: int, t: int, gold_positions: set[int],
                      gold_bonus: float) -> float:
    """Deterministic synthetic gold log-prob for position t of `row`.

    Base range [-8, -1) (plausible log-probs); positions that score the gold
    option's description span receive +gold_bonus (simulating a
    partially-trained model for smoke tests). Always finite; quantized to
    float32 exactly as src/lm_emit.h writes records.
    """
    lp = -8.0 + 7.0 * _hash_uniform(seed, row, t)
    if t in gold_positions:
        lp += gold_bonus
    return _f32(lp)


def write_synthetic_emission(pack_dir: Path, items: list[dict], out_path: Path,
                             *, seed: int, gold_bonus: float,
                             tok, roles: dict) -> dict:
    """Write a deterministic synthetic M5LPEMIT1 emission for a built pack.

    Stands in for the CUDA runner (`--lm-gold-eval`) on CPU: covers every
    predictable position t in 0..len-2 of every pack row, strictly ascending
    (row, t), float32-quantized log-probs. lp_provenance is synthetic; the
    result can never satisfy canonical evidence.
    """
    pack_dir = Path(pack_dir)
    len_bytes = (pack_dir / f"{C.DEFAULT_SPLIT}_len.bin").read_bytes()
    n = len(len_bytes) // 4
    lens = list(struct.unpack(f"<{n}i", len_bytes))
    tokens_raw = (pack_dir / f"{C.DEFAULT_SPLIT}_tokens.bin").read_bytes()
    T = len(tokens_raw) // (2 * n)
    if len(items) != n:
        raise C.Line3EvalError(
            f"fixture_items_pack_row_mismatch: items={len(items)} pack={n}")

    records = bytearray()
    count = 0
    for row in range(n):
        valid_len = lens[row]
        row_tokens = list(struct.unpack_from(f"<{T}H", tokens_raw, row * T * 2))
        spans = fnl.a1_option_spans(items[row], tok, row_tokens, valid_len, roles)
        gold_idx = gold_option_index(items[row])
        ds, de = spans[gold_idx]["description_span"]
        gold_positions = set(range(ds - 1, de - 1))   # scoring_positions(span)
        for t in range(valid_len - 1):
            lp = synthetic_logprob(seed, row, t, gold_positions, gold_bonus)
            records += struct.pack("<iif", row, t, lp)
            count += 1
    header = C.EMISSION_MAGIC + struct.pack("<Q", count)
    image = header + bytes(records)
    if len(image) != C.EMISSION_HEADER_BYTES + C.EMISSION_RECORD_BYTES * count:
        raise C.Line3EvalError("fixture_emission_size_mismatch")
    sha = C.write_file_600_oxcl(Path(out_path), image)
    return {
        "emission_path": str(out_path),
        "emission_sha256": sha,
        "emission_bytes": len(image),
        "positions": count,
        "rows": n,
        "seed": seed,
        "gold_bonus": gold_bonus,
        "lp_provenance": "synthetic",
        "format": C.EMISSION_BYTES_FORMULA,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--items", type=int, default=24,
                    help="total synthetic items (split across choice/noul/score)")
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--trained-max-t", type=int, default=C.LINE3_TRAINED_MAX_T)
    ap.add_argument("--gold-bonus", type=float, default=0.0,
                    help="log-prob bonus at gold description scoring positions")
    ap.add_argument("--pack", default=None,
                    help="built pack dir; with --emit, write the synthetic emission")
    ap.add_argument("--emit", default=None,
                    help="synthetic emission output path (requires --pack)")
    ap.add_argument("--emit-seed", type=int, default=None,
                    help="emission seed (default: --seed)")
    return ap


def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(out_dir, 0o700)
    if out_dir.is_dir() and os.listdir(out_dir):
        raise C.Line3EvalError(f"out_dir_not_empty: entries={len(os.listdir(out_dir))}")

    n = args.items
    n_choice = n // 3
    n_noul = n // 3
    n_score = n - n_choice - n_noul
    items = generate_items(n_choice, n_noul, n_score, args.seed)
    vocab = build_synthetic_vocab(items)
    roles = fmt.build_option_roles(vocab, fmt.K_MAX)
    arm_meta = build_arm_meta(vocab, roles, args.trained_max_t)

    items_path = out_dir / "items.jsonl"
    with items_path.open("x", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, sort_keys=True) + "\n")
    os.chmod(items_path, 0o600)
    vocab_path = out_dir / "vocab.json"
    C.write_file_600_oxcl(vocab_path, json.dumps(vocab, sort_keys=True).encode("utf-8"))
    arm_meta_path = out_dir / "arm_meta.json"
    C.write_json_600_oxcl(arm_meta_path, arm_meta)
    tokenizer_path = out_dir / "synth_tokenizer.py"
    C.write_file_600_oxcl(tokenizer_path, SYNTH_TOKENIZER_SRC.encode("utf-8"))

    report = {
        "schema": "pod-eval-line3-synthetic-fixture-v1",
        "verdict": "PASS__SYNTHETIC_FIXTURE_BUILT",
        "aggregate_only": True,
        "real_od_content": False,
        "items": len(items),
        "items_by_type": {
            "choice": n_choice, "noul": n_noul, "score": n_score,
        },
        "tiers": sorted({it["tier"] for it in items}),
        "vocab_size": len(vocab),
        "role_image_sha256": roles["role_image_sha256"],
        "trained_max_t": args.trained_max_t,
        "seed": args.seed,
        "files": {
            "items.jsonl": C.sha256_file(items_path),
            "vocab.json": C.sha256_file(vocab_path),
            "arm_meta.json": C.sha256_file(arm_meta_path),
            "synth_tokenizer.py": C.sha256_file(tokenizer_path),
        },
        "authority": {
            "cpu_only": True,
            "gpu_used": False,
            "modal_used": False,
            "submit_authorized": False,
            "real_od_read": False,
            "real_od_written": False,
            "promotion": False,
        },
    }

    if args.emit:
        if not args.pack:
            raise C.Line3EvalError("emit_requires_pack")
        tok = fnl.WordLevelTokenizer(vocab)
        emit_info = write_synthetic_emission(
            Path(args.pack), items, Path(args.emit),
            seed=args.emit_seed if args.emit_seed is not None else args.seed,
            gold_bonus=args.gold_bonus, tok=tok, roles=roles)
        report["synthetic_emission"] = emit_info

    report_path = out_dir / "fixture_report.json"
    report["files"]["fixture_report.json"] = C.write_json_600_oxcl(report_path, report)
    print(json.dumps({
        "verdict": report["verdict"],
        "out_dir": str(out_dir),
        "items": len(items),
        "vocab_size": len(vocab),
        "files": report["files"],
        "synthetic_emission": report.get("synthetic_emission"),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except C.Line3EvalError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2)
