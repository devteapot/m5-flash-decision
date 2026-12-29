#!/usr/bin/env python3
"""test_line2_lm_gold_aggregate.py — CPU-only host tests for the versioned
additive Line-2 LM-gold aggregator (tools/line2_lm_gold_aggregate.py).

Coverage:
  - exact float64 MEAN/description, SUM/description, MEAN/full-line, softmax
    and adapter (choice/score/noul-swap) mapping on synthetic fixtures with
    hand-computed expected values (byte-exact prediction comparison);
  - differential byte identity vs the old pod-lmpath-kernel aggregator on the
    same synthetic fixture;
  - old-arm GOLDEN byte identity on the real incumbent/nl1 emissions+packs
    (official + both sensitivity SHA pins);
  - emission negatives: bad magic, truncation, count/size mismatch, non-finite
    lp, duplicate/misordered/negative records, row out of range, t beyond
    range, missing positions;
  - row<->item mapping negatives (token bytes, valid_len), K/label mismatch,
    duplicate item IDs, noul label-order fail-closed;
  - line2 T/pack/identity negatives: missing/mismatched --eval-T, pack meta T
    vs token-array T vs argv T, max valid len > T, missing/mismatched pack SHA
    argv pins, pack-dir purity (exactly four files), checkpoint mismatch,
    canonical-mode pin enforcement;
  - probe-total sourcing: --expect-rows/--expect-positions/--expect-emission-
    bytes enforced from the supplied pack/row map (never the full 820400);
  - O_EXCL, file modes (0600/0700), report redaction (no item IDs/prose),
    non-official synthetic evidence labeling;
  - rig-jsonl-lint on both assigned files (newline JSONL iteration only).

NO submit, NO Modal, NO GPU, NO official scoring: golden tests only re-run
host aggregation of the already-collected legacy incumbent/nl1 emissions.
Real Line-2 aggregation is NOT run here (pack SHAs do not exist yet).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = HERE.parent
AGG = HERE / "line2_lm_gold_aggregate.py"
OLD_AGG = Path("/home/carlid/dev/m5-rig/private/pod-lmpath-kernel-evidence/lm_gold_aggregate.py")
RIG_JSONL_LINT = Path("/home/carlid/dev/m5-rig/rig-jsonl-lint")
TEST_FILE = HERE / "test_line2_lm_gold_aggregate.py"

sys.path.insert(0, str(WT / "evals" / "od-adapter"))
import format as fmt  # noqa: E402  (fixture construction only)
import format_nl1 as fnl  # noqa: E402  (fixture construction only)

# Import the aggregator as a module for unit tests (main() is guarded).
_spec = importlib.util.spec_from_file_location("line2_lm_gold_aggregate", AGG)
agg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(agg)

# ---------------------------------------------------------------------------
# Golden fixtures (legacy arms; expected SHAs from the lead tasking, matching
# the pod-lmpath-kernel evidence reports)
# ---------------------------------------------------------------------------
GOLDEN = {
    "incumbent": {
        "emission": Path("/home/carlid/dev/m5-rig/private/pod-lmpath-kernel-evidence/collect-incumbent-49d8cc3e/dl/emission.bin"),
        "pack": Path("/home/carlid/dev/m5-rig/private/pod-seed101-eval-prep-evidence/packs/incumbent"),
        "predictions_official_mean_description.jsonl": "5d35ef4ebe79f5ff1b3647df420bd545b888d66b0582590bee94f4bbf1b99c24",
        "predictions_SENSITIVITY_sum_description_nonofficial.jsonl": "da17840ed010c32cc135025a408758721c03b48470dc8fef5bcb24f54cfe433f",
        "predictions_SENSITIVITY_mean_fullline_nonofficial.jsonl": "8f9e39af2df9ee8c5f79d757c57dcf56870b5abd6e63878c4b791759b3281590",
    },
    "nl1": {
        "emission": Path("/home/carlid/dev/m5-rig/private/pod-lmpath-kernel-evidence/collect-nl1-118b851a/dl/emission.bin"),
        "pack": Path("/home/carlid/dev/m5-rig/private/pod-seed101-eval-prep-evidence/packs/nl1"),
        "predictions_official_mean_description.jsonl": "feea88d08e14c41ef68af6105cf01a4720a7ff3833fc711e5c5455d17d1f6ff8",
        "predictions_SENSITIVITY_sum_description_nonofficial.jsonl": "6963fabf6476d4548cb9d2c6501890905496c179e9dd6006d2e88021a8dc28e7",
        "predictions_SENSITIVITY_mean_fullline_nonofficial.jsonl": "bda54e275c01c3c9448b4a2b71bac8e7ff7bed40c64b313219bdf5b29099bf49",
    },
}
REAL_CHECKPOINT = Path("/home/carlid/dev/m5-rig/private/lead-line2-baseline-v1/line2-baseline-fp16-seed42.bin")

FILES = {
    "official": "predictions_official_mean_description.jsonl",
    "sum": "predictions_SENSITIVITY_sum_description_nonofficial.jsonl",
    "full": "predictions_SENSITIVITY_mean_fullline_nonofficial.jsonl",
}

# Test-owned mirror of the pinned word-level pretokenization (used to build
# fixtures and hand-compute expectations; NOT imported from format.py).
TOKEN_RE = re.compile(r"[a-z0-9]+|[^\sa-z0-9]")


def tok_text(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def state_text_of(state) -> str:
    if isinstance(state, dict):
        return json.dumps(state, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False)
    return str(state)


def options_of(question: dict) -> list[dict]:
    qtype, criteria = question["type"], question["criteria"]
    if qtype == "noul":
        opts = [(key, criteria.get(key, f"The proposition is {key}."))
                for key in ("true", "false")]
    elif qtype == "choice" and isinstance(criteria, dict):
        opts = [(key, text or key) for key, text in criteria.items()]
    elif qtype == "choice":
        opts = [(str(key), str(key)) for key in criteria]
    else:
        opts = [(str(i), text) for i, text in enumerate(criteria)]
    return [{"id": key, "description": f"{key}: {text}"} for key, text in opts]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fp32(x: float) -> float:
    """Exact fp32 round-trip, widened to float64 (mirrors emission storage)."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def lp_fn(row: int, t: int) -> float:
    """Deterministic exact-fp32 log-probs in {-0.25,-0.5,-0.75,-1.0}."""
    return -0.25 * (((t + 2 * row) % 4) + 1)


def run_agg(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(AGG), *args],
                          capture_output=True, text=True, cwd=str(WT))


def run_old_agg(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(OLD_AGG), *args],
                          capture_output=True, text=True, cwd=str(WT))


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


def build_synthetic_vocab(extra_words) -> dict:
    """Specials 0-4 + role tokens in the real arm layout + content words."""
    vocab = {}
    for i, s in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[DECIDE]"]):
        vocab[s] = i
    for tok in ["option", ":", "-", ".", "0", "1", "2", "3", "4",
                "5", "6", "7", "8", "9"]:
        vocab[tok] = len(vocab)
    for w in extra_words:
        if w not in vocab:
            vocab[w] = len(vocab)
    return vocab


class Fixture:
    """Synthetic arm+pack+emission fixture for one arm at one T."""

    def __init__(self, root: Path, arm: str, items: list[dict], vocab: dict,
                 T: int, lp=lp_fn, split: str = "odreal",
                 pack_meta_max_seq_len: int | None = None,
                 token_array_T: int | None = None,
                 lens_override: list[int] | None = None,
                 token_flip: tuple[int, int] | None = None,
                 extra_pack_file: str | None = None):
        self.root = root
        self.arm = arm
        self.items = items
        self.vocab = vocab
        self.T = T
        self.split = split
        root.mkdir(parents=True, exist_ok=True)
        # items JSONL (newline iteration on read; explicit newline write)
        self.items_path = root / "items.jsonl"
        with self.items_path.open("w", encoding="utf-8") as fh:
            for it in items:
                fh.write(json.dumps(it, sort_keys=True) + "\n")
        # arm vocab + meta
        self.arm_vocab_path = root / "arm_vocab.json"
        self.arm_vocab_path.write_text(
            json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
        roles = fmt.build_option_roles(vocab, fmt.K_MAX)
        self.roles = roles
        arm_meta = {
            "max_seq_len": T,
            "unk_token": 1,
            "pad_token": 0,
            "sep_token": 3,
            "decide_token": 4,
            "k_max": fmt.K_MAX,
            "vocab_size": len(vocab),
            "option_roles": roles,
            "role_image_sha256": roles["role_image_sha256"],
            "vocab_sha256": sha256_file(self.arm_vocab_path),
        }
        self.arm_meta_path = root / "arm_meta.json"
        self.arm_meta_path.write_text(json.dumps(arm_meta, indent=2, sort_keys=True),
                                      encoding="utf-8")
        # tokenizer module for fnl-format arms
        self.tokenizer_path = None
        if arm == "line2":
            self.tokenizer_path = root / "synth_tokenizer.py"
            self.tokenizer_path.write_text(SYNTH_TOKENIZER_SRC, encoding="utf-8")
        # pack dir: EXACTLY the four LM pack files
        self.pack_dir = root / "pack"
        self.pack_dir.mkdir(exist_ok=True)
        ta_T = token_array_T if token_array_T is not None else T
        rows = []
        lens = []
        for it in items:
            if arm == "line2":
                tok = fnl.load_tokenizer_module(self.tokenizer_path, vocab)
                ids, vl = fnl.format_a1_row(it, tok, ta_T)
            else:
                ids, vl, _ = fmt.format_a1_tokens_stats(
                    it, vocab, ta_T, truncate_state=False)
            rows.append(ids)
            lens.append(vl)
        if lens_override is not None:
            lens = list(lens_override)
        if token_flip is not None:
            r, idx = token_flip
            rows[r][idx] = (rows[r][idx] + 1) % len(vocab)
        tokens = []
        for ids in rows:
            tokens.extend(ids)
        (self.pack_dir / f"{split}_tokens.bin").write_bytes(
            struct.pack(f"<{len(tokens)}H", *tokens))
        (self.pack_dir / f"{split}_len.bin").write_bytes(
            struct.pack(f"<{len(lens)}i", *lens))
        pack_meta = dict(arm_meta)
        pack_meta["max_seq_len"] = (pack_meta_max_seq_len
                                    if pack_meta_max_seq_len is not None else T)
        pack_meta["num_examples"] = len(items)
        (self.pack_dir / "meta.json").write_text(
            json.dumps(pack_meta, indent=2, sort_keys=True), encoding="utf-8")
        (self.pack_dir / "vocab.json").write_bytes(self.arm_vocab_path.read_bytes())
        if extra_pack_file is not None:
            (self.pack_dir / extra_pack_file).write_text("{}\n", encoding="utf-8")
        self.lens = lens
        self.pack_shas = {p.name: sha256_file(p) for p in sorted(self.pack_dir.iterdir())}
        # emission covering every (row, t in 0..len-2), ascending
        self.emission_path = root / "emission.bin"
        self.write_emission(self.emission_path, lens, lp)

    def write_emission(self, path: Path, lens, lp, records_override=None,
                       magic=b"M5LPEMIT1", count_override=None,
                       truncate_bytes: int = 0):
        if records_override is None:
            records = []
            for row in range(len(lens)):
                for t in range(max(lens[row] - 1, 0)):
                    records.append((row, t, fp32(lp(row, t))))
        else:
            records = records_override
        count = len(records) if count_override is None else count_override
        data = magic + struct.pack("<Q", count)
        data += b"".join(struct.pack("<iif", r, t, v) for r, t, v in records)
        if truncate_bytes:
            data = data[:-truncate_bytes]
        path.write_bytes(data)
        return records

    def agg_args(self, out_dir: Path, report: Path) -> list[str]:
        args = ["--worktree", str(WT), "--arm", self.arm,
                "--emission", str(self.emission_path),
                "--pack", str(self.pack_dir),
                "--out-dir", str(out_dir), "--report", str(report),
                "--items", str(self.items_path),
                "--vocab", str(self.arm_vocab_path),
                "--arm-meta", str(self.arm_meta_path),
                "--lp-provenance", "synthetic"]
        if self.arm == "line2":
            args += ["--eval-T", str(self.T),
                     "--tokenizer", str(self.tokenizer_path),
                     "--line2-pack-meta-sha256", self.pack_shas["meta.json"],
                     "--line2-pack-tokens-sha256", self.pack_shas[f"{self.split}_tokens.bin"],
                     "--line2-pack-len-sha256", self.pack_shas[f"{self.split}_len.bin"],
                     "--line2-pack-vocab-sha256", self.pack_shas["vocab.json"]]
        return args


def choice_item(i: int = 1) -> dict:
    return {"id": f"syn-choice-{i}", "state": "s",
            "question": {"type": "choice", "instructions": "i",
                         "criteria": {"a": "x", "b": "y z"}},
            "labels": ["la", "lb"]}


def noul_item(i: int = 1) -> dict:
    return {"id": f"syn-noul-{i}", "state": "s",
            "question": {"type": "noul", "instructions": "i",
                         "criteria": {"true": "x", "false": "y"}},
            "labels": ["no", "yes"]}


def score_item(i: int = 1) -> dict:
    return {"id": f"syn-score-{i}", "state": "s",
            "question": {"type": "score", "instructions": "i",
                         "criteria": ["x", "y z"]},
            "labels": ["0", "1"]}


ALL_WORDS = ["s", "i", "a", "b", "x", "y", "z", "true", "false"]


def make_fixture(root: Path, arm: str, items, T: int = 32, **kw) -> Fixture:
    vocab = build_synthetic_vocab(ALL_WORDS)
    return Fixture(root, arm, items, vocab, T, **kw)


def independent_expectations(items, vocab, lp) -> dict:
    """Test-owned re-implementation of spans/reduce/softmax/adapter used to
    cross-check the aggregator end to end (operation order mirrored exactly).
    """
    CLS, SEP, DECIDE, UNK = 2, 3, 4, 1
    out = {"mean_description": [], "sum_description": [], "mean_fullline": []}
    for row, it in enumerate(items):
        def enc(text):
            return [vocab.get(t, UNK) for t in tok_text(text)]
        instr_ids = enc(str(it["question"]["instructions"]))
        opts = options_of(it["question"])
        ids = [CLS] + enc(state_text_of(it["state"])) + [SEP] + instr_ids + [SEP]
        for o in opts:
            ids += enc(o["description"]) + [SEP]
        ids += [DECIDE]
        valid_len = len(ids)
        first_sep = ids.index(SEP, 1, valid_len)
        second_sep = first_sep + 1 + len(instr_ids)
        cursor = second_sep + 1
        desc_spans, full_spans = [], []
        for o in opts:
            prefix = f"{o['id']}: "
            desc_text = o["description"][len(prefix):]
            line_start = cursor
            id_end = line_start + len(enc(str(o["id"])))
            desc_start = id_end + 1
            line_end = line_start + len(enc(o["description"]))
            full_spans.append((line_start, line_end))
            desc_spans.append((desc_start, line_end))
            cursor = line_end + 1
        lp_by_t = [fp32(lp(row, t)) for t in range(valid_len - 1)]

        def scores(spans, reducer):
            res = []
            for (ds, de) in spans:
                total = 0.0
                for t in range(ds - 1, de - 1):
                    total += lp_by_t[t]
                n = de - ds
                res.append(total / n if reducer == "mean" else total)
            return res

        def softmax(sc):
            m = max(sc)
            exps = [math.exp(s - m) for s in sc]
            tot = sum(exps)
            return [e / tot for e in exps]

        def adapter(it, pos_probs):
            labels = it["labels"]
            k = len(labels)
            valid = pos_probs[:k]
            tot = sum(valid)
            valid = [p / tot for p in valid]
            if it["question"]["type"] == "noul":
                return {"no": valid[1], "yes": valid[0]}
            return {label: valid[i] for i, label in enumerate(labels)}

        for key, spans, reducer in (("mean_description", desc_spans, "mean"),
                                    ("sum_description", desc_spans, "sum"),
                                    ("mean_fullline", full_spans, "mean")):
            probs = adapter(it, softmax(scores(spans, reducer)))
            out[key].append(json.dumps({"id": it["id"], "probs": probs},
                                       sort_keys=True))
    return out


def read_lines(path: Path) -> list[str]:
    lines = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                lines.append(line.rstrip("\n"))
    return lines


class AggTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="line2agg-test-"))

    def run_ok(self, args):
        proc = run_agg(args)
        self.assertEqual(proc.returncode, 0,
                         f"expected success, got rc={proc.returncode}\n"
                         f"stdout={proc.stdout}\nstderr={proc.stderr}")
        return proc

    def run_fail(self, args, needle: str):
        proc = run_agg(args)
        self.assertNotEqual(proc.returncode, 0,
                            f"expected fail-closed, got success:\n{proc.stdout}")
        blob = proc.stdout + proc.stderr
        self.assertIn(needle, blob,
                      f"expected {needle!r} in output:\n{blob}")
        return proc


# ---------------------------------------------------------------------------
# Unit-level tests of the preserved verbatim functions + line2 constants
# ---------------------------------------------------------------------------
class TestUnits(AggTestCase):
    def test_full_pin_constants_self_consistent(self):
        self.assertEqual(agg.LINE2_EVAL_T, 1683)
        self.assertEqual(agg.LINE2_FULL_ROWS, 2311)
        self.assertEqual(agg.LINE2_FULL_POSITIONS, 820400)
        self.assertEqual(agg.LINE2_FULL_EMISSION_BYTES, 17 + 12 * 820400)
        self.assertEqual(agg.LINE2_FULL_EMISSION_BYTES, 9844817)
        self.assertEqual(agg.LINE2_FULL_TOKEN_BYTES, 2 * 1683 * 2311)
        self.assertEqual(agg.LINE2_FULL_TOKEN_BYTES, 7778826)
        self.assertEqual(agg.EMISSION_HEADER, 17)
        self.assertEqual(agg.EMISSION_RECORD, 12)
        self.assertEqual(agg.LINE2_UNK_TOKEN, 1)
        self.assertEqual(agg.LINE2_PAD_TOKEN, 0)
        self.assertEqual(agg.LINE2_EXTRAPOLATION_LABEL,
                         "LINE2_T1683_EXTRAPOLATION_DISCLOSED")

    def test_scoring_positions_hand_spans(self):
        # Hand-derived geometry for the synthetic choice row (valid_len 15):
        # desc spans [7,8) and [11,13); full-line spans [5,8) and [9,13).
        self.assertEqual(agg.scoring_positions((7, 8), 15), [6])
        self.assertEqual(agg.scoring_positions((11, 13), 15), [10, 11])
        self.assertEqual(agg.scoring_positions((5, 8), 15), [4, 5, 6])
        self.assertEqual(agg.scoring_positions((9, 13), 15), [8, 9, 10, 11])

    def test_scoring_positions_fail_closed(self):
        with self.assertRaises(SystemExit):
            agg.scoring_positions((0, 0), 15)          # empty span
        with self.assertRaises(SystemExit):
            agg.scoring_positions((7, 99), 15)         # outside valid_len
        with self.assertRaises(SystemExit):
            agg.scoring_positions((0, 1), 15)          # position -1
        # (14,15) at valid_len 15 is VALID (t=13 scores token 14); (15,16) is not
        self.assertEqual(agg.scoring_positions((14, 15), 15), [13])
        with self.assertRaises(SystemExit):
            agg.scoring_positions((15, 16), 15)

    def test_option_scores_exact_float64_order(self):
        lp = [fp32(-0.25 * ((t % 4) + 1)) for t in range(14)]
        # desc spans [7,8) -> [6]; [11,13) -> [10,11]
        mean = agg.option_scores([(7, 8), (11, 13)], 15, lp, "mean")
        self.assertEqual(mean, [-0.75, (-0.75 + -1.0) / 2])
        total = agg.option_scores([(7, 8), (11, 13)], 15, lp, "sum")
        self.assertEqual(total, [-0.75, -1.75])
        full = agg.option_scores([(5, 8), (9, 13)], 15, lp, "mean")
        self.assertEqual(full, [(-0.25 - 0.5 - 0.75) / 3,
                                (-0.25 - 0.5 - 0.75 - 1.0) / 4])

    def test_option_scores_nonfinite_fail_closed(self):
        lp = [0.0] * 14
        lp[6] = float("nan")
        with self.assertRaises(SystemExit):
            agg.option_scores([(7, 8)], 15, lp, "mean")

    def test_softmax_subtract_max(self):
        probs = agg.softmax([-0.75, -0.875])
        e1 = math.exp(-0.125)
        self.assertEqual(probs, [1.0 / (1.0 + e1), e1 / (1.0 + e1)])
        with self.assertRaises(SystemExit):
            agg.softmax([])

    def test_parse_emission_roundtrip_and_negatives(self):
        good = self.tmp / "good.bin"
        records = [(0, 0, fp32(-0.5)), (0, 1, fp32(-1.0)), (1, 0, fp32(-0.25))]
        data = b"M5LPEMIT1" + struct.pack("<Q", 3)
        data += b"".join(struct.pack("<iif", *r) for r in records)
        good.write_bytes(data)
        parsed = agg.parse_emission(good)
        self.assertEqual([(r, t) for r, t, _ in parsed],
                         [(0, 0), (0, 1), (1, 0)])
        self.assertEqual(parsed[0][2], fp32(-0.5))

        bad = self.tmp / "bad.bin"
        bad.write_bytes(b"XXXXXXXXX" + data[9:])
        with self.assertRaises(SystemExit):
            agg.parse_emission(bad)
        trunc = self.tmp / "trunc.bin"
        trunc.write_bytes(data[:-1])
        with self.assertRaises(SystemExit):
            agg.parse_emission(trunc)
        nonfinite = self.tmp / "nonfinite.bin"
        nd = b"M5LPEMIT1" + struct.pack("<Q", 1) + struct.pack("<iif", 0, 0, float("inf"))
        nonfinite.write_bytes(nd)
        with self.assertRaises(SystemExit):
            agg.parse_emission(nonfinite)
        dup = self.tmp / "dup.bin"
        dd = b"M5LPEMIT1" + struct.pack("<Q", 2)
        dd += struct.pack("<iif", 0, 0, -0.5) + struct.pack("<iif", 0, 0, -0.5)
        dup.write_bytes(dd)
        with self.assertRaises(SystemExit):
            agg.parse_emission(dup)
        misordered = self.tmp / "misordered.bin"
        md = b"M5LPEMIT1" + struct.pack("<Q", 2)
        md += struct.pack("<iif", 0, 1, -0.5) + struct.pack("<iif", 0, 0, -0.5)
        misordered.write_bytes(md)
        with self.assertRaises(SystemExit):
            agg.parse_emission(misordered)

    def test_checkpoint_identity_pin(self):
        derived = agg.checkpoint_identity(agg.LINE2_ROLE_SHA256,
                                          agg.LINE2_VOCAB_SHA256)
        self.assertEqual(derived, agg.LINE2_CHECKPOINT_IDENTITY)
        self.assertEqual(derived,
                         "09d16da0c85cdca7ab0209debe380af556017991a5550d9cddb7c2d9461212d4")

    @unittest.skipUnless(REAL_CHECKPOINT.is_file(), "real checkpoint absent")
    def test_real_checkpoint_header_matches_pins(self):
        header = agg.read_checkpoint_header(REAL_CHECKPOINT)
        self.assertEqual(header["identity_sha256"], agg.LINE2_CHECKPOINT_IDENTITY)
        self.assertEqual(header["num_params"], 12096768)
        self.assertEqual(header["payload_bytes"], 48387072)
        self.assertEqual(header["file_bytes"], 48387164)
        verified = agg.verify_line2_checkpoint(REAL_CHECKPOINT)
        self.assertEqual(verified["identity_sha256"], agg.LINE2_CHECKPOINT_IDENTITY)

    def test_checkpoint_header_bad_magic_fail_closed(self):
        bad = self.tmp / "bad.ckpt"
        bad.write_bytes(b"X" * 100)
        with self.assertRaises(SystemExit):
            agg.read_checkpoint_header(bad)

    def test_fixture_doc_sha_pin_is_current(self):
        # Lead fixture doc pin must equal the current canonical file SHA.
        doc = Path("/home/carlid/dev/m5-rig/private/lead-line2-baseline-v1/LINE2-COLAB-ARGV.md")
        if doc.is_file():
            self.assertEqual(sha256_file(doc), agg.LINE2_FIXTURE_DOC_SHA256)


# ---------------------------------------------------------------------------
# Exact mapping: hand-computed expectations, byte-exact output comparison
# ---------------------------------------------------------------------------
class TestExactMapping(AggTestCase):
    def _run_fixture(self, arm, items, lp=lp_fn, T=32, extra_args=None):
        fx = make_fixture(self.tmp / f"fx-{arm}", arm, items, T=T, lp=lp)
        out_dir = self.tmp / f"out-{arm}"
        report = self.tmp / f"report-{arm}.json"
        args = fx.agg_args(out_dir, report)
        if extra_args:
            args += extra_args
        self.run_ok(args)
        return fx, out_dir, report

    def test_choice_hand_computed_exact(self):
        # Single choice item, row 0, lp(t) = -0.25*(t%4+1).
        # Hand geometry: valid_len 15; desc positions [6] and [10,11];
        # full positions [4,5,6] and [8,9,10,11].
        fx, out_dir, _ = self._run_fixture("incumbent", [choice_item()])
        official = read_lines(out_dir / FILES["official"])
        sumlines = read_lines(out_dir / FILES["sum"])
        fulllines = read_lines(out_dir / FILES["full"])
        self.assertEqual(len(official), 1)

        def hand(s0, s1):
            m = max(s0, s1)
            e0 = math.exp(s0 - m)
            e1 = math.exp(s1 - m)
            tot = e0 + e1
            p0, p1 = e0 / tot, e1 / tot
            tot2 = p0 + p1
            return {"la": p0 / tot2, "lb": p1 / tot2}

        got_official = json.loads(official[0])["probs"]
        got_sum = json.loads(sumlines[0])["probs"]
        got_full = json.loads(fulllines[0])["probs"]
        # MEAN description: scores [-0.75, -0.875]
        self.assertEqual(got_official, hand(-0.75, -0.875))
        # SUM description: scores [-0.75, -1.75]
        self.assertEqual(got_sum, hand(-0.75, -1.75))
        # MEAN full line: scores [-0.5, -0.625]
        self.assertEqual(got_full, hand(-0.5, -0.625))
        self.assertEqual(json.loads(official[0])["id"], "syn-choice-1")
        # prediction row schema unchanged: exactly {"id","probs"}
        self.assertEqual(sorted(json.loads(official[0]).keys()), ["id", "probs"])

    def test_noul_swap_hand_computed_exact(self):
        def lp_noul(row, t):
            if t == 6:
                return -0.5
            return -0.25 * ((t % 4) + 1)
        fx, out_dir, _ = self._run_fixture("incumbent", [noul_item()], lp=lp_noul)
        got = json.loads(read_lines(out_dir / FILES["official"])[0])["probs"]
        # desc positions [6] and [10]: scores [-0.5, -0.75]
        e1 = math.exp(-0.25)
        p0 = 1.0 / (1.0 + e1)
        p1 = e1 / (1.0 + e1)
        tot2 = p0 + p1
        # noul swap: P(yes) = position 0 ("true"), P(no) = position 1 ("false")
        self.assertEqual(got, {"no": p1 / tot2, "yes": p0 / tot2})
        self.assertNotEqual(got["no"], got["yes"])

    def test_score_and_multi_item_independent_crosscheck(self):
        items = [choice_item(1), noul_item(2), score_item(3)]
        for arm in ("incumbent", "line2"):
            fx, out_dir, report = self._run_fixture(arm, items)
            expected = independent_expectations(items, fx.vocab, lp_fn)
            for key, fname in (("mean_description", FILES["official"]),
                               ("sum_description", FILES["sum"]),
                               ("mean_fullline", FILES["full"])):
                got = read_lines(out_dir / fname)
                self.assertEqual(got, expected[key],
                                 f"arm={arm} key={key} mismatch")
            # evidence labeling for synthetic overrides
            rep = json.loads(report.read_text())
            self.assertEqual(rep["evidence_class"], "non_official_synthetic")
            self.assertFalse(rep["canonical_evidence"])
            self.assertTrue(rep["synthetic_overrides"])
            self.assertEqual(rep["arm"], arm)
            self.assertEqual(rep["rows"], 3)
            if arm == "line2":
                self.assertEqual(rep["extrapolation_label"],
                                 "LINE2_T1683_EXTRAPOLATION_DISCLOSED")
                self.assertEqual(rep["eval_T"], 32)
                self.assertFalse(rep["line2"]["full_pins"]["applied"])
                self.assertEqual(rep["line2"]["valid_region_unk_count"], 0)
                self.assertEqual(rep["line2"]["unk_token_id"], 1)
            else:
                self.assertIsNone(rep["extrapolation_label"])
                self.assertIsNone(rep["line2"])

    def test_differential_byte_identity_vs_old_aggregator(self):
        """New aggregator must reproduce the OLD aggregator's prediction bytes
        on the same synthetic incumbent fixture (additive-change proof)."""
        if not OLD_AGG.is_file():
            self.skipTest("old aggregator evidence copy absent")
        items = [choice_item(1), noul_item(2), score_item(3)]
        fx = make_fixture(self.tmp / "fx-diff", "incumbent", items)
        new_out = self.tmp / "out-new"
        old_out = self.tmp / "out-old"
        self.run_ok(fx.agg_args(new_out, self.tmp / "report-new.json"))
        old_args = ["--worktree", str(WT), "--arm", "incumbent",
                    "--emission", str(fx.emission_path),
                    "--pack", str(fx.pack_dir),
                    "--out-dir", str(old_out),
                    "--report", str(self.tmp / "report-old.json"),
                    "--items", str(fx.items_path),
                    "--vocab", str(fx.arm_vocab_path),
                    "--arm-meta", str(fx.arm_meta_path),
                    "--lp-provenance", "synthetic"]
        proc = run_old_agg(old_args)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for fname in FILES.values():
            self.assertEqual((new_out / fname).read_bytes(),
                             (old_out / fname).read_bytes(),
                             f"differential mismatch on {fname}")


# ---------------------------------------------------------------------------
# Emission + row-mapping negatives (fail-closed)
# ---------------------------------------------------------------------------
class TestEmissionNegatives(AggTestCase):
    def _base(self, items=None):
        items = items or [choice_item(1), noul_item(2)]
        return make_fixture(self.tmp / "fx-neg", "incumbent", items)

    def _args(self, fx, name):
        return fx.agg_args(self.tmp / f"out-{name}", self.tmp / f"report-{name}.json")

    def test_bad_magic(self):
        fx = self._base()
        fx.write_emission(fx.emission_path, fx.lens, lp_fn, magic=b"BADMAGIC!")
        self.run_fail(self._args(fx, "magic"), "magic")

    def test_truncated(self):
        fx = self._base()
        fx.write_emission(fx.emission_path, fx.lens, lp_fn, truncate_bytes=5)
        self.run_fail(self._args(fx, "trunc"), "emission")

    def test_count_mismatch_header(self):
        fx = self._base()
        fx.write_emission(fx.emission_path, fx.lens, lp_fn, count_override=999)
        self.run_fail(self._args(fx, "count"), "emission")

    def test_missing_position_count_mismatch(self):
        fx = self._base()
        records = []
        for row in range(len(fx.lens)):
            for t in range(fx.lens[row] - 1):
                if (row, t) == (0, 3):
                    continue  # gap
                records.append((row, t, fp32(lp_fn(row, t))))
        fx.write_emission(fx.emission_path, fx.lens, lp_fn,
                          records_override=records)
        self.run_fail(self._args(fx, "gap"), "sum(len-1)")

    def test_nonfinite_lp(self):
        fx = self._base()
        records = []
        for row in range(len(fx.lens)):
            for t in range(fx.lens[row] - 1):
                v = float("nan") if (row, t) == (1, 2) else fp32(lp_fn(row, t))
                records.append((row, t, v))
        fx.write_emission(fx.emission_path, fx.lens, lp_fn,
                          records_override=records)
        self.run_fail(self._args(fx, "nan"), "non-finite")

    def test_duplicate_record(self):
        fx = self._base()
        records = []
        for row in range(len(fx.lens)):
            for t in range(fx.lens[row] - 1):
                records.append((row, t, fp32(lp_fn(row, t))))
        records.insert(1, records[0])  # duplicate (0,0)
        fx.write_emission(fx.emission_path, fx.lens, lp_fn,
                          records_override=records)
        self.run_fail(self._args(fx, "dup"), "duplicate/misordered")

    def test_misordered_record(self):
        fx = self._base()
        records = []
        for row in range(len(fx.lens)):
            for t in range(fx.lens[row] - 1):
                records.append((row, t, fp32(lp_fn(row, t))))
        records[0], records[1] = records[1], records[0]
        fx.write_emission(fx.emission_path, fx.lens, lp_fn,
                          records_override=records)
        self.run_fail(self._args(fx, "misorder"), "duplicate/misordered")

    def test_negative_row(self):
        fx = self._base()
        records = [(-1, 0, fp32(-0.5))]
        for row in range(len(fx.lens)):
            for t in range(fx.lens[row] - 1):
                records.append((row, t, fp32(lp_fn(row, t))))
        fx.write_emission(fx.emission_path, fx.lens, lp_fn,
                          records_override=records)
        self.run_fail(self._args(fx, "negrow"), "negative")

    def test_row_out_of_range(self):
        fx = self._base()
        n = len(fx.lens)
        records = []
        for row in range(n):
            for t in range(fx.lens[row] - 1):
                records.append((row, t, fp32(lp_fn(row, t))))
        # replace the final record with an out-of-range row (ascending kept)
        records[-1] = (n, 0, fp32(-0.5))
        fx.write_emission(fx.emission_path, fx.lens, lp_fn,
                          records_override=records)
        self.run_fail(self._args(fx, "rowrange"), "out of range")

    def test_t_beyond_range(self):
        fx = self._base()
        n = len(fx.lens)
        records = []
        for row in range(n):
            for t in range(fx.lens[row] - 1):
                records.append((row, t, fp32(lp_fn(row, t))))
        last_row = n - 1
        records[-1] = (last_row, fx.lens[last_row] - 1, fp32(-0.5))
        fx.write_emission(fx.emission_path, fx.lens, lp_fn,
                          records_override=records)
        self.run_fail(self._args(fx, "trange"), "beyond predictable range")

    def test_row_mapping_token_mismatch(self):
        fx = make_fixture(self.tmp / "fx-map", "incumbent",
                          [choice_item(1), noul_item(2)],
                          token_flip=(0, 1))  # flip a valid-region token
        self.run_fail(self._args(fx, "maptok"), "mapping mismatch")

    def test_row_mapping_valid_len_mismatch(self):
        items = [choice_item(1), noul_item(2)]
        fx = make_fixture(self.tmp / "fx-maplen", "incumbent", items)
        new_lens = list(fx.lens)
        new_lens[0] += 1
        new_lens[1] -= 1
        # rebuild len.bin + emission consistent with the new lens so the
        # valid_len cross-check (not the count check) fires
        (fx.pack_dir / f"{fx.split}_len.bin").write_bytes(
            struct.pack(f"<{len(new_lens)}i", *new_lens))
        fx.lens = new_lens
        fx.write_emission(fx.emission_path, new_lens, lp_fn)
        self.run_fail(self._args(fx, "maplen"), "rebuilt valid_len")

    def test_k_label_count_mismatch(self):
        bad = choice_item(1)
        bad["labels"] = ["la", "lb", "lc"]  # 3 labels vs 2 options
        fx = make_fixture(self.tmp / "fx-k", "incumbent", [bad])
        self.run_fail(self._args(fx, "k"), "K mismatch")

    def test_duplicate_item_ids(self):
        fx = make_fixture(self.tmp / "fx-dupid", "incumbent",
                          [choice_item(1), choice_item(1)])
        self.run_fail(self._args(fx, "dupid"), "duplicate item id")

    def test_noul_label_order_fail_closed(self):
        bad = noul_item(1)
        bad["labels"] = ["yes", "no"]  # adapter requires ["no","yes"]
        fx = make_fixture(self.tmp / "fx-noul", "incumbent", [bad])
        self.run_fail(self._args(fx, "noul"), "noul labels")


# ---------------------------------------------------------------------------
# Line-2 T / pack / identity negatives + probe-total sourcing
# ---------------------------------------------------------------------------
class TestLine2Negatives(AggTestCase):
    def _fx(self, name="fx-l2", items=None, **kw):
        items = items or [choice_item(1), noul_item(2), score_item(3)]
        return make_fixture(self.tmp / name, "line2", items, **kw)

    def test_missing_eval_T(self):
        fx = self._fx()
        args = fx.agg_args(self.tmp / "o1", self.tmp / "r1.json")
        i = args.index("--eval-T")
        del args[i:i + 2]
        self.run_fail(args, "--eval-T")

    def test_eval_T_range(self):
        fx = self._fx()
        args = fx.agg_args(self.tmp / "o2", self.tmp / "r2.json")
        i = args.index("--eval-T")
        args[i + 1] = "0"
        self.run_fail(args, "outside")

    def test_eval_T_vs_token_array_mismatch(self):
        fx = self._fx(token_array_T=64)  # pack tokens padded at T=64
        args = fx.agg_args(self.tmp / "o3", self.tmp / "r3.json")  # --eval-T 32
        self.run_fail(args, "token-array T")

    def test_pack_meta_T_mismatch(self):
        fx = self._fx(pack_meta_max_seq_len=64)
        args = fx.agg_args(self.tmp / "o4", self.tmp / "r4.json")
        self.run_fail(args, "max_seq_len")

    def test_max_valid_len_over_T(self):
        items = [choice_item(1), noul_item(2)]
        fx = self._fx("fx-l2-over", items=items)
        new_lens = list(fx.lens)
        new_lens[0] = fx.T + 1
        (fx.pack_dir / f"{fx.split}_len.bin").write_bytes(
            struct.pack(f"<{len(new_lens)}i", *new_lens))
        fx.pack_shas[f"{fx.split}_len.bin"] = sha256_file(
            fx.pack_dir / f"{fx.split}_len.bin")
        args = fx.agg_args(self.tmp / "o5", self.tmp / "r5.json")
        self.run_fail(args, "max valid len")

    def test_missing_pack_sha_arg(self):
        fx = self._fx()
        args = fx.agg_args(self.tmp / "o6", self.tmp / "r6.json")
        i = args.index("--line2-pack-tokens-sha256")
        del args[i:i + 2]
        self.run_fail(args, "pack SHA argv pins")

    def test_pack_sha_mismatch(self):
        for flag, name in (("--line2-pack-meta-sha256", "meta"),
                           ("--line2-pack-tokens-sha256", "tokens"),
                           ("--line2-pack-len-sha256", "len"),
                           ("--line2-pack-vocab-sha256", "vocab")):
            fx = self._fx(f"fx-l2-sha-{name}")
            args = fx.agg_args(self.tmp / f"o7{name}", self.tmp / f"r7{name}.json")
            i = args.index(flag)
            args[i + 1] = "0" * 64
            self.run_fail(args, "SHA mismatch")

    def test_pack_dir_purity_extra_file(self):
        fx = self._fx("fx-l2-purity", extra_pack_file="rowmap.json")
        args = fx.agg_args(self.tmp / "o8", self.tmp / "r8.json")
        self.run_fail(args, "exactly the four LM pack files")

    def test_pack_dir_purity_decision_suffix(self):
        fx = self._fx("fx-l2-purity2", extra_pack_file="odreal_k.bin")
        args = fx.agg_args(self.tmp / "o9", self.tmp / "r9.json")
        self.run_fail(args, "exactly the four LM pack files")

    def test_valid_region_unk_fail_closed(self):
        bad = choice_item(1)
        bad["state"] = "s zzz"  # "zzz" is out of vocab -> UNK id 1
        fx = self._fx("fx-l2-unk", items=[bad, noul_item(2)])
        self.run_fail(fx.agg_args(self.tmp / "o10", self.tmp / "r10.json"),
                      "valid-region UNK")

    def test_checkpoint_mismatch(self):
        if not REAL_CHECKPOINT.is_file():
            self.skipTest("real checkpoint absent")
        fx = self._fx("fx-l2-ckpt")
        flipped = self.tmp / "flipped.ckpt"
        data = bytearray(REAL_CHECKPOINT.read_bytes())
        data[100] ^= 0xFF
        flipped.write_bytes(bytes(data))
        args = fx.agg_args(self.tmp / "o11", self.tmp / "r11.json")
        args += ["--checkpoint", str(flipped)]
        self.run_fail(args, "checkpoint")

    def test_checkpoint_positive_verification(self):
        if not REAL_CHECKPOINT.is_file():
            self.skipTest("real checkpoint absent")
        fx = self._fx("fx-l2-ckpt-ok")
        report = self.tmp / "r12.json"
        args = fx.agg_args(self.tmp / "o12", report)
        args += ["--checkpoint", str(REAL_CHECKPOINT)]
        self.run_ok(args)
        rep = json.loads(report.read_text())
        self.assertTrue(rep["line2"]["identity"]["identity_verified"]["checkpoint"])
        self.assertEqual(rep["line2"]["identity"]["checkpoint_header"]["num_params"],
                         12096768)
        self.assertEqual(rep["checkpoint_identity_sha256"],
                         "09d16da0c85cdca7ab0209debe380af556017991a5550d9cddb7c2d9461212d4")
        self.assertEqual(rep["checkpoint_num_params"], 12096768)

    def test_canonical_mode_pin_enforcement_fast_fail(self):
        # No overrides => canonical mode; argv-block pin checks fire fast.
        base = ["--worktree", str(WT), "--arm", "line2",
                "--emission", str(self.tmp / "none.bin"),
                "--pack", str(self.tmp / "nonepack"),
                "--out-dir", str(self.tmp / "oc"), "--report", str(self.tmp / "rc.json")]
        pins = ["--line2-pack-meta-sha256", "0" * 64,
                "--line2-pack-tokens-sha256", "0" * 64,
                "--line2-pack-len-sha256", "0" * 64,
                "--line2-pack-vocab-sha256", "0" * 64]
        # wrong eval-T vs the ruled 1683
        self.run_fail(base + pins + ["--eval-T", "1024"], "ruled 1683")
        # pack vocab SHA argv pin must equal the pinned arm vocab SHA
        self.run_fail(base + pins + ["--eval-T", "1683"], "byte-verbatim vocab.json")
        # missing pack pins in canonical mode
        self.run_fail(base + ["--eval-T", "1683"], "pack SHA argv pins")

    def test_canonical_mode_real_pin_chain_rejects_synthetic_pack(self):
        # Canonical mode with correct argv-level pins proceeds through the real
        # pinned inputs (score.py/source/pinned/formatters/ruling/fixture doc/
        # collection/checkpoint/arm vocab+meta/tokenizer) and must fail closed
        # at the synthetic pack's SHA mismatch.
        fx = self._fx("fx-l2-canon")
        base = ["--worktree", str(WT), "--arm", "line2",
                "--emission", str(fx.emission_path),
                "--pack", str(fx.pack_dir),
                "--out-dir", str(self.tmp / "oc2"),
                "--report", str(self.tmp / "rc2.json"),
                "--eval-T", "1683",
                "--line2-pack-meta-sha256", "0" * 64,
                "--line2-pack-tokens-sha256", "0" * 64,
                "--line2-pack-len-sha256", "0" * 64,
                "--line2-pack-vocab-sha256", agg.LINE2_VOCAB_SHA256]
        self.run_fail(base, "SHA mismatch")

    def test_line2_only_args_rejected_for_legacy_arms(self):
        fx = make_fixture(self.tmp / "fx-leg", "incumbent", [choice_item(1)])
        args = fx.agg_args(self.tmp / "o13", self.tmp / "r13.json")
        args += ["--line2-pack-meta-sha256", "0" * 64]
        self.run_fail(args, "line2-only")
        args = fx.agg_args(self.tmp / "o14", self.tmp / "r14.json")
        args += ["--checkpoint", str(REAL_CHECKPOINT)]
        self.run_fail(args, "line2-only")

    def test_legacy_eval_T_crosscheck(self):
        fx = make_fixture(self.tmp / "fx-legT", "incumbent", [choice_item(1)])
        good = fx.agg_args(self.tmp / "o15", self.tmp / "r15.json")
        good += ["--eval-T", str(fx.T)]
        self.run_ok(good)
        bad = fx.agg_args(self.tmp / "o16", self.tmp / "r16.json")
        bad += ["--eval-T", str(fx.T + 1)]
        self.run_fail(bad, "pack-derived T")


class TestExpectPinsProbeTotals(AggTestCase):
    """Probe-style totals must come from the supplied pack/row map, never
    from the full 820400-position total (lead fixture doc 14063416…)."""

    def _fx(self):
        items = [choice_item(1), noul_item(2), score_item(3)]
        return make_fixture(self.tmp / "fx-probe", "line2", items)

    def test_expect_pins_from_row_map_pass(self):
        fx = self._fx()
        positions = sum(l - 1 for l in fx.lens)
        report = self.tmp / "rp.json"
        args = fx.agg_args(self.tmp / "op", report)
        args += ["--expect-rows", str(len(fx.lens)),
                 "--expect-positions", str(positions),
                 "--expect-emission-bytes", str(17 + 12 * positions)]
        self.run_ok(args)
        rep = json.loads(report.read_text())
        self.assertEqual(rep["enforced_expectations"]["rows"], len(fx.lens))
        self.assertEqual(rep["enforced_expectations"]["positions"], positions)
        self.assertEqual(rep["enforced_expectations"]["emission_bytes"],
                         17 + 12 * positions)
        self.assertEqual(rep["enforced_expectations"]["source"], "argv --expect-*")
        self.assertFalse(rep["line2"]["full_pins"]["applied"])

    def test_expect_positions_full_total_rejected(self):
        fx = self._fx()
        args = fx.agg_args(self.tmp / "op2", self.tmp / "rp2.json")
        args += ["--expect-rows", str(len(fx.lens)),
                 "--expect-positions", "820400"]  # full total, not the map
        self.run_fail(args, "supplied pack/row map")

    def test_expect_rows_mismatch(self):
        fx = self._fx()
        args = fx.agg_args(self.tmp / "op3", self.tmp / "rp3.json")
        args += ["--expect-rows", "107"]  # probe row count, wrong for this map
        self.run_fail(args, "--expect-rows")

    def test_expect_emission_bytes_mismatch(self):
        fx = self._fx()
        positions = sum(l - 1 for l in fx.lens)
        args = fx.agg_args(self.tmp / "op4", self.tmp / "rp4.json")
        args += ["--expect-emission-bytes", str(17 + 12 * positions + 12)]
        self.run_fail(args, "enforced expected")


# ---------------------------------------------------------------------------
# O_EXCL, modes, redaction
# ---------------------------------------------------------------------------
class TestOexclRedaction(AggTestCase):
    def _fx(self):
        return make_fixture(self.tmp / "fx-oexcl", "line2",
                            [choice_item(1), noul_item(2)])

    def test_output_exists_oexcl(self):
        fx = self._fx()
        out_dir = self.tmp / "oo"
        out_dir.mkdir()
        (out_dir / FILES["official"]).write_text("pre-existing\n")
        self.run_fail(fx.agg_args(out_dir, self.tmp / "ro.json"), "O_EXCL")

    def test_report_exists_oexcl(self):
        fx = self._fx()
        report = self.tmp / "ro2.json"
        report.write_text("{}\n")
        self.run_fail(fx.agg_args(self.tmp / "oo2", report), "O_EXCL")

    def test_file_modes(self):
        fx = self._fx()
        out_dir = self.tmp / "oo3"
        report = self.tmp / "ro3.json"
        self.run_ok(fx.agg_args(out_dir, report))
        for fname in FILES.values():
            mode = stat.S_IMODE((out_dir / fname).stat().st_mode)
            self.assertEqual(mode, 0o600, fname)
        self.assertEqual(stat.S_IMODE(report.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(out_dir.stat().st_mode), 0o700)

    def test_report_redaction_aggregate_only(self):
        fx = self._fx()
        out_dir = self.tmp / "oo4"
        report = self.tmp / "ro4.json"
        self.run_ok(fx.agg_args(out_dir, report))
        text = report.read_text()
        rep = json.loads(text)
        self.assertTrue(rep["aggregate_only"])
        self.assertFalse(rep["raw_rows_ids_prose_or_token_strings_in_report"])
        # No item IDs, raw fields, prose, or token strings in the report.
        # Single-character synthetic values must be matched as complete JSON
        # strings: a bare substring needle such as "s" or "x" otherwise
        # false-fails on ordinary keys/words such as "rows" and "exit".
        for key in ('"id"', '"state"', '"question"', '"labels"', '"criteria"'):
            self.assertNotIn(key, text)
        for it in fx.items:
            self.assertNotIn(it["id"], text)
            self.assertNotIn(json.dumps(str(it["state"])), text)
            for opt in options_of(it["question"]):
                self.assertNotIn(json.dumps(opt["description"]), text)
        for word in ("syn-choice", "syn-noul", ": x", "y z"):
            self.assertNotIn(word, text)
        # but aggregate SHAs/counts are present
        self.assertIn("emission_sha256", rep)
        self.assertEqual(rep["rows"], 2)
        self.assertEqual(rep["emission_positions"], sum(l - 1 for l in fx.lens))


# ---------------------------------------------------------------------------
# Old-arm golden byte identity on the real collected emissions/packs
# ---------------------------------------------------------------------------
class TestOldArmGolden(AggTestCase):
    def _golden(self, arm):
        g = GOLDEN[arm]
        if not (g["emission"].is_file() and g["pack"].is_dir()):
            self.skipTest(f"golden fixtures for {arm} absent")
        out_dir = self.tmp / f"golden-{arm}"
        report = self.tmp / f"golden-{arm}-report.json"
        args = ["--worktree", str(WT), "--arm", arm,
                "--emission", str(g["emission"]),
                "--pack", str(g["pack"]),
                "--out-dir", str(out_dir), "--report", str(report),
                "--lp-provenance", "device"]
        proc = run_agg(args)
        self.assertEqual(proc.returncode, 0,
                         f"golden {arm} failed:\n{proc.stdout}\n{proc.stderr}")
        for fname, expected in g.items():
            if fname in ("emission", "pack"):
                continue
            got = sha256_file(out_dir / fname)
            self.assertEqual(got, expected, f"{arm} {fname} byte identity")
        rep = json.loads(report.read_text())
        self.assertEqual(rep["evidence_class"], "canonical")
        self.assertTrue(rep["canonical_mode"])
        self.assertTrue(rep["canonical_evidence"])
        self.assertEqual(rep["arm"], arm)
        self.assertEqual(rep["rows"], 2311)
        self.assertEqual(rep["eval_T"], 4096)  # legacy pack-derived T
        self.assertIsNone(rep["extrapolation_label"])
        self.assertIsNone(rep["line2"])
        self.assertEqual(rep["emission_positions"],
                         rep["expected_positions_sum_len_minus_1"])

    def test_golden_incumbent_byte_identity(self):
        self._golden("incumbent")

    def test_golden_nl1_byte_identity(self):
        self._golden("nl1")


# ---------------------------------------------------------------------------
# rig-jsonl-lint on the assigned files
# ---------------------------------------------------------------------------
class TestJsonlLint(AggTestCase):
    @unittest.skipUnless(RIG_JSONL_LINT.is_file(), "rig-jsonl-lint absent")
    def test_rig_jsonl_lint_pass(self):
        proc = subprocess.run([str(RIG_JSONL_LINT), str(AGG), str(TEST_FILE)],
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0,
                         f"rig-jsonl-lint failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertIn("JSONL_LINT_PASS", proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
