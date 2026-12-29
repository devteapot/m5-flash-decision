#!/usr/bin/env python3
"""line2_lm_gold_aggregate.py — versioned ADDITIVE Line-2 LM-gold aggregator.

pod-vocab-scale seat, CPU-only host aggregation. Additive successor of
pod-lmpath-kernel's lm_gold_aggregate.py (evidence copy SHA256
b8a012198219c9960db80422d2a63b66a1b131e791ce557900809fa22c89b016): the
incumbent/nl1 arms, their built-in pins, and their canonical behavior are
preserved as golden controls, and a canonical `line2` arm is added.

Governing documents (all SHA-verified in canonical line2 mode):
  - Lead eval-T ruling  private/lead-line2-baseline-v1/EVAL-T-RULING.md
    SHA256 a730b5af5dc44980bb7adb45a5371bb21c12ada3d36d04e4b9f17beffbc8e080
    (strict longest-row T1683, FP32, all 2311 pinned rows, 820400 positions).
  - Aggregator proposal private/pod-vocab-scale-evidence/line2-eval-census-4a7ff1e7/
    AGGREGATOR-PROPOSAL.md SHA256 8e45026be8715742ca0b70ca2be6b64e28ed8033296115aeb999deb9242a7b68.
  - Lead canonical fixture source private/lead-line2-baseline-v1/LINE2-COLAB-ARGV.md
    SHA256 14063416fa6a9e8c8c57088a4a6dc13d55a87bb0881f7d31f31b02fedf17021c
    (UNK token ID=1 with valid-region UNK count=0; seed 42; full T1683
    rows=2311 positions=820400 token bytes=7778826 emission bytes=9844817
    = 17 + 12*820400; probe = 107 rows from the pinned row map; staged pack
    dir holds EXACTLY the four LM pack files, row map outside data/).

UNCHANGED mathematical path (verbatim from the old aggregator; required by
proposal section 5): emission parser (M5LPEMIT1 + u64 LE count + 12-byte LE
records [int32 row, int32 t, float32 gold lp], strictly ascending (row,t);
size must equal 17 + 12*count), fp32->float64 exact widening, scoring_positions,
float64 FIXED-ORDER MEAN/SUM (ascending t within option, ascending j),
description/full-line spans, float64 subtract-max softmax (ascending j,
temperature 1), adapter position_probs_to_label_probs VERBATIM (imported from
the worktree; noul [true,false] -> labels ["no","yes"] swap fail-closed), and
the prediction JSONL schema/ordering ({"id","probs"} sort_keys, pinned order,
emitted rows only). No fields are added to prediction rows.

ADDITIVE changes (arm/T/pack/identity resolution + fail-closed checks only):
  - New `line2` arm: vocab 8de92ce4…ab01, role image 4e75dbd0…68a6, UNK id 1,
    PAD id 0, tokenizer nl_tokenizer.py SHA 27f45e0d…f7d8, arm vocab/meta
    read-only at private/pod-vocab-scale-evidence/line2-rebuild-0840929/
    pack/train-shard-000/ (vocab SHA 8de92ce4…ab01, meta SHA b984d0c1…f9d),
    collection SHA 4a7ff1e7…e419, checkpoint file SHA cb2baa4f…c97c8 with
    header identity 09d16da0…12d4 and num_params 12096768, ruling SHA
    a730b5af…e080, mandatory label LINE2_T1683_EXTRAPOLATION_DISCLOSED.
  - --eval-T is REQUIRED for line2 and must equal 1683 in canonical mode;
    pack meta max_seq_len, token-array T, max valid length, and argv T must
    agree (fail closed). Old arms keep pack-derived T; an optional --eval-T
    cross-check is enforced when supplied.
  - Line-2 eval-pack SHAs do not exist yet, so they are NEVER hardcoded:
    --line2-pack-{meta,tokens,len,vocab}-sha256 are required argv pins for
    the line2 arm in every mode and are enforced against the pack files
    (fail closed on missing/mismatch). In canonical mode the pack vocab SHA
    must equal the pinned arm vocab SHA (byte-verbatim vocab.json).
  - Canonical full pins (lead fixture doc): rows 2311, positions 820400,
    emission bytes 9844817 (17 + 12*820400), token bytes 7778826
    (2*1683*2311), strict-longest max valid len == T. They apply ONLY to a
    canonical line2 full run; probe/synthetic runs derive totals from the
    pack/row-map actually supplied (never from the full total). Optional
    --expect-rows/--expect-positions/--expect-emission-bytes argv pins are
    enforced when supplied (probe totals come from the pinned 107-row map).
  - Zero valid-region UNK is enforced for the line2 arm (UNK token ID = 1;
    the census valid-region UNK COUNT is 0 — the ID and the count are
    distinct pins and are reported separately).
  - Report gains eval_T / ruling / collection / checkpoint identity /
    num_params / extrapolation label / evidence-class fields (aggregate-only;
    no raw OD content, no token strings, no item IDs). Prediction rows are
    untouched.
  - Explicit synthetic overrides (--items/--vocab/--arm-meta or
    --lp-provenance synthetic) are labeled evidence_class
    "non_official_synthetic" and cannot satisfy canonical evidence.

Fail-closed (hard error, nonzero exit) on: missing or mismatched pins
(source / pinned file / pinned ID-list / tokenizer / formatter files / arm
vocab+meta+role / pack files / pack argv SHAs / score.py / ruling /
collection / fixture doc / checkpoint file+header), bad emission magic or
truncation, size != 17+12*count, count mismatch, non-finite lp, negative or
duplicate or misordered (row, t) records, row-index gaps, per-row position
sets != {0..len-2}, pack row-count mismatch, T disagreement (argv vs pack
meta vs token-array vs max valid len), row<->item mapping mismatch (rebuilt
valid_len or token bytes vs pack), valid-region UNK (line2), K/label count
mismatch, empty/out-of-range spans, duplicate item IDs, non-finite scores,
softmax normalization failure, enforced --expect-* mismatch.

Outputs (all mode 0600, O_EXCL; out-dir 0700): three predictions JSONL files
(official MEAN/description; SENSITIVITY SUM/description; SENSITIVITY
MEAN/full-line — explicitly labeled non-official) + an aggregate-only report
JSON. score.py is hashed (pin verification) but NEVER invoked here.

Usage:
  python3 line2_lm_gold_aggregate.py --worktree WT --arm incumbent|nl1|line2 \
      --emission PATH --pack DIR --out-dir DIR --report PATH \
      [--items PATH] [--vocab PATH --arm-meta PATH] [--tokenizer PATH] \
      [--split odreal] [--eval-T N] [--lp-provenance device|synthetic] \
      [--expect-rows N] [--expect-positions N] [--expect-emission-bytes N] \
      [--line2-pack-meta-sha256 H --line2-pack-tokens-sha256 H \
       --line2-pack-len-sha256 H --line2-pack-vocab-sha256 H] \
      [--checkpoint PATH] [--collection PATH] [--ruling PATH] \
      [--line2-fixture-doc PATH]

--items/--vocab/--arm-meta: explicit overrides (synthetic host-test mode);
the report records as-computed SHAs and labels the run non-official.
--eval-T: required for line2 (canonical: exactly 1683); optional cross-check
for old arms against the pack-derived T.
--line2-pack-*-sha256: required for line2 in every mode (no built-in pack
pins exist); rejected for other arms.
--checkpoint/--collection/--ruling/--line2-fixture-doc: line2 identity files;
default to the pinned paths, SHA-verified in canonical mode (and whenever an
explicit path is supplied); rejected for other arms.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path

AGGREGATOR_NAME = "line2_lm_gold_aggregate"
AGGREGATOR_VERSION = "1.0.0"
REPORT_SCHEMA = "pod-vocab-scale-line2-lm-gold-aggregate-v1"

# ---------------------------------------------------------------------------
# Legacy pins (verbatim from pod-lmpath-kernel lm_gold_aggregate.py)
# ---------------------------------------------------------------------------
SOURCE = Path("/home/carlid/dev/m5-flash-decision/evals/phase0/.cache/ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe/opendecisions.jsonl")
SOURCE_SHA256 = "78614972006c5e5efbbfc121ce31e15cf576ef6c0cdf24a229b33d34d2bfcda6"
PINNED = Path("/mnt/ssd/m5-datasets/od-eval-runs-scale01-20261223/scale01-t-seed42-0ff87bca/position_probs.jsonl")
PINNED_ID_LIST_SHA256 = "8476c2a6664ace7fc9b1ca364cd364bfee1e3a6d72e43810a40ee74a494de89e"
SCORE_PY = Path("/home/carlid/dev/m5-flash-decision/evals/phase0/.cache/ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe/score.py")
SCORE_SHA256 = "478d14ae7a779c72e0dcd6c3225a3462e24faa8d7e8092afb0d6422ff84e4377"
TOKENIZER = Path("/home/carlid/dev/m5-rig/private/pod-seed101-eval-prep-evidence/tokenizer-src/nl_tokenizer.py")
TOKENIZER_SHA256 = "27f45e0d171a3bc4d7de115dc02edefc885ccd035357b217725a767bc6d7f7d8"
ARM_PACKS = Path("/home/carlid/dev/m5-rig/private/pod-nl1-residual-evidence/build-r3/packs")
EMISSION_MAGIC = b"M5LPEMIT1"
EMISSION_HEADER = 9 + 8
EMISSION_RECORD = 12

# Pinned-subset FILE content pin (census/lead fixture doc; enforced for the
# line2 arm in canonical mode, recorded as-computed otherwise).
PINNED_FILE_SHA256 = "91d0667f2d9af6ab48f89e1fc57cffaa875225e4bc11cd393bb97a1b9384bdfe"

# Formatter identity pins (proposal section 1; byte-identical at eval HEAD
# 9700b8de158330452a59abda2331741be6bb78f9). Enforced for line2 canonical.
FORMATTER_PIN_SHAS = {
    "format.py": "f043c57c35a1433f4a6386d6f337deb346d8505bc0330ed07b052d197ff11a9e",
    "format_nl1.py": "5c6c70fec62dff04eb837126cb738e3c9545ef4302742965e6a76441f29ea2e4",
    "adapter.py": "d132442dffd06a52dac3adaf489e10e40356cfb45eb93fccecbd3c6eecf4c42d",
}

# ---------------------------------------------------------------------------
# Line-2 pins (lead ruling a730b5af… + canonical fixture doc 14063416…)
# ---------------------------------------------------------------------------
LINE2_EVAL_T = 1683
LINE2_TRAINED_MAX_T = 1024
LINE2_VOCAB_SHA256 = "8de92ce4084636343f00ab5cf9bc14a0c7e11207c815b1848a785a4ef851ab01"
LINE2_ROLE_SHA256 = "4e75dbd0d426091ceedcb1c06b8172588dc9ea6571b0d92525792f40966568a6"
LINE2_UNK_TOKEN = 1
LINE2_PAD_TOKEN = 0
LINE2_TOKENIZER = Path("/home/carlid/dev/m5-rig/wt/pod-vocab-scale/tools/nl_tokenizer.py")
LINE2_ARM_DIR = Path("/home/carlid/dev/m5-rig/private/pod-vocab-scale-evidence/line2-rebuild-0840929/pack/train-shard-000")
LINE2_ARM_META_SHA256 = "b984d0c12c4bd2486c044a954b8dce228eda279e48e601e4d9fef59a6cc0bf9d"
LINE2_COLLECTION = Path("/home/carlid/dev/m5-rig/private/pod-vocab-scale-evidence/line2-rebuild-0840929/collection-efae26ab/lead-collection.json")
LINE2_COLLECTION_SHA256 = "4a7ff1e7b5c1711537776130ccb9910fa1644288cee29697770aee6fd478e419"
LINE2_CHECKPOINT = Path("/home/carlid/dev/m5-rig/private/lead-line2-baseline-v1/line2-baseline-fp16-seed42.bin")
LINE2_CHECKPOINT_SHA256 = "cb2baa4f662df03880330e95387da759f5a22cd82c055998645fd07e079c97c8"
LINE2_CHECKPOINT_IDENTITY = "09d16da0c85cdca7ab0209debe380af556017991a5550d9cddb7c2d9461212d4"
LINE2_CHECKPOINT_NUM_PARAMS = 12096768
LINE2_CHECKPOINT_PAYLOAD_BYTES = 48387072
LINE2_CHECKPOINT_FILE_BYTES = 48387164
LINE2_RULING = Path("/home/carlid/dev/m5-rig/private/lead-line2-baseline-v1/EVAL-T-RULING.md")
LINE2_RULING_SHA256 = "a730b5af5dc44980bb7adb45a5371bb21c12ada3d36d04e4b9f17beffbc8e080"
LINE2_FIXTURE_DOC = Path("/home/carlid/dev/m5-rig/private/lead-line2-baseline-v1/LINE2-COLAB-ARGV.md")
LINE2_FIXTURE_DOC_SHA256 = "14063416fa6a9e8c8c57088a4a6dc13d55a87bb0881f7d31f31b02fedf17021c"
LINE2_EXTRAPOLATION_LABEL = "LINE2_T1683_EXTRAPOLATION_DISCLOSED"
# Canonical FULL-run pins (lead fixture doc). Applied only when a canonical
# line2 full run is claimed; probe/synthetic totals come from the supplied
# pack/row map instead.
LINE2_FULL_ROWS = 2311
LINE2_FULL_POSITIONS = 820400
LINE2_FULL_EMISSION_BYTES = 9844817  # 17 + 12*820400
LINE2_FULL_TOKEN_BYTES = 7778826     # 2*1683*2311
# Runner-argv context recorded from the lead fixture doc (NOT verified by
# this host aggregator; official max-seconds/pool/exec caps remain unpinned).
LINE2_RUN_CONTEXT = {
    "seed": 42,
    "compute_dtype": "fp32",
    "batch_size": 1,
    "architecture": "d256/H8/L4/ff1024",
    "lm_mode": 1,
    "vocab_size": 16510,
    "k_max": 8,
    "pad_token": 0,
    "unk_token": 1,
    "cls_token": 2,
    "sep_token": 3,
    "decide_token": 4,
    "source": "LINE2-COLAB-ARGV.md 14063416fa6a9e8c8c57088a4a6dc13d55a87bb0881f7d31f31b02fedf17021c (recorded, not aggregator-verified)",
}

ARMS = {
    "incumbent": {
        "vocab_sha256": "0d1f53a3ec4c6899430648f6af6d3036c9d05a213df79b242d60e1a59908af00",
        "role_image_sha256": "113f0aa513e7c4211e468a4b9d44a303700bf5762c684881a7eed67063a0a2af",
        "unk_token": -1,
        "formatter": "fmt",
        "arm_dir": ARM_PACKS / "incumbent" / "build-a" / "train-shard-000",
        "tokenizer_default": TOKENIZER,
    },
    "nl1": {
        "vocab_sha256": "86af9d57073a6885fa055c139b6776a1ea1c5dacdad1c2c0bf95c9d849288c7d",
        "role_image_sha256": "5562ba7b2bb82795e5a182aba848e6f54866c85ff0cf4f82ea017ba925b134f0",
        "unk_token": 1,
        "formatter": "fnl",
        "arm_dir": ARM_PACKS / "nl1" / "build-a" / "train-shard-000",
        "tokenizer_default": TOKENIZER,
    },
    "line2": {
        "vocab_sha256": LINE2_VOCAB_SHA256,
        "role_image_sha256": LINE2_ROLE_SHA256,
        "unk_token": LINE2_UNK_TOKEN,
        "pad_token": LINE2_PAD_TOKEN,
        "formatter": "fnl",
        "arm_dir": LINE2_ARM_DIR,
        "arm_meta_sha256": LINE2_ARM_META_SHA256,
        "tokenizer_default": LINE2_TOKENIZER,
    },
}
# Pack file pins (producer PACKET-INDEX.md SHA 1d5a8d56…8063, verified on disk).
# Legacy arms only; the line2 eval pack has no built-in pins (argv-supplied).
PACK_PIN_SHAS = {
    "incumbent": {
        "odreal_tokens.bin": "f7cb1efa98663fc84d798ea2214ab17d71c8ad9dd9b71a948e7230c83aadc7a2",
        "odreal_len.bin": "ba5dabab70a71c7d551fbec21381a58d94b794f3c301a281a0540b235ba9cfd8",
        "meta.json": "4ed41ef32ad86f16fd894bb80826b1ac456c419f2750c6e1a6356d3058e0b390",
        "vocab.json": "0d1f53a3ec4c6899430648f6af6d3036c9d05a213df79b242d60e1a59908af00",
    },
    "nl1": {
        "odreal_tokens.bin": "537e8bda4711e254342abef7870e254e744dd6902fa27dde73203851f600c6d4",
        "odreal_len.bin": "e3c1b5f5ff0cf1b612086778b2f58b883ac112e4d38e749b3d661ea50b501a0b",
        "meta.json": "7443a421ef98b12958a632caeeb326c69c5ab11b4e33fefb5a556d5efca2e9b3",
        "vocab.json": "86af9d57073a6885fa055c139b6776a1ea1c5dacdad1c2c0bf95c9d849288c7d",
    },
}


def fail(msg: str) -> None:
    raise SystemExit(f"line2_lm_gold_aggregate FAIL-CLOSED: {msg}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_texts(texts) -> str:
    return hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    """JSONL via newline iteration (never str.splitlines: U+2028/U+2029)."""
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def require_pin(path: Path, expect: str, what: str) -> None:
    """Fail closed on missing OR mismatched pinned input (hard error)."""
    if not path.is_file():
        fail(f"missing pinned input {what}: {path}")
    got = sha256_file(path)
    if got != expect:
        fail(f"{what} SHA mismatch: {got} != {expect}")


def parse_emission(path: Path) -> list[tuple[int, int, float]]:
    """Parse + fully validate the driver emission file. Fail-closed.

    Verbatim semantics from the old aggregator: size must equal
    17 + 12*count (header 9-byte magic + u64 LE count; 12-byte records).
    """
    if not path.is_file():
        fail(f"missing emission file: {path}")
    data = path.read_bytes()
    if len(data) < EMISSION_HEADER:
        fail("emission file shorter than header")
    if data[:9] != EMISSION_MAGIC:
        fail("emission magic mismatch")
    (count,) = struct.unpack_from("<Q", data, 9)
    expected = EMISSION_HEADER + count * EMISSION_RECORD
    if len(data) != expected:
        fail(f"emission size {len(data)} != header+count*record {expected} "
             f"(truncated or count mismatch)")
    records = []
    prev = None
    for i in range(count):
        off = EMISSION_HEADER + i * EMISSION_RECORD
        row, t = struct.unpack_from("<ii", data, off)
        (lp,) = struct.unpack_from("<f", data, off + 8)
        if not math.isfinite(lp):
            fail(f"non-finite lp at record {i} (row={row} t={t})")
        if row < 0 or t < 0:
            fail(f"negative row/t at record {i}")
        if prev is not None and (row, t) <= prev:
            fail(f"duplicate/misordered record at index {i}: {(row, t)} <= {prev}")
        prev = (row, t)
        records.append((row, t, lp))
    return records


def scoring_positions(span, valid_len: int) -> list[int]:
    """Positions t whose next-token distribution scores span tokens [ds, de)."""
    ds, de = span
    if not (0 <= ds < de <= valid_len):
        fail(f"span {span} outside row valid_len {valid_len}")
    if de - ds < 1:
        fail("empty description span")
    positions = list(range(ds - 1, de - 1))
    if not positions or positions[0] < 0 or positions[-1] > valid_len - 2:
        fail(f"scoring positions outside predictable range for span {span}")
    return positions


def option_scores(spans, valid_len: int, lp_by_t: list[float], reducer: str) -> list[float]:
    """R1 float64 fixed-order per-option scores (ascending t, ascending j)."""
    scores = []
    for span in spans:
        pos = scoring_positions(span, valid_len)
        total = 0.0
        for t in pos:  # fixed ascending-t order, float64
            v = lp_by_t[t]
            if not math.isfinite(v):
                fail(f"non-finite log-prob at t={t}")
            total += v
        n = len(pos)
        scores.append(total / n if reducer == "mean" else total)
    return scores


def softmax(scores: list[float]) -> list[float]:
    """float64 subtract-max softmax, ascending j, temperature 1 (R1)."""
    if not scores:
        fail("empty score list")
    m = max(scores)
    exps = [math.exp(s - m) for s in scores]
    total = sum(exps)
    if total <= 0 or not math.isfinite(total):
        fail("softmax normalization failed")
    return [e / total for e in exps]


def write_predictions_oexcl(path: Path, lines: list[str]) -> str:
    if path.exists():
        fail(f"output exists (O_EXCL): {path}")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    os.chmod(path, 0o600)
    return sha256_file(path)


# ---------------------------------------------------------------------------
# Line-2 checkpoint identity (mirrors the census verifier; fail-closed)
# ---------------------------------------------------------------------------

def checkpoint_identity(role_sha: str, vocab_sha: str) -> str:
    return hashlib.sha256(
        ("m5-checkpoint-identity-v1\n" + role_sha + "\n" + vocab_sha).encode()
    ).hexdigest()


def read_checkpoint_header(path: Path) -> dict:
    with path.open("rb") as fh:
        header = fh.read(92)
    if len(header) != 92 or header[:8] != b"M5CKPT1\x00":
        fail("checkpoint magic/header mismatch")
    header_len = struct.unpack_from("<I", header, 8)[0]
    identity = header[12:76].decode("ascii")
    num_params = struct.unpack_from("<Q", header, 76)[0]
    payload_bytes = struct.unpack_from("<Q", header, 84)[0]
    if header_len != 64:
        fail("checkpoint identity header length mismatch")
    return {
        "identity_sha256": identity,
        "num_params": num_params,
        "payload_bytes": payload_bytes,
        "file_bytes": path.stat().st_size,
    }


def verify_line2_checkpoint(path: Path) -> dict:
    """Fail closed unless the checkpoint file + header match every line2 pin."""
    require_pin(path, LINE2_CHECKPOINT_SHA256, "line2 checkpoint file")
    header = read_checkpoint_header(path)
    derived = checkpoint_identity(LINE2_ROLE_SHA256, LINE2_VOCAB_SHA256)
    if header["identity_sha256"] != LINE2_CHECKPOINT_IDENTITY:
        fail(f"checkpoint identity mismatch: {header['identity_sha256']} != {LINE2_CHECKPOINT_IDENTITY}")
    if derived != LINE2_CHECKPOINT_IDENTITY:
        fail(f"derived checkpoint identity mismatch: {derived} != {LINE2_CHECKPOINT_IDENTITY}")
    if header["num_params"] != LINE2_CHECKPOINT_NUM_PARAMS:
        fail(f"checkpoint num_params mismatch: {header['num_params']} != {LINE2_CHECKPOINT_NUM_PARAMS}")
    if header["payload_bytes"] != LINE2_CHECKPOINT_PAYLOAD_BYTES:
        fail(f"checkpoint payload bytes mismatch: {header['payload_bytes']} != {LINE2_CHECKPOINT_PAYLOAD_BYTES}")
    if header["file_bytes"] != LINE2_CHECKPOINT_FILE_BYTES or \
            header["file_bytes"] != header["payload_bytes"] + 92:
        fail(f"checkpoint file bytes mismatch: {header['file_bytes']}")
    return header


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--worktree", required=True)
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--emission", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--items", default=None,
                    help="explicit items JSONL (tests); default = pinned 2311 "
                         "derived from the SHA-pinned source + pinned list")
    ap.add_argument("--vocab", default=None,
                    help="explicit arm vocab.json (synthetic tests); default = "
                         "SHA-pinned arm pack vocab")
    ap.add_argument("--arm-meta", default=None,
                    help="explicit arm meta.json (synthetic tests); default = "
                         "SHA-pinned arm pack meta")
    ap.add_argument("--lp-provenance", default="device",
                    choices=["device", "synthetic"])
    ap.add_argument("--tokenizer", default=None,
                    help="tokenizer module path; default = the arm's pinned "
                         "tokenizer path (SHA-enforced in canonical mode)")
    ap.add_argument("--split", default="odreal",
                    help="pack split name for {split}_tokens.bin/{split}_len.bin")
    ap.add_argument("--eval-T", type=int, default=None,
                    help="required for line2 (canonical: exactly 1683); optional "
                         "cross-check for legacy arms vs the pack-derived T")
    ap.add_argument("--expect-rows", type=int, default=None,
                    help="enforced expected pack row count (e.g. probe row map)")
    ap.add_argument("--expect-positions", type=int, default=None,
                    help="enforced expected sum(len-1) (from the supplied pack/row map)")
    ap.add_argument("--expect-emission-bytes", type=int, default=None,
                    help="enforced expected emission file bytes (17 + 12*positions)")
    ap.add_argument("--line2-pack-meta-sha256", default=None)
    ap.add_argument("--line2-pack-tokens-sha256", default=None)
    ap.add_argument("--line2-pack-len-sha256", default=None)
    ap.add_argument("--line2-pack-vocab-sha256", default=None)
    ap.add_argument("--checkpoint", default=None,
                    help="line2 checkpoint path (default: pinned path)")
    ap.add_argument("--collection", default=None,
                    help="line2 lead-collection path (default: pinned path)")
    ap.add_argument("--ruling", default=None,
                    help="line2 eval-T ruling path (default: pinned path)")
    ap.add_argument("--line2-fixture-doc", default=None,
                    help="line2 canonical fixture doc path (default: pinned path)")
    args = ap.parse_args()

    wt = Path(args.worktree)
    od_adapter = wt / "evals" / "od-adapter"
    sys.path.insert(0, str(od_adapter))
    import format as fmt
    import format_nl1 as fnl
    import adapter as adapter_mod

    arm = args.arm
    spec = ARMS[arm]
    pack = Path(args.pack)
    split = args.split
    is_line2 = arm == "line2"
    # Canonical mode = the real pinned run (all pins enforced). Any
    # explicit override (--items/--vocab/--arm-meta) is synthetic test mode:
    # pins are recorded as-computed in the report instead of enforced.
    canonical_mode = args.items is None and not (args.vocab or args.arm_meta)
    synthetic_overrides = []
    if args.items is not None:
        synthetic_overrides.append("items")
    if args.vocab or args.arm_meta:
        synthetic_overrides.append("vocab/arm-meta")
    if args.lp_provenance == "synthetic":
        synthetic_overrides.append("lp-provenance")
    evidence_class = "non_official_synthetic" if synthetic_overrides else "canonical"
    # Canonical FULL line2 pins apply only to a canonical line2 run; probe and
    # synthetic runs derive totals from the pack/row map actually supplied.
    line2_full = is_line2 and canonical_mode

    # --- argv shape validation (fail closed, before any file access) ---
    line2_pack_argv = {
        "meta.json": args.line2_pack_meta_sha256,
        f"{split}_tokens.bin": args.line2_pack_tokens_sha256,
        f"{split}_len.bin": args.line2_pack_len_sha256,
        "vocab.json": args.line2_pack_vocab_sha256,
    }
    if is_line2:
        if args.eval_T is None:
            fail("line2 arm requires --eval-T (canonical ruling value: 1683)")
        if not (1 <= args.eval_T <= fmt.MAX_SEQ_LEN_LIMIT):
            fail(f"--eval-T {args.eval_T} outside [1, {fmt.MAX_SEQ_LEN_LIMIT}]")
        missing = [name for name, value in line2_pack_argv.items() if not value]
        if missing:
            fail(f"line2 arm requires explicit pack SHA argv pins (no built-in "
                 f"pack pins exist); missing: {missing}")
        if line2_full and args.eval_T != LINE2_EVAL_T:
            fail(f"canonical line2 --eval-T {args.eval_T} != ruled {LINE2_EVAL_T}")
        if line2_full and args.line2_pack_vocab_sha256 != LINE2_VOCAB_SHA256:
            fail("canonical line2 pack vocab SHA must equal the pinned arm "
                 f"vocab SHA (byte-verbatim vocab.json): {LINE2_VOCAB_SHA256}")
    else:
        if any(line2_pack_argv.values()):
            fail("--line2-pack-*-sha256 arguments are line2-only")
        for name, value in (("--checkpoint", args.checkpoint),
                            ("--collection", args.collection),
                            ("--ruling", args.ruling),
                            ("--line2-fixture-doc", args.line2_fixture_doc)):
            if value is not None:
                fail(f"{name} is line2-only")
        if args.eval_T is not None and not (1 <= args.eval_T <= fmt.MAX_SEQ_LEN_LIMIT):
            fail(f"--eval-T {args.eval_T} outside [1, {fmt.MAX_SEQ_LEN_LIMIT}]")

    # --- pinned inputs (fail closed on missing/mismatch) ---
    require_pin(SCORE_PY, SCORE_SHA256, "score.py (must stay unmodified; hashed only, never invoked)")
    pinned_file_sha_actual = None
    if args.items is None:
        require_pin(SOURCE, SOURCE_SHA256, "OD source")
        if not PINNED.is_file():
            fail(f"missing pinned subset file: {PINNED}")
        pinned_file_sha_actual = sha256_file(PINNED)
        if line2_full and pinned_file_sha_actual != PINNED_FILE_SHA256:
            fail(f"pinned subset file SHA mismatch: {pinned_file_sha_actual} != {PINNED_FILE_SHA256}")
        pinned_ids = [r["id"] for r in load_jsonl(PINNED)]
        if sha256_texts(pinned_ids) != PINNED_ID_LIST_SHA256:
            fail("pinned subset ID-list SHA mismatch")
        items_all = load_jsonl(SOURCE)
        wanted = set(pinned_ids)
        items = [it for it in items_all if it["id"] in wanted]
        if [it["id"] for it in items] != pinned_ids:
            fail("pinned subset order differs from source order")
        id_list_sha = PINNED_ID_LIST_SHA256
        source_sha = SOURCE_SHA256
    else:
        items_path = Path(args.items)
        if not items_path.is_file():
            fail(f"missing --items file: {items_path}")
        items = load_jsonl(items_path)
        id_list_sha = sha256_texts([it["id"] for it in items])
        source_sha = sha256_file(items_path)
    n_items = len(items)
    ids_seen = set()
    for it in items:
        if it["id"] in ids_seen:
            fail(f"duplicate item id {it['id']!r}")
        ids_seen.add(it["id"])

    # --- formatter identity (line2 canonical enforces the proposal pins) ---
    formatter_shas = {}
    for name in FORMATTER_PIN_SHAS:
        fpath = od_adapter / name
        if not fpath.is_file():
            fail(f"missing formatter file: {fpath}")
        formatter_shas[name] = sha256_file(fpath)
        if line2_full and formatter_shas[name] != FORMATTER_PIN_SHAS[name]:
            fail(f"formatter {name} SHA mismatch: {formatter_shas[name]} != {FORMATTER_PIN_SHAS[name]}")

    # --- line2 identity files (canonical mode, or explicit path supplied) ---
    line2_identity = None
    if is_line2:
        ruling_path = Path(args.ruling) if args.ruling else LINE2_RULING
        fixture_path = Path(args.line2_fixture_doc) if args.line2_fixture_doc else LINE2_FIXTURE_DOC
        collection_path = Path(args.collection) if args.collection else LINE2_COLLECTION
        checkpoint_path = Path(args.checkpoint) if args.checkpoint else LINE2_CHECKPOINT
        identity_verified = {"ruling": False, "fixture_doc": False,
                             "collection": False, "checkpoint": False}
        checkpoint_header = None
        if line2_full or args.ruling:
            require_pin(ruling_path, LINE2_RULING_SHA256, "line2 eval-T ruling")
            identity_verified["ruling"] = True
        if line2_full or args.line2_fixture_doc:
            require_pin(fixture_path, LINE2_FIXTURE_DOC_SHA256, "line2 canonical fixture doc")
            identity_verified["fixture_doc"] = True
        if line2_full or args.collection:
            require_pin(collection_path, LINE2_COLLECTION_SHA256, "line2 lead collection")
            identity_verified["collection"] = True
        if line2_full or args.checkpoint:
            checkpoint_header = verify_line2_checkpoint(checkpoint_path)
            identity_verified["checkpoint"] = True
        line2_identity = {
            "ruling_path": str(ruling_path),
            "ruling_sha256": LINE2_RULING_SHA256,
            "fixture_doc_path": str(fixture_path),
            "fixture_doc_sha256": LINE2_FIXTURE_DOC_SHA256,
            "collection_path": str(collection_path),
            "collection_sha256": LINE2_COLLECTION_SHA256,
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_file_sha256": LINE2_CHECKPOINT_SHA256,
            "checkpoint_identity_sha256": LINE2_CHECKPOINT_IDENTITY,
            "checkpoint_num_params": LINE2_CHECKPOINT_NUM_PARAMS,
            "identity_verified": identity_verified,
            "checkpoint_header": checkpoint_header,
        }

    # --- arm context (SHA-pinned vocab/role/tokenizer, or explicit overrides
    # for synthetic host tests; overrides are recorded in the report) ---
    if args.vocab or args.arm_meta:
        if not (args.vocab and args.arm_meta):
            fail("--vocab and --arm-meta must be given together")
        vocab_path = Path(args.vocab)
        meta_path = Path(args.arm_meta)
        if not vocab_path.is_file() or not meta_path.is_file():
            fail("missing --vocab/--arm-meta file")
        vocab_sha_actual = sha256_file(vocab_path)
        arm_meta_sha_actual = sha256_file(meta_path)
        role_sha_actual = None
        arm_pin_note = "explicit override (synthetic test mode)"
    else:
        vocab_path = spec["arm_dir"] / "vocab.json"
        meta_path = spec["arm_dir"] / "meta.json"
        require_pin(vocab_path, spec["vocab_sha256"], f"{arm} arm vocab")
        vocab_sha_actual = spec["vocab_sha256"]
        if "arm_meta_sha256" in spec:
            require_pin(meta_path, spec["arm_meta_sha256"], f"{arm} arm meta")
            arm_meta_sha_actual = spec["arm_meta_sha256"]
        else:
            arm_meta_sha_actual = sha256_file(meta_path) if meta_path.is_file() else None
        role_sha_actual = spec["role_image_sha256"]
        arm_pin_note = "SHA-pinned arm pack" if not is_line2 else \
            "SHA-pinned line2 arm pack (read-only)"
    vocab = fmt.load_vocab_json(vocab_path)
    arm_meta = json.loads(meta_path.read_text())
    roles = fmt.build_option_roles(vocab, fmt.K_MAX)
    if role_sha_actual is not None and roles["role_image_sha256"] != role_sha_actual:
        fail(f"{arm}: role image mismatch vs pin")
    if roles["role_image_sha256"] != arm_meta["option_roles"]["role_image_sha256"]:
        fail(f"{arm}: role image mismatch vs arm meta")
    if is_line2:
        unk = arm_meta.get("unk_token", arm_meta.get("unk_id", spec["unk_token"]))
    else:
        unk = arm_meta.get("unk_token", arm_meta.get("unk_id", -1))
    if role_sha_actual is not None and unk != spec["unk_token"]:
        fail(f"{arm}: unk_token mismatch vs pin")
    pad = arm_meta.get("pad_token", arm_meta.get("pad_id", 0))
    if role_sha_actual is not None and "pad_token" in spec and pad != spec["pad_token"]:
        fail(f"{arm}: pad_token mismatch vs pin")
    if spec["formatter"] == "fnl":
        tok_path = Path(args.tokenizer) if args.tokenizer else spec["tokenizer_default"]
        if canonical_mode:
            require_pin(tok_path, TOKENIZER_SHA256, f"{arm} tokenizer")
        elif not tok_path.is_file():
            fail(f"missing tokenizer: {tok_path}")
        tokenizer_sha_actual = sha256_file(tok_path)
        tok = fnl.load_tokenizer_module(tok_path, vocab)
        build_row = lambda it, T: fnl.format_a1_row(it, tok, T)
        spans_of = lambda it, ids, vl: fnl.a1_option_spans(it, tok, ids, vl, roles)
    else:
        tok_path = None
        tokenizer_sha_actual = None
        tok = None
        build_row = lambda it, T: fmt.format_a1_tokens_stats(
            it, vocab, T, truncate_state=False)[:2]
        spans_of = lambda it, ids, vl: fmt.a1_option_spans(it, ids, vl, vocab, roles)

    # --- pack files (read-only; legacy arms SHA-pinned, line2 argv-pinned) ---
    len_path = pack / f"{split}_len.bin"
    tokens_path = pack / f"{split}_tokens.bin"
    if not len_path.is_file() or not tokens_path.is_file():
        fail(f"pack missing {split}_len.bin/_tokens.bin in {pack}")
    pack_shas = {}
    pack_dir_entries = sorted(p.name for p in pack.iterdir()) if pack.is_dir() else []
    if is_line2:
        # No built-in line2 pack pins exist: the argv pins are enforced in
        # EVERY mode (fail closed on mismatch).
        for fname, expect in line2_pack_argv.items():
            p = pack / fname
            if not p.is_file():
                fail(f"line2 pack missing pinned file {fname} in {pack}")
            got = sha256_file(p)
            pack_shas[fname] = got
            if got != expect:
                fail(f"line2 pack file {fname} SHA mismatch: {got} != argv pin {expect}")
        # Data purity (lead fixture doc 14063416…): the staged pack dir holds
        # EXACTLY the four LM pack files; the probe row map stays in the
        # private evidence root outside data/, and no decision-file suffix
        # (_k/_target/_outcome/…) may ship with the pack.
        expected_pack_files = {"meta.json", "vocab.json",
                               f"{split}_tokens.bin", f"{split}_len.bin"}
        extra_entries = sorted(set(pack_dir_entries) - expected_pack_files)
        if extra_entries:
            fail(f"line2 pack dir must contain exactly the four LM pack files "
                 f"(row map outside data/; no decision-file suffixes); "
                 f"unexpected entries: {extra_entries}")
    else:
        for fname, expect in PACK_PIN_SHAS[arm].items():
            p = pack / fname
            if p.is_file():
                got = sha256_file(p)
                pack_shas[fname] = got
                if canonical_mode and got != expect:
                    fail(f"pack file {fname} SHA mismatch: {got} != {expect}")
    raw_len = len_path.read_bytes()
    if len(raw_len) % 4 != 0:
        fail("len.bin size not divisible by 4")
    lens = list(struct.unpack(f"<{len(raw_len) // 4}i", raw_len))
    if len(lens) != n_items:
        fail(f"pack rows {len(lens)} != items {n_items}")
    tokens_raw = tokens_path.read_bytes()
    T = len(tokens_raw) // (2 * len(lens))
    if len(tokens_raw) != 2 * T * len(lens):
        fail("tokens.bin size inconsistent with len.bin row count")
    token_array_bytes = len(tokens_raw)

    # --- eval-T resolution + cross-checks (fail closed on disagreement) ---
    pack_meta_path = pack / "meta.json"
    pack_meta = None
    pack_meta_max_seq_len = None
    if pack_meta_path.is_file():
        pack_meta = json.loads(pack_meta_path.read_text())
        pack_meta_max_seq_len = pack_meta.get("max_seq_len")
    max_valid_len = max(lens) if lens else 0
    if any(l < 1 for l in lens):
        fail("pack len.bin contains a row with valid_len < 1")
    if is_line2:
        eval_T = args.eval_T
        eval_T_source = "argv --eval-T cross-checked vs pack meta/token-array/max-valid-len"
        if pack_meta_max_seq_len is not None and pack_meta_max_seq_len != eval_T:
            fail(f"pack meta max_seq_len {pack_meta_max_seq_len} != --eval-T {eval_T}")
        if T != eval_T:
            fail(f"token-array T {T} != --eval-T {eval_T}")
        if max_valid_len > eval_T:
            fail(f"max valid len {max_valid_len} > --eval-T {eval_T} (over-T row; strict no-truncation)")
        if line2_full:
            if max_valid_len != eval_T:
                fail(f"canonical line2 strict-longest ruling: max valid len {max_valid_len} != T {eval_T}")
            if len(lens) != LINE2_FULL_ROWS:
                fail(f"canonical line2 rows {len(lens)} != pinned {LINE2_FULL_ROWS}")
            if token_array_bytes != LINE2_FULL_TOKEN_BYTES:
                fail(f"canonical line2 token bytes {token_array_bytes} != pinned {LINE2_FULL_TOKEN_BYTES}")
    else:
        eval_T = T
        eval_T_source = "pack-derived (legacy arm)"
        if args.eval_T is not None:
            if args.eval_T != T:
                fail(f"--eval-T {args.eval_T} != pack-derived T {T}")
            eval_T_source = "argv --eval-T matched pack-derived T"
    # Enforced expectation pins: explicit argv pins, plus the canonical full
    # line2 pins. Probe/synthetic totals come from the supplied pack/row map.
    expect_rows = args.expect_rows
    expect_positions = args.expect_positions
    expect_emission_bytes = args.expect_emission_bytes
    if line2_full:
        for name, argv_value, pin in (("rows", args.expect_rows, LINE2_FULL_ROWS),
                                      ("positions", args.expect_positions, LINE2_FULL_POSITIONS),
                                      ("emission_bytes", args.expect_emission_bytes, LINE2_FULL_EMISSION_BYTES)):
            if argv_value is not None and argv_value != pin:
                fail(f"canonical line2 --expect-{name} {argv_value} conflicts with pinned {pin}")
        expect_rows = LINE2_FULL_ROWS
        expect_positions = LINE2_FULL_POSITIONS
        expect_emission_bytes = LINE2_FULL_EMISSION_BYTES
    if expect_rows is not None and expect_rows != len(lens):
        fail(f"--expect-rows {expect_rows} != pack rows {len(lens)}")
    expected_total = sum(l - 1 for l in lens)
    if expect_positions is not None and expect_positions != expected_total:
        fail(f"--expect-positions {expect_positions} != pack sum(len-1) {expected_total} "
             "(totals must come from the supplied pack/row map)")
    if line2_full and expected_total != LINE2_FULL_POSITIONS:
        fail(f"canonical line2 sum(len-1) {expected_total} != pinned {LINE2_FULL_POSITIONS}")

    # --- emission parse + per-row completeness (fail-closed) ---
    emission_path = Path(args.emission)
    records = parse_emission(emission_path)
    emission_bytes = emission_path.stat().st_size
    if emission_bytes != EMISSION_HEADER + EMISSION_RECORD * len(records):
        fail(f"emission bytes {emission_bytes} != 17 + 12*count {EMISSION_HEADER + EMISSION_RECORD * len(records)}")
    if expect_emission_bytes is not None and emission_bytes != expect_emission_bytes:
        fail(f"emission bytes {emission_bytes} != enforced expected {expect_emission_bytes}")
    if len(records) != expected_total:
        fail(f"emission count {len(records)} != sum(len-1) {expected_total}")
    lp_by_row: list[list[float]] = [[float("nan")] * max(l - 1, 0) for l in lens]
    seen_rows = set()
    for row, t, lp in records:
        if row >= n_items:
            fail(f"emission row {row} out of range [0, {n_items})")
        if t > lens[row] - 2:
            fail(f"emission t={t} beyond predictable range for row {row} "
                 f"(len={lens[row]})")
        if not math.isnan(lp_by_row[row][t]):
            fail(f"duplicate position (row={row}, t={t})")
        lp_by_row[row][t] = float(lp)  # fp32 -> float64 exact widening
        seen_rows.add(row)
    if seen_rows != set(range(n_items)):
        fail("emission row-index gap (not exactly 0..N-1)")
    for row in range(n_items):
        if any(math.isnan(v) for v in lp_by_row[row]):
            fail(f"row {row}: missing predicted positions "
                 f"(emission does not cover 0..len-2)")

    # --- row<->item mapping cross-check + spans + aggregation ---
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(out_dir, 0o700)
    predictions = {"mean_description": [], "sum_description": [],
                   "mean_fullline": []}
    valid_region_unk_count = 0
    for i, it in enumerate(items):
        row_tokens = list(struct.unpack_from(f"<{T}H", tokens_raw, i * T * 2))
        valid_len = lens[i]
        # cross-check: rebuild the row and compare valid_len + token bytes
        try:
            ids_rebuilt, vl_rebuilt = build_row(it, eval_T)
        except ValueError as exc:
            fail(f"row {i}: row rebuild rejected at T={eval_T}: {exc}")
        if vl_rebuilt != valid_len:
            fail(f"row {i}: rebuilt valid_len {vl_rebuilt} != pack {valid_len} "
                 f"(row<->item mapping mismatch)")
        if list(ids_rebuilt[:valid_len]) != row_tokens[:valid_len]:
            fail(f"row {i}: rebuilt tokens != pack tokens (mapping mismatch)")
        if is_line2:
            # UNK token ID = 1; the census valid-region UNK COUNT is 0.
            # Enforced for the line2 arm in every mode (fail-closed).
            row_unk = sum(1 for token in row_tokens[:valid_len] if token == unk)
            valid_region_unk_count += row_unk
            if row_unk:
                fail(f"row {i}: valid-region UNK count {row_unk} != 0 "
                     f"(line2 census pin; UNK token id {unk})")
        spans_desc = [s["description_span"] for s in spans_of(it, row_tokens, valid_len)]
        spans_full = [s["line_span"] for s in spans_of(it, row_tokens, valid_len)]
        k = len(it["labels"])
        if len(spans_desc) != k or len(spans_full) != k:
            fail(f"item {it['id']}: span count != label count (K mismatch)")
        lp_by_t = lp_by_row[i]
        for key, spans, reducer in (
                ("mean_description", spans_desc, "mean"),
                ("sum_description", spans_desc, "sum"),
                ("mean_fullline", spans_full, "mean")):
            scores = option_scores(spans, valid_len, lp_by_t, reducer)
            pos_probs = softmax(scores)
            # R5: verbatim adapter mapping (imported from the worktree)
            label_probs = adapter_mod.position_probs_to_label_probs(it, pos_probs)
            if not label_probs or any(not math.isfinite(v) or v < 0
                                      for v in label_probs.values()):
                fail(f"item {it['id']}: invalid label probs")
            predictions[key].append(json.dumps(
                {"id": it["id"], "probs": label_probs}, sort_keys=True))

    # --- writers (O_EXCL, 0600) + aggregate-only report ---
    files = {
        "predictions_official_mean_description.jsonl": "mean_description",
        "predictions_SENSITIVITY_sum_description_nonofficial.jsonl": "sum_description",
        "predictions_SENSITIVITY_mean_fullline_nonofficial.jsonl": "mean_fullline",
    }
    out_shas = {}
    for fname, key in files.items():
        out_shas[fname] = write_predictions_oexcl(out_dir / fname, predictions[key])

    try:
        worktree_head = subprocess.check_output(
            ["git", "-C", str(wt), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        worktree_head = None
    report = {
        "schema": REPORT_SCHEMA,
        "aggregator": {"name": AGGREGATOR_NAME, "version": AGGREGATOR_VERSION},
        "aggregate_only": True,
        "raw_rows_ids_prose_or_token_strings_in_report": False,
        "arm": arm,
        "lp_provenance": args.lp_provenance,
        "canonical_mode": canonical_mode,
        "evidence_class": evidence_class,
        "canonical_evidence": evidence_class == "canonical",
        "synthetic_overrides": synthetic_overrides,
        "non_official_note": ("explicit synthetic overrides are labeled "
                              "non-official and cannot satisfy canonical "
                              "evidence") if synthetic_overrides else None,
        "rows": n_items,
        "emission_positions": len(records),
        "expected_positions_sum_len_minus_1": expected_total,
        "item_id_list_sha256": id_list_sha,
        "items_source_sha256": source_sha,
        "pinned_file_sha256": pinned_file_sha_actual,
        "emission_sha256": sha256_file(emission_path),
        "emission_bytes": emission_bytes,
        "emission_header_bytes": EMISSION_HEADER,
        "emission_record_bytes": EMISSION_RECORD,
        "pack_dir": str(pack),
        "pack_dir_entries": pack_dir_entries,
        "pack_file_sha256": pack_shas,
        "pack_meta_max_seq_len": pack_meta_max_seq_len,
        "arm_vocab_sha256": vocab_sha_actual,
        "arm_meta_sha256": arm_meta_sha_actual,
        "arm_role_image_sha256": roles["role_image_sha256"],
        "arm_pin_mode": arm_pin_note,
        "arm_unk_token": unk,
        "arm_pad_token": pad,
        "tokenizer_path": str(tok_path) if tok_path is not None else None,
        "tokenizer_sha256": tokenizer_sha_actual,
        "formatter_sha256": formatter_shas,
        "score_py_sha256": SCORE_SHA256,
        "eval_T": eval_T,
        "eval_T_source": eval_T_source,
        "token_array_T": T,
        "token_array_bytes": token_array_bytes,
        "max_valid_len": max_valid_len,
        "enforced_expectations": {
            "rows": expect_rows,
            "positions": expect_positions,
            "emission_bytes": expect_emission_bytes,
            "source": ("canonical line2 full pins (lead fixture doc)"
                       if line2_full else
                       ("argv --expect-*" if (args.expect_rows is not None or
                                              args.expect_positions is not None or
                                              args.expect_emission_bytes is not None)
                        else "pack-derived sum(len-1) only")),
        },
        "eval_T_ruling_sha256": LINE2_RULING_SHA256 if is_line2 else None,
        "collection_sha256": LINE2_COLLECTION_SHA256 if is_line2 else None,
        "checkpoint_identity_sha256": LINE2_CHECKPOINT_IDENTITY if is_line2 else None,
        "checkpoint_num_params": LINE2_CHECKPOINT_NUM_PARAMS if is_line2 else None,
        "extrapolation_label": LINE2_EXTRAPOLATION_LABEL if is_line2 else None,
        "line2": ({
            "eval_T_pin": LINE2_EVAL_T,
            "trained_max_T": LINE2_TRAINED_MAX_T,
            "full_pins": {
                "rows": LINE2_FULL_ROWS,
                "positions": LINE2_FULL_POSITIONS,
                "emission_bytes": LINE2_FULL_EMISSION_BYTES,
                "token_bytes": LINE2_FULL_TOKEN_BYTES,
                "applied": line2_full,
                "note": ("full pins apply only to a canonical line2 full run; "
                         "probe/synthetic totals come from the supplied "
                         "pack/row map (e.g. the pinned 107-row probe map)"),
            },
            "valid_region_unk_count": valid_region_unk_count,
            "unk_token_id": unk,
            "identity": line2_identity,
            "run_context_recorded_not_verified": LINE2_RUN_CONTEXT,
            "official_caps": "unpinned (lead-gated; not set by this aggregator)",
        } if is_line2 else None),
        "reducers": {
            "official": "MEAN over description_span (R1/R2)",
            "sensitivities": ["SUM over description_span (non-official)",
                              "MEAN over full line incl id: prefix (non-official)"],
        },
        "aggregation": "float64 fixed-order ascending t within option, "
                       "ascending j; softmax float64 subtract-max ascending j; "
                       "adapter position_probs_to_label_probs VERBATIM (R5)",
        "output_files_sha256": out_shas,
        "worktree_head": worktree_head,
    }
    rp = Path(args.report)
    if rp.exists():
        fail(f"report exists (O_EXCL): {rp}")
    fd = os.open(rp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.chmod(rp, 0o600)
    print(json.dumps({"status": "AGGREGATE_OK", "arm": arm, "rows": n_items,
                      "positions": len(records), "eval_T": eval_T,
                      "evidence_class": evidence_class,
                      "extrapolation_label": report["extrapolation_label"],
                      "lp_provenance": args.lp_provenance,
                      "outputs": out_shas, "report": str(rp)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
