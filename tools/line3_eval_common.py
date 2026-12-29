#!/usr/bin/env python3
"""line3_eval_common.py — shared Line-3 (V16645) eval identity pins + helpers.

Single source of truth for the Line-3 official score.py eval path
(pod-eval-line3 seat, CPU-only prep; NO submit/GPU/Modal authority):

  - Line-3 identity pins RECEIVED and double-build verified by
    pod-vocab-scale (LINE3-BASELINE-CARD REV1.18 §2): vocab SHA-256
    2bdb3d88… (V=16645, at the frozen V<=16645 limit), role image
    87aad0be…, tokenizer module 27f45e0d… (same module as Line-2),
    training arm meta (pack train-shard-000) with max_seq_len=1024.
  - Formatter pins: evals/od-adapter/format.py + format_nl1.py + adapter.py
    byte-identical to the Line-2 official eval HEAD b7456f4 (the Line-3
    eval reuses the proven A1 row format unchanged).
  - score.py pin 478d14ae… (unmodified official OpenDecisions scorer;
    eval-only invariant: hashed, never modified, never trained on).
  - Runner emission format pins (M5LPEMIT1): 17-byte header
    (9-byte magic + u64 LE count) + 12-byte LE records
    [int32 row, int32 t, float32 gold_lp], strictly ascending (row, t).

Line-3 architecture (USER GO 13c69061 / LINE3-BASELINE-CARD): d_model=512,
n_heads=16, n_layers=4, d_ff=2048, params=31,540,736 (canary b67d768b
measured), training T=1024, B=16. Eval: FP32, batch 1, lm_mode 1.

NOT pinned yet (deliberately NOT hardcoded — fail-closed argv inputs
instead): the Line-3 eval T (requires the OD census on the Line-3 vocab,
LINE3-EVAL-HARNESS-PREP §2), the eval item list (census output), the
Line-3 checkpoint (baseline job 927bd63f running), and any lead ruling /
GO document. Real-mode tools take these as argv and verify structure
fail-closed; nothing here invents them.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
import sys

# Keep fixture/evidence dirs clean: never write __pycache__ next to
# tokenizer modules loaded from them (format_nl1.load_tokenizer_module
# imports by path; bytecode caches would otherwise land in 0700 dirs).
sys.dont_write_bytecode = True

# ---------------------------------------------------------------------------
# Line-3 identity pins (RECEIVED; verify on every real-mode use)
# ---------------------------------------------------------------------------
LINE3_VOCAB_SHA256 = "2bdb3d883edcf047974ef3081678ca983a14327c6a3a5770ff80c5703698679c"
LINE3_ROLE_IMAGE_SHA256 = "87aad0be8a3be488e8333f13ec080a2eaf4350ae6e4a7d21dd7c823c91571b57"
LINE3_VOCAB_SIZE = 16645
LINE3_TOKENIZER_SHA256 = "27f45e0d171a3bc4d7de115dc02edefc885ccd035357b217725a767bc6d7f7d8"
LINE3_TOKENIZER_PATH = Path(
    "/home/carlid/dev/m5-rig/wt/pod-vocab-scale/tools/nl_tokenizer.py")
LINE3_ARM_DIR = Path(
    "/home/carlid/dev/m5-rig/private/pod-vocab-scale-evidence"
    "/line3-v31/run-17f139d/pack/train-shard-000")
LINE3_ARM_META_SHA256 = "6fa38c6deb13d0c7114476c4c3f93f85eab9c77705dc59507ec3b04ecde1eb79"
LINE3_TRAINED_MAX_T = 1024

# Special-token IDs (identical across Line-1/2/3; format.py contract).
PAD_ID = 0
UNK_ID = 1
CLS_ID = 2
SEP_ID = 3
DECIDE_ID = 4
K_MAX = 8

# Line-3 architecture / eval run context (recorded; device-run argv supplies
# the dims — the preserved runner 2106308f is dimension-agnostic).
LINE3_RUN_CONTEXT = {
    "architecture": "d512/H16/L4/ff2048",
    "d_model": 512,
    "n_heads": 16,
    "n_layers": 4,
    "d_ff": 2048,
    "num_params": 31540736,
    "vocab_size": LINE3_VOCAB_SIZE,
    "k_max": K_MAX,
    "batch_size": 1,
    "compute_dtype": "fp32",
    "lm_mode": 1,
    "trained_max_T": LINE3_TRAINED_MAX_T,
    "seed": "TBD (lead pins at eval GO; Line-2 used 42)",
    "eval_T": ("1752 (census candidate, strict longest-row canonical row 825; "
               "lead confirms the exact eval T at the eval GO)"),
}

# ---------------------------------------------------------------------------
# Formatter + scorer pins (byte-identical to the Line-2 official eval HEAD)
# ---------------------------------------------------------------------------
FORMATTER_PIN_SHAS = {
    "format.py": "f043c57c35a1433f4a6386d6f337deb346d8505bc0330ed07b052d197ff11a9e",
    "format_nl1.py": "5c6c70fec62dff04eb837126cb738e3c9545ef4302742965e6a76441f29ea2e4",
    "adapter.py": "d132442dffd06a52dac3adaf489e10e40356cfb45eb93fccecbd3c6eecf4c42d",
}
SCORE_PY_PATH = Path(
    "/home/carlid/dev/m5-flash-decision/evals/phase0/.cache"
    "/ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe/score.py")
SCORE_PY_SHA256 = "478d14ae7a779c72e0dcd6c3225a3462e24faa8d7e8092afb0d6422ff84e4377"
OD_SOURCE_PATH = Path(
    "/home/carlid/dev/m5-flash-decision/evals/phase0/.cache"
    "/ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe/opendecisions.jsonl")
OD_SOURCE_SHA256 = "78614972006c5e5efbbfc121ce31e15cf576ef6c0cdf24a229b33d34d2bfcda6"

# ---------------------------------------------------------------------------
# Runner emission format pins (src/lm_emit.h / lm_gold_eval.cpp contract)
# ---------------------------------------------------------------------------
EMISSION_MAGIC = b"M5LPEMIT1"
EMISSION_HEADER_BYTES = 17           # 9-byte magic + u64 LE count
EMISSION_RECORD_BYTES = 12           # int32 row + int32 t + float32 gold_lp
EMISSION_BYTES_FORMULA = "17 + 12*predicted_positions"
DEFAULT_SPLIT = "odreal"

# Preserved Line-2 runner/eval HEADs the Line-3 path adapts (reference only).
LINE2_RUNNER_HEAD = "2106308fdb4357b93c6b9643cd657d77b1082089"
LINE2_EVAL_HEAD = "b7456f4e873799b82fa7e4767e521443eabb31c7"


def disclosure_label(eval_t: int, trained_max_t: int) -> str:
    """Mandatory extrapolation disclosure label, derived (never invented).

    Line-2 used the fixed label LINE2_T1683_EXTRAPOLATION_DISCLOSED because
    its ruled eval T (1683) exceeded the trained max T (1024). Line-3's census
    candidate eval T is 1752 (lead confirms at GO), so the label is derived
    from the actual argv T vs the
    trained max T: rows beyond trained T exercise RoPE/SSM ranges outside
    the training distribution and must be disclosed.
    """
    if eval_t > trained_max_t:
        return f"LINE3_T{eval_t}_EXTRAPOLATION_DISCLOSED"
    return f"LINE3_T{eval_t}_NO_EXTRAPOLATION"


# ---------------------------------------------------------------------------
# Hashing / JSONL / file helpers (fail-closed; O_EXCL 0600 writers)
# ---------------------------------------------------------------------------

class Line3EvalError(Exception):
    """Fail-closed abort. Messages are aggregate-only by construction:
    fixed category labels, row indices, and numeric counts only — never raw
    OD IDs, prose, prompts, option text, or token strings."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_texts(texts) -> str:
    return hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    """Newline JSONL iteration only; never splitlines() (U+2028/U+2029 safe)."""
    rows = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def require_sha(path: Path, expected: str, label: str) -> None:
    path = Path(path)
    if not path.is_file():
        raise Line3EvalError(f"missing_input: {label}")
    got = sha256_file(path)
    if got != expected:
        raise Line3EvalError(f"pin_sha_mismatch: {label}")


def write_file_600_oxcl(path: Path, data: bytes) -> str:
    """Write bytes mode 0600 with O_EXCL; return the SHA-256 of the bytes."""
    path = Path(path)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        raise Line3EvalError(f"output_exists_O_EXCL: path={path}")
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.chmod(path, 0o600)
    return hashlib.sha256(data).hexdigest()


def write_json_600_oxcl(path: Path, obj: dict) -> str:
    data = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return write_file_600_oxcl(path, data)


def checkpoint_identity(role_sha: str, vocab_sha: str) -> str:
    return hashlib.sha256(
        ("m5-checkpoint-identity-v1\n" + role_sha + "\n" + vocab_sha).encode()
    ).hexdigest()


def read_checkpoint_header(path: Path) -> dict:
    with Path(path).open("rb") as fh:
        header = fh.read(92)
    if len(header) != 92 or header[:8] != b"M5CKPT1\x00":
        raise Line3EvalError("checkpoint_header_mismatch")
    header_len = struct.unpack_from("<I", header, 8)[0]
    identity = header[12:76].decode("ascii")
    num_params = struct.unpack_from("<Q", header, 76)[0]
    payload_bytes = struct.unpack_from("<Q", header, 84)[0]
    if header_len != 64:
        raise Line3EvalError("checkpoint_header_length_mismatch")
    return {
        "identity_sha256": identity,
        "num_params": num_params,
        "payload_bytes": payload_bytes,
        "file_bytes": Path(path).stat().st_size,
    }


def load_formatter(worktree: Path, *, verify_pins: bool):
    """Import format.py / format_nl1.py / adapter.py from
    <worktree>/evals/od-adapter, defensively against sys.modules collisions
    with same-named modules from other worktrees."""
    import sys
    adapter_dir = Path(worktree) / "evals" / "od-adapter"
    if verify_pins:
        for name, expected in sorted(FORMATTER_PIN_SHAS.items()):
            require_sha(adapter_dir / name, expected, f"formatter {name}")
    for name in ("format_nl1", "format", "adapter"):
        mod = sys.modules.get(name)
        if mod is not None:
            mod_file = Path(getattr(mod, "__file__", "") or "").resolve()
            if mod_file != (adapter_dir / f"{name}.py").resolve():
                del sys.modules[name]
    sys.path.insert(0, str(adapter_dir))
    try:
        import format as fmt
        import format_nl1 as fnl
        import adapter as adapter_mod
    finally:
        try:
            sys.path.remove(str(adapter_dir))
        except ValueError:
            pass
    return fmt, fnl, adapter_mod, adapter_dir
