#!/usr/bin/env python3
"""k_max=16 vocab role pins — pod-oov (format.py ownership across builder branches).

Purpose: pin the k_max=16 role/vocab/checkpoint identity artifacts that
pod-arch's Arm B (k_max16 readout head) and pod-corpora's K9..16 pack cutting
need before lead routes GPU (contract: docs/research/pod-arch-arm-prereg-20261222.md
section 3.1; request: pod-arch -> pod-oov board message).

What is pinned (all derived fail-closed from the SHA-verified pinned production
word vocab, external-train-only, and asserted against the constants below):

  - option-number tokens "1".."16" presence (roles fail closed without them:
    tasks/phase1/gen.py derive_roles requires every "1"..k_max token present);
  - the k_max=16 completed vocab (append-only via format.complete_option_roles_
    vocab(vocab, 16)); for the pinned production vocab ALL tokens "1".."16"
    are already present, so the vocab bytes are UNCHANGED;
  - role image at k_max=16 (tasks/phase1/gen.py build_option_roles(vocab, 16));
  - checkpoint identity at k_max=16 (C++ formula replica:
    sha256("m5-checkpoint-identity-v1\n" + role_image + "\n" + vocab_sha));
  - num_params at k_max=16 (param_init.h compute_layout replica, baseline
    3,017,856 asserted at k_max=8).

Fail-closed semantics: the CLI verifies the input vocab SHA, re-derives every
pin, and refuses to emit unless every derived value equals the pinned constant.
Old-k_max=8 checkpoints fail closed under the k_max=16 identity (role image
differs while vocab bytes are unchanged) — proven with the shared ASan/UBSan
C++ harness (evals/od-repr/arm_identity_cpu_test.cpp) driven with the real
old-vs-new identity triples.

Aggregate-only: the emitted record contains counts, booleans, and SHA-256 hex
only — no token strings, rows, or item IDs (validator-enforced).

Usage:
  python3 evals/od-repr/kmax16_role_pins.py --vocab /path/to/vocab.json \
      --out /path/to/record.json
The vocab file must SHA-match TRAIN_VOCAB_SHA256 (the pinned V=16384
external-train word vocab). Surviving local copies (2026-12-22 prune removed
wt/od-data-3-d1): wt/od-data-3-d2/data/vocab.json, wt/od-perf/data/vocab.json.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

# ---------------------------------------------------------------------------
# Pins
# ---------------------------------------------------------------------------
K_MAX16 = 16
TRAIN_VOCAB_SHA256 = "7622e1e37e30d1866d3b4536a9e6c6d796791856522789dac5a9407e5799bdac"
TRAIN_VOCAB_SIZE = 16384
TRAIN_ROLE_IMAGE_SHA256_KMAX8 = "05480afe1612f4204386d5dae0e01135c4e5668c51a2c078413bc782725ec10a"
BASELINE_NUM_PARAMS_KMAX8 = 3017856  # pinned probe baseline (V=16384 d=128 L=4 ff=512 k_max=8)

# Model shape for the num_params replica (promoted baseline shape).
D_MODEL = 128
N_LAYERS = 4
D_FF = 512
SSM_R = 32

# Expected k_max=16 pins (derived 2026-12-22 from the SHA-verified pinned vocab
# against rig/main 70b7eb6 format.py + tasks/phase1/gen.py; asserted fail-closed
# on every derivation — a mismatch means the world changed and must be
# deliberately re-pinned, never silently accepted).
PINNED_V_KMAX16 = 16384
PINNED_VOCAB_SHA256_KMAX16 = TRAIN_VOCAB_SHA256  # unchanged: tokens "1".."16" all present
PINNED_APPENDED_COUNT_KMAX16 = 0
PINNED_ROLE_IMAGE_SHA256_KMAX16 = "8235788f0c88d3c297b33b72bf68fac560e5166a03499457da04abe4dc76a21a"
PINNED_CHECKPOINT_IDENTITY_KMAX8 = "50008313ed6640bd7ccd3d195cd81014d2a9f38b24856f2071bb16100303f874"
PINNED_CHECKPOINT_IDENTITY_KMAX16 = "56ba5da6748f2c802d03336c1ef90fbbd702fb360c920766f0742cc32b97a033"
PINNED_NUM_PARAMS_KMAX16 = 3018880  # = baseline + d_model*(16-8) head block (vocab unchanged)
PINNED_NUMERIC_VALUE_IDS_COUNT = 546
PINNED_OPTION_NUMBER_TOKEN_COUNT_KMAX16 = 16

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_HEX_GIT = re.compile(r"^[0-9a-f]{40}$")

RECORD_SCHEMA_KEYS = {
    "probe", "arm", "stage", "k_max", "vocab_file_sha256", "vocab_sha256_kmax16",
    "v_kmax16", "appended_count_kmax16", "appended_tokens_sha256",
    "option_number_tokens_missing_count", "role_image_sha256_kmax8",
    "role_image_pin_match_kmax8", "role_image_sha256_kmax16", "role_image_differs",
    "checkpoint_identity_kmax8", "checkpoint_identity_kmax16", "identity_differs",
    "num_params_kmax8", "num_params_pin_match_kmax8", "num_params_kmax16",
    "option_number_token_count_kmax16", "numeric_value_ids_count",
    "pins_match_all", "identity_cpp_check", "fail_closed", "old_v_rejected",
    "aggregate_only", "code_commit", "code_dirty",
    "raw_rows_ids_or_token_strings_in_report",
}
RECORD_LABELS = {"kmax16", "pins", "pod-oov", "PASS", "FAIL", "UNAVAILABLE",
                 "fail_closed", "old_v_rejected", "identity"}


def make_validator():
    """Fail-closed aggregate-only validator (schema/label/hex allowlists)."""
    def validate(obj, path: str = "$"):
        if isinstance(obj, dict):
            for key, value in obj.items():
                if (not isinstance(key, str) or len(key) > 64
                        or key not in RECORD_SCHEMA_KEYS):
                    raise ValueError(f"non-schema key at {path}: {key!r}")
                validate(value, f"{path}.{key}")
        elif isinstance(obj, list):
            for i, value in enumerate(obj):
                validate(value, f"{path}[{i}]")
        elif isinstance(obj, str):
            if (obj not in RECORD_LABELS and not _HEX64.match(obj)
                    and not _HEX_GIT.match(obj)):
                raise ValueError(f"non-aggregate string value at {path}")
        elif obj is None or isinstance(obj, (bool, int, float)):
            return
        else:
            raise ValueError(f"non-aggregate type at {path}: {type(obj).__name__}")
    return validate


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_format():
    return load_module("kmax16_pins_format", REPO / "evals" / "od-adapter" / "format.py")


def load_gen():
    return load_module("kmax16_pins_gen", REPO / "tasks" / "phase1" / "gen.py")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_vocab_sha256(vocab: dict) -> str:
    """Producer-canonical vocab bytes: json.dumps(vocab, ensure_ascii=False)."""
    return hashlib.sha256(
        json.dumps(vocab, ensure_ascii=False).encode("utf-8")).hexdigest()


def checkpoint_identity_sha256(role_image_sha256: str, vocab_sha256: str) -> str:
    """Python replica of option_roles_detail::checkpoint_identity_sha256 (C++)."""
    if not _HEX64.match(role_image_sha256) or not _HEX64.match(vocab_sha256):
        raise ValueError("identity inputs must be 64-lowercase-hex")
    return hashlib.sha256(
        ("m5-checkpoint-identity-v1\n" + role_image_sha256 + "\n" + vocab_sha256
         ).encode("utf-8")).hexdigest()


def compute_num_params(vocab_size: int, k_max: int) -> int:
    """Replica of src/param_init.h compute_layout (Gem4 scan layers) at the
    promoted baseline shape; asserts the pinned k_max=8 baseline."""
    d, ff, V, L = D_MODEL, D_FF, vocab_size, N_LAYERS

    def full_attention(layer: int) -> bool:
        return layer % 3 == 2

    tok_emb = V * d
    layers = 0
    for l in range(L):
        layers += d                       # ln1
        if full_attention(l):
            layers += 3 * d * d           # q, k, v
        layers += d * d                   # out
        layers += d                       # ln2
        layers += 2 * d * ff              # gate, up
        layers += ff * d                  # down
    ln_final = d
    head = d * k_max
    mu_tau = 2 * d
    ssm = d * SSM_R + 3 * SSM_R * d
    for l in range(L):
        if not full_attention(l):
            ssm += 2 * d                  # A_l, D_l
    total = tok_emb + layers + ln_final + head + mu_tau + ssm
    if k_max == 8 and V == TRAIN_VOCAB_SIZE and total != BASELINE_NUM_PARAMS_KMAX8:
        raise ValueError(f"num_params replica mismatch at pinned baseline: "
                         f"{total} != {BASELINE_NUM_PARAMS_KMAX8}")
    return total


def derive_pins(vocab: dict, fmt, gen) -> dict:
    """Derive every k_max=16 pin from a loaded vocab (fail-closed inside)."""
    if len(vocab) != TRAIN_VOCAB_SIZE:
        raise ValueError(f"vocab size {len(vocab)} != pinned {TRAIN_VOCAB_SIZE}")
    option_number_tokens = [str(k) for k in range(1, K_MAX16 + 1)]
    missing = [t for t in option_number_tokens if t not in vocab]
    vocab16 = fmt.complete_option_roles_vocab(vocab, K_MAX16)
    appended = [t for t in vocab16 if t not in vocab]
    for tok, vid in vocab.items():          # append-only prefix identity
        if vocab16.get(tok) != vid:
            raise ValueError(f"prefix identity broken at token id {vid}")
    vocab_sha16 = canonical_vocab_sha256(vocab16)
    roles8 = gen.build_option_roles(vocab, 8)
    roles16 = gen.build_option_roles(vocab16, K_MAX16)
    fmt.validate_option_roles(roles16, vocab16, K_MAX16)
    if roles8["role_image_sha256"] != TRAIN_ROLE_IMAGE_SHA256_KMAX8:
        raise ValueError("k_max=8 role image does not match the pinned value")
    identity8 = checkpoint_identity_sha256(
        roles8["role_image_sha256"], canonical_vocab_sha256(vocab))
    identity16 = checkpoint_identity_sha256(roles16["role_image_sha256"], vocab_sha16)
    return {
        "v_kmax16": len(vocab16),
        "vocab_sha256_kmax16": vocab_sha16,
        "appended_count_kmax16": len(appended),
        "appended_tokens_sha256": hashlib.sha256(
            json.dumps(appended).encode("utf-8")).hexdigest(),
        "option_number_tokens_missing_count": len(missing),
        "role_image_sha256_kmax8": roles8["role_image_sha256"],
        "role_image_sha256_kmax16": roles16["role_image_sha256"],
        "role_image_differs": roles16["role_image_sha256"] != roles8["role_image_sha256"],
        "checkpoint_identity_kmax8": identity8,
        "checkpoint_identity_kmax16": identity16,
        "identity_differs": identity16 != identity8,
        "num_params_kmax8": compute_num_params(len(vocab), 8),
        "num_params_kmax16": compute_num_params(len(vocab16), K_MAX16),
        "option_number_token_count_kmax16": len(roles16["option_number_ids"]),
        "numeric_value_ids_count": len(roles16["numeric_value_ids"]),
    }


PIN_COMPARISONS = {
    "v_kmax16": PINNED_V_KMAX16,
    "vocab_sha256_kmax16": PINNED_VOCAB_SHA256_KMAX16,
    "appended_count_kmax16": PINNED_APPENDED_COUNT_KMAX16,
    "role_image_sha256_kmax8": TRAIN_ROLE_IMAGE_SHA256_KMAX8,
    "role_image_sha256_kmax16": PINNED_ROLE_IMAGE_SHA256_KMAX16,
    "checkpoint_identity_kmax8": PINNED_CHECKPOINT_IDENTITY_KMAX8,
    "checkpoint_identity_kmax16": PINNED_CHECKPOINT_IDENTITY_KMAX16,
    "num_params_kmax8": BASELINE_NUM_PARAMS_KMAX8,
    "num_params_kmax16": PINNED_NUM_PARAMS_KMAX16,
    "option_number_token_count_kmax16": PINNED_OPTION_NUMBER_TOKEN_COUNT_KMAX16,
    "numeric_value_ids_count": PINNED_NUMERIC_VALUE_IDS_COUNT,
}


def compare_pins(derived: dict) -> dict:
    """Fail-closed comparison of derived values against the pinned constants."""
    mismatches = {k: {"derived": derived.get(k), "pinned": v}
                  for k, v in PIN_COMPARISONS.items() if derived.get(k) != v}
    bools_ok = (derived.get("role_image_differs") is True
                and derived.get("identity_differs") is True
                and derived.get("option_number_tokens_missing_count") == 0)
    return {"mismatches": mismatches, "bools_ok": bools_ok,
            "pins_match_all": not mismatches and bools_ok}


def code_sha() -> str:
    out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO),
                         capture_output=True, text=True, timeout=10)
    if out.returncode != 0:
        raise RuntimeError("git rev-parse HEAD failed: " + out.stderr)
    return out.stdout.strip()


def code_dirty() -> bool:
    out = subprocess.run(["git", "status", "--porcelain"], cwd=str(REPO),
                         capture_output=True, text=True, timeout=10)
    return bool(out.stdout.strip())


def drive_identity_cpp(old_triple, new_triple) -> str:
    """Drive the shared ASan/UBSan C++ identity harness with real triples."""
    try:
        import test_arm_identity as ti
    except ImportError:
        return "UNAVAILABLE"
    try:
        harness = ti.IdentityHarness()
    except unittest.SkipTest:
        return "UNAVAILABLE"
    try:
        rc, out, err = harness.run_identity_check(old_triple, new_triple)
    finally:
        harness.cleanup()
    if rc != 0:
        raise ValueError("identity harness fail-closed check failed: " + out + err)
    return "PASS"


def cmd_pins(args) -> int:
    fmt = load_format()
    gen = load_gen()
    vocab_path = Path(args.vocab)
    file_sha = sha256_file(vocab_path)
    if file_sha != TRAIN_VOCAB_SHA256:
        raise ValueError(f"vocab sha mismatch: {file_sha} != pinned {TRAIN_VOCAB_SHA256}")
    vocab = fmt.load_vocab_json(vocab_path)
    derived = derive_pins(vocab, fmt, gen)
    comparison = compare_pins(derived)
    if not comparison["pins_match_all"]:
        raise ValueError("k_max16 pin mismatch (re-pin deliberately, never silently): "
                         + json.dumps(comparison["mismatches"], sort_keys=True))
    old_triple = (TRAIN_VOCAB_SIZE, derived["role_image_sha256_kmax8"],
                  TRAIN_VOCAB_SHA256)
    new_triple = (derived["v_kmax16"], derived["role_image_sha256_kmax16"],
                  derived["vocab_sha256_kmax16"])
    identity_cpp = drive_identity_cpp(old_triple, new_triple)
    record = {
        "probe": "pins",
        "arm": "kmax16",
        "stage": "pins",
        "k_max": K_MAX16,
        "vocab_file_sha256": file_sha,
        **derived,
        "role_image_pin_match_kmax8": True,
        "num_params_pin_match_kmax8": True,
        "pins_match_all": True,
        "identity_cpp_check": identity_cpp,
        "fail_closed": "old_v_rejected",
        "aggregate_only": True,
        "raw_rows_ids_or_token_strings_in_report": False,
        "code_commit": code_sha(),
        "code_dirty": code_dirty(),
    }
    make_validator()(record)
    text = json.dumps(record, indent=1, sort_keys=True)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocab", required=True,
                        help="pinned V=16384 word vocab.json (SHA-verified)")
    parser.add_argument("--out", default=None, help="aggregate-only record path")
    args = parser.parse_args(argv)
    return cmd_pins(args)


if __name__ == "__main__":
    raise SystemExit(main())
