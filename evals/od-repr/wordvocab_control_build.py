#!/usr/bin/env python3
"""Word-vocab T control builder (pod-oov; lead requests 2026-12-22).

Bases the equal-step, same-data-order WORD-VOCAB control on rig/main b27706e
("Merge Arm2 subword representation probe"). Reuses the landed
evals/od-repr/arm2_build_binaries.py machinery fail-closed:

  - reproduce_pinned_plan: the SAME external train/val/test row mask, order,
    targets and outcomes as the arm-2 build (equal-data control).
  - build_split_arm2 with a WordVocabEncoder (pinned V=16384 word vocab
    7622e1e3…; one [UNK] per OOV token) in place of the subword tokenizer:
    identical binary layout (format.build_split-compatible), strict full
    coverage at T (default 1024 per lead 2026-12-22; T2304 retained only for
    the separate OD inference layout) — any over-T/K/role-guard row RAISES (no p1-truncate,
    no silent exclusion, no runtime truncation).
  - meta.json via fmt.build_metadata + explicit identity roots bound to the
    BASELINE pins (vocab 7622e1e3…, role image 05480afe…, checkpoint identity
    recomputed and cross-checked against the delivered k_max=8 pin
    50008313ed6640bd…), then fmt.validate_metadata fail-closed.
  - manifest.json (wordvocab-control-manifest-v1) + aggregate-only record.
    No raw rows, tokens, IDs, or prose in any tracked report.

The baseline vocab is loaded fail-closed from SHA-verified candidate paths:
rig/main b27706e's armcommon still points TRAIN_VOCAB_PATH at the pruned
wt/od-data-3-d1 worktree, so this script does not depend on that loader.

PARAMETERIZATION (2026-12-23, lead review B1 resubmission): every identity
root and label is configurable through the IdentityConfig object and matching
CLI flags — expected vocab SHA-256, expected vocab size, expected role-image
SHA-256, checkpoint identity pin, tokenizer label/rule, manifest schema,
probe/arm labels, vocab source (candidate paths, an in-memory dict entry
point for tests, or a deterministic in-memory rebuild from the pinned train
split), expected split input SHAs, and a pre-build byte estimate with a 2 GiB
disk-signoff stop. DEFAULTS EQUAL THE C0 ROOTS EXACTLY, so a no-flag invocation
is byte-identical to the original C0 control build and the existing test
suite passes unmodified. Checkpoint identity is VOCAB-DERIVED
(m5-checkpoint-identity-v1 = sha256 over role-image + vocab roots), so a
config whose checkpoint pin is inconsistent with its role/vocab roots is
rejected fail-closed at config validation; non-C0 roots therefore require the
derived checkpoint identity, never the C0 pin.

Fail-closed contract (all modes): wrong vocab SHA/size, role image,
checkpoint identity, tokenizer/manifest labels, input (split item) identity,
or manifest identity is REJECTED (raise) before anything is published.
verify_dir(data_dir, fmt, gen) without a config preserves the legacy C0
behavior exactly (roots from module globals); passing an explicit
IdentityConfig enables the full parameterized verification including label
and manifest identity binding, the configured vocab-size binding (V1), and
— when expected_max_seq_len / --t is set — the manifest/meta T binding (F1).
The CLI always builds an explicit config. Evidence records may ONLY be
written via an ABSOLUTE --out inside the shared logs directory
/home/carlid/dev/m5-rig/logs; relative or worktree-local --out is rejected
fail-closed before any write (F2).

Subcommands:
  build  — build the control data dir + aggregate-only record.
  verify — re-verify a built control dir fail-closed (manifest SHAs, meta
           identity roots, vocab bytes, role image recompute, metadata contract,
           and — with identity flags — label + manifest identity binding).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import armcommon as ac  # noqa: E402
import arm2_build_binaries as abb  # noqa: E402  (landed on b27706e)

CONTROL_T = 1024  # lead 2026-12-22 ~23:10Z: T2304 probes CUDA-OOM (even b1);
                  # external max 663 (arm2) / 618 (word vocab) fits T1024 strict.
                  # T2304 is kept only for the separate OD inference layout.
BASELINE_VOCAB_SHA256 = ac.TRAIN_VOCAB_SHA256
BASELINE_ROLE_IMAGE_SHA256 = ac.TRAIN_ROLE_IMAGE_SHA256
BASELINE_K8_CHECKPOINT_IDENTITY_PIN = (
    "50008313ed6640bd7ccd3d195cd81014d2a9f38b24856f2071bb16100303f874")
BASELINE_VOCAB_CANDIDATE_PATHS = [
    ac.TRAIN_VOCAB_PATH,
    Path("/home/carlid/dev/m5-rig/wt/od-data-3-d2/data/vocab.json"),
    Path("/home/carlid/dev/m5-rig/wt/od-perf/data/vocab.json"),
]
CONTROL_TOKENIZER = "word-level-baseline-v1"
CONTROL_TOKENIZER_RULE = "word_level_baseline"
CONTROL_MANIFEST_SCHEMA = "wordvocab-control-manifest-v1"
CONTROL_PROBE_LABEL = "wordvocab_control"
CONTROL_ARM_LABEL = "control"
CONTROL_CONTROL_OF_LABEL = "arm2"
# Pre-build disk-signoff stop: estimated output above this many bytes requires
# explicit --disk-signoff (lead rule: stop for disk sign-off above 2 GB).
DISK_SIGNOFF_MAX_BYTES_DEFAULT = 2 * 1024 * 1024 * 1024  # 2 GiB
# Conservative constant covering meta.json + manifest.json in the pre-build
# byte estimate (C0 actual: ~11 KB combined; P1 expected well under 1 MiB).
META_MANIFEST_OVERHEAD_ALLOWANCE = 1024 * 1024
# Shared evidence directory (lead review F2): aggregate-only build records may
# ONLY be written via an ABSOLUTE path inside this directory. Relative --out
# values or paths outside it are rejected fail-closed so a build can never
# silently drop an unignored worktree-local record (which would also flip
# later code_dirty=true).
SHARED_EVIDENCE_LOGS_DIR = Path("/home/carlid/dev/m5-rig/logs")

CONTROL_SCHEMA_KEYS = {
    "probe", "arm", "stage", "control_of", "tokenizer_rule", "base_commit",
    "t", "k_max", "baseline_vocab_sha256", "baseline_role_image_sha256",
    "checkpoint_identity_sha256", "baseline_k8_identity_pin_match",
    "items_sha256", "cross_checks", "pinned_plan", "verify_dir", "splits", "train", "val",
    "test", "num_examples", "max_observed_len", "min_observed_len",
    "k_values", "totals", "rows_total", "max_observed_len_total",
    "infeasible_rows", "manifest_sha256", "file_count", "total_bytes",
    "od_eval_only", "external_train_only", "deterministic", "strict_T",
    "full_coverage", "no_p1_truncate", "aggregate_only", "code_commit",
    "code_dirty", "raw_rows_ids_or_token_strings_in_report",
}
CONTROL_LABELS = {
    "wordvocab_control", "control", "build", "verify", "word_level_baseline",
    "word-level-baseline-v1", "arm2", "baseline", "PASS", "FAIL", "strict_T",
    "full_coverage", "no_p1_truncate", "external_train_only", "od_eval_only",
    "deterministic", "m5-checkpoint-identity-v1",
}

_HEX64 = frozenset("0123456789abcdef")


def _is_hex64(value) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(c in _HEX64 for c in value))


@dataclass(frozen=True)
class IdentityConfig:
    """All identity roots, labels, and the vocab source for one build/verify.

    Construct via default_identity_config() (C0 roots, read from module
    globals at call time) plus dataclasses.replace, or explicitly. Call
    .validate() fail-closed before use; builders/verifiers call it themselves.
    """

    vocab_sha256: str                 # expected vocab SHA-256 (canonical bytes)
    vocab_size: int                   # expected vocab entry count
    role_image_sha256: str            # expected role-image SHA-256
    checkpoint_identity_sha256: str | None = None  # expected pin; None derives
    expected_max_seq_len: int | None = None  # expected T binding; None = unbound
    tokenizer_label: str = CONTROL_TOKENIZER
    tokenizer_rule: str = CONTROL_TOKENIZER_RULE
    manifest_schema: str = CONTROL_MANIFEST_SCHEMA
    probe_label: str = CONTROL_PROBE_LABEL
    arm_label: str = CONTROL_ARM_LABEL
    control_of_label: str = CONTROL_CONTROL_OF_LABEL
    vocab_mode: str = "paths"         # "paths" | "dict" | "rebuild"
    vocab_candidate_paths: tuple = ()
    vocab_dict: dict | None = None    # in-memory entry point (mode "dict")
    vocab_target: int | None = None   # rebuild-mode cap; None -> ac.TRAIN_VOCAB_SIZE
    expected_items_sha256: dict | None = None  # {"train","val","test"} pins

    def effective_checkpoint_identity(self) -> str:
        """Checkpoint identity is vocab-derived (m5-checkpoint-identity-v1)."""
        if self.checkpoint_identity_sha256 is not None:
            return self.checkpoint_identity_sha256
        return abb.checkpoint_identity_sha256(
            self.role_image_sha256, self.vocab_sha256)

    def effective_vocab_target(self) -> int:
        return ac.TRAIN_VOCAB_SIZE if self.vocab_target is None else self.vocab_target

    def validate(self) -> None:
        """Fail-closed config consistency; raises ValueError on any violation."""
        for name in ("vocab_sha256", "role_image_sha256"):
            if not _is_hex64(getattr(self, name)):
                raise ValueError(f"config {name} must be 64 lowercase hex")
        if self.checkpoint_identity_sha256 is not None:
            if not _is_hex64(self.checkpoint_identity_sha256):
                raise ValueError(
                    "config checkpoint_identity_sha256 must be 64 lowercase hex")
            derived = abb.checkpoint_identity_sha256(
                self.role_image_sha256, self.vocab_sha256)
            if self.checkpoint_identity_sha256 != derived:
                raise ValueError(
                    "config checkpoint_identity_sha256 is inconsistent with the "
                    "role-image/vocab roots (checkpoint identity is vocab-derived: "
                    "m5-checkpoint-identity-v1)")
        if (isinstance(self.vocab_size, bool)
                or not isinstance(self.vocab_size, int) or self.vocab_size <= 0):
            raise ValueError("config vocab_size must be a positive int")
        if self.expected_max_seq_len is not None:
            if (isinstance(self.expected_max_seq_len, bool)
                    or not isinstance(self.expected_max_seq_len, int)
                    or self.expected_max_seq_len <= 0):
                raise ValueError(
                    "config expected_max_seq_len must be a positive int")
        for name in ("tokenizer_label", "tokenizer_rule", "manifest_schema",
                     "probe_label", "arm_label", "control_of_label"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"config {name} must be a non-empty string")
        if self.vocab_mode not in ("paths", "dict", "rebuild"):
            raise ValueError(f"config vocab_mode invalid: {self.vocab_mode!r}")
        if self.vocab_mode == "dict" and not isinstance(self.vocab_dict, dict):
            raise ValueError("config vocab_mode=dict requires vocab_dict")
        if self.vocab_mode == "paths" and not self.vocab_candidate_paths:
            raise ValueError("config vocab_mode=paths requires candidate paths")
        if self.vocab_mode == "rebuild":
            target = self.effective_vocab_target()
            if (isinstance(target, bool) or not isinstance(target, int)
                    or target <= 0):
                raise ValueError("config rebuild vocab_target must be a positive int")
        if self.expected_items_sha256 is not None:
            if (not isinstance(self.expected_items_sha256, dict)
                    or set(self.expected_items_sha256) != set(abb.SPLITS)):
                raise ValueError(
                    "config expected_items_sha256 must key exactly train/val/test")
            for split, value in self.expected_items_sha256.items():
                if not _is_hex64(value):
                    raise ValueError(
                        f"config expected_items_sha256[{split}] must be 64 lowercase hex")


def default_identity_config() -> IdentityConfig:
    """C0 control roots, read from module globals AT CALL TIME so existing
    patch-based tests keep working. Defaults equal the original pins exactly."""
    return IdentityConfig(
        vocab_sha256=BASELINE_VOCAB_SHA256,
        vocab_size=ac.TRAIN_VOCAB_SIZE,
        role_image_sha256=BASELINE_ROLE_IMAGE_SHA256,
        checkpoint_identity_sha256=None,  # derives to the C0 k8 pin 50008313…
        tokenizer_label=CONTROL_TOKENIZER,
        tokenizer_rule=CONTROL_TOKENIZER_RULE,
        manifest_schema=CONTROL_MANIFEST_SCHEMA,
        probe_label=CONTROL_PROBE_LABEL,
        arm_label=CONTROL_ARM_LABEL,
        control_of_label=CONTROL_CONTROL_OF_LABEL,
        vocab_mode="paths",
        vocab_candidate_paths=tuple(BASELINE_VOCAB_CANDIDATE_PATHS),
        vocab_dict=None,
        vocab_target=None,
        expected_items_sha256=None,
    )


def _resolve_config(config) -> IdentityConfig:
    return config if config is not None else default_identity_config()


class WordVocabEncoder:
    """Word-vocab encoder exposing the SubwordTokenizer interface used by the
    landed build machinery (encode_token -> list[int] | None, .unk_id).
    OOV tokens map to None so the machinery emits exactly one [UNK] each."""

    def __init__(self, vocab: dict):
        self.vocab = vocab
        self.unk_id = vocab["[UNK]"]

    def encode_token(self, token: str):
        vid = self.vocab.get(token)
        return [vid] if vid is not None else None


def verify_vocab_identity(vocab: dict, roles: dict, config: IdentityConfig) -> dict:
    """Fail-closed verification of an in-memory vocab + role image against ALL
    configured identity roots (vocab SHA-256, size, role image, checkpoint
    identity). Returns the computed identity; raises ValueError on any mismatch.
    """
    config.validate()
    errors = []
    vocab_sha = ac.vocab_sha256_of(vocab)
    role_sha = roles.get("role_image_sha256") if isinstance(roles, dict) else None
    if len(vocab) != config.vocab_size:
        errors.append(f"vocab size {len(vocab)} != configured {config.vocab_size}")
    if vocab_sha != config.vocab_sha256:
        errors.append("vocab sha256 != configured pin")
    if role_sha != config.role_image_sha256:
        errors.append("role image sha256 != configured pin")
    ckpt = None
    if _is_hex64(role_sha):
        ckpt = abb.checkpoint_identity_sha256(role_sha, vocab_sha)
        if ckpt != config.effective_checkpoint_identity():
            errors.append("checkpoint identity != configured pin")
    if errors:
        raise ValueError("vocab identity verification failed: " + "; ".join(errors))
    return {"vocab_sha256": vocab_sha, "vocab_size": len(vocab),
            "role_image_sha256": role_sha, "checkpoint_identity_sha256": ckpt}


def load_vocab(fmt, gen, config: IdentityConfig, train_items=None,
               producer=None) -> dict:
    """Fail-closed vocab source resolution per config.vocab_mode.

      paths   — SHA-verified candidate files (the C0 default behavior).
      dict    — in-memory dict entry point (config.vocab_dict; used by tests).
      rebuild — deterministic in-memory rebuild from the pinned train split via
                producer.build_train_vocab(train_items, target, K_MAX); needs
                train_items + producer (cmd_build supplies both).

    Every mode verifies the configured identity roots before returning.
    """
    config.validate()
    if config.vocab_mode == "dict":
        vocab = config.vocab_dict
        roles = gen.build_option_roles(vocab, ac.K_MAX)
        verify_vocab_identity(vocab, roles, config)
        return vocab
    if config.vocab_mode == "rebuild":
        if train_items is None or producer is None:
            raise ValueError("rebuild vocab mode requires train_items and producer")
        vocab, roles, _base = producer.build_train_vocab(
            train_items, config.effective_vocab_target(), ac.K_MAX)
        verify_vocab_identity(vocab, roles, config)
        return vocab
    errors = []
    for path in config.vocab_candidate_paths:
        path = Path(path)
        if not path.exists():
            errors.append(f"{path}: missing")
            continue
        try:
            ac.verified_bytes(path, config.vocab_sha256, "vocab")
        except ValueError as exc:
            errors.append(str(exc))
            continue
        vocab = fmt.load_vocab_json(path)
        if len(vocab) != config.vocab_size:
            errors.append(f"{path}: size {len(vocab)} != {config.vocab_size}")
            continue
        if ac.vocab_sha256_of(vocab) != config.vocab_sha256:
            errors.append(f"{path}: not in canonical producer form")
            continue
        return vocab
    raise ValueError(
        "no baseline vocab candidate verified: " + "; ".join(errors))


def load_baseline_vocab(fmt) -> dict:
    """Legacy C0 entry point: module-global roots (patch-compatible).

    Equivalent to load_vocab(fmt, gen, default_identity_config())."""
    return load_vocab(fmt, ac.load_gen(), default_identity_config())


def write_manifest(out_dir: Path, items_sha, max_seq_len: int,
                   config: IdentityConfig | None = None) -> dict:
    config = _resolve_config(config)
    out_dir = Path(out_dir)
    files = {}
    for path in sorted(out_dir.iterdir()):
        if path.is_file() and path.name != "manifest.json":
            data = path.read_bytes()
            files[path.name] = {"sha256": hashlib.sha256(data).hexdigest(),
                                "bytes": len(data)}
    manifest = {
        "schema": config.manifest_schema,
        "arm": config.arm_label,
        "control_of": config.control_of_label,
        "tokenizer": config.tokenizer_label,
        "vocab_sha256": config.vocab_sha256,
        "role_image_sha256": config.role_image_sha256,
        "checkpoint_identity_sha256": config.effective_checkpoint_identity(),
        "max_seq_len": max_seq_len,
        "k_max": ac.K_MAX,
        "items_sha256": items_sha,
        "files": files,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def verify_manifest_identity(manifest: dict, config: IdentityConfig,
                             meta: dict | None = None) -> None:
    """Fail-closed binding of manifest (and optionally meta) identity roots,
    labels, and input pins to the configured identity. Raises ValueError on
    any mismatch — wrong vocab/role/checkpoint roots, wrong tokenizer or
    manifest labels, or wrong input (split item) identity are all rejected."""
    config.validate()
    errors = []
    expected = {
        "schema": config.manifest_schema,
        "arm": config.arm_label,
        "control_of": config.control_of_label,
        "tokenizer": config.tokenizer_label,
        "vocab_sha256": config.vocab_sha256,
        "role_image_sha256": config.role_image_sha256,
        "checkpoint_identity_sha256": config.effective_checkpoint_identity(),
        "k_max": ac.K_MAX,
    }
    for key, want in expected.items():
        if manifest.get(key) != want:
            errors.append(f"manifest {key} != configured identity")
    if config.expected_items_sha256 is not None \
            and manifest.get("items_sha256") != config.expected_items_sha256:
        errors.append("manifest items_sha256 != configured input identity pins")
    if config.expected_max_seq_len is not None:
        # F1 (lead review): bind T/max_seq_len fail-closed.
        if manifest.get("max_seq_len") != config.expected_max_seq_len:
            errors.append("manifest max_seq_len != configured T")
        if meta is not None \
                and meta.get("max_seq_len") != config.expected_max_seq_len:
            errors.append("meta max_seq_len != configured T")
    if meta is not None:
        tok = meta.get("tokenizer")
        if not isinstance(tok, dict):
            errors.append("meta missing tokenizer block")
        else:
            if tok.get("name") != config.tokenizer_label:
                errors.append("meta tokenizer name != configured label")
            if tok.get("rule") != config.tokenizer_rule:
                errors.append("meta tokenizer rule != configured rule")
            # F7 (lead review): bind the tokenizer sub-block's root copies.
            if tok.get("vocab_sha256") != config.vocab_sha256:
                errors.append(
                    "meta tokenizer vocab_sha256 != configured identity")
            if tok.get("role_image_sha256") != config.role_image_sha256:
                errors.append(
                    "meta tokenizer role_image_sha256 != configured identity")
        for key in ("vocab_sha256", "role_image_sha256",
                    "checkpoint_identity_sha256"):
            if meta.get(key) != manifest.get(key):
                errors.append(f"meta/manifest {key} root mismatch")
    if errors:
        raise ValueError("manifest identity binding failed: " + "; ".join(errors))


def build_control_meta(fmt, gen, vocab, roles, split_metas, max_seq_len,
                       config: IdentityConfig | None = None) -> dict:
    """meta.json via fmt.build_metadata + explicit identity roots.

    With an explicit config, the actual vocab/role roots are verified
    fail-closed against the configured roots before the meta is returned.
    Without a config (legacy C0 call path), roots are read from module globals
    and no extra enforcement is applied — byte-identical to the original."""
    explicit = config is not None
    config = _resolve_config(config)
    nonempty = [m for m in split_metas.values() if m["num_examples"]]
    agg_meta = {
        "split": "all",
        "num_examples": sum(m["num_examples"] for m in split_metas.values()),
        "max_seq_len": max_seq_len,
        "max_observed_len": max(m["max_observed_len"] for m in nonempty),
        "min_observed_len": min(m["min_observed_len"] for m in nonempty),
        "k_values": sorted({k for m in split_metas.values()
                            for k in m["k_values"]}),
    }
    meta = fmt.build_metadata(agg_meta, vocab, k_max=ac.K_MAX, roles=roles)
    for s in abb.SPLITS:
        meta[f"num_{s}"] = split_metas.get(s, {}).get("num_examples", 0)
    vocab_sha = ac.vocab_sha256_of(vocab)
    role_sha = roles["role_image_sha256"]
    meta["vocab_sha256"] = vocab_sha
    meta["role_image_sha256"] = role_sha
    meta["checkpoint_identity_sha256"] = abb.checkpoint_identity_sha256(
        role_sha, vocab_sha)
    meta["tokenizer"] = {
        "name": config.tokenizer_label,
        "rule": config.tokenizer_rule,
        "external_train_only": True,
        "deterministic": True,
        "vocab_sha256": vocab_sha,
        "role_image_sha256": role_sha,
    }
    fmt.validate_metadata(meta, vocab, ac.K_MAX)  # fail-closed contract
    if explicit:
        verify_vocab_identity(vocab, roles, config)  # fail-closed roots
    return meta


def verify_dir(data_dir, fmt, gen, config: IdentityConfig | None = None) -> dict:
    """Fail-closed re-verification of a built word-vocab control dir.

    config=None preserves the legacy C0 behavior exactly (roots from module
    globals; no label/manifest binding checks). An explicit IdentityConfig
    enables the full parameterized verification: configured roots plus
    tokenizer/manifest label binding and manifest identity binding.
    """
    explicit = config is not None
    config = _resolve_config(config)
    config.validate()
    data_dir = Path(data_dir)
    errors = []
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    for name, entry in manifest["files"].items():
        path = data_dir / name
        if not path.exists():
            errors.append(f"missing {name}")
            continue
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"] \
                or len(data) != entry["bytes"]:
            errors.append(f"sha/size mismatch {name}")
    vocab = fmt.load_vocab_json(data_dir / "vocab.json")
    if ac.vocab_sha256_of(vocab) != config.vocab_sha256:
        errors.append("vocab.json sha != pin")
    if explicit and len(vocab) != config.vocab_size:
        # V1 (lead review): bind the configured vocab size in verify. Strict
        # (explicit-config) path only: the legacy no-config path must stay
        # byte-identical for existing patch-based C0 callers, whose synthetic
        # directories predate size pinning (they patch the SHA roots only).
        errors.append("vocab.json size != configured pin")
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    if meta.get("vocab_sha256") != config.vocab_sha256:
        errors.append("meta vocab_sha256 root != pin")
    if meta.get("role_image_sha256") != config.role_image_sha256:
        errors.append("meta role_image_sha256 root != pin")
    expect_ckpt = abb.checkpoint_identity_sha256(
        config.role_image_sha256, config.vocab_sha256)
    if meta.get("checkpoint_identity_sha256") != expect_ckpt:
        errors.append("meta checkpoint_identity_sha256 root != recomputed")
    fmt.validate_metadata(meta, vocab, ac.K_MAX)  # raises on contract violation
    roles = gen.build_option_roles(vocab, ac.K_MAX)
    if roles["role_image_sha256"] != config.role_image_sha256:
        errors.append("role image recompute != pin")
    if explicit:
        try:
            verify_manifest_identity(manifest, config, meta)
        except ValueError as exc:
            errors.append(str(exc))
    if errors:
        raise ValueError("control verify failed: " + "; ".join(errors))
    return {"files_verified": len(manifest["files"]), "meta_contract": "PASS",
            "identity_roots": "PASS", "role_image_recompute": "PASS"}


def estimate_total_bytes(split_items, max_seq_len: int, vocab: dict,
                         k_max: int | None = None) -> int:
    """Pre-build estimate of total output bytes (disk-signoff stop rule).

    Binary layout per row (abb.build_split_arm2 with targets+outcomes):
    uint16 LE tokens [T] + int32 len + int32 k + int32 outcome + float32
    target [k_max] = 2*T + 12 + 4*k_max bytes. vocab.json contributes its exact
    canonical byte length; meta.json + manifest.json are covered by a
    conservative constant allowance (C0 actual ~11 KB combined).
    """
    k_max = ac.K_MAX if k_max is None else k_max
    per_row = 2 * max_seq_len + 12 + 4 * k_max
    binaries = sum(len(items) * per_row for items in split_items.values())
    return (binaries + len(ac.canonical_vocab_bytes(vocab))
            + META_MANIFEST_OVERHEAD_ALLOWANCE)


def resolve_record_out_path(out_arg) -> Path | None:
    """Fail-closed evidence-output path check (lead review F2).

    Returns the absolute record path, or None when no record is requested.
    Rejects relative --out values and any path outside the shared evidence
    logs directory, so a build can never silently write an unignored
    worktree-local record. Called before anything is written."""
    if out_arg is None:
        return None
    path = Path(out_arg)
    if not path.is_absolute():
        raise ValueError(
            f"--out must be an ABSOLUTE path inside the shared evidence logs "
            f"directory {SHARED_EVIDENCE_LOGS_DIR}, got relative: {out_arg}")
    resolved = path.resolve()
    shared = SHARED_EVIDENCE_LOGS_DIR.resolve()
    if resolved == shared or shared not in resolved.parents:
        raise ValueError(
            f"--out must be inside the shared evidence logs directory "
            f"{SHARED_EVIDENCE_LOGS_DIR}, got: {out_arg}")
    return resolved


def config_from_args(args) -> IdentityConfig:
    """Build an IdentityConfig from parsed CLI args (defaults = C0 roots)."""
    paths = (tuple(Path(p) for p in args.vocab_path) if args.vocab_path
             else tuple(BASELINE_VOCAB_CANDIDATE_PATHS))
    given = {"train": args.items_sha256_train, "val": args.items_sha256_val,
             "test": args.items_sha256_test}
    items = None
    if any(v is not None for v in given.values()):
        if not all(v is not None for v in given.values()):
            raise ValueError(
                "--items-sha256-train/--items-sha256-val/--items-sha256-test "
                "must be given together")
        items = dict(given)
    t_arg = getattr(args, "t", None)
    return IdentityConfig(
        vocab_sha256=args.vocab_sha256,
        vocab_size=args.vocab_size,
        role_image_sha256=args.role_image_sha256,
        checkpoint_identity_sha256=args.checkpoint_identity_sha256,
        expected_max_seq_len=t_arg if t_arg is not None else None,
        tokenizer_label=args.tokenizer_label,
        tokenizer_rule=args.tokenizer_rule,
        manifest_schema=args.manifest_schema,
        probe_label=args.probe_label,
        arm_label=args.arm_label,
        control_of_label=args.control_of_label,
        vocab_mode=args.vocab_mode,
        vocab_candidate_paths=paths,
        vocab_dict=None,  # in-memory dict entry point is config-object only
        vocab_target=args.vocab_target,
        expected_items_sha256=items,
    )


def cmd_build(args) -> int:
    fmt = ac.load_format()
    gen = ac.load_gen()
    producer = ac.load_producer()
    db = ac.load_decisionbank()
    config = config_from_args(args)
    config.validate()
    out_path = resolve_record_out_path(args.out)  # F2: fail-closed, before writes
    validate = ac.make_validator(
        CONTROL_SCHEMA_KEYS,
        set(CONTROL_LABELS) | {config.probe_label, config.tokenizer_label,
                               config.tokenizer_rule, config.manifest_schema,
                               config.arm_label, config.control_of_label})

    out_dir = Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"out_dir must be new or empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    abb._require_git_ignored(out_dir)

    (plan, split_member_idx, split_items, split_targets, split_outcomes,
     checks, items_sha) = abb.reproduce_pinned_plan(
        fmt, producer, db, args.shard_dir)
    if not all(checks.values()):
        raise ValueError(f"pinned plan cross-checks failed: {checks}")
    if config.expected_items_sha256 is not None \
            and items_sha != config.expected_items_sha256:
        raise ValueError(
            "pinned plan items_sha != configured input identity pins")

    vocab = load_vocab(fmt, gen, config, train_items=split_items["train"],
                       producer=producer)
    roles = gen.build_option_roles(vocab, ac.K_MAX)
    verify_vocab_identity(vocab, roles, config)  # all roots fail-closed
    enc = WordVocabEncoder(vocab)

    estimate = estimate_total_bytes(split_items, args.t, vocab)
    if estimate > args.max_total_bytes and not args.disk_signoff:
        raise ValueError(
            f"estimated output {estimate} bytes exceeds the "
            f"{args.max_total_bytes} byte disk-signoff threshold; stop for "
            f"disk sign-off, then re-run with --disk-signoff "
            f"(out_dir {out_dir} left without payload files)")

    # F5 (lead review): split binary writes are NOT atomic (pre-existing C0
    # design). A failed build can leave a partial out_dir; any failed output
    # must be preserved for review — never silently deleted or reused.
    split_metas = {}
    for s in abb.SPLITS:
        meta, _report = abb.build_split_arm2(
            split_items[s], split_targets[s], split_outcomes[s], enc, fmt,
            args.t, s, out_dir, k_max=ac.K_MAX)
        split_metas[s] = meta

    vocab_bytes = ac.canonical_vocab_bytes(vocab)
    if hashlib.sha256(vocab_bytes).hexdigest() != config.vocab_sha256:
        raise ValueError("vocab canonical bytes != configured sha")
    (out_dir / "vocab.json").write_bytes(vocab_bytes)
    meta = build_control_meta(fmt, gen, vocab, roles, split_metas, args.t, config)
    (out_dir / "meta.json").write_bytes(
        json.dumps(meta, indent=2, ensure_ascii=False).encode("utf-8") + b"\n")
    manifest = write_manifest(out_dir, items_sha, args.t, config)

    verified = verify_dir(out_dir, fmt, gen, config)
    ckpt = meta["checkpoint_identity_sha256"]
    result = {
        "probe": config.probe_label,
        "arm": config.arm_label,
        "stage": "build",
        "control_of": config.control_of_label,
        "tokenizer_rule": config.tokenizer_rule,
        "base_commit": ac.code_sha(),
        "t": args.t,
        "k_max": ac.K_MAX,
        "od_eval_only": True,
        "external_train_only": True,
        "deterministic": True,
        "strict_T": True,
        "full_coverage": True,
        "no_p1_truncate": True,
        # F4 (lead review): these field NAMES are legacy C0 names and are not
        # renamed (C0 byte compatibility); their VALUES are the configured
        # identity roots — the C0 baseline roots for a default/C0 build, the
        # P1 roots for a P1 build.
        "baseline_vocab_sha256": config.vocab_sha256,
        "baseline_role_image_sha256": config.role_image_sha256,
        "checkpoint_identity_sha256": ckpt,
        "baseline_k8_identity_pin_match": bool(
            ckpt == BASELINE_K8_CHECKPOINT_IDENTITY_PIN),
        "items_sha256": items_sha,
        "cross_checks": {"pinned_plan": "PASS", "verify_dir": "PASS"},
        "splits": {s: {
            "num_examples": split_metas[s]["num_examples"],
            "max_observed_len": split_metas[s]["max_observed_len"],
            "min_observed_len": split_metas[s]["min_observed_len"],
            "k_values": split_metas[s]["k_values"],
        } for s in abb.SPLITS},
        "totals": {
            "rows_total": sum(m["num_examples"] for m in split_metas.values()),
            "max_observed_len_total": max(
                m["max_observed_len"] for m in split_metas.values()),
            "infeasible_rows": 0,
        },
        "manifest_sha256": hashlib.sha256(
            (out_dir / "manifest.json").read_bytes()).hexdigest(),
        "file_count": len(manifest["files"]),
        "total_bytes": sum(e["bytes"] for e in manifest["files"].values()),
    }
    result = ac.emit_record(result, validate, out_path)
    print(json.dumps({
        "arm": config.arm_label, "t": args.t, "rows_total": result["totals"]["rows_total"],
        "max_observed_len_total": result["totals"]["max_observed_len_total"],
        "infeasible_rows": 0,
        "checkpoint_identity_sha256": ckpt,
        "baseline_k8_identity_pin_match": result["baseline_k8_identity_pin_match"],
        "manifest_sha256": result["manifest_sha256"],
        "file_count": result["file_count"],
        "verify": verified,
        "code_commit": result["code_commit"], "code_dirty": result["code_dirty"],
    }, indent=1))
    return 0


def cmd_verify(args) -> int:
    fmt = ac.load_format()
    gen = ac.load_gen()
    config = config_from_args(args)
    config.validate()
    print(json.dumps(verify_dir(args.data_dir, fmt, gen, config), indent=1))
    return 0


def _add_identity_args(p) -> None:
    """Identity-root / label / vocab-source flags (defaults = C0 roots)."""
    p.add_argument("--vocab-sha256", default=BASELINE_VOCAB_SHA256,
                   help="expected vocab SHA-256 (canonical bytes)")
    p.add_argument("--vocab-size", type=int, default=ac.TRAIN_VOCAB_SIZE,
                   help="expected vocab entry count")
    p.add_argument("--role-image-sha256", default=BASELINE_ROLE_IMAGE_SHA256,
                   help="expected role-image SHA-256")
    p.add_argument("--checkpoint-identity-sha256", default=None,
                   help="expected checkpoint identity pin; default derives it "
                        "from the role-image + vocab roots "
                        "(m5-checkpoint-identity-v1, vocab-derived)")
    p.add_argument("--tokenizer-label", default=CONTROL_TOKENIZER)
    p.add_argument("--tokenizer-rule", default=CONTROL_TOKENIZER_RULE)
    p.add_argument("--manifest-schema", default=CONTROL_MANIFEST_SCHEMA)
    p.add_argument("--probe-label", default=CONTROL_PROBE_LABEL)
    p.add_argument("--arm-label", default=CONTROL_ARM_LABEL)
    p.add_argument("--control-of-label", default=CONTROL_CONTROL_OF_LABEL)
    p.add_argument("--vocab-mode", choices=("paths", "rebuild"), default="paths",
                   help="vocab source: SHA-verified candidate paths, or a "
                        "deterministic in-memory rebuild from the pinned train "
                        "split (the in-memory dict entry point is config-object "
                        "only, for tests)")
    p.add_argument("--vocab-path", action="append", default=None,
                   help="vocab candidate path (repeatable); default: the "
                        "pinned baseline candidate list")
    p.add_argument("--vocab-target", type=int, default=None,
                   help="rebuild-mode vocab cap (default: pinned train vocab size)")
    p.add_argument("--items-sha256-train", default=None,
                   help="expected train split item SHA-256 (input identity pin)")
    p.add_argument("--items-sha256-val", default=None,
                   help="expected val split item SHA-256 (input identity pin)")
    p.add_argument("--items-sha256-test", default=None,
                   help="expected test split item SHA-256 (input identity pin)")
    p.add_argument("--max-total-bytes", type=int,
                   default=DISK_SIGNOFF_MAX_BYTES_DEFAULT,
                   help="pre-build estimated-bytes disk-signoff stop threshold "
                        f"(default {DISK_SIGNOFF_MAX_BYTES_DEFAULT} = 2 GiB)")
    p.add_argument("--disk-signoff", action="store_true",
                   help="proceed even if the estimated output exceeds "
                        "--max-total-bytes (requires prior disk sign-off)")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("--shard-dir", default=str(ac.DECISIONBANK_SHARD_DIR))
    p.add_argument("--t", type=int, default=CONTROL_T)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--out", default=None,
                   help="aggregate-only record path; must be an ABSOLUTE path "
                        f"inside {SHARED_EVIDENCE_LOGS_DIR} (lead review F2)")
    _add_identity_args(p)
    p = sub.add_parser("verify")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--t", type=int, default=None,
                   help="expected T/max_seq_len, bound fail-closed against "
                        "manifest/meta max_seq_len (default: unbound)")
    _add_identity_args(p)
    args = parser.parse_args(argv)
    return cmd_build(args) if args.cmd == "build" else cmd_verify(args)


if __name__ == "__main__":
    raise SystemExit(main())
