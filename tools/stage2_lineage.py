#!/usr/bin/env python3
"""Stage-2 continued-training lineage pins and gates (seat pod-stage2-prep).

Executable form of docs/stage2-prep-lineage.md at HEAD
cef509c7dc0a0f60868e3e74164728e45a0b92b7. Host-only: no CUDA, no GPU, no
provider, no pool submit. Reads the verified Stage-1 artifacts read-only.

Lineage (lead ruling R3, 2026-12-27, src/lm_bridge.h header):
  verified Stage-1 LM checkpoint (lm_mode=1 context)
    -> production strip (src/lm_bridge.h strip_checkpoint, arch from the
       reviewed transfer manifest)
    -> decision-context checkpoint (lm_mode=0 context, same arm identity)
    -> fresh-process --init-from at optimizer step 0 (src/train.cpp
       load_init_from; params only: optimizer m/v zero at init, adam_step_=0,
       data RNG fresh Rng(seed+1) per process, LR schedule restarts at step 0).

Gates implemented here (all fail closed by raising LineageError):
  G1  strip-source file SHA256 must equal the pinned verified SHA256
      (allowlist); the quarantined SHA256 and every non-allowlisted SHA are
      rejected. Identity-decode alone is NOT sufficient: the quarantined
      checkpoint shares the verified nl1 header identity fingerprint.
  G2  source file mode must be 0600, regular file, at the pinned path.
  G3  the Stage-1 checkpoints directory must contain EXACTLY the two
      verified files (no failed-run / seed202 / seed303 artifacts).
  G4  a stripped init-from checkpoint is accepted only when a transfer
      manifest (nl1-transfer-manifest-v2 pattern) binds its exact SHA256 to
      a G1/G2-passed verified source.
  G5  --init-from enters the Stage-2 argv ONLY when explicitly requested
      (default-off); the verified Stage-1 argv carries no --init-from.

Identity formula replica (cross-check anchor for the C++ harness):
  identity = sha256("m5-checkpoint-identity-v1\n" + role_image_sha256
                    + "\n" + vocab_sha256)   (src/option_roles.h)
"""

from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path

HEAD = "cef509c7dc0a0f60868e3e74164728e45a0b92b7"

STAGE1_ROOT = Path("/home/carlid/dev/m5-rig/private/lead-nl1-stage1-r3-v1")
CHECKPOINT_DIR = STAGE1_ROOT / "checkpoints"

# Quarantined checkpoint (held job 69759c0b; lead HOLD-RULING
# private/lead-nl1-objective-audit-v1/HOLD-RULING.md). Same filename, same
# byte size, and SAME header identity fingerprint as the verified nl1
# checkpoint -- only the SHA256 pin distinguishes it. Never a Stage-2 source.
QUARANTINED_SHA256 = (
    "78122bcd617bb5588df35744966caa1e5b837082ae08a45f5b57a2ec1eda299a"
)
QUARANTINED_PATH = Path(
    "/home/carlid/dev/m5-rig/private/pod-nl1-s101-evidence/checkpoints/nl1-seed101.bin"
)

# Failed-run / held jobs whose artifacts are excluded from every Stage-2
# lineage (PREREGISTRATION.md never-retry list + the 1837b959 upload-timeout
# failure + held 33b7304e). Job 1837b959 produced NO checkpoint.
FAILED_RUN_JOBS = (
    "276d4ba2", "69759c0b", "f4d611e8", "1117763e",
    "f17087c1", "23aaa3f6", "993b26e8", "4e6109f1",
    "1837b959",  # seed202 Colab upload timeout; no checkpoint exists
)
HELD_JOBS = ("33b7304e",)

# Reviewed transfer-manifest architecture (nl1-transfer-manifest-v2 pattern;
# lead ruling R3: production strip takes arch from the reviewed manifest).
ARCH = {
    "d_model": 256, "n_heads": 8, "n_layers": 4, "d_ff": 1024,
    "k_max": 8, "max_seq_len": 4096, "vocab_size": 16543,
}
LM_NUM_PARAMS = 12113664                       # lm_mode=1 layout (pinned)
LM_HEAD_PARAMS = ARCH["d_model"] * ARCH["vocab_size"]   # 4,235,008
DEC_NUM_PARAMS = LM_NUM_PARAMS - LM_HEAD_PARAMS          # 7,878,656

_PACK_ROOT = Path(
    "/home/carlid/dev/m5-rig/private/pod-nl1-residual-evidence/build-r3/packs"
)

VERIFIED_STAGE1 = {
    "nl1": {
        "checkpoint": CHECKPOINT_DIR / "nl1-seed101.bin",
        "sha256": "c297afdef21d307e751db9febb0e5e11d45b2788c2ad81a3fbb23a384c9be8b3",
        "job": "12cbf791",
        "seed": 101,
        "steps": 9000,
        "pack": _PACK_ROOT / "nl1" / "build-a",
        "pack_shard": _PACK_ROOT / "nl1" / "build-a" / "train-shard-000",
        "report_sha256": "21baec3a97d1faf14811e611f216a2903287f1eb8979dbd8fbe9850e3c92901d",
        "meta_sha256": "97d39ba52efe6e4ed4067c33139452c27a5479773313f4493ebba46abf0c5303",
        "vocab_sha256": "86af9d57073a6885fa055c139b6776a1ea1c5dacdad1c2c0bf95c9d849288c7d",
        "role_image_sha256": "5562ba7b2bb82795e5a182aba848e6f54866c85ff0cf4f82ea017ba925b134f0",
        "identity_sha256": "e887e53446286450546f8c0dcad1548db7c9f91c6614a953e25cb55854368570",
        "stage_manifest_sha256": "126081f9aa37ace3bfbcf43ad4d234cc227d22b1a77ccf064be9047c3891f579",
        "val_nll": 4.82678,
        "val_ppl": 124.808461,
    },
    "incumbent": {
        "checkpoint": CHECKPOINT_DIR / "incumbent-seed101.bin",
        "sha256": "2f77f024c64aa62f60703b72389472fbb174d1195fc5e9dcdad43c91db96cf94",
        "job": "b0a89a3b",
        "seed": 101,
        "steps": 9000,
        "pack": _PACK_ROOT / "incumbent" / "build-a",
        "pack_shard": _PACK_ROOT / "incumbent" / "build-a" / "train-shard-000",
        "report_sha256": "9713cb798ef568f7b063cbd9f84ebbdccdc794233c6fda7847b5371895687faa",
        "meta_sha256": "5043fb1496b50ba297848e99b6b7171b62f646ec6d97b5fd37e4ef86a007fa44",
        "vocab_sha256": "0d1f53a3ec4c6899430648f6af6d3036c9d05a213df79b242d60e1a59908af00",
        "role_image_sha256": "113f0aa513e7c4211e468a4b9d44a303700bf5762c684881a7eed67063a0a2af",
        "identity_sha256": "93cb74ba2a939d10f9004694712a8357c8a6d40d55774b18691f7fe89b16ff84",
        "stage_manifest_sha256": "ec7fc1657548c9cf2d0cbb17381db11964d0971067a9473b18e4257807cce60a",
        "val_nll": 4.345196,
        "val_ppl": 77.107134,
    },
}

# Stage-1 verified argv shape (argv/nl1-seed101.extra, extra SHA256
# 4eb5c773...; argv/incumbent-seed101.extra, 9c9f2063...). Fresh random init:
# no --init-from (PREREGISTRATION.md: "Every run starts from fresh random
# initialization").
STAGE1_TRAIN_ARGS = (
    "--lm-mode 1 --lm-allow-zero-predicted 1 --init-batch 1 --eval-every 500"
)


class LineageError(ValueError):
    """A Stage-2 lineage gate failed (fail closed)."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def checkpoint_identity(role_image_sha256: str, vocab_sha256: str) -> str:
    """Python replica of option_roles_detail::checkpoint_identity_sha256."""
    return hashlib.sha256(
        ("m5-checkpoint-identity-v1\n" + role_image_sha256 + "\n" + vocab_sha256)
        .encode()
    ).hexdigest()


def verified_sha256s() -> frozenset:
    return frozenset(a["sha256"] for a in VERIFIED_STAGE1.values())


def _arm_of_checkpoint(path: Path) -> str:
    for arm, record in VERIFIED_STAGE1.items():
        if Path(path) == record["checkpoint"]:
            return arm
    raise LineageError(f"not a pinned verified checkpoint path: {path}")


def gate_source_file(path: Path) -> tuple[str, dict]:
    """G1+G2: a Stage-2 strip source must be the pinned verified file.

    Returns (arm, record) on success; raises LineageError otherwise. The
    allowlist is exact-SHA256 at the exact pinned path.
    """
    path = Path(path)
    arm = _arm_of_checkpoint(path)
    record = VERIFIED_STAGE1[arm]
    if not path.is_file() or path.is_symlink():
        raise LineageError(f"not a regular file: {path}")
    mode = stat.S_IMODE(os.lstat(path).st_mode)
    if mode != 0o600:
        raise LineageError(f"mode {oct(mode)} != 0600: {path}")
    digest = sha256_file(path)
    if digest == QUARANTINED_SHA256:
        raise LineageError(f"quarantined checkpoint rejected: {path}")
    if digest not in verified_sha256s():
        raise LineageError(f"SHA256 not in verified allowlist: {digest} ({path})")
    if digest != record["sha256"]:
        raise LineageError(
            f"SHA256 matches a different arm's pin: {digest} != {record['sha256']}"
        )
    return arm, record


def rejection_reason(path: Path) -> str:
    """Why a candidate strip source is rejected ('' when it would pass)."""
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        return "not a regular file"
    if stat.S_IMODE(os.lstat(path).st_mode) != 0o600:
        return "mode != 0600"
    digest = sha256_file(path)
    if digest == QUARANTINED_SHA256:
        return "quarantined SHA256"
    if digest not in verified_sha256s():
        return "SHA256 not in verified allowlist"
    try:
        _arm_of_checkpoint(path)
    except LineageError:
        return "path != pinned verified path"
    return ""


def gate_checkpoint_dir() -> None:
    """G3: the Stage-1 checkpoints dir holds EXACTLY the two verified files.

    Excludes every failed-run artifact (job 1837b959 left no checkpoint;
    seed202/seed303 outputs are absent because those runs never completed
    verification).
    """
    expected = {a["checkpoint"].name for a in VERIFIED_STAGE1.values()}
    actual = {p.name for p in CHECKPOINT_DIR.iterdir()}
    if actual != expected:
        raise LineageError(
            f"checkpoints dir mismatch: extra={sorted(actual - expected)} "
            f"missing={sorted(expected - actual)}"
        )
    for record in VERIFIED_STAGE1.values():
        gate_source_file(record["checkpoint"])


def gate_stripped(path: Path, manifest: dict) -> dict:
    """G4: a stripped init-from checkpoint must be manifest-bound.

    The manifest must bind the exact stripped SHA256 to a G1/G2-passed
    verified source (nl1-transfer-manifest-v2 pattern, lead ruling R3).
    """
    path = Path(path)
    if manifest.get("schema") != "nl1-transfer-manifest-v2":
        raise LineageError("manifest schema != nl1-transfer-manifest-v2")
    if manifest.get("head") != HEAD:
        raise LineageError("manifest HEAD mismatch")
    arm, record = gate_source_file(Path(manifest["source_checkpoint"]))
    if manifest.get("arm") != arm:
        raise LineageError("manifest arm != source arm")
    if manifest.get("source_checkpoint_sha256") != record["sha256"]:
        raise LineageError("manifest source SHA256 mismatch")
    if Path(manifest.get("stripped_checkpoint", "")) != path:
        raise LineageError("manifest stripped path mismatch")
    if not path.is_file() or path.is_symlink():
        raise LineageError(f"stripped checkpoint not a regular file: {path}")
    if stat.S_IMODE(os.lstat(path).st_mode) != 0o600:
        raise LineageError(f"stripped checkpoint mode != 0600: {path}")
    digest = sha256_file(path)
    if digest == QUARANTINED_SHA256 or digest not in {manifest["stripped_checkpoint_sha256"]}:
        raise LineageError(f"stripped checkpoint SHA256 mismatch: {digest}")
    return manifest


def build_train_args(init_from: Path | None = None,
                     manifest: dict | None = None) -> str:
    """G5: Stage-2 --train-args. --init-from is opt-in ONLY (default-off).

    With init_from=None the result carries no --init-from; load_init_from
    then returns immediately and prints nothing (src/train.cpp:596-598), the
    default-off byte-identical path. When init_from is given it must be
    either a G1/G2-passed verified Stage-1 source or a G4 manifest-bound
    stripped checkpoint.
    """
    flags = [STAGE1_TRAIN_ARGS]
    if init_from is not None:
        init_from = Path(init_from)
        if manifest is not None:
            gate_stripped(init_from, manifest)
        else:
            gate_source_file(init_from)
        flags.append(f"--init-from {init_from}")
    return " ".join(flags)


def build_stage2_extra(arm: str, checkpoint_out: Path, seed: int,
                       max_steps: int, lr: float = 0.0003,
                       init_from: Path | None = None,
                       manifest: dict | None = None) -> str:
    """Exact Stage-2 --extra argv (Stage-1 shape).

    seed/max_steps/lr are explicit caller values, never defaulted: per the
    2026-12-27 lead Stage-2 data release the Stage-2 mixture, row order,
    step count, and recipe require a separate non-OD lead addendum, and a
    separate lead GO is required before any GPU work.
    """
    if arm not in VERIFIED_STAGE1:
        raise LineageError(f"unknown arm: {arm}")
    record = VERIFIED_STAGE1[arm]
    train_args = build_train_args(init_from=init_from, manifest=manifest)
    return (
        f"--lm-full-corpus-stage {record['pack']} "
        f"--checkpoint-out {checkpoint_out} "
        f"--batch-size 1 --seq-len {ARCH['max_seq_len']} "
        f"--d-model {ARCH['d_model']} --n-heads {ARCH['n_heads']} "
        f"--n-layers {ARCH['n_layers']} --d-ff {ARCH['d_ff']} "
        f"--lr {lr} --seed {seed} --max-steps {max_steps} "
        f"--compute-dtype fp32 --train-args '{train_args}'"
    )


def transfer_manifest(arm: str, stripped_sha256: str,
                      stripped_path: Path) -> dict:
    """nl1-transfer-manifest-v2-pattern record binding the strip (R3):
    source job/step/arch + exact source and stripped checkpoint SHA256."""
    if arm not in VERIFIED_STAGE1:
        raise LineageError(f"unknown arm: {arm}")
    _, record = gate_source_file(VERIFIED_STAGE1[arm]["checkpoint"])
    return {
        "schema": "nl1-transfer-manifest-v2",
        "head": HEAD,
        "arm": arm,
        "source_job": record["job"],
        "source_step": record["steps"],
        "source_checkpoint": str(record["checkpoint"]),
        "source_checkpoint_sha256": record["sha256"],
        "source_identity_sha256": record["identity_sha256"],
        "architecture": dict(ARCH),
        "lm_num_params": LM_NUM_PARAMS,
        "dec_num_params": DEC_NUM_PARAMS,
        "stripped_checkpoint": str(stripped_path),
        "stripped_checkpoint_sha256": stripped_sha256,
        "entry": "fresh-process --init-from at optimizer step 0 (lead ruling R3)",
    }
