#!/usr/bin/env python3
"""p0_common.py — shared pins/helpers for the CPU-only P0 final data track.

Seat pod-nl-p0-final, branch rig/pod-nl-p0-final (base 28a8ab1e, rig/pod-nl-native).
Implements exactly private/lead-newline-v1/P0-FINAL-ASSIGNMENT.md
(SHA-256 d9c6b3b01a9a25d53875eac2344dab62cb4c4eaa93e20f70cbdd066be522cb59).

Discipline:
  - Every input is SHA-pinned and verified fail-closed before use.
  - JSONL is read by binary newline iteration only (never splitlines():
    U+2028/U+2029 are valid inside JSON strings).
  - Aggregate-only reports: no raw row text, item IDs, or token strings.
  - CPU-only; no GPU/pool/OD/score.py contact.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Exact pins (from P0-FINAL-ASSIGNMENT.md + FINAL-VOCAB-STAGE2-RELEASE)
# ---------------------------------------------------------------------------
ASSIGNMENT_SHA256 = "d9c6b3b01a9a25d53875eac2344dab62cb4c4eaa93e20f70cbdd066be522cb59"
ASSIGNMENT_PATH = Path(
    "/home/carlid/dev/m5-rig/private/lead-newline-v1/P0-FINAL-ASSIGNMENT.md")
RELEASE_SHA256 = "cdae8778612bad982a9f93c413bf0d13cfeab6559e2defdd74068333131ab4fd"
RELEASE_PATH = Path(
    "/home/carlid/dev/m5-rig/private/lead-newline-v1/"
    "FINAL-VOCAB-STAGE2-RELEASE-2026-12-27.md")
DISPOSITION_SHA256 = "89b5dc93c899513c4fb95f2d484465acf3f7d72c7e320df741234a70b254806b"
DISPOSITION_PATH = Path(
    "/home/carlid/dev/m5-rig/private/lead-newline-v1/"
    "P0-PUBLISHER-DISPOSITION-2026-12-27.md")

BASE_COMMIT = "28a8ab1e8b3bdf73d0ed782546d87a06c637c5ad"  # rig/pod-nl-native
TOKENIZER_COMMIT = "31b1f46f74ad4e71c0346fc4346eec21e91bb0e1"
TOKENIZER_MODULE_SHA256 = "27f45e0d171a3bc4d7de115dc02edefc885ccd035357b217725a767bc6d7f7d8"
FINAL_VOCAB_SHA256 = "86af9d57073a6885fa055c139b6776a1ea1c5dacdad1c2c0bf95c9d849288c7d"
FINAL_META_SHA256 = "79c74eeeca9183d2a8bd45f5639d40a1438faada289bb951c6afd2bbdc04518b"
ROLE_IMAGE_SHA256 = "5562ba7b2bb82795e5a182aba848e6f54866c85ff0cf4f82ea017ba925b134f0"
SOURCE_MANIFEST_SHA256 = "c873008d298a764827708ea3411ec946b6ec48dc4f6a3372be2aa9093d8feac1"

# Production source pins at BASE_COMMIT (NL1-NATIVE-INTERFACE.md table).
FORMAT_PY_SHA256 = "f043c57c35a1433f4a6386d6f337deb346d8505bc0330ed07b052d197ff11a9e"
FORMAT_NL1_PY_SHA256 = "5c6c70fec62dff04eb837126cb738e3c9545ef4302742965e6a76441f29ea2e4"
GEN_PY_SHA256 = "aa2e0e784315ba809246c9e23f42452ea5b8f26dc550ab84f79dfb90025f93f7"

INPUT_DIR = Path(
    "/home/carlid/dev/m5-rig/private/pod-nl-data-pmc-v1/p0-remaining-data")
INPUTS = {
    "test": {"file": "remaining-test-items.jsonl",
             "sha256": "099bfe8082601a7e3acc12fcf2cd92442f0f24b1c1366b8fb18ee63d91723934",
             "rows": 1861},
    "train": {"file": "remaining-train-items.jsonl",
              "sha256": "f9103e1e42629baa700e8387006f25299c5aa44d13704617c60159aa5e4e937c",
              "rows": 12790},
    "val": {"file": "remaining-val-items.jsonl",
            "sha256": "6f3aeb0c31b2dd1f8f22c462e16ee639f8af09a6986ee2200ea9109ec7e41b14",
            "rows": 1927},
}
SOURCE_MANIFEST_PATH = INPUT_DIR / "remaining-rows-manifest.json"

TOKENIZER_WORKTREE = Path(
    "/home/carlid/dev/m5-rig/wt/pod-nl-p0-final-tok31b1f46")
TOKENIZER_MODULE = TOKENIZER_WORKTREE / "tools" / "nl_tokenizer.py"
FINAL_VOCAB_PATH = Path(
    "/home/carlid/dev/m5-rig/private/pod-nl-tokenizer-v1/final-vocab-2026-12-27/"
    "build-a/vocab.json")
FINAL_META_PATH = Path(
    "/home/carlid/dev/m5-rig/private/pod-nl-tokenizer-v1/final-vocab-2026-12-27/"
    "build-a/meta.json")

EVIDENCE_ROOT = Path(
    "/home/carlid/dev/m5-rig/private/pod-nl-p0-final-evidence")

REPO_ROOT = Path(__file__).resolve().parents[2]
OD_ADAPTER_DIR = REPO_ROOT / "evals" / "od-adapter"
INCUMBENT_MODULE = Path(__file__).resolve().parent / "incumbent_wordlevel_tokenizer.py"

MAX_SEQ_LEN = 4096   # frozen T (release: max_seq_len=4096)
K_MAX = 8            # frozen k_max
SPLITS = ("train", "val", "test")
ARMS = ("final-nl1", "incumbent-control")

LENGTH_THRESHOLDS = (2048, 4096)  # "counts above 2,048 and 4,096" (strictly above)
PERCENTILES = (50, 95, 99, 99.9)   # plus min/max


# ---------------------------------------------------------------------------
# Fail-closed helpers
# ---------------------------------------------------------------------------
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verified_bytes(path: Path, expected_sha: str, what: str) -> bytes:
    data = Path(path).read_bytes()
    actual = sha256_bytes(data)
    if actual != expected_sha:
        raise ValueError(
            f"{what} sha256 mismatch: got {actual}, pinned {expected_sha}")
    return data


def verify_pinned_file(path: Path, expected_sha: str, what: str) -> None:
    verified_bytes(path, expected_sha, what)


def git_head(worktree: Path) -> str:
    out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(worktree),
                         capture_output=True, text=True, timeout=30)
    if out.returncode != 0:
        raise RuntimeError(f"git rev-parse HEAD failed in {worktree}: {out.stderr}")
    return out.stdout.strip()


def _read_rows(path: Path, expected_sha: str, expected_rows: int,
               what: str) -> list[tuple[bytes, dict]]:
    """Read one SHA-pinned JSONL file fail-closed.

    Returns list of (raw_line_bytes_without_newline, parsed_row) in exact
    file order. Binary newline iteration only (U+2028/U+2029 safe); strict
    UTF-8 decode per line; file SHA-256 and row count verified against pins.
    """
    data = verified_bytes(path, expected_sha, what)
    rows: list[tuple[bytes, dict]] = []
    for raw in data.split(b"\n"):
        if not raw:
            continue
        text = raw.decode("utf-8")  # strict: fail closed on invalid UTF-8
        rows.append((raw, json.loads(text)))
    if len(rows) != expected_rows:
        raise ValueError(
            f"{what} row count {len(rows)} != pinned {expected_rows}")
    return rows


def read_items_jsonl(split: str) -> list[tuple[bytes, dict]]:
    """Read one pinned P0 items file (see _read_rows)."""
    spec = INPUTS[split]
    return _read_rows(INPUT_DIR / spec["file"], spec["sha256"],
                      spec["rows"], f"items[{split}]")


def load_format_modules():
    """Import the production format modules from this worktree, fail-closed
    on source SHA pins (base 28a8ab1e interface pins)."""
    verify_pinned_file(OD_ADAPTER_DIR / "format.py", FORMAT_PY_SHA256,
                       "evals/od-adapter/format.py")
    verify_pinned_file(OD_ADAPTER_DIR / "format_nl1.py", FORMAT_NL1_PY_SHA256,
                       "evals/od-adapter/format_nl1.py")
    verify_pinned_file(REPO_ROOT / "tasks" / "phase1" / "gen.py", GEN_PY_SHA256,
                       "tasks/phase1/gen.py")
    if str(OD_ADAPTER_DIR) not in sys.path:
        sys.path.insert(0, str(OD_ADAPTER_DIR))
    import format as fmt  # noqa: E401
    import format_nl1 as f1  # noqa: E401
    return fmt, f1


def canonical_vocab_bytes(vocab: dict) -> bytes:
    """Canonical producer vocab.json bytes (raw UTF-8, ensure_ascii=False)."""
    return json.dumps(vocab, ensure_ascii=False).encode("utf-8")


def load_pinned_incumbent_arm(vocab_path: Path, expected_sha: str, fmt, f1) -> dict:
    """Incumbent-control arm from a PINNED prebuilt vocab file (v2 rebuild).

    The vocab bytes are SHA-verified fail-closed, loaded through the
    production loader, and wrapped in the word-level incumbent tokenizer via
    the same format_nl1.load_tokenizer_module path as every other arm.
    """
    verify_pinned_file(vocab_path, expected_sha, "incumbent vocab.json")
    vocab = fmt.load_vocab_json(vocab_path)
    if sha256_bytes(canonical_vocab_bytes(vocab)) != expected_sha:
        raise ValueError("pinned incumbent vocab not in canonical producer form")
    roles = fmt.build_option_roles(vocab, K_MAX)
    fmt.validate_option_roles(roles, vocab, K_MAX)
    tok = f1.load_tokenizer_module(INCUMBENT_MODULE, vocab)
    if tok.vocab != vocab:
        raise ValueError("incumbent tokenizer vocab != pinned vocab")
    return {
        "tokenizer": tok,
        "vocab": vocab,
        "vocab_sha256": expected_sha,
        "vocab_path": str(vocab_path),
        "role_image_sha256": roles["role_image_sha256"],
        "vocab_size": len(vocab),
        "module_path": str(INCUMBENT_MODULE),
        "module_sha256": sha256_file(INCUMBENT_MODULE),
        "module_commit": None,
        "module_worktree_head": None,
        "vocab_source": f"pinned prebuilt vocab {vocab_path} (SHA-verified)",
    }


def build_arms(train_rows: list[dict], fmt, f1,
               incumbent_vocab_path: Path | None = None,
               incumbent_vocab_sha: str | None = None) -> dict:
    """Construct both arms fail-closed.

    final-nl1: published reference module tools/nl_tokenizer.py @31b1f46
      (exact read-only worktree) + released final vocab build-a/vocab.json.
    incumbent-control: word-level regex tokenizer behind the NL1 protocol.
      Default (v1): freshly built word-level vocab from the exact authorized
      train rows (REJECTED for matched use by the comparability ruling; kept
      as historical evidence). v2 rebuild: pinned prebuilt vocab loaded via
      load_pinned_incumbent_arm (PMC od-token-counts-v1 + fmt.expand_vocab
      @ target 16543).

    Both arms are loaded through the same format_nl1.load_tokenizer_module
    path so the scan/build code path is identical across arms.
    """
    arms = {}

    # --- final-nl1 arm -----------------------------------------------------
    head = git_head(TOKENIZER_WORKTREE)
    if head != TOKENIZER_COMMIT:
        raise ValueError(
            f"tokenizer worktree HEAD {head} != pinned {TOKENIZER_COMMIT}")
    verify_pinned_file(TOKENIZER_MODULE, TOKENIZER_MODULE_SHA256,
                       "tools/nl_tokenizer.py@31b1f46")
    verify_pinned_file(FINAL_VOCAB_PATH, FINAL_VOCAB_SHA256, "final vocab.json")
    verify_pinned_file(FINAL_META_PATH, FINAL_META_SHA256, "final meta.json")
    final_vocab = fmt.load_vocab_json(FINAL_VOCAB_PATH)
    tok = f1.load_tokenizer_module(TOKENIZER_MODULE, final_vocab)
    # Swap-in loader must reproduce the published vocab bytes exactly.
    if sha256_bytes(canonical_vocab_bytes(tok.vocab)) != FINAL_VOCAB_SHA256:
        raise ValueError("final-nl1 swap-in vocab bytes != published vocab SHA")
    roles = fmt.build_option_roles(tok.vocab, K_MAX)
    if roles["role_image_sha256"] != ROLE_IMAGE_SHA256:
        raise ValueError("final-nl1 role image != released pin")
    meta = json.loads(FINAL_META_PATH.read_bytes().decode("utf-8"))
    fmt.validate_metadata(meta, tok.vocab, K_MAX)
    arms["final-nl1"] = {
        "tokenizer": tok,
        "vocab": tok.vocab,
        "vocab_sha256": FINAL_VOCAB_SHA256,
        "vocab_path": str(FINAL_VOCAB_PATH),
        "role_image_sha256": roles["role_image_sha256"],
        "vocab_size": len(tok.vocab),
        "module_path": str(TOKENIZER_MODULE),
        "module_sha256": TOKENIZER_MODULE_SHA256,
        "module_commit": TOKENIZER_COMMIT,
        "module_worktree_head": head,
    }

    # --- incumbent-control arm ---------------------------------------------
    if incumbent_vocab_path is not None:
        if incumbent_vocab_sha is None:
            raise ValueError("incumbent_vocab_sha required with vocab path")
        arms["incumbent-control"] = load_pinned_incumbent_arm(
            Path(incumbent_vocab_path), incumbent_vocab_sha, fmt, f1)
        return arms

    inc_vocab = fmt.build_vocab(train_rows, include_option_roles=True,
                                 k_max=K_MAX)
    fmt._validate_od_vocab(inc_vocab)
    inc_roles = fmt.build_option_roles(inc_vocab, K_MAX)
    fmt.validate_option_roles(inc_roles, inc_vocab, K_MAX)
    inc_tok = f1.load_tokenizer_module(INCUMBENT_MODULE, inc_vocab)
    if inc_tok.vocab != inc_vocab:
        raise ValueError("incumbent-control tokenizer vocab != built vocab")
    arms["incumbent-control"] = {
        "tokenizer": inc_tok,
        "vocab": inc_vocab,
        "vocab_sha256": sha256_bytes(canonical_vocab_bytes(inc_vocab)),
        "vocab_path": None,  # materialized by the build step
        "role_image_sha256": inc_roles["role_image_sha256"],
        "vocab_size": len(inc_vocab),
        "module_path": str(INCUMBENT_MODULE),
        "module_sha256": sha256_file(INCUMBENT_MODULE),
        "module_commit": None,  # pinned by this seat's head commit
        "module_worktree_head": None,
        "vocab_source": ("fresh fmt.build_vocab over exact authorized train "
                         "rows in file order, include_option_roles=True, "
                         "k_max=8; no val/test text in vocab"),
    }
    return arms


def a1_row_length(item: dict, tok, fmt) -> int:
    """A1 valid length of one row under the active tokenizer.

    Mirrors format_nl1.format_a1_row's length computation exactly
    (1 + state + 1 + instructions + 1 + sum(option+1) + 1) WITHOUT the
    strict max_seq_len raise and WITHOUT padding, so overlong rows are
    measurable instead of raising. Raises on encode failure (fail-closed).
    """
    state_ids = tok.encode_text(fmt.state_text(item["state"]))
    instruction_ids = tok.encode_text(str(item["question"]["instructions"]))
    option_ids = [tok.encode_text(opt["description"])
                  for opt in fmt.options(item["question"])]
    return (1 + len(state_ids) + 1 + len(instruction_ids) + 1
            + sum(len(ids) + 1 for ids in option_ids) + 1)


def percentile(sorted_vals: list[float], p: float) -> float | None:
    """Percentile over an already-sorted array, linear interpolation at
    rank (n-1)*p/100 (numpy 'linear' method equivalent). p in [0, 100]."""
    n = len(sorted_vals)
    if n == 0:
        return None
    if n == 1:
        return float(sorted_vals[0])
    rank = (n - 1) * (p / 100.0)
    lo = int(rank)
    hi = min(lo + 1, n - 1)
    frac = rank - lo
    return float(sorted_vals[lo]) + (float(sorted_vals[hi]) - float(sorted_vals[lo])) * frac


def length_stats(lengths: list[int]) -> dict:
    """Aggregate length statistics (no raw values beyond stats)."""
    if not lengths:
        return {"measured": 0}
    s = sorted(lengths)
    stats = {
        "measured": len(s),
        "min": s[0],
        "max": s[-1],
        "mean": sum(s) / len(s),
    }
    for p in PERCENTILES:
        key = f"p{str(p).replace('.', '_')}"
        stats[key] = percentile(s, p)
    for threshold in LENGTH_THRESHOLDS:
        stats[f"count_above_{threshold}"] = sum(1 for v in s if v > threshold)
    return stats


def write_json_aggregate(path: Path, obj: dict) -> str:
    """Write an aggregate-only report: raw UTF-8 (ensure_ascii=False),
    sort_keys, indent 2, trailing newline. Returns the file SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return sha256_bytes(text.encode("utf-8"))
