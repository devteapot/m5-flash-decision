#!/usr/bin/env python3
"""Final CWA K=2 dual-arm binary-pack builder (seat pod-nl-rule-final, CPU-only).

Implements lead release `private/lead-newline-v1/FINAL-VOCAB-STAGE2-RELEASE-2026-12-27.md`
Track RuleTaker: rebuild the final CWA K=2 binary packs for the final NL1 arm
and the matched incumbent word-level control on identical rows/order/splits,
with deterministic double-build byte identity per arm, a hash-linked
screened-identity chain, and aggregate T4096 inflated-length / guard-layer
reject-yield evidence. No training mixture, no steps, no GPU.

Arms (identical rows/order/splits = pack-a cwa-{train,val,test}.jsonl):
  nl1        - pinned tokenizer module tools/nl_tokenizer.py @ 31b1f46
               (SHA256 27f45e0d…) + released final vocab 86af9d57…,
               role image 5562ba7b… (recomputed fail-closed).
  incumbent  - matched control: incumbent word-level tokenizer
               (format_nl1.WordLevelTokenizer, legacy format.py tokenize)
               + pinned production V=16384 word vocab 7622e1e3…,
               role image 05480afe… (recomputed fail-closed).

Producer: pinned native evals/od-adapter/format_nl1.py @ 28a8ab1e
(SHA256 5c6c70fe…) with format.py f043c57c…, through exact read-only
detached worktrees owned by this seat (never mutable seat paths).
Strict T=4096 / k_max=8; intersection guard (lead ruling 2026-12-27) for
both arms; overlong rows raise (no truncation anywhere).

Screened-identity chain (hash-link option of the release): the screener's
A1 candidate fields (screen_od.load_candidates construction, code
byte-identical since screen commit 9e46e92) are re-derived from the
SHA-pinned extracted source and proven byte-for-byte equal to the A1
fields of every binary-bound pack item, matched by
(variant, official_split, rulebase_id, rt-<official question id>).
Quarantine preservation (49 rulebases / 244 rows) is re-proven by
re-running the independent prover gate.

All evidence is aggregate-only (no raw row text, no row IDs, no keys);
raw packs stay private 0600 under the pinned data root; evidence root is
0700/0600. JSONL is read by newline iteration (never splitlines).

Subcommands:
  verify-pins                     rehash every input pin fail-closed
  hashlink                        prove the screened-identity chain
  scan --arm A --split S          T4096 length stats + reject-yield
  build --arm A --tag {a,b} --split S   strict binary build into fresh dir
  arm-manifest --arm A --tag {a,b}      per-arm manifest over all split dirs
  compare --arm A                 double-build byte-identity compare
  crosscheck --arm A --split S    len.bin/meta vs scan agreement
  spotcheck --arm A --split S     independent binary-content spot check
  crosscheck --arm A --split S    len.bin/meta vs scan agreement
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import (CWA_CRITERIA, CWA_INSTR, EXTRACTED, PACK_VARIANTS,  # noqa: E402
                    SPLITS, iter_jsonl, secure_write_text, sha256_file)

# ---------------------------------------------------------------------------
# Exact pins (all verified fail-closed before use; see verify-pins)
# ---------------------------------------------------------------------------
RIG = Path("/home/carlid/dev/m5-rig")
# Seat evidence root (pod-nl-rule-shards mission); prior seat's root
# pod-nl-rule-final-evidence remains read-only prior evidence (inputs copied
# here SHA-verified: six T4096 scans, hashlink.json, incumbent vocab copy).
EVIDENCE = RIG / "private" / "pod-nl-rule-shards-evidence"
DATA = Path("/home/carlid/dev/m5-external-data/nl1-ruletaker-20261227")
PACK_A = DATA / "pack-a"

NATIVE_WT = RIG / "wt" / "pod-nl-rule-final-native-28a8ab1e"
TOK_WT = RIG / "wt" / "pod-nl-rule-final-tok-31b1f46"
NATIVE_COMMIT = "28a8ab1e8b3bdf73d0ed782546d87a06c637c5ad"
TOK_COMMIT = "31b1f46f74ad4e71c0346fc4346eec21e91bb0e1"
FMT_NL1_SHA = "5c6c70fec62dff04eb837126cb738e3c9545ef4302742965e6a76441f29ea2e4"
FMT_SHA = "f043c57c35a1433f4a6386d6f337deb346d8505bc0330ed07b052d197ff11a9e"
TOK_MODULE_SHA = "27f45e0d171a3bc4d7de115dc02edefc885ccd035357b217725a767bc6d7f7d8"

FINAL_PKG = RIG / "private" / "pod-nl-tokenizer-v1" / "final-vocab-2026-12-27"
FINAL_VOCAB = FINAL_PKG / "build-a" / "vocab.json"
FINAL_VOCAB_SHA = "86af9d57073a6885fa055c139b6776a1ea1c5dacdad1c2c0bf95c9d849288c7d"
FINAL_META = FINAL_PKG / "build-a" / "meta.json"
FINAL_META_SHA = "79c74eeeca9183d2a8bd45f5639d40a1438faada289bb951c6afd2bbdc04518b"
FINAL_VOCAB_B = FINAL_PKG / "build-b" / "vocab.json"
NL1_ROLE_IMAGE = "5562ba7b2bb82795e5a182aba848e6f54866c85ff0cf4f82ea017ba925b134f0"

INCUMBENT_VOCAB_SRC = RIG / "wt" / "pod-oov" / "data" / "control-t1024" / "vocab.json"
INCUMBENT_VOCAB_SHA = "7622e1e37e30d1866d3b4536a9e6c6d796791856522789dac5a9407e5799bdac"
INCUMBENT_VOCAB_SIZE = 16384
INCUMBENT_ROLE_IMAGE = "05480afe1612f4204386d5dae0e01135c4e5668c51a2c078413bc782725ec10a"
INCUMBENT_VOCAB_COPY = EVIDENCE / "inputs" / "incumbent-vocab.json"

RELEASE_DOC = RIG / "private" / "lead-newline-v1" / "FINAL-VOCAB-STAGE2-RELEASE-2026-12-27.md"
RELEASE_DOC_SHA = "cdae8778612bad982a9f93c413bf0d13cfeab6559e2defdd74068333131ab4fd"
DISPOSITION = RIG / "private" / "pod-nl-data-rule-v1" / "g4-pack" / "LEAD-DISPOSITION-20261227-0616Z.md"
ZIP_SHA = "080c8bca836603d9fea040e5a242bbd281f631255ca83428b7141ebf7f3deb0c"
ZIP_PATH = DATA / "rule-reasoning-dataset-V2020.2.5.zip"
EXTRACTED_MANIFEST = DATA / "extracted-manifest.json"
SCREEN_REPORT = DATA / "screen-full.json"
SCREEN_REPORT_SHA = "3184eb1da073deec47f261b5ed76ec02dba196fb2388cfa6998f263b6f1acd11"
QUARANTINE_LIST = DATA / "quarantined-rulebases.txt"
QUARANTINE_LIST_SHA = "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b"
PACK_MANIFEST_SHA = "8d91af898dde32065c58f42b83a805a00738a8142be9baa0db856a96f2cc7278"
OD_CACHE = Path(
    "/home/carlid/dev/m5-flash-decision/evals/phase0/.cache/"
    "ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe/opendecisions.jsonl")
OD_SHA = "78614972006c5e5efbbfc121ce31e15cf576ef6c0cdf24a229b33d34d2bfcda6"
SCORE_PY = OD_CACHE.parent / "score.py"
SCORE_PY_SHA = "478d14ae7a779c72e0dcd6c3225a3462e24faa8d7e8092afb0d6422ff84e4377"
LICENSE_FILE = RIG / "private" / "pod-nl-data-rule-v1" / "g1-license" / "LICENSE.at-abaacec"
LICENSE_SHA = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
README_FILE = RIG / "private" / "pod-nl-data-rule-v1" / "g1-license" / "README.at-abaacec"
README_SHA = "162e4cb7ed9045991fced990e8bfc3a87f526f838d994990c4dbad703aba4559"
REPO_COMMIT = "abaacec9364992eff5ec4555b837e20fee2f2ff0"
SCREEN_COMMIT = "9e46e92"  # screener code byte-identical since this commit

PACK_FILE_SHAS = {
    "cwa-train.jsonl": "c88f2999fe51e9717b2113e9c9f0cd8738aabe5b125fafceeb260335e7b56087",
    "cwa-val.jsonl": "efeef751d375f6e81eab5c70670a85c4c995fe84022037f7ab8595b8a92b3e82",
    "cwa-test.jsonl": "40c8497e666bcae00b925b65163573b59d75775982869131484fcd3af5816bbe",
}
PACK_FILE_ROWS = {"cwa-train.jsonl": 159714, "cwa-val.jsonl": 20026, "cwa-test.jsonl": 20024}
SPLIT_FILE = {"train": "cwa-train.jsonl", "val": "cwa-val.jsonl", "test": "cwa-test.jsonl"}

T = 4096          # frozen max_seq_len (T4096 candidate)
K_MAX = 8         # frozen k_max
ARMS = ("nl1", "incumbent")
ARM_VOCAB_SHA = {"nl1": FINAL_VOCAB_SHA, "incumbent": INCUMBENT_VOCAB_SHA}
ARM_ROLE_IMAGE = {"nl1": NL1_ROLE_IMAGE, "incumbent": INCUMBENT_ROLE_IMAGE}
ARM_VOCAB_SIZE = {"nl1": 16543, "incumbent": INCUMBENT_VOCAB_SIZE}

EXPECTED_SOURCE_ROWS = 200008
EXPECTED_PACK_ROWS = 199764
EXPECTED_QUARANTINED_RULEBASES = 49
EXPECTED_EXCLUDED_ROWS = 244


class PinError(RuntimeError):
    """Fail-closed pin verification failure."""


def expect_sha(path: Path, expected: str, what: str) -> str:
    actual = sha256_file(path)
    if actual != expected:
        raise PinError(f"{what}: SHA256 {actual} != pinned {expected} ({path})")
    return actual


def git_head(wt: Path) -> str:
    out = subprocess.run(["git", "-C", str(wt), "rev-parse", "HEAD"],
                         capture_output=True, text=True, check=True)
    return out.stdout.strip()


def git_clean(wt: Path) -> bool:
    out = subprocess.run(["git", "-C", str(wt), "status", "--porcelain"],
                         capture_output=True, text=True, check=True)
    return out.stdout.strip() == ""


def verify_worktree(wt: Path, commit: str, what: str) -> None:
    head = git_head(wt)
    if head != commit:
        raise PinError(f"{what}: HEAD {head} != pinned {commit} ({wt})")
    if not git_clean(wt):
        raise PinError(f"{what}: worktree not clean ({wt})")


# ---------------------------------------------------------------------------
# Pinned producer / tokenizer loading (fail-closed)
# ---------------------------------------------------------------------------
_FMT = None
_FNL = None


def load_producer():
    """Import pinned format.py + format_nl1.py from the exact native worktree."""
    global _FMT, _FNL
    if _FMT is not None:
        return _FMT, _FNL
    verify_worktree(NATIVE_WT, NATIVE_COMMIT, "native worktree")
    adapter = NATIVE_WT / "evals" / "od-adapter"
    expect_sha(adapter / "format.py", FMT_SHA, "format.py")
    expect_sha(adapter / "format_nl1.py", FMT_NL1_SHA, "format_nl1.py")
    sys.path.insert(0, str(adapter))
    import format as fmt  # noqa: E402
    import format_nl1 as fnl  # noqa: E402
    if Path(fmt.__file__).resolve() != (adapter / "format.py").resolve():
        raise PinError(f"format.py resolved from {fmt.__file__}, not pinned path")
    if Path(fnl.__file__).resolve() != (adapter / "format_nl1.py").resolve():
        raise PinError(f"format_nl1.py resolved from {fnl.__file__}, not pinned path")
    _FMT, _FNL = fmt, fnl
    return fmt, fnl


def incumbent_vocab_path() -> Path:
    """SHA-verified private copy of the pinned incumbent vocab (never a
    mutable seat path): verify-pins creates it from a SHA-verified source."""
    if not INCUMBENT_VOCAB_COPY.exists():
        raise PinError("incumbent vocab copy missing; run verify-pins first")
    expect_sha(INCUMBENT_VOCAB_COPY, INCUMBENT_VOCAB_SHA, "incumbent vocab copy")
    return INCUMBENT_VOCAB_COPY


def load_arm(arm: str):
    """Return (fmt, fnl, tok, vocab_sha, role_image) for one arm, fail-closed."""
    if arm not in ARMS:
        raise PinError(f"unknown arm {arm!r}")
    fmt, fnl = load_producer()
    if arm == "nl1":
        verify_worktree(TOK_WT, TOK_COMMIT, "tokenizer worktree")
        module = TOK_WT / "tools" / "nl_tokenizer.py"
        expect_sha(module, TOK_MODULE_SHA, "nl_tokenizer.py")
        expect_sha(FINAL_VOCAB, FINAL_VOCAB_SHA, "final vocab")
        vocab = fmt.load_vocab_json(FINAL_VOCAB)
        tok = fnl.load_tokenizer_module(module, vocab)
    else:
        vocab = fmt.load_vocab_json(incumbent_vocab_path())
        if len(vocab) != INCUMBENT_VOCAB_SIZE:
            raise PinError(f"incumbent vocab size {len(vocab)} != {INCUMBENT_VOCAB_SIZE}")
        tok = fnl.WordLevelTokenizer(vocab)
        fnl.validate_tokenizer_protocol(tok)
    if len(tok.vocab) != ARM_VOCAB_SIZE[arm]:
        raise PinError(f"arm {arm}: vocab size {len(tok.vocab)} != {ARM_VOCAB_SIZE[arm]}")
    roles = fmt.build_option_roles(tok.vocab, K_MAX)
    if roles["role_image_sha256"] != ARM_ROLE_IMAGE[arm]:
        raise PinError(
            f"arm {arm}: role image {roles['role_image_sha256']} != pinned "
            f"{ARM_ROLE_IMAGE[arm]}")
    vocab_sha = hashlib.sha256(
        json.dumps(tok.vocab, ensure_ascii=False).encode("utf-8")).hexdigest()
    if vocab_sha != ARM_VOCAB_SHA[arm]:
        raise PinError(f"arm {arm}: canonical vocab SHA {vocab_sha} != pinned")
    return fmt, fnl, tok, vocab_sha, roles["role_image_sha256"]


def load_items(split: str) -> tuple[list[dict], str]:
    """Load one pinned pack-a CWA split (newline iteration; SHA-verified)."""
    path = PACK_A / SPLIT_FILE[split]
    actual = expect_sha(path, PACK_FILE_SHAS[SPLIT_FILE[split]], f"pack {split}")
    items = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    if len(items) != PACK_FILE_ROWS[SPLIT_FILE[split]]:
        raise PinError(f"pack {split}: rows {len(items)} != pinned")
    return items, actual


def arm_tokenizer_meta(arm: str, vocab_sha: str, role_image: str) -> dict:
    if arm == "nl1":
        return {"kind": "nl1-char-bpe", "tokenizer_commit": TOK_COMMIT,
                "module_sha256": TOK_MODULE_SHA, "vocab_sha256": vocab_sha,
                "vocab_size": ARM_VOCAB_SIZE[arm], "role_image_sha256": role_image}
    return {"kind": "incumbent-word-level", "tokenizer_commit": None,
            "module_sha256": None, "vocab_sha256": vocab_sha,
            "vocab_size": ARM_VOCAB_SIZE[arm], "role_image_sha256": role_image,
            "vocab_source_copy": str(INCUMBENT_VOCAB_COPY)}


# ---------------------------------------------------------------------------
# Aggregate helpers
# ---------------------------------------------------------------------------
def percentile_type7(sorted_vals: list[float], pct: float) -> float:
    """Type-7 linear interpolation (numpy/default 'linear') over sorted values."""
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("percentile of empty sequence")
    if n == 1:
        return float(sorted_vals[0])
    rank = (pct / 100.0) * (n - 1)
    lo = int(rank)
    hi = min(lo + 1, n - 1)
    frac = rank - lo
    return float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac)


def length_stats(lengths: list[int]) -> dict:
    s = sorted(lengths)
    n = len(s)
    return {
        "rows": n,
        "min": s[0],
        "p50": percentile_type7(s, 50),
        "p95": percentile_type7(s, 95),
        "p99": percentile_type7(s, 99),
        "p999": percentile_type7(s, 99.9),
        "max": s[-1],
        "mean": sum(s) / n,
        "gt2048": sum(1 for v in s if v > 2048),
        "gt4096": sum(1 for v in s if v > 4096),
        "percentile_method": "type-7 linear interpolation over sorted per-row "
                             "inflated lengths (A1 valid_len under the arm tokenizer)",
    }


def write_evidence(name: str, obj: dict) -> Path:
    path = EVIDENCE / name
    secure_write_text(path, json.dumps(obj, indent=1, sort_keys=True,
                                       ensure_ascii=False) + "\n")
    return path


# ---------------------------------------------------------------------------
# verify-pins
# ---------------------------------------------------------------------------
def cmd_verify_pins() -> int:
    checks = []

    def check(what: str, path: Path, expected: str) -> None:
        actual = sha256_file(path)
        checks.append({"what": what, "path": str(path),
                       "expected_sha256": expected, "actual_sha256": actual,
                       "ok": actual == expected})

    check("lead release doc", RELEASE_DOC, RELEASE_DOC_SHA)
    # lead disposition: read and recorded (the release does not pin its SHA)
    checks.append({"what": "lead disposition (recorded, not release-pinned)",
                   "path": str(DISPOSITION), "expected_sha256": None,
                   "actual_sha256": sha256_file(DISPOSITION), "ok": True})
    check("dataset zip", ZIP_PATH, ZIP_SHA)
    check("screen report", SCREEN_REPORT, SCREEN_REPORT_SHA)
    check("screen quarantine list (empty)", QUARANTINE_LIST, QUARANTINE_LIST_SHA)
    check("pack manifest.json", PACK_A / "manifest.json", PACK_MANIFEST_SHA)
    for name, sha in PACK_FILE_SHAS.items():
        check(f"pack-a {name}", PACK_A / name, sha)
        check(f"pack-b {name} (double-build identity)", DATA / "pack-b" / name, sha)
    check("OD cache (read-only denial source)", OD_CACHE, OD_SHA)
    check("score.py (eval-only, untouched)", SCORE_PY, SCORE_PY_SHA)
    check("LICENSE at pinned repo commit", LICENSE_FILE, LICENSE_SHA)
    check("README at pinned repo commit", README_FILE, README_SHA)
    check("final vocab build-a", FINAL_VOCAB, FINAL_VOCAB_SHA)
    check("final vocab build-b (byte identity)", FINAL_VOCAB_B, FINAL_VOCAB_SHA)
    check("final meta build-a", FINAL_META, FINAL_META_SHA)

    # extracted pack-scope files vs extracted-manifest.json
    manifest = {e["path"]: e for e in json.loads(EXTRACTED_MANIFEST.read_text())}
    extracted_ok = 0
    for variant in PACK_VARIANTS:
        for split in SPLITS:
            for name in (f"{split}.jsonl", f"meta-{split}.jsonl"):
                rel = f"original/{variant}/{name}"
                entry = manifest.get(rel)
                path = EXTRACTED / rel
                if entry is None or not path.exists():
                    checks.append({"what": f"extracted {rel}", "path": str(path),
                                   "expected_sha256": None, "actual_sha256": None,
                                   "ok": False})
                    continue
                actual = sha256_file(path)
                ok = actual == entry["sha256"] and path.stat().st_size == entry["bytes"]
                extracted_ok += int(ok)
                checks.append({"what": f"extracted {rel}", "path": str(path),
                               "expected_sha256": entry["sha256"],
                               "actual_sha256": actual, "ok": ok})

    # worktrees (exact read-only pins owned by this seat)
    worktrees = []
    for wt, commit, what in ((NATIVE_WT, NATIVE_COMMIT, "native producer worktree"),
                             (TOK_WT, TOK_COMMIT, "tokenizer worktree")):
        head = git_head(wt)
        clean = git_clean(wt)
        worktrees.append({"what": what, "path": str(wt), "expected_head": commit,
                          "actual_head": head, "clean": clean,
                          "ok": head == commit and clean})
    # screener code byte-identity since the screen run commit (convert.py was
    # added later, at 5d097de, and is checked separately against that commit)
    diff = subprocess.run(
        ["git", "-C", str(HERE.parents[1]), "diff", "--stat", SCREEN_COMMIT, "HEAD",
         "--", "tasks/nl1_ruletaker/screen_od.py", "tasks/nl1_ruletaker/common.py",
         "tasks/nl1_ruletaker/prover.py",
         "evals/od-adapter/format.py"],
        capture_output=True, text=True, check=True)
    code_identity_ok = diff.stdout.strip() == ""
    # convert.py was ADDED after the screen commit; check it separately
    diff_convert = subprocess.run(
        ["git", "-C", str(HERE.parents[1]), "diff", "--stat", "5d097de", "HEAD",
         "--", "tasks/nl1_ruletaker/convert.py"],
        capture_output=True, text=True, check=True)
    convert_identity_ok = diff_convert.stdout.strip() == ""

    # incumbent vocab private copy (from SHA-verified source, never a seat path)
    # — created BEFORE the role-image loop below, which loads the incumbent arm
    INCUMBENT_VOCAB_COPY.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(INCUMBENT_VOCAB_COPY.parent, 0o700)
    if INCUMBENT_VOCAB_COPY.exists():
        copy_ok = sha256_file(INCUMBENT_VOCAB_COPY) == INCUMBENT_VOCAB_SHA
    else:
        expect_sha(INCUMBENT_VOCAB_SRC, INCUMBENT_VOCAB_SHA, "incumbent vocab source")
        secure_write_text(INCUMBENT_VOCAB_COPY, INCUMBENT_VOCAB_SRC.read_text(encoding="utf-8"))
        copy_ok = sha256_file(INCUMBENT_VOCAB_COPY) == INCUMBENT_VOCAB_SHA

    # role images recomputed from the pinned vocabs
    fmt, fnl = load_producer()
    role_images = {}
    for arm in ARMS:
        _, _, _, vocab_sha, role_image = load_arm(arm)
        role_images[arm] = {"recomputed": role_image, "expected": ARM_ROLE_IMAGE[arm],
                            "vocab_sha256": vocab_sha,
                            "ok": role_image == ARM_ROLE_IMAGE[arm]}

    checks.append({"what": "incumbent vocab private copy", "path": str(INCUMBENT_VOCAB_COPY),
                   "expected_sha256": INCUMBENT_VOCAB_SHA,
                   "actual_sha256": sha256_file(INCUMBENT_VOCAB_COPY), "ok": copy_ok})
    checks.append({"what": "incumbent vocab source (recorded)",
                   "path": str(INCUMBENT_VOCAB_SRC),
                   "expected_sha256": INCUMBENT_VOCAB_SHA,
                   "actual_sha256": sha256_file(INCUMBENT_VOCAB_SRC),
                   "ok": sha256_file(INCUMBENT_VOCAB_SRC) == INCUMBENT_VOCAB_SHA})

    # screen report aggregate consistency
    report = json.loads(SCREEN_REPORT.read_text())
    screen_consistency = {
        "controls_pass": report.get("controls_pass") is True,
        "candidates_rows": report.get("candidates", {}).get("rows"),
        "rows_flagged_direct": report.get("rows_flagged_direct"),
        "quarantined_rulebases": report.get("quarantined_rulebases"),
        "ok": (report.get("controls_pass") is True
               and report.get("candidates", {}).get("rows") == EXPECTED_SOURCE_ROWS
               and report.get("rows_flagged_direct") == 0
               and report.get("quarantined_rulebases") == 0),
    }

    # this seat's branch base (6f5f23b must be HEAD or an ancestor; clean tree)
    head = git_head(HERE.parents[1])
    clean = git_clean(HERE.parents[1])
    base = subprocess.run(
        ["git", "-C", str(HERE.parents[1]), "merge-base", "--is-ancestor",
         "6f5f23bf345cf5149631e8678794518ef4036ae0", "HEAD"],
        capture_output=True, text=True)
    base_ok = base.returncode == 0

    all_ok = (all(c["ok"] for c in checks)
              and all(w["ok"] for w in worktrees)
              and code_identity_ok and convert_identity_ok
              and all(r["ok"] for r in role_images.values())
              and screen_consistency["ok"] and extracted_ok == 12
              and base_ok and clean)
    out = {
        "schema": "nl1-ruletaker-final-pin-verification-v1",
        "seat": "pod-nl-rule-final",
        "branch_head": head, "branch_clean": clean,
        "branch_base_expected": "6f5f23bf345cf5149631e8678794518ef4036ae0",
        "branch_base_is_ancestor": base_ok,
        "checks": checks,
        "worktrees": worktrees,
        "screener_code_byte_identity_since_screen_commit": {
            "commit": SCREEN_COMMIT, "ok": code_identity_ok,
            "convert_byte_identity_since": {"commit": "5d097de", "ok": convert_identity_ok}},
        "extracted_pack_scope_files_ok": f"{extracted_ok}/12",
        "role_images": role_images,
        "screen_report_consistency": screen_consistency,
        "repo_commit_pin": REPO_COMMIT,
        "all_ok": all_ok,
    }
    path = write_evidence("pin-verification.json", out)
    print(json.dumps({"evidence": str(path), "all_ok": all_ok,
                      "checks": len(checks), "failed": [c["what"] for c in checks if not c["ok"]]},
                     indent=1))
    return 0 if all_ok else 2


# ---------------------------------------------------------------------------
# hashlink — screened-identity chain
# ---------------------------------------------------------------------------
def pack_item_a1_fields(item: dict, fmt) -> list[str]:
    """A1 fields of a pack item exactly as the rig producer consumes them."""
    return ([fmt.state_text(item["state"]),
             str(item["question"]["instructions"])]
            + [o["description"] for o in fmt.options(item["question"])])


def cmd_hashlink() -> int:
    fmt, fnl = load_producer()
    import screen_od  # pinned screener (byte-identical since SCREEN_COMMIT)
    from prover import prove

    # pinned inputs
    expect_sha(SCREEN_REPORT, SCREEN_REPORT_SHA, "screen report")
    expect_sha(QUARANTINE_LIST, QUARANTINE_LIST_SHA, "quarantine list")
    report = json.loads(SCREEN_REPORT.read_text())
    if not report.get("controls_pass"):
        raise PinError("screen controls did not pass")

    # --- side 1: the exact screened candidate list (screener construction) ---
    rows = screen_od.load_candidates("full")
    if len(rows) != EXPECTED_SOURCE_ROWS:
        raise PinError(f"screener candidates {len(rows)} != {EXPECTED_SOURCE_ROWS}")
    if report.get("candidates", {}).get("rows") != len(rows):
        raise PinError("screen report candidate count != re-derived candidates")
    map_a: dict[tuple, list[str]] = {}
    dup_a = 0
    for row in rows:
        key = (row["variant"], row["split"], row["rulebase_id"], row["qid"])
        if key in map_a:
            dup_a += 1
        map_a[key] = row["fields_cwa"]
    screened_root = hashlib.sha256()
    for row in rows:  # bind the screened set in screener order
        for field in row["fields_cwa"]:
            screened_root.update(field.encode("utf-8"))
            screened_root.update(b"\x1e")
    del rows

    # --- side 2: streaming re-derivation from the SHA-pinned source ---
    # (same file order and field construction as load_candidates; keeps the
    # main-file question id so pack items can be matched by rt-<official id>)
    map_b: dict[tuple, list[str]] = {}
    map_b_screen_key: dict[tuple, tuple] = {}
    dup_b = 0
    construction_mismatch = 0
    construction_missing = 0
    rb_question_count: dict[tuple, int] = {}
    rb_ids_seen: set[str] = set()
    for variant in PACK_VARIANTS:
        for split in SPLITS:
            path = EXTRACTED / "original" / variant / f"{split}.jsonl"
            for rb in iter_jsonl(path):
                ctx = rb["context"]
                rb_id = str(rb["id"])
                rb_ids_seen.add(rb_id)
                n_q = 0
                for q in rb["questions"]:
                    cwa_fields = ([ctx, CWA_INSTR + q["text"]]
                                  + screen_od.option_lines(CWA_CRITERIA))
                    meta = q.get("meta") or {}
                    qid_screen = str(meta.get("Qid") or q.get("id"))
                    key_screen = (variant, split, rb_id, qid_screen)
                    key_main = (variant, split, rb_id, str(q["id"]))
                    # construction identity vs the exact screened candidates
                    if key_screen not in map_a:
                        construction_missing += 1
                    elif map_a[key_screen] != cwa_fields:
                        construction_mismatch += 1
                    if key_main in map_b:
                        dup_b += 1
                    map_b[key_main] = cwa_fields
                    map_b_screen_key[key_main] = key_screen
                    n_q += 1
                rb_question_count[(variant, split, rb_id)] = n_q
    del map_a
    source_rows = len(map_b)

    # --- prover gate re-derivation (quarantine preservation) ---
    prover_stats = {"ok": 0, "ambiguous": 0, "cwa_mismatch_rulebases": 0,
                    "cwa_mismatch_questions": 0}
    quarantined: set[tuple] = set()
    for variant in PACK_VARIANTS:
        for split in SPLITS:
            meta_path = EXTRACTED / "original" / variant / f"meta-{split}.jsonl"
            for meta_row in iter_jsonl(meta_path):
                rb_id = str(meta_row["id"])
                r = prove(meta_row)
                if r.status == "ok":
                    prover_stats["ok"] += 1
                else:
                    prover_stats["ambiguous"] += 1
                if r.cwa_mismatch:
                    prover_stats["cwa_mismatch_rulebases"] += 1
                    prover_stats["cwa_mismatch_questions"] += r.cwa_mismatch
                if r.status != "ok" or r.cwa_mismatch > 0:
                    quarantined.add((variant, split, rb_id))

    # --- side 3: binary-bound pack items ---
    pack_keys: set[tuple] = set()
    pack_dup = 0
    bind_missing = 0
    bind_mismatch = 0
    id_prefix_ok = 0
    per_split = {}
    matched_root = hashlib.sha256()      # pack order
    matched_root_source = hashlib.sha256()  # same keys, source fields, same order
    total_pack_rows = 0
    for split in ("train", "val", "test"):
        items, items_sha = load_items(split)
        split_root = hashlib.sha256()
        n = 0
        for item in items:
            prov = item["provenance"]
            item_id = item["id"]
            if not item_id.startswith("rt-"):
                raise PinError(f"pack item id missing rt- prefix: {item_id!r}")
            id_prefix_ok += 1
            key_main = (prov["variant"], prov["official_split"],
                        str(prov["rulebase_id"]), item_id[len("rt-"):])
            if key_main in pack_keys:
                pack_dup += 1
            pack_keys.add(key_main)
            fields_item = pack_item_a1_fields(item, fmt)
            src = map_b.get(key_main)
            if src is None:
                bind_missing += 1
                continue
            if src != fields_item:
                bind_mismatch += 1
                continue
            digest = hashlib.sha256(
                "\x1e".join(fields_item).encode("utf-8")).digest()
            matched_root.update(digest)
            matched_root_source.update(
                hashlib.sha256("\x1e".join(src).encode("utf-8")).digest())
            split_root.update(digest)
            n += 1
        total_pack_rows += len(items)
        per_split[split] = {"rows": len(items), "matched": n,
                            "items_sha256": items_sha,
                            "fields_root_sha256": split_root.hexdigest()}

    # --- quarantine preservation proof ---
    excluded_keys = [k for k in map_b if k not in pack_keys]
    excluded_rbs = {(k[0], k[1], k[2]) for k in excluded_keys}
    excluded_rows = len(excluded_keys)
    leak = sum(1 for k in pack_keys if (k[0], k[1], k[2]) in quarantined)
    completeness_ok = (total_pack_rows == source_rows - excluded_rows)
    quarantine_ok = (excluded_rbs == quarantined
                     and len(quarantined) == EXPECTED_QUARANTINED_RULEBASES
                     and excluded_rows == EXPECTED_EXCLUDED_ROWS
                     and leak == 0 and completeness_ok
                     and total_pack_rows == EXPECTED_PACK_ROWS)

    chain_ok = (construction_mismatch == 0 and construction_missing == 0
                and dup_a == 0 and dup_b == 0 and bind_missing == 0
                and bind_mismatch == 0 and pack_dup == 0
                and id_prefix_ok == total_pack_rows
                and matched_root.hexdigest() == matched_root_source.hexdigest()
                and quarantine_ok and source_rows == EXPECTED_SOURCE_ROWS)

    out = {
        "schema": "nl1-ruletaker-final-hashlink-v1",
        "method": ("hash-link: screener A1 candidate fields "
                   "(screen_od.load_candidates construction, code byte-identical "
                   "since commit 9e46e92) re-derived from the SHA-pinned extracted "
                   "source and proven byte-for-byte equal to the A1 fields of every "
                   "binary-bound pack item, matched by (variant, official_split, "
                   "rulebase_id, rt-<official question id>); no OD re-screen needed "
                   "and none performed"),
        "screen_report_sha256": SCREEN_REPORT_SHA,
        "screen_controls_pass": report.get("controls_pass"),
        "screen_rows_flagged_direct": report.get("rows_flagged_direct"),
        "screen_candidates_rows": report.get("candidates", {}).get("rows"),
        "source_rows_derived": source_rows,
        "distinct_rulebase_ids": len(rb_ids_seen),
        "construction_identity_vs_screened_candidates": {
            "rows_compared": source_rows,
            "field_mismatches": construction_mismatch,
            "key_missing": construction_missing,
            "duplicate_keys": dup_a + dup_b},
        "pack_binding": {
            "rows": total_pack_rows, "matched": total_pack_rows - bind_missing - bind_mismatch,
            "field_mismatches": bind_mismatch, "key_missing": bind_missing,
            "duplicate_pack_keys": pack_dup, "rt_prefix_ok": id_prefix_ok,
            "per_split": per_split},
        "matched_fields_root_sha256_pack_order": matched_root.hexdigest(),
        "matched_fields_root_sha256_source_same_order": matched_root_source.hexdigest(),
        "matched_roots_equal": matched_root.hexdigest() == matched_root_source.hexdigest(),
        "screened_cwa_fields_root_sha256": screened_root.hexdigest(),
        "quarantine_preservation": {
            "prover_stats": prover_stats,
            "prover_quarantined_rulebases": len(quarantined),
            "excluded_rulebases": len(excluded_rbs),
            "excluded_rows": excluded_rows,
            "excluded_set_equals_prover_quarantine": excluded_rbs == quarantined,
            "pack_rulebase_leak_count": leak,
            "pack_rows": total_pack_rows,
            "completeness_pack_equals_source_minus_quarantined": completeness_ok,
            "ok": quarantine_ok},
        "all_ok": chain_ok,
    }
    path = write_evidence("hashlink.json", out)
    print(json.dumps({"evidence": str(path), "all_ok": chain_ok,
                      "construction_mismatch": construction_mismatch,
                      "bind_mismatch": bind_mismatch, "bind_missing": bind_missing,
                      "quarantine_ok": quarantine_ok}, indent=1))
    return 0 if chain_ok else 2


# ---------------------------------------------------------------------------
# scan — T4096 inflated lengths + guard-layer reject-yield
# ---------------------------------------------------------------------------
def row_inflated_len(item: dict, tok, fmt) -> int:
    """A1 valid length under the arm tokenizer (format_a1_row's formula,
    computed without raising so over-T rows are still measured)."""
    state_ids = tok.encode_text(fmt.state_text(item["state"]))
    instr_ids = tok.encode_text(str(item["question"]["instructions"]))
    opt_lens = [len(tok.encode_text(o["description"]))
                for o in fmt.options(item["question"])]
    return (1 + len(state_ids) + 1 + len(instr_ids) + 1
            + sum(n + 1 for n in opt_lens) + 1)


def cmd_scan(arm: str, split: str) -> int:
    fmt, fnl, tok, vocab_sha, role_image = load_arm(arm)
    items, items_sha = load_items(split)

    lengths = []
    crosscheck_n = 0
    crosscheck_bad = 0
    for idx, item in enumerate(items):
        n = row_inflated_len(item, tok, fmt)
        lengths.append(n)
        if idx < 200 and n <= T:  # formula cross-check vs the pinned producer
            _, valid_len = fnl.format_a1_row(item, tok, T)
            crosscheck_n += 1
            if valid_len != n:
                crosscheck_bad += 1
    stats = length_stats(lengths)
    ry = fnl.reject_yield(items, tok, T, k_max=K_MAX)

    out = {
        "schema": "nl1-ruletaker-final-scan-v1",
        "arm": arm, "split": split,
        "items_path": str(PACK_A / SPLIT_FILE[split]),
        "items_sha256": items_sha,
        "max_seq_len": T, "k_max": K_MAX,
        "tokenizer": arm_tokenizer_meta(arm, vocab_sha, role_image),
        "producer": {"native_commit": NATIVE_COMMIT,
                     "format_nl1_sha256": FMT_NL1_SHA, "format_sha256": FMT_SHA},
        "inflated_length": stats,
        "length_formula_crosscheck_vs_format_a1_row": {
            "rows_checked": crosscheck_n, "mismatches": crosscheck_bad},
        "reject_yield": ry,
    }
    path = write_evidence(f"scan-{arm}-{split}.json", out)
    print(json.dumps({"evidence": str(path), "arm": arm, "split": split,
                      "rows": stats["rows"], "max_len": stats["max"],
                      "gt4096": stats["gt4096"],
                      "accepted": ry["accepted"],
                      "rejection_yield": ry["rejection_yield"]}, indent=1))
    return 0


# ---------------------------------------------------------------------------
# build — strict binary pack into a fresh dir
# ---------------------------------------------------------------------------
def build_split_manifest(arm: str, split: str, meta: dict, items_sha: str,
                         vocab_sha: str, role_image: str,
                         files: dict) -> dict:
    """Per-split pack manifest. Deliberately tag-independent: the build tag
    lives in the output directory name only, so every file inside a split dir
    (including this manifest) is byte-identical across double builds."""
    return {
        "schema": "nl1-ruletaker-final-pack-manifest-v1",
        "arm": arm, "split": split,
        "rows": meta["num_examples"], "max_seq_len": T, "k_max": K_MAX,
        "pins": {"native_commit": NATIVE_COMMIT,
                 "format_nl1_sha256": FMT_NL1_SHA, "format_sha256": FMT_SHA,
                 "tokenizer": arm_tokenizer_meta(arm, vocab_sha, role_image)},
        "items": {"path": str(PACK_A / SPLIT_FILE[split]), "sha256": items_sha},
        "targets_source": "item.target (one-hot over K, zero-padded to k_max)",
        "outcomes_source": "item.outcome (label index)",
        "guard_intersection": meta.get("guard_intersection"),
        "a1_pool_required": meta.get("a1_pool_required"),
        "meta_summary": {"min_observed_len": meta["min_observed_len"],
                         "max_observed_len": meta["max_observed_len"],
                         "k_values": meta["k_values"],
                         "nl1_span_count": meta.get("nl1_span_count"),
                         "nl1_spans_sha256": meta.get("nl1_spans_sha256")},
        "files": files,
    }


def cmd_build(arm: str, tag: str, split: str) -> int:
    if tag not in ("a", "b"):
        raise PinError("build tag must be a or b")
    if split == "train":
        raise PinError(
            "unsharded train build forbidden under lead addendum "
            "RULETAKER-TRAIN-SHARDING-ADDENDUM-2026-12-27.md (SHA256 "
            "3595716f7823e640097057e8c0b0af6bdd86c2cc342aed734022dd963ad26a64): "
            "train exceeds the PLAN§6 768 MiB pack target at T=4096; use "
            "shard_build.py build-shard (train-shard-000/001) or build-fullref "
            "(evidence-only reference)")
    fmt, fnl, tok, vocab_sha, role_image = load_arm(arm)
    items, items_sha = load_items(split)

    targets = []
    outcomes = []
    for item in items:
        k = len(fmt.options(item["question"]))
        t = item["target"]
        o = item["outcome"]
        if len(t) != k or abs(sum(t) - 1.0) > 1e-9:
            raise PinError(f"item {item.get('id')}: bad target {t}")
        if not isinstance(o, int) or not (0 <= o < k):
            raise PinError(f"item {item.get('id')}: bad outcome {o}")
        if item["expected"] != item["labels"][o]:
            raise PinError(f"item {item.get('id')}: expected/outcome mismatch")
        targets.append(list(t))
        outcomes.append(o)

    out_dir = DATA / f"final-{arm}-build-{tag}" / split
    if out_dir.exists():
        raise PinError(f"output dir exists (fresh-dir rule): {out_dir}")

    meta = fnl.build_split(items, tok, T, split, out_dir,
                           targets=targets, outcomes=outcomes, k_max=K_MAX)
    written_vocab_sha = fnl.write_vocab_json(tok, out_dir)
    if written_vocab_sha != ARM_VOCAB_SHA[arm]:
        raise PinError(f"written vocab SHA {written_vocab_sha} != pinned")
    with open(out_dir / "meta.json", "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, ensure_ascii=False)

    files = {}
    for name in sorted(p.name for p in out_dir.iterdir() if p.is_file()):
        p = out_dir / name
        files[name] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
        os.chmod(p, 0o600)
    os.chmod(out_dir, 0o700)

    manifest = build_split_manifest(arm, split, meta, items_sha, vocab_sha,
                                    role_image, files)
    secure_write_text(out_dir / "manifest.json",
                      json.dumps(manifest, indent=1, sort_keys=True,
                                 ensure_ascii=False) + "\n")
    os.chmod(out_dir / "manifest.json", 0o600)
    print(json.dumps({"out_dir": str(out_dir), "arm": arm, "tag": tag,
                      "split": split, "rows": meta["num_examples"],
                      "len_range": [meta["min_observed_len"], meta["max_observed_len"]],
                      "files": {k: v["sha256"][:12] for k, v in files.items()}},
                     indent=1))
    return 0


def cmd_arm_manifest(arm: str, tag: str) -> int:
    """Per-arm manifest aggregating all split dirs of one build tag.

    Written only after every split dir exists; lists per-split file SHAs
    (including each split's manifest.json) so the arm package is fully
    SHA-bound. Aggregate-only.
    """
    if tag not in ("a", "b"):
        raise PinError("build tag must be a or b")
    fmt, fnl, tok, vocab_sha, role_image = load_arm(arm)
    root = DATA / f"final-{arm}-build-{tag}"
    if not root.is_dir():
        raise PinError(f"missing build dir {root}")
    splits = {}
    for split in ("train", "val", "test"):
        sdir = root / split
        if not sdir.is_dir():
            raise PinError(f"missing split dir {sdir}; build all splits first")
        mpath = sdir / "manifest.json"
        m = json.loads(mpath.read_text())
        if m["arm"] != arm or m["split"] != split:
            raise PinError(f"split manifest mismatch in {sdir}")
        files = {p.name: {"sha256": sha256_file(p), "bytes": p.stat().st_size}
                 for p in sorted(sdir.iterdir()) if p.is_file()}
        splits[split] = {"rows": m["rows"], "dir": str(sdir),
                         "items_sha256": m["items"]["sha256"],
                         "meta_summary": m["meta_summary"], "files": files}
    out = {
        "schema": "nl1-ruletaker-final-arm-manifest-v1",
        "arm": arm, "build_tag": tag, "build_dir": str(root),
        "max_seq_len": T, "k_max": K_MAX,
        "pins": {"native_commit": NATIVE_COMMIT,
                 "format_nl1_sha256": FMT_NL1_SHA, "format_sha256": FMT_SHA,
                 "tokenizer": arm_tokenizer_meta(arm, vocab_sha, role_image)},
        "splits": splits,
        "total_rows": sum(s["rows"] for s in splits.values()),
    }
    path = root / "manifest.json"
    if path.exists():
        raise PinError(f"arm manifest exists (fresh-write rule): {path}")
    secure_write_text(path, json.dumps(out, indent=1, sort_keys=True,
                                       ensure_ascii=False) + "\n")
    os.chmod(path, 0o600)
    print(json.dumps({"arm_manifest": str(path), "arm": arm, "tag": tag,
                      "total_rows": out["total_rows"]}, indent=1))
    return 0


# ---------------------------------------------------------------------------
# compare — double-build byte identity
# ---------------------------------------------------------------------------
def cmd_compare(arm: str) -> int:
    """Double-build byte identity over the pack artifacts (split dirs).

    Every file inside each split dir must be byte-identical between build-a
    and build-b (same file sets, same SHA256). The arm-level manifest.json is
    tag-specific build metadata (it records build_tag/build_dir) and is
    recorded per tag, not required identical.
    """
    dir_a = DATA / f"final-{arm}-build-a"
    dir_b = DATA / f"final-{arm}-build-b"
    if not dir_a.is_dir() or not dir_b.is_dir():
        raise PinError("both build dirs must exist before compare")
    per_file = {}
    all_identical = True
    for split in ("train", "val", "test"):
        sa, sb = dir_a / split, dir_b / split
        if not sa.is_dir() or not sb.is_dir():
            raise PinError(f"missing split dir for {arm}/{split}")
        files_a = sorted(p.name for p in sa.iterdir() if p.is_file())
        files_b = sorted(p.name for p in sb.iterdir() if p.is_file())
        if files_a != files_b:
            all_identical = False
        for name in sorted(set(files_a) | set(files_b)):
            pa, pb = sa / name, sb / name
            ha = sha256_file(pa) if pa.exists() else None
            hb = sha256_file(pb) if pb.exists() else None
            identical = ha is not None and ha == hb
            per_file[f"{split}/{name}"] = {"sha256_a": ha, "sha256_b": hb,
                                           "identical": identical}
            all_identical = all_identical and identical
    arm_manifest_shas = {}
    for tag, root in (("a", dir_a), ("b", dir_b)):
        mp = root / "manifest.json"
        arm_manifest_shas[tag] = sha256_file(mp) if mp.exists() else None
    out = {"schema": "nl1-ruletaker-final-double-build-v1", "arm": arm,
           "dir_a": str(dir_a), "dir_b": str(dir_b),
           "scope": "all files inside each split dir (pack artifacts); "
                    "arm-level manifest.json is tag-specific build metadata",
           "files_compared": len(per_file), "all_identical": all_identical,
           "arm_manifest_sha256_per_tag": arm_manifest_shas,
           "per_file": per_file}
    path = write_evidence(f"double-build-{arm}.json", out)
    print(json.dumps({"evidence": str(path), "arm": arm,
                      "files_compared": len(per_file),
                      "all_identical": all_identical}, indent=1))
    return 0 if all_identical else 2


def spotcheck_dir(arm: str, split: str, items: list[dict], items_sha: str,
                  out_dir: Path, fmt, fnl, tok) -> dict:
    """Aggregate-only binary-content spot check of one built split dir."""
    n = len(items)
    meta = json.loads((out_dir / "meta.json").read_text())
    t = meta["max_seq_len"]
    tokens_raw = (out_dir / f"{split}_tokens.bin").read_bytes()
    lens = struct.unpack(f"<{n}i", (out_dir / f"{split}_len.bin").read_bytes())
    ks = struct.unpack(f"<{n}i", (out_dir / f"{split}_k.bin").read_bytes())
    targets_raw = (out_dir / f"{split}_target.bin").read_bytes()
    outcomes = struct.unpack(f"<{n}i", (out_dir / f"{split}_outcome.bin").read_bytes())
    if len(tokens_raw) != n * t * 2:
        raise PinError(f"tokens.bin size {len(tokens_raw)} != {n * t * 2}")
    roles = fmt.build_option_roles(tok.vocab, K_MAX)
    cls_id, decide_id, pad_id = fmt.CLS_ID, roles["decide_id"], fmt.PAD_ID

    sample = sorted(set(range(min(50, n))) | set(range(0, n, 1000)) | {n - 1})
    checked = 0
    token_mismatch = layout_bad = len_bad = k_bad = target_bad = outcome_bad = 0
    for idx in sample:
        item = items[idx]
        ids, valid_len = fnl.format_a1_row(item, tok, t)
        row = struct.unpack_from(f"<{t}H", tokens_raw, idx * t * 2)
        checked += 1
        if list(row[:valid_len]) != ids[:valid_len] or any(row[valid_len:]):
            token_mismatch += 1
        if row[0] != cls_id or row[valid_len - 1] != decide_id:
            layout_bad += 1
        if lens[idx] != valid_len:
            len_bad += 1
        k = len(fmt.options(item["question"]))
        if ks[idx] != k:
            k_bad += 1
        trow = struct.unpack_from(f"<{K_MAX}f", targets_raw, idx * K_MAX * 4)
        expect_t = list(item["target"]) + [0.0] * (K_MAX - len(item["target"]))
        if list(trow) != expect_t:
            target_bad += 1
        if outcomes[idx] != item["outcome"]:
            outcome_bad += 1
    ok = (token_mismatch == 0 and layout_bad == 0 and len_bad == 0
          and k_bad == 0 and target_bad == 0 and outcome_bad == 0)
    return {"schema": "nl1-ruletaker-final-spotcheck-v1", "arm": arm,
            "split": split, "rows": n, "rows_checked": checked,
            "max_seq_len": t,
            "sample": "first 50 + every 1000th + last row (deterministic)",
            "token_row_mismatches": token_mismatch, "layout_violations": layout_bad,
            "len_mismatches": len_bad, "k_mismatches": k_bad,
            "target_mismatches": target_bad, "outcome_mismatches": outcome_bad,
            "items_sha256": items_sha, "ok": ok}


def cmd_spotcheck(arm: str, split: str, build_dir: Path | None = None) -> int:
    """Independent binary-content spot check of a built split (aggregate-only).

    For a deterministic sample of rows, re-encodes the item with the arm
    tokenizer and verifies the tokens.bin row byte-for-byte, plus len/k/
    target/outcome bins and the A1 layout invariants (CLS at 0, DECIDE at
    len-1, PAD tail). Emits counts and booleans only.
    """
    fmt, fnl, tok, vocab_sha, role_image = load_arm(arm)
    items, items_sha = load_items(split)
    out_dir = build_dir or (DATA / f"final-{arm}-build-a" / split)
    out = spotcheck_dir(arm, split, items, items_sha, out_dir, fmt, fnl, tok)
    if out["max_seq_len"] != T:
        raise PinError(f"spotcheck: build max_seq_len {out['max_seq_len']} != {T}")
    path = write_evidence(f"spotcheck-{arm}-{split}.json", out)
    print(json.dumps({"evidence": str(path), "arm": arm, "split": split,
                      "rows_checked": out["rows_checked"], "ok": out["ok"]},
                     indent=1))
    return 0 if out["ok"] else 2


# ---------------------------------------------------------------------------
# crosscheck — built len.bin / meta vs scan lengths
# ---------------------------------------------------------------------------
def cmd_crosscheck(arm: str, split: str) -> int:
    fmt, fnl, tok, vocab_sha, role_image = load_arm(arm)
    items, items_sha = load_items(split)
    scan_path = EVIDENCE / f"scan-{arm}-{split}.json"
    if not scan_path.exists():
        raise PinError("run scan first")
    scan = json.loads(scan_path.read_text())

    out_dir = DATA / f"final-{arm}-build-a" / split
    len_bin = out_dir / f"{split}_len.bin"
    if not len_bin.exists():
        raise PinError(f"missing {len_bin}")
    raw = len_bin.read_bytes()
    n = len(raw) // 4
    lens = list(struct.unpack(f"<{n}i", raw[: n * 4]))
    scanned = [row_inflated_len(it, tok, fmt) for it in items]
    meta = json.loads((out_dir / "meta.json").read_text())
    agree = (lens == scanned
             and meta["num_examples"] == len(items)
             and meta["max_observed_len"] == max(scanned)
             and meta["min_observed_len"] == min(scanned)
             and scan["inflated_length"]["max"] == max(scanned)
             and scan["reject_yield"]["accepted"] == len(items))
    out = {"schema": "nl1-ruletaker-final-crosscheck-v1", "arm": arm, "split": split,
           "len_bin_rows": n, "scan_rows": len(scanned),
           "len_bin_equals_scan": lens == scanned,
           "meta_max_observed_len": meta["max_observed_len"],
           "scan_max": max(scanned),
           "meta_min_observed_len": meta["min_observed_len"],
           "scan_min": min(scanned),
           "reject_yield_accepted": scan["reject_yield"]["accepted"],
           "all_rows_accepted": scan["reject_yield"]["accepted"] == len(items),
           "ok": agree}
    path = write_evidence(f"crosscheck-{arm}-{split}.json", out)
    print(json.dumps({"evidence": str(path), "ok": agree}, indent=1))
    return 0 if agree else 2


# ---------------------------------------------------------------------------
def main() -> int:
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify-pins")
    sub.add_parser("hashlink")
    p_scan = sub.add_parser("scan")
    p_scan.add_argument("--arm", required=True, choices=ARMS)
    p_scan.add_argument("--split", required=True, choices=("train", "val", "test"))
    p_build = sub.add_parser("build")
    p_build.add_argument("--arm", required=True, choices=ARMS)
    p_build.add_argument("--tag", required=True, choices=("a", "b"))
    p_build.add_argument("--split", required=True, choices=("train", "val", "test"))
    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--arm", required=True, choices=ARMS)
    p_am = sub.add_parser("arm-manifest")
    p_am.add_argument("--arm", required=True, choices=ARMS)
    p_am.add_argument("--tag", required=True, choices=("a", "b"))
    p_x = sub.add_parser("crosscheck")
    p_x.add_argument("--arm", required=True, choices=ARMS)
    p_x.add_argument("--split", required=True, choices=("train", "val", "test"))
    p_s = sub.add_parser("spotcheck")
    p_s.add_argument("--arm", required=True, choices=ARMS)
    p_s.add_argument("--split", required=True, choices=("train", "val", "test"))
    args = ap.parse_args()

    EVIDENCE.mkdir(parents=True, exist_ok=True)
    os.chmod(EVIDENCE, 0o700)

    if args.cmd == "verify-pins":
        return cmd_verify_pins()
    if args.cmd == "hashlink":
        return cmd_hashlink()
    if args.cmd == "scan":
        return cmd_scan(args.arm, args.split)
    if args.cmd == "build":
        return cmd_build(args.arm, args.tag, args.split)
    if args.cmd == "compare":
        return cmd_compare(args.arm)
    if args.cmd == "arm-manifest":
        return cmd_arm_manifest(args.arm, args.tag)
    if args.cmd == "crosscheck":
        return cmd_crosscheck(args.arm, args.split)
    if args.cmd == "spotcheck":
        return cmd_spotcheck(args.arm, args.split)
    return 2


if __name__ == "__main__":
    sys.exit(main())
