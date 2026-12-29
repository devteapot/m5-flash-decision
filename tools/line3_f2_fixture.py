#!/usr/bin/env python3
"""line3_f2_fixture.py — materialize the F2 zeroed-trunk fixture + host
expected logprobs, run the double-precision / finite-difference replay, file
the fixture SHA/identity/tolerance proposal, materialize the F1 tiny pack,
and assemble the exact-argv GO packet proposal (lead directive 2026-12-29,
design ruling 96c7cd79… / CUDA-gate addendum febf4ec6…).

CPU-only: no GPU, no nvcc device compile, no device smoke, no submit, no
checkpoint eval. The real 927bd63f checkpoint is only SHA-256 hashed
(read-only pin verification), never loaded or run.

Pipeline (all outputs O_EXCL, 0600 files / 0700 dirs under --out-dir):
  1. verify every input pin fail-closed (ruling/addendum/review/checkpoint/
     review files, canonical items, OD source, filed packs/plans);
  2. F2: generate a tiny synthetic fixture (line3_synthetic_fixture CLI),
     build a tiny synthetic pack (line3_eval_pack.py --synthetic), build +
     run tools/lm_f2_host_reference.cpp (production headers) to materialize
     the zeroed-trunk checkpoint + host expected M5LPEMIT1 emission;
  3. independent Python float64 replay of the host expected logprobs +
     central finite-difference replay of the CE/softmax/head wiring;
  4. tolerance proposal from measured host float-vs-double gaps;
  5. F1: build a tiny real-arm pack (first N canonical rows) pinned to the
     real vocab/role, with exact argv + expected markers against the real
     927bd63f checkpoint (SHA-pinned, never run here);
  6. assemble GO-PACKET-PROPOSAL.json (all gates, pins, argv, expectations,
     open items) and print a summary with every artifact SHA-256.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
WORKTREE = TOOLS_DIR.parent
sys.path.insert(0, str(TOOLS_DIR))

import line3_eval_common as C  # sets sys.dont_write_bytecode=True

EVIDENCE = Path("/home/carlid/dev/m5-rig/private/pod-eval-line3-evidence")
PREP = EVIDENCE / "line3-eval-prep"
RV = Path("/home/carlid/dev/m5-rig/private/lead-line3-eval-review-v2")
CKPT_REVIEW = Path(
    "/home/carlid/dev/m5-rig/private/lead-line3-checkpoint-review-v1/REVIEW-RESULT.md")
CKPT = Path(
    "/home/carlid/dev/m5-rig/private/lead-line3-baseline-v1/"
    "line3-baseline-fp16-seed42.bin")
CANONICAL_ITEMS = Path("/home/carlid/dev/m5-od-realnl-eval-private/real_items.jsonl")

PIN_CANONICAL_ITEMS = "f2882f267eb2149c0cf40cec00bc1fb002fd2b9118953c9e5490514b678ab690"
PIN_FULL_LEN = "f0cc18ffe4e4f451b45ba623e0aaa87ac93b831e85d857fe3ff2413709876ddd"
PIN_CKPT = "5a2e58405065a1f80834c948d88ac8606bdf37fdf8ab72e690dca5c7c8360583"
PIN_CKPT_REVIEW_PREFIX = "3e692f64b357"
PIN_RULING = "96c7cd79d1c4005b3e318e3cfe20be883060f06f9c1ed426d8dc0151d3351b98"
PIN_CUDA_ADDENDUM = "febf4ec68bd306939edaf855d48a91c6e9fdc40892238a18cf16185d9617a858"
PIN_REVIEW_V2 = "b757592c85facca04e0e50f247ee65cd02baeec4762ab99cfd4e081e5b36a494"
PIN_CONFORMANCE = "1de97b3773b9f230761a1563f015470bcdd4d6b702016e1a33e73716f2ed6f1e"
PIN_ARGV_PLAN = "31a24db9c3f1411c2a46236ad96898b139338db5d7ae11d8da29bf46ee05dfc8"
PIN_CUDA_GATE_PREP = "bf8674925769f4efb695a6b7886e0d34176a82705f01c3479dca8901679384bd"
PIN_PROBE_REPORT_T1752 = "3f2464a3511e41c62ca5936ed471336d50a814bc3dd554b2983eb87e727e19dd"
PIN_PROBE_REPORT_T2048 = "767cd8ef973191b7ec6eb00e07b2053788cb3835da77520f6caa7647a96cff6d"

VOCAB_SHA = C.LINE3_VOCAB_SHA256
ROLE_SHA = C.LINE3_ROLE_IMAGE_SHA256
CKPT_IDENTITY = "db2c8b7dfee9ba63a0184a85353e2d2f36e9e7a5998274b51081fd53ffe95e02"
CKPT_PAYLOAD_SHA = "abc6fc522e25d61c7e76e25a7c053f06dbd3a6fe68a94ac13e5992286fdb0e2d"
NUM_PARAMS = 31540736


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise C.Line3EvalError(
            f"command failed rc={r.returncode}: {' '.join(map(str, cmd))}\n"
            f"stdout: {r.stdout[-800:]}\nstderr: {r.stderr[-800:]}")
    return r


def sha256_file(p: Path) -> str:
    return C.sha256_file(p)


def write_json_oxcl(path: Path, obj) -> str:
    return C.write_json_600_oxcl(path, obj)


def read_len_bin(p: Path) -> list[int]:
    b = p.read_bytes()
    return list(struct.unpack(f"<{len(b) // 4}i", b))


def read_tokens_bin(p: Path) -> list[int]:
    b = p.read_bytes()
    return list(struct.unpack(f"<{len(b) // 2}H", b))


# ---------------------------------------------------------------------------
# Deterministic fixture patterns (must mirror tools/lm_f2_host_reference.cpp)
# ---------------------------------------------------------------------------

def pat_emb_f32(tok: int, i: int) -> np.float32:
    return np.float32(np.float32((tok * 31 + i * 17) % 23 - 11) * np.float32(0.05))


def pat_ln_final_f32(i: int) -> np.float32:
    return np.float32(np.float32(0.5) + np.float32(0.01) * np.float32(i))


def pat_head_f32(i: int, v: int) -> np.float32:
    return np.float32(np.float32((i * 13 + v * 7) % 19 - 9) * np.float32(0.02))


# ---------------------------------------------------------------------------
# F2: synthetic fixture + pack + host reference helper
# ---------------------------------------------------------------------------

def build_f2(out: Path, args) -> dict:
    src = out / "f2_src"
    run([sys.executable, str(TOOLS_DIR / "line3_synthetic_fixture.py"),
         "--out-dir", str(src), "--items", str(args.rows),
         "--seed", str(args.seed)])
    items_path = src / "items.jsonl"
    vocab_path = src / "vocab.json"
    arm_meta_path = src / "arm_meta.json"

    pack = out / "f2_pack"
    pack_report = out / "f2_pack_report.json"
    run([sys.executable, str(TOOLS_DIR / "line3_eval_pack.py"),
         "--synthetic", "--items", str(items_path), "--vocab", str(vocab_path),
         "--arm-meta", str(arm_meta_path), "--word-level",
         "--eval-T", str(args.pack_t), "--out-dir", str(pack),
         "--report", str(pack_report)])

    meta = json.loads((pack / "meta.json").read_text())
    lens = read_len_bin(pack / "odreal_len.bin")
    tokens = read_tokens_bin(pack / "odreal_tokens.bin")
    rows = meta["num_examples"]
    T = meta["max_seq_len"]
    if rows != args.rows:
        raise C.Line3EvalError(f"f2 pack rows {rows} != {args.rows}")
    if max(lens) > T:
        raise C.Line3EvalError("f2 pack over-T row")

    # build + run the production-header host reference helper
    bindir = out / "bin"
    bindir.mkdir(mode=0o700)
    helper = bindir / "lm_f2_host_reference"
    run(["g++", "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror",
         f"-I{WORKTREE}", str(TOOLS_DIR / "lm_f2_host_reference.cpp"),
         "-o", str(helper)])
    ckpt_out = out / "f2_zeroed_trunk_checkpoint.bin"
    expected_out = out / "f2_expected_emission.bin"
    report_out = out / "f2_host_reference_report.json"
    r = run([str(helper), "--data", str(pack), "--split", "odreal",
             "--d-model", str(args.d_model), "--n-heads", str(args.n_heads),
             "--n-layers", str(args.n_layers), "--d-ff", str(args.d_ff),
             "--batch-size", str(rows), "--seed", str(args.seed),
             "--ckpt-out", str(ckpt_out), "--expected-out", str(expected_out),
             "--report-out", str(report_out)])
    helper_report = json.loads(report_out.read_text())
    return {
        "src_dir": str(src), "pack_dir": str(pack),
        "pack_report": str(pack_report), "meta": meta, "lens": lens,
        "tokens": tokens, "T": T, "rows": rows,
        "ckpt_out": str(ckpt_out), "expected_out": str(expected_out),
        "helper_report": helper_report, "helper_stdout": r.stdout,
        "helper_bin": str(helper),
    }


# ---------------------------------------------------------------------------
# Independent float64 replay + finite-difference replay (numpy)
# ---------------------------------------------------------------------------

def lse64(logits: np.ndarray) -> float:
    """Stable full-V log-sum-exp in float64 (independent implementation)."""
    mx = float(np.max(logits))
    return mx + float(np.log(np.sum(np.exp(logits - mx))))


def logits64(h: np.ndarray, W64: np.ndarray) -> np.ndarray:
    """logits[v] = sum_i h[i]*W[i,v] in float64 (independent of kernel order)."""
    return h @ W64


def host_H_row(x: np.ndarray, wln64: np.ndarray, d: int) -> np.ndarray:
    """Analytic zeroed-trunk final hidden state for one position (float64)."""
    ss = float(np.sum(x * x))
    rstd = 1.0 / np.sqrt(ss / d + 1e-6)
    return x * rstd * wln64


def fd_check_position(h: np.ndarray, W64: np.ndarray, label: int,
                      delta: float = 1e-3) -> tuple[float, float]:
    """Central finite-difference replay of the CE/softmax/head wiring at one
    position. Returns (max |fd - analytic| over logits, over hidden dims)."""
    d = h.shape[0]
    V = W64.shape[1]

    def ce_of(hv):
        lg = logits64(hv, W64)
        return lse64(lg) - float(lg[label])

    lg = logits64(h, W64)
    lse = lse64(lg)
    probs = np.exp(lg - lse)
    fd_logit_max = 0.0
    for v in range(V):
        lp_ = lg.copy(); lp_[v] += delta
        lm_ = lg.copy(); lm_[v] -= delta
        fd = (lse64(lp_) - lp_[label] - (lse64(lm_) - lm_[label])) / (2 * delta)
        analytic = probs[v] - (1.0 if v == label else 0.0)
        fd_logit_max = max(fd_logit_max, abs(fd - analytic))
    g = probs.copy(); g[label] -= 1.0
    fd_h_max = 0.0
    for i in range(d):
        hp = h.copy(); hp[i] += delta
        hm = h.copy(); hm[i] -= delta
        fd = (ce_of(hp) - ce_of(hm)) / (2 * delta)
        analytic = float(np.sum(g * W64[i, :]))
        fd_h_max = max(fd_h_max, abs(fd - analytic))
    return fd_logit_max, fd_h_max


def replay_f2(f2: dict, out: Path) -> dict:
    rep = f2["helper_report"]
    cfg = rep["config"]
    d, V, T, B = cfg["d_model"], cfg["vocab_size"], cfg["max_seq_len"], cfg["batch_size"]
    lay = rep["layout"]
    off_emb, off_lnfinal, off_head = (lay["off_tok_emb"], lay["off_ln_final"],
                                      lay["off_lm_head"])
    num_params = lay["num_params"]

    # payload from the materialized checkpoint (skip 92-byte header)
    raw = Path(f2["ckpt_out"]).read_bytes()
    if raw[:8] != b"M5CKPT1\x00":
        raise C.Line3EvalError("f2 checkpoint magic mismatch")
    payload_f32 = np.frombuffer(raw[92:], dtype="<f4")
    if payload_f32.size != num_params:
        raise C.Line3EvalError("f2 payload size mismatch")
    P = payload_f32.astype(np.float64)

    # --- independent pattern verification (float32-exact) ---
    emb = payload_f32[off_emb:off_emb + V * d].reshape(V, d)
    for tok in range(V):
        for i in range(d):
            if emb[tok, i] != pat_emb_f32(tok, i):
                raise C.Line3EvalError(f"emb pattern mismatch tok={tok} i={i}")
    wln = payload_f32[off_lnfinal:off_lnfinal + d]
    for i in range(d):
        if wln[i] != pat_ln_final_f32(i):
            raise C.Line3EvalError(f"ln_final pattern mismatch i={i}")
    W = payload_f32[off_head:off_head + d * V].reshape(d, V)
    for i in range(d):
        for v in range(V):
            if W[i, v] != pat_head_f32(i, v):
                raise C.Line3EvalError(f"head pattern mismatch i={i} v={v}")
    mask = np.ones(num_params, dtype=bool)
    mask[off_emb:off_emb + V * d] = False
    mask[off_lnfinal:off_lnfinal + d] = False
    mask[off_head:off_head + d * V] = False
    if np.any(payload_f32[mask] != 0.0):
        raise C.Line3EvalError("zeroed-trunk payload has nonzero trunk params")

    # --- float64 recomputation of H, logits, lse, CE, lp ---
    tokens = np.array(f2["tokens"], dtype=np.int64).reshape(B, T)
    lens = f2["lens"]
    emb64 = P[off_emb:off_emb + V * d].reshape(V, d)
    wln64 = P[off_lnfinal:off_lnfinal + d]
    W64 = P[off_head:off_head + d * V].reshape(d, V)

    def host_H(b, t):
        if t >= lens[b]:
            return np.zeros(d)
        return host_H_row(emb64[tokens[b, t]], wln64, d)

    positions = rep["positions"]
    max_abs = 0.0
    max_rel = 0.0
    replay_rows = []
    ce_sum64 = 0.0
    for rec in positions:
        b, t, label = rec["row"], rec["t"], rec["label"]
        if tokens[b, t + 1] != label:
            raise C.Line3EvalError("label mismatch vs pack tokens")
        h = host_H(b, t)
        logits = logits64(h, W64)
        lse = lse64(logits)
        ce = lse - float(logits[label])
        lp = -ce
        ce_sum64 += ce
        diff = abs(lp - rec["lp"])
        max_abs = max(max_abs, diff)
        denom = max(abs(lp), 1e-12)
        max_rel = max(max_rel, diff / denom)
        replay_rows.append({"row": b, "t": t, "label": label,
                            "lp_float64": lp, "lp_host_float": rec["lp"],
                            "abs_diff": diff})
    loss64 = ce_sum64 / len(positions)

    # --- central finite-difference replay of the CE/softmax/head wiring ---
    fd_logit_max = 0.0
    fd_h_max = 0.0
    delta = 1e-3
    for rec in positions[:8]:  # sample positions for the O(V*d) h-diff
        b, t, label = rec["row"], rec["t"], rec["label"]
        a, c = fd_check_position(host_H(b, t), W64, label, delta)
        fd_logit_max = max(fd_logit_max, a)
        fd_h_max = max(fd_h_max, c)

    replay = {
        "schema": "pod-eval-line3-f2-replay-v1",
        "payload_pattern_verified": True,
        "zeroed_trunk_verified": True,
        "positions": len(positions),
        "loss_float64": loss64,
        "loss_host_float": rep["expected_emission"]["loss"],
        "loss_ref_float": rep["expected_emission"]["ref_loss"],
        "max_abs_diff_lp_float_vs_float64": max_abs,
        "max_rel_diff_lp_float_vs_float64": max_rel,
        "finite_diff": {
            "delta": delta,
            "max_abs_diff_dCE_dlogit": fd_logit_max,
            "max_abs_diff_dCE_dh": fd_h_max,
            "positions_sampled": min(8, len(positions)),
        },
        "rows": replay_rows,
    }
    write_json_oxcl(out / "f2_replay_report.json", replay)
    return replay


def propose_tolerance(replay: dict) -> dict:
    e_abs = replay["max_abs_diff_lp_float_vs_float64"]
    e_rel = replay["max_rel_diff_lp_float_vs_float64"]
    # Ruling candidate starting point: rtol=1e-5 / atol=1e-6. Device adds
    # rsqrtf approximation (<=2 ulp) and -O3 --use_fast_math contraction on
    # top of the host float-vs-double gap; propose 20x headroom over the
    # measured host gap, floored at the ruling candidate.
    rtol = max(1e-5, 20.0 * e_rel)
    atol = max(1e-6, 20.0 * e_abs)
    return {
        "measured_host_float_vs_float64": {"max_abs": e_abs, "max_rel": e_rel},
        "device_extra_factors": ["rsqrtf approximate reciprocal sqrt (<=2 ulp)",
                                 "-O3 --use_fast_math float contraction",
                                 "fixed-order tree/matmul reductions"],
        "proposal": {"rtol": rtol, "atol": atol,
                     "basis": "max(ruling candidate 1e-5/1e-6, 20x measured "
                              "host float-vs-double gap)",
                     "status": "PROPOSAL - final tolerance pinned by lead at "
                               "the exact GO"},
    }


# ---------------------------------------------------------------------------
# F1: tiny real-arm pack + exact argv
# ---------------------------------------------------------------------------

def build_f1(out: Path, args) -> dict:
    C.require_sha(CANONICAL_ITEMS, PIN_CANONICAL_ITEMS, "canonical items")
    full_lens = read_len_bin(PREP / "pack-T1752" / "odreal_len.bin")
    n = args.f1_rows
    lens = full_lens[:n]
    maxlen = max(lens)
    T = 256 if maxlen <= 256 else ((maxlen + 63) // 64) * 64

    items_path = out / "f1_items.jsonl"
    with CANONICAL_ITEMS.open(encoding="utf-8") as src, \
            items_path.open("x", encoding="utf-8") as dst:
        for i, line in enumerate(src):
            if i >= n:
                break
            dst.write(line)
    os.chmod(items_path, 0o600)
    items_sha = sha256_file(items_path)

    pack = out / "f1_pack"
    report = out / "f1_pack_report.json"
    run([sys.executable, str(TOOLS_DIR / "line3_eval_pack.py"),
         "--eval-T", str(T), "--items", str(items_path),
         "--items-sha256", items_sha, "--source", str(C.OD_SOURCE_PATH),
         "--out-dir", str(pack), "--report", str(report)])
    rep = json.loads(report.read_text())
    meta = json.loads((pack / "meta.json").read_text())
    if rep["rows"] != n:
        raise C.Line3EvalError("f1 pack row count mismatch")
    if meta["vocab_sha256"] != VOCAB_SHA or meta["role_image_sha256"] != ROLE_SHA:
        raise C.Line3EvalError("f1 pack not bound to the real Line-3 arm")
    P = rep["predicted_positions"]
    nbytes = rep["expected_emission_bytes_derived"]
    if nbytes != 17 + 12 * P:
        raise C.Line3EvalError("f1 emission bytes formula mismatch")
    if P != sum(l - 1 for l in lens):
        raise C.Line3EvalError("f1 positions mismatch vs len.bin")
    return {"pack_dir": str(pack), "report": rep, "report_path": str(report),
            "meta": meta, "T": T, "rows": n, "lens": lens, "positions": P,
            "bytes": nbytes, "items_sha": items_sha, "items_path": str(items_path)}


# ---------------------------------------------------------------------------
# GO packet assembly
# ---------------------------------------------------------------------------

def arch_argv(d, h, l, ff):
    return f"--d-model {d} --n-heads {h} --n-layers {l} --d-ff {ff}"


def assemble_go_packet(out: Path, args, f2: dict, replay: dict, tol: dict,
                       f1: dict, pins: dict) -> dict:
    frep = f2["helper_report"]
    f2meta = f2["meta"]
    f1rep = f1["report"]
    V = "--expect-vocab-sha"; R = "--expect-role-sha"
    packet = {
        "schema": "pod-eval-line3-go-packet-proposal-v1",
        "status": ("PROPOSAL - DO NOT SUBMIT. No GPU/nvcc device compile/"
                   "device smoke/pad probe/official eval/submit is authorized. "
                   "All device gates execute only under a separate exact lead GO."),
        "producer_head": pins["head"],
        "authority": {"cpu_only": True, "gpu_used": False, "modal_used": False,
                      "modal_spend": 0.0, "submit_authorized": False,
                      "official_eval_authorized": False, "od_eval_only": True,
                      "raw_od_written": False, "promotion": False,
                      "score_py_sha256": C.SCORE_PY_SHA256},
        "authority_pins": {
            "design_ruling_96c7cd79": pins["ruling"],
            "cuda_gate_addendum_febf4ec6": pins["cuda_addendum"],
            "review_b757592c": pins["review_v2"],
            "checkpoint_review_3e692f64": pins["ckpt_review"],
            "conformance_1de97b37": pins["conformance"],
            "argv_plan_31a24db9": pins["argv_plan"],
            "cuda_gate_prep_bf867492": pins["cuda_gate_prep"],
        },
        "input_pins": pins,
        "gates_in_order": [
            {"gate": "G0 checkpoint identity (927bd63f)",
             "status": "PASS per independent review 3e692f64… (re-verify at GO HEAD)",
             "checkpoint": {"path": str(CKPT), "sha256": PIN_CKPT,
                            "bytes": 126163036, "mode": "0600",
                            "header_identity": CKPT_IDENTITY,
                            "num_params": NUM_PARAMS,
                            "payload_sha256": CKPT_PAYLOAD_SHA,
                            "identity_formula": "sha256('m5-checkpoint-identity-v1\\n'+role_sha+'\\n'+vocab_sha)",
                            "vocab_sha256": VOCAB_SHA, "role_sha256": ROLE_SHA,
                            "local_remote_sha_equality": "verified by review (runner markers)"},
             "run_markers": {"exit": 0, "num_steps": 3000, "provider": "colab",
                             "gpu": "T4", "commit": "e014d34…", "seed": 42,
                             "val_lm_nll": 4.801731, "val_lm_ppl": 121.720907,
                             "val_predicted": 855191,
                             "session_stopped": "server evidence per review §5"}},
            {"gate": "G1 nvcc sm_75 target compile (R6 model.cu + lm_gold_eval)",
             "status": "NOT RUN - authorized only at GO",
             "build_command_T4": ("cmake -B build -S . -DCMAKE_BUILD_TYPE=Release "
                                  "-DCMAKE_CUDA_ARCHITECTURES=75 && cmake --build build -j$(nproc)"),
             "source_pins": "see CUDA-GATE-PREP.json bf867492… input_pins",
             "pass_condition": "compile succeeds for sm_75; binary ./build/lm_gold_eval present"},
            {"gate": "G2a F1 real-checkpoint format + determinism",
             "status": "pack materialized; device run NOT AUTHORIZED",
             "tiny_pack": {"dir": f1["pack_dir"], "rows": f1["rows"],
                           "eval_T": f1["T"], "lens": f1["lens"],
                           "items_sha256": f1["items_sha"],
                           "file_sha256": f1rep["file_sha256"],
                           "report_sha256": sha256_file(Path(f1["report_path"]))},
             "checkpoint": {"sha256": PIN_CKPT, "identity": CKPT_IDENTITY},
             "exact_argv_direct_binary": (
                 f"./build/lm_gold_eval --data <STAGED_4_FILES_f1_pack> --split odreal "
                 f"--checkpoint {CKPT} --out emission.bin {arch_argv(512,16,4,2048)} "
                 f"--compute-dtype fp32 --seed <LEAD-GO:seed> --batch-size 1 "
                 f"--max-rows 0 --max-seconds <LEAD-GO:max-seconds> "
                 f"{V} {VOCAB_SHA} {R} {ROLE_SHA} --expect-unk 1 "
                 f"--expect-rows {f1['rows']}"),
             "exact_argv_colab_wrapper": (
                 f"python3 colab_run.py --gpu T4 --time-budget <LEAD-GO:pool-cap-s> "
                 f"--lm-gold-eval --split odreal --checkpoint <LEAD-GO:local-ckpt-path> "
                 f"{arch_argv(512,16,4,2048)} --seed <LEAD-GO:seed> "
                 f"--compute-dtype fp32 --batch-size 1 --max-rows 0 "
                 f"--max-seconds <LEAD-GO:max-seconds> --emit-out emission.bin "
                 f"--emit-out-local <EVAL-EVIDENCE-DIR>/f1-emission.bin "
                 f"{V} {VOCAB_SHA} {R} {ROLE_SHA} --expect-unk 1 "
                 f"--expect-rows {f1['rows']}"),
             "expected_markers": {
                 "lm_meta": (f"vocab_size=16645 max_seq_len={f1['T']} k_max=8 pad=0 "
                             "unk=1 sep=3 decide=4 lm_mode_required=1"),
                 "model": (f"d_model=512 n_heads=16 n_layers=4 d_ff=2048 "
                           f"params={NUM_PARAMS} device=<gpu> lm_mode=1"),
                 "checkpoint_identity": CKPT_IDENTITY,
                 "EMIT_OK": (f"rows={f1['rows']} positions={f1['positions']} "
                             f"bytes={f1['bytes']} sha256=<as-computed>")},
             "determinism": "re-run with identical argv must produce a bit-identical emission SHA-256",
             "format_checks": ["M5LPEMIT1 magic", "u64-LE count",
                               "12-byte LE records [i32 row,i32 t,f32 lp]",
                               "strictly ascending (row,t)", "bytes = 17+12*count",
                               "finite logprobs", "EMIT_OK + EMIT_DONE"]},
            {"gate": "G2b F2 synthetic known-answer correctness",
             "status": "fixture + host expected logprobs materialized; device run NOT AUTHORIZED",
             "fixture": {
                 "pack_dir": f2["pack_dir"], "pack_report_sha256": sha256_file(Path(f2["pack_report"])),
                 "pack_meta": {"vocab_sha256": f2meta["vocab_sha256"],
                               "role_image_sha256": f2meta["role_image_sha256"],
                               "vocab_size": f2meta["vocab_size"],
                               "max_seq_len": f2["T"], "rows": f2["rows"]},
                 "checkpoint": {"path": f2["ckpt_out"],
                                "sha256": frep["checkpoint"]["sha256"],
                                "identity": frep["checkpoint"]["identity"],
                                "num_params": frep["checkpoint"]["num_params"],
                                "construction": "zeroed trunk + patterned tok_emb/ln_final/lm_head (patterns in f2_host_reference_report.json)"},
                 "expected_emission": {"path": f2["expected_out"],
                                       "sha256": frep["expected_emission"]["sha256"],
                                       "bytes": frep["expected_emission"]["bytes"],
                                       "positions": frep["expected_emission"]["positions"],
                                       "loss": frep["expected_emission"]["loss"]},
                 "host_reference_report": "f2_host_reference_report.json"},
             "exact_argv_direct_binary": (
                 f"./build/lm_gold_eval --data <STAGED_4_FILES_f2_pack> --split odreal "
                 f"--checkpoint {f2['ckpt_out']} --out emission.bin "
                 f"{arch_argv(args.d_model, args.n_heads, args.n_layers, args.d_ff)} "
                 f"--compute-dtype fp32 --seed <LEAD-GO:seed> --batch-size {f2['rows']} "
                 f"--max-rows 0 --max-seconds <LEAD-GO:max-seconds> "
                 f"{V} {f2meta['vocab_sha256']} {R} {f2meta['role_image_sha256']} "
                 f"--expect-unk 1 --expect-rows {f2['rows']}"),
             "expected_comparison": ("device emission vs f2_expected_emission.bin: "
                                     "bit-exact M5LPEMIT1 format (magic/count/ascending/"
                                     "bytes=17+12*count) and per-record lp within the "
                                     "GO-pinned tolerance; lp=-CE negation and position "
                                     "ordering verified"),
             "host_expected_logprobs": "f2_host_reference_report.json positions[] (production lm_head primitives on analytic zeroed-trunk H)",
             "replay": {"report": "f2_replay_report.json",
                        "max_abs_diff_lp_float_vs_float64": replay["max_abs_diff_lp_float_vs_float64"],
                        "max_rel_diff_lp_float_vs_float64": replay["max_rel_diff_lp_float_vs_float64"],
                        "finite_diff": replay["finite_diff"]},
             "tolerance_proposal": tol,
             "device_H_equality": ("remains a smoke gate: device lnfinal rows at "
                                   "predicted positions must equal the host-analytic H "
                                   "within the same tolerance (zeroed-trunk claim "
                                   "verified at kernel level, proven on device here)")},
            {"gate": "G3 pad probe (T_low=1752 vs T_high=2048 primary)",
             "status": "both arm packs materialized; device run NOT AUTHORIZED",
             "reference": "DESIGN-RULING-96c7cd79-CONFORMANCE.json 1de97b37…",
             "arms": {"T_low_1752": {"pack_report_sha256": PIN_PROBE_REPORT_T1752},
                      "T_high_2048": {"pack_report_sha256": PIN_PROBE_REPORT_T2048}},
             "expected": {"rows": 116, "positions": 106521, "bytes": 1278269,
                          "comparator": "record-wise bit-identity after original-row-index remap; byte-identical emissions expected"}},
            {"gate": "G4 official eval + scoring (separate exact GO)",
             "status": "argv filed in eval_argv_plan.json 31a24db9…; NOT AUTHORIZED",
             "reference": "eval_argv_plan.json argv_plan section",
             "label": "LINE3_T1752_EXTRAPOLATION_DISCLOSED"}],
        "open_items_for_GO": [
            "eval seed (proposal: 42, matching training and Line-2)",
            "--max-seconds driver cap and Colab pool time-budget",
            "F2 final numerical tolerance (proposal in G2b; ruling candidate rtol=1e-5/atol=1e-6)",
            "F2 fixture SHA + synthetic checkpoint identity binding confirmation at GO HEAD",
            "F1 re-run determinism check execution",
            "re-verify every pin at the GO HEAD (source/build/fixture/pack SHAs)",
            "device-H equality check execution at smoke (G2b)"],
        "not_authorized": ["checkpoint collection (done by lead; review 3e692f64…)",
                           "nvcc device compile", "device smoke", "pad probe",
                           "official eval", "GPU/Modal/pool submit", "training",
                           "promotion", "merge"],
        "raw_od_text_ids_prompts_option_text_or_token_strings_in_packet": False,
    }
    write_json_oxcl(out / "GO-PACKET-PROPOSAL.json", packet)
    return packet


# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--pack-t", type=int, default=256)
    ap.add_argument("--d-model", type=int, default=16)
    ap.add_argument("--n-heads", type=int, default=2)
    ap.add_argument("--n-layers", type=int, default=3)
    ap.add_argument("--d-ff", type=int, default=32)
    ap.add_argument("--f1-rows", type=int, default=8)
    args = ap.parse_args(argv)

    out = Path(args.out_dir)
    if out.exists():
        raise C.Line3EvalError(f"out_dir exists (O_EXCL): {out}")
    out.mkdir(parents=True, mode=0o700)

    # --- fail-closed input pin verification ---
    head = subprocess.run(["git", "-C", str(WORKTREE), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    pins = {"head": head}
    C.require_sha(CANONICAL_ITEMS, PIN_CANONICAL_ITEMS, "canonical items")
    C.require_sha(C.OD_SOURCE_PATH, C.OD_SOURCE_SHA256, "OD source")
    C.require_sha(PREP / "pack-T1752" / "odreal_len.bin", PIN_FULL_LEN, "full len.bin")
    C.require_sha(CKPT, PIN_CKPT, "927bd63f checkpoint")
    ckpt_review_sha = C.sha256_file(CKPT_REVIEW)
    if not ckpt_review_sha.startswith(PIN_CKPT_REVIEW_PREFIX):
        raise C.Line3EvalError("checkpoint review SHA prefix mismatch")
    pins["ckpt_review"] = ckpt_review_sha
    C.require_sha(RV / "ADDENDUM-PROBE-AND-DEVICE-SMOKE.md", PIN_RULING, "ruling")
    C.require_sha(RV / "ADDENDUM-CUDA-GATE.md", PIN_CUDA_ADDENDUM, "cuda addendum")
    C.require_sha(RV / "REVIEW-RESULT.md", PIN_REVIEW_V2, "review v2")
    C.require_sha(PREP / "DESIGN-RULING-96c7cd79-CONFORMANCE.json", PIN_CONFORMANCE, "conformance")
    C.require_sha(PREP / "eval_argv_plan.json", PIN_ARGV_PLAN, "argv plan")
    C.require_sha(PREP / "CUDA-GATE-PREP.json", PIN_CUDA_GATE_PREP, "cuda gate prep")
    C.require_sha(PREP / "probe_pack_report_T1752.json", PIN_PROBE_REPORT_T1752, "probe T1752")
    C.require_sha(PREP / "probe_pack_report_T2048.json", PIN_PROBE_REPORT_T2048, "probe T2048")
    C.require_sha(C.SCORE_PY_PATH, C.SCORE_PY_SHA256, "score.py (pre)")
    pins.update({"ruling": PIN_RULING, "cuda_addendum": PIN_CUDA_ADDENDUM,
                 "review_v2": PIN_REVIEW_V2, "conformance": PIN_CONFORMANCE,
                 "argv_plan": PIN_ARGV_PLAN, "cuda_gate_prep": PIN_CUDA_GATE_PREP,
                 "ckpt": PIN_CKPT, "canonical_items": PIN_CANONICAL_ITEMS,
                 "od_source": C.OD_SOURCE_SHA256, "full_len_bin": PIN_FULL_LEN,
                 "probe_report_T1752": PIN_PROBE_REPORT_T1752,
                 "probe_report_T2048": PIN_PROBE_REPORT_T2048,
                 "score_py": C.SCORE_PY_SHA256})

    f2 = build_f2(out, args)
    replay = replay_f2(f2, out)
    tol = propose_tolerance(replay)
    f1 = build_f1(out, args)
    packet = assemble_go_packet(out, args, f2, replay, tol, f1, pins)

    C.require_sha(C.SCORE_PY_PATH, C.SCORE_PY_SHA256, "score.py (post)")

    summary = {
        "out_dir": str(out),
        "head": head,
        "f2_checkpoint_sha256": f2["helper_report"]["checkpoint"]["sha256"],
        "f2_checkpoint_identity": f2["helper_report"]["checkpoint"]["identity"],
        "f2_expected_emission_sha256": f2["helper_report"]["expected_emission"]["sha256"],
        "f2_positions": f2["helper_report"]["expected_emission"]["positions"],
        "f2_pack_report_sha256": sha256_file(Path(f2["pack_report"])),
        "f2_replay_report_sha256": sha256_file(out / "f2_replay_report.json"),
        "f2_max_rel_diff_float_vs_float64": replay["max_rel_diff_lp_float_vs_float64"],
        "tolerance_proposal": tol["proposal"],
        "f1_pack_report_sha256": sha256_file(Path(f1["report_path"])),
        "f1_positions": f1["positions"], "f1_bytes": f1["bytes"], "f1_T": f1["T"],
        "go_packet_sha256": sha256_file(out / "GO-PACKET-PROPOSAL.json"),
        "verdict": "PASS__F2_FIXTURE_AND_GO_PACKET_PROPOSAL_FILED_CPU_ONLY",
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
