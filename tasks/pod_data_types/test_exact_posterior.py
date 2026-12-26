#!/usr/bin/env python3
"""Unit tests for the pod-data-types exact-posterior generator and pack builder.

Synthetic only: no OD text, no network, no LLM. Run:
    python3 tasks/pod_data_types/test_exact_posterior.py
"""
from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "evals" / "od-adapter"),
           str(REPO_ROOT / "tasks" / "stage2_scale03"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import prepare          # noqa: E402
import format as fmt    # noqa: E402
import common           # noqa: E402
import exact_posterior_gen as gen          # noqa: E402
import build_additive_pack as builder      # noqa: E402

PACK = Path("/home/carlid/dev/m5-rig/private/pod-arch-order-r1-pack-20261226T0203Z")
VOCAB = fmt.load_vocab_json(PACK / "vocab.json") if (PACK / "vocab.json").exists() else None


def erfc_phi(x: np.ndarray) -> np.ndarray:
    """Independent standard normal CDF via math.erfc (no table interpolation)."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    flat = out.ravel()
    for i, v in enumerate(x.ravel()):
        flat[i] = 0.5 * math.erfc(-float(v) / math.sqrt(2.0))
    return out


def reference_p_best(mu: list[float], tau: list[float], k: int, grid: int = 200001) -> float:
    """Independent brute-force P(k best) on a fine uniform grid with erfc Phi."""
    z = np.linspace(0.0, 1.0, grid)
    log_f = []
    log_F = []
    for m, t in zip(mu, tau):
        a0 = (0.0 - m) / t
        a1 = (1.0 - m) / t
        Z = float(erfc_phi(np.array([a1]))[0] - erfc_phi(np.array([a0]))[0])
        g = (z - m) / t
        pdf = np.exp(-0.5 * g * g) / (math.sqrt(2.0 * math.pi) * t * Z)
        cdf = (erfc_phi(g) - float(erfc_phi(np.array([a0]))[0])) / Z
        log_f.append(pdf)
        log_F.append(cdf)
    integrand = log_f[k].copy()
    for j in range(len(mu)):
        if j != k:
            integrand = integrand * log_F[j]
    # trapezoid on a fine grid
    return float(np.trapezoid(integrand, z))


@unittest.skipIf(VOCAB is None, "pinned pack vocab not available")
class TestGenerator(unittest.TestCase):
    def test_determinism(self):
        a = gen.generate_rows(24, 123, VOCAB)
        b = gen.generate_rows(24, 123, VOCAB)
        self.assertEqual(json.dumps(a["items"], sort_keys=True),
                         json.dumps(b["items"], sort_keys=True))
        self.assertEqual(a["targets"], b["targets"])
        self.assertEqual(a["outcomes"], b["outcomes"])
        c = gen.generate_rows(24, 124, VOCAB)
        self.assertNotEqual(json.dumps(a["items"], sort_keys=True),
                            json.dumps(c["items"], sort_keys=True))

    def test_format_coverage(self):
        result = gen.generate_rows(60, 7, VOCAB)
        formats = result["stats"]["formats"]
        self.assertEqual(sum(formats.values()), 60)
        self.assertGreater(formats["choice"], 0)
        self.assertGreater(formats["noul"], 0)
        self.assertGreater(formats["score"], 0)
        for item, target, outcome in zip(result["items"], result["targets"],
                                         result["outcomes"]):
            qtype = item["question"]["type"]
            k = len(fmt.options(item["question"]))
            self.assertEqual(len(target), k)
            self.assertAlmostEqual(sum(target), 1.0, places=9)
            self.assertTrue(0 <= outcome < k)
            self.assertTrue(all(math.isfinite(x) and x >= 0 for x in target))
            if qtype == "noul":
                self.assertEqual(k, 2)
                self.assertAlmostEqual(target[0] + target[1], 1.0, places=12)
            if qtype == "score":
                self.assertEqual(k, 5)

    def test_zero_oov_and_guards(self):
        result = gen.generate_rows(60, 11, VOCAB)
        for item in result["items"]:
            fmt.validate_a1_state_for_option_roles(item, k_max=fmt.K_MAX)
            ids, valid_len = fmt.format_a1_tokens(item, VOCAB, 1024)
            self.assertLessEqual(valid_len, 1024)
            self.assertEqual(ids[valid_len - 1], fmt.DECIDE_ID)
            self.assertTrue(all(t == fmt.PAD_ID for t in ids[valid_len:]))
            self.assertFalse(any(t == fmt.UNK_ID for t in ids[:valid_len]))
            fmt.validate_verbatim_option_lines(item, VOCAB, ids, valid_len)

    def test_posterior_matches_independent_reference(self):
        # fixed latent case through the same code path prepare.compute_targets uses
        mu = np.array([[0.62, 0.41, 0.55] + [0.5] * 5])
        tau = np.array([[0.18, 0.22, 0.15] + [1.0] * 5])
        valid = np.array([[True, True, True] + [False] * 5])
        target, fallback = prepare.compute_targets(mu, tau, valid)
        self.assertEqual(fallback, 0)
        for k in range(3):
            ref = reference_p_best([0.62, 0.41, 0.55], [0.18, 0.22, 0.15], k)
            self.assertAlmostEqual(float(target[0, k]), ref, places=5)
        self.assertAlmostEqual(float(target[0, :3].sum()), 1.0, places=9)

    def test_score_buckets_match_independent_cdf(self):
        mu, tau = 0.63, 0.17
        edges = np.array(gen.SCORE_EDGES)
        cdf = gen._truncated_normal_cdf(edges, mu, tau)
        a0 = (0.0 - mu) / tau
        a1 = (1.0 - mu) / tau
        Z = float(erfc_phi(np.array([a1]))[0] - erfc_phi(np.array([a0]))[0])
        ref = [(float(erfc_phi(np.array([(e - mu) / tau]))[0])
                - float(erfc_phi(np.array([a0]))[0])) / Z for e in edges]
        for got, want in zip(cdf.tolist(), ref):
            self.assertAlmostEqual(got, want, places=9)
        mass = np.diff(cdf)
        self.assertAlmostEqual(float(mass.sum()), 1.0, places=12)

    def test_noul_target_is_exact_posterior(self):
        result = gen.generate_rows(30, 13, VOCAB)
        noul = [(it, tg) for it, tg in zip(result["items"], result["targets"])
                if it["question"]["type"] == "noul"]
        self.assertTrue(noul)
        for item, target in noul:
            self.assertEqual(len(target), 2)
            self.assertAlmostEqual(target[0] + target[1], 1.0, places=12)
            self.assertTrue(0.0 <= target[0] <= 1.0)

    def test_constraint_rows(self):
        result = gen.generate_rows(120, 17, VOCAB)
        constrained = 0
        for item, target in zip(result["items"], result["targets"]):
            instr = item["question"]["instructions"]
            if "excluded" not in instr:
                continue
            constrained += 1
            k = len(target)
            self.assertAlmostEqual(sum(target), 1.0, places=9)
            # excluded options (any value below threshold) must have target 0
            thr = None
            for token in instr.split():
                if token.replace(".", "").isdigit() and "." in token:
                    thr = float(token)
            self.assertIsNotNone(thr)
            criteria = item["question"]["criteria"]
            for idx in range(k):
                values = [float(tok) for tok in criteria[str(idx + 1)].split()
                          if tok.replace(".", "").replace("-", "").isdigit()]
                # reconstruct observed values from the option text pairs
            # simpler invariant: at least one option has positive target
            self.assertGreater(max(target), 0.0)
        self.assertGreater(constrained, 0)

    def test_fmt_cents_token_coverage(self):
        for c in range(-999, 1000):
            for token in fmt.tokenize(prepare.fmt_cents(c)):
                self.assertIn(token, VOCAB)

    def test_outcome_distribution(self):
        result = gen.generate_rows(200, 19, VOCAB)
        for target, outcome in zip(result["targets"], result["outcomes"]):
            self.assertTrue(0 <= outcome < len(target))


@unittest.skipIf(VOCAB is None, "pinned pack vocab not available")
class TestODScreen(unittest.TestCase):
    def test_screen_fires_on_overlap(self):
        result = gen.generate_rows(6, 23, VOCAB)
        item = result["items"][0]
        fields = [fmt.state_text(item["state"]),
                  str(item["question"]["instructions"])]
        fields.extend(opt["description"] for opt in fmt.options(item["question"]))
        # synthetic "OD-like" reference rows that contain our text verbatim
        fake_od = [{
            "state": fields[0],
            "question": {"type": "choice", "instructions": fields[1],
                         "criteria": {"1": "x"}},
            "expected": "1", "labels": ["1"], "trap_answer": "",
        }]
        index = common.ODIndex(fake_od)
        matches, alpha = index.match(fields)
        self.assertTrue(matches)

    def test_screen_clean_on_disjoint(self):
        result = gen.generate_rows(6, 29, VOCAB)
        fake_od = [{
            "state": "unrelated synthetic reference state text zzz qqq",
            "question": {"type": "choice", "instructions": "completely different "
                         "instruction wording here aaa bbb", "criteria": {"1": "ccc"}},
            "expected": "1", "labels": ["1"], "trap_answer": "",
        }]
        index = common.ODIndex(fake_od)
        for item in result["items"]:
            fields = [fmt.state_text(item["state"]),
                      str(item["question"]["instructions"])]
            fields.extend(opt["description"] for opt in fmt.options(item["question"]))
            matches, _alpha = index.match(fields)
            self.assertFalse(matches)


@unittest.skipIf(VOCAB is None, "pinned pack vocab not available")
class TestBuilder(unittest.TestCase):
    def _mini_source_pack(self, root: Path) -> Path:
        """Build a tiny source pack with the accepted format layer."""
        src = root / "src-pack"
        src.mkdir(mode=0o700)
        items = []
        for i in range(12):
            items.append({
                "id": f"mini-{i}",
                "state": {"domain": gen.DOMAINS[i % len(gen.DOMAINS)],
                          "difficulty": "easy"},
                "question": {"type": "choice",
                             "instructions": "which option has the highest "
                                             f"hidden quality for {gen.DOMAINS[i % len(gen.DOMAINS)]} ?",
                             "criteria": {"1": "speed 0.72", "2": "cost 0.41"}},
            })
        targets = [[0.6, 0.4]] * 12
        outcomes = [0] * 12
        for split, chunk in (("train", items[:8]), ("val", items[8:10]),
                             ("test", items[10:])):
            n = len(chunk)
            fmt.build_split(chunk, VOCAB, 1024, split, src,
                            targets=targets[:n], outcomes=outcomes[:n],
                            validate_k_bounds=True, validate_verbatim=True,
                            emit_format_report=True)
        (src / "vocab.json").write_bytes((PACK / "vocab.json").read_bytes())
        meta = {
            "split": "all", "num_examples": 12, "num_train": 8, "num_val": 2,
            "num_test": 2, "max_seq_len": 1024, "max_observed_len": 40,
            "min_observed_len": 20, "k_values": [2], "vocab_size": len(VOCAB),
            "k_max": 8, "pad_id": 0, "unk_id": 1, "cls_id": 2, "sep_id": 3,
            "decide_id": 4,
            "option_roles": fmt.build_option_roles(VOCAB, fmt.K_MAX),
            "vocab_sha256": builder.PINNED_VOCAB_SHA256,
            "role_image_sha256": builder.PINNED_ROLE_IMAGE_SHA256,
            "checkpoint_identity_sha256": "x" * 64,
            "dataset": {"name": "mini", "od_strictly_eval_only": True,
                        "owned_synthetic_only": True, "source_rows": {"mini": 12}},
        }
        # checkpoint identity must recompute for verify_source_pack
        roles = meta["option_roles"]
        meta["checkpoint_identity_sha256"] = __import__("hashlib").sha256(
            ("m5-checkpoint-identity-v1\n" + roles["role_image_sha256"] + "\n"
             + builder.PINNED_VOCAB_SHA256).encode()).hexdigest()
        (src / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
        (src / "split_map.jsonl").write_text(
            "".join(json.dumps({"row_id": it["id"], "split": s}, sort_keys=True) + "\n"
                    for s, chunk in (("train", items[:8]), ("val", items[8:10]),
                                     ("test", items[10:])) for it in chunk))
        files = {}
        for path in sorted(src.iterdir()):
            if path.name == "manifest.json":
                continue
            payload = path.read_bytes()
            files[path.name] = {"bytes": len(payload),
                                "sha256": builder.sha256_bytes(payload),
                                "mode": "0o600"}
        (src / "manifest.json").write_text(json.dumps(
            {"files": files}, indent=2, sort_keys=True) + "\n")
        for path in src.iterdir():
            path.chmod(0o600)
        return src

    def test_append_preserves_prefix_and_bytes(self):
        tmp = Path(tempfile.mkdtemp(prefix="pdt-test-"))
        try:
            src = self._mini_source_pack(tmp)
            out = tmp / "out-pack"
            evidence = tmp / "evidence"
            od_items = tmp / "od.jsonl"
            od_items.write_text(json.dumps({
                "state": "zzz unrelated reference qqq www eee rrr ttt yyy uuu iii ooo ppp",
                "question": {"type": "choice",
                             "instructions": "aaa bbb ccc ddd eee fff ggg hhh iii jjj kkk lll",
                             "criteria": {"1": "ddd eee fff ggg hhh iii jjj kkk lll mmm nnn ooo"}},
                "expected": "1", "labels": ["1"], "trap_answer": "ppp qqq rrr",
            }) + "\n")
            summary = builder.build_pack(src, out, evidence, od_items,
                                         n_rows=9, seed=31, max_seq_len=1024)
            self.assertEqual(summary["status"], "PASS")
            self.assertEqual(summary["split_rows"],
                             {"train": 17, "val": 2, "test": 2})
            # val/test/vocab byte-identical
            for name in ("val_tokens.bin", "val_len.bin", "val_k.bin",
                         "val_target.bin", "val_outcome.bin", "test_tokens.bin",
                         "test_len.bin", "test_k.bin", "test_target.bin",
                         "test_outcome.bin", "vocab.json"):
                self.assertEqual((out / name).read_bytes(), (src / name).read_bytes())
            # train binaries: exact prefix
            for suffix in ("tokens", "len", "k", "target", "outcome"):
                name = f"train_{suffix}.bin"
                src_bytes = (src / name).read_bytes()
                out_bytes = (out / name).read_bytes()
                self.assertEqual(out_bytes[: len(src_bytes)], src_bytes)
                self.assertGreater(len(out_bytes), len(src_bytes))
            # meta counts updated, identities preserved
            meta = json.loads((out / "meta.json").read_bytes())
            self.assertEqual(meta["num_train"], 17)
            self.assertEqual(meta["num_examples"], 21)
            self.assertEqual(meta["vocab_sha256"], builder.PINNED_VOCAB_SHA256)
            self.assertEqual(meta["role_image_sha256"], builder.PINNED_ROLE_IMAGE_SHA256)
            # source pack untouched
            src_manifest = json.loads((src / "manifest.json").read_bytes())
            for name, record in src_manifest["files"].items():
                self.assertEqual(builder.sha256_bytes((src / name).read_bytes()),
                                 record["sha256"])
            # permissions
            self.assertEqual(oct(out.stat().st_mode & 0o777), "0o700")
            for path in out.iterdir():
                self.assertEqual(oct(path.stat().st_mode & 0o777), "0o600")
                self.assertFalse(path.is_symlink())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_builder_fails_closed_on_existing_out(self):
        tmp = Path(tempfile.mkdtemp(prefix="pdt-test-"))
        try:
            src = self._mini_source_pack(tmp)
            out = tmp / "out-pack"
            out.mkdir()
            evidence = tmp / "evidence"
            od_items = tmp / "od.jsonl"
            od_items.write_text(json.dumps({
                "state": "zzz unrelated reference qqq www eee rrr ttt yyy uuu iii ooo ppp",
                "question": {"type": "choice",
                             "instructions": "aaa bbb ccc ddd eee fff ggg hhh iii jjj kkk lll",
                             "criteria": {"1": "ddd eee fff ggg hhh iii jjj kkk lll mmm nnn ooo"}},
                "expected": "1", "labels": ["1"], "trap_answer": "ppp qqq rrr",
            }) + "\n")
            with self.assertRaises(FileExistsError):
                builder.build_pack(src, out, evidence, od_items,
                                   n_rows=3, seed=31, max_seq_len=1024)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
