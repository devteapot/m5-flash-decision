#!/usr/bin/env python3
"""Synthetic-only tests for evals/od-measure/od_readout_probe.py.

No real OD or external rows, IDs, prose, or token strings are used here; all
fixtures are invented synthetic items. Run:
    python3 evals/od-measure/test_od_readout_probe.py
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import od_readout_probe as probe  # noqa: E402


def synthetic_vocab(extra_tokens=()):
    vocab = {tok: i for i, tok in enumerate(probe.fmt.SPECIAL_TOKENS)}
    for tok in extra_tokens:
        if tok not in vocab:
            vocab[tok] = len(vocab)
    return vocab


def write_jsonl(path: Path, rows) -> str:
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_item(qtype="choice", state="the door is open", instructions="pick one",
              criteria=None, item_id="synthetic-1"):
    if criteria is None:
        criteria = {"a": "alpha", "b": "beta"}
    return {
        "id": item_id,
        "state": state,
        "question": {"type": qtype, "instructions": instructions,
                     "criteria": criteria},
        "labels": list(criteria) if isinstance(criteria, dict) else
                  [str(i) for i in range(len(criteria))],
        "expected": (list(criteria)[0] if isinstance(criteria, dict)
                     else "0"),
    }


class TestParams(unittest.TestCase):
    def test_baseline_replica_matches_pinned_count(self):
        self.assertEqual(probe.compute_num_params(16384, 128, 4, 512, 8)["num_params"],
                         3017856)

    def test_hand_computed_configs(self):
        # V=256 d=128 L=4 ff=512 k=8: 32768 + 902144 + 128 + 1024 + 256 + 17152
        self.assertEqual(probe.compute_num_params(256, 128, 4, 512, 8)["num_params"],
                         953472)
        # C1-wide d=256 L=4 ff=1024 k=8 (hand-computed 7,837,952)
        self.assertEqual(probe.compute_num_params(16384, 256, 4, 1024, 8)["num_params"],
                         7837952)

    def test_tok_emb_share(self):
        r = probe.compute_num_params(16384, 128, 4, 512, 8)
        self.assertAlmostEqual(r["tok_emb_share"], 2097152 / 3017856)
        self.assertEqual(r["non_embedding_params"], 3017856 - 2097152)

    def test_init_valid_mirrors_cuda_constraints(self):
        self.assertTrue(probe.init_valid(128, 4, 8, 16384))
        self.assertTrue(probe.init_valid(256, 8, 8, 16384))
        self.assertFalse(probe.init_valid(128, 3, 8, 16384))   # d % heads != 0
        self.assertFalse(probe.init_valid(130, 2, 8, 16384))   # odd head dim
        self.assertFalse(probe.init_valid(128, 4, 17, 16384))   # k_max > 16
        self.assertFalse(probe.init_valid(128, 4, 8, 70000))   # V > 65536
        self.assertFalse(probe.init_valid(5000, 4, 8, 16384))   # d > 4096

    def test_cmd_params_emits_validated_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "params.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = probe.main(["params", "--out", str(out)])
            self.assertEqual(rc, 0)
            result = json.loads(out.read_text())
            self.assertEqual(result["baseline_replica_check"], "PASS")
            names = [c["config"] for c in result["configs"]]
            self.assertEqual(names[0], "baseline")
            self.assertTrue(all(c["init_valid"] for c in result["configs"]))
            probe.assert_aggregate_only(result)


class TestHelpers(unittest.TestCase):
    def test_numeric_spelling_mirror(self):
        self.assertTrue(probe.numeric_spelling("42"))
        self.assertTrue(probe.numeric_spelling("0"))
        self.assertTrue(probe.numeric_spelling("-"))
        self.assertTrue(probe.numeric_spelling("."))
        self.assertFalse(probe.numeric_spelling(""))
        self.assertFalse(probe.numeric_spelling("4a"))
        self.assertFalse(probe.numeric_spelling("true"))
        self.assertFalse(probe.numeric_spelling("³"))  # non-ASCII digit

    def test_a1_original_len_hand_computed(self):
        item = make_item(state="aa bb", instructions="cc",
                         criteria={"a": "dd", "b": "ee ff"})
        # state tokens: aa, bb (2); instr: cc (1); options: "a: dd" -> a,:,dd (3),
        # "b: ee ff" -> b,:,ee,ff (4); specials: CLS + 2 SEP + K SEP + DECIDE = 5
        # original_len = 1(CLS) + 2 + 1(SEP) + 1 + 1(SEP) + (3+1) + (4+1) + 1(DECIDE) = 16
        self.assertEqual(probe.a1_original_len(item), 16)

    def test_feasible_subset_categories(self):
        ok, reason = probe.feasible_subset(make_item())
        self.assertTrue(ok)
        self.assertIsNone(reason)
        # K out of range
        many = {str(i): "x" for i in range(9)}
        ok, reason = probe.feasible_subset(make_item(criteria=many))
        self.assertFalse(ok)
        self.assertEqual(reason, "k_out_of_range")
        # over-T: huge state
        ok, reason = probe.feasible_subset(
            make_item(state=" ".join(["word"] * 2000)))
        self.assertFalse(ok)
        self.assertEqual(reason, "over_t1024")
        # role guard: option-like pre-SEP state prose
        ok, reason = probe.feasible_subset(
            make_item(state="option 1 : value"))
        self.assertFalse(ok)
        self.assertEqual(reason, "role_guard")

    def test_aggregate_only_validator(self):
        probe.assert_aggregate_only({
            "rows": {"choice": {"occurrences": 5, "occurrence_oov": 0.25}},
            "od_jsonl_sha256": "a" * 64,
            "code_commit": "b" * 40,
            "full": {"exclusions": {"over_t1024": None}},
            "curve": [{"V_target": 16384, "note": None}],
            "K_distribution": {"2": 5, "3+": 0}})
        with self.assertRaises(ValueError):
            probe.assert_aggregate_only({"occurrences": "secret-token-string"})
        with self.assertRaises(ValueError):
            probe.assert_aggregate_only({"secretkey": 1})
        with self.assertRaises(ValueError):
            probe.assert_aggregate_only({"bad key!": 1})


class TestOovPoolCover(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.rows = [
            make_item("choice", state="red door", instructions="pick",
                      criteria={"a": "alpha 1", "b": "beta"}, item_id="s1"),
            make_item("noul", state="blue wall", instructions="judge",
                      criteria={"true": "is true", "false": "is false"},
                      item_id="s2"),
            make_item("score", state="green tree", instructions="rate",
                      criteria=["low 2", "mid", "high 3"], item_id="s3"),
        ]
        # noul labels convention: labels must be ["no","yes"] per pinned scorer;
        # probe does not read labels, so synthetic labels are fine here.
        self.jsonl = self.dir / "rows.jsonl"
        self.sha = write_jsonl(self.jsonl, self.rows)
        self._orig_sha = probe.OD_JSONL_SHA256
        probe.OD_JSONL_SHA256 = self.sha
        self._orig_cell = probe.SMALL_CELL
        probe.SMALL_CELL = 1  # synthetic fixtures use tiny cells
        self.vocab = synthetic_vocab(
            ["red", "door", "blue", "wall", "green", "tree", "pick", "judge",
             "rate", "a", "b", ":", "alpha", "1", "beta", "true", "false",
             "is", "0", "1", "2", "low", "mid", "high", "3"])
        self.vocab_path = self.dir / "vocab.json"
        self.vocab_path.write_text(json.dumps(self.vocab))
        self.vocab_sha = hashlib.sha256(self.vocab_path.read_bytes()).hexdigest()

    def tearDown(self):
        probe.OD_JSONL_SHA256 = self._orig_sha
        probe.SMALL_CELL = self._orig_cell
        self.tmp.cleanup()

    def run_cmd(self, argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = probe.main(argv)
        self.assertEqual(rc, 0)
        return json.loads(buf.getvalue()), buf.getvalue()

    def test_oov_counts_by_qtype_and_component(self):
        result, raw = self.run_cmd([
            "oov", "--od-jsonl", str(self.jsonl),
            "--vocab", str(self.vocab_path), "--vocab-sha256", self.vocab_sha])
        full = result["full"]["rows"]
        self.assertEqual(full["all"]["rows"], 3)
        # choice row: state "red door" both covered; options "a: alpha 1" covered,
        # "b: beta" covered -> zero OOV for choice.
        self.assertEqual(full["choice"]["oov_occurrences"], 0)
        # noul row: instructions "judge" covered; state covered; options
        # "true: is true" -> tokens true,:,is,true all covered; same for false.
        self.assertEqual(full["noul"]["oov_occurrences"], 0)
        # score row: criteria list -> ids "0","1","2"; descriptions
        # "0: low 2" -> 0,:,low,2 (covered), "1: mid" covered, "2: high 3" covered.
        self.assertEqual(full["score"]["oov_occurrences"], 0)
        # Now remove "tree" from vocab -> score state has 1 OOV occurrence.
        smaller = {t: i for t, i in self.vocab.items() if t != "tree"}
        # keep contiguous ids
        smaller = {t: i for i, t in enumerate(sorted(smaller, key=smaller.get))}
        path2 = self.dir / "vocab2.json"
        path2.write_text(json.dumps(smaller))
        sha2 = hashlib.sha256(path2.read_bytes()).hexdigest()
        result2, _ = self.run_cmd([
            "oov", "--od-jsonl", str(self.jsonl),
            "--vocab", str(path2), "--vocab-sha256", sha2])
        self.assertEqual(result2["full"]["rows"]["score"]["oov_occurrences"], 1)
        self.assertEqual(
            result2["full"]["rows"]["score"]["components"]["state"]["oov_occurrences"], 1)
        # no token string may appear in the emitted JSON
        for tok in ("red", "door", "alpha", "beta", "judge", "tree"):
            self.assertNotIn(f'"{tok}"', raw)

    def test_oov_fails_closed_on_bad_vocab_sha(self):
        with self.assertRaises(ValueError):
            probe.main(["oov", "--od-jsonl", str(self.jsonl),
                        "--vocab", str(self.vocab_path),
                        "--vocab-sha256", "0" * 64])

    def test_oov_fails_closed_on_bad_od_sha(self):
        probe.OD_JSONL_SHA256 = "0" * 64
        with self.assertRaises(ValueError):
            probe.main(["oov", "--od-jsonl", str(self.jsonl),
                        "--vocab", str(self.vocab_path),
                        "--vocab-sha256", self.vocab_sha])

    def test_pool_preconditions(self):
        result, raw = self.run_cmd(["pool", "--od-jsonl", str(self.jsonl)])
        full = result["full"]["rows"]
        self.assertEqual(full["all"]["rows"], 3)
        # choice: K=2; noul: K=2; score: K=3
        self.assertEqual(full["choice"]["K_distribution"], {"2": 1})
        self.assertEqual(full["score"]["K_distribution"], {"3": 1})
        self.assertEqual(full["all"]["rows_K_gt_k_max"], 0)
        # choice option lines: "a: alpha 1" (id part ["a"], span has "1" numeric)
        # and "b: beta" (span ["beta"] zero numeric) -> 1 of 2 spans zero-numeric
        self.assertEqual(full["choice"]["spans_zero_numeric"], 1)
        self.assertEqual(full["choice"]["option_lines"], 2)
        # noul spans: "is true" / "is false" -> zero numeric both
        self.assertEqual(full["noul"]["spans_zero_numeric"], 2)
        self.assertEqual(full["noul"]["rows_all_spans_zero_numeric"], 1)
        # score: "0: low 2" span has "2"; "1: mid" zero; "2: high 3" has "3"
        self.assertEqual(full["score"]["spans_zero_numeric"], 1)
        # id single token in option number tokens: score ids "1" and "2" qualify,
        # "0" does not (OPTION_NUMBER_TOKENS are 1..8)
        self.assertEqual(full["score"]["id_single_in_option_number_tokens"], 2)
        self.assertEqual(full["score"]["id_single_token_lines"], 3)
        for tok in ("alpha", "beta", "judge"):
            self.assertNotIn(f'"{tok}"', raw)

    def test_cover_curve_and_cross_check(self):
        # ranked vocab: specials 0-4 then tokens in rank order
        ranked_tokens = ["red", "door", "blue", "wall", "green", "tree", "pick",
                         "judge", "rate", "a", "b", ":", "alpha", "1", "beta",
                         "true", "false", "is", "0", "2", "low", "mid", "high", "3"]
        ranked = synthetic_vocab(ranked_tokens)
        rpath = self.dir / "ranked.json"
        rpath.write_text(json.dumps(ranked))
        rsha = hashlib.sha256(rpath.read_bytes()).hexdigest()
        result, _ = self.run_cmd([
            "cover", "--od-jsonl", str(self.jsonl),
            "--ranked-vocab", str(rpath), "--ranked-vocab-sha256", rsha,
            "--grid", "10,20,100",
            "--actual-vocab", str(self.vocab_path),
            "--actual-vocab-sha256", self.vocab_sha])
        self.assertEqual(result["actual_vocab_cross_check"], "PASS")
        curve = {e["V_target"]: e for e in result["curve"]}
        # V=10 keeps specials(5) + first 5 ranked tokens: red,door,blue,wall,green
        self.assertEqual(curve[10]["V_effective"], 10)
        self.assertGreater(curve[10]["full"]["all"]["oov_occurrences"], 0)
        # V=100 exceeds ranked size -> full coverage
        self.assertEqual(curve[100]["note"], "target_exceeds_ranked_vocab")
        self.assertEqual(curve[100]["full"]["all"]["oov_occurrences"], 0)

    def test_cover_cross_check_fails_on_mismatched_actual(self):
        ranked = synthetic_vocab(["red", "door", "blue"])
        rpath = self.dir / "ranked2.json"
        rpath.write_text(json.dumps(ranked))
        rsha = hashlib.sha256(rpath.read_bytes()).hexdigest()
        with self.assertRaises(ValueError):
            probe.main([
                "cover", "--od-jsonl", str(self.jsonl),
                "--ranked-vocab", str(rpath), "--ranked-vocab-sha256", rsha,
                "--grid", "8",
                "--actual-vocab", str(self.vocab_path),
                "--actual-vocab-sha256", self.vocab_sha])


if __name__ == "__main__":
    unittest.main(verbosity=2)
