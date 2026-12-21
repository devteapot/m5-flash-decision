# OpenDecisions Phase 0 — pinned fetch, uniform-scorer sanity check, and aggregate measurements

**Scope:** manager-authorized Phase 0 only. **Status:** pipeline sanity check complete; this is not a model result. **No training, GPU, DecisionBank download/scan, or binary conversion was performed; no commit or push was issued by this task.**

**Eval-only / license notice:** OpenDecisions is eval-only; do not use it for training. Dataset-card license: `cc-by-sa-4.0`. Converted-dataset publication is **BLOCKED pending per-item license review**. RESULTS and this REPORT contain aggregate facts only; raw rows and example text are not included.

## 1. Exact reproduction and verification commands

Run from `/home/carlid/dev/m5-flash-decision` after the final source edit:

```bash
python3 -m py_compile evals/phase0/phase0.py evals/phase0/run_tests.py evals/phase0/report.py evals/phase0/test_phase0.py
python3 evals/phase0/phase0.py fetch
python3 evals/phase0/phase0.py verify --online
python3 evals/phase0/phase0.py predict
python3 evals/phase0/phase0.py measure
python3 evals/phase0/phase0.py score
python3 evals/phase0/run_tests.py
python3 evals/phase0/report.py
git diff --check
```

The test runner records the underlying unittest command and count in `results.json`; the official scorer's absolute executed command is also recorded there. `predict_letters.py` was fetched and inspected but not executed (model/GPU phases are excluded).

## 2. Pinned source, hashes, and access evidence

- Dataset: `jgeuter/OpenDecisions`
- API commit pin: `ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe` (`huggingface_api_commit_sha`)
- First recorded access timestamp: `2026-12-21T14:19:03.317230+00:00`
- Latest fetch timestamp: `2026-12-21T14:28:19.520892+00:00`
- Online verification timestamp / mode: `2026-12-21T14:28:20.121815+00:00` / `cache+online`
- Remote commit headers matched the pin for 4 of 4 files on fetch and 4 of 4 on online verify.
- `opendecisions.jsonl` actual pinned size: **4,931,936 bytes**. This measured value supersedes the earlier ~1.85 MB planning assumption.

| File | Bytes | SHA256 | Pinned source URL |
|---|---|---|---|
| `README.md` | 14,305 | `30661f7362a59ca215df44dd47418dd0d12f2b7792e2a5d92840d8b618af82e5` | `https://huggingface.co/datasets/jgeuter/OpenDecisions/resolve/ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe/README.md` |
| `opendecisions.jsonl` | 4,931,936 | `78614972006c5e5efbbfc121ce31e15cf576ef6c0cdf24a229b33d34d2bfcda6` | `https://huggingface.co/datasets/jgeuter/OpenDecisions/resolve/ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe/opendecisions.jsonl` |
| `score.py` | 11,463 | `478d14ae7a779c72e0dcd6c3225a3462e24faa8d7e8092afb0d6422ff84e4377` | `https://huggingface.co/datasets/jgeuter/OpenDecisions/resolve/ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe/score.py` |
| `predict_letters.py` | 5,977 | `53e60b4a992cf1433e0ff5bdb4f31554f8e0431b8f5bda977ef3395255f70aa8` | `https://huggingface.co/datasets/jgeuter/OpenDecisions/resolve/ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe/predict_letters.py` |

Source manifest SHA256: `cd566becf0c3a03946854df9ed0765dcdd6a65e5e9ab1f0dad00643ce9798a55`. The manifest contains exactly the four authorized files; no API listing, DecisionBank file, or other dataset resource was fetched.

## 3. Official uniform-baseline scorer — pipeline sanity check only

Every item received `1/K` for each of its labels. The pinned scorer's own `normalized()` accepted all rows; the separate unmodified CLI run returned code 0.

Inspected CLI: `python score.py predictions.jsonl [--data path/to/opendecisions.jsonl] [--json]`. one JSON object per item with id and a probs object keyed by the item's labels. Probability rule: finite, non-negative probabilities over item labels; sum within 0.01 of 1; noul may omit no and normalized() synthesizes it as 1-P(yes). ID rule: unknown and duplicate prediction IDs raise ValueError; missing predictions count as wrong in the official scorer, while Phase 0 requires complete coverage. Data default: opendecisions.jsonl next to score.py unless --data is supplied.

| Check | Measured result |
|---|---|
| Task / prediction rows | 2352 / 2352 |
| Unique IDs; missing / unknown / duplicate | 2352; 0 / 0 / 0 |
| Scorer-normalized rows | 2352 |
| Probability sum min / max | 1.0000000 / 1.0000000 |
| Max absolute sum error / tolerance | 0.0000000 / 0.01 |
| All rows cover labels | True |

| Official aggregate | Value |
|---|---|
| Capability | 45.3856160 |
| Intelligence | 0.4297265 |
| Calibration | 90.3415056 |
| Calibration-items mean TVD | 0.3257766 |
| Predicted / items | 2352 / 2352 |
| Calibration items | 129 |

Per-type scorer output (also aggregate-only):

| Type | Accuracy % | Competence | Calibration |
|---|---|---|---|
| choice | 21.4770798 | 0.0000000 | 89.2160058 |
| noul | 51.0238908 | 1.2891794 | 97.9522184 |
| score | 18.5374150 | 0.0000000 | 83.8562925 |

**Interpretation:** Uniform noul P(yes)=0.5 is thresholded as yes by score.py (>=0.5); observed yes/no accuracy above 50% therefore gives positive noul competence and nonzero Intelligence. High Calibration is a property of these uniform forecasts and the scorer's ECE/nRPS/clipping calculations, not evidence of a trained or calibrated model. The precise uniform yes/no accuracy is 51.0238908%; this explains why Intelligence is 0.4297265 rather than exactly zero. No model was trained or evaluated.

## 4. Aggregate schema facts

| Fact | Measured value |
|---|---|
| Rows / unique IDs / duplicate-ID rows | 2352 / 2352 / 0 |
| Top-level schema fields | `expected`, `family`, `group`, `id`, `label_source`, `labels`, `language`, `panel`, `provenance`, `question`, `state`, `target_probs`, `tier`, `topic`, `trap_answer`, `use_case` |
| Question fields | `criteria`, `instructions`, `type` |
| Question types | {"choice": 1178, "noul": 586, "score": 588} |
| Tiers | {"easy": 443, "hard": 921, "judge": 581, "standard": 407} |
| Languages (distinct labels) | 23 |
| Non-English/mixed rows | 510 |
| State containers | {"dict": 594, "str": 1758} |
| K min / max | 2 / 7 |
| Rows above current K_MAX | 0 |

Language counts (aggregate categories only):

| Language | Rows |
|---|---|
| en | 1842 |
| pl | 46 |
| pt | 43 |
| es | 41 |
| de | 37 |
| ja | 35 |
| da | 30 |
| it | 25 |
| fr | 24 |
| ar | 21 |
| hi | 21 |
| zh | 21 |
| ko | 20 |
| uk | 20 |
| el | 19 |
| tr | 19 |
| mixed | 18 |
| nl | 17 |
| cs | 14 |
| fi | 13 |
| no | 10 |
| id | 8 |
| sv | 8 |

K distribution and by-type distribution:

| K | Rows |
|---|---|
| 2 | 586 |
| 3 | 229 |
| 4 | 1014 |
| 5 | 387 |
| 6 | 119 |
| 7 | 17 |

| Question type | K distribution |
|---|---|
| choice | {"3": 169, "4": 564, "5": 315, "6": 113, "7": 17} |
| noul | {"2": 586} |
| score | {"3": 60, "4": 450, "5": 72, "6": 6} |

Family counts:

| Family | Rows |
|---|---|
| calibration | 35 |
| calibration_gen | 94 |
| composite_gen | 106 |
| fairness | 236 |
| jaggedness | 162 |
| llm_router | 694 |
| multilingual | 422 |
| negation_pair_gen | 160 |
| option_order | 120 |
| perturb_pair | 110 |
| usecase | 213 |

| Group/pair fact | Measured value |
|---|---|
| Non-null group rows / null rows | 626 / 1726 |
| Distinct non-null groups | 293 |
| Group size distribution | {"2": 254, "3": 38, "4": 1} |
| Dedicated pair field present | False |

| Family with groups | Rows | Groups | Group sizes |
|---|---|---|---|
| fairness | 236 | 98 | {"2": 59, "3": 38, "4": 1} |
| negation_pair_gen | 160 | 80 | {"2": 80} |
| option_order | 120 | 60 | {"2": 60} |
| perturb_pair | 110 | 55 | {"2": 55} |

### Target probabilities and omitted-key caveat

| Target fact | Measured value |
|---|---|
| Non-null / dict rows | 129 / 129 |
| Numerically exact rows under stated rule | 129 |
| Exact label-key-set rows | 123 |
| Rows with omitted / extra keys | 6 / 0 |
| Sum over labels min / max | 1.0000000 / 1.0000000 |
| Expected argmax matches | 129 / 129 |
| Programmatic calibration rows | 129 |
| Target label sources | {"programmatic": 129} |
| Target families | {"calibration": 35, "calibration_gen": 94} |

Source evidence: README line 142 documents exact probabilities for the 129 calibration items; `arXiv:2610.17205` is recorded from the manager authorization. The semantic tag is **`exact_posterior`** for the 129 programmatic calibration targets. This is source-documented semantics, not an independent Phase 0 derivation; the arXiv was not fetched under the four-file allowlist.

**Omitted-key caveat:** 6 rows omit label keys. score.py item_outcome uses target.get(lab, 0.0) for TVD, so omitted labels are treated as zero; do not repair or reject the pinned rows on key-set equality alone. The aggregate breakdown is question types `{"score": 6}`, families `{"calibration_gen": 6}`, omitted-label key types `{"str": 6}`, target-object key types `{"str": 18}`, and omitted-labels-per-row `{"1": 6}`. No raw keys, rows, or text are published.

Other schema facts relevant to a future adapter: all label elements are strings; score `expected` values are integers while score labels are stringified ranges; yes/no rows use the `no`/`yes` label set. These are measured type facts, not proposed data repairs.

## 5. Length, threshold, and current-vocab OOV measurements

Primary scope: `state_plus_question`. state + newline + question instructions + newline + option descriptions constructed like predict_letters.py; structured state is canonical JSON (sort_keys, compact separators, ensure_ascii=False). Raw word means `Python str.split() whitespace-delimited tokens; punctuation remains attached`. Regex means `lowercase; re.findall(r'[a-z0-9]+|[^\sa-z0-9]', text)`. linear interpolation at sorted position (n-1)*p; p50=p=0.50 and p95=p=0.95. Special tokens included: `False`; truncation applied: `False`.

| Scope | Tokenizer | Min | P50 | P95 | Max | Mean |
|---|---|---|---|---|---|---|
| question | prepare_regex | 21 | 66.00 | 152.00 | 541 | 77.84 |
| question | whitespace | 5 | 42.00 | 82.00 | 136 | 46.66 |
| state | prepare_regex | 3 | 133.00 | 668.45 | 1926 | 223.69 |
| state | whitespace | 1 | 71.00 | 331.45 | 612 | 110.44 |
| state_plus_question | prepare_regex | 33 | 211.00 | 767.00 | 2205 | 301.52 |
| state_plus_question | whitespace | 6 | 119.00 | 387.45 | 709 | 157.10 |

Strict threshold counts for primary prepare-regex length (raw and separately labeled overhead-adjusted):

| Threshold | Raw prepare-regex rows | Raw + K+4 special-token-ID rows |
|---|---|---|
| >256 | 1020 (43.37%) | 1049 (44.60%) |
| >512 | 439 (18.66%) | 461 (19.60%) |
| >1024 | 37 (1.57%) | 39 (1.66%) |
| >2048 | 4 (0.17%) | 4 (0.17%) |

Overhead is **separate and illustrative**: `K+4 non-PAD special token IDs per item: [CLS] + [SEP] after state + [SEP] after question + K option [SEP]s + [DECIDE]`. It uses one token ID per non-PAD special token, is not included in raw lengths, and does not choose a new T. Overhead min/P50/P95/max: 6 / 8.00 / 10.00 / 11; adjusted length max: 2213.

Current repo reference: vocab size `162`, vocab SHA256 `6694770a6dc46ea67fb407b25598acbf9bf65e2e48755c7da209eda9d036ab9a`, `max_seq_len=256`, `k_max=8`, prepare.py SHA256 `b82bd59017d5b79f875f689d7a94675bf23edf10902b271ecce6b1ed037ca97f`. No new vocab was built.

| Scope | Regex tokens | OOV occurrences | Occurrence OOV | Unique tokens | Unique OOV | Unique OOV rate |
|---|---|---|---|---|---|---|
| question | 183070 | 139449 | 0.7617250232 | 11674 | 11556 | 0.9898920678 |
| state | 526111 | 421447 | 0.8010609928 | 31009 | 30859 | 0.9951626947 |
| state_plus_question | 709181 | 560896 | 0.7909066938 | 34268 | 34118 | 0.9956227384 |

Deterministic 200-row check: first 200 rows in source order; deterministic, not random; rows=200, occurrence OOV=0.7955960711 (24786/31154). Full-dataset state+question occurrence OOV is **0.7909066938** (manager-rounded **0.7909067**) and unique OOV is **0.9956227384** (manager-rounded **0.9956227**).

## 6. License facts and publication restriction

| Per-item `provenance.license` | Rows |
|---|---|
| Apache-2.0 | 288 |
| CC BY-SA 3.0 | 17 |
| CC BY-SA 4.0 | 2042 |
| MIT | 5 |

These per-item counts are measured from the pinned rows and are distinct from the dataset-card `cc-by-sa-4.0` label. **Converted-dataset publication is blocked pending per-item license review.** OpenDecisions must not be used for training; no converted dataset is published here.

## 7. Wave-plan implications and limitations

**Schema/plan assessment:** The official scorer and K_MAX=8 smoke-path assumptions remain valid. The unmodified current-T/string-only conversion and earlier 150–600-token full-coverage assumptions are invalidated by measured structured states and length/OOV results; Gate B must choose V/T/truncation and license handling. No later phase is authorized.

| Gate-B fact | Measured implication |
|---|---|
| K | max 7 vs current K_MAX 8; fits=True |
| T=256 full coverage | False |
| T=512 full coverage | False |
| T=1024 full coverage | False |
| T=2048 full coverage | False |
| Earlier 150–600 assumption invalidated | True |
| Structured state rows | 594 |
| Score integer-expected rows | 588 |
| Target rows with omitted keys | 6 |
| New T or vocab chosen | False |

- Aggregate outputs only; raw dataset rows, raw example text, and generated predictions are confined to the ignored cache.
- Primary length scope is state + instructions + option descriptions constructed like predict_letters.py. Structured state uses canonical JSON; this is a measurement convention, not a claim about a model tokenizer.
- Raw whitespace and prepare-regex lengths exclude special tokens and truncation. The K+4 existing-layout special-token-ID overhead is reported separately and is not a chosen sequence length.
- Percentiles use linear interpolation at (n-1)*p. The 200-row OOV sample is the first 200 source-order rows, not a random sample; full-dataset measurements are primary.
- OOV uses the local data/vocab.json and the copied prepare.py regex convention; no new vocab was constructed. The local vocab/meta hashes are recorded because data/ is ignored in this checkout.
- exact_posterior is source-documented semantics for the 129 programmatic calibration targets (README line 142 and manager-cited arXiv:2610.17205), not independently re-derived here. Six rows omit label keys; score.py handles them with target.get(lab, 0.0).
- Dataset-card license is cc-by-sa-4.0, but per-item provenance licenses are mixed. Converted-dataset publication is blocked pending per-item license review; OpenDecisions remains eval-only and must not be used for training.
- The uniform scorer row validates plumbing only. No model, GPU, training, DecisionBank download/scan, or binary conversion was performed; no commit or push was issued by this task. predict_letters.py was inspected but not run because it requires a model and is outside Phase 0.

## 8. Test and repository verification evidence

| Check | Result |
|---|---|
| Fixture test file | `evals/phase0/test_phase0.py` (15 tests, including official-scorer fixture integration) |
| Tests run / failures / errors / skipped | 15 / 0 / 0 / 0 |
| Test command | `/usr/bin/python3 -m unittest discover -s evals/phase0 -p 'test_*.py' -v` |
| Online pinned verification | ok=True; mode=cache+online; files=4 |
| Official scorer return code | 0 |
| git diff --check | returncode=0; ok=True (final post-report rerun reported in session) |
| Aggregate audit | {"example_text_included": false, "long_text_min_characters": 20, "method": "Final RESULTS/REPORT text scanned against pinned raw JSONL lines, item IDs, and state/question strings; only aggregate match counts are recorded.", "ok": true, "raw_item_id_matches": 0, "raw_jsonl_row_matches": 0, "raw_long_text_matches": 0, "raw_rows_included": false} |

Files changed by this authorized task (unrelated concurrent working-tree changes were not edited or reverted):

- `.gitignore`
- `evals/phase0/phase0.py`
- `evals/phase0/run_tests.py`
- `evals/phase0/report.py`
- `evals/phase0/test_phase0.py`
- `evals/phase0/fixtures/README.md`
- `evals/phase0/fixtures/tiny.jsonl`
- `evals/phase0/fixtures/vocab.json`
- `evals/phase0/source-manifest.json`
- `evals/phase0/results.json`
- `evals/phase0/REPORT.md`

Cached downloads, generated uniform predictions, scorer output, and test output remain under `evals/phase0/.cache/` and are gitignored. `__pycache__` and `*.pyc` are also ignored. No commit or push was issued by this task; concurrent external HEAD/status changes were left untouched.
