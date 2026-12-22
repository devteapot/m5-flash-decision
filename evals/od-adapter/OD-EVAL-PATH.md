# OD Eval-Only Path — Preparation Document (Wave 2 Task 2)

> **Current addendum (2026-12-22 direct GO):** local eval-only OD scoring and
> licensed, OD-disjoint external real-NL training are authorized under
> `REAL-NL-TRAINING-PLAN.md`'s direct-GO addendum. OD training and raw/generated-data
> commits or publication remain prohibited. The historical canonical prep input is
> pod-data `4dfd288afce9f7a85c4e9616b9bfb20d15401894`; manifest SHA256 is
> `69d40f5f6f239e09c429441d6ba6019d5aabfe01b49c430d97b9246fa4d8699d`.
> P1 keeps the state prefix; verbatim roles use exact option spans and existing
> per-vocab IDs. Actual-shape smoke and same-provider evidence still precede any
> quality or promotion claim. Historical preparation notes follow.

**Status**: PREPARED — no OD processing performed. License table from metadata
and vocab design from aggregate measurements only. Actual OD dataset use and
vocab expansion remain license-gated to user (lead directive 01:30Z, 03:45Z).

**Wave 2 directive** (lead 03:45Z): "Prep eval-only OD path: license table
from metadata + vocab design; NO OD processing yet."

---

## 1. License Table (from dataset metadata — no raw row processing)

Source: `jgeuter/OpenDecisions` dataset card + per-item `source_license`
metadata fields. Full per-item analysis in `evals/PER-ITEM-LICENSE-REVIEW.md`
(on rig/main). Summary:

| License | Rows | Disposition (user ruling) |
|---|---|---|
| CC BY-SA 4.0 | 2,042 | **Eval-only** (copyleft) |
| CC BY-SA 3.0 | 17 | **Eval-only** (copyleft) |
| Apache-2.0 | 288 | Permissive candidate (per-item review) |
| MIT | 5 | Permissive candidate (per-item review) |
| **Total** | **2,352** | |

**User ruling** (GATE-B-GAPS.md §5, on rig/main): restricted rows
(copyleft/NC/unknown) = eval-only, no training/publication. Training only on
permissive subsets after per-item review. Applies to DecisionBank + OD CC BY-SA.

**Practical note**: 293 permissive rows is not a viable training set.
OpenDecisions remains eval-only in practice regardless of per-item review
outcome. The per-item review target is DecisionBank (72,509 permissive rows).

## 2. Vocab Design (from aggregate measurements — od-measure/results.json)

Measured on pinned OD cache (2,352 rows, aggregate-only, reviewer-2 GO'd):

| Vocab Size | OOV Rate | Checkpoint Size | Notes |
|---|---|---|---|
| 180 (phase-1) | ~95%+ | 4.30 MB | Synthetic only — cannot process OD text |
| 4,096 | 0.1045 | 6.30 MB | Partial coverage |
| 8,192 | 0.0607 | 8.40 MB | — |
| 16,384 | 0.0281 | 12.59 MB | — |
| **34,273** | **0.0** | **21.75 MB** | **Full coverage** |

Checkpoint-size entries above are historical rounded payload estimates. Current
Gem4 files add a 92-byte header and bind role+vocab identity.

**Current model architecture facts** (canonical Gem4 L=4):
- V enters ONLY via tok_emb [V, 128]; the V-agnostic body is 920,704 params,
  including final norm, readout, shared mu/tau maps, and appended SSM parameters.
- num_params = 920,704 + 128·V; payload = 4 bytes/param (float32).
- New checkpoints bind domain-separated role+vocab identity, parameter count,
  and payload size. Role-only compatibility is exact pinned V162 only.
- T enters via activation memory/attention window, not parameter count.
  T=512/T=1024 inference probes passed, but **T=1024 training is not cleared**
  until an actual-shape training smoke measures step time, VRAM, and determinism.

**Sequence length**: T=1024 + P1 state-truncation covers 100% of OD rows
(0 infeasible, 1.7% truncated) — measured in od-measure/results.json.

## 3. Eval-Only Path (when license decisions land)

```
OD item (JSONL)
  → format.py (A1 layout → binary tokens, V=34,273 vocab)
  → [model with V=34,273 tok_emb — needs training]
  → infer.cpp (position probs)
  → parse_infer.py
  → adapter.py (position → label probs)
  → score.py (official scorer → Capability/Intelligence/Calibration)
```

**Infrastructure status** (all on rig/main):
- format.py: OD item → binary tokens ✓ (tested on synthetic V=180 items)
- adapter.py: position probs → score.py format ✓ (22 oracle tests)
- parse_infer.py: infer output → position probs ✓
- test_e2e.py: full pipeline integration ✓ (55/55 tests)
- Real-model e2e: VERIFIED with V=180 synthetic items ✓ (WIN #5)

**Current execution contract**:
1. `infer --eval-only` accepts token/len/K files with target/outcome absent and
   emits predictions only; standard labeled loads remain strict.
2. Real-OD labels stay in the pinned local scorer; C++ eval-only output carries
   no NLL/accuracy claim. No OD row is used for training.
3. A new external-trained checkpoint and actual-shape smoke are required before
   quality claims; OD-derived vocabularies remain eval-only, never training vocabs.

## 4. Historical user decision (superseded by the direct-GO addendum)

**Historical vocab proposal**: The user was originally asked whether to approve
vocab expansion for OD eval scoring. The proposal was:

- Build V=34,273 vocab from OD metadata (token frequency analysis — already
  measured in od-measure, aggregate-only)
- This enables the model to tokenize OD text without [UNK] overflow
- Checkpoint size: 21.75 MB (fits easily on T4/Colab)
- Eval-only use: inference + aggregate scoring, no training on OD data
- No OD data processing until user approves

**Historical decision request**: approve vocab expansion design + Gate-C probe
for T=1024 timing. The later direct GO supersedes this wait; safety constraints
and the OD-training/raw-data bans remain active.

---

*Prepared by pod-data from aggregate measurements and metadata only.
No raw OD rows processed. All measurements reproducible from
od-measure/results.json (reviewer-2 GO'd).*
