# Per-Item License Review Package (pod-data, 2026-12-21)

> **Status**: PREPARED — awaiting lead/user decision. This package presents
> measured license data and a recommended classification per source dataset.
> No verdict is presumed; the user ruling (GATE-B-GAPS.md sec5) requires
> per-item review before any training use of permissive subsets. This document
> is the evidence base for that review.
>
> **Authority**: User ruling 2026-12-21 (via lead): restricted rows
> (copyleft/NC/unknown) = eval-only, no training/publication; training only on
> permissive subsets after per-item review; Gate-C probe required before full
> training. Applies to DecisionBank + OpenDecisions CC BY-SA.

## 1. DecisionBank (261,561 rows total)

Measured license distribution (aggregate-only, from
`m5-external-data/evals/decisionbank-measure/results.json`, reviewer-2 GO'd):

| Bucket | Rows | % | Disposition under user ruling |
|---|---|---|---|
| **Clearly permissive** | **72,509** | **27.7%** | Training candidates — this package |
| Restricted (NC) | 11,262 | 4.3% | Eval-only |
| Restricted (SA/copyleft) | 102,985 | 39.4% | Eval-only |
| Unknown/ambiguous | 74,805 | 28.6% | Eval-only (until classified) |

### 1a. Permissive-candidate source datasets (21 sources, 72,509 rows)

Sorted by row count. License labels are as measured from source metadata;
per-item review must verify actual license terms at each source.

| # | Source dataset | License label | Rows | % of perm. | Notes for reviewer |
|---|---|---|---|---|---|
| 1 | github.com/Mapika/decider | apache-2.0 | 30,629 | 42.2% | Largest single source. Verify: is this first-party (our own) data? If so, license is our call. |
| 2 | github.com/Mapika/decider (teacher_data/custom_questions) | apache-2.0 | 2,094 | 2.9% | Same repo as #1, subdirectory. |
| 3 | Anthropic/hh-rlhf | mit | 2,094 | 2.9% | MIT — permissive, attribution required. |
| 4 | GBaker/MedQA-USMLE-4-options | cc-by-4.0 | 2,094 | 2.9% | CC-BY — attribution required. Medical content; verify no additional terms. |
| 5 | HuggingFaceH4/ultrafeedback_binarized | mit | 2,094 | 2.9% | MIT — permissive. |
| 6 | LabHC/bias_in_bios | mit | 2,094 | 2.9% | MIT — permissive. Bias research data. |
| 7 | Team-ACE/ToolACE | apache-2.0 | 2,094 | 2.9% | Apache-2.0 — permissive, patent grant. |
| 8 | allenai/prosocial-dialog | cc-by-4.0 | 2,094 | 2.9% | CC-BY — attribution required. |
| 9 | allenai/qasc | cc-by-4.0 | 2,094 | 2.9% | CC-BY — attribution required. |
| 10 | cais/mmlu | mit | 2,094 | 2.9% | MIT — permissive. |
| 11 | chengxuphd/liar2 | apache-2.0 | 2,094 | 2.9% | Apache-2.0 — permissive. |
| 12 | clinc/clinc_oos | cc-by-3.0 | 2,094 | 2.9% | CC-BY-3.0 — attribution required. |
| 13 | glaiveai/glaive-function-calling-v2 | apache-2.0 | 2,094 | 2.9% | Apache-2.0 — permissive. |
| 14 | google-research-datasets/go_emotions | apache-2.0 | 2,094 | 2.9% | Apache-2.0 — permissive. |
| 15 | google/civil_comments | cc0-1.0 | 2,094 | 2.9% | CC0 — public domain, most permissive. |
| 16 | mteb/banking77 | mit | 2,094 | 2.9% | MIT — permissive. |
| 17 | nvidia/HelpSteer2 | cc-by-4.0 | 2,094 | 2.9% | CC-BY — attribution required. |
| 18 | nvidia/HelpSteer3 | cc-by-4.0 | 2,094 | 2.9% | CC-BY — attribution required. |
| 19 | openlifescienceai/medmcqa | apache-2.0 | 2,094 | 2.9% | Apache-2.0 — permissive. Medical content. |
| 20 | tau/commonsense_qa | mit | 2,094 | 2.9% | MIT — permissive. |
| 21 | ucberkeley-dlab/measuring-hate-speech | cc-by-4.0 | 2,094 | 2.9% | CC-BY — attribution required. Sensitive content. |

### 1b. Recommended classification

**Tier 1 — Clear for training (recommend approve)**: Sources with standard
permissive licenses (Apache-2.0, MIT, CC0) and no known additional terms:

- `github.com/Mapika/decider` (+ teacher_data/custom_questions) — Apache-2.0,
  32,723 rows. **If first-party data, this is our own license call.**
- `Anthropic/hh-rlhf` — MIT, 2,094 rows
- `HuggingFaceH4/ultrafeedback_binarized` — MIT, 2,094 rows
- `LabHC/bias_in_bios` — MIT, 2,094 rows
- `Team-ACE/ToolACE` — Apache-2.0, 2,094 rows
- `cais/mmlu` — MIT, 2,094 rows
- `chengxuphd/liar2` — Apache-2.0, 2,094 rows
- `glaiveai/glaive-function-calling-v2` — Apache-2.0, 2,094 rows
- `google-research-datasets/go_emotions` — Apache-2.0, 2,094 rows
- `google/civil_comments` — CC0-1.0, 2,094 rows
- `mteb/banking77` — MIT, 2,094 rows
- `openlifescienceai/medmcqa` — Apache-2.0, 2,094 rows
- `tau/commonsense_qa` — MIT, 2,094 rows

**Tier 1 subtotal: 13 sources, 62,231 rows (85.8% of permissive bucket)**

**Tier 2 — Permissive with attribution requirement (recommend approve with
attribution notice)**: CC-BY licensed sources require attribution in any
publication or derivative:

- `GBaker/MedQA-USMLE-4-options` — CC-BY-4.0, 2,094 rows
- `allenai/prosocial-dialog` — CC-BY-4.0, 2,094 rows
- `allenai/qasc` — CC-BY-4.0, 2,094 rows
- `clinc/clinc_oos` — CC-BY-3.0, 2,094 rows
- `nvidia/HelpSteer2` — CC-BY-4.0, 2,094 rows
- `nvidia/HelpSteer3` — CC-BY-4.0, 2,094 rows
- `ucberkeley-dlab/measuring-hate-speech` — CC-BY-4.0, 2,094 rows

**Tier 2 subtotal: 7 sources, 14,658 rows (20.2% of permissive bucket)**

**Tier 3 — Needs additional verification before classification**:

- `github.com/Mapika/decider` — confirm whether first-party (our own repo)
  or third-party. If third-party, verify the Apache-2.0 label against the
  actual repo LICENSE file.

### 1c. Restricted — eval-only (no review needed, user ruling already covers)

| Category | Rows | Licenses |
|---|---|---|
| NC | 11,262 | cc-by-nc-4.0 (7,074), MS MARCO non-commercial (2,094), non-commercial research (2,094) |
| Copyleft/SA | 102,985 | cc-by-sa-3.0 (4,188), cc-by-sa-3.0+gpl-3.0 (2,094), cc-by-sa-4.0 (3,854), cc-by-sa-4.0 ours (28,442), cc-by-sa-4.0 ours+Qwen3.6 (2,094), cc-by-sa-4.0 ours+Qwen3.8 (58,125), mixed w/ SA (2,094), cdla-sharing-1.0 (2,094) |

### 1d. Unknown/ambiguous — eval-only until classified (74,805 rows)

These require per-item legal review before any use beyond eval. Notable:
- `unknown`: 41,809 rows (exact-unknown label)
- `other`: 9,877 rows (unspecified "other")
- `other (research)`: 4,526 rows (aps/super_glue)
- Various platform-terms labels (Reddit, Quora, Yelp, Microsoft, STS)

## 2. OpenDecisions (2,352 rows total)

Measured license distribution (from `evals/od-measure/results.json`,
reviewer-2 GO'd):

| Bucket | Rows | Licenses | Disposition |
|---|---|---|---|
| Restricted (CC BY-SA) | 2,059 | CC BY-SA 4.0 (2,042) + CC BY-SA 3.0 (17) | Eval-only (user ruling) |
| Permissive candidates | 293 | Apache-2.0 (288) + MIT (5) | Training candidates after per-item review |

**Practical note**: 293 permissive rows is not a viable training set.
OpenDecisions remains eval-only in practice regardless of per-item review
outcome. The per-item review target is DecisionBank.

## 3. Summary recommendation

| Dataset | Permissive rows | Recommendation |
|---|---|---|
| DecisionBank Tier 1 | 62,231 | Approve for training (after Gate-C probe) |
| DecisionBank Tier 2 | 14,658 | Approve for training with attribution notice |
| DecisionBank Tier 3 | (overlaps Tier 1) | Verify Mapika/decider first-party status |
| DecisionBank restricted | 114,247 | Eval-only (user ruling, no action needed) |
| DecisionBank unknown | 74,805 | Eval-only until individually classified |
| OpenDecisions permissive | 293 | Eval-only in practice (too small for training) |
| OpenDecisions restricted | 2,059 | Eval-only (user ruling) |

**Next steps if approved**:
1. Lead/user signs off on Tier 1 + Tier 2 classification
2. Gate-C probe (GPU timing/VRAM at T=1024) — requires lead approval
3. Pre-registered training run on permissive subset (fresh seeds, equal steps,
   per lean promotion bar)

---

*Prepared by pod-data from measured aggregate data. All counts reproducible
from `m5-external-data/evals/decisionbank-measure/results.json` and
`evals/od-measure/results.json`. No raw row data accessed or emitted.*
