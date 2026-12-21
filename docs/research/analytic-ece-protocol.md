# Analytic expected-hit ECE v1 — protocol revision 3

- **Metric name:** `analytic_expected_hit_ece_v1` (estimand unchanged)
- **Protocol version:** revision 3, frozen 2026-12-21T18:54:09.546Z; supersedes revision 2 frozen 2026-12-21T18:45:17.199Z and revision 1 frozen 2026-12-21T18:41:54.937Z
- **Revision scope:** pins binary64 association and fixture acceptance, and specifies independent float32 real-data validation. Metric name, estimand, existing mathematical expected values, seeds, and Monte-Carlo tolerances are unchanged
- **Owner:** independent protocol owner, blinded to C10 results and preferred-arm predictions
- **Status:** frozen for CPU implementation and validation only; **not adopted for promotion**
- **Manager recusal:** the exposed manager has no role in rule writing, seed selection, resumption, run conduct, or verdicts
- **Evidence boundary:** no C10 done JSON, logs, pool status, checkpoints, or preferred-arm predictions were used to write this protocol
- **Validation opportunity-cost cap:** two elapsed days and 12 total CPU-hours, including independent review; no GPU work

## 1. Frozen metric definition

### 1.1 Inputs and row-level quantities

For evaluation row `i`, let:

- `K_i` be the variable option count, `1 <= K_i <= K_MAX`;
- `p_i = (p_i1, ..., p_iK_i)` be the model distribution;
- `t_i = (t_i1, ..., t_iK_i)` be the exact target distribution and outcome model.

Only the first `K_i` entries are used. Zero padding beyond `K_i` is ignored. Model and target option counts must agree.

For every row, validate the used entries in binary64 and in original class order:

1. **Finite:** every `p_ik` and `t_ik` must be finite.
2. **Nonnegative:** every `p_ik` and `t_ik` must be `>= 0` exactly; there is no negative-value tolerance.
3. **Probability sum:** compute `S_p = sum_k p_ik` and `S_t = sum_k t_ik` in binary64 in original class order. Require `abs(S_p - 1) <= 1e-6` and `abs(S_t - 1) <= 1e-6`, with both comparisons inclusive.

No row is normalized, clipped, smoothed, or rescaled before argmax, confidence, expected hit, or metric evaluation. A row outside these rules is a certification error; an all-zero row is invalid through the sum rule.

For repeated-outcome certificates only, also require the represented `S_t == 1.0` exactly under the same binary64 summation. Otherwise the certificate is invalid; the row must not be normalized to force acceptance. C01 uses binary64 rows satisfying this exact-sum condition. Metric-only fixtures may use the full `1e-6` tolerance.

Define, using 1-based class indices in this document:

- `a_i = min{k : p_ik = max_j p_ij}` — the **first-index argmax**;
- confidence `c_i = p_i,a_i`;
- expected hit `q_i = t_i,a_i`.

If the sampled outcome is `Y_i ~ Categorical(t_i)` and a hit is defined as `1[Y_i = a_i]`, then `q_i = Pr(Y_i = a_i)`. Zero-probability classes are permitted. In particular, `q_i = 0` is valid when the model predicts a class that the target says is impossible. Zero-probability classes are never produced by the outcome draw.

### 1.2 Ordering and bins

Sort rows by ascending `c_i`, using a **stable sort**. Equal confidences retain original evaluation-index order. Each arm in a paired comparison is sorted by its own confidences.

For `N > 0`, use the existing ten equal-mass bin edges, for `b = 0, ..., 9`:

- `lo_b = floor(bN/10)`
- `hi_b = floor((b+1)N/10)`
- bin `b` is the half-open interval `[lo_b, hi_b)` in the sorted rows.

Skip a bin when `hi_b <= lo_b`. Do not merge, rebalance, or refill empty bins. For a nonempty bin of size `n_b = hi_b - lo_b`, define:

- `C_b = (1/n_b) sum_{i in b} c_i`
- `Q_b = (1/n_b) sum_{i in b} q_i`.

The metric is:

`analytic_expected_hit_ece_v1 = sum_{nonempty b} (n_b/N) * |Q_b - C_b|`.

The weights `n_b/N` sum to one over nonempty bins. For `N < 10`, some bins are empty and some nonempty bins contain one row; the same integer edges and weights apply without modification.

`N = 0` is **undefined for certification** and must be reported as an error, not as a measured zero.

### 1.3 Exact oracle identity

When `p_i = t_i` for every row, first-index argmax gives:

`q_i = t_i,a_i = max_k t_ik = max_k p_ik = c_i`.

Therefore `Q_b = C_b` in every bin and the metric is exactly zero in exact arithmetic. For bit-identical model and target input arrays, the implementation must return exactly `0.0`; a nonzero result is an implementation failure, not sampling noise.

Zero is not proof of row-level calibration: opposite gaps can cancel within a bin, as fixture F02 demonstrates.

### 1.4 Estimand and gate direction

This is a **new estimand**: the weighted absolute gap between expected hit rate and confidence. It is **not** the expected value of legacy fixed-draw ECE, not a rescaling of that metric, and not numerically interchangeable with it. In particular, the expectation of an absolute sampled bin gap is generally nonzero even when the analytic gap is zero.

Lower metric values are better. For paired delta `Delta = metric_arm - metric_reference`:

- KEEP-side ECE condition: upper interval bound `<= 0` (inclusive);
- DISCARD-side ECE condition: lower interval bound `> 0` (strict);
- otherwise the ECE gate is unresolved.

The other gates remain unchanged: NLL upper `< 0` strict, Brier upper `<= 0`, and accuracy lower `>= 0`. Zero tolerance and the existing four-gate multiplicity accounting remain unchanged. Bit-identical arms have ECE delta zero, which passes the inclusive ECE side but does not satisfy strict NLL `upper < 0`; the overall result remains INCONCLUSIVE.

The first adoption retains **seed-level paired Student-t analysis** and the existing seed tiers. Per-example count is not training-seed count. No M1 bootstrap is adopted without a new protocol version and new simulations.

### 1.5 Scope and limitations

This metric evaluates **top-label calibration only**. It can miss errors among non-predicted classes when confidence and expected hit happen to agree. NLL and Brier are retained for full-distribution quality.

Legacy fixed-draw ECE remains a diagnostic under a distinct legacy name. Frozen evidence and frozen ledger rows remain unchanged. No old threshold is mapped onto this new metric and no old result is relabeled.

## 1A. Normative binary64 evaluation and fixture acceptance (revision 3)

### 1A.1 Precision, association, and accumulation order

Existing F01-F10 and C01 analytic reference fixtures are **binary64 fixtures**. New float32 stress fixtures in §2A are widened exactly from float32 to binary64 before any validation or arithmetic. No float32 accumulation is permitted.

Every conforming implementation must round to binary64 after every arithmetic operation. Fused multiply-add, reassociation, pairwise summation, `math.fsum`, extended-precision accumulation, and compiler fast-math transformations are prohibited unless they are proven to produce the identical pinned bit patterns. Implementations must record hexadecimal binary64 bit patterns for independent comparison.

The following order is normative:

1. **Row validation and quantities:** compute `S_p` and `S_t` by sequential binary64 addition in original class order `k=0,...,K_i-1`, starting at `+0.0` and rounding after every addition. Perform first-index argmax with strict `>` after widening. Select `c_i` and `q_i` directly from the widened inputs; these selections perform no arithmetic.
2. **Ordering:** stable-sort by ascending `c_i`, preserving original evaluation-index order for ties.
3. **Bin sums and means:** for each nonempty bin in ascending `b`, initialize `sum_c=+0.0` and `sum_q=+0.0`. Accumulate each separately in sorted-row order, rounding to binary64 after every row addition. Compute `C_b=fl(sum_c/n_b)` and `Q_b=fl(sum_q/n_b)`, with one binary64 division each.
4. **Gap, weight, and contribution:** compute `g_b=fl(abs(fl(Q_b-C_b)))` using one subtraction followed by absolute value; `w_b=fl(n_b/N)` using one division; and `contribution_b=fl(w_b*g_b)` using one multiplication. Do not substitute `|sum_q-sum_c|/n_b`, a numerator-sum-then-division total, or any other association.
5. **Total:** initialize `A=+0.0` and add `contribution_b` in ascending bin order, rounding to binary64 after every addition. Empty bins perform no operation. Weights are never renormalized to force their sum to one.
6. **Paired delta:** after both arm totals are fully rounded, compute `Delta=fl(A_arm-A_reference)` with one binary64 subtraction. Do not accumulate per-bin deltas.

### 1A.2 Frozen acceptance rules

- **F01, F02, F11A, and F11B:** require exact positive zero, hexadecimal bit pattern `0x0000000000000000`. Any nonzero value or negative zero fails. This preserves the exact `+0.0` oracle identity, including for accepted float32 rows whose represented sum is not exactly one.
- **F09 and the invalid float32 cases in §2A:** require a certification error and no numeric metric value.
- **F03-F08, F10, and C01 reference/arm/delta:** compare the implementation result with the frozen mathematical reference value using an inclusive **absolute tolerance of `1e-14`**. Decimal references are the nearest binary64 values; F05's reference is `fl(fl(5.8)/fl(23))`; C01 references are `fl(0.25)`, `fl(0.45)`, and `fl(0.20)`.
- Independently of that reference comparison, conforming C++ and Python implementations using §1A.1 must produce **identical binary64 bit patterns** for every fixture value. The absolute tolerance does not permit different association orders.

The `1e-14` reference-comparison tolerance is fixed before implementation and before any certificate output. It covers the kernel note's reported approximately 100 ULP at `0.2` (about `2.8e-15`) and 55 ULP at `0.45` (about `3.1e-15`) with margin. It is only a fixture-reference comparison tolerance, **not** a promotion-gate allowance or a model-result tolerance. Gate zero tolerance is unchanged. Any subsequent change requires revision 4 and independent review; no expected value or tolerance may be tuned after certificate output.

## 1B. Float32 real-data validation and K dependence (revision 3)

Model probabilities and targets used on real data are float32. Every used entry must be widened exactly to binary64 **before** validation, argmax, summation, or metric evaluation. Widening itself introduces zero conversion error; float32 accumulation is forbidden.

Validation occurs **inside the new metric independently of the dataset loader**. Loader acceptance does not imply metric acceptance: the loader's looser sum and negative-value rules cannot waive this protocol's finite, nonnegative, or `1e-6` sum rules. Every used row must pass. A failure invalidates the evaluation or panel; rows must not be dropped, normalized, clipped, smoothed, or rescaled to obtain acceptance.

Probability-sum residual must be distinguished from widening and association error:

- Exact float32-to-binary64 widening adds no error. Sequential binary64 association error for accepted nonnegative rows is only on the order of `1e-15` at `K=16`, negligible beside `1e-6`.
- The input residual already present in float32 storage and model softmax/`expf` arithmetic can grow with `K`. A conservative stress scale is `K*2^-24`, not a guaranteed bound. At `K=16`, this is `2^-20 = 0.00000095367431640625`, already close to the `1e-6` certification threshold before additional arithmetic error.

Therefore the fixed `1e-6` rule is a **fail-closed certification rule, not a guarantee that every float32 model row passes**, including at `K_MAX=16`. Revision 3 does not certify external `K_MAX=16` models wholesale.

Before adoption, an independent blinded evaluator must perform the first authorized descriptive real-data validation on authorized non-C10, non-preferred-arm validation probabilities. The protocol owner receives only the aggregate certificate. The evaluator must:

1. widen every used float32 entry exactly and apply the metric's own validator independently of the loader;
2. report, separately for P and T and for every represented `K` through `K_MAX=16`, row counts, minimum/maximum/mean sum residual, maximum absolute residual, and finite/nonnegative/sum failure counts;
3. compare independent C++ and Python results using §1A.1 and record hexadecimal bit patterns; and
4. preserve the authorized input and output hashes without revealing preferred-arm identities to the protocol owner.

Any failed used row blocks adoption. No failing row may be dropped and no tolerance may be relaxed after seeing results. `K_MAX=16` adoption requires every used row to pass this revision's rule or a **new prospective protocol version** with a justified K-dependent validation rule and new synthetic and blinded real-data evidence. External outcome-model validation under §6 remains separately required.

## 2. Acceptance fixtures frozen before implementation

All fixtures below are synthetic. `P` denotes model probabilities and `T` denotes target probabilities. Rows are in the stated original order. Identical repeated rows are used where specified. F01-F10 are binary64 reference fixtures; §2A defines separate float32 storage-stress fixtures. Mathematical expected values are frozen and must not be tuned after implementation or model results. Acceptance follows §1A.2: exact `+0.0` where specified, otherwise inclusive absolute reference tolerance `1e-14` plus cross-implementation bit identity. Invalid fixtures must error rather than return a number.

| ID | Frozen synthetic input | Expected result and purpose |
|---|---|---|
| **F01 — oracle, variable K, ties, zero classes** | Eight rows: repeat twice the four rows `(K=2, P=T=[0.5,0.5])`, `(K=3, P=T=[0.2,0.5,0.3])`, `(K=4, P=T=[0,0.7,0.1,0.2])`, `(K=2, P=T=[1,0])`. Zero-pad every row to `K_MAX=4`. | Exactly `0.0`. Tests the oracle identity, variable `K`, first-index ties, padding, and zero-probability classes. |
| **F02 — stable ordering and within-bin cancellation** | Twenty rows, all `P=[0.5,0.5]`. Odd 1-based rows have `T=[0.2,0.8]`; even rows have `T=[0.8,0.2]`. | Exactly `0.0`. Every two-row bin has `C=0.5` and `Q=(0.2+0.8)/2=0.5`. Grouping tied confidences by target instead of preserving original order can incorrectly produce `0.3`. Also demonstrates that zero does not prove row-level calibration. |
| **F03 — first-index argmax** | Ten identical rows with `P=[0.4,0.4,0.2]`, `T=[0.2,0.5,0.3]`. | Exactly `0.2`. Correct first tied class gives `a=1`, `c=0.4`, `q=0.2`. Incorrectly choosing the last tied class would give gap `0.1`. |
| **F04 — N<10 and empty bins** | Five rows, all `P=[0.5,0.5]`; `T_i=[q_i,1-q_i]` with `q=[0.1,0.2,0.3,0.4,0.5]` in original order. | Exactly `0.2`. Nonempty bins are `b=1,3,5,7,9`, each containing one row; bins `b=0,2,4,6,8` are empty. Gaps are `0.4,0.3,0.2,0.1,0`, so the weighted mean is `1.0/5=0.2`. |
| **F05 — non-divisible N** | Twenty-three rows, all `P=[0.5,0.5]`. In the bin order below, every row in bin `b` has `T=[q_b,1-q_b]`, where `q_b=(b+1)/10`. | Exactly `5.8/23`; decimal `0.2521739130434783` (rounded). Freezes both membership and weighting; see the edge table below. |
| **F06 — known overconfidence** | Ten identical rows with `P=[0.9,0.1]`, `T=[0.6,0.4]`. | Exactly `0.3`: `a=1`, `c=0.9`, `q=0.6`. |
| **F07 — known underconfidence** | Ten identical rows with `P=[0.55,0.45]`, `T=[0.9,0.1]`. | Exactly `0.35`: `a=1`, `c=0.55`, `q=0.9`. |
| **F08 — predicted zero-probability class** | Ten identical rows with `P=[1,0]`, `T=[0,1]`. | Exactly `1.0`: `c=1`, `q=0`. The reverse oracle row `P=T=[1,0]` is already covered by F01 and must give zero. |
| **F09 — invalid inputs** | `N=0`, option-count mismatch, an all-zero `P` or `T` row, negative entries, and non-finite entries. | Certification error in every case; no metric value and no gate result. |
| **F10 — sum tolerance and no normalization** | Ten identical accepted rows with `P=[0.5,0.5000005]`, `T=[0.25,0.75]`. Separate rejected cases use `P=[0.5,0.500002]`, `T=[0.2,0.800002]`, and `P=[-1e-12,1.000000000001]` with `T=[0.5,0.5]`. | Accepted sums are `S_p=1.0000005` and `S_t=1`: `a=2`, `c=0.5000005`, `q=0.75`, so the expected metric is exactly `0.2499995`. The first two rejected sums are `1.000002 > 1e-6`; the last row is rejected for its negative entry despite its near-unit sum. No normalization may be used to make a rejected row pass or to change the accepted expected value. |

### 2A. Float32 storage-stress fixtures frozen in revision 3

Every row in this subsection is first stored as float32 and then widened exactly to binary64. These fixtures test storage and validation, not a preferred model. Except for the invalid cases, `P=T`; this tests the exact oracle identity even when the represented sum is not exactly one. F11A-F11C are metric-only fixtures and are **not** eligible for repeated-outcome certificates because their target sums are not exactly `1.0`.

| ID | Frozen float32 construction | Frozen expected result |
|---|---|---|
| **F11A — K=8 inside sum tolerance** | First seven entries are `1/8`; the last is `1/8 + 2^-21`. All values are exactly representable in float32. | Binary64 sum is exactly `1 + 2^-21 = 1.000000476837158203125`, inside `1e-6`. Accept for metric evaluation and return exact `+0.0` because `P=T`. Do not normalize. |
| **F11B — K=16 inside sum tolerance** | First fifteen entries are `1/16`; the last is `1/16 + 2^-20`. All values are exactly representable in float32. | Binary64 sum is exactly `1 + 2^-20 = 1.00000095367431640625`, inside `1e-6`. Accept for metric evaluation and return exact `+0.0` because `P=T`. Do not normalize. |
| **F11C — K=16 outside sum tolerance** | First fifteen entries are `1/16`; the last is `1/16 + 2^-19`. All values are exactly representable in float32. | Binary64 sum is exactly `1 + 2^-19 = 1.0000019073486328125`, outside `1e-6`. Return a certification error and no metric value. Do not normalize or relax the rule. |
| **F12A — loader-looser sum** | `K=2`, `P=[0.5,0.5]`, `T=[0.5,0.5005]` stored as float32. | Widened target sum is approximately `1.0005000233650208`. This is inside the dataset loader's `1e-3` sum tolerance but outside the metric's `1e-6` rule. The metric itself must return a certification error. |
| **F12B — loader-looser negative entry** | `K=2`, `P=[0.5,0.5]`, `T=[-0.0000005,1.0000005]` stored as float32. | The widened negative entry is approximately `-4.999999987376214e-7` and the sum is approximately `0.9999999768371595`. The loader's negative allowance must not waive the metric's strict nonnegative rule. The metric itself must return a certification error. |

### F04 exact edges for N=5

`[(0,0), (0,1), (1,1), (1,2), (2,2), (2,3), (3,3), (3,4), (4,4), (4,5)]`.

### F05 exact edges and gaps for N=23

| Bin `b` | Edge `[lo,hi)` | Size | `q_b` | `C_b` | Gap `|q_b-C_b|` | Size × gap |
|---|---|---:|---:|---:|---:|---:|
| 0 | `[0,2)` | 2 | 0.1 | 0.5 | 0.4 | 0.8 |
| 1 | `[2,4)` | 2 | 0.2 | 0.5 | 0.3 | 0.6 |
| 2 | `[4,6)` | 2 | 0.3 | 0.5 | 0.2 | 0.4 |
| 3 | `[6,9)` | 3 | 0.4 | 0.5 | 0.1 | 0.3 |
| 4 | `[9,11)` | 2 | 0.5 | 0.5 | 0.0 | 0.0 |
| 5 | `[11,13)` | 2 | 0.6 | 0.5 | 0.1 | 0.2 |
| 6 | `[13,16)` | 3 | 0.7 | 0.5 | 0.2 | 0.6 |
| 7 | `[16,18)` | 2 | 0.8 | 0.5 | 0.3 | 0.6 |
| 8 | `[18,20)` | 2 | 0.9 | 0.5 | 0.4 | 0.8 |
| 9 | `[20,23)` | 3 | 1.0 | 0.5 | 0.5 | 1.5 |

The weighted numerator is `5.8`; division by `N=23` gives the frozen expected value.

## 3. Pre-registered repeated-outcome-draw certificate

### 3.1 Certificate fixture C01

Construct `N=2000` synthetic rows in ten consecutive blocks of 200 rows. For block `b=0,...,9`:

- `q_b = (b+1)/10`;
- every target row is `T_i=[q_b,1-q_b]`;
- every reference-model row is `P^R_i=[0.5,0.5]`, so `a^R_i=1`, `c^R_i=0.5`, and `q^R_i=q_b`;
- every arm-model row is `P^A_i=[0.1,0.9]`, so `a^A_i=2`, `c^A_i=0.9`, and `q^A_i=1-q_b`.

Confidences are tied within each arm, so original row order determines the ten 200-row bins.

The frozen mathematical reference values, with acceptance determined by §1A.2, are:

- reference metric: **0.25**;
- arm metric: **0.45**;
- arm-minus-reference delta: **0.20**, computed as one binary64 subtraction of the fully rounded totals.

| Bin | `q_b` | Reference gap `|q_b-0.5|` | Arm gap `|(1-q_b)-0.9|` | Expected paired hit difference `q^A-q^R = 1-2q_b` |
|---|---:|---:|---:|---:|
| 0 | 0.1 | 0.4 | 0.0 | +0.8 |
| 1 | 0.2 | 0.3 | 0.1 | +0.6 |
| 2 | 0.3 | 0.2 | 0.2 | +0.4 |
| 3 | 0.4 | 0.1 | 0.3 | +0.2 |
| 4 | 0.5 | 0.0 | 0.4 | 0.0 |
| 5 | 0.6 | 0.1 | 0.5 | -0.2 |
| 6 | 0.7 | 0.2 | 0.6 | -0.4 |
| 7 | 0.8 | 0.3 | 0.7 | -0.6 |
| 8 | 0.9 | 0.4 | 0.8 | -0.8 |
| 9 | 1.0 | 0.5 | 0.9 | -1.0 |

The reference gaps sum to `2.5`, the arm gaps sum to `4.5`, and equal bin weights give `0.25`, `0.45`, and delta `0.20` respectively.

### 3.2 Frozen random streams and draw order

- Replicates: **B=10,000 per stream**.
- Stream 1 seed: **20261221**.
- Stream 2 seed: **20261222**.
- RNG: CPython `random.Random(seed).random()`; record the CPython version in the certificate.
- C01 uses binary64 rows. Before drawing, assert that every target row has binary64 sum exactly `1.0`; all ten `q_b`/`1-q_b` pairs satisfy this condition. No row is normalized to achieve it.
- Iterate replicates outermost and rows in original index order innermost. Do not reseed per replicate.
- Draw exactly one uniform `u` per row per replicate and **share it between the two arms**.
- For each row, draw one outcome `Y` from the shared target row using cumulative target sums in class order and strict `u < cumulative` comparisons. If roundoff exhausts the row, select the last positive-probability class, never a zero-probability class. The predicted class does not affect `Y`; for each arm, set `hit = 1[Y = a_i]`.
- For this two-class fixture, the arm and reference predict different classes, so their hits must be complementary on every draw: `hit_A + hit_R = 1`.

These rules are frozen before any model result. Seeds, draw order, replicate count, and tolerances must not be changed after seeing output.

### 3.3 Frozen convergence criteria and Monte-Carlo tolerances

For each stream separately, and then for the difference between streams:

1. For each arm and bin, the mean sampled hit rate must converge to its frozen `q^A` or `q^R` value within **tau_hit = 0.002**. The absolute difference between the two stream means must also be `<= 0.002`.
2. For each bin, the mean paired hit difference `hit_A-hit_R` must converge to `1-2q_b` within **tau_pair = 0.004**. The absolute difference between the two stream means must also be `<= 0.004`.
3. The analytic metrics and delta must satisfy §1A.2 against frozen references **0.25, 0.45, and 0.20** respectively, independently of the outcome draws: inclusive absolute reference tolerance `1e-14` and identical bit patterns between conforming implementations. The delta is one binary64 subtraction of the two fully rounded totals, not a sum of per-bin deltas.
4. Sampled **signed** bin gaps must converge to `q-c`. Do **not** require mean legacy absolute ECE or its delta to equal the analytic values; absolute sampled bin noise has a different expectation.

For one stream, the maximal standard errors are:

- hit rate: `sqrt(0.25/(200*10000)) = 0.0003535533906`, using maximum Bernoulli variance `q(1-q) = 0.25`;
- paired hit difference: `sqrt(1/(200*10000)) = 0.0007071067812`, using maximum variance `1-(1-2q)^2 = 1`.

For the difference between two independent stream means, these maxima multiply by `sqrt(2)`, giving `0.0005` and `0.001` respectively. **tau_hit = 0.002 applies both to each stream's absolute deviation from the frozen expectation and to the absolute cross-stream difference; tau_pair = 0.004 applies analogously to the paired hit difference.** Thus each tolerance is at least `5.656` maximal per-stream standard errors and `4` maximal cross-stream standard errors. The tolerances are unchanged. This is an implementation/convergence certificate, not a coverage proof.

Any failure blocks adoption. There is no post-hoc seed, fixture, replicate-count, or tolerance tuning. A changed certificate requires a new protocol version and independent review.

## 4. First-adoption analysis and clean-checkout review

1. Retain fresh training-seed panels and seed-level paired Student-t intervals for `analytic_expected_hit_ece_v1`, NLL, Brier, and accuracy. Do not treat per-example replicates as independent training seeds.
2. Do not adopt M1 or another bootstrap without new simulations for this metric, including null coverage, power, partition sensitivity, small-group behavior, degenerate replicates, and Monte-Carlo error.
3. Track the implementation, synthetic fixtures, expected values, and hash manifest. A bare temporary directory containing only tracked public files must run all tests without network, GPU, ignored data, pool state, or skipped tests.
4. An independent reviewer, blinded to C10 and preferred arms, must reproduce the fixtures and C01 certificate and sign the output hash. The exposed manager has no rule or verdict role; any administrative approval is ministerial and cannot change the frozen formula or acceptance criteria.
5. The independent blinded real-data certificate required by §1B must also pass before adoption; synthetic fixtures alone are insufficient for real-data acceptance.
6. Adoption occurs only through a prospective, versioned protocol amendment applied uniformly to every arm in every subsequent panel. Legacy fixed-draw ECE remains diagnostic and frozen evidence remains unchanged.

## 5. C10 status and fresh-panel requirement

The accidental exposure of completed C10 summaries to the manager requires correction of any statement that no C10 metrics were inspected.

- **Any revised-rule promotion decision requires a fresh panel with fresh disjoint seeds and fresh direct-parent references on the same respective seeds.**
- Existing C10 runs are **descriptive only**. They must not be relabeled or used to evade the exposure through a post-exposure rule change.
- **Do not release the 15 old successors.**
- Fresh seeds will be chosen later by the blinded protocol owner **after metric certification**, without manager input. No fresh seed is selected in this document.
- Any fresh panel still requires equal steps, deterministic kernels, technical-validity checks, and a headroom/power certificate before execution.

## 6. External datasets and claims

The identity `q_i=t_i,a_i` requires a trusted target/outcome model. Synthetic oracle consistency does not establish external generalization, external calibration, or SOTA.

Each external dataset requires separate pinned outcome-model and target provenance, license review, outcome-model validation, independent reproduction, and the applicable external-baseline and claim-tier reviews. No external claim follows from this protocol or its synthetic fixtures alone.
