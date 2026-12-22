# pod-arch pre-registered arms — model/optimization/objective track (2026-12-22)

- **Seat:** `pod-arch` (branch `rig/pod-arch`, worktree `wt/pod-arch`)
- **Base:** rig/main `e5970d2da47ca708ccb2edf9da335b0ca2e753f7` at seat start (verified);
  subsequently rebased per lead directives onto `426d12b` (quarantine), then onto rig/main
  **`a3987d580cf3ee6e295ae6bd00a46778b0fcda8c`** (2026-12-22 ~22:10Z; includes `deb19b6`,
  `4e1a49b`, and the **landed k_max16 format support `a3987d5`** — byte-identical to the
  merge-ready commit `6fb794e15f0fd201d87d9bc29c8d9ebf417ec158`, verified by empty diff),
  and now rig/main **`70b7eb6a538fb8c9c1596811f3daca9666464297`** (2026-12-22 ~22:15Z;
  merge of pod-corpora's aggregate-only structural corpora tooling `f0ba7c0` — license
  census + external source smoke packs — on top of `a3987d5`; full exact-tree suites PASS
  per lead). Pre-rebase chains preserved at ref `backup/pod-arch-pre-a3987d5` (tip
  `afeb59b`); mapping `afeb59b → 66d3349 → 5510925`.
  **Next blocker per lead: SIQA/vocab/role pins — not format.**
- **PRIORITY RESET (lead, 2026-12-22 ~21:55Z):** all LR/batch sweeps stopped, **including
  the lr3e-5 arm (Arm A below) — cancelled, never submitted** (no GPU jobs have ever been
  submitted from this seat). Redirect exclusively to architectural/objective leaps:
  iterative readout, k_max16, capacity, probit/Brier/link. CPU evidence first; no GPU
  until lead routes.
- **Record correction (lead cited `cpu-sweep FAIL=1` in the reset):** that FAIL=1 was the
  superseded first sweep run (old script executed fixture-needing C++ binaries without
  their driver CLI args — usage errors, not model/test results; their Python drivers
  passed in the same run). Authoritative sweeps before script removal:
  `bg-pod-arch-cpu-sweep2-20261222-214937.log`, `...sweep3-...215230.log` (post-rebase),
  `...sweep4-...215639.log` — all `SWEEP_DONE FAIL=0`.
- **Ownership transfer (lead, 2026-12-22 ~22:00Z) — COMPLETED:** `evals/od-adapter/format.py`
  is owned by **pod-oov**. The k_max diff was exported at
  **`docs/research/pod-arch-kmax16-format-handoff.patch`**, rebased onto `4e1a49b` as
  merge-ready commit `6fb794e…` (branch `pod-arch/format-kmax16-4e1a49b`), and **landed on
  rig/main as `a3987d5`** (byte-identical content; full od-adapter suite 158 PASS/8 skip
  per lead). This branch carries **no format.py diff** vs rig/main and makes **no format
  edits**; the patch file is retained as the handoff record.
- **Status:** pre-registered before any GPU result is seen. Long runs route to Colab with
  checkpoint-out only after lead routing; Modal reserved for fast evals.
- **Constraints:** OD eval-only, aggregate-only reports, no raw publication; never train on
  OD rows; every pool job needs a clean detached exact-SHA worktree + hash manifest; never
  submit a root containing raw or nested data; lean exact-SHA records only (no frozen
  packets / review chains).
- **Missing input:** `docs/scaling/model-scaling-plan.md` does not exist anywhere in the
  repo (only referenced by `seats/pod-arch.md`). Its substance is covered by
  `logs/od-readout-probe-params.json` (capacity configs C1-C4, exact `compute_layout`
  replica asserted against pinned baseline 3,017,856).

## 0. Reference state (exact SHAs, aggregate-only)

| Reference | Definition | Key aggregate metrics | Evidence |
| --- | --- | --- | --- |
| **bfd (promoted)** | race data @ lr 1e-4, 38400 steps, seed 42; train job `bfd3fc6a`; ckpt sha256 `3bcea5cf23a5ebd23ab4d527be64649c39e90a4366aa2f37d6461dff0f36c329` | full2352: capability **45.052211**, intelligence **2.149721**, calibration **87.954700** | `logs/lead-bfd-promotion-decision-v3.json` (ACCEPT_PROMOTION_ELIGIBILITY_NEW_COMPLETE_REFERENCE, 2026-12-22T21:19:36Z); determinism `logs/lead-bfd-full2352-determinism-v3.json` |
| **P2 (full2352 leader, pending repeat)** | R1 data @ lr 3e-4, 38400 steps, seed 42; ckpt sha256 `644e83abc07c7fced3f693a6954dd5abfdbad525a2a826b7896570a0d99d2dac` | full2352: cap **45.563952**, int **3.094103**, cal **88.033802** (2352/2352, 41 recovered rows); **vs bfd +0.511741 / +0.944382 / +0.079101**; common2311 byte-metric identity PASS (45.512083/3.163216/87.860951) | `logs/reusable-od-eval-p2-result.json` (schema reusable-od-eval-result-v1, status PASS, 2026-12-22T21:59:14Z); merge report `logs/reusable-od-eval-p2-full2352-aggregate.json` sha `f5b77d50…`; lead board 21:59:53Z: **determinism repeat next, no promotion claim yet** |
| P1 (full2352, negative) | R1 data @ lr 1e-4 | full2352: cap **40.078**, int **0.141**, cal **80.016** — below bfd on all three | lead board 21:59:53Z |
| 2x2 context | data {race, R1} x LR {1e-4, 3e-4}, O1 a1_pool=1, b1/38400st/seed42 | score competence = **0.0 on all four cells**; choice competence > 0 only on R1 cells | same status file, `verified_contrasts` |

**Success criterion (mission):** choice or score competence > 0 / NMAE ratio < 1
(`nmae_ratio` = nmae / chance denominator; 1.0 = zero competence, 0.95 = 5 competence —
`logs/od_score_diagnostics.py:72-85`), or a clear capability+intelligence gain vs the
promoted bfd reference. **External val is not an OD oracle** (2x2 diagnosis).

**Reference-policy note (2026-12-22 ~22:05Z):** P2 now leads bfd at full2352 (above,
pending its determinism repeat; no promotion claim yet). Arms C and D below were
**pre-registered against the bfd reference (race data manifest `bfd3fc6a`)** and are not
retroactively re-based after seeing P2's result — the comparison reference and data
manifest for any routed arm is **lead's call at routing time**. P1 full2352 came in
negative (40.078/0.141/80.016), reinforcing that low LR on R1 data is harmful.

**Canonical protocol:** `--max-steps 38400 --time-budget 7200` (safety cap;
`num_steps==38400` verified on landing), seed 42, equal-step/same-provider comparisons
only, single change vs reference, determinism gate (two `--max-steps 200 --seed 42` runs
bit-identical) before any full run.

## 1. Arm table — re-ranked after PRIORITY RESET (architectural/objective leaps only)

~~Arm A (lr 3e-5 full38400 vs promoted bfd lr 1e-4)~~ — **CANCELLED by lead PRIORITY
RESET; never submitted.**

| Rank | Arm | Change surface | Hypothesis | Expected information gain | Readiness (CPU evidence) |
| --- | --- | --- | --- | --- | --- |
| **1** | **B: k_max16 readout head** | data/meta `k_max=16` + format (**landed on rig/main as `a3987d5`**); **zero model code change** | Unlocks K 9..16 rows excluded "pending K16 integration (per lead ruling)" (`evals/od-measure/decisionbank_pipeline.py:603,622`); census: **8,137 strict-valid rows, gt16:0** | **Highest**: opens an entire excluded row population; only arm that changes the addressable task space | **Training path implemented + tested on CPU** (§3.5: synthetic k_max=16 pack through train.cpp's exact host path, 22 checks ASan-clean, fail-closed controls); model-side layout proof §3.1. Blocked for GPU run only on SIQA/vocab/role pins + lead routing (§3.5 blockers) |
| **2** | **C: probit/Brier objective** | **zero code change**: `--brier-aux {0.25, 0.5}` (train.cpp:96,117,475 → model.cu:809-810) | Score competence = 0.0 and NMAE ratio ≥ 1 on every 2x2 cell; proper-scoring pressure is the most direct attack on the success criterion | **High**: targets the exact zero metric; cheapest possible arm. Risk: `brier_aux 1.0` was a dead axis on synthetic v162 — OD score rows are a different regime, genuine re-test | **READY**: plumbing verified §3.3; pre-registered weights {0.25, 0.5} vs bfd reference, equal steps |
| **3** | **E: iterative [DECIDE] readout** | new CUDA kernels in `src/model.cu` (~150 lines, gem-arch Gem 2 re-mapped, §3.4) | Fixed-R recurrent refinement of the readout state before emission; untried structural leap | **Moderate-high** as a pure architecture probe; gem-arch predicted −0.002..−0.010 nll on synthetic | **Tool gate verified** §3.4 (clang CUDA host-syntax PASS on current model.cu); kernel implementation not started; needs lead routing for GPU build |
| **4** | **D: C2-deep capacity** | **zero code change**: `--n-layers 8` (train.cpp:94,471-474; infer.cpp:222-225 mirror) | More depth for the K-way coupling integral | **Low-moderate**: size changes are a documented dead axis on synthetic v162; OD regime differs | **READY**: §3.2 host proof — all 5 pinned probe configs exact-match current `compute_layout`; C2-deep = 3,920,768 params, init deterministic |

**Readiness summary: three of the four remaining arms (B, C, D) are zero-model-code-change
config arms.** Only E requires new kernels. Param counts print at trainer startup
(train.cpp:483-485 `params=%d`, :610 `num_params_M`) as a built-in per-run param-count check.

## 2. Routing order (lead directive, 2026-12-22 ~22:05Z — supersedes my earlier recommendation)

1. **Arm B (k_max16) — FIRST arm, only after pod-corpora + pod-oov pins land.** Model-side
   proof ready (§3.1); format-side handoff patch with pod-oov (owner);
   `docs/research/pod-arch-kmax16-format-handoff.patch` stays on `rig/pod-arch` per lead;
   no further format edits from this seat. Lead already tasked pod-corpora with the
   K9..16 contract (board 21:54:05Z); pins not yet landed at doc update time.
2. **Arm C (probit/Brier, `--brier-aux 0.25`, then 0.5 per pre-registration) — SECOND**,
   after B. Zero code change; plumbing verified §3.3; single factor vs the promoted bfd
   reference (same race data manifest as `bfd3fc6a`, 38400 steps, seed 42, a1_pool=1,
   checkpoint-out).
3. Arms D (C2-deep) and E (iterative readout) remain pre-registered (§1, §3.2, §3.4) and
   run only as lead directs.

All LR/batch arms are cancelled per the latest reset — including the lr3e-5 arm, which was
never submitted (no GPU jobs have ever left this seat).

## 3. CPU evidence (all host-only; no CUDA device on this seat)

### 3.1 Arm B — k_max16 (model-side proof retained; format side handed to pod-oov)

Model side needs **zero code changes** — k_max is config-driven from `meta.json`
(`model_config_from_meta`) and `CudaModel::init` already accepts k_max ≤ 16
(`src/model.cu:1858` guard; `src/model.h` `kOptionPoolMaxK = 16`). Host proof
(`tools/kmax16_layout_cpu_test.cpp` via `tools/test_kmax16_layout.py`, ASan+UBSan clean,
retained in this branch):

- `num_params(k_max=8)` = **3,017,856** (exact pinned-probe match) → `num_params(k_max=16)`
  = **3,018,880**; Δ = **1,024** = `d*(16-8)` head block only.
- Seed-42 fills bit-identical at k_max=16; encoder prefix + first `d*8` head floats
  bit-identical vs k_max=8 (mu/tau/SSM tail re-drawn → **from-scratch arm, new checkpoint
  identity**; existing k_max=8 checkpoints cannot score K>8 rows).
- Readout smem at k_max=16: fwd **17,344 B**, bwd **34,308 B** < 48 KiB static limit.
- **Format side (ownership transferred to pod-oov per lead):** the default-preserving
  `k_max` parameterization of `evals/od-adapter/format.py` (`K_MAX_MODEL_CAP=16`,
  `_checked_k_max` fail-closed, `--k-max` CLI flag, default 8 = legacy bytes;
  `adapter.py` already width-agnostic) plus its test suite `evals/od-adapter/test_kmax16.py`
  (**16/16 PASS** at commit `1fd14a5`: default-8 byte-identity, k_max=16 pack, fail-closed
  K=17 / k_max∉[1,16], vocab tokens "9".."16", CLI end-to-end) are exported as
  **`docs/research/pod-arch-kmax16-format-handoff.patch`** (applies on rig/main `426d12b`).
  format.py is restored to rig/main state in this branch; pod-oov owns any landing.
- **Data contract status (pod-corpora @`f0ba7c0`, board ~22:05Z):** DecisionBank
  strict-valid allowlist **K9..16 = 8,137 rows** (K10: 5,676; K16: 1,684; rest small;
  **gt16: 0** — k_max=16 covers the entire K>8 population, validating the
  `kOptionPoolMaxK=16` cap); matches their v2 `k_over_max`. Census artifact
  `results/decisionbank-license-census-v1.json` sha `4be1e338…`.
  **Blocker chain status (updated ~22:15Z): format side LANDED.** The format
  k_max parameterization + 16 tests landed on rig/main as **`a3987d5`** ("Add
  fail-closed k_max16 format support", parent `4e1a49b`) — byte-identical to the
  merge-ready commit `6fb794e15f0fd201d87d9bc29c8d9ebf417ec158` (empty diff
  verified); lead reports full od-adapter suite **158 PASS / 8 skip** on rig/main.
  Pre-landing evidence (exact-SHA worktree `wt/pod-arch-format-kmax16` on
  `4e1a49b` + patch): `test_kmax16.py` **16/16 OK**; od-adapter discover
  **158 OK (8 skipped)** = 142 canonical + 16 new; od-measure discover **187 OK**.
  **Remaining blocker (updated ~22:25Z): SIQA data pins + lead merge/routing only.**
  **OOV vocab/role pins are READY**: branch `rig/pod-oov-kmax16-pins` @
  `212c1c997b5c44d4cec7f4c7f3f66af4e895f2e1` (parent exactly `70b7eb6`,
  fast-forward; 4 new files in `evals/od-repr/`, **zero collisions with this
  branch's files** — verified). Record `logs/od-repr-kmax16-role-pins-212c1c9.json`
  (aggregate-only, code_dirty=false, pins_match_all=true, identity_cpp_check=PASS):
  tokens "1".."16" all present (**0 appends; vocab SHA unchanged =
  `7622e1e3…`, the pinned O1 training vocab**); role_image@16 `8235788f…`
  (differs from k_max=8 as expected); checkpoint identity@16 `56ba5da6…`
  (old checkpoints **fail closed**, ASan PASS); **num_params@16 = 3,018,880 —
  independently cross-confirms this seat's host proof** (§3.1); 22 tests OK.
  GPU held until SIQA data pins land and lead merges/routes (lead).
  Pack spec: meta `k_max=16`, target row width 16, vocab single tokens `"9"`..`"16"`
  (roles fail-closed without them), role images recomputed at k_max=16, checkpoint
  identity (role+vocab+num_params) recomputed, fail closed on old-checkpoint mismatch.
  Note: synthetic generator `tasks/phase1/gen.py` has `K_GEN_MAX=6` — unaffected except
  target row width.

### 3.2 Arm D — capacity configs (NEW this turn)

`tools/capacity_layout_cpu_test.cpp` via `tools/test_capacity_layout.py` (ASan+UBSan
clean, 37 checks): **all five pinned probe configs from
`logs/od-readout-probe-params.json` exact-match the CURRENT `compute_layout`**:

| Config | Flags | num_params (pinned = current) | tok_emb | non-emb |
| --- | --- | --- | --- | --- |
| baseline | — | 3,017,856 | 2,097,152 | 920,704 |
| C1-wide | `--d-model 256 --n-heads 8 --d-ff 1024` | 7,837,952 | 4,194,304 | 3,643,648 |
| C2-deep | `--n-layers 8` | 3,920,768 | 2,097,152 | 1,823,616 |
| C3-wide-deep | `--d-model 256 --n-heads 8 --n-layers 8 --d-ff 1024` | 11,446,016 | 4,194,304 | 7,251,712 |
| C4-ff | `--d-ff 2048` | 5,377,152 | 2,097,152 | 3,280,000 |

- Init-valid + deterministic (two seed-42 fills bit-identical) at every config; host guards
  hold (d/H ≤ 380 attn tile; readout smem < 48 KiB at every config).
- C2-deep encoder prefix `[0, 2,999,296)` **bit-identical** to the baseline fill
  (per-layer RNG draws depend only on l) → from-scratch arm, new checkpoint identity.
- **Finding:** `docs/od-readout-o1-package.md` cites "ff2048 = 4,129,280 (1.37x)" — this
  disagrees with both the pinned probe JSON and current `compute_layout` (5,377,152).
  The probe JSON is authoritative; flagging so the stale figure is not cited for Arm D.

### 3.3 Arm C — probit/Brier objective plumbing (NEW this turn)

- `--brier-aux` fully plumbed: `src/train.cpp:96` (parse), `:117` (≥0 validation),
  `:475` (`cfg.brier_aux`) → `src/model.cu:809-810` (loss gradient
  `g += brier_aux * 2 p_k ((p_k − t_k) − Σ_j p_j (p_j − t_j)) / B`); default 0 = off.
- Pre-registered arm: `--brier-aux 0.25` (then 0.5 only if 0.25 shows signal — sequential
  looks prohibited; both weights pre-registered now, one final analysis), same race data
  manifest as `bfd3fc6a`, 38400 steps, seed 42, a1_pool=1 (match bfd arm manifest),
  checkpoint-out. Success read: score competence > 0 or NMAE ratio < 1 on full2352
  aggregate eval, or capability+intelligence gain vs bfd (45.052211 / 2.149721).
- Dead-axis history honored: `brier_aux 1.0` lost on synthetic v162 (gem-arch.md); the
  pre-registered weights deliberately avoid 1.0 and the OD regime differs.

### 3.4 Arm E — iterative [DECIDE] readout (tool gate NEW; design re-mapping required)

- **CPU tool gate verified:** `clang++ -x cuda --cuda-host-only -nocudainc -nocudalib
  -fsyntax-only` (with the stub `cuda_runtime.h`/prefix from
  `tools/test_gem4_readout.py::TestCudaHostSyntax`) **PASSES on the current
  `src/model.cu`** at `b956468` — any future kernel surgery gets a real host syntax gate
  before GPU build. Full kernel correctness still requires the routed GPU build +
  determinism gate.
- **Design re-mapping required:** gem-arch.md Gem 2 predates the current readout stack
  (loop14-combo pooled probit head + `[DECIDE]`→`W_head` softmax fallback +
  `a1_pool` runtime mode). Per `docs/od-readout-o1-package.md`'s summary of
  `logs/od-readout-probe-pool.json` (probe code `d09565e`), pool_ok=0 on 100% of observed
  OD batches at probe time — i.e. the **`[DECIDE]` fallback path was the effective OD
  readout** then. The arm design must therefore (a) state which path the fixed-R cell
  refines (candidate: the `[DECIDE]` hidden state after `ln_final`, before
  `head_forward_kernel` — affects the fallback path; refining pooled option vectors `o_k`
  is the variant for the pooled path), and (b) re-verify pool_ok rates on current code
  before submit (pre-registered gate). Params per gem-arch: +12.7k (W1/W2/W3 [d,rb=32]
  shared across R=3 iterations + step emb) — inside envelope; latency impact to be
  measured on the routed build (O1 batch-1 latency reference ≈ 4.5 ms from the 2x2
  external metrics, not the synthetic 1.5 ms envelope).

### 3.5 Arm B — k_max16 readout-TRAINING path, implemented + tested on CPU (NEW, answers lead's directive)

Lead asked (~22:20Z): implement/test the actual k_max16 readout-training path or report
the concrete blocker; do not treat docs+layout tests as a GPU-ready arm. Response: the
training path is **config-driven end-to-end, so the implementable CPU surface is the
pack→meta→dataset→config→layout chain** — now implemented and tested end-to-end on a
synthetic pack; the remaining untested link (CUDA kernel execution) is blocker-listed below.

**Implemented:** `tools/kmax16_train_path_cpu_test.cpp` + driver
`tools/test_kmax16_train_path.py`. The driver builds a **synthetic k_max=16 pack with the
LANDED format.py CLI** (`--k-max 16 --emit-option-roles`, rig/main `a3987d5`; items with
K=16/10/2, synthetic only — no OD rows), then the C++ test replicates **train.cpp's exact
pre-init host path** (src/train.cpp:378-402, 470-475):

1. `load_meta(dir)` — meta.json + vocab.json parse, k_max range check, vocab_sha256
   recompute, and `option_roles_detail::load_roles` **role-contract validation at
   k_max=16** (fail-closed) — common.h:376.
2. `Dataset::load(dir, split, meta.k_max)` — target row width must equal meta k_max,
   K ∈ [1,16], target rows sum to 1 over first K and are zero beyond K — common.h:457.
3. `model_config_from_meta(meta)` — cfg.k_max=16 flows from pack meta into the model config.
4. `param_init::compute_layout(cfg)` — head block widens to `[d,16]`;
   num_params(16) − num_params(8) = d·8.

**Test evidence (22 checks, ASan+UBSan clean via clang++, synthetic pack V=49):**
```
load_meta: k_max=16 vocab_size=49 vocab_sha256=ce9c756149a9… role_image_sha256=bf041a09b1da… option_numbers=1..16 OK
Dataset::load: train N=3 val N=3 k_max=16 max_K=16 target_width=16 validated (rows sum to 1 over first K)
model_config_from_meta + compute_layout: cfg.k_max=16 head=[128,16] num_params=928000 (delta vs k_max=8: 1024 = d*8) init cap kOptionPoolMaxK=16 OK
KMAX16_TRAIN_PATH_OK checks=22
```
Negative controls (inside the 22 checks + driver): `Dataset::load` at expected_k_max=8 on
the k_max=16 pack **fails closed** (width binding); format.py CLI `--k-max 17` **fails
closed** (landed cap).

**Concrete blockers for the actual GPU training run (the one untested link — CUDA kernel
execution at k_max=16):**
1. **GPU held by lead** until SIQA/vocab/role pins are ready (lead directive ~22:05Z) — no
   routing GO exists; no GPU job has ever been submitted from this seat.
2. **No CUDA toolkit on this seat** — `src/model.cu` cannot be compiled locally
   (CMakeLists.txt fails closed without nvcc, by design); kernel execution at k_max=16
   (init guard, head/probit smem at runtime, option-pool spans to 16) can only be verified
   on a routed GPU build. Host-side formula proof stands (§3.1: smem 17,344/34,308 B).
3. **Real training data pins not landed**: SIQA/K9..16 + OOV vocab/role pins are still with
   pod-corpora/pod-oov (8,137 K9..16 rows census'd @f0ba7c0). The synthetic pack above
   validates the path mechanics; a real arm needs the pinned packs.

**What this evidence does NOT claim:** no GPU run, no kernel execution, no training result,
no quality claim. It proves the data→config→layout training path is implemented, wired, and
fail-closed at k_max=16 on CPU; the GPU build + pinned packs are the remaining steps.

## 4. Standing design requirements (all arms)

- Equal-step (38400) / same-provider comparisons only; cross-job latency cells invalid.
- Determinism plan: bit-identical `--max-steps 200 --seed 42` repeat before any full run;
  full-run restart fingerprint after preemption; `num_steps==38400` verified on landing.
- Param-count checks: host proofs §3.1/§3.2 + trainer startup print (train.cpp:483-485,
  :610); checkpoint header `num_params`/payload and `role_image_sha256` verified against
  local meta+CLI before submit.
- ASan/UBSan on host C++ controls (clang++ path verified); canonical repo suites
  zero-regression via `python3 -m unittest discover` over `tools/`, `evals/od-adapter/`,
  `evals/od-measure/` (custom sweep script removed per lead; pre-removal sweep logs cited
  in header).
- Every pool job: clean detached exact-SHA worktree (`rig-exact-wt`) + hash manifest;
  never submit a root containing raw or nested data; checkpoints return via
  checkpoint-out; aggregate-only collectors.
- No frozen packets / review chains; lean exact-SHA records only. No sequential looks:
  all weights/variants pre-registered above, one final analysis per arm.
