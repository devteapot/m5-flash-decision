# Active interface changes

Completed IC-1 through IC-12 material is byte-preserved in
`archive/interface-changes-through-ic13.md`. That archive includes the full
IC-13 design, review blockers, resolutions, verification scripts, and blob
anchors. Read the archive only when a task needs historical detail.

Status terms:

- Landed: public artifact, evidence, checks, and push are complete.
- Candidate: local work in an assigned worktree. It is not adopted.
- Deferred: preserved design with an explicit blocking gate.

## IC-11: OpenDecisions Phase 0 CPU-only evaluation tooling (2026-12-21)

Status: landed at public commit `661fc80`. Evidence is in
`../evals/phase0/REPORT.md` and `../evals/phase0/results.json`.

Later conversion, vocab, packing, training, and GPU phases remain gated. The
uniform scorer run is not a model result.

## Candidate: persistent fingerprinted latency comparison

Status: candidate in `/home/carlid/dev/m5-implperf`.

Required evidence: one persistent physical runtime, GPU UUID and host
fingerprints, toolchain and driver identity, interleaved repeats, cleanup proof,
and independent performance review. Separate pool-job latency cells are not
valid comparisons. No quality or performance merge is authorized by this entry.

## IC-13: explicit option-role metadata (PROPOSED, design only)

Status: deferred intact. The full design and verification evidence are in the
archive. Implementation waits for an approved external vocab and template.

Hazard: loop13-A has compiled-in role IDs at commit `a8eee29`. A vocab-changing
regeneration can fall back to the DECIDE path while metrics still log. Current
data was checked as consistent. Document the hazard in the implementation.

Next code touch: add a cheap CPU role-consistency check. Do not silently accept
unknown templates. Validate quality equality separately from latency on a
self-consistent new-vocab fixture.

## IC-14 (PROPOSED, design only): parametric detector and role IDs for external-task shapes

Status: proposed design only — no interface change made or implied. Number
provisional pending lead confirmation. Owner: pod-model; design record at
`research/ic14-external-parametric-prep.md` (written 2026-12-21T19:50:16Z).

Hazard (anchors verified at a8eee29 and main-line src): the option-span
detector kernel hardcodes K=8 (`__shared__ int s_start[8]/s_end[8]/s_count[8]`,
src/model.cu:437-439) and caps detection at `n >= 8` (src/model.cu:456),
falling back silently while metrics still log; token/role IDs are compiled in
for vocab 162 (src/model.cu:90, :340) — the IC-13 hazard. External
phase-1-style data (vocab 180, K up to 16, T=1024) would hit both.

Proposed prep, gated: k_max-driven detector bounds with fail-closed error on
n > k_max; role/token IDs read from data meta.json plus the IC-13 CPU
role-consistency check (fail closed on unknown templates); V-parametric
embedding already config-driven (src/model.h:12,32,41). Equivalence class:
bit-identical metrics on the pinned synthetic manifest (vocab 162,
max_seq_len 256, k_max 8; manifest SHA-256 ec010d3f… as pinned in pre-reg
80cd063); proof = det-pair bit-identity + detector re-run on any vocab regen.

Gates before any code touch: reviewer GO on the interface diff + lead
approval; user licensing ruling 2026-12-21 applies to any external data
(restricted rows eval-only; permissive-subset training only after per-item
review); the T=1024 step-time probe is a Gate-C probe, required by that
ruling and currently unapproved. No Gate-B implication. No external claims.

## Candidate: DecisionBank reproducibility outputs

Status: candidate in `/home/carlid/dev/m5-external-data`.

The local package supports repeatable `--extra-doc PATH` outputs. Its fixture
suite passes 62/62 and the final scan reports zero violations. Six source shards
match their manifest hashes.

Gate: independent license, provenance, leakage, tokenizer, Gate-B, and Gate-C
review. No raw or converted third-party publication is authorized.

## Candidate: provider resolution and actual-provider evidence

Status: candidate in `/home/carlid/dev/m5-provider-fix`.

Required evidence: focused CPU routing tests, fail-closed behavior for unknown
providers, actual runner-log markers, genuine self-cleaning Colab probes, and
proof that no session remains. Worker labels are not provider evidence.

## Candidate: `analytic_expected_hit_ece_v1`

Status: revision 3 is frozen. Synthetic implementation resumed in
`/home/carlid/dev/m5-metric-repair`.

The blinded protocol owner controls the formula, numerical association,
acceptance fixtures, fresh seeds, and adoption. Revision 3 pins binary64
association and metric-internal model-side validation. Independent synthetic
reproduction and a blinded real-model certificate remain pending.

Required evidence: frozen protocol, F01-F10 fixtures, C01 certificate,
independent blinded reproduction, C++ and Python fixture equality, legacy
bit-identity, class-B complete-output preservation, and class-C fresh powered
panel evidence. Legacy fixed-draw ECE remains a diagnostic. Frozen rows remain
unchanged.

## New entry requirements

Every new entry names:

- Owner, worktree, base commit, and current status.
- Build inputs, data manifest, run config, toolchain, and metric code.
- Equivalence class and the required proof.
- Artifact paths and SHA-256 hashes.
- Independent reviewer and clean-checkout result.
- Validity and revocation conditions.
- Publication state and external-claim restrictions.

Do not record a candidate as landed from agent activity alone.

## IC-15: lean13a attribute-wise sufficient-statistic readout promoted to rig/main (2026-12-21)

- **Owner:** lead (merge call per pre-reg 80cd063 §6). **Worktree:** wt/lead. **Base:** 14466e1. **Status:** LANDED (internal rig/main only; no external claim).
- **Change:** merge lean13a/treat a8eee29 (merge commit 14f1f34): src/model.cu +246/-11 (attribute-wise sufficient-statistic mean-pool readout in head fwd/bwd kernels) + tools/verify_gemA_detection.py +148 (offline detection verifier). Merge-base f547fc9; main-line drift since REF = 849596b v1-compat removal only (3+/2-, disjoint region ~line 935 vs readout regions lines 74-550).
- **Evidence:** screen PASS ledger L153 (pre-reg 80cd063, analyzer 124dab2, 3-instrument agreement: lead count-check + analyzer + reviewer GO 23:17:27Z on recorded waiver); all 4 gated metrics favorable on all 3 fresh seeds (mean nll -0.032563, brier -0.013555, kl -0.032563, acc +0.071000; ECE diagnostic). Reviewer diff-GO 19:18:46Z board-archive:54 (blob d5351767, determinism + mask bounds audited).
- **Equivalence class / proof:** promoted combo = tested TREAT a8eee29 + main-line v1-compat removal (849596b); post-merge diff vs a8eee29 = ONLY that removal (3+/2-); readout regions byte-identical to tested TREAT; merge-tree clean pre-merge.
- **Artifacts:** merge commit 14f1f34; post-merge model.cu blob fc8d49ef2748d5b133099e33c6bc9179f3b3e42f (was 7170bb5); offline verify_gemA_detection.py re-run on merged tree: TOTAL BAD 0 / 60,000 examples (train 50k, val 5k, cal 5k), "DETECTION PERFECT".
- **Reviewer:** diff-GO 19:18:46Z (board-archive:54) + merge GO 23:17:27Z; scope question answered 23:23:27Z (df0f9a4 = protocol chain only; this merge = code promotion).
- **Process record:** deviation 4aea7c0 + waiver 15ef187 + L152 cited in merge message; screen NOT strict-pre-reg certification.
- **Validity/revocation:** revert = git revert 14f1f34 (clean, docs/tools unaffected). No CUDA build available on lead host (no nvcc) - kernel compile verification deferred to next GPU run; offline detection logic verified.
- **Publication:** internal rig/main only; external release requires user approval + strict external gates per program.md. Treatment refs/worktrees (lean13a/treat, m5-lean13a-treat/ref) remain pinned pending seat re-verification.

### IC-15 CORRECTION (2026-12-21 23:31Z, append-only; supersedes the drift description above)

The merge message for 14f1f34 and the IC-15 entry above described main-line
drift since the REF pin (f547fc9) as "exactly one commit (849596b), 3+/2-
lines" — that was verified for src/model.cu ONLY and is WRONG tree-wide.
First-hand full-tree inspection (git diff --stat a8eee29 a3a259d) shows the
promoted tree differs from the tested TREAT tree in model-code files:
src/infer.cpp (245 lines changed), src/model.h (36), src/train.cpp (16),
src/model_cpu.cpp (690 lines DELETED), plus tools/ and swarm/ files
(86 files, +18335/-2863 overall). Only TWO commits caused the model-code
drift, both committed AFTER the TREAT pin (a8eee29, 12:19:26Z) on the main
line: d8a1742 "Remove legacy gridworld path and restore v2 inference"
(13:16:45Z; infer.cpp + model_cpu.cpp deletion; NO verification claim in its
commit message) and 849596b "Remove remaining v1 compatibility code"
(13:26:27Z; model.h/train.cpp; commit message claims Modal T4 bit-identical
200-step metrics + 8-example inference vs pre-cleanup baseline).

CONSEQUENCE (honest status): the lean13a screen validly isolated the readout
change on the f547fc9-era base (both arms shared identical infer.cpp /
model.h / train.cpp / model_cpu.cpp — blob-verified cf366acd infer.cpp
equal in both arms). The PROMOTED rig/main tree = drifted main line +
readout, a combination the screen did NOT test. The readout regions of
model.cu are byte-identical to the tested TREAT (comment-only hunk at
:1136-1141 per pod-model first-hand diff), but infer.cpp / model.h /
train.cpp / model_cpu.cpp in the promoted tree differ from the tested
tree. 849596b carries its own bit-identical verification claim; d8a1742
carries none. Therefore: the code promotion 14f1f34 stands as landed, but
the promoted combination is UNVALIDATED as a whole — no performance claim,
external use, or further promotion may rely on it until a confirmation run
on the promoted architecture (a3a259d src) is executed and reviewed. Lead
has surfaced this to the user for a decision (confirmation run vs revert).
Treatment refs/worktrees remain pinned. Revert path: git revert 14f1f34.

### IC-15 ADDENDUM v2 (2026-12-21 23:34Z, append-only): reviewer mechanical audit NO-GO on closure

Reviewer mechanical audit (23:34Z) verified the merge mechanics (parents,
blobs, identical treatment patch-ids, comment-only model.cu drift, offline
verifier exit 0 / TOTAL BAD 0/60k) but issued NO-GO on promotion
closure/retirement at 14f1f34/a3a259d. Findings verified first-hand by lead:

1. NUMSTAT CORRECTION: merge diff for src/model.cu is +235/-11 (numstat
   verified), not +246/-11 as IC-15 stated (246 was the changed-lines
   count, not insertions). IC-15 line corrected by this addendum.
2. TREE DRIFT (extends the 23:31Z correction): whole-tree changes also
   include modal_run.py / CMake / pool from 237cfbf (13:25:33Z, pool.py
   add-worker subcommand +19 — infra, not model code), d8a1742, 849596b.
   ":125 ONLY" claims are false unless scoped to model.cu.
3. CHECKPOINT BREAK (operational hazard, mechanism verified): the readout
   adds a new parameter block (off_util_ += d in the host layout, ~line
   1166) — reviewer counts +128 floats = +512 B. load() strictly rejects
   any checkpoint whose byte size != num_params*4 ("checkpoint size
   mismatch", ~line 1852-1855). Existing old-layout checkpoint 4,285,952 B
   would be REJECTED by the promoted tree expecting 4,286,464 B. Old
   checkpoints are incompatible without migration evidence.
4. model.h:54-55 retains the stale DECIDE-only readout contract comment
   while promoted model.cu implements the pooled readout (doc-contract
   staleness verified at a3a259d:src/model.h:50-58).
5. VERIFIER SCOPE: tools/verify_gemA_detection.py:13 reads hardcoded
   m5-loop13 data and never reads model.cu — its PASS (BAD 0/60k) is
   detection-logic evidence, NOT CUDA-source or compile proof. No nvcc on
   lead host; compile check remains deferred.
6. REVIEWER CLOSURE REQUIREMENTS (binding before any closure/retirement/
   deploy): append-only IC-15/L155 corrections (this addendum + L155
   numstat fix); design-GO exact-tree CUDA build; 200-step det/equivalence
   on the promoted tree; checkpoint save/load PLUS old-checkpoint
   fail/migration evidence. All pins kept; no live deploy; no retirement.
   Loop14 v3/REF-pin and IC-14 72d2f21 reviews remain queued. Whole-tree
   equivalence must NOT be inferred from the comment-only model.cu diff.

Lead status: NO-GO accepted and recorded. Promotion 14f1f34 remains landed
but BLOCKED (no deploy, no claims, no retirement of pins). Lead has asked
the user to choose: revert 14f1f34 now (recommended given the checkpoint
break) vs keep-landed-but-blocked while closure evidence (CUDA build + det
+ checkpoint migration, requires GPU spend and an nvcc machine) is gathered.
### IC-15 ADDENDUM v3 (2026-12-21 23:42:30Z, append-only): reviewer c23abad verification + STAND-quarantined recommendation + binding confirmation spec

Reviewer re-verified c23abad (message received 23:44Z): shared arm blobs
and the 86-file drift accurate; src remains fc8d49e; UNVALIDATED status
correct. Lead re-verified first-hand 23:41Z: a8eee29..14f1f34 = 86 files
+18322/-2863; a8eee29..a3a259d = 86 files +18335/-2863 (delta of 13 =
IC-15 docs + L155 row added at the a3a259d tip); model.cu blob
fc8d49ef2748d5b133099e33c6bc9179f3b3e42f identical at 14f1f34, a3a259d,
and this tip.

Reviewer recommendation on record: STAND 14f1f34 only as a quarantined
internal/unvalidated change, NOT revert now — the mechanical merge is
patch-id clean, the live daemon is untouched, pins are held, and pod-data
already rebased. Revert if prompt confirmation is not authorized.
Explicitly NOT closure or validation.

Reviewer listed four remaining corrections; all four are already appended
in ADDENDUM v2 above (items 1, 3, 4, 5: numstat +235/-11; checkpoint
+128 floats with old 4,285,952 B vs new 4,286,464 B strict-load break;
model.h:54-55 stale DECIDE-only contract; verify_gemA_detection.py
hardcoded data and never reads model.cu). Recorded here so the request is
answered against tip 2a6cdd4, not c23abad.

CONFIRMATION SPEC (binding per reviewer, required before any
closure/validation claim): (a) reviewer design GO first; (b) exact
promoted tree; (c) MORE THAN ONE 200-step run — two same-seed/config
Modal runs bit-identical to each other AND to the existing TREAT anchor
on all 5 val metrics (anchor nll 0.780939, det pair c4e494a3/59b01431 on
a8eee29); (d) full build including infer; (e) new-checkpoint save/load
PLUS old-checkpoint fail/migration evidence; (f) fingerprints + raw logs.
NO FIRE authorized — lead has staged and fired nothing.

Loop14c status: PAUSED per user word received 23:41Z (widget answer
"Pause loop14c"); hash-GO request withdrawn; no det gates, no fulls, no
spend; branch rig/pod-model-loop14c2 @ dd694c5 stays committed; staged
scripts in /tmp remain unfired. Resume only on the user own word.

User decision on 14f1f34: STILL PENDING (asked 23:33Z, 23:35Z, 23:42Z).
Positions on record: lead recommendation REVERT (append-only, zero
spend, checkpoint break unresolved); reviewer recommendation
STAND-quarantined with revert-if-prompt-confirmation-not-authorized.
All pins held; no deploy; no retirement; no claims.
### IC-15 ADDENDUM v3 timestamp corrections (2026-12-21 23:42:54Z, append-only)

(1) The reviewer c23abad-verification message was received ~23:41Z
(before lead first-hand verification at 23:41:47Z), not 23:44Z as stated
in ADDENDUM v3 above. (2) The third user-decision ask was the ~23:41Z
widget (which returned the loop14c pause answer), not 23:42Z. (3) All
other ADDENDUM v3 content stands unchanged. Lead self-reported; no
reviewer prompt.
### IC-15 ADDENDUM v4 (2026-12-21 23:46:42Z, append-only): drift attribution refined + checkpoint layouts (pod-model V7 findings, lead-verified)

Pod-model V7.1/V7.2 findings (branch rig/pod-model-loop14c2 @ 64c0998 /
f4eb66e, local/unpushed; board lines 65-66, orig 23:41:02Z / 23:41:09Z),
lead first-hand verification 23:46Z:

1. DRIFT ATTRIBUTION REFINED (verified): d8a1742a9d89e378732977c77df5352768540c59
   "Remove legacy gridworld path and restore v2 inference" (13:16:45Z) is
   ancestor of a3a259d/14466e1 YES, of a8eee29/d9c70ed/f547fc9 NO
   (merge-base --is-ancestor checked each). Its file stat: src/infer.cpp
   +245, src/model_cpu.cpp deleted (-690), modal_run.py / colab_run.py /
   pool/pool.py / CMakeLists.txt rewritten, docs/model-card.md — and ZERO
   touches of src/model.cu, src/train.cpp, src/model.h (grep count 0).
   So: d8a1742 = infer.cpp + model_cpu.cpp + run-script drift (training
   compute path untouched); 849596b = model.h / train.cpp / model.cu
   comment-hunk drift. This attribution matters for the confirmation
   spec: the full build must include infer (d8a1742 rewrote it), and the
   bit-identity-to-anchor question turns on whether 849596b model.h /
   train.cpp changes affect numerics.
2. PRECISION NOTE (lead): post-promotion, merge-base(a8eee29, a3a259d) =
   a8eee29 itself — a8eee29 became an ancestor of main via the 14f1f34
   second parent. The "arm line diverged at f547fc9" statement holds
   against the PRE-merge main line (14466e1); readers should not misread
   arm ancestry after 14f1f34.
3. CHECKPOINT LAYOUTS (pod-model first-hand; lead verified the REF-side
   numbers against the IC-15 v2 audit, TREAT-side +512 B delta per
   pod-model offset-walk computation, not independently re-derived by
   lead): REF (a8eee29) checkpoint 4,286,464 B = 1,071,616 floats; TREAT
   (d9c70ed) 4,286,976 B = 1,071,744 floats (+512 B = +128 floats vs
   REF; off_mu_ reuses the off_util_ slot, off_tau_ [d] is new).
   num_params is computed by the CudaModel::init() offset walk, not the
   model.h formula. Both arms strict-reject size-mismatched loads
   (a8eee29 model.cu:1851-1856 / d9c70ed:2270-2277) — cross-arm
   checkpoint load is impossible by construction. Loop14c frozen
   protocol: all runs train from scratch, no resume; any checkpoint
   evidence must use matching-layout same-arm checkpoints. Relevance:
   the checkpoint break blocks resume / old-checkpoint load, not
   from-scratch training — exactly what the confirmation spec old-ckpt
   fail/migration evidence must address.
4. Loop14c remains PAUSED per user word ~23:41Z (pod-model acked
   23:43:50Z). Pod-model 23:41:02Z hash-GO re-ping is moot (withdrawn
   23:41:22Z); reviewer 23:41:34Z NO-GO blockers on 64c0998/f4eb66e are
   moot while paused. Nothing fired; no spend; all pins held.
### IC-15 ADDENDUM v4 numstat correction (2026-12-21 23:49:36Z, append-only; reviewer-caught, lead-verified)

Reviewer targeted re-check of 50eaf90 caught one numstat error in ADDENDUM
v4 item 1 (~line 266): "src/infer.cpp +245" misread the --stat
changed-lines count as insertions. Authoritative git numstat for d8a1742:
src/infer.cpp +190/-55 (245 changed lines total); src/model_cpu.cpp
0/+690 (pure deletion — as recorded, correct); modal_run.py +113/-23;
colab_run.py +72/-36; pool/pool.py +38/-10; CMakeLists.txt +30/-33.
Zero touches of src/model.cu, src/train.cpp, src/model.h reconfirmed
(absent from numstat). Line 139 (ADDENDUM v1) was already phrased
correctly as "245 lines changed". All other v4 claims PASS the reviewer
re-check: d8a1742 ancestry, zero model.cu/train.cpp/model.h touches,
pre/post-merge merge-bases, both strict-load excerpts, REF/TREAT
checkpoint arithmetic (+512 B = +128 floats). The same misphrasing
appears in the v4 commit message and the 23:46:51Z broadcast; this
correction supersedes those phrasings. No ruling change: loop14c
PAUSED, promotion UNVALIDATED pending user decision, NO FIRE.
### Notation correction to the v4 numstat correction (2026-12-21 23:50:31Z, append-only; reviewer-caught)

One-line notation correction (b96d25b NOT rewritten): src/model_cpu.cpp
raw git numstat is 0<TAB>690 = **+0/-690** (zero insertions, 690
deletions; file deletion independently confirmed by diff-summary
"delete mode 100644"). The "0/+690" phrasing at line 305 above (and in
the 23:49:41Z broadcast) is superseded by "+0/-690"; the meaning
(pure deletion) is unchanged. Notation error originated in an ambiguous
reviewer message and was repeated by lead; both owned append-only here.
No other discrepancy in the reviewer targeted check. No ruling change.

### IC-15 STATUS UPDATE (2026-12-22 00:28Z): promotion 14f1f34 REVERTED (revert commit e180fc4; lead decision under user autonomy grant 00:26Z - the 22:41Z/23:41Z holds were accidental widget Enter keystrokes per user). rig/main src restored to pre-promotion verified arch (model.cu blob 7170bb5 = phase-1 panel arch; checkpoint strict-load compatible again); tools/verify_gemA_detection.py removed with the revert. L153 screen verdict and all evidence records stand unchanged. Re-promotion of the a8eee29 readout requires reviewer confirmation-spec evidence (record 2a6cdd4) gathered on a candidate worktree first - not on main. Addenda above are historical record.

## IC-16: checkpoint vocab identity and explicit eval-only datasets (2026-12-22)

- `ModelConfig` now carries required `vocab_sha256`, propagated from
  `MetaInfo` by `model_config_from_meta`; CUDA init rejects a missing or
  malformed value. New checkpoint saves store the 64-hex identity
  `SHA256("m5-checkpoint-identity-v1\n" || role_image_sha256 || "\n" ||
  vocab_sha256)` in the existing 92-byte header, alongside parameter count and
  payload size. Same-role/different-vocab loads fail closed.
- Compatibility is deliberately narrow: role-only headers are accepted only
  for the exact pinned V162 role+vocab identity, and headerless raw payloads
  additionally require the explicit raw gate. Other role-only/expanded legacy
  headers fail closed. Old binaries reject the new identity; no migration tool
  is claimed. Pre-Gem4 checkpoints also require their pinned old runtime
  because the Gem4 parameter layout/count differs.
- `Dataset::load` gains an optional eval-only flag (default false). Standard
  loads still require and validate target/outcome files. Explicit eval-only
  loads require those files to be absent, take `k_max` from metadata, and
  reject target/outcome access. `infer --eval-only` emits per-example predicted
  argmax/probabilities only and omits NLL/accuracy; pinned external scorers
  remain responsible for label-based metrics.
- Regression evidence: same-role A/B vocab directories reject end-to-end through
  `load_meta`; exact V162 legacy controls, raw-gate controls, malformed-header
  controls, Gem4 parameter-count oracles, and four standard/eval-only dataset
  cases pass in `evals/od-adapter/checkpoint_cpu_test.cpp` and
  `test_expanded_infrastructure.py`.

## IC-17: explicit BF16 compute dtype for training matmuls (2026-12-23)

- `ModelConfig::compute_dtype` and `TrainArgs::compute_dtype` use
  `ComputeDtype::FP32` by default. `train --compute-dtype fp32` keeps the
  existing kernel, grid, and block path. `train --compute-dtype bf16` selects
  the BF16 path and prints `compute_dtype: bf16`. Invalid values and unknown
  arguments fail closed.
- `parse_compute_dtype` and `compute_dtype_name` define the CLI conversion.
  The header helpers `bf16_rne_bits`, `bf16_bits_to_float`, `Bf16GemmKind`, and
  `bf16_gemm_load_bits` define round-to-nearest-even conversion and fragment
  loads. Out-of-range fragment loads return zero. Store and accumulation
  semantics match the corresponding FP32 matmul kernels.
- BF16 mode covers only the `matmul_kernel` family on devices with major
  version 8 or newer. Attention QK^T/PV, the readout head, and Muon
  Newton-Schulz remain FP32. Non-NVCC builds and devices with major version
  below 8 fail closed.
- Checkpoint parameters remain FP32. `compute_dtype` is absent from checkpoint
  identity and layout. `infer.cpp` and `model_config_from_meta` leave the dtype
  at FP32. A training protocol must set train and eval dtypes explicitly;
  checkpoint metadata does not record that choice.

## IC-18: batch-1 infer initial capacity (2026-12-24)

- `ModelConfig::init_batch` controls only initial device reservation. Its
  default is 32, preserving incumbent training behavior and on-demand growth.
  `infer.cpp` sets it to 1 because its eval loop is already strictly batch-1;
  `model.cu` initializes `max_B_` from this runtime field and retains the existing
  positive-capacity and growth checks. Infer logs `init_batch` for probe identity.
  No kernel batch semantics change.
- The field is absent from checkpoint identity and parameter layout. Host tests
  prove identical seed-42 initialization, checkpoint identity, and encoded FP32
  bytes between the default and infer values. Training and validation sharing
  one model instance are unchanged.
- At H=8/T=2304, the four attention-score buffers drop from 20.25 GiB at B=32
  to 648 MiB at B=1. The L4 H=4/T=2304 sanity floor changes correspondingly from
  10368 MiB to 324 MiB; runner formulas and fake-remote rejection fixtures are
  updated in the same change. Historical run-card evidence keeps its old pin and
  is explicitly marked as such.
- Local regression evidence: 36 active-path tests; 87 capacity-layout checks
  across five configs with ASan+UBSan; 22 L4 runner tests; 10 Modal-runner tests;
  163 OD-adapter tests (8 skipped); and 106 OD-perf tests. Source contracts also
  pin nonpositive-capacity rejection, growth guards, and the `init_batch` marker.
  Sibling suites pass K16 layout (15 checks) and train-path (22 checks) with
  ASan+UBSan, plus seven Gem4 tests including full `model.cu` Clang host syntax
  and 622 CPU checks (with the runner's disclosed non-ASan fallback). A separate
  GPU probe is required for device-allocation evidence; no device-growth, GPU,
  or promotion claim is made by these host results.

## IC-19: versioned layout-bound checkpoint identity (2026-12-24)

- Checkpoint headers remain 92 bytes. They contain an 8-byte magic, a 4-byte
  identity size, a 64-byte identity, an 8-byte parameter count, and an 8-byte
  payload size. Total checkpoint bytes are unchanged.
- V1 keeps `M5CKPT1` and the legacy role and vocab identity. V2 uses `M5CKPT2`.
  Its identity is
  `SHA256("m5-checkpoint-identity-v2\n" + role + "\n" + vocab + "\n" +
  layout_sha)`.
- The canonical layout payload version is `m5-host-parameter-layout-v1`. It
  serializes every parameter offset and the parameter count. Runtime-only
  compute dtype, initialization batch, maximum sequence, pooling, and split-K
  flags do not alter layout identity.
- Production `model.cu` save and load use V2. They recompute the current layout
  and reject any divergence from the initialized layout SHA. Train and infer
  print the version, layout-payload version, layout SHA, and checkpoint identity
  before any load or save.
- `src/warm_start.h` requires V2 contexts. It verifies both derived layout SHAs
  before decode. The arm-1 warm-start tool uses the same contract and prints
  both layout SHAs. Native reference models and legacy fixtures remain V1.
- A context accepts only its own header-magic version. V2 rejects V1 and the
  legacy raw and role-only identities. V1 rejects V2. Pinned V162 exceptions
  remain available only in a V1 context.
- There is no silent migration, guard-only acceptance, or cross-version fallback.
  Existing V1 production checkpoints require the old runtime or a separately
  reviewed migration. The historical real warm-start tests are explicitly
  skipped while that migration is unapproved.
- Local host evidence:
  - `tools/test_checkpoint_layout_identity.py` passes 68 C++ checks and four
    driver tests. The C++ checks run with ASan+UBSan. An untouched `d80bfd7`
    decoder rejects a current V2 checkpoint.
  - Warm-start passes 12 tests with two historical V1 migration tests skipped.
    Train init-from passes six tests. The adapter C++ class passes 12 tests.
    The real train-launch suite passes 29 tests.
  - Capacity layout passes 87 checks. K16 layout passes 15 checks. Checkpoint
    permissions pass three tests. Gem4 passes seven tests and 622 CPU checks.
  - The full native run passes 12 of 17 tests. The active-path run passes 43 of
    44 tests. Clean `d80bfd7` replays produce the identical failure sets. Every
    remaining failure comes from a missing `data` fixture. No held data was
    substituted.
- These are host results. They are not GPU, quality, merge, or promotion claims.

## IC-20: opt-in Arm E iterative pooled readout `--a1-iterative R` (2026-12-27)

Status: candidate in `wt/pod-readout-e` (branch `rig/pod-readout-e`, pinned
base `3c1c02ee89a2835afaacaf66e1615295fbee34a1`). CPU-only engineering
package per lead WAVE-1011 (`private/lead-wave-1011-v1/WAVE-READOUT-E.md`);
no GPU, provider, submit, OD, training, eval, merge, or spend is claimed or
authorized by this entry. One independent review + a separate explicit lead
GO are required before any GPU probe.

- New opt-in runtime mode `--a1-iterative R` (train.cpp + infer.cpp), default
  `0`. The only designed nonzero value is `R=3`
  (`model.h::kA1IterativeDesignedR`); any other value fails closed at parse
  time, in `param_init::compute_layout`, and in `CudaModel::init` via the
  single shared rule `model.h::validate_a1_iterative_config`. `R>0` requires
  `--a1-pool` (the refinement applies ONLY to the pooled option vectors
  `o_k`; the `[DECIDE]`/`W_head` fallback path is untouched).
- Default `0` is byte-identical to the pinned parent: same parameter layout,
  same `m5-host-parameter-layout-v1` identity payload, same layout SHA, same
  V2 checkpoint identity, same host init draws, same kernels launched with
  the same arguments, same outputs. Verified on CPU by compiling the
  parent's own headers (git archive of `3c1c02e`) against an identical probe
  and comparing layout payload/SHA, num_params, fill bytes, identity, and
  encoded checkpoint bytes byte-for-byte (two architecture configs);
  device-kernel byte-identity additionally requires the future routed GPU
  determinism gate (not claimed here).
- Enabled layout (`R=3`): new parameters APPENDED after all incumbent
  parameters (Gem 4 SSM tail included), so every incumbent offset and RNG
  draw stays bit-identical: `W1 [d,rb]`, `W2 [d,rb]`, `W3 [rb,d]` with
  `rb=32` (`param_init::ITER_RB`) shared across the R fixed iterations and
  across options, plus the step embedding `[R,d]`. Delta at d=128, R=3:
  exactly 12,672 params (the pre-registered ~12.7k Arm E envelope,
  `docs/research/pod-arch-arm-prereg-20261222.md` §3.4 / gem-arch Gem 2).
  Init scales: W1/W2 at `1/sqrt(d)`, W3 at `1/sqrt(rb)`, step at 0.02, drawn
  last in fixed order (`param_init::draw_iterative_params`).
- The enabled layout emits an explicitly versioned
  `m5-host-parameter-layout-v2` identity payload binding the new offsets and
  `it_R`; the layout SHA and therefore the V2 checkpoint identity
  (`M5CKPT2`) differ from every R=0 layout. An incumbent checkpoint fails
  closed in an R=3 model and vice versa (identity + num_params mismatch);
  there is no silent cross-layout reload.
- Math (src/model.cu, new kernels only; incumbent kernels unmodified):
  per pooled option vector `h <- h + W3·(silu(W1^T·rmsnorm(h)) ⊙
  (W2^T·rmsnorm(h))) + e_r` for r = 0..R-1 (unweighted rmsnorm, incumbent
  `rsqrtf(ss/d + 1e-6f)` formula), inserted between `option_pool_kernel`
  and the UNCHANGED pooled probit quadrature, which reads the refined
  vectors. Masking, K behavior, and the softmax/CE/Brier epilogue are
  identical to the incumbent pooled path. Backward: probit stage-1 reads
  the refined pool; `dL/do_ref = dmu·w_mu + draw·w_tau`; BPTT through the
  R cells in reverse fixed order (forward-saved intermediates, no
  recompute); new scatter kernel writes `do_raw/count` to the same value-
  token spans; `option_pool_backward_dw_kernel` reads the refined pool.
  All fixed-order, single-writer, no atomicAdd. The new tail params fall
  inside the incumbent trailing AdamW segment (`off_ln_final_..num_params`),
  so `step()`/`zero_grad()`/save/load need no changes; Muon-for-cell-
  matrices is a separate future arm decision.
- Warm-start-style CPU derivation (`src/iterative_readout.h`,
  `iterative_readout::derive_checkpoint`): decodes an incumbent R=0 V2
  checkpoint under its pinned source context, verifies geometry
  (vocab/role/layout SHA/num_params) and that every incumbent offset is
  identical, copies the incumbent prefix bit-exactly, fresh-inits only the
  appended tail from a dedicated `Rng(derive_seed)` stream (same
  order/scales as the from-scratch fill; documented non-goal, same
  precedent as `src/warm_start.h`: derived tail != from-scratch draw),
  re-encodes under the new V2 target identity, and fails closed on wrong
  mode/geometry/layout/identity/version/truncated/corrupted inputs. Source
  bytes are never modified.
- CPU evidence (synthetic fixtures only, never OD rows):
  `tools/iterative_readout_cpu_test.cpp` (936 checks: known-answer cell
  forward, cell BPTT vs central finite differences, full
  refine->probit->CE chain vs finite differences incl. masked-K exact-zero
  propagation, masked K=1/K<k_max cases, pool_ok=0 gating, deterministic
  repeat bit-identity, finiteness at extreme scales, layout/identity/
  derivation roundtrip + 12 fail-closed negatives, mode-validation
  negatives) driven by `tools/test_iterative_readout.py` (Clang host CUDA
  syntax over full model.cu; parent byte-identity vs `3c1c02e`; g++ and
  clang++ independent builds; ASan/UBSan via clang++ — the host g++
  libasan runtime is broken, disclosed fallback). Raw logs preserved under
  `private/pod-readout-e-cpu-v1/`.
- These are host results. They are not GPU, quality, merge, or promotion
  claims.
