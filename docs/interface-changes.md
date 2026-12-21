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
