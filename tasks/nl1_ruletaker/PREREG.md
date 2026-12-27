# PREREG — NL1 Stage-0 package B (RuleTaker) pre-registration

Seat: pod-nl-data-rule · branch rig/pod-nl-data-rule · date 2026-12-27 (UTC).
Status: LOCKED before any OD screening result is seen. Changes require a new commit amending this file BEFORE the affected run.

## 1. Acquisition pins (verified, see evidence g1/g2)

- Repo: allenai/ruletaker @ commit abaacec9364992eff5ec4555b837e20fee2f2ff0 (tree 609b329dccb2bb47c2fd08fa7816ff0b972035e5).
- LICENSE blob 261eeb9e9f8b2b4b0d119366dda99c6fd7d35c64 = Apache-2.0 (recomputed independently, MATCH).
- README blob 3e7a26e7f562638b6d5448b003ae4ec0534664a1 (recomputed, MATCH); declares Apache-2.0, Copyright 2020 AI2; links the single official dataset URL.
- Dataset artifact: https://aristo-data-public.s3-us-west-2.amazonaws.com/ruletaker/rule-reasoning-dataset-V2020.2.5.zip
  - HEAD Content-Length 154,789,986 bytes (certain, <2GB → no disk ruling needed); downloaded bytes identical; SHA256 080c8bca836603d9fea040e5a242bbd281f631255ca83428b7141ebf7f3deb0c.
- OD denial source (read-only, in-memory only): opendecisions.jsonl SHA256 78614972006c5e5efbbfc121ce31e15cf576ef6c0cdf24a229b33d34d2bfcda6 (2,352 rows, full-2352) at the canonical eval cache whose score.py SHA256 = 478d14ae7a779c72e0dcd6c3225a3462e24faa8d7e8092afb0d6422ff84e4377 (matches PLAN pin).

## 2. Measured variant inventory (aggregate, pre-screen)

- Official zip contains `original/` (Lisp-engine labels, legacy format) and `problog/` (Problog re-labeled subset, new format) × variants {depth-0,1,2,3,3ext,3ext-NatLang,5, NatLang, birds-electricity}.
- Labels are binary true/false ONLY. Zero occurrences of "unknown" in any JSONL member (grep aggregate = 0). Proofs fields invoke "[CWA]" explicitly. → The official V2020.2.5 release is CWA-only; NO official OWA variant exists in the acquired artifact. (Scout claim of "CWA and OWA variants" is NOT confirmed by the official artifact; OWA exists only in the license-blocked ProofWriter successor, which is excluded.)
- Extracted locally (0700/0600) for this package: complete `original/` tree (51 files, 597,337,159 B) + `problog/depth-0/` (3 files, 400,589,495 B) + zip README.md. All 211 zip members CRC-tested + SHA256-recorded in zip-member-manifest.json.

## 3. Pack scope (frozen)

- Candidate pack source rows: `original/depth-0` + `original/depth-1`, splits train/dev/test, ALL questions.
  - depth-0: 100,002 questions / 26,994 rulebases; depth-1: 100,006 questions / 12,946 rulebases. Total 200,008 questions / 39,940 rulebases (meta↔main ID sets verified equal on all 6 file pairs).
- No other variant enters any pack in this package. Other variants remain in the pinned zip for later, separately-screened stages.

## 4. Conversion templates (frozen)

Item schema mirrors tasks/stage2_scale03/build_data.py (id, state, question{type,instructions,criteria}, labels, expected, tier) + provenance dict; consumable by evals/od-adapter/format.py.

- CWA K=2: state = rulebase `context` (string); question.type="choice"; instructions = `Given the rulebase, is the following statement true or false? Statement: ` + question `text`; criteria = {"1":"true","2":"false"}; labels=["1","2"]; expected = "1" if official label true else "2"; target = one-hot; tier = "ruletaker-<variant>"; provenance.label_provenance = "official-cwa".
- OWA K=3: same but instructions = `Given the rulebase, is the following statement true, false, or unknown? Statement: ` + text; criteria = {"1":"true","2":"false","3":"unknown"}; labels=["1","2","3"]; expected from DERIVED OWA label (see §6); provenance.label_provenance = "derived-owa-v1".
- Row id = `rt-<variant>-<rulebase_id>-<Qid>`; provenance carries variant, rulebase_id, official_split, strategy, QDep, label_provenance.
- Iteration order: files sorted by path; rows in file order; questions in file order. No randomness anywhere.

## 5. OD screening rules (frozen; prior art: REAL-NL-TRAINING-PLAN §5 + scout §7 + lead req3b)

Candidate row A1 text = state_text + instructions + option descriptions (outcome/label fields excluded), tokenized with rig TOKEN_RE ([a-z0-9]+|[^\sa-z0-9], lowercase).

OD denial structures (in-memory only, never emitted): from the pinned 2,352-row OD cache —
- exact content keys: sha256 over normalized A1 content join;
- group keys: normalized OD `group` (293 distinct) and `family` (11 distinct) values;
- option-set keys: frozenset of normalized (id, description) pairs; measured OD df: 1,419 distinct keys, max df 58, ZERO keys with df≥100;
- alpha-only 12-token shingles over OD state/instructions/option text (273,576 distinct; tokens with isalpha() only).

Quarantine triggers (any → row OD-touching; whole transitive component quarantined):
1. exact content-key match vs OD;
2. group/family key match vs OD;
3. non-generic option-set key match vs OD (generic := OD df ≥ 100; measured generic count = 0; generic overlaps would be reported separately, not auto-quarantined);
4. ANY shared alpha-12-shingle with OD text (prior art §5.5: reject every shingle match);
5. verified near-dup vs OD row: shingle containment ≥ 0.75 AND length ratio ≥ 0.5 (lead req3b);
6. insufficient evidence: candidate A1 text with < 12 alpha tokens (cannot be shingle-screened) → quarantine.

Component analysis (candidate↔candidate, for template near-dup measurement):
- edges = verified near-dup pairs (containment ≥ 0.75 AND length ratio ≥ 0.5) computed on df-suppressed alpha-12-shingle sets; df-suppression threshold: shingles present in > 1% of candidate rows are suppressed from edge creation (frozen: 1%).
- transitive closure via union-find over all candidate rows.
- fail-closed dispositions: (a) any component containing ≥1 OD-touching row → entire component quarantined; (b) component size > 5% of candidate rows → entire component quarantined (oversized-root rule, frozen 5%); (c) insufficient-evidence rows quarantined (rule 6).
- Release gate: zero OD-touching rows in released pack; no waivers.

Positive controls (must pass BEFORE screen results are trusted; any failure = STOP):
- PC-exact: 50 in-memory rows copying OD A1 content exactly → 50/50 flagged.
- PC-shingle: 50 rows sharing exactly one alpha-12-shingle with an OD row → 50/50 flagged.
- PC-neardup: 50 deterministic token-deletion perturbations of OD text (delete every 5th alpha token) → ≥ 48/50 flagged (frozen ≥96%).
- PC-transitive: chain X (exact OD match) — Y (near-dup of X, no direct OD match) → Y must be quarantined via component closure.
- PC-negative: 50 synthetic rows built from a fixed disjoint wordlist → 0/50 flagged.
Controls are constructed in-memory from OD denial structures; no OD text is emitted anywhere.

## 6. Independent prover + OWA derivation gate (frozen)

- prover.py: independent deterministic signed-Datalog prover over the official meta-file lisp representations. Literals (pred, args, sign); facts from triples ('+' → positive, '-' → explicit negative); rules: lhs '+' literal must be provable, lhs '~' is negation-as-failure (atom not provable), rhs '+'/'-' adds signed literal; variables = {"something","someone"} grounded over all constants of the rulebase; fixpoint iteration with NAF evaluated against the previous iteration's positive set; oscillation or positive/negative inconsistency (A and ¬A both provable) → rulebase flagged ambiguous.
- Gate P1 (provenance): prover CWA label must equal the official label for EVERY question of EVERY pack-scope rulebase. Mismatched/ambiguous rulebases are quarantined from BOTH packs and counted. If > 5% of pack-scope rulebases are prover-quarantined → STOP (systematic divergence), report BLOCKED.
- Gate P2 (OWA derivation, only if P1 passes with 0 mismatches on retained rulebases): OWA label for question literal (A, p): p='+' → true if A provable, false if ¬A provable, else unknown; p='-' → true if ¬A provable, false if A provable, else unknown. Derived only from the prover's provable sets on official representations. Cross-check vs official strategy annotations (proof→true, inv-proof→false, else unknown) reported as aggregate agreement.
- OWA pack rows are marked provenance.label_provenance="derived-owa-v1"; the official release contains no OWA labels ( §2), so the OWA pack is a DERIVED candidate requiring lead ruling before any use.

## 7. Splits (frozen)

- Deterministic 80/10/10 by source rulebase ID over post-quarantine rulebases: order rulebases by sha256("nl1-rt-split-v1:" + rulebase_id) hex digest ascending; position%10 <8 → train, ==8 → val, ==9 → test. All questions of a rulebase co-assigned. Official split recorded per row in provenance.
- Non-OD validation split deliverable = the val split of each pack (post-screen, post-prover-gate).

## 8. Double-build byte identity (frozen)

- convert.py run twice into two separate output dirs; SHA256 of every output file must be identical across runs; any difference = FAIL/STOP.

## 9. Evidence discipline (frozen)

- Evidence root /home/carlid/dev/m5-rig/private/pod-nl-data-rule-v1/ (0700 dirs, 0600 files, append-only): aggregate counts, SHAs, manifests only. NO raw OD rows, NO third-party row text, NO row IDs, NO keys/shingles/denial lists in evidence or messages.
- Data (raw + packs) lives only in /home/carlid/dev/m5-external-data/nl1-ruletaker-20261227/ (0700/0600), never in git.
- No GPU/pool submits, no score.py runs, no provider fallback, no mirrors/proxies.

## 10. Addendum A (committed before the full screen run) — precise definitions

- Containment := |A∩B| / min(|A|,|B|); length ratio := min(|A|,|B|) / max(|A|,|B|); both computed on df-suppressed alpha-12-shingle sets (64-bit blake2b hashes; hashing is fail-closed safe: collisions can only over-quarantine, never under-quarantine).
- Component graph nodes = candidate ROWS (questions); row shingle set = union over both CWA and OWA A1 field shingles (state, instructions, each option line; shingles never span field boundaries, mirroring the OD side).
- Near-dup edge candidate generation uses the exact prefix filter (global order = (df, hash) ascending; prefix length |S| − ceil(0.75·|S|) + 1), so no true containment≥0.75 pair is missed; every candidate pair is verified exactly by two-pointer intersection on hash-sorted arrays. Posting lists are capped at 4000 (capped keys counted; dev-scope run had 0).
- Quarantine co-assignment: a rulebase is quarantined if ANY of its questions is quarantined (direct, transitive, or oversized); group splits co-assign whole rulebases.
- Control acceptance (exit 2 = STOP on any failure): pc_exact 50/50 flagged; pc_shingle 50/50; pc_neardup ≥48/50; pc_transitive: all Y rows direct-clean AND post-flagged via transitive_od; pc_negative 0/50 flagged.
- Dev-scope smoke run (depth-0 dev, 10,050 rows) passed all controls: 0 direct flags on real rows, 3,092 components, largest size 4, 0 oversized, 0 transitive on real rows.
