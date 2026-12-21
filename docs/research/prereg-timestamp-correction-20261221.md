# Append-only timestamp correction for two pre-registrations

Filed 2026-12-21T19:38Z by pod-model. Append-only: no committed document is
edited; this note corrects the record per the ledger's correction norm.

## Facts (authoritative timestamps from git and pool job JSONs)

### loop14 combo screen (treatment commit d9c70ed2b8871f111d698a80b069d59922f9cda4)

- Plan + code + CPU-validation scripts committed in `d9c70ed` at
  **2026-12-21T19:28:49Z** (git commit timestamp).
- First GPU submission of that screen: determinism gate job `9e42471a` at
  **19:28:54Z** (pool job JSON `submitted` field); second gate `114d23c3`
  same minute; full runs `8ba7e7de`/`dbe3826b`/`dd42b67b` submitted ~19:31Z.
- The string "Frozen: 2026-12-21T19:40Z" in the plan body
  (`docs/research/loop14-combo-plan.md` as committed in `d9c70ed`) is a
  clock-estimate typo by the author. The actual freeze is the commit time
  19:28:49Z, which precedes every GPU submission of this screen. No plan
  content changed after any run started; the plan text in `d9c70ed` is
  byte-identical to what the runs executed under.

### loop13-A lean path (pre-reg commit bcb8ff1a1f0db2b100595f8bf65b6968b7a0f8e9)

- Pre-registration committed at **2026-12-21T19:35:43Z** (git commit
  timestamp) on `rig/pod-model`.
- First GPU submissions of that screen: det gates `3106be14`/`76705ade`/
  `9f1f08ad`/`d692d2bd` at **19:35:54Z** (pool job JSONs) — after the commit.
- The string "Registered: 2026-12-21T19:37Z" in
  `docs/research/loop13a-lean-prereg.md` is a clock-estimate typo. Actual
  registration is the commit time 19:35:43Z, before all submissions.

## Why this note exists

Both in-body timestamps were author clock estimates that overstate the actual
time; taken literally they post-date the first GPU submissions and could be
misread as retroactive pre-registration. The substantive ordering — plan
content frozen in a commit that precedes every GPU submission of the screen —
holds for both screens and is verifiable from the git and pool records above.
Seed generation for the lean path (secrets.randbelow at ~19:34Z) also predates
its commit and all submissions.
