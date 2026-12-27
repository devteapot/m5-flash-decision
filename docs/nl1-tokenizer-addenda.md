# NL1 tokenizer addenda for the integrated review (pod-nl-tokenizer → review package)

Date: 2026-12-27 · Branch `rig/pod-nl-tokenizer` · commit: see evidence
`commit-sha.txt` · Module: `tools/nl_tokenizer.py` · Tests:
`tools/test_nl_tokenizer.py` (66/66 pass) · Evidence root:
`/home/carlid/dev/m5-rig/private/pod-nl-tokenizer-v1/`

These addenda complete the tokenizer-side interface for the integrated review
(lead: "Integrated review still waits for reference-mask+numeric addenda").
pod-nl-native: append Addenda A–C to `evals/od-adapter/NL1-NATIVE-INTERFACE.md`
(or cite this file) so the review package carries them. Status of the other
review waiters: final input manifest/vocab = WAITING_FOR_INPUT_MANIFEST
(pod-nl-data-pmc → lead GO); fresh-load adam_step test = package-D/model
scope (src/model.cu `adam_step_`, train.cpp `--init-from`), NOT package C —
routed to pod-nl-native/pod-model; tokenizer side provides vocab/role
identity pins (`derive_roles`, vocab/meta SHAs) if that test needs them.

---

## Addendum A — Reference-mask helper (lead ruling: intersection row mask, A1-only)

Ruling (lead, 2026-12-27): "use the intersection row mask — NL1 must also run
the word-level reference guard and reject every row it rejects; no prose
escaping or fallback acceptance. A1-only."

API (in `tools/nl_tokenizer.py`, duck-typed — robust across the importlib
module instances `format_nl1.py`'s loader creates):

```python
reference_row_mask(state_text, instructions_text, option_texts,
                   vocab_or_tok, k_max=8) -> bool
intersection_row_mask(state_text, instructions_text, option_texts,
                      tok, k_max=8) -> bool
```

- `reference_row_mask` = True iff the word-level reference line accepts the
  A1 row: (a) incumbent producer guard — any-candidate rule on STATE base
  tokens (mirror of `format.py validate_a1_state_for_option_roles`: reject
  when an `option` token is followed by `:`, an option number 1..k_max, or
  has `:` two positions later); AND (b) production `validate_sequence_spans`
  over the word-level reference encoding of the full A1 row (role spellings
  → role IDs, all other base tokens → `[UNK]`).
- `intersection_row_mask` = True iff BOTH `reference_row_mask` AND the NL1
  piece-level guard (`validate_sequence_spans` over the NL1 encoding of the
  same row) accept — the complete intersection in one call. This closes the
  previously characterized permissive divergence (prose `option <multi-ID-word> :`
  is now rejected at format time).
- A1 row layout mirrored from `format_nl1.format_a1_row`:
  `[CLS] state [SEP] instructions [SEP] (option [SEP])*K [DECIDE]`.
  Both guards scan only the pre-first-SEP state segment → the mask is
  invariant to instructions/options content (tested). A1-only as ruled.
- Fail-closed: `ValueError` on namespace chars (U+0001/2/3), surrogates,
  degraded vocabs. Duck-typed across importlib module instances
  (regression-tested).

Verification (tests `ReferenceMaskTest`, 61→66 suite):
- Cross-checked against the REAL incumbent producer function
  (`format.py validate_a1_state_for_option_roles`) AND the PRODUCTION C++
  `validate_sequence_spans` (ASan/UBSan harness) on 22 states — full
  agreement, including numeric header forms: `option 25/01/3.14/123/1234/5/
  10/100 : x` → REJECT; `option -5 : x`, `option - 5 : x`, `option 0.5 : x`
  → ACCEPT (exactly the incumbent's decisions; the mask invents no new
  rejections).
- The intersection mask rejects the previously divergent rows
  (`option xy : z`) that the piece-level guard alone accepts.
- Integration snippet for `format_nl1.py` is in
  `docs/nl1-tokenizer-interface.md` §10 (reject the row when the intersection
  mask returns False).

## Addendum B — Numeric parsing characterization + fail-closed helper

Ruling: "Add … multi-digit/decimal/negative numeric parsing tests (or
fail-closed) before final vocab."

API: `numeric_mask_complete(text, vocab_or_tok, k_max=8) -> bool` — True iff
every numeric-spelling base token (`-`, `.`, ASCII `[0-9]+`) in text encodes
entirely to `numeric_value_ids` members. Fail-closed (`ValueError`) on
out-of-domain input.

Characterization (proven by tests `NumericParsingTest`):
- Single-char numerics `-`, `.`, `0`–`9` are FORCE_ATOMIC bare entries →
  atomic, mask-numeric (IDs 7–18; `numeric_value_ids` is exactly these 12).
  So `-5`, `0.5`, `-0.5` are fully mask-readable, exactly like the incumbent
  word-level line.
- Multi-digit numeric runs (`25`, `14` in `3.14`, `100`, …) emit
  sentinel-namespaced pieces → NOT mask-numeric under this vocab.
  `numeric_mask_complete` returns False for any text containing one —
  mask-dependent consumers reject such rows fail-closed (or the model parses
  numerics piece-level).
- Lossless decodability proven: ID→spelling→text round-trip reconstructs
  every base token exactly for multi-digit (`25`, `100`, `2549`, `123456`,
  `007`), decimal (`3.14`, `0.5`, `1.07`, `10.25`, `0.0`, `100.001`),
  negative (`-5`, `-12`, `-0.13`, `-3.14`, `-100`, `-0`) forms — a
  piece-level numeric parser can reconstruct any number losslessly.
- Noncanonical numeric headers fail closed exactly like the incumbent line
  (ground-truthed against the real incumbent producer function):
  `option 25/01/3.14/123/1234/5/10/100 : x` → REJECT;
  `option -5 : x`, `option - 5 : x`, `option 0.5 : x` → ACCEPT.
- Flagged for lead (NOT done; needs a separate ruling): making multi-digit
  numerics mask-readable would require a vocab redesign (bare numeric entry
  class → changes `numeric_value_ids` / role images). Current design +
  fail-closed helper satisfies the ruling's "tests (or fail-closed)" branch.

## Addendum C — Interchange JSON encoding constraint (lead instruction)

Lead: "Preserve ensure_ascii=False/raw UTF-8 in every interchange JSON; C++
\u decoding is not Unicode-safe."

- Constraint: every interchange JSON (vocab.json, meta.json, train reports,
  inflation reports, apply outputs, case/token files) MUST be written with
  `json.dumps(..., ensure_ascii=False)` (raw UTF-8). The native C++ JSON
  parser (`src/common.h`) decodes `\uXXXX` escapes exactly only for cp < 0x80
  and replaces cp ≥ 0x80 with `?` — an `ensure_ascii=True` file with
  non-ASCII spellings would parse DIFFERENTLY on the C++ side than on the
  Python side (silent vocab corruption).
- Enforcement (new, in `tools/nl_tokenizer.py`):
  `validate_interchange_json_bytes(data)` — fail-closed guard rejecting (a)
  invalid UTF-8, (b) any `\u` escape with cp ≥ 0x80 (string-aware scan;
  escaped backslashes handled, so literal `"\u00e9"` text is not a false
  positive). Escapes with cp < 0x80 (e.g. `\u0001` for namespace chars) are
  allowed — the C++ parser decodes those exactly. `load_vocab`/`load_meta`
  now call this guard, so a non-compliant vocab.json/meta.json is rejected at
  load instead of silently diverging between Python and C++.
- All CLI-emitted JSON uses `ensure_ascii=False` (verified by test
  `test_all_cli_emitted_json_compliant`: train/inflate/apply outputs all pass
  the guard). Evidence-root JSON files were scanned with the guard
  (see `json-guard-scan.txt`).

---

Verification summary: 66/66 tests pass (`test-output.txt` in the evidence
root); swap-in proof (`swap-in-proof.json`) re-verified after these additions;
C++ harness differential proofs unchanged (apply 3160 tokens 0 mismatches;
span guard differentials PASS).
