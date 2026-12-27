# NL1 tokenizer interface spec (Stage-0 package C → package D native seat)

Status: **WAITING_FOR_INPUT_MANIFEST** — synthetic-fixture interface only; the
final vocab is NOT trained/frozen yet (requires lead's approved non-OD input
manifest from pod-nl-data-pmc). Code: `tools/nl_tokenizer.py`,
`tools/test_nl_tokenizer.py`, `tools/nl_tokenizer_span_cpu_test.cpp` on branch
`rig/pod-nl-tokenizer`. Evidence root:
`/home/carlid/dev/m5-rig/private/pod-nl-tokenizer-v1/` (0700/0600).

This spec pins everything the native seat (pod-nl-native, package D) needs to
consume the tokenizer: file formats, the token-id map, the apply API semantics
for a byte-exact C++ reimplementation, role-image inputs, and reference SHAs
from the synthetic fixture build.

## 1. Files emitted by `tools/nl_tokenizer.py train`

| File | Canonical bytes | Contents |
|---|---|---|
| `vocab.json` | `json.dumps(vocab, ensure_ascii=False).encode("utf-8")`, dict in ID order | object spelling→id |
| `meta.json` | `json.dumps(meta, ensure_ascii=False, sort_keys=True, separators=(",",":"))` | root fields + `option_roles` |
| `train_report.json` | same canonical JSON form | hyperparameters, input SHAs, merge SHA, output SHAs (provenance; not read by native code) |

**CRITICAL JSON constraint:** all interchange JSON must be written with
`ensure_ascii=False` (raw UTF-8). The production C++ JSON parser
(`src/common.h`) decodes `\uXXXX` escapes **exactly only for cp < 0x80** and
replaces cp ≥ 0x80 with `?` — so `ensure_ascii=True` output would corrupt any
non-ASCII spelling. Raw UTF-8 bytes pass through the parser byte-exactly, and
our namespace chars U+0001/U+0002/U+0003 round-trip exactly via `\u0001` etc.

## 2. Token-id map (vocab spelling classes)

Namespace chars (fail-closed-forbidden in all input text and corpora):
`END=U+0001` (end-of-token sentinel), `MID=U+0002` (mid-word namespace),
`BYTE_NS=U+0003` (byte-entry namespace). The five spelling classes are
mutually disjoint by control-char structure, so any spelling classifies
unambiguously:

| Class | Spelling | ID range (assembly order) | Emitted when |
|---|---|---|---|
| special | `[PAD] [UNK] [CLS] [SEP] [DECIDE]` | 0–4 (fixed) | formatter only, never by apply |
| bare atomic (FORCE_ATOMIC) | `option` `:` `-` `.` `0`…`9` | 5–18 (fixed order) | whole base token equals the spelling (role spellings map atomically) |
| single-char fallback | `MID`+c, c ∈ `0-9a-z` (36) | 19–54 (code-point order) | level-2 fallback at any position |
| guaranteed end piece | c+`END` for each trained multi-byte char c | next, code-point order | level-1, whole remaining suffix = c |
| BPE end piece | content+`END` | learn order | level-1, content = whole remaining suffix |
| BPE mid piece | `MID`+content, content ∈ `[a-z0-9]+`, len ≥ 2 | learn order | level-1, strictly interior positions only |
| byte entry | `BYTE_NS`+2 lowercase hex (`\x03`+`00`…`\x03`+`ff`) | last 256, b=0…255 | level-3 UTF-8 byte fallback |

Load-time fail-closed validation (Python `NlTokenizer.__init__`, mirror in
the C++ harness): contiguous unique IDs from 0; ≤ 65536 and ≤ vocab target
(16645 = 16384+256+5); specials exactly IDs 0–4; all FORCE_ATOMIC present; all
256 byte entries present with exact spellings; mid-piece content pure
`[a-z0-9]+`; single-char entries exactly 1 UTF-8 byte, non-whitespace; no
unclassifiable bare spellings (this is the role-collision guard: only
specials and FORCE_ATOMIC may be bare); role-derivable.

**Role-collision guarantee:** role-table IDs (option keyword, colon, option
numbers 1..k_max, and the numeric table) are bare FORCE_ATOMIC entries and are
emitted **only** when the whole base token equals the role spelling. Every
mid-word emission is sentinel-namespaced (contains U+0001/U+0002/U+0003), and
no role spelling contains those chars — so mid-word role collision is
impossible by construction. Verified exhaustively in tests.

## 3. Pretokenization (producer-side contract)

Pinned regex, verbatim from `prepare.py`: `TOKEN_RE = [a-z0-9]+|[^\sa-z0-9]`
applied to `text.lower()` with **Python 3 str semantics** (Unicode `\s`, full
Unicode lowercasing incl. expansions like `İ`→`i\u0307`).

Consequences the native seat can rely on:
- multi-char base tokens are pure lowercase `[a-z0-9]` (ASCII) — byte-level
  and code-point-level matching coincide everywhere;
- any other regex-reachable char is a **single-char** base token (any
  non-whitespace char outside `[a-z0-9]`, incl. arbitrary Unicode);
- whitespace is never inside a base token.

**Native-seat requirement:** base tokenization (lower + regex + Unicode `\s`)
must stay producer-side (Python) unless the native seat replicates Python's
Unicode lowercasing and `\s` exactly. The native apply consumes base tokens
(UTF-8 strings) and re-validates structure only: non-empty, valid UTF-8, no
U+0001/U+0002/U+0003 bytes, and shape = ASCII `[a-z0-9]+` run or a single code
point. Reference test vectors: `tools/test_nl_tokenizer.py`
(`test_exhaustive_regex_reachable_character_coverage` covers all 1.1M code
points).

## 4. Apply API (deterministic greedy longest-match, 3-level fallback)

Python: `NlTokenizer(vocab, k_max).encode_token(base_token) -> list[int]`,
`encode_text(text) -> list[int]` (tokenize + per-token encode).
`encode_token` fails closed unless the input is a regex-reachable base token
(`TOKEN_RE.fullmatch`), contains no namespace chars, no surrogates.

Per base token `t` (n = code-point count), positions advance by code point:

1. **Atomic:** if `t` ∈ FORCE_ATOMIC → `[vocab[t]]` (single ID).
2. **Loop** at position i:
   - **Level 1a (end piece):** if spelling `t[i:] + END` is a vocab end piece
     → emit its ID, done (it covers the whole remaining suffix, so it is
     always the longest possible match at i).
   - **Level 1b (mid piece):** for L = n−i−1 down to 2: if spelling
     `MID + t[i:i+L]` is a vocab mid piece → emit, i += L. (Strictly interior:
     mid pieces never consume through the token end.)
   - **Level 2 (single char):** if `MID + t[i]` is a vocab single-char entry
     → emit, i += 1.
   - **Level 3 (UTF-8 bytes):** emit `byte_ids[b]` for each byte b of
     `t[i].encode("utf-8")`, i += 1.
3. **UNK is unreachable by construction** (all 256 byte entries are mandatory
   at load; every position has a level-2 or level-3 exit) and guarded by an
   explicit `assert unk_id not in out` on every encode.

**Determinism proof (no tie-breaks needed):** at any position, two matching
level-1 candidates of equal content length have identical content (both equal
the same substring) hence identical spelling — the longest match is unique.
End pieces (length n−i) always outrank mid pieces (≤ n−i−1). Byte-level
(C++) and code-point-level (Python) matching coincide because multi-char base
tokens are pure ASCII and mid-piece contents are pure `[a-z0-9]`.

**Verified:** reference C++ byte-level apply
(`tools/nl_tokenizer_span_cpu_test.cpp apply`) matches Python
`encode_token` exactly on 3160 tokens (all corpus base tokens + 1500 sampled
Unicode code points + collision battery): 0 mismatches, no UNK
(evidence: `fixture-synthetic/cpp-apply-ids.jsonl` vs `apply_tokens.jsonl`).

## 5. Role image inputs (meta `option_roles`)

`derive_roles(vocab, k_max)` mirrors production `src/option_roles.h`
`derive_roles` and `tasks/phase1/gen.py build_option_roles` exactly:

- inputs: the vocab map + `k_max` (pinned 8 for NL1; model cap 16);
- `sep_id = vocab["[SEP]"]`, `decide_id = vocab["[DECIDE]"]`,
  `option_keyword_ids = [vocab["option"]]`, `colon_ids = [vocab[":"]]`,
  `option_number_ids = {"1"..str(k_max): vocab[...]}`,
  `option_number_values` = exact inverse;
- `numeric_value_ids` = sorted IDs of all vocab spellings that are `-`, `.`,
  or ASCII `[0-9]+` — **for this vocab exactly the 12 FORCE_ATOMIC numerics**
  (IDs 7–18 in assembly order); no namespaced piece is numeric;
- `role_image_sha256 = sha256(json.dumps(payload_without_fingerprint,
  sort_keys=True, separators=(",",":")))` — byte-compatible with C++
  `canonical_role_json`.

`meta.json` root: `vocab_size, k_max, pad_id=0, unk_id=1, cls_id=2, sep_id=3,
decide_id=4, max_seq_len, option_roles` — validates under
`evals/od-adapter/format.py validate_metadata` and loads through production
C++ `load_roles` (which recomputes `derive_roles` and require_same-matches
every field; tampered meta is rejected — tested).

**Verified:** Python `derive_roles` == `gen.py build_option_roles` (exact dict)
== C++ `derive_roles` output (`fixture-synthetic/cpp-derive.json`).

## 6. Expected file SHAs (synthetic fixture — reference vectors)

Fixture corpus (deterministic, non-OD, rebuild with
`python3 tools/nl_tokenizer.py synthetic-fixture --out FILE`):
`corpus.txt` sha256 `71aa69ae004f8b851f39fd01dfff9b2a0bee9d9748c44f2ec8f40f2c28ca2532`
(58501 bytes, 1509 lines). Train: `--max-symbols 600 --k-max 8`
(vocab_target default 16645). Double-build byte-identical (build-a == build-b):

| Artifact | SHA-256 |
|---|---|
| `vocab.json` (vocab_size 838) | `890c3314c4f8b11be6daa81436cab5bf44f45f087485a86ab47b751a8c3d056a` |
| `meta.json` | `0536b37090d6d6e17c2e3a9f352a191a8b9c654c67331352073dc62d6f904938` |
| `train_report.json` | `2e60bda90f8fca6bd8e9c6ddf47a9ceb2f9947903fe7c3492324407f0c593adb` |
| role_image_sha256 | `fce46c083f6ed1158287d4197259bc549ce503743d8ff570d36a708a7435e4dd` |
| merge_sequence_sha256 | `9dd411524798e0ac4ecf679692531d3b318895a1ab7bdfba26bce7433cc181a0` |
| numeric_value_ids | `[7,8,9,10,11,12,13,14,15,16,17,18]` |

These are **synthetic reference vectors only**. Final vocab/meta/role SHAs
will be published after lead's GO with the approved non-OD input manifest
(rehashed fail-closed, hyperparameters frozen before any OD contact,
double-build byte identity required).

## 7. Known behavioral differences vs the incumbent word-level tokenizer

1. **Span-guard permissive divergence (ISSUES item for lead ruling).**
   `validate_sequence_spans` inspects fixed ID offsets (t+1, t+2). When a
   non-role base token emitting ≥2 IDs sits between an option keyword and a
   following colon/number inside that 2-token lookahead (prose patterns like
   `option <multi-ID-word> :` or `option 01 :`), the word-level reference
   fails closed (malformed header) while this tokenizer accepts the row
   (device-side fallback semantics apply). Verified properties: the divergence
   is **strictly one-directional** (we never reject a row the reference
   accepts; 0 counterexamples in 3000 random prose cases); the role-table ID
   subsequence is identical on every input; detected-header sequences are
   identical (no false headers, no masked real headers); canonical formatted
   rows (headers = adjacent role tokens) are **exactly** equivalent incl OOV
   words. Error-message position indices legitimately differ (ID-space
   positions). Mitigations for lead/package-D ruling: formatter-level escaping
   of the word `option` in prose, package-A screening of `option … :` prose
   patterns, or explicit acceptance of device-fallback semantics for such rows
   in both arms. Tests: `test_span_permissive_divergence_documented`,
   `test_span_safety_direction_never_stricter`,
   `test_span_role_subsequence_identical_to_reference`.
2. **Numeric mask:** multi-digit numeric base tokens (e.g. `25`) decompose
   into namespaced pieces and are NOT in `numeric_value_ids` (unlike the
   incumbent word-level vocab, which had multi-digit entries). Single digits
   `0-9`, `-`, `.` ARE bare numeric entries (IDs 7–18). Model-side numeric
   value parsing for multi-digit numbers must not rely on the numeric mask
   (package D/model ruling needed if numeric tasks require it).
3. **Pretokenization stays producer-side** (Python Unicode lower + `\s`); see
   §3.

## 8. Non-OD sequence-inflation harness

`python3 tools/nl_tokenizer.py inflate --vocab V --meta M --input TEXT
--out REPORT.json` — one document per line; refuses OD-named inputs; reports
per-document ratio (ids/base tokens) p50/p95/p99/p99.9/max (type-7 linear
interpolation), mean units/base token, totals, input file SHAs. Synthetic
fixture result (600-symbol fixture vocab, deliberately small):
`fixture-synthetic/inflation.json` — mean 1.295 units/base token, p50 1.167,
p95 2.0, p99 2.323, p99.9 2.396, max 2.5. Final T/B margin recommendation
comes with the final vocab on the approved manifest.

## 9. Swap-in protocol for pod-nl-native `format_nl1.py` (published)

`tools/nl_tokenizer.py` now exposes the exact protocol their
`NL1-NATIVE-INTERFACE.md` §4 requires — point `--tokenizer-module` at this
file (it is standalone: no `import format`, no side effects at import):

```python
build_tokenizer(vocab=None, k_max=8, vocab_target=16645) -> NlTokenizer
# vocab: dict spelling->id | path to vocab.json | None
# None  -> deterministic SYNTHETIC FIXTURE vocab (pinned FIXTURE_MAX_SYMBOLS=600;
#          reproduces the published fixture SHA 890c3314… byte-identically;
#          interface testing only, NOT the final vocab)
```

Object protocol (all present on `NlTokenizer`):

| Protocol attr | Implementation | Notes |
|---|---|---|
| `.vocab` | dict spelling→id | passes their `fmt._validate_od_vocab` |
| `.base_tokenize(text)` | pure `TOKEN_RE.findall(text.lower())` | byte-identical to `format.py tokenize` for ALL inputs (does not raise; fail-closed lives in encode) |
| `.encode_base_token(tok)` | = `encode_token` | raises `ValueError` on unencodable input (namespace chars U+0001/2/3, surrogates, non-base-token strings) — fail-closed, never silent UNK |
| `.spellings_of_base_token(tok)` | piece spellings aligned 1:1 with IDs | each spelling classifies via `classify_spelling()` |
| `.encode_text(text)` | base_tokenize + per-token encode | deterministic, UNK-free |
| `.spellings_of(text)` | aligned with `encode_text` | `len(spellings_of(t)) == len(encode_text(t))` |

Module-level helpers for their convention-coupled test lines:
`END`/`MID`/`BYTE_NS` (namespace constants), `byte_spelling(b)`,
`classify_spelling(spelling) -> 'special'|'atomic'|'single'|'mid'|'end'|'byte'`
(fail-closed), `FORCE_ATOMIC`, `FORCE_ATOMIC_ORDER`, `SPECIAL_TOKENS`.

### Mock ↔ real spelling-convention mapping

| Concept | Their mock (`nl1_mock_tokenizer.py`) | This module (real) |
|---|---|---|
| mid-word namespace prefix | `SENTINEL = "##"` | `MID = "\x02"` (U+0002) |
| end-of-token marker | internal `EOW="\x01"`, stripped at assembly (no end-piece class; word-start bare pieces match at position 0 only) | `END = "\x01"` kept IN the spelling: end pieces are `content+"\x01"`, matched as whole-remaining-suffix |
| byte-fallback spellings | `"<0x%02X>"` (ASCII) | `BYTE_NS+"%02x"` = `"\x03"+"ff"` etc. (U+0003 prefix + lowercase hex; round-trips exactly through the native JSON parser — `\u0003` decodes exactly, cp<0x80) |
| single-char fallback | `SENTINEL+ch` continuation entries | `MID+c` for c ∈ `[a-z0-9]` (36 guaranteed entries) |
| FORCE_ATOMIC | `{"option",":","-",".","0".."9"}` | identical set and order |

Both convention sets satisfy their §1 requirements (namespace prefix cannot
collide with bare role spellings; byte entries atomic; specials 0-4). The real
module's conventions are proven disjoint by control-char structure and
round-trip exactly through `src/common.h` parse_json (verified against
production `parse_vocab`/`load_roles` in the C++ harness).

### Pathological-input difference (documented, fail-closed direction)

Input text containing U+0001/U+0002/U+0003 or lone surrogates: the mock
encodes these via byte fallback; this module **raises ValueError**
(namespace chars are reserved; mission requires malformed-input fail-closed).
`base_tokenize` itself never raises (byte-identical to `format.py tokenize`),
so their producer guard sees the same base tokens; the row is rejected at
encode time. Their published batteries (UNICODE_STRS, ADVERSARIAL_STATES)
contain no such chars.

### Their test lines that are convention-coupled (update at swap-in)

In `evals/od-adapter/test_format_nl1.py` (their package-D commit ee93046):
1. `test_no_role_spelling_collisions` (~line 239): `spelling.startswith(mock.SENTINEL) or spelling.startswith("<0x")` → replace with `nt.classify_spelling(spelling) in ("single","mid","end","byte")` (import this module as `nt`); the bare-piece branch then only sees specials/atomic.
2. `test_oov_incumbent_unk_vs_nl1_byte_fallback` (~line 345): degraded-vocab filter `not k.startswith("<0x")` → `nt.classify_spelling(k) != "byte"`; and `mock.MockNl1Tokenizer(degraded)` → `nt.NlTokenizer(degraded, vocab_target=len(degraded))` (re-indexed contiguously as they already do). Expect `ValueError` on `encode_text("🚀")` — verified: my load validation rejects vocabs missing byte entries.
3. `test_native_piece_guard_subset_relation` (~line 305): the expected divergence set `["option xy : z", "the option 1 : first option 2 : second"]` was **re-verified unchanged with this real module** (see proof below) — no edit needed, but re-run to confirm against the final vocab.
4. Any other `mock.` references → import this module instead (`mock.FORCE_ATOMIC` → `nt.FORCE_ATOMIC`, etc.).

### Swap-in proof (run 2026-12-27, against their package-D commit ee93046 files, read-only copies in /tmp)

- Their `load_tokenizer_module(this file, None)` + `validate_tokenizer_protocol`: **PASS**; `build_tokenizer(None)` vocab SHA = `890c3314…` = published fixture.
- Their loader with explicit fixture `vocab.json` dict: **PASS**.
- Protocol differential vs incumbent on 33 inputs (their ADVERSARIAL_STATES + OOV_WORDS + UNICODE_STRS + İ/ﬃ/𝑥𝑦𝑧): `base_tokenize` == `fmt.tokenize`, deterministic, UNK-free, spellings↔ids aligned, role-spelling emission == incumbent: **all OK**.
- Their `test_native_piece_guard_subset_relation` logic with this module's spellings: no dangerous divergence; base-reject∧piece-accept set = `["option xy : z", "the option 1 : first option 2 : second"]` — **identical to their mock's expected set**.
- End-to-end: their `format_nl1.py` CLI with `--tokenizer-module` = this file + `--vocab` = fixture vocab.json built 24 synthetic items; all A1 binary invariants hold (CLS first, DECIDE at len−1, PAD-right, seps == k+2, targets sum to 1); production C++ `validate_sequence_spans` (ASan/UBSan harness, production `load_roles` on their emitted vocab.json/meta.json): **SPAN PASS on all 24 emitted rows** — the native guard accepts every row this tokenizer + their formatter emit.

Evidence: `swap-in-compat.md` + `swap-in-proof.json` in the evidence root.
