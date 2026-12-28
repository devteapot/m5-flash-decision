# NL1 native file/interface requirements (Stage-0 package D, seat pod-nl-native)

Status: FINAL-VOCAB CPU RERUNS PASS (see §8); final data manifest and the ONE
integrated independent review remain pending. All requirements below are
proven against the CURRENT native sources by evals/od-adapter/test_format_nl1.py
and evals/od-repr/nl1_transfer_proof.py (152 mock checks; 164 with the
published reference arm, both arms x {plain, ASan/UBSan}); source SHA256s are
pinned below. **CUDA changes required: NONE** (proof in §6). If the final
tokenizer interface cannot meet a requirement, STOP and route to lead — do not
expand scope into kernel changes.

Source pins (sha256 of file bytes at the package-D commit, branch
rig/pod-nl-native):

| File | SHA256 | Role |
|---|---|---|
| src/model.cu | 22bdb9f7439e8b47f032ea1605ca6cea76c767543bee0ae37114fd57ee9aaffa | kernels, validate_inputs, load |
| src/option_roles.h | 1166f06c0c59dc8caa54829e8e80784b177cd50214c255070bf3906e0894f938 | vocab/role/checkpoint contracts |
| src/common.h | c67d104bd478d7e52fcc4b714db3c64110dd315601ba322740bda252b133a2b9 | meta/dataset loaders, strict pre-flight, a1_pool_required parse (:337, :401-402, :425-426) |
| src/param_init.h | f7b32be39907c74a0907938c9db07911dd991bfa68d776af4652c3518a458fbe | param layout + deterministic init |
| src/model.h | 049b17eac51f2181d340f07553d018326ef76d5cd9b6dedfcaa58afb2c97c2b0 | ModelConfig, kOptionPoolMaxK=16 (:13) |
| src/train.cpp | 78a8e121cd6d571780ea95ca04bb5a0a3777999b344cd9cb5c8e6dc846a91c6a | --init-from (:592-601), --strict-seq-len (:530-560), a1-pool preflight (:486-497) |
| src/infer.cpp | 10d4271b9f6e2e9831beda3ce1e970209e3bb6b8fc8baac110a6ac0fbd803c5d | probs emission (:392-407), --strict-seq-len (:270+), a1-pool preflight (:220-231) |
| src/warm_start.h | cac825d62269bdef5edacc7b149ff787972cda5cddfa1113f0cd949d80f84a1f | append-only expansion (not needed for identical-vocab transfer) |
| evals/od-adapter/format.py | f043c57c35a1433f4a6386d6f337deb346d8505bc0330ed07b052d197ff11a9e | incumbent producer (unmodified) |
| evals/od-adapter/parse_infer.py | 9eef6fafef808c3ca282ae52d77ebad4332273a829b482f764738ae143ffe3c0 | parser (unmodified) |
| evals/od-adapter/adapter.py | d132442dffd06a52dac3adaf489e10e40356cfb45eb93fccecbd3c6eecf4c42d | label-index adapter (unmodified) |
| tasks/phase1/gen.py | aa2e0e784315ba809246c9e23f42452ea5b8f26dc550ab84f79dfb90025f93f7 | role contract owner |

## 1. vocab.json (consumed by src/common.h load_meta :421-427 + src/option_roles.h parse_vocab :237-253)

- Flat JSON object `{token_spelling: int_id}`; duplicate keys rejected
  (validate_unique_keys); IDs unique, non-negative, **contiguous from 0**;
  `vocab_size <= 65536` (uint16 token interface).
- **Specials IDs 0-4 with exact spellings**: `[PAD]`=0, `[UNK]`=1, `[CLS]`=2,
  `[SEP]`=3, `[DECIDE]`=4 (enforced by format.py `_validate_od_vocab` and the
  role contract; native parse_vocab enforces contiguity, load_roles enforces
  sep/decide ids).
- **Role-required bare spellings must exist** (src/option_roles.h
  derive_roles :511-531; tasks/phase1/gen.py build_option_roles :174-216):
  `option`, `:`, and `1`..`k_max` (k_max=8); numeric table needs at least one
  of `-`, `.`, or an all-ASCII-digit spelling (derive_roles collects every
  token whose spelling is `-`, `.`, or `[0-9]+` — numeric_spelling :255-260).
- **FORCE_ATOMIC apply semantics (producer-side requirement)**: the apply
  must emit each role spelling as a single atomic token when a base token
  equals it exactly, and must NEVER emit a bare role spelling as a piece of a
  longer base token. This preserves the option-header span guard semantics
  (see §4). Proven equivalent in test_format_nl1.py
  (TestSpanGuardEquivalence).
- File bytes are hashed verbatim at load (`vocab_sha256 = sha256(file bytes)`,
  common.h:425) and written raw UTF-8 (`ensure_ascii=False`): the native
  minimal JSON parser replaces non-ASCII `\u` escapes with `?`
  (format.py:1127 comment). **Byte-fallback entries should use ASCII-safe
  spellings** (mock uses `<0x00>`..`<0xFF>`); sentinel-namespaced mid-word
  pieces must use a namespace prefix that cannot collide with bare role
  spellings (mock uses `##`).
- Target size <= 16384 + 256 + specials (PLAN §2); contiguous IDs <= 65536.

## 2. meta.json (consumed by src/common.h load_meta :376-430)

Required root fields (strict 32-bit ints): `vocab_size`, `max_seq_len`
([1,65535]), `k_max`, `sep_id`, `decide_id`, `pad_id` (aliases
`sep_token/sep_id/sep` etc.); optional `cls_id`, `unk_id`, `num_train`,
`num_val`. Plus `option_roles` — an object that must match
`derive_roles(vocab.json)` **field-by-field** (load_roles
option_roles.h:568-603; fail-closed except the pinned legacy V=162
identity). Emitted by format.py `build_metadata`/`build_option_roles`
(byte-compatible canonical JSON; Python and C++ role_image_sha256 agree —
proven in nl1_transfer_proof.py check P1 for both arms).

NL1 extension fields (format_nl1.py only; absent = legacy behavior
unchanged, proven by the legacy-meta runner tests):
- `a1_pool_required: 1` — declares the A1 position-indexed readout
  mandatory. Runners pre-flight reject with exit 1 (`data error: meta.json
  declares a1_pool_required=1 but --a1-pool was not passed`) when the meta
  declares it but `--a1-pool` was not given (meta-gated check after
  load_meta in src/train.cpp and src/infer.cpp; parsed in src/common.h
  load_meta as optional int, validated 0/1; harness mode
  `a1-pool-preflight` in evals/od-repr/nl1_transfer_cpu_test.cpp;
  runner-level tests evals/od-repr/test_nl1_a1_pool_preflight.py).
  Lead ruling 2026-12-27: mandatory `--a1-pool` preflight rejection.
- `guard_intersection: "reference_row_mask_and_piece_guard"` — records the
  lead-ruling-2026-12-27 intersection row mask applied at format time
  (see §7 Addendum A).

## 3. Binary dataset files (consumed by src/common.h Dataset::load :457-541)

- `{split}_tokens.bin` uint16 LE, flat `[N * max_seq_len]`, PAD-right;
  `{split}_len.bin` int32 LE `[N]` (valid length, `[DECIDE]` at len-1);
  `{split}_k.bin` int32 LE `[N]` (K in [1, k_max]);
  `{split}_target.bin` float32 LE `[N * k_max]` (first K sum to 1, zero
  beyond K); `{split}_outcome.bin` int32 LE `[N]` in [0, K).
  Eval-only splits omit target/outcome (load requires them absent).
- A1 row layout: `[CLS] state [SEP] instructions [SEP] (option_line [SEP])*K
  [DECIDE]`; device readout runs with `--a1-pool 1` (ModelConfig.a1_pool,
  model.h:155) — position-indexed post-SEP spans, span j -> option j.
- **Strict sequence length**: format-time overflow is a hard error with NO
  truncation (format_nl1.py has no truncation flag; PLAN §4). At runtime use
  `--strict-seq-len` (train.cpp:530-560, infer.cpp:270+) so any overlong row
  or missing `[DECIDE]` exits 1 instead of silently truncating
  (default drivers truncate: infer.cpp:186, train.cpp:286).

## 4. Tokenizer apply protocol (producer-side; owned by pod-nl-tokenizer)

`format_nl1.py` loads a module exposing `build_tokenizer(vocab=None)` ->
object with: `.vocab` (dict), `.base_tokenize(text)` (pinned regex
pretokenization, byte-identical to format.py `tokenize` input),
`.encode_base_token(tok)` (list[int]; must raise on unencodable input —
fail-closed, never silent UNK), `.spellings_of_base_token(tok)`,
`.encode_text(text)`, `.spellings_of(text)`.

Required semantics (all proven in test_format_nl1.py):
- Pinned regex pretokenization `[a-z0-9]+|[^\sa-z0-9]` over `text.lower()`.
- Deterministic greedy longest-match per base token; fallback chain
  subword piece -> single char -> UTF-8 byte; **[UNK] unreachable by
  construction** with an explicit assertion (all 256 byte values present as
  atomic fallback entries).
- Sentinel-namespaced mid-word pieces (continuation pieces carry a namespace
  prefix) so mid-word pieces never collide with bare role spellings.
- FORCE_ATOMIC role spellings (§1): bare role spellings appear in the output
  exactly where the incumbent word-level tokenizer emits them. Consequence
  (proven): producer-level guard decisions are exactly equivalent to the
  incumbent line, and the native piece-level guard
  (validate_sequence_spans option_roles.h:658-697, run unconditionally in
  CudaModel::validate_inputs model.cu:2280-2340) accepts every emitted row —
  a piece-level candidate implies a base-level candidate.
- Known characterized divergence (fail-closed direction only, documented in
  test_format_nl1.py test_native_piece_guard_subset_relation): prose like
  `option xy : z` (multi-piece word between keyword and colon) or well-formed
  sequential pre-SEP headers is rejected by the producer's base-token guard
  but would pass the native piece-level scan. The producer rejects first, so
  no such row is ever emitted; in A1 mode the device ignores pre-SEP content
  for pooling anyway (model.cu:861-893).

## 5. Checkpoint / transfer interface (rawLM -> decision)

- Format (option_roles.h:730-856): 92-byte header — magic `M5CKPT1\0` (:730),
  u32 fingerprint_size=64, 64-char identity =
  `sha256("m5-checkpoint-identity-v1\n" + role_image_sha256 + "\n" +
  vocab_sha256)` (:769-775), u64 num_params, u64 payload_bytes, then exactly
  `num_params` float32 LE. Decode fails closed on identity, num_params,
  payload-size, truncation, or trailing bytes (:822-856).
- **Identical Stage-1/Stage-2 vocab within each arm** (NL1 plan): transfer is
  the `--init-from` identity-checked load (train.cpp:592-601) — decode under
  the same context, params verbatim; no vocab expansion needed
  (warm_start.h append-only expansion is for growing vocabs only).
- **Optimizer-state reset semantics**: the file carries no optimizer state
  (payload size exactness enforced at decode, option_roles.h:851-854); m/v
  are zeroed at model init (model.cu:2087-2089); `load()` copies params only
  (model.cu:3047-3054); train.cpp constructs a fresh model before
  `--init-from`; `adam_step_` is a zero-initialized host member
  (model.cu:1819). Proven in nl1_transfer_proof.py check O1 and in
  evals/od-repr/test_nl1_fresh_load.py (driver-level event-order proof
  through the real train.cpp main + source anchors).
- **Lead ruling 2026-12-27 (G1/G3), implemented**: manifests bind source
  job, step, architecture and the exact checkpoint SHA — **no format
  change** (schema `nl1-transfer-manifest-v2`, verified fail-closed in
  nl1_transfer_proof.py checks N4/N4b/N4c/N4d). Stage-2 init-from is
  **fresh-process only, optimizer step0; stepped-load/resume forbidden** —
  proven by test_nl1_fresh_load.py: init-from load occurs exactly once at
  steps=0 before the first step; the only other load site (train.cpp:709)
  is the post-loop best-checkpoint restore (after the last step, no steps
  follow); any resume-like argv is rejected by parse_args ("unknown arg").
- **Remaining format-level note**: the checkpoint format itself still binds
  no step/architecture fields (option_roles.h:730-856) — per the ruling
  these bindings live at the manifest layer only; any future format change
  would require separate review.
- Fail-closed negatives proven (both arms, plain + ASan/UBSan): vocab
  mismatch, role mismatch (ctx- and meta-level), geometry mismatch
  (num_params, truncation, trailing byte, wrong d_model), cross-arm decode
  both directions, raw/legacy payload rejection, step-pin mismatch.

## 6. CUDA changes: NONE required (proof)

- The A1 readout kernel is token-ID-agnostic: option_pool_kernel A1 mode
  (model.cu:855-893) derives spans purely from `sep_id`/`decide_id` and
  position indexing; every span token is pooled; no kernel reads token
  spellings.
- Role tables are derived host-side from vocab.json (derive_roles
  option_roles.h:511-531) and passed to the device as ID tables
  (OptionRoleView); the numeric mask is ID-based (:605-652).
- Padded-K readout zeroes probs beyond K (model.cu:796-810); infer emission
  prints only k < K (infer.cpp:392-407) — unchanged by vocabulary content.
- Vocab size only enters via `vocab_size <= 65536` and the embedding layout
  (param_init.h compute_layout :67-123) — both vocab-agnostic.
- Therefore a new vocabulary + role image + checkpoint identity requires no
  kernel, launcher, or driver change; only data files (vocab.json, meta.json,
  binaries) and argv pins (`--a1-pool 1`, `--strict-seq-len`, T/B/steps).
- Host-side only (no .cu change; src/model.cu SHA unchanged): the lead-ruling
  2026-12-27 mandatory `--a1-pool` preflight adds a meta-gated check in
  src/train.cpp (:486-497) and src/infer.cpp (:220-231) plus the optional
  `a1_pool_required` field parse in src/common.h load_meta (:337, :401-402,
  :425-426). No kernel, device code, or checkpoint-format change.

## 7. Reference tokenizer status

evals/od-adapter/nl1_mock_tokenizer.py remains as the MOCK fixture (synthetic
corpus, deterministic char-BPE, `##` sentinel namespace, `<0xXX>` byte
spellings) and its test suite (test_format_nl1.py) stays mock-specific.

**Published reference (supersedes the mock for integration)**: pod-nl-tokenizer
shipped `tools/nl_tokenizer.py` @ rig/pod-nl-tokenizer commit
`31b1f46f74ad4e71c0346fc4346eec21e91bb0e1` (superseding 44736ba7 / 42b37a7)
with the exact `build_tokenizer(vocab)` swap-in protocol of §4 — point
`--tokenizer-module` at that file directly (no adapter needed). Integration
proven in evals/od-adapter/test_nl1_tokenizer_integration.py (28 tests,
commit-pinned fail-closed): production C++ parse_vocab/derive_roles reproduce
their published fixture SHAs (vocab 890c3314…, role image fce46c08…) exactly
through the U+0001/2/3 namespace spellings; their published meta.json
(max_seq_len=4096) loads natively with T=4096 binaries; the full 164-check
transfer proof passes with the reference tokenizer as the NL1 arm.
Documented behavioral differences (their spec §7/§9, all fail-closed or
producer-mitigated): §7.1 span-guard permissive divergence family (rejected
at format time by the producer base-token guard — verified), §7.2 multi-digit
numeric pieces outside the numeric mask (irrelevant for A1 readout), §9
namespace chars in input raise at encode time (row rejected; mock
byte-fallbacks them).

**Addenda A–C (their explicit review-package request, @31b1f46)** — cite
`docs/nl1-tokenizer-addenda.md` in rig/pod-nl-tokenizer (evidence copy:
`private/pod-nl-tokenizer-v1/nl1-tokenizer-addenda.md`):
- **Addendum A (reference row mask)**: `reference_row_mask(state, instructions,
  option_texts, vocab_or_tok, k_max)` = (a) incumbent producer any-candidate
  rule on state base tokens AND (b) production `validate_sequence_spans` over
  the word-level reference encoding of the full A1 row (FORCE_ATOMIC role
  spellings → role IDs, all other base tokens → [UNK]);
  `intersection_row_mask(...)` = reference_row_mask AND the piece-level guard
  over the NL1 encoding. Lead ruling 2026-12-27 (A1-only): NL1 must reject
  every row the reference rejects; no prose escaping, no fallback acceptance.
  **Implemented in format_nl1.py** (`reference_row_mask` /
  `intersection_row_mask`, applied in `build_split` for both arms) and
  differential-proven against their module (74 corpus rows agree incl.
  raise-for-raise on out-of-domain input; 296 piece-guard port combinations
  agree; numeric header ground-truth vectors `option 25/01/3.14/123/1234/5/
  10/100 : x` → REJECT, `option -5/- 5/0.5 : x` → ACCEPT cross-checked
  against the real incumbent producer fn; common-item acceptance unchanged:
  79 base-accepted rows also intersection-accepted, both arms).
- **Addendum B (numeric fail-closed)**: `numeric_mask_complete(text, tok)` —
  True iff every numeric-spelling base token (`-`, `.`, ASCII `[0-9]+`)
  encodes entirely to numeric_value_ids members. Ground truth pinned:
  single-char numerics mask-complete (`-5`, `0.5` → True); any multi-digit
  run breaks completeness (`25`, `3.14`, `-0.13`, `0.72` → False). A1
  readout does not consult the numeric mask (src/model.cu:855-893); flagged
  for lead if canonical-mode numeric tasks are ever planned. Differential-
  proven in the integration suite.
- **Addendum C (interchange JSON encoding)**: every interchange JSON MUST be
  `ensure_ascii=False` raw UTF-8; the C++ parser decodes `\uXXXX` exactly
  only for cp<0x80 and replaces cp≥0x80 with '?' (src/common.h
  json_detail::Parser::string; raw non-escape bytes pass through as-is).
  All format_nl1.py / nl1_transfer_proof.py / test-fixture JSON writers use
  `ensure_ascii=False` + `encoding="utf-8"` (audited 2026-12-27; vocab.json
  was already raw UTF-8). Note: Python's json always escapes cp<0x20 control
  chars as `\u00XX` even with ensure_ascii=False — safe, since cp<0x80
  escapes decode exactly. Pinned in evals/od-repr/test_nl1_json_encoding.py
  (6 synthetic tests + 2 env-gated final-package tests): producer raw-UTF-8
  writes; production C++ parse round-trip of every spelling byte-exactly via
  the harness `vocab-echo` oracle mode
  (plain + ASan/UBSan); hazard characterization — escaped cp≥0x80 spellings
  corrupt SILENTLY to '?' (entry count and file SHA unchanged) while escaped
  collision pairs fail closed at validate_unique_keys; full CLI end-to-end
  (main() writes → C++ parses → span guard accepts). Their
  `validate_interchange_json_bytes(data)` is the reference guard.

## 8. Final vocab package (published 2026-12-27)

Authorization and scope: lead's `TOKENIZER-GO-2026-12-27.md` SHA256
`aba875c399cac7960129c9537922a380c76c15fdae128f4ceae1058b36960d3a`
authorized CPU tokenizer training/freeze on exactly
`pmc-tokenizer-input-manifest.json` SHA256
`8b92ca859ebfee03e93801c0da96a38434fceffe7e186834b7fe00d203fd3fff`.
That manifest is PMC-CC0 tokenizer input, **not** authorization to format its
corpus as decision rows. P0/decision-data use remains subject to its separate
data ruling and publisher-hardening hold. No OD, GPU, model training, score
rerun, shape probe, or rig/main merge is authorized here.

Package: `private/pod-nl-tokenizer-v1/final-vocab-2026-12-27/`, module
`tools/nl_tokenizer.py` @ `31b1f46f74ad4e71c0346fc4346eec21e91bb0e1`
(file SHA256 `27f45e0d171a3bc4d7de115dc02edefc885ccd035357b217725a767bc6d7f7d8`).
Independent native rehash verified every file mode (dirs 0700/files 0600),
all 12 `sha256sums.txt` entries, and byte identity between build-a/build-b for
`vocab.json`, `meta.json`, and `train_report.json`.

| Artifact | SHA256 / value |
|---|---|
| `build-a/vocab.json` = build-b | `86af9d57073a6885fa055c139b6776a1ea1c5dacdad1c2c0bf95c9d849288c7d` |
| `build-a/meta.json` = build-b | `79c74eeeca9183d2a8bd45f5639d40a1438faada289bb951c6afd2bbdc04518b` |
| `build-a/train_report.json` = build-b | `c63f5c52f72275ff2e5373414af0195009499eddd145e8fbec63d4c81dc5946d` |
| role image | `5562ba7b2bb82795e5a182aba848e6f54866c85ff0cf4f82ea017ba925b134f0` |
| merge sequence | `d854371d18f754290c9a009822ce17ab04dcb1203c9449165d825395c7802de5` |
| `inflation.json` | `dc83d10ec31d5b8454e6166de041be7c2d1d43b3dd51a9d2930a806d8e509ab2` |
| `HYPERPARAMS-FROZEN.json` | `8350c0a4f0e4424aec6a1a284903c142573cb670f45cc8c21a1b483c714650a8` |
| `FINAL-REPORT.md` | `668160669091b009276c72f5cc985bc422580c378b27f7e6f2f56b5453ab3418` |
| `sha256sums.txt` | `497e520c165aaa78c197880fec47b4468de1e540f870a5fc6b8ee0bb256d073c` |

Contract: 16,543 contiguous IDs; specials 0–4; FORCE_ATOMIC/role IDs 5–18;
`numeric_value_ids` 7–18; `k_max=8`; `max_seq_len=4096`; all 256 byte-fallback
entries present; UNK unreachable by construction. Python `fmt.build_option_roles`
and production C++ `derive_roles` reproduce the published meta/role image
exactly. `src/model.cu` remains SHA256
`22bdb9f7439e8b47f032ea1605ca6cea76c767543bee0ae37114fd57ee9aaffa`;
**no CUDA change is required**.

Final-vocab native verification (synthetic/non-OD fixtures only):
- `test_nl1_tokenizer_integration.py`: 28/28 PASS with the final vocab and
  28/28 PASS in default synthetic mode; 74/74 reference-mask and intersection
  agreements, 296/296 guard-port agreements, and the full 164-check transfer
  record PASS with zero failures in plain + ASan/UBSan for both arms using
  newly generated checkpoints. The final vocab additionally rejects
  `option xy : z` at the piece layer (fail-closed); the remaining divergence
  is producer-rejected and no dangerous piece-reject/base-accept direction was
  found.
- `test_nl1_fresh_load.py` + `test_nl1_a1_pool_preflight.py`: 22/22 PASS with
  the final vocab, real `train.cpp` main, fresh synthetic checkpoints, and
  ASan/UBSan.
- `test_nl1_json_encoding.py`: 8/8 PASS in final mode; producer bytes and
  meta/role identity match, the interchange guard accepts the package, and
  production C++ `vocab-echo` matches 16,543/16,543 spellings byte-exactly in
  plain + ASan/UBSan (1,409 non-ASCII spellings).
- Synthetic rejection yield at T=512: 56/76 accepted, yield
  `0.2631578947368421`; report SHA256
  `f80ead7f6f461bd73da5eaaa79b9221e4f60ac12a178ae43b6622f9c50c72b4e`,
  byte-identical to the prior synthetic report. This is **not** the required
  final-data-manifest yield, which remains pending the data GO/manifest.

Non-OD inflation over the approved PMC tokenizer corpus: mean
`1.1536236222958491` units/base token; p50 `1.1049723756906078`, p95
`1.6666666666666667`, p99 `2.3333333333333335`, p99.9 `4.0`, max `366.0`.
Keep the frozen recommendation **T=4096 / B=1 / init-batch1**. Consumers must
measure per-row inflated lengths on the final authorized decision data,
fail-closed reject overflow without truncation, and seek a new lead addendum
before changing T or other hyperparameters. Final corpus screening must
exclude U+0001/U+0002/U+0003 and lone surrogates (G10).

The integration, fresh-load/preflight, and JSON tests accept opt-in final
inputs through `NL1_TOKENIZER_FIXTURE_DIR` +
`NL1_TOKENIZER_LOAD_PUBLISHED_VOCAB=1` and `NL1_FINAL_VOCAB_DIR`,
respectively; default runs retain the original synthetic fixtures. Exact
commands, input/output SHAs, and logs are recorded in the native final-vocab
evidence addendum.
