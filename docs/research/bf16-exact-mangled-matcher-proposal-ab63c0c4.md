# BF16 exact-mangled matcher proposal (ab63c0c4)

Status: CPU-only proposal. No provider call, retry, Stage-B, admission, training, data-blob reuse, promotion, or merge is authorized. The pinned provider runner is preserved unchanged as a control; this proposal adds a separate matcher and tests, not an integrated provider runner. Earlier proposal snapshots, including `5a7ad168`, are superseded and are not approval evidence.

## Authority and preserved evidence

Lead readjudication `logs/lead-review-bf16-stage-a-0540z-20261223.json`, SHA-256 `ab63c0c49852acfe3a9438393ee1ee3b96af731a3b73ed212d834f876f37378b`, accepts the raw compile/SASS gates on existing artifacts and identifies parser/mapper defects as the original BLOCKED cause. Full Stage-A/admission remains incomplete and unauthorized.

Lead verdict `logs/lead-bf16-matcher-verdict-20261223.json`, SHA-256 `13568b5ccdb266d454ed76059bcb9978300331f3c3cb65c00912db4d51ca7612`, rejects `5a7ad168` for L-M1 and L-M2. The aggregate repro is `logs/lead-bf16-matcher-adversarial-20261223.json`, SHA-256 `792b673160c44fcab8934dd9193da4898fa60fd2ec52903cfc4bd36b4f63ce10`. This snapshot addresses both findings.

The 18-file staging was explicitly pinned by accepted B1 Stage A and disclosed in preexec. The earlier scope characterization was overbroad; no covert runner deviation is asserted here. Admission fields remain unusable, including the unmeasured `O=0` default. Actual budget records are for spend monitoring only.

Preserved inputs, unchanged:

| Artifact | SHA-256 |
| --- | --- |
| Original BLOCKED result | `6f3893962f0ca3b5b6db999155650f5b75b9f70e5091c38ad8b2667f52ab4155` |
| Pod local analysis | `7354518395309e4a8db6af836c4569c7d35608a34a1fe7915a58b3680920ba0d` |
| Quarantine record | `8d954b9c9e1d3fd7acbc9c1a745de835eda0aa978fe4c2bffed7c81925cf9320` |
| Preexec record | `58c2ec84808a0e72bb11329725ea5c07854144dc200ed9b2e70a04c559de61a5` |
| Pinned provider runner | `794a365ce7d3cb18b199fcc28e8a9a60c55cd2b84ed35fa9ea19e02c2443cf51` |

## Proposal files

- `tools/bf16_exact_mangled_matcher.py`: new provider-free parser, exact-mangled census, independent display-binding checks, and artifact-scoped helper dispositions.
- `tools/test_bf16_exact_mangled_matcher.py`: new focused synthetic and preserved-raw-artifact tests.
- `tools/bf16_capped_modal_run.pinned-794a365c.py`: byte-identical reference copy of the pinned runner, used only as a failing control.
- This document.

No existing tracked source, driver, plan, data, or provider-runner file is modified.

## Matcher changes

1. **Exact BF16 allowlist:** map only the pinned full mangled template signature and numeric Kind 0/1/2 to FORWARD/BACKWARD_A/BACKWARD_B using preserved `src/model.h` lines 79-83. The resulting allowlist contains exact actual mangled identifiers verified against authoritative `cuobjdump -symbols`; demangled string equality is not used for this allowlist.
2. **Authoritative symbol census:** parse well-formed `STT_FUNC` rows from `cuobjdump -symbols` and retain type, binding, and visibility metadata. Reject malformed rows, duplicate identifiers, and unsupported metadata. Require the symbol set and SASS section set to match in both directions. The scoped runtime helper requires `STT_FUNC/STB_WEAK`; preserved original kernels may use `STB_GLOBAL`. Non-`_Z` identifiers use exact token and identity matching and reject underscore, punctuation, prefix, and suffix lookalikes.
3. **Fail-closed SASS parsing:** require a valid function header, exactly one headerflags line with EF_CUDA_SM89 and no other architecture flag in every section, nonempty instructions, unique strictly increasing instruction offsets, and canonical uppercase offset-based instruction spelling. Record predicates and all opcode counts. Unknown section lines, malformed instructions, glued or lowercase target opcodes, target tokens in operands, and comment-decoy inconsistencies block; comments themselves are not instruction evidence.
4. **Complete census and identity cross-check:** require all 42 original kernels in each binary, exactly three allowed BF16 instantiations in BF16 and zero in FP32, no unknown or duplicate sections, sm_89 exclusivity, no excluded HMMA/QMMA, no global QMMA, and all 30 source-applicable FFMA gates in both binaries. Paired `nm --defined-only` and `nm -C --defined-only` inputs must agree on address/type columns and provide an exact full mangled-to-display binding for every `_Z` section; missing, swapped, conflicting, or malformed bindings block. This nm pairing is an identity consistency check only, not device-symbol membership or substantive hardware evidence; cuobjdump remains authoritative for device symbols.
5. **Artifact-scoped runtime helper:** dispositions are empty by default. An exact identifier applies only when lead-review SHA, original-result SHA, and raw-SASS SHA are present as lowercase 64-hex values and all match. The raw-SASS scope hash must also equal the hash computed from the parsed SASS text. The ab63c0c4 `__cuda_sm70_warpsync` disposition requires `STT_FUNC/STB_WEAK`, the exact excluded-helper classification, EF_CUDA_SM89, the complete FFMA/HMMA/QMMA forbidden-family tuple, and `supplies_required_kernel_evidence=false`. Its opcode tuple is pinned to exactly `("WARPSYNC", "RET.ABS.NODEC", "BRA", "NOP")`. Additions, substitutions, duplicates, and reordering block at construction and matching. Actual instructions are checked against this fixed tuple independently of the supplied disposition. Missing or malformed fields, scope mismatches, other opcodes, target opcodes, duplicates, and architecture mismatches block. Target-family prohibitions cannot be relaxed by a disposition. This is not a general helper allowlist.
6. **Strict source-helper matching:** source helpers require exact display-base equality with the inventory logical name. Template-looking prefixes, fragment-namespace members, `__nv_bfloat16` members, and other broad namespace matches remain unknown and block for lead review; inventory labels containing slashes or constructor descriptions are not patterns.
7. **Optional-helper census:** the declared helper inventory count must match the inventory list. Optional helpers may be absent, but multiple sections mapping to one logical helper, or a total above the declared inventory count, block instead of being silently accepted.

## Focused verification

Run from this worktree:

```bash
python3 -B tools/test_bf16_exact_mangled_matcher.py
```

Result for this hardened proposal: **21 tests PASS** in about one second, with no provider call.

Coverage includes numeric enum casts, exact non-`_Z` token boundaries and punctuation lookalikes, loose source-helper prefixes and fragment/BF16 namespace lookalikes, unknown and duplicate sections, bidirectional symbol/section mismatches, missing or swapped demangled bindings, architecture mismatches and flagless sections, excluded HMMA/QMMA, missing FFMA, glued/lowercase target opcodes, missing or mismatched helper scope hashes, malformed helper classification/opcode/architecture/family/evidence fields, helper target and unexpected opcodes, duplicate optional helpers and declared-count mismatches, instruction offsets/predicates, and comment decoys. L-M1 regressions cover global, local, and unknown helper bindings, wrong symbol type, and unsupported visibility. L-M2 regressions cover broadened, substituted, duplicate, and reordered opcode lists at construction and matching. Every confirmed false-PASS control from the initial proposal, the first independent review, and lead verdict `13568b5c` has a regression test.

Preserved raw replay:

- FP32: 42 sections, complete census PASS, zero allowed BF16 sections; `train.sass` SHA-256 `9995641a01686b86d30c868d1506c45d2a6bb9f5ebaa8127efb3df8ab8d25a16`.
- BF16 without a helper disposition: the three exact allowed sections now map, but `__cuda_sm70_warpsync` remains unclassified and BLOCKED.
- BF16 with the ab63c0c4 artifact-bound disposition: 46 sections = 42 original + 3 allowed + 1 scoped runtime helper; complete census PASS. The helper retains `STT_FUNC/STB_WEAK/STV_DEFAULT` and exactly `WARPSYNC`, `RET.ABS.NODEC`, `BRA`, and `NOP`. Each allowed section has two `HMMA.16816.F32.BF16` and zero QMMA. No excluded-kernel HMMA/QMMA or missing required FFMA was found. `train.sass` SHA-256 is `cac87b1f7de43767523f21483a2e30dbe298950be6df5f8a2e4460e27bda9556`, matching the preserved local manifest.
- The byte-identical pinned-runner control still reproduces the original template and non-`_Z` mapper failures.

## Integration boundary and limitations

This is a matcher proposal, not an integrated provider-runner review. The matcher checks consistency of the supplied evidence; it does not independently authenticate provider-generated files or replace a pinned logical-to-mangled map. Before any future provider run, integrate the matcher into a corrected runner, pin the new runner SHA/image/argv and all evidence hashes (including SASS, cuobjdump, cxxfilt, and paired nm outputs), obtain independent integrated-runner review, and receive a new explicit lead GO. Do not reuse the pinned runner SHA for modified code.

Binary SHA-256 values remain remote-reported; train binaries were not available locally for independent rehashing. `O`/admission overhead remains incomplete, and no admission or timing conclusion is drawn. Demangled display cross-checks are not substantive hardware gates. The helper disposition applies only to the hash-bound artifact and review named above. No quality, readiness, cross-provider, training, Stage-B, admission, or integrated-runner approval is claimed.
