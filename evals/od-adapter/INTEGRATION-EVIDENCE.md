# Full-Base Integration Evidence — Real-OD Model/Vocab Partition

**Seat:** `pod-vocab`
**Branch:** `rig/pod-vocab`
**Base commit:** `58195c16d2ea9b1967c8264c43870b50bde2fb78` (equals `rig/pod-model-od` HEAD)
**Full-base range:** `49c7ed2c428b18b745d6fff9a00ca91dbefcb820`..`58195c16d2ea9b1967c8264c43870b50bde2fb78`
**Date:** 2026-12-22

## 1. Scope

This document records full-base integration evidence for the Real-OD model/vocab
partition. The full-base diff spans 5 commits, 12 files, +2243/−87 lines:

| Commit | Subject |
|---|---|
| `30fdb76dfa131c80d1da8a73608b82467f8050a9` | Add expanded OD eval infrastructure and strict sequence guards |
| `536baad81b30d2909a1b652a4eda0b2b601689a5` | Harden OD count provenance and actual-item coverage |
| `408f285b34326987cd381899d4f7babfd12d4a30` | Replace OD-overlapping fixture and clarify legacy guards |
| `b3a48f592a9e6fa357312111b10e64dcd4511085` | Fail closed on OD count provenance |
| `58195c16d2ea9b1967c8264c43870b50bde2fb78` | Enforce real-OD count and coverage verification |

**Prior review coverage:** `reviewer-model` PASS'd `408f285..58195c1` (opt-in fixes
only) at 14:18:58Z. This document supplies evidence for the **full-base** diff
(`30fdb76` + 4 commits) as requested by lead at 14:19:39Z.

## 2. Expanded-Vocab Role/Model Contract (summary)

The contract is implemented across `format.py` (producer), `src/option_roles.h`
(consumer), `src/common.h` (shared bounds), and `src/infer.cpp`/`src/train.cpp`
(strict runtime guards). Full details in `README.md` and `REAL-NL-TRAINING-PLAN.md`.

| Area | Contract |
|---|---|
| **Vocab** | Preserve specials 0..4 and every supplied ID. Append contiguous uint16 IDs by `(-occurrence_count, blake2b-128 token hash)`, then append missing role tokens. Recompute `option_roles` + `role_image_sha256` from actual output vocab. |
| **Coverage** | `--require-full-coverage` recomputes actual item-text counts, requires exact supplied counts, fails before output on any actual OOV. `--real-od`/`--require-structured-manifest` rejects plain objects, requires structured `source_data_sha256`+`source_rows`, actual-count match, zero OOV. `source_provenance_verified` true only after all three; unverified source fields stay null. |
| **Sequence** | Optional P1 keeps state-token prefix, drops only suffix. Instructions, options, specials, final `[DECIDE]` stay token-identical. Non-state-only overflow is fatal. |
| **Verbatim roles** | Exact option ID/description spans and order from pinned `options()`; existing span-scoped role IDs; no parallel role format. |
| **Runtime** | `--strict-seq-len` rejects T > meta.max_seq_len, overlong rows, missing final `[DECIDE]` before model init. Dataset/meta width mismatch fails closed in both modes. |
| **Bounds** | V ≤ 65,536 and T ≤ 65,535 agree across Python metadata, `load_meta`, and `CudaModel::init`. |

**Model/vocab partition:** V enters ONLY via `tok_emb [V, 128]`;
`num_params = 1,050,752 + 128·V`. T enters via activation/attention cost, not
parameter count. Expanded V changes the role fingerprint and embedding shape; an
old V162/V180 checkpoint does NOT load into an expanded-vocab model.

## 3. CPU Test Evidence

All tests run on exact base `58195c16d2ea9b1967c8264c43870b50bde2fb78` in
`/home/carlid/dev/m5-rig/wt/pod-vocab`. Raw outputs in `/tmp/pod-vocab-evidence/`.

### 3.1 OD-Adapter suite (105 tests: 97 pass, 8 skip licensed-cache)

| File | Tests | Result | SHA256 of output |
|---|---:|---|---|
| `test_format.py` | 42 | OK | (included in 105) |
| `test_adapter.py` | 22 | OK | (included in 105) |
| `test_e2e.py` | 8 | OK | (included in 105) |
| `test_expanded_infrastructure.py` | 24 | OK | (included in 105) |
| `test_prep_additional.py` | 9 | OK | (included in 105) |
| **Total** | **105** | **OK (8 skip)** | `a158118e5f322cca9a7096032f834b841d2fdec70d2807aebe0b75f3d7cb6069` |

The 8 skips are pre-existing licensed-cache tests (require `evals/phase0/.cache`
fetch). All 33 expanded-infrastructure tests are synthetic/CPU and pass.

### 3.2 C++ CPU harness tests (compiled with `-std=c++17 -Wall -Wextra -Werror`)

| Harness | Compile | Run | Binary SHA256 |
|---|---|---|---|
| `option_roles_cpu_test.cpp` | OK | driven by `test_format.py` + `test_expanded_infrastructure.py` | `f4452e6e65ebf91e9927ba8d7828bbc1b92e8b3dd1598a8988f297ab123493c1` |
| `seq_len_cpu_test.cpp` | OK | standalone: 12/12 checks OK (`SEQ_LEN_CPU_OK`) | `ea8d16faa1ec732b5704964f9020890476d173ae2e757bb0003e5b2691b1241b` |

Standalone `seq_len_cpu_test` output SHA256:
`cdece69fd30aaceb8663f08e15225067b84b5cc9777e9515b669319145a84594`

### 3.3 Cross-repo test suites (full-base integration)

| Suite | Tests | Result | Output SHA256 |
|---|---:|---|---|
| `evals/od-measure` | 28 | OK | `aa4df3fc08cafb0534dcf91f550f60a4507a5d85b4f02f9a0dd6ece16559b014` |
| `tasks/phase1` | 18 | OK | `d0a19ac5554b6d1dd3bf45a2bcd05e467823964964dca2aefa8502d6e02c2ad1` |
| `tasks/phase2` | 14 | OK | `e9f9e25613d4fb9f651450846447b831e32f0b519e16cf845f2f1b55bbafe78c` |
| `tools/test_active_path.py` | 23 | OK | `14b7ea699e65e63bac271ce0806a9146aa0b4644aab1546ef49fa6c073900a71` |
| `tools/test_gem4_readout.py` | 6 | OK | `c7fac8402b7e84eb40562afa8c10813ce2bb03420a9bb86956025c6dbf56ba93` |
| `tools/test_hygiene.py` | 36 | OK | `bba183207be1645f5c3fd6a1255ffd8f7e241dd0f390e9e3bd14aae4f2b76e28` |
| `tools/test_legacy_scan.py` | 33 | OK | `698e19636509fccc13f614030fbd851469840bcd957d1374d5943008f11fe2d8` |
| `tools/test_operating_audit.py` | 6 | OK | `c6b9b1f09add0403cc07e90bfdf272129b1ddfa2f8f7675ea8218862f2516371` |
| `tools/test_oracle_gate_audit.py` | 9 | OK | `7fc5f2f21d548c41100beac4e406a660cb9de1f9215153fa438389d418d8eb81` |
| `tools/test_validate_results.py` | 30 | OK | `57fba4eb125c61076b84b366df55e0850f063129d2435577787666d72362d585` |

**Total: 308 tests across 11 suites, all PASS.**

### 3.4 Pre-existing failures (unrelated to this diff)

- `evals/phase0`: 1 failure — requires `python3 evals/phase0/phase0.py fetch`
  (licensed cache not present). Pre-existing on base.
- `tools/monitor`: 6 failures + 1 error — terminal-rendering frame-size tests.
  Pre-existing on base; unrelated to OD/vocab code paths.

## 4. Key File SHA256 (at base `58195c1`)

| File | SHA256 |
|---|---|
| `evals/od-adapter/format.py` | `ea84b1331461390cca6d31c9d164298f328ae954bb5bc9026d1ea6f1a8fe5c49` |
| `evals/od-adapter/test_format.py` | `fdf015fc2ef121e19b0e3957f7d779e810028850628e3bd8f4bcecf1e43c721b` |
| `evals/od-adapter/test_expanded_infrastructure.py` | `5a44977102d00a085ac53e43a9b8759d7e7080f344015bdd64638e9330dbe7ca` |
| `evals/od-adapter/test_prep_additional.py` | `09d70fd08d5421245562fac77f483e8b801ba76ce0468684b6153595f0945c6b` |
| `evals/od-adapter/option_roles_cpu_test.cpp` | `c12dc8d719e5e9b4d45f3b32d1cc948f2723d9ce69bd5356c3eef5306d72a398` |
| `evals/od-adapter/seq_len_cpu_test.cpp` | `2da1c2a16a21603a5496f36a711ec81ba182ebbe10d62f621d2a32ba145c2250` |
| `evals/od-adapter/README.md` | `b062b37f4ac14f1af8a21259840423b835ff5cc632d0221fd98109c71017da3f` |
| `evals/od-adapter/REAL-NL-TRAINING-PLAN.md` | `aabf91efa3f5b14ba6933dc50c1b1e089504ee77d80aee194983f6b1a1755e88` |
| `src/common.h` | `e2cd1c4b6900df90bbcee1d66b67ddef5ec902f4f7fbc4a3c43e1df5b3e0f767` |
| `src/option_roles.h` | `a6d96db88f15c2d1719e901c59931d035d865d92e665411227feb761cd058d8d` |
| `src/infer.cpp` | `5e6f216c604f8b97c41fca4d32c343c86b77a431407c7a0c616701b80d1534b0` |
| `src/train.cpp` | `6d0e9b75f270314c3bbfc31a0114cd6c20178334036e78746dab1e47b94e15f2` |
| `tools/test_active_path.py` | `a974d36e19dd4079b6298f4540b3f0096399e2076074e911bcce86778710267e` |

## 5. Scope Limits and Non-Claims

- **No GPU, no training, no raw OD.** All evidence is CPU/synthetic only.
- **Default plain (legacy) mode remains explicitly unverified** for OD use;
  only the opt-in role-complete path is covered by this evidence.
- **No model quality, step-time, VRAM, or training-utility claim.** CPU tests
  establish format and fail-closed behavior only.
- **External OD-disjointness is unmeasured and blocking** for any real-NL
  training. See `REAL-NL-TRAINING-PLAN.md` §5.
- **Expanded execution** requires direct session scope, compatible checkpoint,
  exact-HEAD review, and applicable insertion GO. None of these are granted here.
- Raw OD rows, converted OD data, token-count files, and generated OD vocabs
  remain in ignored local-eval storage and are not committed.

## 6. Verdict

**PASS** — Full-base integration evidence complete. 308 tests across 11 suites
pass on exact base `58195c16d2ea9b1967c8264c43870b50bde2fb78`. C++ CPU harnesses
compile clean under `-Wall -Wextra -Werror`. Ready for full-base review of
`49c7ed2..58195c1` (5 commits, 12 files, +2243/−87).
