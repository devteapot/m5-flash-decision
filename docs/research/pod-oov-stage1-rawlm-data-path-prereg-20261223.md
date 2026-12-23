# Stage 1 raw-LM synthetic data-path pre-registration

## Status and authority

This is a source-only package under lead ruling `5a96772b5c97198fdb75b59cf9dc63137bdba177d3795948ffa5201b2f0fda80`. The base is `7ff0ae2f65166fdba1440686c8be5472fc279bf3`. The package branch is `rig/pod-oov-rawlm-data-path`.

No execution is authorized by this pre-registration. Tests have not been run for this submission. No real corpus text, real pack, encoded-length census, model, host model, LM training, network, GPU, or production use is authorized.

The machine-readable pins, caps, and argv template are in `docs/research/pod-oov-stage1-rawlm-data-path-prereg-20261223.json`.

## Approved contract

IC-17 records `MODEL_INTERFACE_RAWLM_V1` and `pod-oov-stage1-rawlm-pack-v1`. The decision interface remains byte-identical. Raw-LM meta excludes decision fields and cross-rejects decision meta. The decision validator also rejects raw-LM meta.

Offsets are uint64 token indices. Binary files contain no stored padding. The exact file set, modes, sizes, and SHA-256 values are checked before binary parsing. Target, K, and outcome files are forbidden.

Raw-LM-only aliases are PAD 0, UNK 1, BOS 2, and EOS 3. ID 4 is rejected. Flagged BOS/EOS positions are checked against IDs 2 and 3. Payload IDs 0, 2, 3, and 4 are rejected. ID 1 requires arm2 UNK provenance and an aggregate count. Output-side special-ID masking is forbidden.

Segmentation uses `C = T - 2`, contiguous non-overlapping chunks, BOS on the first chunk, and EOS on the last. T1024 is only the synthetic-test constant and provisional prototype value. Empty encoded articles fail closed. Context and labels stay inside each row. Final T requires a later encoded-length and memory census and a separate lead GO.

The primary metric is corpus token-weighted `val_lm_nll`. The numerator is the sum of token cross-entropy over every unmasked next-token position in the exact val split. The denominator is the total predicted-position count across that split. Row or batch means are never averaged. Numerator, denominator, and ignored-boundary counts use fixed-order accumulation. Perplexity is `exp(val_lm_nll)`. Future scoring must bind the accumulator to the val pack totals and rejects test-split scoring.

## Synthetic coverage

The suite uses constructed vocabularies and articles only. It covers:

- Every `FORCE_ATOMIC` spelling, direct single-character matches, sentinel-variant fallback, sentinel-boundary multi-character matches, and UNK results.
- Bounded-cache eviction and deterministic ID equivalence against a fresh pinned `SubwordTokenizer`.
- Empty articles and encoded lengths 0, 1, C-1, C, C+1, kC, and kC+1 at T8 and the provisional T1024 constant.
- Offset, length, flag, special-ID, UNK-provenance, article-order, cross-pack, and stored-padding failures.
- Exact file sets, no-follow reads, directory mode 0700, file mode 0600, binary hashes, and O_EXCL preservation.
- Raw/decision mutual meta rejection using the existing Python `format.validate_metadata` and `format.build_metadata` functions.
- Exact real split-count guards and an explicit hold that prevents this package from loading any non-synthetic data class.
- Corpus token-weighted metric arithmetic with a case where the micro average differs from the mean of batch means.
- Aggregate fixture, input, in-memory output, and deterministic-repeat SHA-256 values.

Temporary directories contain only constructed loader fixtures for file-set, mode, hash, and O_EXCL tests. They contain no real text and are not a real pack build. The runner writes only an aggregate result JSON and its SHA-256 sidecar under the lead-approved output root.

The accepted candidate manifest, model, and vocab are read only for SHA-256 and identity verification. They are never loaded into a tokenizer. `tasks/phase1/gen.py` is imported only so the existing decision metadata validator can build and check a synthetic decision-shaped meta for cross-rejection. No generator data function is called and no target, K, or outcome data is written. The runtime is the accepted Linux x86_64 venv Python with NumPy 2.4.6. The runner verifies the executable SHA-256 and NumPy version before any project-module import or test.

## Execution gate

A separate lead GO must supply a fresh detached exact-HEAD worktree, the full argv and its SHA-256, and an absent output path. The runner verifies the exact package HEAD, pinned fix-parent and base ancestry, a clean worktree, every code and input SHA, the accepted candidate identity, and the ruling before running any test.

Proposed caps for that later GO are 8,589,934,592 bytes of memory, 2,147,483,648 bytes of swap, and 600 seconds. The external scope must set `M5_BG_MEM_MAX=8G`, `M5_BG_SWAP_MAX=2G`, and `RAWLM_WALL_CAP_SECONDS=600`. The runner cross-checks those values against argv before any project-module import. It then applies a hard address-space limit and a repeating wall timer before preflight. A shared deadline stops further tests even when `unittest` absorbs a signal. Expiry maps to exit 2. External `timeout --signal=TERM --kill-after=30s 600s` remains required.

The output parent must already exist with mode 0700 and must equal the pre-registered parent. Symlinked path components are rejected at preflight and at every write. Both the result and sidecar paths must be absent. Creation uses O_EXCL, forced mode 0600, file fsync, and parent-directory fsync. There is one write attempt and no retry. Any partial output is preserved. The record states which scope checks actually ran and still requires the external resource sidecar for swap and peak evidence. Argparse failure before output identification returns `INVALID_ARGV` with no result file and runs no test.

The argv hash covers the canonical argv after removing `--expected-argv-sha256` and its value. This avoids a self-referential hash. The result record contains only aggregate counts, fixed labels, and SHA-256 values. Lists are forbidden, and depth, container size, string size, and numeric types are checked. Lead must compare the result and external resource sidecars independently. Exit 0 alone is not acceptance. Runner contract tests do not replace lead preflight of the main error-record and deadline paths.

## Blocked work

The host-model step remains blocked. This package changes no CMake target, decision model, legacy policy, scanner rule, or runner provider path. No causal-mask, gradient, host-model, real-data census, pack, LM, or GPU test is included. Any later work needs the exact disposition required by ruling 5a96772b.
