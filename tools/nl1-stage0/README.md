# NL1 Stage-0 package A tools (seat pod-nl-data-pmc)

CPU-only input-manifest tooling for the NL1 tokenizer/data build. Authority:
`private/lead-newline-v1/PLAN.md` (sha256 2704e130…) + `AUTHORITY.md`.
Evidence root: `private/pod-nl-data-pmc-v1/` (0700 dirs / 0600 files,
immutable names via O_EXCL writes, aggregate-only reports).

## Files

- `nl1common.py` — fail-closed pins, pinned OD screen modules (SHA-verified),
  VERBATIM six-channel match semantics from the accepted PMC survivor
  re-audit wrapper (`logs/pod-corpora-pmc-cc0-5g-od-screen.py` 4d81423e…),
  exact/near-duplicate transitive closure (union-find; near-dup = 12-token
  shingle Jaccard ≥ 0.8, bottom-16 sketch candidates, df cap 200), positive
  controls, verdict convention.
- `build_pmc_manifest.py` — REGULAR-FILE PMC-CC0 source manifest from the raw
  snapshot + quarantine exclusion list (never the symlink survivor view);
  double-build with byte identity; cross-checks vs derived manifest
  66087d77…, raw manifest 8f82a5fc…, exclusion list 8bcf057d….
- `screen_inputs.py` — fresh OD-disjoint screen of exact input bytes
  (`--pkg pmc|p0|ebooks`): six channels + exact/near-dup transitive closure +
  positive controls; aggregate-only reports; exit 0 only on PASS.
- `verify_p0.py` — P0-25100 source verification: pack meta 1484d297ba… +
  source_data_manifest 0db01833… file pins, exact clean source rows
  (items SHAs 67b2c3af…/2cc82937…/a813b905… + per-row SHA maps), DecisionBank
  shard/license pins, DOUBLE-BUILD of `reproduce_pinned_plan` (producer
  48a4c791…), deterministic group splits (salt 21, group/component-intact,
  leak checks zero). Records vocab 655e7d9c… + binaries as NOT-NL1-INPUT.
- `ebooks_reserve.py` — Standard Ebooks reserve: parquet pins
  (09a74893…/2fdc4af4…), permissions, schema/row aggregates, provenance /
  license evidence state + gaps, deterministic conversion feasibility,
  fresh screen plan. Reserve only.
- `test_nl1_stage0.py` — unit tests (16): channel semantics, shingle
  identity vs pinned modules, closure mechanics, verdicts, manifest fixture
  double-build, immutable writes, and the full positive-control suite
  against the pinned OD reference (read-only, eval-only denial use).

## Run order

1. `python3 tools/nl1-stage0/test_nl1_stage0.py` (must pass)
2. `python3 tools/nl1-stage0/build_pmc_manifest.py --out-dir <evidence>`
3. `python3 tools/nl1-stage0/verify_p0.py --out-dir <evidence>`
4. `python3 tools/nl1-stage0/screen_inputs.py --pkg pmc --manifest <evidence>/pmc-source-manifest.jsonl --manifest-sha256 <sha> --out <evidence>/screen-pmc-report.json`
5. `python3 tools/nl1-stage0/screen_inputs.py --pkg p0 --items-dir <p0 items dir> --out <evidence>/screen-p0-report.json`
6. `<se venv python> tools/nl1-stage0/ebooks_reserve.py --out-dir <evidence>`
7. `<se venv python> tools/nl1-stage0/screen_inputs.py --pkg ebooks --payload-dir <se payload> --out <evidence>/screen-ebooks-slice-report.json`

OD reference is eval-only (denial structures for contamination exclusion);
no raw OD or third-party rows are emitted; reports are aggregate-only.
