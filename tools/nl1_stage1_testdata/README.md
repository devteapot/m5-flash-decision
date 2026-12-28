# nl1_stage1_testdata — pinned read-only reference inputs

- `nl_tokenizer.py`: exact blob of `tools/nl_tokenizer.py` at tokenizer
  commit `31b1f46f74ad4e71c0346fc4346eec21e91bb0e1` (rig/pod-nl-tokenizer),
  module SHA-256 `27f45e0d171a3bc4d7de115dc02edefc885ccd035357b217725a767bc6d7f7d8`
  (lead-released pin, private/lead-newline-v1/FINAL-VOCAB-STAGE2-RELEASE-2026-12-27.md).
  Used read-only by tools/nl1_stage1_lm_pack.py (NL1 arm) and its tests;
  the producer SHA-verifies it against the pin before every use.
