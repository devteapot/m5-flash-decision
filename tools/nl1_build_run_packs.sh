#!/usr/bin/env bash
# WS-B2 pack builds (lead scope reset 2026-12-28: build both candidate packs
# now; mechanical checks only; NO promotion/GPU until lead GO).
# CPU/host only. Exact reproduction argv; all pins verified fail-closed by
# tools/nl1_stage1_lm_pack.py itself (ARM_PINS, manifest, assignment, prereg).
#
# Usage:
#   tools/nl1_build_run_packs.sh <tag> <assign-path> <assign-sha> <out-base> <prereg-path> <prereg-sha> <expected-head> [jobs]
#
# <tag>       r1 | r2   (label only, used in logs)
# <out-base>  evidence dir for this assignment's packs, e.g. .../build-r1/packs
# Builds both arms (nl1, incumbent) x double-build (build-a, build-b).
set -euo pipefail
TAG=${1:?tag}; ASSIGN=${2:?assign}; ASSIGN_SHA=${3:?assign-sha}
OUT_BASE=${4:?out-base}; PREREG=${5:?prereg}; PREREG_SHA=${6:?prereg-sha}
EXPECT_HEAD=${7:?expected-head}; JOBS=${8:-8}

WT=/home/carlid/dev/m5-rig/wt/pod-nl1-residual
MANIFEST=/home/carlid/dev/m5-rig/private/pod-nl-data-pmc-v1/pmc-source-manifest.jsonl
MSHA=42bdc05924413a81e661c6d1efc4f50852de39155e55b5430a0d59e33ff60b70
NL1_VOCAB=/home/carlid/dev/m5-rig/private/pod-nl-tokenizer-v1/final-vocab-2026-12-27/build-a/vocab.json
INC_VOCAB=/home/carlid/dev/m5-rig/private/pod-nl-p0-final-evidence/packs/incumbent-control-v2/train/build-1/vocab.json
FMT=$WT/evals/od-adapter/format.py
F1=$WT/evals/od-adapter/format_nl1.py
FMT_SHA=f043c57c35a1433f4a6386d6f337deb346d8505bc0330ed07b052d197ff11a9e
F1_SHA=5c6c70fec62dff04eb837126cb738e3c9545ef4302742965e6a76441f29ea2e4
NL1_MOD=$WT/tools/nl1_stage1_testdata/nl_tokenizer.py
NL1_MOD_SHA=27f45e0d171a3bc4d7de115dc02edefc885ccd035357b217725a767bc6d7f7d8

cd "$WT"
# fail closed unless the worktree is clean at the committed HEAD
test -z "$(git status --porcelain)"
test "$(git rev-parse HEAD)" = "$EXPECT_HEAD"
# pin checks (fail closed before any build)
test "$(sha256sum "$MANIFEST" | cut -d' ' -f1)" = "$MSHA"
test "$(sha256sum "$ASSIGN" | cut -d' ' -f1)" = "$ASSIGN_SHA"
test "$(sha256sum "$PREREG" | cut -d' ' -f1)" = "$PREREG_SHA"
test "$(sha256sum "$NL1_VOCAB" | cut -d' ' -f1)" = "86af9d57073a6885fa055c139b6776a1ea1c5dacdad1c2c0bf95c9d849288c7d"
test "$(sha256sum "$INC_VOCAB" | cut -d' ' -f1)" = "0d1f53a3ec4c6899430648f6af6d3036c9d05a213df79b242d60e1a59908af00"
test "$(sha256sum "$FMT" | cut -d' ' -f1)" = "$FMT_SHA"
test "$(sha256sum "$F1" | cut -d' ' -f1)" = "$F1_SHA"
test "$(sha256sum "$NL1_MOD" | cut -d' ' -f1)" = "$NL1_MOD_SHA"

mkdir -p "$OUT_BASE"
chmod 700 "$OUT_BASE"

for build in build-a build-b; do
  echo "=== [$TAG] nl1/$build start $(date -u +%FT%TZ) ==="
  python3 tools/nl1_stage1_lm_pack.py build --arm nl1 \
    --manifest "$MANIFEST" --manifest-sha256 "$MSHA" \
    --vocab "$NL1_VOCAB" \
    --vocab-sha256 86af9d57073a6885fa055c139b6776a1ea1c5dacdad1c2c0bf95c9d849288c7d \
    --role-image-sha256 5562ba7b2bb82795e5a182aba848e6f54866c85ff0cf4f82ea017ba925b134f0 \
    --unk-id 1 \
    --tokenizer-module "$NL1_MOD" "$NL1_MOD_SHA" \
    --prereg "$PREREG" --prereg-sha256 "$PREREG_SHA" \
    --split-assignment "$ASSIGN" --split-assignment-sha256 "$ASSIGN_SHA" \
    --out-dir "$OUT_BASE/nl1/$build" --jobs "$JOBS"

  echo "=== [$TAG] incumbent/$build start $(date -u +%FT%TZ) ==="
  python3 tools/nl1_stage1_lm_pack.py build --arm incumbent \
    --manifest "$MANIFEST" --manifest-sha256 "$MSHA" \
    --vocab "$INC_VOCAB" \
    --vocab-sha256 0d1f53a3ec4c6899430648f6af6d3036c9d05a213df79b242d60e1a59908af00 \
    --role-image-sha256 113f0aa513e7c4211e468a4b9d44a303700bf5762c684881a7eed67063a0a2af \
    --unk-id -1 \
    --tokenizer-module "$FMT" "$FMT_SHA" \
    --tokenizer-module "$F1" "$F1_SHA" \
    --prereg "$PREREG" --prereg-sha256 "$PREREG_SHA" \
    --split-assignment "$ASSIGN" --split-assignment-sha256 "$ASSIGN_SHA" \
    --out-dir "$OUT_BASE/incumbent/$build" --jobs "$JOBS"
done

echo "ALL_BUILDS_DONE TAG=$TAG ASSIGN_SHA=$ASSIGN_SHA HEAD=$EXPECT_HEAD"
