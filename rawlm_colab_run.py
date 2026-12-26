#!/usr/bin/env python3
"""Run the wrapper-free Raw-LM CUDA trainer on Colab through the shared pool."""

import argparse
import hashlib
import io
import json
import math
import os
import re
import shlex
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile

import colab_run as base
import rawlm_early_stop as early_log

SOURCE_FILES = [
    "rawlm/CMakeLists.txt",
    "rawlm/rawlm_common.h",
    "rawlm/rawlm_data.h",
    "rawlm/rawlm_data.cpp",
    "rawlm/rawlm_reference.h",
    "rawlm/rawlm_reference.cpp",
    "rawlm/rawlm_model.h",
    "rawlm/rawlm_vram.h",
    "rawlm/rawlm_model.cu",
    "rawlm/rawlm_train.cpp",
    "rawlm/rawlm_cpu_tests.cpp",
    "rawlm/rawlm_train_args_tests.cpp",
    "rawlm/rawlm_early_stop_tests.cpp",
    "rawlm_assemble.py",
    "rawlm_verify_inputs.py",
    "rawlm_checkpoint_manifest.py",
]
PACK_SUFFIXES = ("tokens", "offsets", "lengths", "flags")
SPLITS = ("train", "val", "test")
DATASET_ROOT = "/mnt/ssd/m5-datasets"
ASSEMBLER_REMOTE = "/content/rawlm_assemble.py"
CHECKPOINT_HEADER = struct.Struct("<8sI11iQQQ")
CHECKPOINT_NUM_PARAMS = 5241472
CHECKPOINT_BYTES = CHECKPOINT_HEADER.size + CHECKPOINT_NUM_PARAMS * 4
CONTINUATION_INIT_FROM = ("/home/carlid/dev/m5-rig/artifacts/"
                          "pod-oov-stage1-131072-20261224T1255Z-wave1246-capture/"
                          "checkpoint-step00122880.bin")
CONTINUATION_INIT_SHA256 = "5e189367b6292860dd0968ae496e5e90e73b8cbdf3e5329713fb9be526f3e93d"
CONTINUATION_INIT_BYTES = 20965968
CONTINUATION_INIT_STEP = 122880
CONTINUATION_INIT_SEED = 44
CONTINUATION_INIT_NUM_PARAMS = 5241472
CONTINUATION_REMOTE_INIT = "init.bin"
DECAY_SCALE_PROFILE = "best131072-decay16384"
CONSTANT_SCALE_PROFILE = "best131072-constant16384"
CHAINED_INIT_PROFILES = frozenset((DECAY_SCALE_PROFILE, CONSTANT_SCALE_PROFILE))
DECAY_SCALE_INIT_FROM = ("/home/carlid/dev/m5-rig/artifacts/"
                         "pod-oov-stage1-best122880-decay8192-20261224T153857Z/"
                         "checkpoint-best.bin")
DECAY_SCALE_INIT_SHA256 = "01ebf1e8805f38cb3706f52b0574b36ea0bbdb44adb39df8b809befec80cedaa"
DECAY_SCALE_INIT_BYTES = 20965968
DECAY_SCALE_INIT_LOCAL_STEP = 8192
DECAY_SCALE_INIT_GLOBAL_STEP = 131072
DECAY_SCALE_INIT_SEED = 44
DECAY_SCALE_INIT_NUM_PARAMS = 5241472
B_BEST_PROFILE = "bbest141312-constant12288-es2"
B_BEST_INIT_FROM = ("/home/carlid/dev/m5-rig/artifacts/"
                    "pod-oov-stage1-best131072-constant16384-20261224T165100Z/"
                    "checkpoint-best.bin")
B_BEST_INIT_SHA256 = "1a185d572cf33cad6713ff4a5a90887b2b91215f6fb4f797fbe2036d3b7fb47f"
B_BEST_INIT_BYTES = 20965968
B_BEST_INIT_LOCAL_STEP = 10240
B_BEST_INIT_GLOBAL_STEP = 141312
B_BEST_INIT_SEED = 44
B_BEST_INIT_NUM_PARAMS = 5241472
B_BEST_INIT_VAL_NLL = 4.678250118
B_BEST_FORBIDDEN_FINAL_SHA256 = "5eb894bb23c8c2672d2f86fd8fb80ad2dd20e188bffb8bad9f00ac6a10057f46"
SCALE_D256_L4_PROFILE = "scale-d256-l4"
SCALE_D256_L4_LONG_PROFILE = "scale-d256-l4-32768"
SCALE_D256_L4_PROFILES = frozenset((SCALE_D256_L4_PROFILE,
                                    SCALE_D256_L4_LONG_PROFILE))
SCALE_D256_DEEP_PROFILE = "scale-d256-l8f341-32768"
SCALE_D256_FROM_SCRATCH_PROFILES = frozenset((
    *SCALE_D256_L4_PROFILES, SCALE_D256_DEEP_PROFILE))
SCALE_D320_DEEP_WIDE_PROFILE = "scale-d320-h10-l10-f341-cos49152"
SCALE_D320_F1280_PROFILE = "scale-d320-h10-l10-f1280-cos49152"
SCALE_D320_L13_F886_PROFILE = "scale-d320-h10-l13-f886-cos49152"
SCALE_D320_FROM_SCRATCH_PROFILES = frozenset((
    SCALE_D320_DEEP_WIDE_PROFILE, SCALE_D320_F1280_PROFILE,
    SCALE_D320_L13_F886_PROFILE))
SCALE_D448_F1792_PROFILE = "scale-d448-h14-l10-f1792-cos49152"
SCALE_D448_F1792_COS40960_PROFILE = "scale-d448-h14-l10-f1792-cos40960"
SCALE_D448_FROM_SCRATCH_PROFILES = frozenset((
    SCALE_D448_F1792_PROFILE, SCALE_D448_F1792_COS40960_PROFILE))
# Stage-1 XL ladder (exact conditional lead GO private/lead-stage1-xl-go-v1):
# larger from-scratch rawlm d_head=32 arms, probe-gated on free Colab T4.
SCALE_D512_F2048_COS40960_PROFILE = "scale-d512-h16-l10-f2048-cos40960"
SCALE_D576_F2304_COS40960_PROFILE = "scale-d576-h18-l10-f2304-cos40960"
SCALE_D640_F2560_COS40960_PROFILE = "scale-d640-h20-l10-f2560-cos40960"
SCALE_STAGE1_XL_FROM_SCRATCH_PROFILES = frozenset((
    SCALE_D512_F2048_COS40960_PROFILE, SCALE_D576_F2304_COS40960_PROFILE,
    SCALE_D640_F2560_COS40960_PROFILE))
COSINE_DECAY_FROM_SCRATCH_PROFILES = frozenset((
    SCALE_D320_DEEP_WIDE_PROFILE, SCALE_D320_F1280_PROFILE,
    SCALE_D320_L13_F886_PROFILE,
    SCALE_D448_F1792_PROFILE, SCALE_D448_F1792_COS40960_PROFILE,
    *SCALE_STAGE1_XL_FROM_SCRATCH_PROFILES))
SCALE_ALL_FROM_SCRATCH_PROFILES = frozenset((
    *SCALE_D256_FROM_SCRATCH_PROFILES, *SCALE_D320_FROM_SCRATCH_PROFILES,
    *SCALE_D448_FROM_SCRATCH_PROFILES, *SCALE_STAGE1_XL_FROM_SCRATCH_PROFILES))
# From-scratch FP32 T1024 D320 H10 L10 with zero-warmup cosine decay:
# 2*V*D + L*(2*D + 4*D*D + 3*D*F) + D parameters.
SCALE_D320_DEEP_WIDE_NUM_PARAMS = 17855680
SCALE_D320_DEEP_WIDE_CHECKPOINT_BYTES = (
    CHECKPOINT_HEADER.size + SCALE_D320_DEEP_WIDE_NUM_PARAMS * 4)
# Four-times-FF Stage-1 shape arm; Stage-2-incompatible and not a continuation.
SCALE_D320_F1280_NUM_PARAMS = 26870080
SCALE_D320_F1280_CHECKPOINT_BYTES = (
    CHECKPOINT_HEADER.size + SCALE_D320_F1280_NUM_PARAMS * 4)
# Parameter-identical deeper arm: D320/H10/L13/F886 from-scratch cosine.
# 2*16374*320 + 13*(2*320 + 4*320*320 + 3*320*886) + 320 = 26,870,080,
# exactly matching L10/F1280. Stage-2-incompatible and not a continuation.
SCALE_D320_L13_F886_NUM_PARAMS = 26870080
SCALE_D320_L13_F886_CHECKPOINT_BYTES = (
    CHECKPOINT_HEADER.size + SCALE_D320_L13_F886_NUM_PARAMS * 4)
# Stage-1 scaled-parameter arm: D448/H14/L10/F1792 from-scratch cosine.
# 2*16374*448 + 10*(2*448 + 4*448*448 + 3*448*1792) + 448 = 46,793,152
# (+74.1% over the 26,870,080 incumbent). Head dim 448/14 = 32 (even, >= 2).
# Checkpoint bytes = 80 + 4*46,793,152 = 187,172,688. Stage-2-incompatible.
SCALE_D448_F1792_NUM_PARAMS = 46793152
SCALE_D448_F1792_CHECKPOINT_BYTES = (
    CHECKPOINT_HEADER.size + SCALE_D448_F1792_NUM_PARAMS * 4)
# Stage-1 XL ladder arms. Exact counts computed with the production layout
# code (rawlm::compute_layout in rawlm/rawlm_common.h, V=16374):
# 2*V*D + L*(2*D + 4*D*D + 3*D*F) + D parameters; d_head = D/H = 32 (even, >= 2).
# D512/H16/L10/F2048: 2*16374*512 + 10*(2*512 + 4*512*512 + 3*512*2048) + 512
#   = 58,720,768 (+25.5% over D448). Checkpoint bytes = 80 + 4*58,720,768.
SCALE_D512_F2048_NUM_PARAMS = 58720768
SCALE_D512_F2048_CHECKPOINT_BYTES = (
    CHECKPOINT_HEADER.size + SCALE_D512_F2048_NUM_PARAMS * 4)
# D576/H18/L10/F2304: 2*16374*576 + 10*(2*576 + 4*576*576 + 3*576*2304) + 576
#   = 71,959,104. Checkpoint bytes = 80 + 4*71,959,104.
SCALE_D576_F2304_NUM_PARAMS = 71959104
SCALE_D576_F2304_CHECKPOINT_BYTES = (
    CHECKPOINT_HEADER.size + SCALE_D576_F2304_NUM_PARAMS * 4)
# D640/H20/L10/F2560: 2*16374*640 + 10*(2*640 + 4*640*640 + 3*640*2560) + 640
#   = 86,508,160. Checkpoint bytes = 80 + 4*86,508,160.
SCALE_D640_F2560_NUM_PARAMS = 86508160
SCALE_D640_F2560_CHECKPOINT_BYTES = (
    CHECKPOINT_HEADER.size + SCALE_D640_F2560_NUM_PARAMS * 4)

# CPU-only eval-only package: deterministic checkpoint-validation path that
# scores harvested L13/F886 checkpoints on the same validation split with
# ZERO optimizer steps and ZERO weight updates. Not a training profile.
# Execution requires a separate exact lead GO.
EVAL_ONLY_L13_BEST_PROFILE = "eval-only-l13f886-best36864"
EVAL_ONLY_L13_FINAL_PROFILE = "eval-only-l13f886-final40960"
EVAL_ONLY_L13_BEST_HEADER_STEP = 36864
EVAL_ONLY_L13_FINAL_HEADER_STEP = 40960
EVAL_ONLY_L13_BEST_SHA256 = (
    "3329bab1c902b46710980a4cf76280fcef3c053fb199c8faa6b1fc96646511d7")
EVAL_ONLY_L13_FINAL_SHA256 = (
    "27acceb61485b5015415aa4002026c32b7e69dfe793838046e1c9f9f3543f586")
EVAL_ONLY_L13_BEST_BYTES = 107480400
EVAL_ONLY_L13_FINAL_BYTES = 107480400
EVAL_ONLY_L13_BEST_PATH = (
    "/home/carlid/dev/m5-rig/artifacts/"
    "pod-oov-stage1-d320-h10-l13-f886-cos49152-20261225T2215Z/"
    "checkpoint-best.bin")
EVAL_ONLY_L13_FINAL_PATH = (
    "/home/carlid/dev/m5-rig/artifacts/"
    "pod-oov-stage1-d320-h10-l13-f886-cos49152-20261225T2215Z/"
    "checkpoint.bin")
EVAL_ONLY_PROFILES = frozenset((
    EVAL_ONLY_L13_BEST_PROFILE, EVAL_ONLY_L13_FINAL_PROFILE))
# CPU-only continuation proposal: the verified from-scratch best checkpoint has
# identical local/global step 36864. Final step 40960 and every other init are forbidden.
D320_BEST36864_LR1E5_PROFILE = "d320-best36864-lr1e5-8192"
D320_BEST36864_LR1E5_INIT_FROM = (
    "/home/carlid/dev/m5-rig/artifacts/"
    "pod-oov-stage1-d320-h10-l10-f341-cos49152-20261225T0608Z/"
    "checkpoint-best.bin")
D320_BEST36864_LR1E5_INIT_SHA256 = "606170faa828b38b966744a168f49c621e335a19966a955b03aba04fd5856045"
D320_BEST36864_LR1E5_INIT_BYTES = 71422800
D320_BEST36864_LR1E5_INIT_LOCAL_STEP = 36864
D320_BEST36864_LR1E5_INIT_GLOBAL_STEP = 36864
D320_BEST36864_LR1E5_INIT_SEED = 44
D320_BEST36864_LR1E5_INIT_NUM_PARAMS = 17855680
D320_BEST36864_LR1E5_INIT_VAL_NLL = 4.442120049
D320_BEST36864_FINAL40960_SHA256 = "94942d267069185c5b4bc053d6775ae4dacd527b2fc32c12477e00b8f42ec45c"
# CPU-only proposal from the verified F1280 best36864 checkpoint. Local optimizer
# steps restart at zero; global step/row start at 36864. Final40960 and every
# other init source are forbidden. Execution requires a separate exact lead GO.
D320_F1280_BEST36864_LR1E5_PROFILE = "d320-f1280-best36864-lr1e5-8192"
D320_F1280_BEST36864_LR1E5_INIT_FROM = (
    "/home/carlid/dev/m5-rig/artifacts/"
    "pod-oov-stage1-d320-h10-l10-f1280-cos49152-20261225T1316Z/"
    "checkpoint-best.bin")
D320_F1280_BEST36864_LR1E5_INIT_SHA256 = "ddcc4905c5a182cda9c1b1805d770fc7d2539564ecafeb67f1c46ca46b5d6677"
D320_F1280_BEST36864_LR1E5_INIT_BYTES = 107480400
D320_F1280_BEST36864_LR1E5_INIT_LOCAL_STEP = 36864
D320_F1280_BEST36864_LR1E5_INIT_GLOBAL_STEP = 36864
D320_F1280_BEST36864_LR1E5_INIT_SEED = 44
D320_F1280_BEST36864_LR1E5_INIT_NUM_PARAMS = 26870080
D320_F1280_BEST36864_LR1E5_INIT_VAL_NLL = 4.367161866
D320_F1280_BEST36864_FINAL40960_SHA256 = "e7642585266cbb61d2b45ce02091bd116c7fd70792bb1a9bf1900d3c9ce3aaad"
# CPU-only descriptive branch under lead ruling 64a46a1d: fresh-optimizer init
# from the F1280 global-38912 best over rows [38912,47104). Rows [38912,43008)
# replay job 1543163b and [43008,47104) are new to this branch. Checkpoint init
# zeroes both Adam moments; this is not an optimizer resume. Final43008 and every
# other init are forbidden. NO execution without review and a new exact lead GO.
D320_F1280_BEST38912_LR1E6_PROFILE = "d320-f1280-best38912-lr1e6-8192"
D320_F1280_BEST38912_LR1E6_INIT_FROM = (
    "/home/carlid/dev/m5-rig/artifacts/"
    "pod-oov-stage1-d320-f1280-best36864-lr1e5-20261225T1740Z/"
    "checkpoint-best.bin")
D320_F1280_BEST38912_LR1E6_INIT_SHA256 = "22c5d209cc74998ad547c3da328fdaa1666cf686fcb91931ad8db2523d5084d5"
D320_F1280_BEST38912_LR1E6_INIT_BYTES = 107480400
D320_F1280_BEST38912_LR1E6_INIT_LOCAL_STEP = 2048
D320_F1280_BEST38912_LR1E6_INIT_GLOBAL_STEP = 38912
D320_F1280_BEST38912_LR1E6_INIT_SEED = 44
D320_F1280_BEST38912_LR1E6_INIT_NUM_PARAMS = 26870080
D320_F1280_BEST38912_LR1E6_INIT_VAL_NLL = 4.339271455
D320_F1280_BEST38912_FINAL43008_SHA256 = "ec22835f1f9cdb88d5ded1d86ebf182547767f06f4f366297db478cf2c12f6c7"
# CPU-only matched control for job 56b7cc92. It shares the exact init, rows,
# optimizer reset, evaluation, early stop, and caps; only constant LR changes.
# Execution requires independent review and a separate exact lead GO.
D320_F1280_BEST38912_LR1E5_CONTROL_PROFILE = "d320-f1280-best38912-lr1e5-control-8192"
# Continuation from only the verified D320 best38912 checkpoint. Its header/local
# step is 2048 while the external global row cursor is 38912. Final43008 and
# every other init source are forbidden.
D320_BEST38912_LR1E6_PROFILE = "d320-best38912-lr1e6-8192"
D320_BEST38912_LR1E6_INIT_FROM = (
    "/home/carlid/dev/m5-rig/artifacts/"
    "pod-oov-stage1-d320-best36864-lr1e5-20261225T1040Z/"
    "checkpoint-best.bin")
D320_BEST38912_LR1E6_INIT_SHA256 = "7637e643e0e7c5f2d43b056e0e664f0e5ae188731b989b4958c4da4e9e8610e1"
D320_BEST38912_LR1E6_INIT_BYTES = 71422800
D320_BEST38912_LR1E6_INIT_LOCAL_STEP = 2048
D320_BEST38912_LR1E6_INIT_GLOBAL_STEP = 38912
D320_BEST38912_LR1E6_INIT_SEED = 44
D320_BEST38912_LR1E6_INIT_NUM_PARAMS = 17855680
D320_BEST38912_LR1E6_INIT_VAL_NLL = 4.417187811
D320_BEST38912_FINAL43008_SHA256 = "38e94f847f8551ca109b2c6a46da69202841b2e3d8728d281890a82a03fdd16b"
# From-scratch FP32 T1024 D256 H8 L4 F1024 on the accepted V16374 pack:
# 2*V*D (token embedding + head) + L*(2*D + 4*D*D + 3*D*F) (per-layer LN,
# Q/K/V/O, gate/up/down) + D (final LN) = 12580096 parameters.
SCALE_D256_L4_NUM_PARAMS = 12580096
SCALE_D256_L4_CHECKPOINT_BYTES = CHECKPOINT_HEADER.size + SCALE_D256_L4_NUM_PARAMS * 4
D256_LOWLR_PROFILE = "d256-best20480-lowlr8192"
D256_LOWLR_INIT_FROM = ("/home/carlid/dev/m5-rig/artifacts/"
                        "pod-oov-stage1-scale-d256-l4-32768-20261224T2010Z/"
                        "checkpoint-best.bin")
D256_LOWLR_INIT_SHA256 = "c9e2a68e34b45dc0e5cfca2977b38e75c7326ca6b40ce0257edc8e5742ac3663"
D256_LOWLR_INIT_BYTES = 50320464
D256_LOWLR_INIT_LOCAL_STEP = 20480
D256_LOWLR_INIT_GLOBAL_STEP = 20480
D256_LOWLR_INIT_SEED = 44
D256_LOWLR_INIT_NUM_PARAMS = 12580096
D256_LOWLR_INIT_VAL_NLL = 4.818081474
D256_BEST28672_LOWLR_PROFILE = "d256-best28672-lowlr8192"
D256_BEST28672_LOWLR_INIT_FROM = (
    "/home/carlid/dev/m5-rig/artifacts/"
    "pod-oov-stage1-d256-best20480-lowlr8192-20261224T2115Z/checkpoint-best.bin")
D256_BEST28672_LOWLR_INIT_SHA256 = "88c289e07f0719c16a687c0d3b9e019e3119bd7e3f94acd0140db4eafaa456e8"
D256_BEST28672_LOWLR_INIT_BYTES = 50320464
D256_BEST28672_LOWLR_INIT_LOCAL_STEP = 8192
D256_BEST28672_LOWLR_INIT_GLOBAL_STEP = 28672
D256_BEST28672_LOWLR_INIT_SEED = 44
D256_BEST28672_LOWLR_INIT_NUM_PARAMS = 12580096
D256_BEST28672_LOWLR_INIT_VAL_NLL = 4.658967375
D256_BEST36864_LOWLR_PROFILE = "d256-best36864-lowlr8192"
D256_BEST36864_LOWLR_INIT_FROM = (
    "/home/carlid/dev/m5-rig/artifacts/"
    "pod-oov-stage1-d256-best28672-lowlr8192-20261224T2138Z/checkpoint-best.bin")
D256_BEST36864_LOWLR_INIT_SHA256 = "df6504dfd5fc78d8236d8c94a63b77b66e9e51fd82449ef9a96712d64d1cbce9"
D256_BEST36864_LOWLR_INIT_BYTES = 50320464
D256_BEST36864_LOWLR_INIT_LOCAL_STEP = 8192
D256_BEST36864_LOWLR_INIT_GLOBAL_STEP = 36864
D256_BEST36864_LOWLR_INIT_SEED = 44
D256_BEST36864_LOWLR_INIT_NUM_PARAMS = 12580096
D256_BEST36864_LOWLR_INIT_VAL_NLL = 4.607869035
D256_BEST36864_LR1E5_PROFILE = "d256-best36864-lr1e5"
D256_L8_BEST24576_LR3E5_PROFILE = "d256-l8-best24576-lr3e5-8192"
D256_L8_BEST24576_LR3E5_INIT_FROM = (
    "/home/carlid/dev/m5-rig/artifacts/"
    "pod-oov-stage1-scale-d256-l8f341-32768-20261224T2340Z/"
    "checkpoint-best.bin")
D256_L8_BEST24576_LR3E5_INIT_SHA256 = "8d7204b17a04d7cecdffdc98d93e20737a077d96b80eb85487aeb51cc3e40be5"
D256_L8_BEST24576_LR3E5_INIT_BYTES = 50320464
D256_L8_BEST24576_LR3E5_INIT_LOCAL_STEP = 24576
D256_L8_BEST24576_LR3E5_INIT_GLOBAL_STEP = 24576
D256_L8_BEST24576_LR3E5_INIT_SEED = 44
D256_L8_BEST24576_LR3E5_INIT_NUM_PARAMS = 12580096
D256_L8_BEST24576_LR3E5_INIT_VAL_NLL = 4.771095469
D256_L8_BEST32768_LR3E5_PROFILE = "d256-l8-best32768-lr3e5-8192"
D256_L8_BEST32768_LR3E5_INIT_FROM = (
    "/home/carlid/dev/m5-rig/artifacts/"
    "pod-oov-stage1-d256-l8-best24576-lr3e5-8192-20261225T0136Z/"
    "checkpoint-best.bin")
D256_L8_BEST32768_LR3E5_INIT_SHA256 = "88a60227be346559aba75c225a70f90f563dbd8197e91e9ca780205cadc70d66"
D256_L8_BEST32768_LR3E5_INIT_BYTES = 50320464
D256_L8_BEST32768_LR3E5_INIT_LOCAL_STEP = 8192
D256_L8_BEST32768_LR3E5_INIT_GLOBAL_STEP = 32768
D256_L8_BEST32768_LR3E5_INIT_SEED = 44
D256_L8_BEST32768_LR3E5_INIT_NUM_PARAMS = 12580096
D256_L8_BEST32768_LR3E5_INIT_VAL_NLL = 4.570299006
# CPU-only proposal 20261225T0357Z: accepted 43a4d204 best checkpoint.
# Header/local step 4096 is distinct from the external global row cursor 36864.
D256_L8_BEST36864_LR1E5_PROFILE = "d256-l8-best36864-lr1e5-8192"
D256_L8_BEST36864_LR1E5_INIT_FROM = (
    "/home/carlid/dev/m5-rig/artifacts/"
    "pod-oov-stage1-d256-l8-best32768-lr3e5-8192-20261225T0308Z/"
    "checkpoint-best.bin")
D256_L8_BEST36864_LR1E5_INIT_SHA256 = "196d795e36dc22e188a39d499d67c524fc537294f7ee76f85cd72daf4d6fc98b"
D256_L8_BEST36864_LR1E5_INIT_BYTES = 50320464
D256_L8_BEST36864_LR1E5_INIT_LOCAL_STEP = 4096
D256_L8_BEST36864_LR1E5_INIT_GLOBAL_STEP = 36864
D256_L8_BEST36864_LR1E5_INIT_SEED = 44
D256_L8_BEST36864_LR1E5_INIT_NUM_PARAMS = 12580096
D256_L8_BEST36864_LR1E5_INIT_VAL_NLL = 4.547010202
D256_PROFILES = frozenset((*SCALE_D256_FROM_SCRATCH_PROFILES, D256_LOWLR_PROFILE,
                           D256_BEST28672_LOWLR_PROFILE,
                           D256_BEST36864_LOWLR_PROFILE,
                           D256_BEST36864_LR1E5_PROFILE,
                           D256_L8_BEST24576_LR3E5_PROFILE,
                           D256_L8_BEST32768_LR3E5_PROFILE,
                           D256_L8_BEST36864_LR1E5_PROFILE))
CHECKPOINT_NUM_PARAMS_BY_PROFILE = {
    **{name: SCALE_D256_L4_NUM_PARAMS for name in D256_PROFILES},
    SCALE_D320_DEEP_WIDE_PROFILE: SCALE_D320_DEEP_WIDE_NUM_PARAMS,
    SCALE_D320_F1280_PROFILE: SCALE_D320_F1280_NUM_PARAMS,
    SCALE_D320_L13_F886_PROFILE: SCALE_D320_L13_F886_NUM_PARAMS,
    SCALE_D448_F1792_PROFILE: SCALE_D448_F1792_NUM_PARAMS,
    SCALE_D448_F1792_COS40960_PROFILE: SCALE_D448_F1792_NUM_PARAMS,
    SCALE_D512_F2048_COS40960_PROFILE: SCALE_D512_F2048_NUM_PARAMS,
    SCALE_D576_F2304_COS40960_PROFILE: SCALE_D576_F2304_NUM_PARAMS,
    SCALE_D640_F2560_COS40960_PROFILE: SCALE_D640_F2560_NUM_PARAMS,
    D320_BEST36864_LR1E5_PROFILE: SCALE_D320_DEEP_WIDE_NUM_PARAMS,
    D320_BEST38912_LR1E6_PROFILE: SCALE_D320_DEEP_WIDE_NUM_PARAMS,
    D320_F1280_BEST36864_LR1E5_PROFILE: SCALE_D320_F1280_NUM_PARAMS,
    D320_F1280_BEST38912_LR1E6_PROFILE: SCALE_D320_F1280_NUM_PARAMS,
    D320_F1280_BEST38912_LR1E5_CONTROL_PROFILE: SCALE_D320_F1280_NUM_PARAMS,
}
CONTINUATION_PROFILES = frozenset(("best122880-fixed8192", "best122880-decay8192",
                                   *CHAINED_INIT_PROFILES, B_BEST_PROFILE,
                                   D256_LOWLR_PROFILE, D256_BEST28672_LOWLR_PROFILE,
                                   D256_BEST36864_LOWLR_PROFILE,
                                   D256_BEST36864_LR1E5_PROFILE,
                                   D256_L8_BEST24576_LR3E5_PROFILE,
                                   D256_L8_BEST32768_LR3E5_PROFILE,
                                   D256_L8_BEST36864_LR1E5_PROFILE,
                                   D320_BEST36864_LR1E5_PROFILE,
                                   D320_BEST38912_LR1E6_PROFILE,
                                   D320_F1280_BEST36864_LR1E5_PROFILE,
                                   D320_F1280_BEST38912_LR1E6_PROFILE,
                                   D320_F1280_BEST38912_LR1E5_CONTROL_PROFILE))
EARLY_STOP_PROFILES = frozenset((B_BEST_PROFILE, D256_LOWLR_PROFILE,
                                 D256_BEST28672_LOWLR_PROFILE,
                                 D256_BEST36864_LOWLR_PROFILE,
                                 D256_BEST36864_LR1E5_PROFILE,
                                 D256_L8_BEST24576_LR3E5_PROFILE,
                                 D256_L8_BEST32768_LR3E5_PROFILE,
                                 D256_L8_BEST36864_LR1E5_PROFILE,
                                 D320_BEST36864_LR1E5_PROFILE,
                                 D320_BEST38912_LR1E6_PROFILE,
                                 D320_F1280_BEST36864_LR1E5_PROFILE,
                                 D320_F1280_BEST38912_LR1E6_PROFILE,
                                 D320_F1280_BEST38912_LR1E5_CONTROL_PROFILE,
                                 *SCALE_ALL_FROM_SCRATCH_PROFILES))
# The pinned D128 from-scratch reference logs are not comparable to a different
# architecture, and an early stop truncates the shared step prefix, so the
# repeat-delta gate is skipped for these profiles only.
REPEAT_COMPARE_SKIP_PROFILES = SCALE_ALL_FROM_SCRATCH_PROFILES
CONTINUATION_RUN_ARGS = {
    "gpu": "T4",
    "time_budget": 1800.0,
    "exec_timeout": 2400.0,
    "upload_chunk_mib": 32,
    "batch_size": 1,
    "seq_len": 1024,
    "d_model": 128,
    "n_heads": 4,
    "n_layers": 4,
    "d_ff": 512,
    "lr": 3e-4,
    "seed": 44,
    "max_steps": 8192,
    "max_rows": 131072,
    "start_row": 122880,
    "init_global_step": 0,
    "val_rows": 2048,
    "eval_every": 2048,
    "eval_batches": 2048,
    "log_every": 512,
    "save_every": 2048,
    "unique_checkpoints": True,
    "validate_pack": True,
    "self_test": True,
    "measure_vram": True,
    "rawlm_skip_test": True,
    "allow_truncate": False,
    "vram_cap_mb": 14000.0,
    "init_from": CONTINUATION_INIT_FROM,
}
RUN_PROFILES = {
    "capture4096": {
        "gpu": "T4",
        "time_budget": 1800.0,
        "exec_timeout": 2400.0,
        "upload_chunk_mib": 32,
        "batch_size": 1,
        "seq_len": 1024,
        "d_model": 128,
        "n_heads": 4,
        "n_layers": 4,
        "d_ff": 512,
        "lr": 3e-4,
        "seed": 44,
        "max_steps": 4096,
        "max_rows": 4096,
        "val_rows": 256,
        "eval_every": 512,
        "eval_batches": 256,
        "log_every": 64,
        "save_every": 512,
        "allow_truncate": False,
        "validate_pack": True,
        "self_test": True,
        "rawlm_skip_test": True,
        "measure_vram": True,
        "vram_cap_mb": 14000.0,
        "unique_checkpoints": True,
    },
    "scale65536": {
        "gpu": "T4",
        "time_budget": 3600.0,
        "exec_timeout": 5400.0,
        "upload_chunk_mib": 32,
        "batch_size": 1,
        "seq_len": 1024,
        "d_model": 128,
        "n_heads": 4,
        "n_layers": 4,
        "d_ff": 512,
        "lr": 3e-4,
        "seed": 44,
        "max_steps": 65536,
        "max_rows": 65536,
        "val_rows": 2048,
        "eval_every": 4096,
        "eval_batches": 2048,
        "log_every": 512,
        "save_every": 4096,
        "allow_truncate": False,
        "validate_pack": True,
        "self_test": True,
        "rawlm_skip_test": True,
        "measure_vram": True,
        "vram_cap_mb": 14000.0,
        "unique_checkpoints": True,
    },
    "scale131072": {
        "gpu": "T4",
        "time_budget": 7200.0,
        "exec_timeout": 9000.0,
        "upload_chunk_mib": 32,
        "batch_size": 1,
        "seq_len": 1024,
        "d_model": 128,
        "n_heads": 4,
        "n_layers": 4,
        "d_ff": 512,
        "lr": 3e-4,
        "seed": 44,
        "max_steps": 131072,
        "max_rows": 131072,
        "val_rows": 2048,
        "eval_every": 8192,
        "eval_batches": 2048,
        "log_every": 512,
        "save_every": 8192,
        "allow_truncate": False,
        "validate_pack": True,
        "self_test": True,
        "rawlm_skip_test": True,
        "measure_vram": True,
        "vram_cap_mb": 14000.0,
        "unique_checkpoints": True,
    },
    "best122880-fixed8192": {
        **CONTINUATION_RUN_ARGS,
        "lr_final": -1.0,
    },
    "best122880-decay8192": {
        **CONTINUATION_RUN_ARGS,
        "lr_final": 0.00003,
    },
    DECAY_SCALE_PROFILE: {
        **CONTINUATION_RUN_ARGS,
        "time_budget": 3600.0,
        "exec_timeout": 5400.0,
        "max_steps": 16384,
        "max_rows": 147456,
        "start_row": DECAY_SCALE_INIT_GLOBAL_STEP,
        "init_global_step": DECAY_SCALE_INIT_GLOBAL_STEP,
        "init_from": DECAY_SCALE_INIT_FROM,
        "lr_final": 0.00003,
    },
    CONSTANT_SCALE_PROFILE: {
        **CONTINUATION_RUN_ARGS,
        "time_budget": 3600.0,
        "exec_timeout": 5400.0,
        "max_steps": 16384,
        "max_rows": 147456,
        "start_row": DECAY_SCALE_INIT_GLOBAL_STEP,
        "init_global_step": DECAY_SCALE_INIT_GLOBAL_STEP,
        "init_from": DECAY_SCALE_INIT_FROM,
        "lr": 0.00003,
        "lr_final": -1.0,
    },
    B_BEST_PROFILE: {
        **CONTINUATION_RUN_ARGS,
        "time_budget": 3600.0,
        "exec_timeout": 5400.0,
        "max_steps": 12288,
        "max_rows": 153600,
        "start_row": B_BEST_INIT_GLOBAL_STEP,
        "init_global_step": B_BEST_INIT_GLOBAL_STEP,
        "init_from": B_BEST_INIT_FROM,
        "lr": 0.00003,
        "lr_final": -1.0,
        "early_stop_patience": 2,
        "init_best_val_nll": B_BEST_INIT_VAL_NLL,
    },
    SCALE_D256_L4_PROFILE: {
        "gpu": "T4",
        "time_budget": 7200.0,
        "exec_timeout": 9000.0,
        "upload_chunk_mib": 32,
        "batch_size": 1,
        "seq_len": 1024,
        "d_model": 256,
        "n_heads": 8,
        "n_layers": 4,
        "d_ff": 1024,
        "lr": 3e-4,
        "lr_final": -1.0,
        "seed": 44,
        "max_steps": 16384,
        "max_rows": 16384,
        "val_rows": 2048,
        "eval_every": 2048,
        "eval_batches": 2048,
        "log_every": 512,
        "save_every": 2048,
        "unique_checkpoints": True,
        "early_stop_patience": 2,
        "allow_truncate": False,
        "validate_pack": True,
        "self_test": True,
        "rawlm_skip_test": True,
        "measure_vram": True,
        "vram_cap_mb": 14000.0,
    },
}
# Double the verified D256 schedule from scratch; all other gates stay pinned.
RUN_PROFILES[SCALE_D256_L4_LONG_PROFILE] = {
    **RUN_PROFILES[SCALE_D256_L4_PROFILE],
    "max_steps": 32768,
    "max_rows": 32768,
}
# Parameter-matched depth arm from the completed pod-arch D256 A/B: L8/F341,
# L4/F1024, and L2/F2390 each have 12,580,096 parameters. Keep only best+final.
RUN_PROFILES[SCALE_D256_DEEP_PROFILE] = {
    **RUN_PROFILES[SCALE_D256_L4_LONG_PROFILE],
    "n_layers": 8,
    "d_ff": 341,
    "save_every": 0,
}
# Bounded deeper/wider from-scratch arm with full-schedule cosine decay.
RUN_PROFILES[SCALE_D320_DEEP_WIDE_PROFILE] = {
    **RUN_PROFILES[SCALE_D256_DEEP_PROFILE],
    "time_budget": 30000.0,
    "exec_timeout": 32400.0,
    "d_model": 320,
    "n_heads": 10,
    "n_layers": 10,
    "d_ff": 341,
    "lr_final": 0.00003,
    "max_steps": 49152,
    "max_rows": 49152,
    "save_every": 0,
}
# Authorized four-times-FF from-scratch cosine arm. Every schedule/data field
# matches the equal-step F341 reference except d_ff and derived parameter count.
RUN_PROFILES[SCALE_D320_F1280_PROFILE] = {
    **RUN_PROFILES[SCALE_D320_DEEP_WIDE_PROFILE],
    "d_ff": 1280,
}
# CPU-only prereg proposal: parameter-identical deeper arm D320/H10/L13/F886
# from scratch. Every schedule/data field matches the F1280 reference job
# 7cd74197 except n_layers (13 vs 10) and d_ff (886 vs 1280); total parameter
# count is identical at 26,870,080. Descriptive shared-step comparison only.
# NO execution without a separate exact lead GO.
RUN_PROFILES[SCALE_D320_L13_F886_PROFILE] = {
    **RUN_PROFILES[SCALE_D320_F1280_PROFILE],
    "n_layers": 13,
    "d_ff": 886,
}
# CPU-only prereg proposal: Stage-1 scaled-parameter arm D448/H14/L10/F1792
# from scratch (+74.1% params over the 26,870,080 F1280 incumbent). Every
# schedule/data field matches the F1280 reference except d_model (448 vs 320),
# n_heads (14 vs 10), and d_ff (1792 vs 1280). Cosine 3e-4 -> 3e-5, seed 44,
# B1/T1024/FP32, eval-every 2048 with 2048 eval batches, val-rows 2048,
# log-every 512, early-stop patience 2, pool 30000 s / exec 32400 s /
# VRAM cap 14000 MiB. NO execution without probe PASS and a separate exact
# lead conditional GO.
RUN_PROFILES[SCALE_D448_F1792_PROFILE] = {
    **RUN_PROFILES[SCALE_D320_F1280_PROFILE],
    "d_model": 448,
    "n_heads": 14,
    "d_ff": 1792,
}
# Pre-pinned max-steps 40960 fallback variant: the ONLY allowed fallback if
# the measured probe shows the full 49152 schedule cannot fit the caps.
# Identical to the 49152 profile except max_steps/max_rows (40960 vs 49152).
RUN_PROFILES[SCALE_D448_F1792_COS40960_PROFILE] = {
    **RUN_PROFILES[SCALE_D448_F1792_PROFILE],
    "max_steps": 40960,
    "max_rows": 40960,
}
# Stage-1 XL ladder (exact conditional lead GO private/lead-stage1-xl-go-v1):
# pre-pinned max-steps 40960 cosine variants of the D448 cos40960 schedule with
# ONLY d_model/n_heads/d_ff changed (d_head stays 32). Every other schedule,
# data, cap, and early-stop field is identical to the D448 cos40960 reference.
# Execution requires probe PASS on the exact shape plus the lead conditional GO.
RUN_PROFILES[SCALE_D512_F2048_COS40960_PROFILE] = {
    **RUN_PROFILES[SCALE_D448_F1792_COS40960_PROFILE],
    "d_model": 512,
    "n_heads": 16,
    "d_ff": 2048,
}
RUN_PROFILES[SCALE_D576_F2304_COS40960_PROFILE] = {
    **RUN_PROFILES[SCALE_D448_F1792_COS40960_PROFILE],
    "d_model": 576,
    "n_heads": 18,
    "d_ff": 2304,
}
RUN_PROFILES[SCALE_D640_F2560_COS40960_PROFILE] = {
    **RUN_PROFILES[SCALE_D448_F1792_COS40960_PROFILE],
    "d_model": 640,
    "n_heads": 20,
    "d_ff": 2560,
}
# Constant-LR continuation from only the verified D320 best36864 checkpoint.
# Local optimizer/checkpoint steps restart at zero; global step and row start at
# 36864 and end at 45056. Final40960 and all other init sources are forbidden.
RUN_PROFILES[D320_BEST36864_LR1E5_PROFILE] = {
    **RUN_PROFILES[SCALE_D320_DEEP_WIDE_PROFILE],
    "time_budget": 3600.0,
    "exec_timeout": 5400.0,
    "lr": 0.00001,
    "lr_final": -1.0,
    "max_steps": 8192,
    "max_rows": D320_BEST36864_LR1E5_INIT_GLOBAL_STEP + 8192,
    "start_row": D320_BEST36864_LR1E5_INIT_GLOBAL_STEP,
    "init_global_step": D320_BEST36864_LR1E5_INIT_GLOBAL_STEP,
    "init_from": D320_BEST36864_LR1E5_INIT_FROM,
    "init_best_val_nll": D320_BEST36864_LR1E5_INIT_VAL_NLL,
    "save_every": 0,
}
# CPU-only pre-reg proposal: constant-LR continuation from only the verified
# F1280 best36864 checkpoint. Global step/row end at 45056; final40960 and all
# other init sources are forbidden. NO execution without a separate exact GO.
RUN_PROFILES[D320_F1280_BEST36864_LR1E5_PROFILE] = {
    **RUN_PROFILES[SCALE_D320_F1280_PROFILE],
    "time_budget": 3600.0,
    "exec_timeout": 5400.0,
    "lr": 0.00001,
    "lr_final": -1.0,
    "max_steps": 8192,
    "max_rows": D320_F1280_BEST36864_LR1E5_INIT_GLOBAL_STEP + 8192,
    "start_row": D320_F1280_BEST36864_LR1E5_INIT_GLOBAL_STEP,
    "init_global_step": D320_F1280_BEST36864_LR1E5_INIT_GLOBAL_STEP,
    "init_from": D320_F1280_BEST36864_LR1E5_INIT_FROM,
    "init_best_val_nll": D320_F1280_BEST36864_LR1E5_INIT_VAL_NLL,
    "save_every": 0,
}
# Descriptive fresh-optimizer replay branch only: fixed rows [38912,47104),
# with [38912,43008) repeated and [43008,47104) new relative to job 1543163b.
# Adam moments are newly zeroed, not restored. No fresh-data, LR-causal,
# robust-improvement, promotion, or Stage-2 claim; execution needs a new GO.
RUN_PROFILES[D320_F1280_BEST38912_LR1E6_PROFILE] = {
    **RUN_PROFILES[D320_F1280_BEST36864_LR1E5_PROFILE],
    "lr": 0.000001,
    "max_rows": D320_F1280_BEST38912_LR1E6_INIT_GLOBAL_STEP + 8192,
    "start_row": D320_F1280_BEST38912_LR1E6_INIT_GLOBAL_STEP,
    "init_global_step": D320_F1280_BEST38912_LR1E6_INIT_GLOBAL_STEP,
    "init_from": D320_F1280_BEST38912_LR1E6_INIT_FROM,
    "init_best_val_nll": D320_F1280_BEST38912_LR1E6_INIT_VAL_NLL,
    "save_every": 0,
}
# Matched fresh-optimizer LR 1e-5 control for job 56b7cc92. Every pinned field
# except lr is identical to the completed LR 1e-6 branch.
RUN_PROFILES[D320_F1280_BEST38912_LR1E5_CONTROL_PROFILE] = {
    **RUN_PROFILES[D320_F1280_BEST38912_LR1E6_PROFILE],
    "lr": 0.00001,
}
# Constant-LR continuation from only the verified D320 best38912 checkpoint.
# Local optimizer/checkpoint steps restart at zero; global step and row start at
# 38912 and end at 47104. Final43008 and all other init sources are forbidden.
RUN_PROFILES[D320_BEST38912_LR1E6_PROFILE] = {
    **RUN_PROFILES[D320_BEST36864_LR1E5_PROFILE],
    "lr": 0.000001,
    "max_rows": D320_BEST38912_LR1E6_INIT_GLOBAL_STEP + 8192,
    "start_row": D320_BEST38912_LR1E6_INIT_GLOBAL_STEP,
    "init_global_step": D320_BEST38912_LR1E6_INIT_GLOBAL_STEP,
    "init_from": D320_BEST38912_LR1E6_INIT_FROM,
    "init_best_val_nll": D320_BEST38912_LR1E6_INIT_VAL_NLL,
    "save_every": 0,
}
# Low-LR continuation from the verified D256 best checkpoint with fresh AdamW state.
RUN_PROFILES[D256_LOWLR_PROFILE] = {
    **RUN_PROFILES[SCALE_D256_L4_LONG_PROFILE],
    "time_budget": 3600.0,
    "exec_timeout": 5400.0,
    "lr": 3e-5,
    "max_steps": 8192,
    "max_rows": 28672,
    "start_row": D256_LOWLR_INIT_GLOBAL_STEP,
    "init_global_step": D256_LOWLR_INIT_GLOBAL_STEP,
    "init_from": D256_LOWLR_INIT_FROM,
    "init_best_val_nll": D256_LOWLR_INIT_VAL_NLL,
}
# Local optimizer/checkpoint steps restart at zero. The external cursor stays
# global: global_step = 28672 + local_step and row = 28672 + local_step.
RUN_PROFILES[D256_BEST28672_LOWLR_PROFILE] = {
    **RUN_PROFILES[D256_LOWLR_PROFILE],
    "max_rows": (D256_BEST28672_LOWLR_INIT_GLOBAL_STEP
                 + RUN_PROFILES[D256_LOWLR_PROFILE]["max_steps"]),
    "start_row": D256_BEST28672_LOWLR_INIT_GLOBAL_STEP,
    "init_global_step": D256_BEST28672_LOWLR_INIT_GLOBAL_STEP,
    "init_from": D256_BEST28672_LOWLR_INIT_FROM,
    "init_best_val_nll": D256_BEST28672_LOWLR_INIT_VAL_NLL,
}
# Local optimizer/checkpoint steps restart at zero. The external cursor stays
# global: global_step = 36864 + local_step and row = 36864 + local_step.
RUN_PROFILES[D256_BEST36864_LOWLR_PROFILE] = {
    **RUN_PROFILES[D256_BEST28672_LOWLR_PROFILE],
    "max_rows": (D256_BEST36864_LOWLR_INIT_GLOBAL_STEP
                 + RUN_PROFILES[D256_BEST28672_LOWLR_PROFILE]["max_steps"]),
    "start_row": D256_BEST36864_LOWLR_INIT_GLOBAL_STEP,
    "init_global_step": D256_BEST36864_LOWLR_INIT_GLOBAL_STEP,
    "init_from": D256_BEST36864_LOWLR_INIT_FROM,
    "init_best_val_nll": D256_BEST36864_LOWLR_INIT_VAL_NLL,
}
RUN_PROFILES[D256_BEST36864_LR1E5_PROFILE] = {
    **RUN_PROFILES[D256_BEST36864_LOWLR_PROFILE],
    "lr": 0.00001,
    "save_every": 0,
}
# Local optimizer/checkpoint steps restart at zero. The source run was from
# scratch, so its best header/local step and external global cursor are both
# 24576. Only the verified best checkpoint is eligible for this continuation.
RUN_PROFILES[D256_L8_BEST24576_LR3E5_PROFILE] = {
    **RUN_PROFILES[SCALE_D256_DEEP_PROFILE],
    "time_budget": 3600.0,
    "exec_timeout": 5400.0,
    "lr": 3e-5,
    "max_steps": 8192,
    "max_rows": D256_L8_BEST24576_LR3E5_INIT_GLOBAL_STEP + 8192,
    "start_row": D256_L8_BEST24576_LR3E5_INIT_GLOBAL_STEP,
    "init_global_step": D256_L8_BEST24576_LR3E5_INIT_GLOBAL_STEP,
    "init_from": D256_L8_BEST24576_LR3E5_INIT_FROM,
    "init_best_val_nll": D256_L8_BEST24576_LR3E5_INIT_VAL_NLL,
}
# The producing header/local step is 8192, while the external global cursor is
# 32768. New local optimizer/checkpoint steps restart at zero; global step is
# 32768 + local step and row is 32768 + local step * batch size. The exact best
# path is required because the prior final checkpoint is byte-identical.
RUN_PROFILES[D256_L8_BEST32768_LR3E5_PROFILE] = {
    **RUN_PROFILES[SCALE_D256_DEEP_PROFILE],
    "time_budget": 3600.0,
    "exec_timeout": 5400.0,
    "lr": 3e-5,
    "max_steps": 8192,
    "max_rows": D256_L8_BEST32768_LR3E5_INIT_GLOBAL_STEP + 8192,
    "start_row": D256_L8_BEST32768_LR3E5_INIT_GLOBAL_STEP,
    "init_global_step": D256_L8_BEST32768_LR3E5_INIT_GLOBAL_STEP,
    "init_from": D256_L8_BEST32768_LR3E5_INIT_FROM,
    "init_best_val_nll": D256_L8_BEST32768_LR3E5_INIT_VAL_NLL,
    "save_every": 0,
    "early_stop_patience": 2,
    "unique_checkpoints": True,
}
# Local optimizer/checkpoint steps restart at zero. External global step is
# 36864 + local step and row is 36864 + local step * batch size. Only the
# accepted best path is eligible; the distinct final checkpoint is forbidden.
RUN_PROFILES[D256_L8_BEST36864_LR1E5_PROFILE] = {
    **RUN_PROFILES[SCALE_D256_DEEP_PROFILE],
    "time_budget": 3600.0,
    "exec_timeout": 5400.0,
    "lr": 1e-5,
    "max_steps": 8192,
    "max_rows": D256_L8_BEST36864_LR1E5_INIT_GLOBAL_STEP + 8192,
    "start_row": D256_L8_BEST36864_LR1E5_INIT_GLOBAL_STEP,
    "init_global_step": D256_L8_BEST36864_LR1E5_INIT_GLOBAL_STEP,
    "init_from": D256_L8_BEST36864_LR1E5_INIT_FROM,
    "init_best_val_nll": D256_L8_BEST36864_LR1E5_INIT_VAL_NLL,
    "save_every": 0,
    "early_stop_patience": 2,
    "unique_checkpoints": True,
}
REFERENCE_LOGS = {
    "32bf9032": (16384, "0e4fc2a2e82eb3fc9ea1946fb59f52c578b536bdd6cdf401efa628a836f869f0"),
    "173c86bf": (32768, "140d5e84cffecd0a81e92547652f05e87ad1c0ea66e90e123e4077ea0af52e2a"),
    "37f46601": (16384, "db08d74817dff50fb9a8c417ed77faccca238eb1faca45a4e54de49c5043ff11"),
}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rawlm", action="store_true", help="delegate marker")
    parser.add_argument("--gpu", default="T4")
    parser.add_argument("--session", default="m5-rawlm")
    parser.add_argument("--auth", default="adc")
    parser.add_argument("--exec-timeout", type=float, default=3600.0)
    parser.add_argument("--upload-chunk-mib", type=int, default=0)
    parser.add_argument("--time-budget", type=float, default=None)
    parser.add_argument("--rawlm-pack", default=None)
    parser.add_argument("--rawlm-vocab", default=None)
    parser.add_argument("--rawlm-skip-test", action="store_true")
    parser.add_argument("--run-profile", default=None)
    parser.add_argument("--run-tag", default=None)
    parser.add_argument("--init-from", default=None)
    parser.add_argument("--output", default="checkpoint.bin")
    parser.add_argument("--checkpoint-out", default=None)
    parser.add_argument("--keep-session", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-final", type=float, default=-1.0)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--start-row", type=int, default=0)
    parser.add_argument("--init-global-step", type=int, default=0)
    parser.add_argument("--val-rows", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--eval-batches", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--unique-checkpoints", action="store_true")
    parser.add_argument("--early-stop-patience", type=int, default=0)
    parser.add_argument("--init-best-val-nll", type=float, default=-1.0)
    parser.add_argument("--allow-truncate", action="store_true")
    parser.add_argument("--validate-pack", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--self-test-only", action="store_true")
    parser.add_argument("--shape-probe-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--expect-header-step", type=int, default=0)
    parser.add_argument("--measure-vram", action="store_true")
    parser.add_argument("--vram-cap-mb", type=float, default=14000.0)
    return parser


def _mode(path):
    return stat.S_IMODE(os.lstat(path).st_mode)


def check_dataset_permissions(path, is_dir):
    """Enforce the dataset invariant without writing to the dataset."""
    absolute = os.path.abspath(path)
    if absolute != DATASET_ROOT and not absolute.startswith(DATASET_ROOT + os.sep):
        return
    if os.path.islink(absolute):
        raise ValueError(f"dataset path must not be a symlink: {absolute}")
    expected = 0o700 if is_dir else 0o600
    if _mode(absolute) != expected:
        raise ValueError(f"dataset mode mismatch: {absolute} has {oct(_mode(absolute))}, want {oct(expected)}")
    parent = os.path.dirname(absolute) if not is_dir else absolute
    while parent == DATASET_ROOT or parent.startswith(DATASET_ROOT + os.sep):
        if os.path.islink(parent) or _mode(parent) != 0o700:
            raise ValueError(f"dataset directory mode mismatch: {parent}")
        if parent == DATASET_ROOT:
            break
        parent = os.path.dirname(parent)


def is_continuation_profile(args):
    return getattr(args, "run_profile", None) in CONTINUATION_PROFILES


def is_eval_only_profile(args):
    return getattr(args, "run_profile", None) in EVAL_ONLY_PROFILES


def eval_only_init_spec(args):
    """Pinned checkpoint identity for eval-only profiles."""
    profile = getattr(args, "run_profile", None)
    if profile == EVAL_ONLY_L13_BEST_PROFILE:
        return {
            "init_from": EVAL_ONLY_L13_BEST_PATH,
            "sha256": EVAL_ONLY_L13_BEST_SHA256,
            "header_step": EVAL_ONLY_L13_BEST_HEADER_STEP,
            "bytes": EVAL_ONLY_L13_BEST_BYTES,
        }
    if profile == EVAL_ONLY_L13_FINAL_PROFILE:
        return {
            "init_from": EVAL_ONLY_L13_FINAL_PATH,
            "sha256": EVAL_ONLY_L13_FINAL_SHA256,
            "header_step": EVAL_ONLY_L13_FINAL_HEADER_STEP,
            "bytes": EVAL_ONLY_L13_FINAL_BYTES,
        }
    raise ValueError(f"unknown eval-only profile: {profile}")


def is_early_stop(args):
    return getattr(args, "early_stop_patience", 0) > 0


def has_early_stop_options(args):
    return (getattr(args, "early_stop_patience", 0) != 0
            or getattr(args, "init_best_val_nll", -1.0) != -1.0)


def skips_repeat_compare(args):
    """Reference-log deltas only apply to the pinned D128 from-scratch shape."""
    return (is_continuation_profile(args)
            or getattr(args, "run_profile", None) in REPEAT_COMPARE_SKIP_PROFILES)


def expected_checkpoint_num_params(args):
    """Pinned checkpoint header parameter count for the profile architecture."""
    return CHECKPOINT_NUM_PARAMS_BY_PROFILE.get(
        getattr(args, "run_profile", None), CHECKPOINT_NUM_PARAMS)


def expected_checkpoint_bytes(args):
    return CHECKPOINT_HEADER.size + expected_checkpoint_num_params(args) * 4


def continuation_init_spec(args):
    """Return the pinned local checkpoint step and its global row cursor."""
    if getattr(args, "run_profile", None) == D320_BEST38912_LR1E6_PROFILE:
        return {
            "init_from": D320_BEST38912_LR1E6_INIT_FROM,
            "sha256": D320_BEST38912_LR1E6_INIT_SHA256,
            "bytes": D320_BEST38912_LR1E6_INIT_BYTES,
            "local_step": D320_BEST38912_LR1E6_INIT_LOCAL_STEP,
            "global_step": D320_BEST38912_LR1E6_INIT_GLOBAL_STEP,
            "seed": D320_BEST38912_LR1E6_INIT_SEED,
            "num_params": D320_BEST38912_LR1E6_INIT_NUM_PARAMS,
            "best_val_nll": D320_BEST38912_LR1E6_INIT_VAL_NLL,
        }
    if getattr(args, "run_profile", None) in (
            D320_F1280_BEST38912_LR1E6_PROFILE,
            D320_F1280_BEST38912_LR1E5_CONTROL_PROFILE):
        return {
            "init_from": D320_F1280_BEST38912_LR1E6_INIT_FROM,
            "sha256": D320_F1280_BEST38912_LR1E6_INIT_SHA256,
            "bytes": D320_F1280_BEST38912_LR1E6_INIT_BYTES,
            "local_step": D320_F1280_BEST38912_LR1E6_INIT_LOCAL_STEP,
            "global_step": D320_F1280_BEST38912_LR1E6_INIT_GLOBAL_STEP,
            "seed": D320_F1280_BEST38912_LR1E6_INIT_SEED,
            "num_params": D320_F1280_BEST38912_LR1E6_INIT_NUM_PARAMS,
            "best_val_nll": D320_F1280_BEST38912_LR1E6_INIT_VAL_NLL,
        }
    if getattr(args, "run_profile", None) == D320_F1280_BEST36864_LR1E5_PROFILE:
        return {
            "init_from": D320_F1280_BEST36864_LR1E5_INIT_FROM,
            "sha256": D320_F1280_BEST36864_LR1E5_INIT_SHA256,
            "bytes": D320_F1280_BEST36864_LR1E5_INIT_BYTES,
            "local_step": D320_F1280_BEST36864_LR1E5_INIT_LOCAL_STEP,
            "global_step": D320_F1280_BEST36864_LR1E5_INIT_GLOBAL_STEP,
            "seed": D320_F1280_BEST36864_LR1E5_INIT_SEED,
            "num_params": D320_F1280_BEST36864_LR1E5_INIT_NUM_PARAMS,
            "best_val_nll": D320_F1280_BEST36864_LR1E5_INIT_VAL_NLL,
        }
    if getattr(args, "run_profile", None) == D320_BEST36864_LR1E5_PROFILE:
        return {
            "init_from": D320_BEST36864_LR1E5_INIT_FROM,
            "sha256": D320_BEST36864_LR1E5_INIT_SHA256,
            "bytes": D320_BEST36864_LR1E5_INIT_BYTES,
            "local_step": D320_BEST36864_LR1E5_INIT_LOCAL_STEP,
            "global_step": D320_BEST36864_LR1E5_INIT_GLOBAL_STEP,
            "seed": D320_BEST36864_LR1E5_INIT_SEED,
            "num_params": D320_BEST36864_LR1E5_INIT_NUM_PARAMS,
            "best_val_nll": D320_BEST36864_LR1E5_INIT_VAL_NLL,
        }
    if getattr(args, "run_profile", None) == D256_L8_BEST36864_LR1E5_PROFILE:
        return {
            "init_from": D256_L8_BEST36864_LR1E5_INIT_FROM,
            "sha256": D256_L8_BEST36864_LR1E5_INIT_SHA256,
            "bytes": D256_L8_BEST36864_LR1E5_INIT_BYTES,
            "local_step": D256_L8_BEST36864_LR1E5_INIT_LOCAL_STEP,
            "global_step": D256_L8_BEST36864_LR1E5_INIT_GLOBAL_STEP,
            "seed": D256_L8_BEST36864_LR1E5_INIT_SEED,
            "num_params": D256_L8_BEST36864_LR1E5_INIT_NUM_PARAMS,
            "best_val_nll": D256_L8_BEST36864_LR1E5_INIT_VAL_NLL,
        }
    if getattr(args, "run_profile", None) == D256_L8_BEST32768_LR3E5_PROFILE:
        return {
            "init_from": D256_L8_BEST32768_LR3E5_INIT_FROM,
            "sha256": D256_L8_BEST32768_LR3E5_INIT_SHA256,
            "bytes": D256_L8_BEST32768_LR3E5_INIT_BYTES,
            "local_step": D256_L8_BEST32768_LR3E5_INIT_LOCAL_STEP,
            "global_step": D256_L8_BEST32768_LR3E5_INIT_GLOBAL_STEP,
            "seed": D256_L8_BEST32768_LR3E5_INIT_SEED,
            "num_params": D256_L8_BEST32768_LR3E5_INIT_NUM_PARAMS,
            "best_val_nll": D256_L8_BEST32768_LR3E5_INIT_VAL_NLL,
        }
    if getattr(args, "run_profile", None) == D256_L8_BEST24576_LR3E5_PROFILE:
        return {
            "init_from": D256_L8_BEST24576_LR3E5_INIT_FROM,
            "sha256": D256_L8_BEST24576_LR3E5_INIT_SHA256,
            "bytes": D256_L8_BEST24576_LR3E5_INIT_BYTES,
            "local_step": D256_L8_BEST24576_LR3E5_INIT_LOCAL_STEP,
            "global_step": D256_L8_BEST24576_LR3E5_INIT_GLOBAL_STEP,
            "seed": D256_L8_BEST24576_LR3E5_INIT_SEED,
            "num_params": D256_L8_BEST24576_LR3E5_INIT_NUM_PARAMS,
            "best_val_nll": D256_L8_BEST24576_LR3E5_INIT_VAL_NLL,
        }
    if getattr(args, "run_profile", None) == D256_BEST36864_LR1E5_PROFILE:
        return {
            "init_from": D256_BEST36864_LOWLR_INIT_FROM,
            "sha256": D256_BEST36864_LOWLR_INIT_SHA256,
            "bytes": D256_BEST36864_LOWLR_INIT_BYTES,
            "local_step": D256_BEST36864_LOWLR_INIT_LOCAL_STEP,
            "global_step": D256_BEST36864_LOWLR_INIT_GLOBAL_STEP,
            "seed": D256_BEST36864_LOWLR_INIT_SEED,
            "num_params": D256_BEST36864_LOWLR_INIT_NUM_PARAMS,
            "best_val_nll": D256_BEST36864_LOWLR_INIT_VAL_NLL,
        }
    if getattr(args, "run_profile", None) == D256_BEST36864_LOWLR_PROFILE:
        return {
            "init_from": D256_BEST36864_LOWLR_INIT_FROM,
            "sha256": D256_BEST36864_LOWLR_INIT_SHA256,
            "bytes": D256_BEST36864_LOWLR_INIT_BYTES,
            "local_step": D256_BEST36864_LOWLR_INIT_LOCAL_STEP,
            "global_step": D256_BEST36864_LOWLR_INIT_GLOBAL_STEP,
            "seed": D256_BEST36864_LOWLR_INIT_SEED,
            "num_params": D256_BEST36864_LOWLR_INIT_NUM_PARAMS,
            "best_val_nll": D256_BEST36864_LOWLR_INIT_VAL_NLL,
        }
    if getattr(args, "run_profile", None) == D256_BEST28672_LOWLR_PROFILE:
        return {
            "init_from": D256_BEST28672_LOWLR_INIT_FROM,
            "sha256": D256_BEST28672_LOWLR_INIT_SHA256,
            "bytes": D256_BEST28672_LOWLR_INIT_BYTES,
            "local_step": D256_BEST28672_LOWLR_INIT_LOCAL_STEP,
            "global_step": D256_BEST28672_LOWLR_INIT_GLOBAL_STEP,
            "seed": D256_BEST28672_LOWLR_INIT_SEED,
            "num_params": D256_BEST28672_LOWLR_INIT_NUM_PARAMS,
            "best_val_nll": D256_BEST28672_LOWLR_INIT_VAL_NLL,
        }
    if getattr(args, "run_profile", None) == D256_LOWLR_PROFILE:
        return {
            "init_from": D256_LOWLR_INIT_FROM,
            "sha256": D256_LOWLR_INIT_SHA256,
            "bytes": D256_LOWLR_INIT_BYTES,
            "local_step": D256_LOWLR_INIT_LOCAL_STEP,
            "global_step": D256_LOWLR_INIT_GLOBAL_STEP,
            "seed": D256_LOWLR_INIT_SEED,
            "num_params": D256_LOWLR_INIT_NUM_PARAMS,
            "best_val_nll": D256_LOWLR_INIT_VAL_NLL,
        }
    if getattr(args, "run_profile", None) == B_BEST_PROFILE:
        return {
            "init_from": B_BEST_INIT_FROM,
            "sha256": B_BEST_INIT_SHA256,
            "bytes": B_BEST_INIT_BYTES,
            "local_step": B_BEST_INIT_LOCAL_STEP,
            "global_step": B_BEST_INIT_GLOBAL_STEP,
            "seed": B_BEST_INIT_SEED,
            "num_params": B_BEST_INIT_NUM_PARAMS,
            "best_val_nll": B_BEST_INIT_VAL_NLL,
        }
    if getattr(args, "run_profile", None) in CHAINED_INIT_PROFILES:
        return {
            "init_from": DECAY_SCALE_INIT_FROM,
            "sha256": DECAY_SCALE_INIT_SHA256,
            "bytes": DECAY_SCALE_INIT_BYTES,
            "local_step": DECAY_SCALE_INIT_LOCAL_STEP,
            "global_step": DECAY_SCALE_INIT_GLOBAL_STEP,
            "seed": DECAY_SCALE_INIT_SEED,
            "num_params": DECAY_SCALE_INIT_NUM_PARAMS,
        }
    return {
        "init_from": CONTINUATION_INIT_FROM,
        "sha256": CONTINUATION_INIT_SHA256,
        "bytes": CONTINUATION_INIT_BYTES,
        "local_step": CONTINUATION_INIT_STEP,
        "global_step": CONTINUATION_INIT_STEP,
        "seed": CONTINUATION_INIT_SEED,
        "num_params": CONTINUATION_INIT_NUM_PARAMS,
    }


def early_stop_log_details(lines, args):
    init_local = (continuation_init_spec(args)["local_step"]
                  if is_continuation_profile(args) else None)
    return early_log.validate_early_stop_log(lines, args, init_local_step=init_local)


def validate_run_profile(args):
    """Fail locally on any drift from the predeclared Colab profile."""
    if args.run_profile is None or args.run_profile not in RUN_PROFILES:
        return
    if args.run_profile == D320_BEST36864_LR1E5_PROFILE \
            and os.path.basename(args.init_from or "") != "checkpoint-best.bin":
        raise ValueError("D320 best36864 requires checkpoint-best.bin; final40960 is forbidden")
    if args.run_profile == D320_BEST38912_LR1E6_PROFILE \
            and os.path.basename(args.init_from or "") != "checkpoint-best.bin":
        raise ValueError("D320 best38912 requires checkpoint-best.bin; final43008 is forbidden")
    if args.run_profile == D320_F1280_BEST36864_LR1E5_PROFILE \
            and os.path.basename(args.init_from or "") != "checkpoint-best.bin":
        raise ValueError("D320 F1280 best36864 requires checkpoint-best.bin; final40960 is forbidden")
    if args.run_profile in (D320_F1280_BEST38912_LR1E6_PROFILE,
                            D320_F1280_BEST38912_LR1E5_CONTROL_PROFILE) \
            and os.path.basename(args.init_from or "") != "checkpoint-best.bin":
        raise ValueError("D320 F1280 best38912 requires checkpoint-best.bin; final43008 is forbidden")
    for name, expected in RUN_PROFILES[args.run_profile].items():
        actual = getattr(args, name)
        if actual != expected:
            flag = "--" + name.replace("_", "-")
            raise ValueError(f"{args.run_profile} requires {flag} {expected!r}; got {actual!r}")
    if args.run_profile not in EARLY_STOP_PROFILES and has_early_stop_options(args):
        raise ValueError(f"{args.run_profile} does not support early-stopping options")
    if not args.run_tag or not re.fullmatch(r"[A-Za-z0-9._-]+", args.run_tag) \
            or args.run_tag in (".", ".."):
        raise ValueError("a safe --run-tag is required for a pinned profile")
    if is_continuation_profile(args):
        if args.run_profile == B_BEST_PROFILE \
                and os.path.basename(args.init_from or "") != "checkpoint-best.bin":
            raise ValueError("B-best init requires checkpoint-best.bin; final weights are forbidden")
        if args.run_profile == D256_L8_BEST24576_LR3E5_PROFILE \
                and os.path.basename(args.init_from or "") != "checkpoint-best.bin":
            raise ValueError("D256 L8 continuation requires checkpoint-best.bin; final weights are forbidden")
        if args.run_profile == D256_L8_BEST36864_LR1E5_PROFILE \
                and os.path.basename(args.init_from or "") != "checkpoint-best.bin":
            raise ValueError("D256 L8 best36864 requires the exact best path; final weights are forbidden")
        if args.run_profile == D256_L8_BEST32768_LR3E5_PROFILE \
                and os.path.basename(args.init_from or "") != "checkpoint-best.bin":
            raise ValueError("D256 L8 best32768 requires the exact best path; final weights are forbidden")
        if args.init_from != continuation_init_spec(args)["init_from"]:
            raise ValueError(f"{args.run_profile} requires the pinned continuation init checkpoint")
    else:
        if args.init_from:
            raise ValueError(f"{args.run_profile} is from-scratch; --init-from is forbidden")
        if ((getattr(args, "lr_final", -1.0) != -1.0
             and args.run_profile not in COSINE_DECAY_FROM_SCRATCH_PROFILES)
                or getattr(args, "start_row", 0) != 0
                or getattr(args, "init_global_step", 0) != 0):
            raise ValueError(f"{args.run_profile} is from-scratch; continuation options are forbidden")
    if not args.checkpoint_out:
        raise ValueError(f"{args.run_profile} requires --checkpoint-out")
    if os.path.basename(args.checkpoint_out) != "checkpoint.bin":
        raise ValueError(f"{args.run_profile} requires checkpoint-out basename checkpoint.bin")


def expected_checkpoint_steps(args, actual_steps=None):
    """Return remote checkpoint name -> expected header step (best is parsed)."""
    steps = args.max_steps if actual_steps is None else actual_steps
    if isinstance(steps, bool) or not isinstance(steps, int) \
            or steps < 0 or steps > args.max_steps:
        raise RuntimeError(f"invalid actual step count: {steps!r}")
    if actual_steps is not None and not is_early_stop(args) and steps != args.max_steps:
        raise RuntimeError("partial actual-step override requires early stopping")
    expected = {}
    if args.unique_checkpoints:
        if args.save_every > 0:
            for step in range(args.save_every, steps + 1, args.save_every):
                expected[f"checkpoint-step{step:08d}.bin"] = step
        expected["checkpoint-best.bin"] = None
    if args.checkpoint_out:
        expected["checkpoint.bin"] = steps
    return expected


def checkpoint_targets(args, actual_steps=None):
    parent = os.path.dirname(os.path.abspath(args.checkpoint_out))
    return {
        name: (os.path.abspath(args.checkpoint_out) if name == "checkpoint.bin"
               else os.path.join(parent, name))
        for name in expected_checkpoint_steps(args, actual_steps)
    }


def validate_checkpoint_targets(args):
    if args.run_profile is None or args.run_profile not in RUN_PROFILES:
        return
    parent = os.path.dirname(os.path.abspath(args.checkpoint_out))
    if os.path.lexists(parent):
        raise ValueError(f"job-unique checkpoint parent already exists: {parent}")
    for path in checkpoint_targets(args).values():
        if os.path.lexists(path):
            raise ValueError(f"checkpoint target already exists: {path}")


def validate_continuation_init(args):
    """Bind local checkpoint steps to the pinned global row cursor."""
    if not is_continuation_profile(args):
        return None
    spec = continuation_init_spec(args)
    path = args.init_from
    if args.run_profile == D320_BEST36864_LR1E5_PROFILE \
            and os.path.basename(path) != "checkpoint-best.bin":
        raise ValueError("D320 best36864 requires checkpoint-best.bin; final40960 is forbidden")
    if args.run_profile == D320_BEST38912_LR1E6_PROFILE \
            and os.path.basename(path) != "checkpoint-best.bin":
        raise ValueError("D320 best38912 requires checkpoint-best.bin; final43008 is forbidden")
    if args.run_profile == D320_F1280_BEST36864_LR1E5_PROFILE \
            and os.path.basename(path) != "checkpoint-best.bin":
        raise ValueError("D320 F1280 best36864 requires checkpoint-best.bin; final40960 is forbidden")
    if args.run_profile in (D320_F1280_BEST38912_LR1E6_PROFILE,
                            D320_F1280_BEST38912_LR1E5_CONTROL_PROFILE) \
            and os.path.basename(path) != "checkpoint-best.bin":
        raise ValueError("D320 F1280 best38912 requires checkpoint-best.bin; final43008 is forbidden")
    if args.run_profile == B_BEST_PROFILE \
            and os.path.basename(path) != "checkpoint-best.bin":
        raise ValueError("B-best init requires checkpoint-best.bin; final weights are forbidden")
    if args.run_profile == D256_L8_BEST24576_LR3E5_PROFILE \
            and os.path.basename(path) != "checkpoint-best.bin":
        raise ValueError("D256 L8 continuation requires checkpoint-best.bin; final weights are forbidden")
    if args.run_profile == D256_L8_BEST36864_LR1E5_PROFILE \
            and os.path.basename(path) != "checkpoint-best.bin":
        raise ValueError("D256 L8 best36864 requires the exact best path; final weights are forbidden")
    if args.run_profile == D256_L8_BEST32768_LR3E5_PROFILE \
            and os.path.basename(path) != "checkpoint-best.bin":
        raise ValueError("D256 L8 best32768 requires the exact best path; final weights are forbidden")
    if path != spec["init_from"]:
        raise ValueError("continuation init-from must be the exact pinned absolute path")
    try:
        info = os.lstat(path)
    except OSError as error:
        raise ValueError("continuation init checkpoint is missing") from error
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("continuation init checkpoint must be a regular non-symlink file")
    if stat.S_IMODE(info.st_mode) != 0o600:
        raise ValueError("continuation init checkpoint mode must be 0600")
    if info.st_size != spec["bytes"]:
        raise ValueError(f"continuation init checkpoint size mismatch: {info.st_size}")
    with open(path, "rb") as handle:
        header = handle.read(CHECKPOINT_HEADER.size)
    if len(header) != CHECKPOINT_HEADER.size:
        raise ValueError("continuation init checkpoint header is short")
    magic, version, *rest = CHECKPOINT_HEADER.unpack(header)
    fields = tuple(rest[:11])
    seed, step, num_params = rest[11:]
    with open(os.path.join(args.rawlm_pack, "meta.json"), encoding="utf-8") as handle:
        meta = json.load(handle)
    special = meta["special_ids"]
    expected_fields = (
        int(meta["vocab_size"]), args.d_model, args.n_heads, args.n_layers,
        args.d_ff, int(meta["max_seq_len"]), int(special["pad_id"]),
        int(special["unk_id"]), int(special["bos_id"]), int(special["eos_id"]),
        int(special["rejected_decide_id"]),
    )
    if magic != b"M5RAWLM1" or version != 1 or fields != expected_fields:
        raise ValueError("continuation init checkpoint magic/architecture header mismatch")
    if (seed != spec["seed"] or step != spec["local_step"]
            or num_params != spec["num_params"]):
        raise ValueError("continuation init checkpoint seed/step/parameter header mismatch")
    size, sha = file_identity(path)
    if args.run_profile == D320_BEST36864_LR1E5_PROFILE \
            and sha == D320_BEST36864_FINAL40960_SHA256:
        raise ValueError("D320 final40960 checkpoint is forbidden; use only best36864")
    if args.run_profile == D320_BEST38912_LR1E6_PROFILE \
            and sha == D320_BEST38912_FINAL43008_SHA256:
        raise ValueError("D320 final43008 checkpoint is forbidden; use only best38912")
    if args.run_profile == D320_F1280_BEST36864_LR1E5_PROFILE \
            and sha == D320_F1280_BEST36864_FINAL40960_SHA256:
        raise ValueError("D320 F1280 final40960 checkpoint is forbidden; use only best36864")
    if args.run_profile in (D320_F1280_BEST38912_LR1E6_PROFILE,
                            D320_F1280_BEST38912_LR1E5_CONTROL_PROFILE) \
            and sha == D320_F1280_BEST38912_FINAL43008_SHA256:
        raise ValueError("D320 F1280 final43008 checkpoint is forbidden; use only best38912")
    if size != spec["bytes"] or sha != spec["sha256"]:
        raise ValueError("continuation init checkpoint SHA-256/size mismatch")
    if args.run_profile == B_BEST_PROFILE and sha == B_BEST_FORBIDDEN_FINAL_SHA256:
        raise ValueError("B-best init forbids the known final-weight checkpoint")
    init_global_step = args.init_global_step or step
    if (init_global_step != spec["global_step"] or init_global_step < step
            or args.start_row != init_global_step * args.batch_size):
        raise ValueError("continuation cursor must equal init-global-step * batch-size")
    return {"init_local_step": step, "init_global_step": init_global_step,
            "cursor_start": args.start_row}


def validate_inputs(args):
    no_pack = args.self_test_only or args.shape_probe_only
    validate_run_profile(args)
    if getattr(args, "eval_only", False) and not is_eval_only_profile(args):
        raise ValueError("--eval-only requires an eval-only --run-profile")
    if is_eval_only_profile(args):
        # C4 fail-closed pre-session scope guard: eval-only argv must include
        # --rawlm-skip-test so the input set is exactly the pinned 10-file
        # pack/vocab manifest plus init.bin (11 files / 873,518,548 B).
        # The old argv without skip-test produced 15 files / 961,460,338 B
        # (4 out-of-scope test-split files, 87,941,790 B) and must be rejected
        # before any session call.
        if not getattr(args, "rawlm_skip_test", False):
            raise ValueError(
                f"{args.run_profile} requires --rawlm-skip-test for pinned "
                "11-file/873518548B input scope; old argv produced "
                "15 files/961460338B with out-of-scope test split")
        spec = eval_only_init_spec(args)
        if not getattr(args, "eval_only", False):
            raise ValueError(f"{args.run_profile} requires --eval-only")
        if args.init_from != spec["init_from"]:
            raise ValueError(
                f"{args.run_profile} requires exact init-from {spec['init_from']}")
        if getattr(args, "expect_header_step", 0) != spec["header_step"]:
            raise ValueError(
                f"{args.run_profile} requires --expect-header-step {spec['header_step']}")
        info = None
        try:
            info = os.lstat(args.init_from)
        except OSError:
            raise ValueError(
                f"eval-only init checkpoint missing: {args.init_from}")
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("eval-only init checkpoint must be a regular non-symlink file")
        if stat.S_IMODE(info.st_mode) != 0o600:
            raise ValueError("eval-only init checkpoint mode must be 0600")
        if info.st_size != spec["bytes"]:
            raise ValueError(
                f"eval-only init checkpoint size mismatch: {info.st_size} != {spec['bytes']}")
        import hashlib
        h = hashlib.sha256()
        with open(args.init_from, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != spec["sha256"]:
            raise ValueError("eval-only init checkpoint SHA-256 mismatch")
    if args.self_test_only and args.shape_probe_only:
        raise ValueError("--self-test-only and --shape-probe-only are mutually exclusive")
    if not no_pack:
        if not args.rawlm_pack or not args.rawlm_vocab:
            raise ValueError("--rawlm-pack and --rawlm-vocab are required for a real run")
        if args.time_budget is None or args.time_budget <= 0:
            raise ValueError("--time-budget must be positive for a real run")
    if args.gpu.strip().lower() in ("cpu", "none", ""):
        raise ValueError("Raw-LM training requires a GPU")
    if args.batch_size <= 0 or args.seq_len <= 0 or args.max_steps < 0:
        raise ValueError("invalid batch, sequence, or step argument")
    lr = getattr(args, "lr", 3e-4)
    lr_final = getattr(args, "lr_final", -1.0)
    start_row = getattr(args, "start_row", 0)
    init_global_step = getattr(args, "init_global_step", 0)
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("--lr must be finite and positive")
    if (not math.isfinite(lr_final) or (lr_final < 0 and lr_final != -1.0)
            or lr_final > lr):
        raise ValueError("--lr-final must be -1 or finite and between 0 and --lr")
    if lr_final >= 0 and args.max_steps <= 0:
        raise ValueError("--lr-final schedule requires --max-steps > 0")
    if start_row < 0:
        raise ValueError("--start-row must be nonnegative")
    if init_global_step < 0:
        raise ValueError("--init-global-step must be nonnegative")
    if init_global_step > 0 and (not args.init_from or start_row <= 0):
        raise ValueError("--init-global-step requires --init-from and --start-row > 0")
    patience = getattr(args, "early_stop_patience", 0)
    init_best_nll = getattr(args, "init_best_val_nll", -1.0)
    if patience < 0:
        raise ValueError("--early-stop-patience must be nonnegative")
    if init_best_nll != -1.0 and (not math.isfinite(init_best_nll) or init_best_nll <= 0):
        raise ValueError("--init-best-val-nll must be finite and positive")
    early_stop = patience > 0
    if not early_stop and init_best_nll != -1.0:
        raise ValueError("--init-best-val-nll requires --early-stop-patience > 0")
    if early_stop:
        if args.max_steps <= 0 or args.eval_every <= 0 \
                or args.max_steps % args.eval_every != 0:
            raise ValueError("early stopping requires positive max/eval steps and an exact eval divisor")
        if patience > args.max_steps // args.eval_every:
            raise ValueError("early-stop patience exceeds the scheduled eval count")
        if not args.unique_checkpoints:
            raise ValueError("early stopping requires --unique-checkpoints")
        if args.init_from:
            if init_best_nll == -1.0:
                raise ValueError("early-stop continuation requires --init-best-val-nll")
            if init_global_step <= 0:
                raise ValueError("early-stop continuation requires --init-global-step")
        elif init_best_nll != -1.0:
            raise ValueError("from-scratch early stopping does not take --init-best-val-nll")
        uint64_max = (1 << 64) - 1
        if init_global_step + args.max_steps > uint64_max \
                or start_row + args.max_steps * args.batch_size > uint64_max:
            raise ValueError("early-stop global/step cursor overflow")
    if start_row > 0:
        if args.max_steps <= 0:
            raise ValueError("--start-row continuation requires --max-steps > 0")
        if args.max_rows > 0:
            if start_row >= args.max_rows:
                raise ValueError("--start-row must be smaller than --max-rows")
            if args.max_steps > (args.max_rows - start_row) // args.batch_size:
                raise ValueError("--start-row continuation would wrap the row-limited train split")
    if args.eval_batches <= 0:
        raise ValueError("--eval-batches must be positive; zero is rejected to prevent unbounded final eval")
    if no_pack and (args.rawlm_pack or args.rawlm_vocab or args.init_from or args.checkpoint_out):
        raise ValueError("no-pack probe modes take no data or checkpoint paths")
    if no_pack and args.unique_checkpoints:
        raise ValueError("no-pack probe modes do not take --unique-checkpoints")
    if no_pack and has_early_stop_options(args):
        raise ValueError("no-pack probe modes do not take early-stopping options")
    if no_pack and (getattr(args, "start_row", 0) != 0
                    or getattr(args, "init_global_step", 0) != 0
                    or getattr(args, "lr_final", -1.0) >= 0):
        raise ValueError("no-pack probe modes do not take continuation or LR schedule options")
    if args.upload_chunk_mib < 0 or args.upload_chunk_mib > 48:
        raise ValueError("--upload-chunk-mib must be between 0 and 48")
    if args.upload_chunk_mib and args.run_profile not in RUN_PROFILES \
            and args.run_profile not in EVAL_ONLY_PROFILES:
        raise ValueError("--upload-chunk-mib requires a pinned Colab profile")
    if args.vram_cap_mb <= 0:
        raise ValueError("--vram-cap-mb must be positive")
    if args.output != "checkpoint.bin":
        raise ValueError("the Colab delegate requires --output checkpoint.bin")
    if not no_pack:
        pack = os.path.abspath(args.rawlm_pack)
        vocab = os.path.abspath(args.rawlm_vocab)
        meta_path = os.path.join(pack, "meta.json")
        if os.path.islink(pack) or os.path.islink(vocab) or os.path.islink(meta_path):
            raise ValueError("pack, meta, and vocab paths must not be symlinks")
        if not os.path.isdir(pack) or not os.path.isfile(vocab) or not os.path.isfile(meta_path):
            raise ValueError("pack directory, meta file, or vocab file is missing")
        check_dataset_permissions(pack, True)
        check_dataset_permissions(vocab, False)
        check_dataset_permissions(meta_path, False)
        with open(meta_path, encoding="utf-8") as handle:
            meta = json.load(handle)
        with open(vocab, encoding="utf-8") as handle:
            vocab_object = json.load(handle)
        if meta.get("schema") != "pod-oov-stage1-rawlm-pack-v1":
            raise ValueError("unexpected Raw-LM pack schema")
        if meta.get("model_interface") != "MODEL_INTERFACE_RAWLM_V1":
            raise ValueError("unexpected Raw-LM model interface")
        if meta.get("data_class") != "pmc-derived":
            raise ValueError("real training requires the accepted pmc-derived pack")
        if len(vocab_object) != int(meta["vocab_size"]):
            raise ValueError("vocab size does not match pack metadata")
        special = meta["special_ids"]
        for token, key in (("[PAD]", "pad_id"), ("[UNK]", "unk_id"),
                           ("[CLS]", "bos_id"), ("[SEP]", "eos_id"),
                           ("[DECIDE]", "rejected_decide_id")):
            if vocab_object.get(token) != int(special[key]):
                raise ValueError(f"vocab special-token mismatch for {token}")
        splits = SPLITS[:-1] if args.rawlm_skip_test else SPLITS
        for split in splits:
            for suffix in PACK_SUFFIXES:
                filename = f"{split}_{suffix}.bin"
                path = os.path.join(pack, filename)
                if not os.path.isfile(path) or os.path.islink(path):
                    raise ValueError(f"missing or symlinked pack file: {path}")
                check_dataset_permissions(path, False)
                expected_bytes = int(meta["splits"][split]["files"][suffix]["bytes"])
                if os.path.getsize(path) != expected_bytes:
                    raise ValueError(f"pack file size mismatch: {path}")
        if args.init_from and not os.path.isfile(args.init_from):
            raise ValueError("init checkpoint is missing")
        validate_continuation_init(args)
    validate_checkpoint_targets(args)


def make_tarball(dest, args, entries=None):
    if is_continuation_profile(args) and not (args.self_test_only or args.shape_probe_only):
        validate_continuation_init(args)
    count = 0
    with tarfile.open(dest, "w:gz") as tar:
        for rel in SOURCE_FILES:
            full = os.path.join(base.REPO_ROOT, rel)
            if not os.path.isfile(full):
                raise ValueError(f"missing Raw-LM source: {full}")
            tar.add(full, arcname=rel, recursive=False)
            count += 1
        if not (args.self_test_only or args.shape_probe_only):
            pack = os.path.abspath(args.rawlm_pack)
            tar.add(os.path.join(pack, "meta.json"), arcname="rawlm_pack/meta.json",
                    recursive=False)
            count += 1
            splits = SPLITS[:-1] if args.rawlm_skip_test else SPLITS
            for split in splits:
                for suffix in PACK_SUFFIXES:
                    filename = f"{split}_{suffix}.bin"
                    tar.add(os.path.join(pack, filename),
                            arcname=f"rawlm_pack/{filename}", recursive=False)
                    count += 1
            tar.add(os.path.abspath(args.rawlm_vocab), arcname="rawlm_vocab.json",
                    recursive=False)
            count += 1
            if args.run_profile in RUN_PROFILES or is_eval_only_profile(args):
                if entries is None:
                    import rawlm_modal_volume as volume
                    entries, _pack_remote, _vocab_remote = volume.build_input_manifest(args)
                init_spec = (continuation_init_spec(args) if is_continuation_profile(args)
                             else eval_only_init_spec(args) if is_eval_only_profile(args)
                             else None)
                manifest = {}
                for entry in entries:
                    local = os.path.abspath(entry["local"])
                    is_init = ((is_continuation_profile(args) or is_eval_only_profile(args))
                               and local == os.path.abspath(args.init_from))
                    relative = ("rawlm_vocab.json" if local == os.path.abspath(args.rawlm_vocab)
                                else CONTINUATION_REMOTE_INIT if is_init
                                else f"rawlm_pack/{os.path.basename(local)}")
                    if is_init and init_spec is not None and (
                            entry["bytes"] != init_spec["bytes"]
                            or entry["sha256"] != init_spec["sha256"]):
                        raise ValueError("pinned init.bin manifest identity mismatch")
                    if relative in manifest:
                        raise ValueError(f"duplicate remote input path: {relative}")
                    manifest[relative] = {"bytes": entry["bytes"], "sha256": entry["sha256"]}
                if (is_continuation_profile(args) or is_eval_only_profile(args)) \
                        and CONTINUATION_REMOTE_INIT not in manifest:
                    raise ValueError("pinned profile manifest is missing init.bin")
                payload = json.dumps(manifest, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")
                info = tarfile.TarInfo("rawlm_input_manifest.json")
                info.size = len(payload)
                info.mode = 0o600
                info.mtime = 0
                tar.addfile(info, io.BytesIO(payload))
                count += 1
            if args.init_from:
                tar.add(os.path.abspath(args.init_from), arcname="init.bin", recursive=False)
                count += 1
    return count


def build_run_command(args, data_path="rawlm_pack", vocab_path="rawlm_vocab.json"):
    arch = {"T4": "75", "L4": "89", "A100": "80", "H100": "90"}.get(args.gpu.upper())
    arch_arg = f" -DCMAKE_CUDA_ARCHITECTURES={arch}" if arch else ""
    command = (
        f"cmake -S rawlm -B build-rawlm -DCMAKE_BUILD_TYPE=Release{arch_arg} && "
        "cmake --build build-rawlm -j$(nproc) && "
        f"./build-rawlm/rawlm_train --data {shlex.quote(data_path)} "
        f"--vocab {shlex.quote(vocab_path)} --output checkpoint.bin "
        f"--time-budget {args.time_budget} --batch-size {args.batch_size} "
        f"--seq-len {args.seq_len} --d-model {args.d_model} "
        f"--n-heads {args.n_heads} --n-layers {args.n_layers} "
        f"--d-ff {args.d_ff} --lr {args.lr} --seed {args.seed} "
        f"--max-steps {args.max_steps} --max-rows {args.max_rows} "
        f"--val-rows {args.val_rows} --eval-every {args.eval_every} "
        f"--eval-batches {args.eval_batches} --log-every {args.log_every} "
        f"--save-every {args.save_every}"
    )
    if args.self_test_only:
        command = (
            f"cmake -S rawlm -B build-rawlm -DCMAKE_BUILD_TYPE=Release{arch_arg} && "
            "cmake --build build-rawlm -j$(nproc) && "
            "./build-rawlm/rawlm_train --self-test-only"
        )
    elif getattr(args, "eval_only", False):
        # Deterministic checkpoint-validation eval-only path. ZERO optimizer
        # steps, ZERO weight updates, no checkpoint writing. The init checkpoint
        # is opened read-only and never modified.
        expect_step = getattr(args, "expect_header_step", 0)
        command = (
            f"cmake -S rawlm -B build-rawlm -DCMAKE_BUILD_TYPE=Release{arch_arg} && "
            "cmake --build build-rawlm -j$(nproc) && "
            f"./build-rawlm/rawlm_train --data {shlex.quote(data_path)} "
            f"--vocab {shlex.quote(vocab_path)} "
            f"--time-budget {args.time_budget} --batch-size {args.batch_size} "
            f"--seq-len {args.seq_len} --d-model {args.d_model} "
            f"--n-heads {args.n_heads} --n-layers {args.n_layers} "
            f"--d-ff {args.d_ff} --seed {args.seed} "
            f"--val-rows {args.val_rows} "
            f"--eval-batches {args.eval_batches} "
            f"--eval-only --init-from init.bin "
            f"--expect-header-step {expect_step}"
        )
        if args.validate_pack:
            command += " --validate-pack"
        if args.measure_vram:
            command += f" --measure-vram --vram-cap-mb {args.vram_cap_mb}"
        command = ("python3 rawlm_verify_inputs.py "
                   "--manifest rawlm_input_manifest.json --require-gpu "
                   f"{shlex.quote(args.gpu)} && " + command)
    elif args.shape_probe_only:
        command = (
            f"cmake -S rawlm -B build-rawlm -DCMAKE_BUILD_TYPE=Release{arch_arg} && "
            "cmake --build build-rawlm -j$(nproc) && "
            "./build-rawlm/rawlm_train --shape-probe-only "
            f"--batch-size {args.batch_size} --seq-len {args.seq_len} "
            f"--d-model {args.d_model} --n-heads {args.n_heads} "
            f"--n-layers {args.n_layers} --d-ff {args.d_ff} "
            f"--lr {args.lr} --seed {args.seed} --vram-cap-mb {args.vram_cap_mb}"
        )
        if args.self_test:
            command += " --self-test"
    else:
        if is_continuation_profile(args) or getattr(args, "lr_final", -1.0) != -1.0:
            command += f" --lr-final {args.lr_final}"
        if is_continuation_profile(args) or getattr(args, "start_row", 0) != 0:
            command += f" --start-row {args.start_row}"
        if getattr(args, "init_global_step", 0) > 0:
            command += f" --init-global-step {args.init_global_step}"
        if args.init_from:
            command += " --init-from init.bin"
        if args.allow_truncate:
            command += " --allow-truncate"
        if args.validate_pack:
            command += " --validate-pack"
        if args.self_test:
            command += " --self-test"
        if args.measure_vram:
            command += f" --measure-vram --vram-cap-mb {args.vram_cap_mb}"
        if args.unique_checkpoints:
            command += " --unique-checkpoints"
        if is_early_stop(args):
            command += f" --early-stop-patience {args.early_stop_patience}"
        if getattr(args, "init_best_val_nll", -1.0) != -1.0:
            command += f" --init-best-val-nll {args.init_best_val_nll}"
        if args.run_profile in RUN_PROFILES:
            command = command.replace(
                " && ./build-rawlm/rawlm_train",
                " && ctest --test-dir build-rawlm --output-on-failure "
                "&& ./build-rawlm/rawlm_train", 1)
            command = ("python3 rawlm_verify_inputs.py "
                       "--manifest rawlm_input_manifest.json --require-gpu "
                       f"{shlex.quote(args.gpu)} && " + command)
            command += (" && python3 rawlm_checkpoint_manifest.py "
                        "--directory . --require-best")
    return command


def _remote_checkpoint_records(lines):
    pattern = re.compile(
        r"RAWLM_CHECKPOINT_REMOTE name=([A-Za-z0-9._-]+) bytes=(\d+) sha256=([0-9a-f]{64})")
    records = {}
    for line in lines:
        match = pattern.fullmatch(line)
        if not match:
            continue
        name, size, sha = match.groups()
        if name in records:
            raise RuntimeError(f"duplicate remote checkpoint marker: {name}")
        records[name] = (int(size), sha)
    passes = [line for line in lines if line.startswith("RAWLM_CHECKPOINT_MANIFEST_PASS ")]
    if len(passes) != 1:
        raise RuntimeError("remote checkpoint manifest PASS marker is missing or repeated")
    match = re.fullmatch(r"RAWLM_CHECKPOINT_MANIFEST_PASS files=(\d+) bytes=(\d+)", passes[0])
    if not match or int(match[1]) != len(records) or int(match[2]) != sum(v[0] for v in records.values()):
        raise RuntimeError("remote checkpoint manifest totals do not match its records")
    return records


def _best_checkpoint_result(lines, args):
    if is_early_stop(args):
        return early_stop_log_details(lines, args)["best"]["header_step"]
    periodic = []
    for line in lines:
        match = re.fullmatch(r"periodic_checkpoint: (\S+) step: (\d+)", line)
        if match:
            periodic.append((match[1], int(match[2])))
    expected_periodic = [
        (name, step) for name, step in expected_checkpoint_steps(args).items()
        if name.startswith("checkpoint-step")
    ]
    if periodic != expected_periodic:
        raise RuntimeError("periodic checkpoint marker schedule mismatch")
    final_markers = []
    updates = []
    for line in lines:
        match = re.fullmatch(r"best_checkpoint_final: (\S+) step: (\d+) val_lm_nll: (\S+)", line)
        if match:
            final_markers.append((match[1], int(match[2]), float(match[3])))
        match = re.fullmatch(r"best_checkpoint: (\S+) step: (\d+) val_lm_nll: (\S+)", line)
        if match:
            updates.append((match[1], int(match[2]), float(match[3])))
    if len(final_markers) != 1 or not updates:
        raise RuntimeError("best checkpoint markers are missing or repeated")
    final = final_markers[0]
    if final[0] != "checkpoint-best.bin" or updates[-1] != final:
        raise RuntimeError("best checkpoint final marker does not match the last improvement")
    if any(path != "checkpoint-best.bin" for path, _step, _nll in updates):
        raise RuntimeError("unexpected best checkpoint path")
    if any(not math.isfinite(nll) for _path, _step, nll in updates + final_markers):
        raise RuntimeError("nonfinite best checkpoint NLL")
    if any(later[2] > earlier[2] for earlier, later in zip(updates, updates[1:])):
        raise RuntimeError("best checkpoint NLL sequence increases")
    candidates = []
    for line in lines:
        match = re.fullmatch(r"eval_step: (\d+) val_lm_nll: (\S+)", line)
        if match:
            candidates.append((int(match[1]), float(match[2])))
    num_steps = int(next(line.split(":", 1)[1] for line in lines if line.startswith("num_steps:")))
    final_nll = float(next(line.split(":", 1)[1] for line in lines if line.startswith("val_lm_nll:")))
    candidates.append((num_steps, final_nll))
    if not any(step == final[1] and nll == final[2] for step, nll in candidates):
        raise RuntimeError("best checkpoint step/NLL is absent from the eval trend")
    if final[2] > min(nll for _step, nll in candidates):
        raise RuntimeError("best checkpoint NLL is not the minimum printed eval NLL")
    return final[1]


def validate_checkpoint_manifest(lines, args):
    records = _remote_checkpoint_records(lines)
    actual_steps = (early_stop_log_details(lines, args)["actual_steps"]
                    if is_early_stop(args) else None)
    expected = expected_checkpoint_steps(args, actual_steps)
    if set(records) != set(expected):
        raise RuntimeError(
            f"checkpoint file set mismatch: expected {sorted(expected)}, got {sorted(records)}")
    for name, (size, _sha) in records.items():
        if size != expected_checkpoint_bytes(args):
            raise RuntimeError(f"unexpected checkpoint size for {name}: {size}")
    best_step = _best_checkpoint_result(lines, args)
    expected["checkpoint-best.bin"] = best_step
    return records, expected


def verify_checkpoint_header(path, args, expected_step):
    with open(path, "rb") as handle:
        header = handle.read(CHECKPOINT_HEADER.size)
    if len(header) != CHECKPOINT_HEADER.size:
        raise RuntimeError(f"short checkpoint header: {path}")
    magic, version, *rest = CHECKPOINT_HEADER.unpack(header)
    fields = rest[:11]
    seed, step, num_params = rest[11:]
    with open(os.path.join(args.rawlm_pack, "meta.json"), encoding="utf-8") as handle:
        meta = json.load(handle)
    special = meta["special_ids"]
    expected_fields = (
        int(meta["vocab_size"]), args.d_model, args.n_heads, args.n_layers,
        args.d_ff, int(meta["max_seq_len"]), int(special["pad_id"]),
        int(special["unk_id"]), int(special["bos_id"]), int(special["eos_id"]),
        int(special["rejected_decide_id"]),
    )
    if magic != b"M5RAWLM1" or version != 1 or tuple(fields) != expected_fields:
        raise RuntimeError(f"checkpoint architecture/header mismatch: {path}")
    if seed != args.seed or step != expected_step \
            or num_params != expected_checkpoint_num_params(args):
        raise RuntimeError(f"checkpoint seed/step/parameter mismatch: {path}")
    if os.path.getsize(path) != expected_checkpoint_bytes(args):
        raise RuntimeError(f"checkpoint payload size mismatch: {path}")


def verify_checkpoint_bounded(path, expect_size, expect_sha256):
    """Streaming checkpoint identity check with bounded host memory.

    Reads the file in 8 MiB blocks via file_identity instead of loading the
    whole payload into RAM like base.verify_checkpoint. Required for the
    D448/H14/L10/F1792 checkpoint pair (187,172,688 bytes each) so harvest
    peak host memory stays bounded regardless of checkpoint size.
    """
    try:
        size, sha = file_identity(path)
    except OSError as e:
        print(f"CHECKPOINT VERIFY FAILED: cannot read {path}: {e}",
              file=sys.stderr)
        return False
    mode = _mode(path)
    print(f"local  size={size} sha256={sha} mode={mode:04o}")
    print(f"remote size={expect_size} sha256={expect_sha256}")
    if mode != 0o600:
        print(f"CHECKPOINT VERIFY FAILED: mode {mode:04o} != 0600",
              file=sys.stderr)
        return False
    if size == expect_size and sha == expect_sha256:
        print("VERIFY OK: checkpoint bytes match the remote report")
        return True
    print("CHECKPOINT VERIFY FAILED: size/sha256 mismatch", file=sys.stderr)
    return False


def download_strict_checkpoints(args, records, expected_steps):
    parent = os.path.dirname(os.path.abspath(args.checkpoint_out))
    os.makedirs(parent, mode=0o700, exist_ok=False)
    targets = checkpoint_targets(args)
    for name in sorted(records):
        local = targets[name]
        temporary = os.path.join(parent, f".{name}.download-{os.getpid()}")
        if os.path.lexists(temporary) or os.path.lexists(local):
            raise RuntimeError(f"checkpoint download target already exists: {local}")
        size, sha = records[name]
        base.download_checkpoint(
            args.auth, args.session, temporary,
            remote_path=base.REMOTE_WORKDIR + "/" + name)
        if not verify_checkpoint_bounded(temporary, size, sha):
            raise RuntimeError(f"checkpoint byte identity failed: {name}")
        os.chmod(temporary, 0o600)
        verify_checkpoint_header(temporary, args, expected_steps[name])
        os.link(temporary, local)
        os.unlink(temporary)
        print(f"CHECKPOINT_DOWNLOAD_PASS name={name} path={local} bytes={size} "
              f"sha256={sha} step={expected_steps[name]} mode=0600", flush=True)
    if _mode(parent) != 0o700 or any(_mode(targets[name]) != 0o600 for name in records):
        raise RuntimeError("checkpoint private mode verification failed")
    print(f"CHECKPOINTS_VERIFY_PASS files={len(records)} "
          f"bytes={sum(size for size, _sha in records.values())}", flush=True)


def report_eval_trend(lines):
    evals = []
    for line in lines:
        match = re.fullmatch(r"eval_step: (\d+) val_lm_nll: (\S+)", line)
        if match:
            evals.append((int(match[1]), float(match[2])))
    for step, nll in evals:
        print(f"EVAL_TREND step={step} val_lm_nll={nll:.17g}", flush=True)
    for (previous_step, previous), (step, current) in zip(evals, evals[1:]):
        if current > previous:
            print(f"EVAL_UPTICK step={step} previous_step={previous_step} "
                  f"previous_nll={previous:.17g} current_nll={current:.17g} "
                  f"delta_nll={current - previous:.17g}", flush=True)


def load_reference_logs():
    """Verify pinned reference identity and completeness before GPU work."""
    import rawlm_modal_volume as volume
    references = {}
    for job, (reference_steps, expected_sha) in REFERENCE_LOGS.items():
        path = f"/home/carlid/dev/m5-flash-decision/pool/logs/{job}.log"
        with open(path, "rb") as handle:
            payload = handle.read()
        if hashlib.sha256(payload).hexdigest() != expected_sha:
            raise RuntimeError(f"reference log SHA-256 mismatch: {job}")
        reference_lines = payload.decode("utf-8").splitlines()
        if volume._colon_marker(reference_lines, "num_steps") != str(reference_steps) \
                or volume._marker(reference_lines, "REMOTE_EXIT_CODE") != "0" \
                or not any(line.startswith("RUN_LOG_VERIFY_PASS ") for line in reference_lines):
            raise RuntimeError(f"reference log is incomplete: {job}")
        references[job] = (reference_steps, volume._training_step_records(reference_lines))
    return references


def report_repeat_deltas(lines, args, references=None):
    """Print exact shared-step deltas; position mismatch is a hard failure."""
    import rawlm_modal_volume as volume
    if is_continuation_profile(args):
        print(f"REPEAT_COMPARE_SKIP profile={args.run_profile} "
              "reason=warm-start-init-and-row-cursor local_steps_restart_at=0", flush=True)
        return {}
    if getattr(args, "run_profile", None) in REPEAT_COMPARE_SKIP_PROFILES:
        print(f"REPEAT_COMPARE_SKIP profile={args.run_profile} "
              "reason=architecture-not-reference-comparable "
              "reference_shape=D128-H4-L4-F512", flush=True)
        return {}
    if references is None:
        references = load_reference_logs()
    current = volume._training_step_records(lines)
    summaries = {}
    for job, (reference_steps, reference) in references.items():
        if job == "173c86bf":
            print("REPEAT_REFERENCE_NOTE job=173c86bf local_legacy_gate=FAIL_PRESERVED "
                  "remote_coverage=PASS deltas=descriptive", flush=True)
        comparison_steps = reference_steps
        if args is not None and getattr(args, "max_steps", None) is not None:
            comparison_steps = min(comparison_steps, args.max_steps)
        shared = sorted(set([1] + list(range(512, comparison_steps + 1, 512))))
        deltas = {}
        for step in shared:
            if step not in current or step not in reference:
                raise RuntimeError(f"REPEAT_COMPARE_ISSUES job={job} missing_step={step}")
            current_nll, current_positions = current[step]
            reference_nll, reference_positions = reference[step]
            if current_positions != reference_positions:
                raise RuntimeError(
                    f"REPEAT_COMPARE_ISSUES job={job} step={step} "
                    f"current_positions={current_positions} reference_positions={reference_positions}")
            delta = current_nll - reference_nll
            deltas[step] = delta
            print(f"REPEAT_DELTA job={job} step={step} predicted_positions={current_positions} "
                  f"current_nll={current_nll:.17g} reference_nll={reference_nll:.17g} "
                  f"delta_nll={delta:.17g}", flush=True)
        max_step = max(deltas, key=lambda step: abs(deltas[step]))
        mean = sum(deltas.values()) / len(deltas)
        summaries[job] = {"shared_steps": len(deltas), "max_abs_dnll": abs(deltas[max_step]),
                          "max_step": max_step, "mean_dnll": mean}
        print(f"REPEAT_DELTA_SUMMARY job={job} shared_steps={len(deltas)} "
              f"max_abs_dnll={abs(deltas[max_step]):.17g} max_step={max_step} "
              f"mean_dnll={mean:.17g}", flush=True)
    return summaries


def validate_chunked_upload_log(lines, upload):
    expected_local = [
        f"RAWLM_UPLOAD_PASS label=chunk-{index:03d} bytes={record['bytes']} "
        f"sha256={record['sha256']} remote={record['remote']}"
        for index, record in enumerate(upload["part_records"])
    ]
    assembler = upload["assembler"]
    expected_local.append(
        f"RAWLM_UPLOAD_PASS label=assembler bytes={assembler['bytes']} "
        f"sha256={assembler['sha256']} remote={assembler['remote']}")
    expected_local.append(
        f"RAWLM_CHUNKED_UPLOAD_PASS chunks={len(upload['parts'])} bytes={upload['size']} "
        f"sha256={upload['sha256']} chunk_bytes={upload['chunk_bytes']}")
    expected_remote = [
        f"REMOTE_TARBALL_ASSEMBLY_PASS chunks={len(upload['parts'])} "
        f"bytes={upload['size']} sha256={upload['sha256']}",
        f"REMOTE_TARBALL_PART_CLEANUP_PASS chunks={len(upload['parts'])}",
        "REMOTE_ASSEMBLER_CLEANUP_PASS",
    ]
    local_markers = upload.get("local_markers")
    if not isinstance(local_markers, list):
        raise RuntimeError("local upload marker record is missing")
    for marker in expected_local:
        if marker not in local_markers:
            raise RuntimeError(f"missing chunk/assembly evidence marker: {marker}")
    for marker in expected_remote:
        if marker not in lines:
            raise RuntimeError(f"missing chunk/assembly evidence marker: {marker}")


def validate_strict_run(result, args, references=None, upload=None):
    import rawlm_modal_volume as volume
    continuation = is_continuation_profile(args)
    if references is None and not skips_repeat_compare(args):
        references = load_reference_logs()
    lines = result.stdout.splitlines()
    lines.append(f"REMOTE_EXIT_CODE={result.returncode}")
    early_details = early_stop_log_details(lines, args) if is_early_stop(args) else None
    actual_steps = early_details["actual_steps"] if early_details is not None else None
    if early_details is None:
        expected_train, expected_val = volume.expected_run_positions(args)
        volume.validate_run_log(lines, args, expected_train, expected_val)
    else:
        expected_train, expected_val = volume.expected_run_positions(args, actual_steps)
        volume.validate_run_log(lines, args, expected_train, expected_val, early_details)
    records, expected_steps = validate_checkpoint_manifest(lines, args)
    # Preserve verified checkpoints before transport, trend, or repeat gates can fail.
    download_strict_checkpoints(args, records, expected_steps)
    if upload is not None:
        validate_chunked_upload_log(result.stdout.splitlines(), upload)
    report_eval_trend(lines)
    # A warm start has a different init and data cursor, so local step numbers
    # are not comparable to the from-scratch reference logs. A different
    # architecture is likewise not comparable, and its early stop truncates
    # the shared step prefix. Keep every other strict gate, but do not emit a
    # misleading repeat-delta comparison.
    if skips_repeat_compare(args):
        if continuation:
            print(f"REPEAT_COMPARE_SKIP profile={args.run_profile} "
                  "reason=warm-start-init-and-row-cursor local_steps_restart_at=0", flush=True)
        else:
            print(f"REPEAT_COMPARE_SKIP profile={args.run_profile} "
                  "reason=architecture-not-reference-comparable "
                  "reference_shape=D128-H4-L4-F512", flush=True)
        summaries = {}
    else:
        # Position mismatches fail only after verified artifacts are preserved.
        summaries = report_repeat_deltas(lines, args, references)
    actual_steps = early_details["actual_steps"] if early_details is not None else args.max_steps
    marker = (f"RAWLM_STRICT_RUN_VERIFY_PASS profile={args.run_profile} run_tag={args.run_tag} "
              f"steps={actual_steps} train_positions={expected_train} "
              f"val_positions={expected_val} checkpoints={len(records)} "
              f"reference_jobs={len(summaries)}")
    if early_details is not None:
        marker += (f" max_steps={args.max_steps} "
                   f"stop_reason={early_details['stop_reason']}")
    print(marker, flush=True)


def validate_eval_only_run(result, args, upload=None):
    """Validate eval-only run output: EVAL_ONLY_RESULT marker with exact
    header step, finite val NLL, full validation coverage, zero optimizer
    steps. No training markers expected. When chunked upload was used,
    also validate the chunk/assembly markers."""
    spec = eval_only_init_spec(args)
    lines = result.stdout.splitlines()
    if upload is not None:
        validate_chunked_upload_log(lines, upload)
    marker = None
    for line in lines:
        if line.startswith("EVAL_ONLY_RESULT"):
            if marker is not None:
                raise ValueError("duplicate EVAL_ONLY_RESULT marker")
            marker = line
    if marker is None:
        raise ValueError("eval-only run missing EVAL_ONLY_RESULT marker")
    if "EVAL_ONLY_PASS" not in lines:
        raise ValueError("eval-only run missing EVAL_ONLY_PASS marker")
    fields = dict(
        token.split("=", 1) for token in marker.split()[1:] if "=" in token)
    header_step = int(fields.get("header_step", -1))
    if header_step != spec["header_step"]:
        raise ValueError(
            f"eval-only header_step {header_step} != expected {spec['header_step']}")
    val_nll = float(fields.get("val_lm_nll", "nan"))
    if not math.isfinite(val_nll) or val_nll <= 0:
        raise ValueError(f"eval-only val_lm_nll invalid: {val_nll}")
    if fields.get("optimizer_steps") != "0":
        raise ValueError("eval-only optimizer_steps must be 0")
    if fields.get("weight_updates") != "0":
        raise ValueError("eval-only weight_updates must be 0")
    predicted = int(fields.get("val_predicted_positions", 0))
    if predicted <= 0:
        raise ValueError("eval-only produced no predicted positions")
    print(f"EVAL_ONLY_VALIDATED profile={args.run_profile} "
          f"header_step={header_step} val_lm_nll={val_nll:.9f} "
          f"predicted_positions={predicted}", flush=True)


def file_identity(path):
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while True:
            block = handle.read(8 * 1024 * 1024)
            if not block:
                break
            size += len(block)
            digest.update(block)
    return size, digest.hexdigest()


def _upload_small_file(args, local_path, remote_path, label):
    size, sha = file_identity(local_path)
    result = base.run_colab(
        args.auth, ["upload", "-s", args.session, local_path, remote_path], timeout=600)
    if result.returncode != 0:
        print(f"RAWLM_UPLOAD_STDOUT label={label}\n{result.stdout}", flush=True)
        print(f"RAWLM_UPLOAD_STDERR label={label}\n{result.stderr}",
              file=sys.stderr, flush=True)
        raise RuntimeError(f"upload failed label={label} rc={result.returncode}; both streams captured")
    if result.stdout:
        print(f"RAWLM_UPLOAD_STDOUT label={label}\n{result.stdout}", flush=True)
    if result.stderr:
        print(f"RAWLM_UPLOAD_STDERR label={label}\n{result.stderr}",
              file=sys.stderr, flush=True)
    marker = (f"RAWLM_UPLOAD_PASS label={label} bytes={size} sha256={sha} "
              f"remote={remote_path}")
    print(marker, flush=True)
    return {"remote": remote_path, "bytes": size, "sha256": sha, "marker": marker}


def upload_tarball_chunked(args, tarball_path):
    chunk_bytes = args.upload_chunk_mib * 1024 * 1024
    if not 0 < chunk_bytes <= 48 * 1024 * 1024:
        raise ValueError("chunk size must be in (0, 48] MiB")
    size, sha = file_identity(tarball_path)
    if size <= 0:
        raise ValueError("refusing to upload an empty tarball")
    parts = []
    part_records = []
    local_markers = []
    with open(tarball_path, "rb") as source:
        index = 0
        while True:
            payload = source.read(chunk_bytes)
            if not payload:
                break
            local = os.path.join(os.path.dirname(tarball_path), f"chunk-{index:03d}.bin")
            with open(local, "xb") as handle:
                handle.write(payload)
            os.chmod(local, 0o600)
            remote = f"{base.REMOTE_TARBALL}.part{index:03d}"
            record = _upload_small_file(args, local, remote, f"chunk-{index:03d}")
            os.remove(local)
            parts.append(remote)
            part_records.append(record)
            local_markers.append(record["marker"])
            index += 1
    assembler_local = os.path.join(base.REPO_ROOT, "rawlm_assemble.py")
    assembler = _upload_small_file(args, assembler_local, ASSEMBLER_REMOTE, "assembler")
    local_markers.append(assembler["marker"])
    summary = (f"RAWLM_CHUNKED_UPLOAD_PASS chunks={len(parts)} bytes={size} "
               f"sha256={sha} chunk_bytes={chunk_bytes}")
    print(summary, flush=True)
    local_markers.append(summary)
    return {"parts": parts, "part_records": part_records, "size": size, "sha256": sha,
            "chunk_bytes": chunk_bytes, "assembler": assembler,
            "local_markers": local_markers}


def render_chunked_runner(runner_src, upload):
    assembler = upload["assembler"]
    assembly = f'''
# Verify the small assembler, concatenate parts, and clean up before extraction.
ASSEMBLER = {assembler["remote"]!r}
with open(ASSEMBLER, "rb") as handle:
    assembler_bytes = handle.read()
if hashlib.sha256(assembler_bytes).hexdigest() != {assembler["sha256"]!r}:
    raise RuntimeError("assembler SHA-256 mismatch")
assembler_argv = [str(arg) for arg in [
    sys.executable, ASSEMBLER, "--output", TARBALL,
    "--sha256", {upload["sha256"]!r}, "--size", {upload["size"]!r},
    "--parts", *{upload["parts"]!r}]]
assembler_result = subprocess.run(
    assembler_argv, capture_output=True, text=True, errors="replace")
print("REMOTE_ASSEMBLER_STDOUT_BEGIN", flush=True)
print(assembler_result.stdout, flush=True)
print("REMOTE_ASSEMBLER_STDOUT_END", flush=True)
if assembler_result.stderr:
    print("REMOTE_ASSEMBLER_STDERR_BEGIN", flush=True)
    print(assembler_result.stderr, flush=True)
    print("REMOTE_ASSEMBLER_STDERR_END", flush=True)
if assembler_result.returncode != 0:
    raise RuntimeError(
        f"assembler failed rc={{assembler_result.returncode}}; both streams captured")
os.remove(ASSEMBLER)
print("REMOTE_ASSEMBLER_CLEANUP_PASS", flush=True)
'''
    marker = "# 1. Extract the repo"
    if marker not in runner_src:
        raise RuntimeError("runner extraction marker is missing")
    return runner_src.replace(marker, assembly + marker, 1)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.run_profile is not None and args.run_profile not in RUN_PROFILES \
            and args.run_profile not in EVAL_ONLY_PROFILES:
        parser.error(f"unsupported Colab Raw-LM profile: {args.run_profile}")
    try:
        validate_inputs(args)
    except ValueError as error:
        parser.error(str(error))

    run_cmd = build_run_command(args)
    tmpdir = tempfile.mkdtemp(prefix="rawlm_colab_")
    tarball_path = os.path.join(tmpdir, "rawlm.tar.gz")
    runner_path = os.path.join(tmpdir, "runner.py")
    entries = None
    references = None
    upload = None
    rc = 1
    try:
        if args.run_profile in RUN_PROFILES and not skips_repeat_compare(args):
            references = load_reference_logs()
        if not (args.self_test_only or args.shape_probe_only):
            import rawlm_modal_volume as volume
            entries, _pack_remote, _vocab_remote = volume.build_input_manifest(args)
            print(f"RAWLM_INPUT_VERIFY_PASS files={len(entries)} "
                  f"bytes={sum(entry['bytes'] for entry in entries)}", flush=True)
        if args.run_profile is not None:
            print(f"RAWLM_RUN_PROFILE={args.run_profile}", flush=True)
            print(f"RAWLM_RUN_TAG={args.run_tag}", flush=True)
        count = make_tarball(tarball_path, args, entries)
        print(f"packed {count} Raw-LM files ({os.path.getsize(tarball_path) / 1024:.0f} KB)", flush=True)
        base.ensure_session(args.auth, args.session, args.gpu)
        if args.run_profile in RUN_PROFILES or is_eval_only_profile(args):
            upload = upload_tarball_chunked(args, tarball_path)
        else:
            base.upload_tarball(args.auth, args.session, tarball_path)
        runner_src = base.RUNNER_TEMPLATE.format(
            workdir=base.REMOTE_WORKDIR,
            tarball=base.REMOTE_TARBALL,
            run_cmd=run_cmd,
        ).replace("__WANT_CHECKPOINT__", repr(bool(args.checkpoint_out)))
        if upload is not None:
            runner_src = render_chunked_runner(runner_src, upload)
        with open(runner_path, "w", encoding="utf-8") as handle:
            handle.write(runner_src)
        print(f"running Raw-LM on Colab session {args.session!r}", flush=True)
        result = base.run_colab(
            args.auth,
            ["exec", "-s", args.session, "-f", runner_path, "--timeout", "0"],
            timeout=args.exec_timeout,
        )
        print(result.stdout)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        rc = result.returncode
        if rc == 0 and args.run_profile is not None and not is_eval_only_profile(args):
            validate_strict_run(result, args, references, upload)
        elif rc == 0 and is_eval_only_profile(args):
            validate_eval_only_run(result, args, upload)
        elif rc == 0 and args.checkpoint_out:
            size, sha = base.parse_remote_checkpoint(result.stdout)
            if size is None or sha is None:
                print("remote checkpoint markers are missing", file=sys.stderr)
                rc = 1
            else:
                out_dir = os.path.dirname(os.path.abspath(args.checkpoint_out))
                os.makedirs(out_dir, mode=0o700, exist_ok=True)
                base.download_checkpoint(args.auth, args.session, args.checkpoint_out)
                if not verify_checkpoint_bounded(args.checkpoint_out, size, sha):
                    rc = 1
                else:
                    os.chmod(args.checkpoint_out, 0o600)
    except subprocess.TimeoutExpired as error:
        print(f"RAWLM_COLAB_ERROR: remote exec timeout: {error}", file=sys.stderr, flush=True)
        rc = 1
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        print(f"RAWLM_COLAB_ERROR: {error}", file=sys.stderr, flush=True)
        rc = 1
    finally:
        if not args.keep_session:
            print(f"stopping session {args.session!r}", flush=True)
            base.run_colab(args.auth, ["stop", "-s", args.session], timeout=60)
        subprocess.run(["rm", "-rf", tmpdir], check=False)
    return rc


if __name__ == "__main__":
    sys.exit(main())
