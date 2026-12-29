cmake_minimum_required(VERSION 3.18)
project(m5_flash_decision CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CUDA is REQUIRED. The only model implementation for the current Jev-style
# target is src/model.cu (plain CUDA/C++). There is intentionally no CPU
# fallback: the legacy gridworld CPU reference was removed from the active
# path (see docs/legacy-policy.md). If CUDA is unavailable, configure fails
# with a clear error instead of silently building a different, legacy model.
include(CheckLanguage)
check_language(CUDA)

if(NOT CMAKE_CUDA_COMPILER)
    message(FATAL_ERROR
        "CUDA compiler (nvcc) not found. This project builds the Jev-style "
        "decision model from src/model.cu and has no CPU fallback (the legacy "
        "gridworld CPU reference was removed; see docs/legacy-policy.md). "
        "Install a CUDA toolkit, or build on a GPU machine via modal_run.py, "
        "colab_run.py, or pool/pool.py.")
endif()

enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
message(STATUS "CUDA compiler found: ${CMAKE_CUDA_COMPILER}")

# Build the CUDA model
add_library(model_impl STATIC src/model.cu)
set_target_properties(model_impl PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_compile_options(model_impl PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>)
target_compile_definitions(model_impl PUBLIC USE_CUDA)

add_executable(train src/train.cpp)
target_link_libraries(train PRIVATE model_impl)
target_include_directories(train PRIVATE src)

# v2 inference driver (eval_probs batch-1 CLI; see docs/implementation-spec.md
# section 7). Built against the same model_impl as train.
add_executable(infer src/infer.cpp)
target_link_libraries(infer PRIVATE model_impl)
target_include_directories(infer PRIVATE src)

# Explicit same-process CUDA A/B test; normal train/infer builds exclude it.
add_executable(ssm_scan_parallel_test EXCLUDE_FROM_ALL
    tools/ssm_scan_parallel_test.cu)
target_link_libraries(ssm_scan_parallel_test PRIVATE model_impl)
set_target_properties(ssm_scan_parallel_test PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON)
target_compile_options(ssm_scan_parallel_test PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>)

# Test-only LM causal-attention future-invariance device probe (Workstream A,
# seat pod-nl1-causal-fix). Launches the production attention kernels from
# src/model.cu via extern cross-TU declarations and proves per-position
# future-perturbation invariance with the LM-only causal mask (causal=1) for
# full and sliding windows, forward and backward. Built only by the explicit
# target; normal train/infer builds exclude it. Run on GPU at integration
# (lead PROBE GO); also buildable in host-sim mode with
# -DCAUSAL_PROBE_HOST_SIM (no CUDA, not device execution).
add_executable(causal_attn_device_probe EXCLUDE_FROM_ALL
    tools/causal_attn_device_probe.cu)
target_link_libraries(causal_attn_device_probe PRIVATE model_impl)
target_include_directories(causal_attn_device_probe PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(causal_attn_device_probe PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON)
target_compile_options(causal_attn_device_probe PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>)

# Dedicated opt-in LM gold-logprob eval driver (ported from preserved runner
# 2106308f onto the e014d34 training-HEAD model code by pod-eval-line3; lead
# brief EVAL-RUNNER-BRIEF.md sha ed3710e1…). The ONLY consumer of
# CudaModel::eval_lm_gold_logprobs (config.lm_emit_gold_logprobs=1 is set by
# the driver itself, opt-in by construction; default-off everywhere else).
# Eval-only: no training, no --init-from; device runs require a separate
# exact-argv lead GO. Host suites build the headers with plain g++ (no CUDA).
add_executable(lm_gold_eval src/lm_gold_eval.cpp)
target_link_libraries(lm_gold_eval PRIVATE model_impl)
target_include_directories(lm_gold_eval PRIVATE src)
