cmake_minimum_required(VERSION 3.18)
project(m5_flash_decision CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Detect CUDA
include(CheckLanguage)
check_language(CUDA)

if(CMAKE_CUDA_COMPILER)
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

    # infer.cpp is gridworld-v1 only; excluded from the Jev build (IC-3)
    # add_executable(infer src/infer.cpp)
    # target_link_libraries(infer PRIVATE model_impl)
else()
    message(STATUS "CUDA not found, building CPU reference implementation")

    # model_cpu.cpp is gridworld-v1 only; no CPU model for Jev yet (IC-3)
    message(WARNING "CPU build has no Jev model implementation; GPU required")
    add_library(model_impl STATIC src/model_cpu.cpp)
    target_compile_options(model_impl PRIVATE -O2)

    add_executable(train src/train.cpp)
    target_link_libraries(train PRIVATE model_impl)

    # infer.cpp is gridworld-v1 only; excluded from the Jev build (IC-3)
    # add_executable(infer src/infer.cpp)
    # target_link_libraries(infer PRIVATE model_impl)
endif()

target_include_directories(train PRIVATE src)
# target_include_directories(infer PRIVATE src)  # infer excluded (IC-3)
