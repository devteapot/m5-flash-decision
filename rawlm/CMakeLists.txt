cmake_minimum_required(VERSION 3.18)
project(m5_rawlm LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(RAWLM_CPU_ONLY "Build host tests without CUDA; never builds a trainer" OFF)

add_library(rawlm_data STATIC rawlm_data.cpp)
target_include_directories(rawlm_data PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(rawlm_data PRIVATE -Wall -Wextra -Werror)

add_library(rawlm_reference STATIC rawlm_reference.cpp)
target_include_directories(rawlm_reference PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(rawlm_reference PRIVATE -Wall -Wextra -Werror)

add_executable(rawlm_cpu_tests rawlm_cpu_tests.cpp)
target_link_libraries(rawlm_cpu_tests PRIVATE rawlm_data rawlm_reference)
target_compile_options(rawlm_cpu_tests PRIVATE -Wall -Wextra -Werror)

enable_testing()
add_test(NAME rawlm_cpu_tests COMMAND rawlm_cpu_tests)

# This host-only target includes the production parser/schedule driver with a
# link-time CudaModel stub; it never initializes CUDA or runs GPU work.
find_package(Threads REQUIRED)
add_executable(rawlm_train_args_tests rawlm_train_args_tests.cpp)
target_link_libraries(rawlm_train_args_tests PRIVATE rawlm_data rawlm_reference Threads::Threads)
target_compile_options(rawlm_train_args_tests PRIVATE -Wall -Wextra -Werror)
add_test(NAME rawlm_train_args_tests COMMAND rawlm_train_args_tests)

# Production-loop tests use a tiny pack and a link-time CudaModel stub. They
# prove actual train/optimizer/eval call counts without initializing CUDA.
add_executable(rawlm_early_stop_tests rawlm_early_stop_tests.cpp)
target_link_libraries(rawlm_early_stop_tests PRIVATE rawlm_data rawlm_reference Threads::Threads)
target_compile_options(rawlm_early_stop_tests PRIVATE -Wall -Wextra -Werror)
add_test(NAME rawlm_early_stop_tests COMMAND rawlm_early_stop_tests)

if(RAWLM_CPU_ONLY)
    return()
endif()

include(CheckLanguage)
check_language(CUDA)
if(NOT CMAKE_CUDA_COMPILER)
    message(FATAL_ERROR "CUDA is required for rawlm_train; use RAWLM_CPU_ONLY=ON for host tests")
endif()
enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
find_package(CUDAToolkit REQUIRED)

add_library(rawlm_model STATIC rawlm_model.cu)
target_include_directories(rawlm_model PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(rawlm_model PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
target_link_libraries(rawlm_model PUBLIC CUDA::cudart)

find_library(RAWLM_CUBLAS_LIBRARY
    NAMES cublas
    HINTS ${CUDAToolkit_LIBRARY_DIR} ${CUDAToolkit_LIBRARY_ROOT}/lib64
          /usr/local/cuda/lib64 /usr/local/cuda/lib
)
if(RAWLM_CUBLAS_LIBRARY)
    target_compile_definitions(rawlm_model PRIVATE RAWLM_HAS_CUBLAS=1)
    target_link_libraries(rawlm_model PUBLIC ${RAWLM_CUBLAS_LIBRARY})
    message(STATUS "RawLM cuBLAS: ${RAWLM_CUBLAS_LIBRARY}")
else()
    target_compile_definitions(rawlm_model PRIVATE RAWLM_HAS_CUBLAS=0)
    message(WARNING "cuBLAS not found; using the slow native FP32 GEMM fallback")
endif()

add_executable(rawlm_train rawlm_train.cpp)
target_link_libraries(rawlm_train PRIVATE rawlm_model rawlm_data rawlm_reference Threads::Threads)
target_compile_options(rawlm_train PRIVATE -Wall -Wextra -Werror)
