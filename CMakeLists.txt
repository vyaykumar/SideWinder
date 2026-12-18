cmake_minimum_required(VERSION 3.25)

project(sidewinder
    VERSION 1.0.0
    DESCRIPTION "Sidewinder v1.0: Portable FP32 CUDA C++ SGEMM & Fused FlashAttention Suite"
    LANGUAGES CXX CUDA
)

# =============================================================================
# Language Standards & Compiler Configuration
# =============================================================================
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT DEFINED CMAKE_CUDA_STANDARD)
    set(CMAKE_CUDA_STANDARD 20)
endif()
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Default to Turing (sm_75, Colab T4), Ampere (sm_80, sm_86), Ada (sm_89, GCP L4)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89")
endif()

message(STATUS "[sidewinder] Target CUDA Architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "[sidewinder] Host C++ Standard: C++${CMAKE_CXX_STANDARD}, CUDA Device Standard: C++${CMAKE_CUDA_STANDARD}")

find_package(CUDAToolkit REQUIRED)

# =============================================================================
# Two-Preset Compiler Flags (Avoid the CUDA -G Trap on Release)
#   Release : -O3 -DNDEBUG -lineinfo -Xptxas=-v,-warn-lmem-usage,-warn-spills
#   Debug   : -O0 -g -G (emergency cuda-gdb stepping only; never benchmark)
# =============================================================================
set(SIDEWINDER_CUDA_RELEASE_FLAGS
    -O3
    -DNDEBUG
    -lineinfo
    --expt-relaxed-constexpr
    -Xptxas=-v,-warn-lmem-usage,-warn-spills
)

set(SIDEWINDER_CUDA_DEBUG_FLAGS
    -O0
    -g
    -G
    --expt-relaxed-constexpr
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set(SIDEWINDER_CXX_WARNINGS -Wall -Wextra -Wpedantic -Wno-unused-parameter)
    list(APPEND SIDEWINDER_CUDA_RELEASE_FLAGS -Xcompiler=-Wall,-Wextra,-Wno-unused-parameter)
    list(APPEND SIDEWINDER_CUDA_DEBUG_FLAGS -Xcompiler=-Wall,-Wextra,-Wno-unused-parameter)
elseif(MSVC)
    set(SIDEWINDER_CXX_WARNINGS /W4 /permissive-)
    list(APPEND SIDEWINDER_CUDA_RELEASE_FLAGS -Xcompiler=/W4,/permissive-)
    list(APPEND SIDEWINDER_CUDA_DEBUG_FLAGS -Xcompiler=/W4,/permissive-)
endif()

option(SIDEWINDER_FAIL_ON_SPILLS "Treat any local memory spill in ptxas as a build error" OFF)
if(SIDEWINDER_FAIL_ON_SPILLS)
    list(APPEND SIDEWINDER_CUDA_RELEASE_FLAGS -Xptxas=-Werror)
endif()

# =============================================================================
# Core Kernel Library: sidewinder_lib
# =============================================================================
add_library(sidewinder_lib STATIC
    src/sgemm.cu
    src/flash_fwd.cu
    src/cublas_baseline.cu
    src/reference_cpu.cc
)

target_include_directories(sidewinder_lib
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_compile_options(sidewinder_lib
    PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:${SIDEWINDER_CXX_WARNINGS}>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:-O3 -DNDEBUG>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Debug>>:-O0 -g>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:${SIDEWINDER_CUDA_RELEASE_FLAGS}>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:${SIDEWINDER_CUDA_DEBUG_FLAGS}>
)

target_link_libraries(sidewinder_lib
    PUBLIC
        CUDA::cudart
        CUDA::cublas
)

set_target_properties(sidewinder_lib PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    POSITION_INDEPENDENT_CODE ON
)

# =============================================================================
# Benchmark & Correctness CLI Executable: sidewinder_bench
# =============================================================================
add_executable(sidewinder_bench
    src/main.cu
)

target_compile_options(sidewinder_bench
    PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:${SIDEWINDER_CXX_WARNINGS}>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:-O3 -DNDEBUG>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Debug>>:-O0 -g>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:${SIDEWINDER_CUDA_RELEASE_FLAGS}>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:${SIDEWINDER_CUDA_DEBUG_FLAGS}>
)

target_link_libraries(sidewinder_bench
    PRIVATE
        sidewinder_lib
        CUDA::cudart
        CUDA::cublas
)
