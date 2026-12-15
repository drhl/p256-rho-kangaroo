cmake_minimum_required(VERSION 3.24)
project(p256_rho_kangaroo LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Multi-architecture targets: Ampere (sm_86), Ada (sm_89), Blackwell (sm_120)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "86;89;120")
endif()

option(P256_ENABLE_PTXAS_VERBOSE "Print ptxas register and local-memory statistics" ON)
option(P256_ENABLE_BMI2_ADX "Enable -mbmi2 -madx on x86-64 GCC/Clang CPU baseline targets" ON)
option(P256_ENABLE_MARCH_NATIVE "Enable -march=native on GCC/Clang host builds" OFF)
option(P256_BUILD_TESTS "Build 1M CPU+GPU bit-exact verification suite" ON)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

if(P256_ENABLE_PTXAS_VERBOSE)
  add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--ptxas-options=-v>)
endif()

add_compile_options(
  $<$<COMPILE_LANGUAGE:CUDA>:-O3>
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wextra>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU,Clang>>:-O3>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU,Clang>>:-Wall>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU,Clang>>:-Wextra>
)

if(P256_ENABLE_MARCH_NATIVE)
  add_compile_options(
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU,Clang>>:-march=native>
  )
endif()

set(P256_INCLUDE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/src")

# Main NIST P-256 microbenchmark, P0-P4 ablation ladder, and Z/2 4-cycle K-sweep binary
add_executable(bench_p256
  src/kernels/bench_p256.cu
)
target_include_directories(bench_p256 PRIVATE ${P256_INCLUDE_DIRS})
target_link_libraries(bench_p256 PRIVATE CUDA::cudart Threads::Threads ${CMAKE_DL_LIBS})

# 1M CPU+GPU bit-exact verification and FIPS 186-4 vector suite
include(CTest)
if(P256_BUILD_TESTS)
  add_executable(test_p256
    tests/test_p256.cu
  )
  target_include_directories(test_p256 PRIVATE ${P256_INCLUDE_DIRS})
  target_link_libraries(test_p256 PRIVATE CUDA::cudart Threads::Threads)
  add_test(NAME p256_bitexact_tests COMMAND test_p256)
endif()

# Symmetric C++20 multi-threaded CPU baseline (Special 2^64 Montgomery vs Solinas)
include(src/cpu_baseline/p256_cpu_targets.cmake)

# End-to-end Z/2 Kangaroo solver & production DP-writer burn-in binary
add_executable(p256_kangaroo_solver
  src/kangaroo/p256_kangaroo_solver.cu
)
target_include_directories(p256_kangaroo_solver PRIVATE ${P256_INCLUDE_DIRS})
target_link_libraries(p256_kangaroo_solver PRIVATE CUDA::cudart Threads::Threads ${CMAKE_DL_LIBS})

# Pure-C++20 CPU Kangaroo verification & live 32/40-bit solver suite
if(P256_BUILD_TESTS)
  add_executable(test_p256_kangaroo_cpu
    tests/test_p256_kangaroo_cpu.cpp
  )
  target_include_directories(test_p256_kangaroo_cpu PRIVATE ${P256_INCLUDE_DIRS})
  target_link_libraries(test_p256_kangaroo_cpu PRIVATE Threads::Threads)
  add_test(NAME p256_kangaroo_cpu_tests COMMAND test_p256_kangaroo_cpu)
endif()

message(STATUS "p256-rho-kangaroo configured for CUDA archs: ${CMAKE_CUDA_ARCHITECTURES} (bmi2+adx: ${P256_ENABLE_BMI2_ADX}, march=native: ${P256_ENABLE_MARCH_NATIVE})")
