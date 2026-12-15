# CMake target fragment for the NIST P-256 (secp256r1) C++20 CPU baseline.
# Include from the repository root CMakeLists.txt via:
#   include(src/cpu_baseline/p256_cpu_targets.cmake)
# Pure C++20 targets with zero CUDA dependencies (builds on CPU-only hosts too).

find_package(Threads REQUIRED)

set(_P256_CPU_REPO_ROOT "${CMAKE_CURRENT_LIST_DIR}/../..")
get_filename_component(_P256_CPU_REPO_ROOT "${_P256_CPU_REPO_ROOT}" ABSOLUTE)
set(_P256_CPU_SRC_DIR "${_P256_CPU_REPO_ROOT}/src")

if(NOT DEFINED P256_ENABLE_BMI2_ADX)
  set(P256_ENABLE_BMI2_ADX ON)
endif()

set(_P256_IS_X86_64 FALSE)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  set(_P256_IS_X86_64 TRUE)
endif()

add_executable(p256_cpu_bench
  "${_P256_CPU_SRC_DIR}/cpu_baseline/p256_cpu_bench.cpp"
)
target_compile_features(p256_cpu_bench PRIVATE cxx_std_20)
target_include_directories(p256_cpu_bench PRIVATE "${_P256_CPU_SRC_DIR}")
target_link_libraries(p256_cpu_bench PRIVATE Threads::Threads)
target_compile_options(p256_cpu_bench PRIVATE
  $<$<CXX_COMPILER_ID:GNU,Clang>:-O3>
  $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall>
  $<$<CXX_COMPILER_ID:GNU,Clang>:-Wextra>
)
if(P256_ENABLE_MARCH_NATIVE)
  target_compile_options(p256_cpu_bench PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-march=native>
  )
elseif(P256_ENABLE_BMI2_ADX AND _P256_IS_X86_64)
  target_compile_options(p256_cpu_bench PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-mbmi2>
    $<$<CXX_COMPILER_ID:GNU,Clang>:-madx>
  )
endif()

if(NOT DEFINED P256_BUILD_TESTS OR P256_BUILD_TESTS)
  add_executable(test_p256_cpu_baseline
    "${_P256_CPU_REPO_ROOT}/tests/test_p256_cpu_baseline.cpp"
  )
  target_compile_features(test_p256_cpu_baseline PRIVATE cxx_std_20)
  target_include_directories(test_p256_cpu_baseline PRIVATE "${_P256_CPU_SRC_DIR}")
  target_link_libraries(test_p256_cpu_baseline PRIVATE Threads::Threads)
  target_compile_options(test_p256_cpu_baseline PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-O3>
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall>
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wextra>
  )
  if(P256_ENABLE_MARCH_NATIVE)
    target_compile_options(test_p256_cpu_baseline PRIVATE
      $<$<CXX_COMPILER_ID:GNU,Clang>:-march=native>
    )
  elseif(P256_ENABLE_BMI2_ADX AND _P256_IS_X86_64)
    target_compile_options(test_p256_cpu_baseline PRIVATE
      $<$<CXX_COMPILER_ID:GNU,Clang>:-mbmi2>
      $<$<CXX_COMPILER_ID:GNU,Clang>:-madx>
    )
  endif()
  add_test(NAME p256_cpu_baseline_tests COMMAND test_p256_cpu_baseline)
endif()
