cmake_minimum_required(VERSION 3.24)
project(mxgemv LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 120)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Same flag set as results/env/raw/compile_flags.txt (no --use_fast_math; FP32 denormals kept for E8M0 0x00).
set(CMAKE_CUDA_FLAGS_RELEASE "-O3")
add_compile_options(
  "$<$<COMPILE_LANGUAGE:CUDA>:-lineinfo;-ftz=false;-prec-div=true;-prec-sqrt=true;-fmad=true>")

include_directories(${CMAKE_SOURCE_DIR}/src)

# Environment / toolchain checks (A's programs, reused unchanged)
add_executable(devprops tests/env/devprops.cu)
add_executable(smoke    tests/env/smoke.cu)
add_library(header_check OBJECT tests/compile/header_check.cu)

# ---- host library: CPU packer / decoder (no CUDA runtime use) ----
add_library(mxb_host STATIC src/pack/pack.cpp src/bench/case.cpp)
target_include_directories(mxb_host PUBLIC src)
target_link_libraries(mxb_host PUBLIC CUDA::cudart_static)

# ---- tests ----

# ---- Member A's kernels (unchanged sources; OBJECT library so the weak gemv_list_kernels reference is resolved) ----
add_library(gemv_a_obj OBJECT
  src/gemv_v0.cu src/gemv_v1.cu src/gemv_v1late.cu src/gemv_v2_mxfp4.cu src/gemv_v2_mxint4.cu src/gemv_v2_int4.cu
  src/gemv_v3_mxfp4_acc32.cu src/gemv_v3_mxint4_acc32.cu src/gemv_v3_int4g32_acc32.cu src/gemv_v3_int4g128_acc32.cu
  src/gemv_v3_mxfp4_x4.cu src/gemv_v3_mxint4_x4.cu src/gemv_v3_int4g32_x4.cu src/gemv_v3_int4g128_x4.cu
  src/gemv_v4.cu src/gemv_registry.cu)
target_include_directories(gemv_a_obj PUBLIC src)

# ---- B kernels, baselines, benchmark driver ----
add_library(mxb_gpu STATIC src/kernels/ref_gemv_b.cu src/baselines/baselines.cu src/bench/devcase.cu
                           src/bench/registry.cu src/bench/harness.cu src/splitk/splitk.cu)
target_include_directories(mxb_gpu PUBLIC src)
target_link_libraries(mxb_gpu PUBLIC mxb_host CUDA::cublas CUDA::cudart_static)
add_executable(bench src/bench/bench_main.cu)
target_compile_definitions(bench PRIVATE MXB_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
target_sources(bench PRIVATE $<TARGET_OBJECTS:gemv_a_obj>)   # direct objects: resolves the weak registry reference
target_link_libraries(bench PRIVATE mxb_gpu)

add_executable(run_tests tests/test_b/run_tests.cpp tests/test_b/run_tests_gpu.cu)
target_compile_definitions(run_tests PRIVATE MXB_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
target_sources(run_tests PRIVATE $<TARGET_OBJECTS:gemv_a_obj>)
target_include_directories(run_tests PRIVATE tests/test_a)
target_link_libraries(run_tests PRIVATE mxb_gpu)

# ---- DEV-only: V4 comparison tool (V4 is registered and in gemv_a_obj); never used by run_E*.sh ----
add_executable(bench_v4_dev src/bench/bench_v4_dev.cu)
target_compile_definitions(bench_v4_dev PRIVATE MXB_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
target_include_directories(bench_v4_dev PRIVATE tests/test_a)
target_sources(bench_v4_dev PRIVATE $<TARGET_OBJECTS:gemv_a_obj>)
target_link_libraries(bench_v4_dev PRIVATE mxb_gpu)

# ---- DIAG-only: reproduction of the E1 V4 slow mode in one process (buffer addresses, cudaMemGetInfo, clocks); not a measurement tool ----
add_executable(diag_v4 src/bench/diag_v4.cu)
target_compile_definitions(diag_v4 PRIVATE MXB_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
target_sources(diag_v4 PRIVATE $<TARGET_OBJECTS:gemv_a_obj>)
target_link_libraries(diag_v4 PRIVATE mxb_gpu)
add_executable(diag_warmup src/bench/diag_warmup.cu)
target_compile_definitions(diag_warmup PRIVATE MXB_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
target_sources(diag_warmup PRIVATE $<TARGET_OBJECTS:gemv_a_obj>)
target_link_libraries(diag_warmup PRIVATE mxb_gpu)
