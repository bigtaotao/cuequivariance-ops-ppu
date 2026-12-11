# SPDX-FileCopyrightText: Copyright (c) 2026 portkit contributors
# SPDX-License-Identifier: Apache-2.0
#
# Builds `cue_ops_port`, a drop-in shared library that exports the same C++
# symbols as cuEquivariance 0.14.0's `libcue_ops.so` for the reconstructed
# subset (fused tensor product, segmented transpose, indexed linear, uniform_1d).
#
#   cmake -S src/native -B build/native -DPORT_BACKEND=cuda
#   cmake --build build/native -j
#
# Options
# -------
#   PORT_BACKEND=cuda      (default) CUDA kernels, cuBLAS/NVRTC hooks enabled
#                          when found.
#   PORT_BACKEND=generic   Same sources, but every accelerated hop (cuBLAS
#                          batched GEMM, NVRTC JIT for uniform_1d) is replaced by
#                          the portable reference path.  This is the
#                          configuration a ZW810E bring-up starts from: the only
#                          things a target has to provide are
#                            * a CUDA-C++-compatible compiler,
#                            * `kc_gemm` (src/native/src/indexed_linear.cu),
#                            * optionally an NVRTC-compatible runtime.
#   PORT_ARCH=90;80        Value for CMAKE_CUDA_ARCHITECTURES (default "90").
#   PORT_BUILD_TESTS=ON    Also build the host-side unit tests.

cmake_minimum_required(VERSION 3.24)

project(cue_ops_port LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT DEFINED PORT_BACKEND)
  set(PORT_BACKEND "cuda" CACHE STRING "Backend: cuda | generic")
endif()
set_property(CACHE PORT_BACKEND PROPERTY STRINGS cuda generic)

if(NOT DEFINED PORT_ARCH)
  set(PORT_ARCH "90" CACHE STRING "CUDA architectures, e.g. '90' or '80;90'")
endif()
set(CMAKE_CUDA_ARCHITECTURES ${PORT_ARCH})

option(PORT_BUILD_TESTS "Build host-side unit tests" ON)

# ---------------------------------------------------------------------------
# sources
# ---------------------------------------------------------------------------
set(CUE_OPS_PORT_SOURCES
  src/fused_tensor_product.cu
  src/segmented_transpose.cu
  src/indexed_linear.cu
  src/uniform1d_reference.cu
  src/gpu_utilities.cu
)

# Files that may legitimately be absent while the reconstruction lands
# (kept explicit so a missing file is a warning, not a silent gap).
set(_optional_sources
  src/segmented_transpose.cu
  src/uniform1d_reference.cu
  src/gpu_utilities.cu
)
foreach(_f IN LISTS _optional_sources)
  if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_f}")
    message(WARNING "cue_ops_port: ${_f} is missing, the corresponding symbols "
                    "will not be exported by the library.")
    list(REMOVE_ITEM CUE_OPS_PORT_SOURCES ${_f})
  endif()
endforeach()

add_library(cue_ops_port SHARED ${CUE_OPS_PORT_SOURCES})

target_include_directories(cue_ops_port
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include/equivariance>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
)

target_compile_definitions(cue_ops_port PRIVATE KC_PORT_VERSION="0.14.0")

# ---------------------------------------------------------------------------
# backend selection
# ---------------------------------------------------------------------------
string(TOLOWER "${PORT_BACKEND}" _backend)
if(_backend STREQUAL "generic")
  target_compile_definitions(cue_ops_port PUBLIC KC_PORT_GENERIC_BACKEND=1)
  message(STATUS "cue_ops_port: PORT_BACKEND=generic (reference GEMM, no NVRTC)")
elseif(_backend STREQUAL "cuda")
  find_package(CUDAToolkit QUIET)
  if(CUDAToolkit_FOUND)
    find_library(CUBLAS_LIBRARY cublas HINTS ${CUDAToolkit_LIBRARY_DIR})
    find_library(NVRTC_LIBRARY nvrtc HINTS ${CUDAToolkit_LIBRARY_DIR})
    if(CUBLAS_LIBRARY)
      target_compile_definitions(cue_ops_port PUBLIC KC_PORT_INDEXED_LINEAR_USE_CUBLAS=1)
      target_link_libraries(cue_ops_port PRIVATE ${CUBLAS_LIBRARY})
    endif()
    if(NVRTC_LIBRARY)
      target_compile_definitions(cue_ops_port PUBLIC KC_PORT_UNIFORM1D_USE_NVRTC=1)
      target_link_libraries(cue_ops_port PRIVATE ${NVRTC_LIBRARY})
    endif()
    target_link_libraries(cue_ops_port PRIVATE ${CUDAToolkit_LIBRARY_DIR}/libcudart.so)
    message(STATUS "cue_ops_port: PORT_BACKEND=cuda "
                   "(cublas=${CUBLAS_LIBRARY}, nvrtc=${NVRTC_LIBRARY})")
  else()
    message(STATUS "cue_ops_port: PORT_BACKEND=cuda, CUDAToolkit not found -> "
                   "reference kernels only")
  endif()
else()
  message(FATAL_ERROR "PORT_BACKEND must be 'cuda' or 'generic', got '${PORT_BACKEND}'")
endif()

# The uniform_1d reference interpreter is plain C++ so it can be unit-tested
# without a GPU; compile it a second time for the host tests.
if(PORT_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/uniform1d_reference.cu")
  add_library(cue_ops_port_hostref STATIC src/uniform1d_reference.cu)
  target_include_directories(cue_ops_port_hostref PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include/equivariance
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
  set_target_properties(cue_ops_port_hostref PROPERTIES CUDA_ARCHITECTURES "${PORT_ARCH}")
endif()

# ---------------------------------------------------------------------------
# smoke test: link against the library and resolve every exported symbol
# ---------------------------------------------------------------------------
# The test suite lives at <repo>/tests (one level above src/native) so it can be
# shared with the pure-Python tests.
get_filename_component(PORT_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
if(PORT_BUILD_TESTS)
  set(_link_test "${PORT_REPO_ROOT}/tests/link_test.cpp")
  if(EXISTS "${_link_test}")
    # the test includes <cuda_runtime.h> and bare __half, so drive it with nvcc
    set_source_files_properties("${_link_test}" PROPERTIES LANGUAGE CUDA)
    add_executable(cue_ops_port_link_test "${_link_test}")
    target_link_libraries(cue_ops_port_link_test PRIVATE cue_ops_port)
    add_test(NAME link_test COMMAND cue_ops_port_link_test)
  else()
    message(WARNING "cue_ops_port: ${_link_test} missing, link test disabled")
  endif()
endif()
