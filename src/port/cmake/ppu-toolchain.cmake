# ppu-toolchain.cmake — 用 T-Head SAIL SDK 的 hgcc 编译 CUDA C++ 源码
#
# 用法:
#   cmake -B build -DCMAKE_TOOLCHAIN_FILE=src/port/cmake/ppu-toolchain.cmake \
#         -DPPU_ARCH=ppu_10 -DKC_ENABLE_TENSOR_CORE=OFF ..
#
# 注意（来自 PPU SDK 文档 / SGLang SAIL 平台适配 PR）:
#   * hgcc 基于 clang/LLVM，完整兼容 CUDA C/C++ 源码，但**不接受** -gencode / -Xcudafe
#   * 架构用 --gpu-architecture=<ppu_xx>，没有 compute_xx/sm_xx 这套
#   * 链接库是 hggcrt1 / hggc / acblas / acblasLt，不是 cudart / cublas
#   * 不产出 PTX；不要传 -ptx
#
# 所有不确定项标了 CHECK-SDK，请按本机 $PPU_SDK 文档校正。

set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR x86_64)

# --- 定位 SDK ---------------------------------------------------------------
if(NOT DEFINED ENV{PPU_SDK} AND NOT DEFINED PPU_SDK)
  foreach(cand /usr/local/PPU_SDK $ENV{PPU_HOME})
    if(EXISTS "${cand}/bin/hgcc")
      set(PPU_SDK "${cand}")
      break()
    endif()
  endforeach()
else()
  set(PPU_SDK "$ENV{PPU_SDK}")
endif()
if(NOT PPU_SDK)
  message(FATAL_ERROR "PPU_SDK 未设置且找不到 hgcc（试 /usr/local/PPU_SDK）")
endif()
message(STATUS "PPU_SDK = ${PPU_SDK}")

set(PPU_ARCH "ppu_10" CACHE STRING "目标架构，取值见 ppu-smi / SDK 文档")

set(CMAKE_C_COMPILER   "${PPU_SDK}/bin/hgcc")
set(CMAKE_CXX_COMPILER "${PPU_SDK}/bin/hgcc")

# hgcc 用 clang 前端；.cu 当 C++ 编（sailify 之后已经是合法 C++）
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS_INIT "-DKC_TARGET_PPU=1 -DKC_ARCH_SM80=1 --gpu-architecture=${PPU_ARCH}")
set(CMAKE_CXX_FLAGS_DEBUG   "-O0 -g")
set(CMAKE_CXX_FLAGS_RELEASE "-O3")

set(CMAKE_INCLUDE_PATH "${PPU_SDK}/include")
set(CMAKE_LIBRARY_PATH "${PPU_SDK}/lib")

# PPU 上 host 侧也要链它的 runtime
set(PPU_LIBS hggcrt1 hggc acblas acblasLt hgrtc)

set(CMAKE_FIND_ROOT_PATH "${PPU_SDK}")
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
