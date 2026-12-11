# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""SM90 inference sub-slot ``zhifan_c128`` (the C = D = 128 cells only): a hand-written
Hopper CUDA C++ TriMul kernel (sm_90a, WGMMA/TMA, plus a cuBLASLt contraction) from the
AVO TriMul work at upstream commit 834bf1d6. NOT a Kernel Factory export: the registry's
provenance fields carry a marked non-KF placeholder (see ``registry.py``). The CUDA code is
compiled into the extension at wheel build (cpp/trimul_cutedsl/zhifan_sm90/); ``aot.py`` is
the entry and ``vendor/entry.py`` its host logic.
"""
