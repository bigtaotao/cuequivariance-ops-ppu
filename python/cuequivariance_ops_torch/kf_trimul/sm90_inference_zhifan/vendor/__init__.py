# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""Host logic of the prebuilt SM90 AVO TriMul kernel (``entry.py``), adapted from the
upstream kernels/ours entry at commit 834bf1d6: no run-time compile, no cross-call weight
or plan caches. The CUDA sources are not part of this package (cpp/trimul_cutedsl/zhifan_sm90/).
"""
