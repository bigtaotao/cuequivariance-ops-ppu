# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""Frozen Kernel Factory TriMul kernels, compartmentalized.

Everything KF lives in this package: ``shapes`` (each slot's exact admitted
cells), ``registry`` (which frozen export runs on which GPU and mode),
``inference_op`` (the public route's KF op, reached through the single hook in
``triangle_multiplicative_update.py``), ``training_op`` (the benchmark-only fused
training step), ``release_gate`` and one export subpackage per registered
kernel. Nothing here is imported until the hook first runs. Emptying a slot means
removing its main entry AND every sub-slot entry (``registry.has_kernel`` is any()
over the slot's keys). Removing KF means deleting this package and the hook in
``triangle_multiplicative_update.py`` (its import is unguarded), plus the Zhifan
sub-slot's C++ / CMake wiring; it is not a deletion-only change.
"""
