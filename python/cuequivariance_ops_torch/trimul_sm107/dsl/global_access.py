# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
# ruff: noqa


"""Global-access recording (the PDL specification): pass-through recorders placed on the operand of the emitting DSL op, so the
op itself, its arguments and its source location stay exactly as written -- the record names the access."""

from . import emission


def tma_load(role, operand, atom):
    emission.record("tma_load", role, operand)
    return atom


def tma_store(role, operand, atom):
    emission.record("tma_store", role, operand)
    return atom


def read(role, operand, value):
    """A generic global load: wraps the loaded value (`Float32(read("STATS", "mask", mMask[r, b]))`)."""
    emission.record("load", role, operand)
    return value


def write(role, operand, value):
    """A generic global store: wraps the value stored (`mRs[g] = write("STATS", "rstd", rsv)`)."""
    emission.record("store", role, operand)
    return value


def vload(role, operand, tensor):
    """A vector load through `cute.autovec_copy(vload(...), regs)`: wraps the global source tensor."""
    emission.record("load", role, operand)
    return tensor


def vstore(role, operand, tensor):
    """A vector store through `cute.autovec_copy(regs, vstore(...))`: wraps the global destination tensor."""
    emission.record("store", role, operand)
    return tensor


def atomic(role, operand, value):
    """A global atomic: wraps its returned value."""
    emission.record("atomic", role, operand)
    return value
