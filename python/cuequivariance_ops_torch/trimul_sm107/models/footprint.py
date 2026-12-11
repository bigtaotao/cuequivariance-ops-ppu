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


"""The exact allocation model (the resource model): barrier struct fields, then tensor regions in allocation order (no DSL)."""

from dataclasses import dataclass

from ..geometry import align_up

I64, I32 = "i64", "i32"
_FIELD_BYTES = {I64: 8, I32: 4}
STRUCT_ALIGN = 8  # cute.struct of Int64 / Int32 fields


@dataclass(frozen=True)
class Field:
    name: str
    kind: str
    count: int
    array: bool = True  # MemRange[kind, count]; False = one scalar field (count 1)


@dataclass(frozen=True)
class Region:
    name: str
    bytes: int
    align: int


def struct_layout(fields):
    """(offset, bytes) per field in declaration order with natural alignment; the total padded to the struct alignment."""
    off = 0
    out = []
    for f in fields:
        size = _FIELD_BYTES[f.kind]
        off = align_up(off, size)
        out.append((off, size * f.count))
        off += size * f.count
    return tuple(out), align_up(off, STRUCT_ALIGN)


@dataclass(frozen=True)
class Footprint:
    fields: tuple
    regions: tuple

    @property
    def struct_bytes(self):
        return struct_layout(self.fields)[1]

    @property
    def n_int64(self):
        return sum(f.count for f in self.fields if f.kind == I64)

    @property
    def n_int32(self):
        return sum(f.count for f in self.fields if f.kind == I32)

    @property
    def offsets(self):
        """Region offsets: offset[0] = align_up(struct, align[0]); offset[i] = align_up(end[i - 1], align[i])."""
        out = []
        end = self.struct_bytes
        for r in self.regions:
            off = align_up(end, r.align)
            out.append(off)
            end = off + r.bytes
        return tuple(out)

    @property
    def smem_bytes(self):
        offs = self.offsets
        return offs[-1] + self.regions[-1].bytes if self.regions else self.struct_bytes

    def region(self, name):
        for r, off in zip(self.regions, self.offsets):
            if r.name == name:
                return r, off
        raise KeyError(name)

    def needs_oversized(self, arch):
        """SHARED_MEMORY_MODE = ALLOW_OVERSIZED is required: above the opt-in dynamic limit, within the oversized one."""
        return (
            arch.smem_dynamic_max < self.smem_bytes <= arch.smem_oversized_dynamic_max
        )

    def fits(self, arch):
        """R1: dynamic bytes within the total-cap convention (attr 150 minus the static allocation)."""
        return self.smem_bytes <= arch.smem_oversized_dynamic_max


def next_pow2(n):
    return 1 << (n - 1).bit_length()


def tmem_allocation(extent, arch):
    """(tmem_alloc, exclusive): max(32, next_pow2(extent)) up to 512 (today's rule), 576 exclusive above (DSL tmem.py)."""
    if extent <= arch.tmem_columns_shared_max:
        return max(arch.tmem_columns_min, next_pow2(extent)), False
    if extent <= arch.tmem_columns_max:
        return arch.tmem_columns_max, True
    raise ValueError(f"TMEM extent {extent} exceeds {arch.tmem_columns_max} columns")
