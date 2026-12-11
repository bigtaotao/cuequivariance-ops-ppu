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


"""Shared-memory barrier structs and size checks from a stage model's footprint (one source for kernel and twin)."""

import cutlass
import cutlass.cute as cute

from ..models.footprint import I64


def make_storage(fields):
    """The kernel's `SharedStorage` struct from the model's fields, in the model's order (MemRange arrays, scalars)."""
    annotations = {}
    for f in fields:
        dtype = cutlass.Int64 if f.kind == I64 else cutlass.Int32
        annotations[f.name] = cute.struct.MemRange[dtype, f.count] if f.array else dtype
    return cute.struct(type("SharedStorage", (), {"__annotations__": annotations}))


def check_sizes(model, storage_cls, region_bytes):
    """Observed sizes == the model's (the resource model's twins, sizes only): the struct and every region given by name."""
    fp = model.footprint
    got = storage_cls.size_in_bytes()
    assert got == fp.struct_bytes, (
        f"{type(model).__name__}: storage struct {got} B != model {fp.struct_bytes} B"
    )
    for name, size in region_bytes.items():
        want = fp.region(name)[0].bytes
        assert size == want, (
            f"{type(model).__name__}: region {name} {size} B != model {want} B"
        )
