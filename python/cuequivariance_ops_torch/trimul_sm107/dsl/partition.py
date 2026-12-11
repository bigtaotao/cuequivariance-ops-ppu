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


"""PartitionKind: how a kernel's units (m-tiles x n-blocks, or position chunks) are divided among the ncl clusters.
`WorkPartition(kind).range(cid, ncl, total, m_tiles, NB)` is cluster cid's contiguous unit range [t_beg, t_end):

  CONTIGUOUS_FLOOR       floor(cid * total / ncl) .. floor((cid + 1) * total / ncl)
  TWO_UNIT_PAIRING       the floor range unless between one and two units per cluster: then the clusters with two
                         units take both n-blocks of one m-tile (one A load and one statistics pass), the others one
  CONTIGUOUS_LPT         contiguous ranges, longest first: the clusters with one extra unit get the lowest ids, which
                         are dispatched first when the previous grid's CTAs retire (PDL), so they run their prologue,
                         x load and statistics under the previous grid's tail while the late clusters carry one unit less
  CONTIGUOUS_LPT_NB4_P1  LPT, except at two units per cluster with an even remainder within the m-tile count: the
                         3-unit ranges stay inside one row tile and the crossings go to 2-unit pairs
  BAND_STATIC_TILES      whole m-tiles per cluster (`static_units`); the units from `static_units * ncl` on are the
                         band scheduler's, claimed at run time by the kernel

STRIDED (the contraction) has no range: the kernel walks t = cid, cid + ncl, ... < total itself."""

from dataclasses import dataclass

import cutlass
import cutlass.cute as cute

from ..schema.enums import PartitionKind


@dataclass(
    frozen=True
)  # frozen: the DSL reads a frozen dataclass inside its regions instead of carrying it
class WorkPartition:
    kind: PartitionKind

    @cute.jit
    def static_units(self, ncl, m_tiles, NB):
        """BAND_STATIC_TILES: the units each cluster owns statically (whole m-tiles)."""
        return NB * (m_tiles // ncl)

    @cute.jit
    def range(self, cid, ncl, total, m_tiles, NB):
        if cutlass.const_expr(self.kind is PartitionKind.BAND_STATIC_TILES):
            bm = m_tiles // ncl
            t_beg = cid * NB * bm
            t_end = t_beg + NB * bm
        elif cutlass.const_expr(
            self.kind
            in (PartitionKind.CONTIGUOUS_LPT, PartitionKind.CONTIGUOUS_LPT_NB4_P1)
        ):
            q_units = total // ncl
            r_units = total - q_units * ncl
            t_beg = cid * q_units + cutlass.min(cid, r_units)
            t_end = (cid + 1) * q_units + cutlass.min(cid + 1, r_units)
            if cutlass.const_expr(self.kind is PartitionKind.CONTIGUOUS_LPT_NB4_P1):
                if (q_units == 2) & (r_units % 2 == 0) & (r_units <= m_tiles):
                    h_units = r_units // 2
                    if cid < r_units:
                        t_beg = 8 * (cid // 2) + 5 * (cid % 2)
                        t_end = t_beg + 3
                    elif cid < r_units + h_units:
                        t_beg = 8 * (cid - r_units) + 3
                        t_end = t_beg + 2
                    else:
                        t_beg = 4 * r_units + 2 * (cid - r_units - h_units)
                        t_end = t_beg + 2
        else:
            t_beg = (cid * total) // ncl
            t_end = ((cid + 1) * total) // ncl
            if cutlass.const_expr(self.kind is PartitionKind.TWO_UNIT_PAIRING):
                k2 = total - ncl
                if k2 > 0:
                    if k2 <= ncl:
                        if cid < k2:
                            t_beg = NB * cid
                            t_end = t_beg + NB
                        else:
                            t_beg = NB * k2 + (cid - k2)
                            t_end = t_beg + 1
        return t_beg, t_end
