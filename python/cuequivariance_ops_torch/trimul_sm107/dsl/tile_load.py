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


"""EpilogueTileLoad: how the epilogue warps read a 128 x 32 accumulator subtile out of tensor memory.
LANE_ROW_32x32: tcgen05.ld 32x32b x32, one accumulator row per lane (warp w owns TMEM lanes 32 (w % 4) ..).
DATAPATH16_128x32: the 16-datapath load op the DSL derives from the MMA tile for a bf16 column-major store, two rows x
column pairs per thread, feeding a transposing stmatrix into a staging tile.
The loader builds the tiled TMEM copy of a kind; the thread slices, fragments and copies stay with the kernel."""

from dataclasses import dataclass

import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import BFloat16, Float32
from cutlass.cute.nvgpu import tcgen05

from ..schema.enums import EpilogueTileLoad

SUBTILE = (128, 32)  # accumulator rows x columns per epilogue subtile


def subtiles(acc):
    """One accumulator's 128 x 32 column subtiles."""
    return cute.flat_divide(acc[((None, None), 0, 0)], SUBTILE)


def coords(columns):
    """The (row, column) identity of a 128 x `columns` accumulator, in subtiles."""
    return cute.flat_divide(cute.make_identity_tensor((128, columns)), SUBTILE)


@dataclass(frozen=True)
class EpilogueTileLoader:
    kind: EpilogueTileLoad

    def tiled(self, acc_subtiles, mma_tile):
        """The tiled TMEM -> register copy over one subtile; `mma_tile` = (128, N, BK) selects the 16-datapath op."""
        if self.kind is EpilogueTileLoad.LANE_ROW_32x32:
            atom = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition.x32, tcgen05.Pack.NONE), Float32
            )
        else:
            atom = sm100_utils.get_tmem_load_op(
                mma_tile, utils.LayoutEnum.COL_MAJOR, BFloat16, Float32, SUBTILE, True
            )
        return tcgen05.make_tmem_copy(atom, acc_subtiles[(None, None, 0, 0)])
