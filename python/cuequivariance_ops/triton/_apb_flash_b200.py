# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
#

"""B200-specific launch-policy helpers for the APB Triton kernels.

These policies are intentionally separate from the shared kernels because their
crossover thresholds were measured on B200 and must not be transferred to another
SM100-family GPU without target-specific validation.
"""

_PAIR_BR = 32
_PAIR_SUFFSTATS_MIN_ROWS = 294_912

# Follow up by moving APB device configuration helpers into a shared,
# extensible policy before adding more architecture-specific variants.


def _b200_fwd_attn_warps(programs: int, useful_head_work: int, sm_count: int) -> int:
    """Apply measured B200 grid/work crossovers for the two-warp schedule."""
    enough_grid = 4 * programs >= 3 * sm_count
    enough_work = useful_head_work >= 12_288
    return 2 if enough_grid and enough_work else 4


def _b200_dq_warps(programs: int, block_d: int, channels: int, sm_count: int) -> int:
    """Apply measured B200 program-per-SM crossovers by padded-D regime."""
    if block_d == 32:
        numerator, denominator = (5, 4) if channels >= 384 else (17, 10)
    elif block_d in (16, 64):
        numerator, denominator = 17, 5
    else:
        return 4
    return 2 if denominator * programs >= numerator * sm_count else 4


def _b200_pair_waves(pair_rows: int, pair_num_warps: int, sm_count: int) -> int:
    """Add a grid wave when four-warp CTAs otherwise own long row loops."""
    long_row_loops = pair_rows >= 32 * _PAIR_BR * sm_count
    return 2 if pair_num_warps == 4 and long_row_loops else 1


def _b200_use_midseq_stack(
    B: int, H: int, block_d: int, N: int, use_dkdv_bn128: bool
) -> bool:
    """Select the measured deeper B200 dQ/dK/dV pipeline at mid sequence."""
    attention_planes = B * H
    midseq_limit = 576 if block_d == 128 else (640 if attention_planes >= 12 else 768)
    supported_pressure = (B == 1 and block_d <= 128) or (
        B > 1 and H >= 4 and block_d == 32 and attention_planes <= 16
    )
    return supported_pressure and 512 <= N < midseq_limit and not use_dkdv_bn128


def _use_pair_sufficient_stats(
    capability: tuple[int, int], heads: int, block_heads: int, pair_rows: int
) -> bool:
    """Use the lower-pressure reduction only for a full head tile with enough work."""
    return (
        capability == (10, 0)
        and heads == block_heads == 16
        and pair_rows >= _PAIR_SUFFSTATS_MIN_ROWS
    )
