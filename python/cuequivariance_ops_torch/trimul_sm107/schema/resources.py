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


"""Hardware facts of the compile target and the policy budgets the rows inherit, as data with provenance (no DSL)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Sm107Arch:
    compile_target: str = "sm_107a"  # the --gpu-arch target (measured)
    dsl_capability: str = "sm_107"  # the DSL's capability key for alloc_tmem / dealloc_tmem and the capacity maps
    smem_optin_max: int = 232448  # CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN on the CC 10.7 device of record
    smem_per_sm: int = 233472
    smem_reserved_per_block: int = 1024
    smem_oversized_max: int = 334848  # CU_DEVICE_ATTRIBUTE_MAX_OVERSIZED_SHARED_MEMORY_PER_BLOCK; SMEM_CAPACITY_MAP["sm_107"]
    static_smem: int = 1024  # the kernels' static shared allocation, every kernel of every key (the reference SASS dumps: SHARED:1024)
    l1_under_oversized: int = 8 * 1024  # cudaSharedMemoryMode 3 limits L1 to 8 KiB
    tmem_columns_max: int = 576  # exclusive allocation above 512 (DSL tmem.py)
    tmem_columns_shared_max: int = (
        512  # non-exclusive allocations: powers of two up to 512
    )
    tmem_columns_min: int = 32
    register_file: int = 65536  # per SM; setmaxnreg by whole warpgroups
    cta_pair: tuple = (2, 1, 1)
    # the device of record of the shipped evidence and the generator's oracle runs (the frozen SM-count oracle): a
    # product value, not an arch fact; run-time grids read the device and plan_id carries no device term
    SM_COUNT_OF_RECORD: int = 212

    @property
    def smem_dynamic_max(self):
        return (
            self.smem_optin_max - self.static_smem
        )  # 231424: the non-oversized dynamic limit

    @property
    def smem_oversized_dynamic_max(self):
        # 333824: attr 150 caps the TOTAL static + dynamic allocation (measured: a 1024-B static kernel launches at
        # 333824, fails at +128 and at 334848)
        return self.smem_oversized_max - self.static_smem


SM107 = Sm107Arch()


@dataclass(frozen=True)
class Policy:
    """Budgets and inherited selection heuristics (the policy budgets): pinned literals, never recomputed from the extents."""

    streamed_ring_budget: int = (
        222 * 1024
    )  # FusedGemm / OutGemmAR stage budget (sm100 export)
    contraction_ring_kib: int = (
        220  # Contract ring, STANDARD depth (measured on the reference kernel)
    )
    contraction_deep_ring_kib: int = (
        320  # Contract ring, DEEP depth (measured on the reference kernel)
    )
    resident_x_smem_budget: int = (
        316 * 1024
    )  # ProjGemmAR: 8 W stages next to 3 staging buffers per group (measured on the reference kernel)
    resident_x_half_slot_smem_budget: int = (
        326 * 1024
    )  # ProjGemmAR, half-slot ring with one x buffer: 16 W half-slots of 8 KiB (measured on the width campaign's [512, 512] kernel)
    out_oversized_ring_budget: int = (
        316 * 1024
    )  # OutGemmAR ring in the oversized opt-in: 16 stages at C = 384 (measured: output kernel -8..15 % at S512-S1024)
    band_residency_bound: int = (
        334848 - 2048
    )  # OutGemmAR band: resident weights within the oversized capacity minus 2 KiB (measured)
    # inherited selection heuristics (sm100 export): preferences among legal candidates, never measured on CC 10.7
    use_par_budget: int = (
        112 * 1024
    )  # resident-x projection preferred when C*256 + 2*NBp*NT*4 fits
    use_ar_budget: int = 160 * 1024  # resident-A output preferred when (C + D)*256 fits
    epi_bufs_threshold: int = (
        128 * 1024
    )  # OutGemmAR EB = 1 when (C + D)*256 exceeds it, else 2
    two_cta_min_c: int = 256  # cta_group TWO for C >= 256 ...
    two_cta_c32: int = (
        32  # ... and for C == 32 (the sm100 export's measured preference)
    )

    def cta_group(self, C):
        from .enums import CtaGroup

        return (
            CtaGroup.TWO
            if C >= self.two_cta_min_c or C == self.two_cta_c32
            else CtaGroup.ONE
        )


POLICY = Policy()
