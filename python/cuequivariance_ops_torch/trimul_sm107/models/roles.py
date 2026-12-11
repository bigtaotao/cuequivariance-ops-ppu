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


"""`RoleTable`: warp roles in warp-index order -- each role owns the next `warps` warps of the block, so the table's
order is the kernel's warp numbering (the dispatch branches may test the roles in any order) -- with their register
budgets (the resource model; no DSL)."""

from dataclasses import dataclass

from ..schema.resources import SM107

WARP = 32
SETMAXNREG_POOL = (
    SM107.register_file // WARP
)  # 2048: warps x registers per thread over the pool


@dataclass(frozen=True)
class Role:
    name: str
    warps: int
    regs: int = 0  # setmaxnreg budget; 0 = the launch budget (no split)


@dataclass(frozen=True)
class RoleTable:
    roles: tuple
    epi_warps: int
    pins_launch_budget: bool = False  # min_blocks_per_mp = 1: the launch pins SM107.register_file / threads registers per thread

    @property
    def warps(self):
        return sum(r.warps for r in self.roles)

    def offset(self, name):
        """The first warp index of role `name`."""
        first = 0
        for r in self.roles:
            if r.name == name:
                return first
            first += r.warps
        raise KeyError(name)

    @property
    def threads(self):
        return WARP * self.warps

    @property
    def tmem_barrier_threads(self):
        return WARP * (
            self.epi_warps + 1
        )  # epilogue warps + the MMA warp retrieve the TMEM pointer together

    @property
    def epi_barrier_threads(self):
        return WARP * self.epi_warps

    @property
    def launch_regs(self):
        """Per-thread register budget of a pinned launch (65536 / threads at the 8-register allocation granularity): 128 at 512 threads, 96 at 640."""
        return (
            (SM107.register_file // self.threads) // 8 * 8
            if self.pins_launch_budget
            else 0
        )

    @property
    def uses_setmaxnreg(self):
        return any(r.regs for r in self.roles)

    def check(self):
        if self.uses_setmaxnreg:
            pool = sum(r.warps * r.regs for r in self.roles)
            if pool > SETMAXNREG_POOL:
                raise ValueError(
                    f"setmaxnreg split {pool} exceeds the {SETMAXNREG_POOL} pool"
                )
            if self.launch_regs * self.threads > SM107.register_file:
                raise ValueError("launch budget exceeds the register file")
            if max(r.regs for r in self.roles) > 255 or self.launch_regs <= 0:
                raise ValueError("setmaxnreg split needs a pinned launch budget")
        return True
