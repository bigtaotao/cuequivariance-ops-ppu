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


"""KIND -> kernel class: the DSL instances of a resolved plan (resolution sequence row 11).  `proj` / `con` / `out` hold
every compiled candidate in the plan's order; the entry launches the index `admission.admit_plan` selected."""

from dataclasses import dataclass

from .schema.enums import OutputKind, ProjectionKind
from .stages.contraction import Contract
from .stages.output_gemm import OutGemmAR, OutGemmStreamed, OutGemmWT
from .stages.output_rp import OutGemmRP
from .stages.projection import ProjGemmAR, ProjGemmStreamed
from .stages.projection_g import ProjGemmARG
from .stages.projection_ws import ProjGemmWS
from .stages.weight_fold import WFold

PROJECTION = {
    ProjectionKind.RESIDENT_X_TMEM: ProjGemmAR,
    ProjectionKind.RESIDENT_X_TMEM_G: ProjGemmARG,
    ProjectionKind.WEIGHT_STATIONARY: ProjGemmWS,
    ProjectionKind.STREAMED: ProjGemmStreamed,
}
OUTPUT = {
    OutputKind.RESIDENT_A: OutGemmAR,
    OutputKind.WEIGHT_STATIONARY: OutGemmWT,
    OutputKind.RESIDENT_PROD: OutGemmRP,
    OutputKind.STREAMED: OutGemmStreamed,
}


@dataclass(frozen=True)
class StageInstances:
    fold: object
    proj: tuple
    con: tuple
    out: tuple


def build(plan):
    fold = WFold(plan.fold.row, plan.fold.model)
    proj = tuple(PROJECTION[i.row.kind](i.row, i.model) for i in plan.projection)
    con = tuple(Contract(i.row, i.model) for i in plan.contraction)
    out = tuple(OUTPUT[i.row.kind](i.row, i.model) for i in plan.output)
    return StageInstances(fold, proj, con, out)
