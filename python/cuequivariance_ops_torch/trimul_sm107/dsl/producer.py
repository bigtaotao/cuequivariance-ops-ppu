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


"""The TMA producer's loads: one recorded bulk load of an operand tile into a pipeline stage, completing on the stage's
barrier, multicast to the CTA pair when the kernel gives a mask (None: this CTA alone).  Every load is recorded for the
PDL census (`global_access.tma_load`: operand, role, position against the role's wait) at the kernel's own call site."""

from dataclasses import dataclass

import cutlass.cute as cute
from cutlass.cutlass_dsl import dsl_user_op

from . import global_access


@dataclass(
    frozen=True
)  # frozen: the DSL reads a frozen dataclass inside its regions instead of carrying it
class TmaProducer:
    role: str

    @dsl_user_op
    def load(self, operand, atom, src, dst, barrier, mcast_mask, *, loc=None, ip=None):
        recorded = global_access.tma_load(self.role, operand, atom)
        if mcast_mask is None:
            cute.copy(recorded, src, dst, tma_bar_ptr=barrier, loc=loc, ip=ip)
        else:
            cute.copy(
                recorded,
                src,
                dst,
                tma_bar_ptr=barrier,
                mcast_mask=mcast_mask,
                loc=loc,
                ip=ip,
            )
