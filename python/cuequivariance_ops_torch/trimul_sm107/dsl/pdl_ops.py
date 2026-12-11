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


"""Programmatic dependent launch: the one escape hatch and the two device-side controls, each recorded with the warp
role(s) it belongs to (the PDL specification); under the OFF policy nothing is emitted and nothing recorded."""

import cutlass.cute as cute
from cutlass.cutlass_dsl import dsl_user_op

from . import emission

PDL_ENABLED = True  # escape hatch: False launches without PDL and emits no griddepcontrol instruction


@dsl_user_op
def wait(role, *, loc=None, ip=None):
    # griddepcontrol.wait: the previous grid has completed and its memory is visible
    if PDL_ENABLED:
        emission.record("wait", role, "")
        cute.arch.griddepcontrol_wait(loc=loc, ip=ip)


@dsl_user_op
def trigger(role, *, loc=None, ip=None):
    # griddepcontrol.launch_dependents: the dependent grid may become resident from here on
    if PDL_ENABLED:
        emission.record("trigger", role, "")
        cute.arch.griddepcontrol_launch_dependents(loc=loc, ip=ip)
