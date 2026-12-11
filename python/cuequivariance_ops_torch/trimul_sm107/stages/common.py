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


"""Shared plumbing of the kernel classes: the model's values under the names the kernel bodies read."""


def model_attributes(*names):
    """Install read-only properties forwarding `self.<name>` to `self.model.<name>`: derived on access, never copied."""

    def install(cls):
        for name in names:
            setattr(cls, name, property(lambda self, _n=name: getattr(self.model, _n)))
        return cls

    return install
