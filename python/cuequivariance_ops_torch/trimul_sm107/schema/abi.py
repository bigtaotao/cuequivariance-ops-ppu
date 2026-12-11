# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""The forward entry's ABI vocabulary, DSL-free, one owner: the stage order, the entry's tensor arguments in declaration
order (the fifteen runtime tensors, then the two workspaces), the weight matrices and the declared byte alignments.  The
compile-time entry (`forward.ForwardArgs`), the native launch plan (`backends.cubin`, the generator, the renderer's table)
read these names here; the C++ table pins their counts (kStageCount, kTensorCount)."""

STAGE_NAMES = ("fold", "proj", "con", "out")  # the forward's stage order
RUNTIME_TENSOR_NAMES = (  # the fifteen tensors a call passes, in the entry's declaration order
    "x",
    "mask",
    "norm_in_weight",
    "norm_in_bias",
    "p_in_weight",
    "g_in_weight",
    "norm_out_weight",
    "norm_out_bias",
    "p_out_weight",
    "g_out_weight",
    "p_in_bias",
    "g_in_bias",
    "p_out_bias",
    "g_out_bias",
    "out",
)
WORKSPACE_NAMES = (
    "wsb",
    "wsf",
)  # the bf16 and f32 workspaces, pointer arguments after the tensors
TENSOR_NAMES = (
    RUNTIME_TENSOR_NAMES + WORKSPACE_NAMES
)  # the entry's seventeen tensor-shaped or pointer arguments
WEIGHT_MATRICES = ("p_in_weight", "g_in_weight", "p_out_weight", "g_out_weight")
ALIGN = {
    "mask": 2
}  # declared byte alignment of the runtime tensors; every other tensor DEFAULT_ALIGN
DEFAULT_ALIGN = 16
