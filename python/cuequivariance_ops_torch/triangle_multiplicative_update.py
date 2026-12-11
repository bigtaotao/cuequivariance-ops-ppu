# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
import logging
import math
import numbers
import os
from typing import Optional

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]
import torch
try:
    from scipy.stats import truncnorm
except ImportError:
    truncnorm = None  # type: ignore[assignment]
from torch.fx.experimental.symbolic_shapes import has_static_value

from cuequivariance_ops.triton.utils import Precision
from cuequivariance_ops_torch.utils import (
    env_flag,
    is_in_export_mode,
    warn_eager_only,
)

from .fused_layer_norm_torch import layer_norm_transpose, layer_norm_transpose_into
from .gated_gemm_torch import (
    fused_sigmoid_gated_dual_gemm,
    fused_sigmoid_gated_dual_gemm_dual_x,
    fused_sigmoid_gated_dual_gemm_mxfp8,
)
from .triangle_mxfp8_einsum_torch import (
    triangle_mxfp8_einsum,
    triangle_mxfp8_select_backend,
)
from .trimul_a1_projection_vjp import warmup_a1_projection_vjp
from .trimul_cutedsl_torch import TriangleMultiplicativeUpdateInferenceRoute
from .trimul_cutedsl_torch import extension_available as _trimul_extension_available
from .trimul_cutedsl_torch import sm90_device as _sm90_device
from .trimul_cutedsl_training_split_torch import (
    a5_projection_available as _a5_projection_available,
)
from .trimul_cutedsl_training_split_torch import (
    trimul_cutedsl_projection_training_split_parameters_no_logits,
)
from .trimul_cutedsl_training_split_torch import (
    warmup as warmup_trimul_dual_projection,
)
from .trimul_cutedsl_x0x1_tail_torch import (
    cell_supported as _output_tail_cell_supported,
)
from .trimul_cutedsl_x0x1_tail_torch import trimul_cutedsl_x0x1_output_tail
from .trimul_cutedsl_x0x1_training_torch import (
    trimul_cutedsl_x0x1_training_output_tail,
)
from .trimul_cutedsl_x0x1_training_torch import (
    x0x1_training_tail_admitted as trimul_cutedsl_x0x1_training_tail_admitted,
)
from .trimul_kf_inference_torch import cell_supported as _persistent_cell_supported
from .trimul_kf_inference_torch import padded_rows as _persistent_padded_rows
from .trimul_kf_inference_torch import trimul_kf_inference_projection
from .trimul_ln1_vjp import (
    ln1_backward_anchor,
    ln1_vjp_admitted,
    ln1_vjp_takes_direction,
    warmup_ln1_vjp,
)
from .trimul_output_tail_blackwell_torch import (
    cell_supported as trimul_output_tail_cell_supported,
)
from .trimul_output_tail_blackwell_torch import (
    device_capability as trimul_blackwell_capability,
)
from .trimul_output_tail_blackwell_torch import (
    owner_available as trimul_output_tail_owner_available,
)
from .trimul_output_tail_blackwell_torch import (
    route_supported as trimul_output_tail_route_supported,
)
from .trimul_output_tail_blackwell_torch import trimul_output_tail_blackwell
from .trimul_post_a5_contract_ln2 import (
    ln2_vjp_available as _ln2_vjp_available,
)
from .trimul_post_a5_contract_ln2 import (
    post_a5_contract_ln2_backward_anchor,
    warmup_post_a5_contract_ln2,
)
from .trimul_sm100_inference_torch import (
    TARGET_CAPABILITIES as _SM100_PROJECTION_CAPABILITIES,
)
from .trimul_sm100_inference_torch import (
    capability_owned as trimul_sm100_inference_capability_owned,
)
from .trimul_sm100_inference_torch import (
    cell_supported as trimul_sm100_inference_cell_supported,
)
from .trimul_sm100_inference_torch import (
    extension_available as trimul_sm100_inference_extension_available,
)
from .trimul_sm100_inference_torch import (
    route_supported as trimul_sm100_inference_route_supported,
)
from .trimul_sm100_inference_torch import trimul_sm100_inference_projection
from .trimul_sm100_inference_torch import (
    width_supported as trimul_sm100_inference_width_supported,
)
from .trimul_sm107_inference_torch import (
    PreLaunchError as TrimulSm107PreLaunchError,
)
from .trimul_sm107_inference_torch import (
    cell_supported as trimul_sm107_inference_cell_supported,
)
from .trimul_sm107_inference_torch import (
    mask_admitted as trimul_sm107_inference_mask_admitted,
)
from .trimul_sm107_inference_torch import (
    route_supported as trimul_sm107_inference_route_supported,
)
from .trimul_sm107_inference_torch import (
    sm107_device as trimul_sm107_inference_device,
)
from .trimul_sm107_inference_torch import trimul_sm107_inference
from .trimul_sm120_projection_triton import (
    cell_supported as trimul_sm120_projection_cell_supported,
)
from .trimul_sm120_projection_triton import (
    kernel_available as trimul_sm120_projection_kernel_available,
)
from .trimul_sm120_projection_triton import (
    route_supported as trimul_sm120_projection_route_supported,
)
from .trimul_sm120_projection_triton import trimul_sm120_inference_projection
from .trimul_sm120_projection_triton import (
    width_supported as trimul_sm120_projection_width_supported,
)

CUEQ_TRIMUL_FALLBACK_THRESHOLD: int = int(
    os.getenv("CUEQ_TRIMUL_FALLBACK_THRESHOLD", "100")
)
# Frozen Kernel Factory TriMul kernels (everything in kf_trimul/, imported only by
# the hook in triangle_multiplicative_update), switched by CUEQ_TRIMUL_KF_CAMPAIGN (read
# once, at import):
# - unset, "auto", or any "on" spelling (1/true/on/yes): auto. A BF16 call (the pair
#   AND the parameters BF16, or precision='bfloat16'; FP32 under BF16 autocast and the
#   AMP default -- a BF16 pair with FP32 parameters -- keep the existing route, BIO-1329)
#   on one of its slot's exact campaign cells runs KF (the training route when grad is
#   enabled); every other call keeps its existing route.
# - any "off" spelling (0/false/off/no): KF disabled.
# - "force" only: forced KF inference on a GPU with a registered kernel for BF16
#   grad-free calls; raises on such a call it cannot run. Non-BF16 and grad-enabled
#   calls keep the existing route even forced (tests and benchmarks; never a production
#   setting).
# The module attribute holds 0 (off), KF_CAMPAIGN_FORCED or KF_CAMPAIGN_AUTO.
KF_CAMPAIGN_AUTO = 2
KF_CAMPAIGN_FORCED = 1  # kf_trimul.inference_op.FORCED


def _kf_campaign_flag(value: str | None) -> int:
    """CUEQ_TRIMUL_KF_CAMPAIGN's value -> 0 (off), KF_CAMPAIGN_FORCED or KF_CAMPAIGN_AUTO."""
    if value is None:
        return KF_CAMPAIGN_AUTO
    spelled = value.strip().lower()
    if spelled == "force":
        return KF_CAMPAIGN_FORCED
    if spelled in ("0", "false", "off", "no"):
        return 0
    if spelled not in ("auto", "1", "true", "on", "yes"):
        # a typo in an operator-facing switch leaves the default route, never fails import
        warn_eager_only(
            f"cuequivariance: CUEQ_TRIMUL_KF_CAMPAIGN={value!r} is not one of auto, "
            "0/1, true/false, on/off, yes/no or force; using auto",
            stacklevel=2,
        )
    # "1"/"true"/"on"/"yes" mean "enable": the default auto mode, never forced
    return KF_CAMPAIGN_AUTO


CUEQ_TRIMUL_KF_CAMPAIGN: int = _kf_campaign_flag(os.getenv("CUEQ_TRIMUL_KF_CAMPAIGN"))
# Switch for the SM90 inference owners and the measured BF16 no-owner policy:
# Ch256/Cz256..512 on every architecture, in inference and training. Compiled
# calls use the reference formula; eager calls do so below the rows floor.
# 0 restores the prior route-selection rule: generic, except the reference for
# eager ``S <= CUEQ_TRIMUL_FALLBACK_THRESHOLD``. It does not restore historical
# bitwise results: the reference now honors eps and casts weights to pair dtype.
CUEQ_TRIMUL_SM90_CUTEDSL_INFERENCE_KF: int = env_flag(
    "CUEQ_TRIMUL_SM90_CUTEDSL_INFERENCE_KF", 1
)

# Rows a (12, 0) projection owner needs when it runs without the output tail
# (see _blackwell_stage_owners).
_SM120_PROJECTION_ALONE_ROWS = 1 << 16
# The one A/B switch of the Blackwell (exact (10, 0) / (10, 3) / (12, 0)) inference route:
# 0 disables the embedded owners (SM100 projection, both output tails, the
# SM120 fused projection). Restoring the pre-stack generic dispatch also needs
# CUEQ_TRIMUL_SM90_CUTEDSL_INFERENCE_KF=0. The
# cells no owner admits run the path of :func:`_no_owner_path` (the compiled
# reference formula under torch.compile), which has its own switch. Both public
# predicates and the dispatcher read this same constant, so
# admission and execution cannot disagree about the switch.
CUEQ_TRIMUL_BLACKWELL_INFERENCE: int = env_flag("CUEQ_TRIMUL_BLACKWELL_INFERENCE", 1)
# The one A/B switch of the SM90 training route (1 = on): it governs every owner
# the route carries -- the dual input projection, the projection VJP, the
# contraction + LayerNorm2 VJP, the input-LayerNorm VJP and the x0x1 training
# tail. 0 keeps every grad-enabled call on the compiler-visible formula. The
# per-owner ablations live in the lane reports, not in switches.
CUEQ_TRIMUL_SM90_CUTEDSL_TRAINING_SPLIT: int = env_flag(
    "CUEQ_TRIMUL_SM90_CUTEDSL_TRAINING_SPLIT", 1
)
# Closed-form admission region of the SM90 training owner (see the docstring of
# triangle_multiplicative_update_training_shape_is_supported for the evidence).
SM90_TRAINING_PAIR_WIDTH = 384
SM90_TRAINING_HIDDEN = 256
# Kernel ABI: the projection VJP reduces bias partials over 128-row tiles and the
# dual projection stores whole 128-row TMA boxes, so S must be a multiple of 128.
SM90_TRAINING_SEQUENCE_TILE = 128
# Launch envelope of the three kernels: the projection VJP walks the pair as a
# (channel, B*(S/8)*(S/128)) grid and gridDim.y is limited to 65535, so a cell has
# at most 65535 * 1024 pair rows (B1 up to S8064, B4 up to S3968, B16 up to S1920 at
# S % 128 == 0); rows are 32-bit indexed (rows < 2**31 follows). No kernel reads S or
# B otherwise: the pair tensors, not the kernels, bound the cell on a board (B1/S1152
# is the largest training cell a 141 GB H200 holds at checkpointing=low).
SM90_TRAINING_MAX_ROWS = 65535 * 1024
# No batch term of its own: the contraction + LayerNorm-2 VJP launcher
# (``cpp/trimul_cutedsl/post_a5_contract_ln2_sm90/launcher.cpp``) addresses one
# (channel, batch) slice per gridDim.z index and launches its fused GEMM in pieces
# of at most 65535 slices (one launch up to B == 255, two up to B == 511, ...), so
# its only bound is the 32-bit row index, inside the row envelope above.
# Pair-row floor: 2**17 rows.  Every measured cell from 2**18 rows (B16/S128,
# B4/S256, B1/S512) beats the compiler-visible formula by >= 17%; the
# 2**17..2**18 band (B2/S256 = 131,072 rows = the floor, B1/S384 = 147,456 rows
# = RFD4's production training geometry) is measured in the MR body ("Training
# floor 2**17", lane LAGUERRE); smaller cells are unmeasured and stay on the
# formula.  The hero cell B4/S384 has 589,824 rows.
SM90_TRAINING_MIN_ROWS = 1 << 17
# Cells (device index, B, S, Cz, Ch) whose three kernels were JIT-compiled, by
# prepare_triangle_multiplicative_update_training or lazily by the first traced
# call of triangle_multiplicative_update_split_parameters; read as a trace-time
# constant.  Cells whose preparation failed are remembered too, so a broken
# runtime is reported once and every later call takes the formula directly.
_LOGGER = logging.getLogger(__name__)
_PREPARED_TRAINING_CELLS: set[tuple[int, int, int, int, int]] = set()
_DECLINED_TRAINING_CELLS: set[tuple[int, int, int, int, int]] = set()
# Cells whose dual projection was JIT-compiled by
# prepare_triangle_multiplicative_update_inference_projection (no-grad route).
_PREPARED_INFERENCE_A5_CELLS: set[tuple[int, int, int, int, int]] = set()

# Eager BF16 calls no owner takes: the generic Triton route from this many
# pair rows (``B * S * S``), the reference formula below it. The generic route
# is a fixed chain of five fused kernels whose dispatch cost is repaid only
# above this floor. Measured eager generic / eager formula at Cz 256 and 384 on
# L40S, A100 and H200 (jobs 4171480 / 4171482 / 4171481), inference: 4096 rows
# 0.65-0.71x, 16384 rows 0.72-1.12x (board- and width-dependent), 36864 rows
# 1.24-2.1x, >= 65536 rows 1.6-3.7x; training (fwd + bwd, jobs 4171916 /
# 4171481): 4096 rows 0.85-0.92x, 16384 rows 0.77-1.10x, 36864 rows 1.79x,
# >= 65536 rows 1.6-2.1x. 2**15 is the first power of two above which the
# generic route wins on every board in both modes.
_EAGER_REFERENCE_ROWS = 1 << 15
# Widths the no-owner policy was measured on (L40S, A100, H200 jobs 4171480 /
# 4171482 / 4171481 / 4171916 / 4172623): hidden width 256 with pair widths 256,
# 384 and 512 (the band between them is admitted). Other widths -- notably the
# square 128/128 geometry -- keep the pre-stack rule until measured.
_REFERENCE_C_HIDDEN = 256
_REFERENCE_PAIR_WIDTH_MIN = 256
_REFERENCE_PAIR_WIDTH_MAX = 512

TRIMUL_PRECISION_MXFP8 = Precision.MXFP8.value
TRIMUL_PRECISION_BFLOAT16 = Precision.BFLOAT16.value

# Domain of the SM90 inference route (H200 and H100-NVL, CC 9.0): the widths
# the kernels are compiled for and the row count the kernels' 32-bit ABI can
# address (rows = B*S*S enter the persistent kernel as ``int M`` and the CuTeDSL
# CUBINs as Int32 TMA coordinates; no kernel reads S or B). There is no batch
# ceiling, no sequence floor and no sequence ceiling: the owners' row floor
# decides, measured on H200 at 1500 MHz up to B2048/S64, B1024/S128,
# B256/S256, B64/S384, B64/S512 and, above S1024, at B1/S1536, B2/S1536,
# B1/S2048, B2/S2048, B1/S3072 and B1/S4096 (the owners' per-row cost is flat
# from 2**18 rows; the pair tensors, not the kernels, bound S on a board).
_SM90_PAIR_WIDTH = 384
_SM90_C_HIDDEN = 256
_SM90_ROWS_MAX = 1 << 31


def _reference_weights(
    norm_in_weight,
    norm_in_bias,
    p_in_weight,
    p_in_bias,
    g_in_weight,
    g_in_bias,
    norm_out_weight,
    norm_out_bias,
    p_out_weight,
    p_out_bias,
    g_out_weight,
    g_out_bias,
) -> dict:
    """Collect the reference implementation's keyword weights.

    Optional biases are included only when provided, matching the reference
    implementation's ``weights.get(...)`` contract.
    """
    weights = {
        "norm_in_weight": norm_in_weight,
        "norm_in_bias": norm_in_bias,
        "p_in_weight": p_in_weight,
        "g_in_weight": g_in_weight,
        "norm_out_weight": norm_out_weight,
        "norm_out_bias": norm_out_bias,
        "p_out_weight": p_out_weight,
        "g_out_weight": g_out_weight,
    }
    if p_in_bias is not None:
        weights["p_in_bias"] = p_in_bias
    if g_in_bias is not None:
        weights["g_in_bias"] = g_in_bias
    if p_out_bias is not None:
        weights["p_out_bias"] = p_out_bias
    if g_out_bias is not None:
        weights["g_out_bias"] = g_out_bias
    return weights


def _input_projections(
    weights: dict,
) -> tuple[tuple[torch.Tensor, Optional[torch.Tensor]], ...]:
    """The four input projections ``(a_p, b_p, a_g, b_g)`` as ``(weight, bias)`` pairs.

    Given either as a module's separate leaves (``a_p_weight`` ... ``b_g_bias``)
    or as the public op's packed halves (``p_in_weight``/``g_in_weight`` with
    rows ``[a; b]``), whose row slices are views.
    """
    if "a_p_weight" in weights:
        return tuple(
            (weights[f"{name}_weight"], weights.get(f"{name}_bias"))
            for name in ("a_p", "b_p", "a_g", "b_g")
        )
    half = weights["p_in_weight"].shape[0] // 2

    def rows(tensor: Optional[torch.Tensor], index: int) -> Optional[torch.Tensor]:
        return None if tensor is None else tensor[index * half : (index + 1) * half]

    return tuple(
        (
            rows(weights[f"{kind}_in_weight"], index),
            rows(weights.get(f"{kind}_in_bias"), index),
        )
        for kind in ("p", "g")
        for index in (0, 1)
    )


def _contraction_operands(
    x_in: torch.Tensor,
    projections: tuple[tuple[torch.Tensor, Optional[torch.Tensor]], ...],
    mask: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """The two gated, masked projections ``a`` and ``b`` (``[B, S, S, c_hidden]`` each).

    Without autograd the four projections are concatenated into one GEMM
    (N = 4 * c_hidden) whose gate + mask epilogue the compiler fuses into one
    kernel. Under autograd ``a`` and ``b`` are produced separately, each from
    its own two projections, exactly as a module with four ``Linear`` leaves
    computes them: the compiler's partitioner turns the single projection into
    a saved BF16 pre-activation plus a slower fused backward gate kernel, and a
    shared ``[.., 2*c_hidden]`` gated tensor split into ``a`` and ``b`` keeps
    the compiler from fusing the contraction's operand padding (sequence
    lengths that are not multiples of 8) into the producers.
    """
    linear = torch.nn.functional.linear
    (a_p, a_p_bias), (b_p, b_p_bias), (a_g, a_g_bias), (b_g, b_g_bias) = projections
    if not torch.is_grad_enabled():
        weight = torch.cat((a_p, b_p, a_g, b_g), dim=0)
        biases = (a_p_bias, b_p_bias, a_g_bias, b_g_bias)
        if all(bias is None for bias in biases):
            bias = None
        else:
            bias = torch.cat(
                tuple(
                    torch.zeros(w.shape[0], dtype=w.dtype, device=w.device)
                    if b is None
                    else b
                    for w, b in zip((a_p, b_p, a_g, b_g), biases)
                ),
                dim=0,
            )
        values, gates = torch.chunk(linear(x_in, weight, bias), 2, dim=-1)
        gated = values * torch.sigmoid(gates)
        if mask is not None:
            # a wider mask (FP32 for a BF16 pair) must not promote the operands
            gated = gated * mask.unsqueeze(-1).to(gated.dtype)
        a, b = torch.chunk(gated, 2, dim=-1)
        return a, b
    a = linear(x_in, a_p, a_p_bias) * torch.sigmoid(linear(x_in, a_g, a_g_bias))
    b = linear(x_in, b_p, b_p_bias) * torch.sigmoid(linear(x_in, b_g, b_g_bias))
    if mask is not None:
        a = a * mask.unsqueeze(-1).to(a.dtype)
        b = b * mask.unsqueeze(-1).to(b.dtype)
    return a, b


def _reference_update(
    x_in: torch.Tensor,
    projections: tuple[tuple[torch.Tensor, Optional[torch.Tensor]], ...],
    mask: Optional[torch.Tensor],
    direction: str,
) -> torch.Tensor:
    """Gated projections and triangular contraction of the reference formula.

    The two contraction operands are materialized contiguously in the
    feature-major ``bmm`` layout: the compiler fuses that transposing copy into
    the gate kernel, whereas ``bmm`` on the permuted views copies each strided
    operand with its own unfusable kernel, in the forward and again in every
    backward GEMM. Returns the contracted update ``[B, S, S, c_hidden]``.
    """
    a, b = _contraction_operands(x_in, projections, mask)
    if direction == "outgoing":
        # x[i, j] = sum_k a[i, k] * b[j, k]
        left = a.permute(0, 3, 1, 2).contiguous()
        right = b.permute(0, 3, 2, 1).contiguous()
    else:
        # x[i, j] = sum_k a[k, i] * b[k, j]
        left = a.permute(0, 3, 2, 1).contiguous()
        right = b.permute(0, 3, 1, 2).contiguous()
    return torch.matmul(left, right).permute(0, 2, 3, 1)


def _tri_mul_torch(
    x: torch.Tensor,
    direction: str,
    mask: Optional[torch.Tensor],
    eps: float = 1e-5,
    **weights,
) -> torch.Tensor:
    """Compiler-visible PyTorch formula of the triangular multiplicative update.

    Every call no kernel owner admits runs this formula (eager or compiled,
    inference or training, on every architecture), so it is spelled the way a
    model's own module is: LayerNorm statistics in at least FP32, the input
    projections of :func:`_contraction_operands` with their fused gate + mask,
    contiguous contraction operands (see :func:`_reference_update`), and the
    output LayerNorm, projection and gate left to the compiler. The GEMMs run
    in the caller's (autocast) dtype. ``weights`` carries ``norm_in_weight``,
    ``norm_in_bias``, ``norm_out_weight``, ``norm_out_bias``, ``p_out_weight``,
    ``g_out_weight``, the optional ``p_out_bias``/``g_out_bias``, and the four
    input projections either as the public op's packed halves (``p_in_weight``,
    ``g_in_weight`` ``[2 * c_hidden, c_z]`` with rows ``[a; b]`` and their
    optional biases; see :func:`_reference_weights`) or as a module's separate
    leaves (``a_p_weight``, ``a_p_bias``, ``a_g_weight``, ``a_g_bias``,
    ``b_p_weight``, ``b_p_bias``, ``b_g_weight``, ``b_g_bias``), which keeps a
    module's autograd graph free of parameter concatenations.
    """
    # LayerNorm statistics in FP32 for the low-precision activations, and in
    # the activation's own precision when that is wider (FP64 oracles).
    statistics = torch.float64 if x.dtype == torch.float64 else torch.float32
    x_in = torch.nn.functional.layer_norm(
        x.to(statistics),
        x.shape[-1:],
        weight=weights["norm_in_weight"].to(statistics),
        bias=weights["norm_in_bias"].to(statistics),
        eps=eps,
    ).to(x.dtype)

    # The GEMMs run in the pair's dtype: parameters kept wider than the pair (FP32
    # leaves next to a BF16 pair without autocast) are cast once; under autocast
    # or with matching dtypes the casts are no-ops.
    def pair_dtype(tensor: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        return None if tensor is None else tensor.to(x.dtype)

    projections = tuple(
        (pair_dtype(weight), pair_dtype(bias))
        for weight, bias in _input_projections(weights)
    )
    update = _reference_update(x_in, projections, mask, direction)
    update = torch.nn.functional.layer_norm(
        update.to(statistics),
        update.shape[-1:],
        weight=weights["norm_out_weight"].to(statistics),
        bias=weights["norm_out_bias"].to(statistics),
        eps=eps,
    ).to(update.dtype)
    return torch.nn.functional.linear(
        update,
        pair_dtype(weights["p_out_weight"]),
        bias=pair_dtype(weights.get("p_out_bias")),
    ) * torch.sigmoid(
        torch.nn.functional.linear(
            x_in,
            pair_dtype(weights["g_out_weight"]),
            bias=pair_dtype(weights.get("g_out_bias")),
        )
    )


def _parse_precision(precision_input, p_in_weight=None, g_in_weight=None):
    """Parse precision input which can be a string or Precision enum."""
    if precision_input is None:
        return Precision.NONE.value
    if isinstance(precision_input, Precision):
        return precision_input.value
    if isinstance(precision_input, str):
        precision_str = precision_input.upper()
        if precision_str in {"NONE", "DEFAULT"}:
            precision = (
                Precision.NONE.value
                if precision_str == "NONE"
                else Precision.DEFAULT.value
            )
        elif precision_str == "IEEE":
            precision = Precision.IEEE.value
        elif precision_str in {"BF16", "BFLOAT16"}:
            precision = TRIMUL_PRECISION_BFLOAT16
        elif precision_str == "MXFP8":
            precision = TRIMUL_PRECISION_MXFP8
        else:
            raise ValueError(
                f"Invalid precision string: {precision_input}. Must be one of: None, default, none, ieee, bfloat16, mxfp8"
            )
    elif isinstance(precision_input, int):
        # Preserve the historical API where callers pass Precision enum values
        # after resolving them outside this wrapper.
        precision = precision_input
    else:
        raise ValueError(
            f"Invalid precision type: {type(precision_input)}. Must be string, int, or Precision"
        )

    return precision


def _cuda_device(device: torch.device | int | str) -> Optional[torch.device]:
    """Normalize public device metadata without allocating a tensor."""
    if type(device) is int:
        if device < 0:
            return None
        resolved = torch.device("cuda", device)
    elif isinstance(device, (str, torch.device)):
        resolved = torch.device(device)
    else:
        return None
    return resolved if resolved.type == "cuda" else None


def _sm90_device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def _training_device(device: torch.device | str | int) -> Optional[torch.device]:
    """Resolve a CUDA device with an explicit index, or None for non-CUDA input."""
    resolved = _cuda_device(device)
    if resolved is None:
        return None
    if resolved.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return resolved


@torch.compiler.assume_constant_result
def _training_cell_ready(
    device_index: int,
    batch: int,
    sequence: int,
    pair_width: int,
    c_hidden: int,
) -> bool:
    """Whether the SM90 training owner serves one static cell, preparing it on first use.

    Metadata only (five ints), so Dynamo evaluates it once per trace as a
    constant and never materializes tensors (a gate with tensor arguments
    would be evaluated on real tensors and leave phantom saved activations
    under a non-reentrant checkpoint).  The first admitted call of a cell
    JIT-compiles the three kernels, exactly what
    :func:`prepare_triangle_multiplicative_update_training` does eagerly; a
    preparation failure is reported once through the module logger (never
    ``warnings.warn``: under ``warnings.simplefilter("error")`` that would
    raise out of the routing decision), the cell is remembered as declined
    and the answer is False, so the caller runs the formula and nothing
    raises for routing, eagerly or at trace time.

    The decline is one-shot for the process by design, transient causes (an
    OOM while JIT-compiling under memory pressure) included: retrying would
    re-run a multi-second JIT inside a training step on every call, and a
    route that flips between owner and formula mid-run is not deterministic.
    Recovery is explicit: a later :func:`prepare_triangle_multiplicative_update_training`
    that succeeds registers the cell as prepared, which this gate consults
    first, so the cell is re-admitted without restarting the process.
    """
    cell = (
        int(device_index),
        int(batch),
        int(sequence),
        int(pair_width),
        int(c_hidden),
    )
    if cell in _PREPARED_TRAINING_CELLS:
        return True
    if cell in _DECLINED_TRAINING_CELLS:
        return False
    if not _sm90_training_shape_is_supported(
        batch, sequence, pair_width, c_hidden, torch.device("cuda", cell[0])
    ):
        return False
    try:
        _prepare_training_cell(*cell)
    except Exception as error:  # noqa: BLE001 - any JIT/launch failure keeps the formula
        _DECLINED_TRAINING_CELLS.add(cell)
        _LOGGER.warning(
            "cuequivariance: the SM90 TriMul training kernels could not be prepared "
            "for B%d/S%d/Cz%d/Ch%d on cuda:%d (%s: %s); this cell runs the PyTorch "
            "formula.",
            cell[1],
            cell[2],
            cell[3],
            cell[4],
            cell[0],
            type(error).__name__,
            error,
        )
        return False
    return True


@torch.compiler.assume_constant_result
def _inference_a5_projection_prepared(
    device_index: int,
    batch: int,
    sequence: int,
    pair_width: int,
    c_hidden: int,
) -> bool:
    """Whether the dual projection was JIT-compiled for this exact inference cell."""
    return (
        int(device_index),
        int(batch),
        int(sequence),
        int(pair_width),
        int(c_hidden),
    ) in _PREPARED_INFERENCE_A5_CELLS


def _sm90_inference_shape_owner(
    batch: int,
    sequence: int,
    pair_width: int,
    c_hidden: int,
    device: torch.device,
) -> Optional[str]:
    """The admission predicate of the SM90 no-grad inference route.

    Closed form on ``(B, S, Cz, Ch)`` plus the device's SM count, exact compute
    capability (9, 0) and the presence of the physical kernel; ``None`` fails
    closed to the non-kernel paths.

    Domain: ``Cz == 384``, ``Ch == 256``, ``B >= 1``, ``S >= 1`` and
    ``rows = B*S*S < 2**31`` (the kernels' int32 row ABI). Inside it, with
    ``floor = (3 if B == 1 else 6) * SMs * 128`` rows (the measured dispatch
    break-even of the owner; 50,688 / 101,376 rows on 132 SMs):

    * ``"persistent"``: ``rows >= floor`` on any row alignment (e.g. B1 from
      S226, B3 from S184, B4 from S160, B16 from S80, B28 from S64, up to
      B2048/S64). Rows that are not a multiple of 128 are padded to the next
      128-row tile inside the route (:func:`_tri_mul_sm90_cutedsl_kf_inference`),
      so the persistent projection (mask fused) and the fused output tail serve
      every admitted cell alike.
    * ``None``: every cell below the floor (under torch.compile the compiled
      reference serves it, eagerly the generic route) and every cell outside
      the domain (the generic route).
    """
    if not (
        pair_width == _SM90_PAIR_WIDTH
        and c_hidden == _SM90_C_HIDDEN
        and batch >= 1
        and sequence >= 1
        and batch * sequence * sequence < _SM90_ROWS_MAX
        and _sm90_device(device)
        and _trimul_extension_available("kf_inference_projection")
    ):
        return None
    if _persistent_cell_supported(batch, sequence, _sm90_device_index(device)):
        return "persistent"
    return None


def _sm90_bf16_autocast() -> bool:
    return (
        torch.is_autocast_enabled()
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
    )


def _bf16_call(x: torch.Tensor, c_hidden: int, precision: Optional[int]) -> bool:
    """Metadata-only boundary of the measured no-owner policy.

    A call at default precision (never export or scripting) on a CUDA
    ``[B, S, S, C]`` pair whose GEMMs run in BF16 (BF16 storage, or FP32 under
    BF16 autocast) at a measured width: ``c_hidden == 256`` and a pair width in
    ``[256, 512]``. Grad-agnostic: the compiled rule was measured for inference
    and for training (fwd + bwd), the eager rows floor in both modes as well
    (see :func:`_tri_mul_update`). Independent of the device's architecture and
    of the mask/bias layout: the reference formula accepts every combination
    the generic route accepts and casts the mask and the parameters to the pair
    dtype itself. Calls outside it (MXFP8 or IEEE precision, FP16, FP32 without
    autocast, other widths) keep the pre-stack rule.
    """
    if (
        torch._jit_internal.is_scripting()
        or is_in_export_mode()
        or precision not in (Precision.NONE.value, Precision.DEFAULT.value)
        or x.device.type != "cuda"
        or x.ndim != 4
        or c_hidden != _REFERENCE_C_HIDDEN
        or not (
            _REFERENCE_PAIR_WIDTH_MIN <= int(x.shape[3]) <= _REFERENCE_PAIR_WIDTH_MAX
        )
    ):
        return False
    if torch.is_autocast_enabled() and not _sm90_bf16_autocast():
        return False
    dtypes = (
        (torch.bfloat16, torch.float32) if _sm90_bf16_autocast() else (torch.bfloat16,)
    )
    return x.dtype in dtypes


def _no_owner_path(x: torch.Tensor, c_hidden: int, precision: Optional[int]) -> str:
    """The path of a call no kernel owner takes: ``"reference"`` or ``"generic"``.

    The one place that decides between the compiler-visible reference formula
    (:func:`_tri_mul_torch`) and the generic Triton route, so that widening an
    owner's admission never changes it. Measured policy (see the dispatcher):
    under torch.compile a BF16 default-precision call runs the reference (it
    compiles at or above the caller's own module, in inference and training);
    eagerly a BF16 call runs the reference below ``_EAGER_REFERENCE_ROWS`` pair
    rows and the generic route above (whose fused kernels, forward and backward,
    beat the unfused eager formula there); every other call -- MXFP8/IEEE, FP16,
    FP32 without autocast, or the single switch off -- keeps the pre-stack rule:
    the reference formula for eager sequences up to
    ``CUEQ_TRIMUL_FALLBACK_THRESHOLD``, the generic route otherwise. The mask's
    presence, dtype and the biases play no part: the reference formula accepts
    every layout the generic route accepts. Widths outside the measured band
    (hidden 256, pair 256..512) keep the pre-stack rule as well.
    """
    compiling = torch.compiler.is_compiling()
    if CUEQ_TRIMUL_SM90_CUTEDSL_INFERENCE_KF and _bf16_call(x, c_hidden, precision):
        if compiling:
            return "reference"
        rows = int(x.shape[0]) * int(x.shape[1]) * int(x.shape[2])
        return "reference" if rows < _EAGER_REFERENCE_ROWS else "generic"
    if not compiling and int(x.shape[-2]) <= CUEQ_TRIMUL_FALLBACK_THRESHOLD:
        return "reference"
    return "generic"


def _sm90_inference_dtypes() -> tuple[torch.dtype, ...]:
    """The pair/mask dtypes the SM90 owners take: BF16, plus FP32 under BF16 autocast."""
    return (
        (torch.bfloat16, torch.float32) if _sm90_bf16_autocast() else (torch.bfloat16,)
    )


def _sm90_inference_pair(
    x: torch.Tensor, precision: Optional[int], *, allow_batchless: bool = False
) -> bool:
    """The pair half of :func:`_sm90_inference_call` (mode, precision, ``x``)."""
    if (
        torch._jit_internal.is_scripting()
        or is_in_export_mode()
        or torch.is_grad_enabled()
        or precision not in (Precision.NONE.value, Precision.DEFAULT.value)
        or x.device.type != "cuda"
        or x.ndim not in ((3, 4) if allow_batchless else (4,))
        or not all(type(dimension) is int for dimension in x.shape)
        or x.shape[-3] != x.shape[-2]
        or not x.is_contiguous()
    ):
        return False
    if torch.is_autocast_enabled() and not _sm90_bf16_autocast():
        return False
    return x.dtype in _sm90_inference_dtypes()


def _sm90_inference_call(
    x: torch.Tensor, mask: Optional[torch.Tensor], precision: Optional[int]
) -> bool:
    """Metadata-only call boundary of the SM90 no-grad inference route.

    A torch.compile call with static shapes or a plain eager call (never
    export or scripting), gradients disabled, default precision, ``x`` a
    contiguous CUDA ``[B, S, S, C]`` in BF16 (or FP32 under BF16 autocast) and
    ``mask`` a contiguous ``[B, S, S]`` under the same dtype rule without grad.
    Shapes are decided by :func:`_sm90_inference_shape_owner`, parameters by
    the dispatcher. The answer is the same in both modes; only the dispatcher's
    compiled-native redirect is a torch.compile contract.
    """
    return (
        _sm90_inference_pair(x, precision)
        and mask is not None
        and mask.shape == x.shape[:-1]
        and mask.device == x.device
        and mask.dtype in _sm90_inference_dtypes()
        and mask.is_contiguous()
        and not mask.requires_grad
    )


def _sm90_inference_owner(
    x: torch.Tensor,
    mask: Optional[torch.Tensor],
    precision: Optional[int],
    norm_in_weight: torch.Tensor,
    norm_in_bias: torch.Tensor,
    p_in_weight: torch.Tensor,
    p_in_bias: Optional[torch.Tensor],
    g_in_weight: torch.Tensor,
    g_in_bias: Optional[torch.Tensor],
    norm_out_weight: torch.Tensor,
    norm_out_bias: torch.Tensor,
    p_out_weight: torch.Tensor,
    p_out_bias: Optional[torch.Tensor],
    g_out_weight: torch.Tensor,
    g_out_bias: Optional[torch.Tensor],
) -> Optional[str]:
    """Return ``"persistent"`` for an admitted SM90 call, otherwise ``None``.

    Combines the switch, call boundary, exact device, shape and parameter contract.
    """
    if not (
        CUEQ_TRIMUL_SM90_CUTEDSL_INFERENCE_KF
        and _sm90_inference_call(x, mask, precision)
        and _sm90_device(x.device)
    ):
        return None
    batch, sequence, pair_width = int(x.shape[0]), int(x.shape[1]), int(x.shape[3])
    c_hidden = int(p_in_weight.shape[0]) // 2
    owner = _sm90_inference_shape_owner(batch, sequence, pair_width, c_hidden, x.device)
    if owner is None or not _sm90_parameters_supported(
        pair_width,
        c_hidden,
        x.device,
        norm_in_weight,
        norm_in_bias,
        p_in_weight,
        p_in_bias,
        g_in_weight,
        g_in_bias,
        norm_out_weight,
        norm_out_bias,
        p_out_weight,
        p_out_bias,
        g_out_weight,
        g_out_bias,
    ):
        return None
    return owner


def _sm90_parameters_supported(
    pair_width: int,
    c_hidden: int,
    device: torch.device,
    norm_in_weight: torch.Tensor,
    norm_in_bias: torch.Tensor,
    p_in_weight: torch.Tensor,
    p_in_bias: Optional[torch.Tensor],
    g_in_weight: torch.Tensor,
    g_in_bias: Optional[torch.Tensor],
    norm_out_weight: torch.Tensor,
    norm_out_bias: torch.Tensor,
    p_out_weight: torch.Tensor,
    p_out_bias: Optional[torch.Tensor],
    g_out_weight: torch.Tensor,
    g_out_bias: Optional[torch.Tensor],
) -> bool:
    """Parameter contract of the SM90 owners for one call.

    Shapes for ``Cz``/``Ch``, BF16 (or FP32 under BF16 autocast) on the pair
    device, all four biases present, and the eight projection weights and
    biases contiguous because they reach the pointer-only kernel ABI. The four
    LayerNorm affine vectors feed ``torch.nn.functional.layer_norm`` and may
    be strided.
    """
    projection = 2 * c_hidden
    shapes = (
        (norm_in_weight, (pair_width,)),
        (norm_in_bias, (pair_width,)),
        (p_in_weight, (projection, pair_width)),
        (p_in_bias, (projection,)),
        (g_in_weight, (projection, pair_width)),
        (g_in_bias, (projection,)),
        (norm_out_weight, (c_hidden,)),
        (norm_out_bias, (c_hidden,)),
        (p_out_weight, (pair_width, c_hidden)),
        (p_out_bias, (pair_width,)),
        (g_out_weight, (pair_width, pair_width)),
        (g_out_bias, (pair_width,)),
    )
    dtypes = (
        (torch.bfloat16, torch.float32) if _sm90_bf16_autocast() else (torch.bfloat16,)
    )
    return all(
        tensor is not None
        and tensor.shape == shape
        and tensor.device == device
        and tensor.dtype in dtypes
        for tensor, shape in shapes
    ) and all(
        tensor.is_contiguous()
        for tensor in (
            p_in_weight,
            p_in_bias,
            g_in_weight,
            g_in_bias,
            p_out_weight,
            p_out_bias,
            g_out_weight,
            g_out_bias,
        )
    )


def _shape_ints(*values) -> Optional[tuple[int, ...]]:
    """Plain ``int``s from integral scalars, or ``None`` if any value is not one.

    The public scalar queries are called before tensors exist, so the shapes may
    arrive as NumPy integers or config arithmetic: every :class:`numbers.Integral`
    is accepted and converted. ``bool`` is rejected (a flag is not a shape) and so
    is anything else, including ``torch.SymInt``: a symbolic dimension has no
    constant answer, which is also what the tensor route decides for dynamic
    shapes.
    """
    if any(
        isinstance(value, bool) or not isinstance(value, numbers.Integral)
        for value in values
    ):
        return None
    return tuple(int(value) for value in values)


_QUERY_ERRORS = (
    AssertionError,
    AttributeError,
    ImportError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
)


# The per-branch owner selection swallows the same probe errors as the queries.
_PREDICATE_ERRORS = _QUERY_ERRORS


def _owner_or_none(select, *args, **kwargs):
    """Evaluate one owner-selection branch fail-closed (``None`` on any probe error).

    Each architecture branch is isolated so that, e.g., an SM90 device probe that
    raises on a non-SM90 host cannot mask the Blackwell branch's answer.
    """
    try:
        return select(*args, **kwargs)
    except _PREDICATE_ERRORS:
        return None


def _blackwell_stage_owners(
    capability: tuple[int, int],
    batch: int,
    sequence: int,
    pair_width: int,
    c_hidden: int,
) -> tuple[bool, bool]:
    """``(projection_admitted, tail_admitted)`` of the embedded Blackwell owners.

    Closed form on the cell plus the physical extension checks: (10, 0) and (10, 3)
    own the projection with the Kernel Factory block when THIS build carries the
    capability's SASS image (``capability_owned``; a CUDA 12.8 build has sm_100a
    only, so (10, 3) is declined there), (12, 0) with the fused Triton dual GEMM;
    the output tail is keyed on the exact capability. A (12, 0) projection that
    runs ALONE (the tail declines, e.g. pair widths other than 384) needs
    ``_SM120_PROJECTION_ALONE_ROWS`` pair rows: below it the compiler-visible
    reference formula is faster (RTX PRO 6000 at 2250 MHz, job 4172895: 32 768 rows
    0.81x / 0.89x of the reference at pair 256 / 512, 65 536 rows 1.10-1.17x,
    >= 131 072 rows 1.12-1.41x); with the tail owned the owners' shared 2**15 floor
    stands (measured by the RTX span at pair 384).
    """
    tail = bool(
        trimul_output_tail_owner_available(capability)
        and trimul_output_tail_cell_supported(
            batch, sequence, pair_width, c_hidden, capability
        )
    )
    if capability in _SM100_PROJECTION_CAPABILITIES:
        projection = (
            trimul_sm100_inference_extension_available()
            and trimul_sm100_inference_capability_owned(capability)
            and trimul_sm100_inference_width_supported(pair_width, c_hidden)
            and trimul_sm100_inference_cell_supported(batch, sequence, pair_width)
        )
    elif capability == (12, 0):
        projection = (
            trimul_sm120_projection_kernel_available()
            and trimul_sm120_projection_width_supported(pair_width, c_hidden)
            and trimul_sm120_projection_cell_supported(batch, sequence, pair_width)
            and (tail or batch * sequence * sequence >= _SM120_PROJECTION_ALONE_ROWS)
        )
    else:
        projection = False
    return bool(projection), tail


def _blackwell_public_inference_shape_owner(
    batch: int,
    sequence: int,
    pair_width: int,
    c_hidden: int,
    device: torch.device,
    direction: str,
    precision: int,
    both_owners: bool = False,
) -> Optional[str]:
    """Name the admitted Blackwell owner for scalar call metadata, else ``None``.

    Exact (10, 0) / (10, 3) / (12, 0) only, closed-form cell admission of the embedded
    owners, physical extension checks; the reference formula never counts.
    A compiled call is admitted when the SM100-family projection or the output tail
    owns its stage (the other stage stays compiler-visible); an eager call
    (``both_owners``) only when both stages have an owner, because its glue is
    plain eager PyTorch and a reference stage would run unfused.
    """
    if (
        any(type(value) is not int for value in (batch, sequence, pair_width, c_hidden))
        or c_hidden != 256
        or type(direction) is not str
        or direction not in ("outgoing", "incoming")
        or type(precision) is not int
        or precision not in (Precision.NONE.value, Precision.DEFAULT.value)
        or not CUEQ_TRIMUL_BLACKWELL_INFERENCE
    ):
        return None
    capability = trimul_blackwell_capability(device)
    if capability is None:
        return None
    projection, tail = _blackwell_stage_owners(
        capability, batch, sequence, pair_width, c_hidden
    )
    if both_owners and not (projection and tail):
        return None
    if projection:
        return (
            "sm100_inference_projection"
            if capability in _SM100_PROJECTION_CAPABILITIES
            else "sm120_inference_projection"
        )
    return "blackwell_output_tail" if tail else None


def _blackwell_public_inference_owner(
    x: torch.Tensor,
    direction: str,
    mask: Optional[torch.Tensor],
    *,
    c_hidden: int,
    precision: int,
) -> Optional[str]:
    """Tensor-metadata form of the Blackwell public predicate (no-grad, compiled or eager)."""
    if (
        not CUEQ_TRIMUL_BLACKWELL_INFERENCE
        or torch._jit_internal.is_scripting()
        or is_in_export_mode()
        or torch.is_grad_enabled()
        or x.device.type != "cuda"
        or x.ndim not in (3, 4)
        or not all(type(dimension) is int for dimension in x.shape)
        or x.shape[-3] != x.shape[-2]
        or not x.is_contiguous()
    ):
        return None
    autocast_enabled = torch.is_autocast_enabled()
    bf16_autocast = (
        autocast_enabled and torch.get_autocast_dtype("cuda") == torch.bfloat16
    )
    if autocast_enabled and not bf16_autocast:
        return None
    if x.dtype != torch.bfloat16 and not (bf16_autocast and x.dtype == torch.float32):
        return None
    if not _owner_mask_admitted(x, mask):
        return None
    return _blackwell_public_inference_shape_owner(
        1 if x.ndim == 3 else int(x.shape[0]),
        int(x.shape[-3]),
        int(x.shape[-1]),
        c_hidden,
        x.device,
        direction,
        precision,
        both_owners=not torch.compiler.is_compiling(),
    )


def _sm107_public_inference_owner(
    x: torch.Tensor,
    direction: str,
    mask: Optional[torch.Tensor],
    *,
    c_hidden: int,
    precision: int,
    has_bias: Optional[bool],
) -> bool:
    """Tensor-metadata form of the (10, 7) library route's public predicate (no-grad, compiled or eager)."""
    if (
        torch._jit_internal.is_scripting()
        or is_in_export_mode()
        or torch.is_grad_enabled()
        or precision not in (Precision.NONE.value, Precision.DEFAULT.value)
        or x.device.type != "cuda"
        or x.ndim not in (3, 4)
        or not all(type(dimension) is int for dimension in x.shape)
        or x.shape[-3] != x.shape[-2]
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
    ):
        return False
    if torch.is_autocast_enabled() and not _sm90_bf16_autocast():
        return False
    if mask is not None:
        # the route's own mask rule (independent of autocast), on the public entry's singleton-batch spelling
        pair_shape = (1, *x.shape) if x.ndim == 3 else tuple(x.shape)
        mask_shape = (1, *mask.shape) if mask.ndim == 2 else tuple(mask.shape)
        if mask_shape != pair_shape[:-1] or not trimul_sm107_inference_mask_admitted(
            x, mask
        ):
            return False
    return trimul_sm107_inference_cell_supported(
        1 if x.ndim == 3 else int(x.shape[0]),
        int(x.shape[-3]),
        int(x.shape[-1]),
        c_hidden,
        x.device,
        direction,
        has_bias,
    )


def triangle_multiplicative_update_inference_shape_is_supported(
    batch: int,
    sequence: int,
    pair_width: int,
    c_hidden: int,
    device: torch.device | int | str,
    direction: str = "outgoing",
    precision: Optional[Precision | str] = None,
    has_bias: Optional[bool] = None,
    *,
    dtype: Optional[torch.dtype] = None,
) -> bool:
    """Whether an inference owner would own a no-grad call of this shape.

    The owners are the Kernel Factory route (an exact allow-listed cell of this GPU,
    ``kf_trimul/shapes.py``, under ``CUEQ_TRIMUL_KF_CAMPAIGN``, for a call the KF
    precision rule takes: :func:`_kf_call_admitted`) and the embedded SM90,
    Blackwell and (10, 7) owners (:func:`_owned_inference_shape_is_supported`, whose
    docstring has the scalar-query contract). The KF term only adds cells: the owners' answer
    is never narrowed. ``has_bias`` is the module's projection-bias layout; None
    admits a KF cell listed in either layout. ``dtype`` is the dtype of the pair and
    the module's parameters as the call will pass them; None (the default) asks for
    a BF16 call, i.e. BF16 tensors or ``precision="bfloat16"``. Autocast is read
    when the query runs, so ask in the autocast context of the call: FP32 tensors
    under BF16 autocast keep the cuEq 0.12 route (the KF term is False for
    ``dtype=torch.float32`` unless ``precision="bfloat16"``), and autocast at any
    dtype other than BF16 never reaches KF.
    """
    try:
        shape = _shape_ints(batch, sequence, pair_width, c_hidden)
        if shape is None or direction not in ("outgoing", "incoming"):
            return False
        if _kf_call_admitted(
            shape[2], shape[3], device, has_bias, dtype, _parse_precision(precision)
        ) and _kf_shape_admitted("inference", *shape, device, has_bias):
            return True
    except _QUERY_ERRORS:
        pass
    return _owned_inference_shape_is_supported(
        batch,
        sequence,
        pair_width,
        c_hidden,
        device,
        direction,
        precision,
        has_bias=has_bias,
    )


def _owned_inference_shape_is_supported(
    batch: int,
    sequence: int,
    pair_width: int,
    c_hidden: int,
    device: torch.device | int | str,
    direction: str = "outgoing",
    precision: Optional[Precision | str] = None,
    *,
    has_bias: Optional[bool] = None,
) -> bool:
    """Whether an SM90, Blackwell or (10, 7) inference owner would own a no-grad call of this shape.

    Allocation-free scalar query for outer frameworks that route before pair
    tensors exist. Tensor dtype, layout, mask, compile mode and grad mode are
    checked at the public op boundary; this answers the shape/device half only.
    The owners serve compiled and eager no-grad calls alike.
    A declined call is not slower for having been made: it runs the
    compiler-visible reference formula (:func:`_tri_mul_torch`), which compiles
    to the same kernels as a module's own formula, so callers with tensors in
    hand call the op unconditionally and need this predicate only where a
    decision must precede the tensors.
    On exact (10, 0) / (10, 3) / (12, 0) devices the answer is the closed-form admission
    of the embedded Blackwell owners for a compiled call (either stage owned);
    an eager call needs both stages owned, which the tensor form
    :func:`triangle_multiplicative_update_is_supported` answers for the call
    as made. The reference formula never counts. On an exact (10, 7) device the
    answer is the library's admission of the cell for the module's projection-bias
    layout ``has_bias`` (None: either layout). Each architecture branch
    is evaluated fail-closed on its own.
    """
    try:
        shape = _shape_ints(batch, sequence, pair_width, c_hidden)
        if shape is None or direction not in ("outgoing", "incoming"):
            return False
        parsed_precision = _parse_precision(precision)
        if parsed_precision not in (Precision.NONE.value, Precision.DEFAULT.value):
            return False
        resolved_device = _cuda_device(device)
        if resolved_device is None:
            return False
        if (
            CUEQ_TRIMUL_SM90_CUTEDSL_INFERENCE_KF
            and _owner_or_none(_sm90_inference_shape_owner, *shape, resolved_device)
            is not None
        ):
            return True
        if (
            _owner_or_none(
                _blackwell_public_inference_shape_owner,
                *shape,
                resolved_device,
                direction,
                parsed_precision,
            )
            is not None
        ):
            return True
        return bool(
            _owner_or_none(
                trimul_sm107_inference_cell_supported,
                *shape,
                resolved_device,
                direction,
                has_bias,
            )
        )
    except _QUERY_ERRORS:
        return False


def triangle_multiplicative_update_is_supported(
    x: torch.Tensor,
    direction: str = "outgoing",
    mask: Optional[torch.Tensor] = None,
    *,
    c_hidden: int,
    precision: Optional[Precision | str] = None,
    has_bias: Optional[bool] = None,
) -> bool:
    """Conservative metadata query for a KF, SM90 or Blackwell inference owner.

    True when the Kernel Factory route takes the call (an exact allow-listed cell of
    this GPU under ``CUEQ_TRIMUL_KF_CAMPAIGN``, from the pair's metadata and the
    current autocast state: :func:`_kf_tensor_admitted`) or an embedded owner does
    (:func:`_owned_is_supported`, whose docstring has the contract). The op's own
    routing reads :func:`_owned_is_supported` only. ``has_bias`` is the module's
    projection-bias layout (all four biases, or none); the KF allow list is per
    layout, so pass it: None admits a KF cell listed in either layout, and a call in
    the other layout then keeps the existing route. The KF term only adds to the
    owners' answer.
    """
    try:
        if direction in ("outgoing", "incoming") and _kf_tensor_admitted(
            x, mask, c_hidden, _parse_precision(precision), has_bias
        ):
            return True
    except _QUERY_ERRORS:
        pass
    return _owned_is_supported(
        x, direction, mask, c_hidden=c_hidden, precision=precision, has_bias=has_bias
    )


def _owned_is_supported(
    x: torch.Tensor,
    direction: str = "outgoing",
    mask: Optional[torch.Tensor] = None,
    *,
    c_hidden: int,
    precision: Optional[Precision | str] = None,
    has_bias: Optional[bool] = None,
) -> bool:
    """Conservative metadata query for an SM90, Blackwell or (10, 7) inference owner.

    Query under no-grad with default precision. Unlike the op, this query does
    not normalize explicit ``precision="bfloat16"`` or infer whether unseen
    parameters are frozen; those spellings may return False even when the op
    would use an owner.

    Availability of a kernel owner, not the complete fast path: from the row
    floor to ``2**17`` rows the output tail is the two-linear tail
    (the SM90-only :func:`triangle_multiplicative_update_inference_route` tells
    its stages apart). Fail closed and metadata only, for outer framework dispatch before any
    parameters are concatenated, converted or retained in an inference pack:
    nothing is allocated, converted or copied (a ``B*S*S`` mask included). A
    batchless pair or mask's singleton batch dimension is inferred from metadata.
    The compiled-native redirect never counts as acceleration. The mask is judged
    as the op would spell it (:func:`_owner_mask_admitted`: ``None`` and any
    real dtype are admitted, a BF16 mask must be contiguous). Parameter shapes,
    dtypes and contiguity are not visible here and are checked at the op
    boundary: BF16 (or FP32 under BF16 autocast) parameters with the module's
    shapes and contiguous projection weights; a call this predicate admits with
    other parameters runs the reference or generic path.
    SM90 owners inside their measured envelope, or the embedded Blackwell owners
    on exact (10, 0) / (10, 3) / (12, 0) devices inside their closed-form
    admission, or the (10, 7) library route inside its admission for the module's
    projection-bias layout ``has_bias`` (None: either layout); each architecture
    branch is evaluated fail-closed on its own (the Blackwell and (10, 7) terms use
    the same allocation-free :func:`_owner_mask_admitted` check and are consulted
    only after the SM90 term declined).
    """
    try:
        if direction not in ("outgoing", "incoming"):
            return False
        parsed_precision = _parse_precision(precision)
        if _spelled_owner_is_supported(
            x, direction, mask, c_hidden=c_hidden, precision=parsed_precision
        ):
            return True
        return bool(
            _owner_or_none(
                _sm107_public_inference_owner,
                x,
                direction,
                mask,
                c_hidden=c_hidden,
                precision=parsed_precision,
                has_bias=has_bias,
            )
        )
    except _QUERY_ERRORS:
        return False


def _spelled_owner_is_supported(
    x: torch.Tensor,
    direction: str = "outgoing",
    mask: Optional[torch.Tensor] = None,
    *,
    c_hidden: int,
    precision: Optional[Precision | str] = None,
) -> bool:
    """The SM90 / Blackwell half of :func:`_owned_is_supported`: the owners whose optional
    inputs :func:`_owner_call_spelling` spells. The (10, 7) library route reads its inputs as
    given and is decided before the spelling, so it never counts here.
    """
    try:
        if direction not in ("outgoing", "incoming"):
            return False
        parsed_precision = _parse_precision(precision)
        if (
            CUEQ_TRIMUL_SM90_CUTEDSL_INFERENCE_KF
            and _sm90_inference_pair(x, parsed_precision, allow_batchless=True)
            and _owner_mask_admitted(x, mask)
            and _owner_or_none(
                _sm90_inference_shape_owner,
                1 if x.ndim == 3 else int(x.shape[0]),
                int(x.shape[-3]),
                int(x.shape[-1]),
                c_hidden,
                x.device,
            )
            is not None
        ):
            return True
        return (
            _owner_or_none(
                _blackwell_public_inference_owner,
                x,
                direction,
                mask,
                c_hidden=c_hidden,
                precision=parsed_precision,
            )
            is not None
        )
    except _QUERY_ERRORS:
        return False


def _sm90_training_shape_is_supported(
    batch: int,
    sequence: int,
    pair_width: int,
    c_hidden: int,
    device: torch.device | str | int,
) -> bool:
    """Whether the SM90 training kernels own this cell (metadata only, fail closed).

    The SM90 route's own admission (preparation and the lazy gate read it); the
    public :func:`triangle_multiplicative_update_training_shape_is_supported` adds
    the Kernel Factory route.

    Admitted (one closed-form predicate)::

        pair_width == 384 and c_hidden == 256
        and sequence % 128 == 0 and sequence >= 128
        and batch >= 1
        and 2**17 <= batch * sequence**2 <= 65535 * 1024

    on a compute-capability (9, 0) CUDA device whose compiled extension carries
    the embedded projection and LayerNorm-2 VJP images (no CuTeDSL runtime is
    needed) and the ``CUEQ_TRIMUL_SM90_CUTEDSL_TRAINING_SPLIT`` switch on.  Nothing is imported
    or compiled here; model code calls this before graph construction, and a
    True answer means preparation will succeed and the execution leaf routes
    the cell to the kernels.  Everything else (including S % 128 != 0, which
    the kernels' 128-row tiles cannot serve) runs the compiler-visible formula
    (:func:`_tri_mul_torch`), handed this module's leaves so its autograd graph
    is the module's own: callers with tensors in hand call the op
    unconditionally and need this predicate only where a decision must precede
    the tensors.

    Evidence (H200 at 1500 MHz): the hero cell B4/S384/Cz384/Ch256 (589,824
    pair rows) in the RFD4 trunk step with 26 TriMul modules under BF16 autocast
    is 1.165x faster than compiled native with ``checkpointing=medium``
    (650.9 -> 558.8 ms) and 1.163x with ``low`` (523.8 -> 450.5 ms), job
    4160465; the module-level span (job 4161384, 2f+b leaf inside a checkpoint)
    is 1.17-1.25x at B16/S128, B4/S256, B2/S384, B4/S384, B4/S768 and B4/S1024
    and 2.01x at B1/S512, i.e. every measured cell with >= 2**18 rows wins.
    The 2**17..2**18 band (lane LAGUERRE, job 4175994, RFD4 production
    geometry: 7 pair updates, every_n=2, checkpointing low, trunk step 2f+b):
    B1/S384 (147,456 rows) 100.45 -> 79.66 ms (1.261x),
    B2/S256 (131,072 rows) 82.81 -> 73.10 ms (1.133x);
    the fused x0x1 training tail adds 3.3 % / 1.4 % on top of the leaf owners (82.31 / 74.16 ms
    with the tail kept at 2**18), so the tail's own floor moves with the leaf's; peak
    memory is lower than native at both cells (10.84 -> 10.46, 10.00 -> 9.65 GiB) and
    the numerical regression gate bounds relative-L2 error against FP64 by
    ``2 * max(native_error, 1e-4)`` (twice the native deviation, with a floor).
    At the optimizer-inclusive RFD4 production step (CARTAN's harness: unmodified
    train.main, Muon+Adam, clipping, EMA, production checkpoint, jobs 4176163 / 4176271)
    the fold gives B1/S384 278.0 -> 252.7 ms (1.100x, peak 20.84 -> 20.46 GiB) and
    B2/S256 260.5 -> 242.9 ms (1.073x); the hero cell B4/S384 (already admitted) is
    unchanged at 1.069x with either wheel.
    The per-cell table is in ``cpp/trimul_cutedsl/PROVENANCE.md``; cells
    below 2**17 rows are unmeasured for training and stay on the formula.
    Large batch at short sequence (op-level fwd+bwd under BF16 autocast, H200 at
    1500 MHz, fresh process per arm, palindrome, FP64 slice oracle): job 4176875
    routed B16/S128 1.33x and B64/S128 1.30x over the compiled formula, while the
    LayerNorm-2 VJP launcher still refused B > 64.  With its fused GEMM launch
    chunked along the slice axis (job 4178104, viking-cr-194, this head's
    extension): B64/S128 18.10 -> 14.22 ms (1.27x), B128/S128 35.96 -> 29.01 ms
    (1.24x, one launch), B256/S128 72.19 -> 59.13 ms (1.22x, two launches),
    B512/S128 145.7 -> 118.3 ms (1.23x, three launches); the owners routed at
    every cell, peak memory below native (82.4 vs 84.3 GiB at B512), FP64 oracle
    6.3e-3 vs native 6.0e-3 (the admitted B64 cell's deviation), and the chunked
    activation gradients are bitwise the single-launch batch parts
    (``test_trimul_ln2_vjp_cubin.py``).
    """
    if not all(type(value) is int for value in (batch, sequence, pair_width, c_hidden)):
        return False
    if not (
        CUEQ_TRIMUL_SM90_CUTEDSL_TRAINING_SPLIT
        and pair_width == SM90_TRAINING_PAIR_WIDTH
        and c_hidden == SM90_TRAINING_HIDDEN
        and sequence % SM90_TRAINING_SEQUENCE_TILE == 0
        and sequence >= SM90_TRAINING_SEQUENCE_TILE
        and batch >= 1
        and SM90_TRAINING_MIN_ROWS
        <= batch * sequence * sequence
        <= SM90_TRAINING_MAX_ROWS
    ):
        return False
    if not torch.cuda.is_available():
        return False
    try:
        cuda_device = _training_device(device)
        if cuda_device is None or torch.cuda.get_device_capability(cuda_device) != (
            9,
            0,
        ):
            return False
    except (AssertionError, RuntimeError, ValueError):
        return False
    return _a5_projection_available(cuda_device) and _ln2_vjp_available(cuda_device)


def triangle_multiplicative_update_training_shape_is_supported(
    batch: int,
    sequence: int,
    pair_width: int,
    c_hidden: int,
    device: torch.device | str | int,
    has_bias: Optional[bool] = None,
    *,
    precision: Optional[Precision | str] = None,
    dtype: Optional[torch.dtype] = None,
) -> bool:
    """Whether a grad-enabled call of this cell runs a training kernel (metadata only).

    True when the SM90 training kernels own the cell
    (:func:`_sm90_training_shape_is_supported`, whose docstring has the admitted
    domain and the evidence) or the Kernel Factory training route takes it: an exact
    allow-listed cell of this GPU (``kf_trimul/shapes.py``; H100 SXM / H200 / GH200
    and B200 in 0.13), under the ``CUEQ_TRIMUL_KF_CAMPAIGN`` switch. Frameworks that
    ask before calling (and keep their own formula on False) therefore reach every
    owner. ``has_bias`` is the module's projection-bias layout; None admits a cell
    listed in either layout, and a call in the other layout keeps the existing
    route. The KF term follows the KF precision rule (:func:`_kf_call_admitted`):
    ``precision`` and ``dtype`` (the pair's and the parameters' dtype as the call
    passes them) as in
    :func:`triangle_multiplicative_update_inference_shape_is_supported`; with
    neither given it asks for a BF16 call (BF16 tensors or
    ``precision="bfloat16"``), and autocast is read when the query runs (FP32 under
    BF16 autocast keeps cuEq 0.12). It only adds cells: the SM90 owners' answer is
    never narrowed. Nothing is compiled, but the KF term runs the KF availability probe
    (``kf_trimul.registry.available``): the first query for a device imports the slot's
    kernel host modules and test-loads their images on that device (for a two-op slot
    every image of its families). The call's layout is checked at the op boundary as
    before.

    A True for a KF cell means the packed op (:func:`triangle_multiplicative_update`)
    runs KF for that cell. The split-parameter entry
    (:func:`triangle_multiplicative_update_split_parameters` and its pre-facade name)
    does not use KF for training: on a KF-only cell it runs the PyTorch formula.
    """
    if not all(type(value) is int for value in (batch, sequence, pair_width, c_hidden)):
        return False
    if _sm90_training_shape_is_supported(batch, sequence, pair_width, c_hidden, device):
        return True
    try:
        parsed_precision = _parse_precision(precision)
    except _QUERY_ERRORS:
        return False
    return _kf_call_admitted(
        pair_width, c_hidden, device, has_bias, dtype, parsed_precision
    ) and _kf_shape_admitted(
        "training", batch, sequence, pair_width, c_hidden, device, has_bias
    )


def _kf_module():
    """The KF package's entry module (kf_trimul/), loaded lazily on first use and from
    this one place only (never while this module loads). The import is unguarded:
    removing KF means deleting kf_trimul/ AND this hook (and, for the Zhifan sub-slot,
    its wiring in trimul_cutedsl.cpp and CMakeLists.txt); deleting the package alone
    breaks every default-precision call."""
    from .kf_trimul import inference_op as _kf_inference  # KF hook (kf_trimul/)

    return _kf_inference


def _kf_shape_admitted(mode, batch, sequence, pair_width, c_hidden, device, has_bias):
    """The KF route's scalar admission (``kf_trimul.inference_op.shape_admitted``),
    fail closed: switch off, no CUDA, a non-CUDA device or any lookup error.

    Reached through :func:`_kf_module`, this file's only KF import (shared with the
    op's hook), so deleting the KF directory still removes KF (these queries then
    answer False through the ImportError).
    """
    if not CUEQ_TRIMUL_KF_CAMPAIGN or not torch.cuda.is_available():
        return False
    try:
        resolved = _training_device(device)
        if resolved is None:
            return False
        kf = _kf_module()
        return kf.shape_admitted(
            kf.shapes.TRAINING if mode == "training" else kf.shapes.INFERENCE,
            batch,
            sequence,
            pair_width,
            c_hidden,
            resolved,
            has_bias,
        )
    except _QUERY_ERRORS:
        return False


def _kf_call_admitted(pair_width, c_hidden, device, has_bias, dtype, precision) -> bool:
    """The KF route's precision rule for a public query, fail closed.

    ``precision`` (parsed): None / default, or ``"bfloat16"`` (the op rounds every
    tensor to BF16 first); anything else ('ieee', 'mxfp8') keeps the existing route.
    ``dtype``: the pair's and parameters' dtype as passed (None: BF16, the default
    question). The rest is ``kf_trimul.inference_op.call_dtype_admitted`` under the
    current autocast state (the route's ``bf16_call`` from metadata), so a query never
    answers True for a call the route would send to cuEq 0.12 (FP32 under BF16
    autocast, FP16, autocast at another dtype).
    """
    if not CUEQ_TRIMUL_KF_CAMPAIGN:
        return False
    if precision not in (
        Precision.NONE.value,
        Precision.DEFAULT.value,
        TRIMUL_PRECISION_BFLOAT16,
    ):
        return False
    if precision == TRIMUL_PRECISION_BFLOAT16 or dtype is None:
        dtype = torch.bfloat16
    try:
        resolved = _training_device(device)
        if resolved is None:
            return False
        return _kf_module().call_dtype_admitted(
            resolved, pair_width, c_hidden, dtype, has_bias
        )
    except _QUERY_ERRORS:
        return False


def _kf_tensor_admitted(x, mask, c_hidden, precision, has_bias=None) -> bool:
    """The KF route's admission of a no-grad call from the pair's metadata.

    A contiguous CUDA ``[B, N, N, C]`` pair with static sizes (the KF tensor
    contract; the op does not make ``x`` contiguous for KF) whose dtype the KF
    precision rule takes under the current autocast state (:func:`_kf_call_admitted`:
    BF16, or any dtype at ``precision="bfloat16"``, which the op rounds; FP32 under
    BF16 autocast keeps cuEq 0.12), a ``[B, N, N]`` mask of a dtype the route takes,
    or none, and a cell allow-listed in the ``has_bias`` layout (None: either;
    :func:`_kf_shape_admitted`). Parameters are checked at the op boundary.
    """
    if not isinstance(x, torch.Tensor) or x.device.type != "cuda" or x.ndim != 4:
        return False
    if not all(type(size) is int for size in x.shape) or x.shape[1] != x.shape[2]:
        return False
    if not x.is_contiguous():
        return False
    if not _kf_call_admitted(
        int(x.shape[-1]), c_hidden, x.device, has_bias, x.dtype, precision
    ):
        return False
    b, n, _, c = x.shape
    if mask is not None and (
        tuple(mask.shape) != (b, n, n)
        or mask.device != x.device
        or mask.dtype not in (torch.bfloat16, torch.float16, torch.float32, torch.bool)
    ):
        return False
    return _kf_shape_admitted("inference", b, n, c, c_hidden, x.device, has_bias)


def _sm90_dual_projection_cell_supported(
    batch: int, sequence: int, pair_width: int, c_hidden: int, device
) -> bool:
    """The dual-projection kernel's own launch envelope on an SM90 device with the DSL."""
    if not all(type(value) is int for value in (batch, sequence, pair_width, c_hidden)):
        return False
    if not (
        pair_width == SM90_TRAINING_PAIR_WIDTH
        and c_hidden == SM90_TRAINING_HIDDEN
        and sequence % SM90_TRAINING_SEQUENCE_TILE == 0
        and sequence >= SM90_TRAINING_SEQUENCE_TILE
        and batch >= 1
        and batch * sequence * sequence <= SM90_TRAINING_MAX_ROWS
    ):
        return False
    if not torch.cuda.is_available():
        return False
    try:
        cuda_device = _training_device(device)
        if cuda_device is None or torch.cuda.get_device_capability(cuda_device) != (
            9,
            0,
        ):
            return False
    except (AssertionError, RuntimeError, ValueError):
        return False
    return _a5_projection_available(cuda_device) and _ln2_vjp_available(cuda_device)


@torch.no_grad()
def prepare_triangle_multiplicative_update_inference_projection(
    batch: int,
    sequence: int,
    pair_width: int,
    c_hidden: int,
    device: torch.device | str | int,
) -> dict[str, object]:
    """Prepare the embedded dual projection for one no-grad inference cell.

    After this eager call the SM90 inference route computes its masked input
    projection with the training owner's CuTeDSL dual GEMM (two CTAs per SM)
    instead of the precompiled KF projection kernel; every other cell, or a cell
    that was not prepared, keeps the KF projection.  Admission is the kernel's
    launch envelope (``Cz == 384 and Ch == 256 and S % 128 == 0 and
    S >= 128 and B >= 1 and B*S*S <= 65535 * 1024``) on compute capability (9, 0)
    with the embedded A5 family available; raises ``ValueError`` otherwise.
    CuTeDSL 4.7.1 is the offline generation pin, not a runtime dependency.
    Measured on the !729 lineage (job 4158491, H200 1500 MHz, RFD4 inference
    trunk B4/S384): projection 0.84 -> 0.65 ms, trunk step 112.24 -> 107.70 ms
    (1.042x); operator FP64 rel-L2 5.25e-3 -> 6.32e-3 (compiled native 5.89e-3).
    """
    if torch.compiler.is_compiling():
        raise RuntimeError("inference preparation must run before torch.compile")
    if not _sm90_dual_projection_cell_supported(
        batch, sequence, pair_width, c_hidden, device
    ):
        raise ValueError(
            "no SM90 dual-projection inference owner for "
            f"B{batch}/S{sequence}/Cz{pair_width}/Ch{c_hidden} on {device}"
        )
    cuda_device = _training_device(device)
    warmup_trimul_dual_projection(device=cuda_device, batch=batch, sequence=sequence)
    _PREPARED_INFERENCE_A5_CELLS.add(
        (int(cuda_device.index), batch, sequence, pair_width, c_hidden)
    )
    return {
        "prepared": True,
        "batch": batch,
        "sequence": sequence,
        "pair_width": pair_width,
        "c_hidden": c_hidden,
        "device": str(cuda_device),
    }


@torch.no_grad()
def _prepare_training_cell(
    device_index: int, batch: int, sequence: int, pair_width: int, c_hidden: int
) -> None:
    """JIT-compile and launch the kernels once; register the cell on success."""
    cuda_device = torch.device("cuda", device_index)
    warmup_trimul_dual_projection(device=cuda_device, batch=batch, sequence=sequence)
    warmup_a1_projection_vjp(device=cuda_device, batch=batch, sequence=sequence)
    warmup_post_a5_contract_ln2(device=cuda_device, batch=batch, sequence=sequence)
    warmup_ln1_vjp(device=cuda_device, batch=batch, sequence=sequence)
    cell = (device_index, batch, sequence, pair_width, c_hidden)
    if cell not in _PREPARED_TRAINING_CELLS:
        _PREPARED_TRAINING_CELLS.add(cell)
        _LOGGER.info(
            "cuequivariance: the SM90 TriMul training owner is admitted for "
            "B%d/S%d/Cz%d/Ch%d on cuda:%d.",
            batch,
            sequence,
            pair_width,
            c_hidden,
            device_index,
        )


@torch.no_grad()
def prepare_triangle_multiplicative_update_training(
    batch: int,
    sequence: int,
    pair_width: int,
    c_hidden: int,
    device: torch.device | str | int,
) -> dict[str, object]:
    """JIT-compile the three training kernels for one admitted cell, eagerly.

    Optional: :func:`triangle_multiplicative_update_split_parameters` prepares
    a cell itself the first time it is traced.  Call this to pay the
    compilation up front or to surface a failure early: it raises
    ``ValueError`` for a cell the public query
    (:func:`triangle_multiplicative_update_training_shape_is_supported`) does not
    admit and propagates any compilation failure, so a cell is registered only
    once all three kernels launched on the exact device. A cell only the Kernel
    Factory training route admits needs no preparation (its kernels ship
    prebuilt): the receipt says ``"owner": "kf"`` and nothing is compiled.
    Preparation affects eager calls and new static-shape traces; it does not
    change an already compiled graph's route. Symbolic-shape traces retain the
    compiler-visible formula.

    ``"owner": "kf"`` means the packed op (:func:`triangle_multiplicative_update`)
    runs KF for that cell. The split-parameter entry
    (:func:`triangle_multiplicative_update_split_parameters` and its pre-facade name)
    does not use KF for training: on such a cell it runs the PyTorch formula.
    """
    if torch.compiler.is_compiling():
        raise RuntimeError("training preparation must run before torch.compile")
    owner = "sm90"
    if not _sm90_training_shape_is_supported(
        batch, sequence, pair_width, c_hidden, device
    ):
        if not (
            all(type(v) is int for v in (batch, sequence, pair_width, c_hidden))
            and _kf_shape_admitted(
                "training", batch, sequence, pair_width, c_hidden, device, None
            )
        ):
            raise ValueError(
                "no SM90 TriMul training owner (and no KF training cell) for "
                f"B{batch}/S{sequence}/Cz{pair_width}/Ch{c_hidden} on {device}"
            )
        owner = "kf"
    cuda_device = _training_device(device)
    if owner == "sm90":
        _prepare_training_cell(
            int(cuda_device.index), batch, sequence, pair_width, c_hidden
        )
    return {
        "prepared": True,
        "owner": owner,
        "batch": batch,
        "sequence": sequence,
        "pair_width": pair_width,
        "c_hidden": c_hidden,
        "device": str(cuda_device),
    }


def _declined_route(rows: int = 0) -> TriangleMultiplicativeUpdateInferenceRoute:
    return TriangleMultiplicativeUpdateInferenceRoute(
        projection_owner=None,
        projection_masks_fused=False,
        output_tail_fused=False,
        complete_fast_path=False,
        rows=rows,
        padded_rows=rows,
    )


def triangle_multiplicative_update_inference_route(
    batch: int,
    sequence: int,
    pair_width: int,
    c_hidden: int,
    device: torch.device | int | str,
    direction: str = "outgoing",
    precision: Optional[Precision | str] = None,
) -> TriangleMultiplicativeUpdateInferenceRoute:
    """The stages the SM90 inference route fuses for a no-grad call of this shape.

    Allocation-free scalar query computed from the same predicates the
    dispatcher uses (:func:`_sm90_inference_shape_owner` and the output tail's
    floor), for callers that choose between this op and their own fused
    fallback before pair tensors exist. Tensor dtype, layout, mask, compile
    mode and grad mode are checked at the public op boundary; this answers
    the shape/device half only, and fails closed (every field ``None``/False)
    on anything it cannot decide. The complete fast path of the route is the
    persistent projection with the mask fused plus the fused output tail;
    from the row floor to ``2**17`` rows the projection is fused but the tail
    is the two-linear tail (``complete_fast_path`` False), from ``2**17``
    rows every admitted cell is complete, on any row alignment.
    :func:`triangle_multiplicative_update_is_supported` and
    :func:`triangle_multiplicative_update_inference_shape_is_supported` keep
    their meaning: availability of a kernel owner, whether or not the tail is
    fused.
    """
    try:
        shape = _shape_ints(batch, sequence, pair_width, c_hidden)
        if shape is None:
            return _declined_route()
        rows = shape[0] * shape[1] * shape[1]
        if (
            not CUEQ_TRIMUL_SM90_CUTEDSL_INFERENCE_KF
            or direction not in ("outgoing", "incoming")
            or _parse_precision(precision)
            not in (Precision.NONE.value, Precision.DEFAULT.value)
        ):
            return _declined_route(rows)
        resolved_device = _cuda_device(device)
        if resolved_device is None:
            return _declined_route(rows)
        owner = _sm90_inference_shape_owner(*shape, resolved_device)
        if owner is None:
            return _declined_route(rows)
        tail = _output_tail_cell_supported(
            shape[0], shape[1]
        ) and _trimul_extension_available("dual_gemm_x0_x1")
        return TriangleMultiplicativeUpdateInferenceRoute(
            projection_owner=owner,
            projection_masks_fused=True,
            output_tail_fused=tail,
            complete_fast_path=tail,
            rows=rows,
            padded_rows=_persistent_padded_rows(rows),
        )
    except _QUERY_ERRORS:
        return _declined_route()


def _maybe_to_dtype(
    arg: Optional[torch.Tensor], dtype: torch.dtype
) -> Optional[torch.Tensor]:
    if arg is None or arg.dtype == dtype:
        return arg
    return arg.to(dtype=dtype)


def _is_training_context(*tensors) -> bool:
    if not torch.is_grad_enabled():
        return False
    return any(t.requires_grad for t in tensors if isinstance(t, torch.Tensor))


def _split_feature_major_contraction(
    a: torch.Tensor,
    b: torch.Tensor,
    direction: str,
) -> torch.Tensor:
    """Contract contiguous ``[D,B,*,*]`` projections with one batched GEMM.

    Returns the contiguous ``[D, B, S, S]`` update (the compiler-visible
    ``[B, S, S, D]`` pair is its ``permute(1, 2, 3, 0)``).
    """
    feature, batch = a.shape[:2]
    if direction == "outgoing":
        rows, reduction = a.shape[2:]
        columns = b.shape[2]
        lhs = a.view(feature * batch, rows, reduction)
        rhs = b.view(feature * batch, columns, reduction).transpose(1, 2)
    else:
        reduction, rows = a.shape[2:]
        columns = b.shape[3]
        lhs = a.view(feature * batch, reduction, rows).transpose(1, 2)
        rhs = b.view(feature * batch, reduction, columns)
    return torch.bmm(lhs, rhs).view(feature, batch, rows, columns)


def _padded_feature_major_contraction(
    a: torch.Tensor,
    b: torch.Tensor,
    batch: int,
    sequence: int,
    direction: str,
) -> torch.Tensor:
    """Contract ``[D, padded_rows]`` projections batch element by batch element.

    The projections of a padded cell are ``[D, padded_rows]`` with the pair's
    ``rows = B*S*S`` first: their ``[D, B, S, S]`` view has row stride
    ``padded_rows``, which no single batched GEMM can fold with the batch
    stride ``S*S``, so each batch element's ``[D, S, S]`` slab (a strided
    batched operand cuBLAS reads in place) is contracted by its own GEMM into
    a contiguous ``[B, D, S, S]`` update: ``B`` launches and no copy. The pad
    rows never enter a GEMM. Eagerly the GEMMs write into the update directly;
    under torch.compile their outputs are concatenated, which the compiler
    lowers to the same in-place stores.

    At odd ``S`` the row stride ``S`` is not 16-byte aligned and cuBLAS runs
    its alignment-1 kernels (H200: 2x the aligned GEMM's time; the shipped
    dynamic route pays the same eagerly, and BioIR's node too). Copying the
    operands into row-padded buffers first was measured (H200 job 4183204):
    ATen's strided copies of odd-length BF16 rows run at ~0.35 TB/s and the
    GEMM stays alignment-1 while its ``K = S`` is odd, so the route lost
    0.85-0.97x of its time; an aligned-``K`` contraction is a follow-up.
    """
    feature = a.shape[0]
    rows = batch * sequence * sequence
    a = a[:, :rows].view(feature, batch, sequence, sequence)
    b = b[:, :rows].view(feature, batch, sequence, sequence)
    compiling = torch.compiler.is_compiling()
    update = (
        None
        if compiling
        else torch.empty(
            (batch, feature, sequence, sequence), dtype=a.dtype, device=a.device
        )
    )
    products = []
    for index in range(batch):
        lhs, rhs = a[:, index], b[:, index]
        if direction == "outgoing":
            rhs = rhs.transpose(1, 2)
        else:
            lhs = lhs.transpose(1, 2)
        if update is None:
            products.append(torch.bmm(lhs, rhs))
        else:
            torch.bmm(lhs, rhs, out=update[index])
    if update is None:
        update = torch.cat(products, dim=0).view(batch, feature, sequence, sequence)
    return update


def _eager_layer_norm_rows(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    layout: str,
    rows: int,
    padded: int,
) -> torch.Tensor:
    """Eager LayerNorm of ``rows`` pair rows into a ``[padded, D]`` buffer.

    ``x`` is the rank-3 input of :func:`layer_norm_transpose_into` for
    ``layout`` (``[B, N, D]``, ``[B, D, N]`` or ``[D, B, N]`` with
    ``B*N == rows``); the fused Triton kernel writes the normalized rows into
    the first ``rows`` of the buffer and the pad rows are zero (finite: the
    projection's zero mask turns them into exact zeros, the output tail's pad
    rows are sliced off).
    """
    width = weight.shape[0]
    if layout == "bnd->bnd":
        batch, columns = x.shape[0], x.shape[1]
    elif layout == "bdn->bnd":
        batch, columns = x.shape[0], x.shape[2]
    else:
        batch, columns = x.shape[1], x.shape[2]
    out = torch.empty((padded, width), dtype=x.dtype, device=x.device)
    if padded != rows:
        out[rows:].zero_()
    layer_norm_transpose_into(
        x,
        weight.to(dtype=x.dtype),
        bias.to(dtype=x.dtype),
        out[:rows].view(batch, columns, width),
        eps=eps,
        layout=layout,
    )
    return out


def _tri_mul_sm90_cutedsl_kf_inference(
    x: torch.Tensor,
    mask: torch.Tensor,
    norm_in_weight: torch.Tensor,
    norm_in_bias: torch.Tensor,
    p_in_weight: torch.Tensor,
    p_in_bias: torch.Tensor,
    g_in_weight: torch.Tensor,
    g_in_bias: torch.Tensor,
    norm_out_weight: torch.Tensor,
    norm_out_bias: torch.Tensor,
    p_out_weight: torch.Tensor,
    p_out_bias: torch.Tensor,
    g_out_weight: torch.Tensor,
    g_out_bias: torch.Tensor,
    direction: str,
    eps: float,
    owner: str,
) -> torch.Tensor:
    """The SM90 no-grad inference route for an admitted ``owner``.

    An explicitly prepared aligned cell uses the A5 projection in place of KF.
    Every stage works on the pair's flattened rows ``[B*S*S, C]``. The
    persistent projection (mask fused) and the fused output tail consume whole
    128-row tiles, so a cell whose row count is not a multiple of 128 is
    padded to the next tile (at most 127 zero rows, below 0.25 % of the row
    floor): the two LayerNorms write straight into the padded buffers (under
    torch.compile the LayerNorm output is concatenated with a zero block, which
    Inductor realizes in place; eagerly the fused Triton kernel writes the
    first ``rows`` of a zero-tailed buffer), the
    projection mask is padded with zeros so the pad rows' projections are
    exactly zero, and the output tail's pad rows are sliced off (a contiguous
    prefix, no copy). The padding never enters the contraction: an aligned cell
    contracts the contiguous ``[Ch, B, S, S]`` projections with one batched
    GEMM, a padded cell contracts each batch element's ``[Ch, S, S]`` slab with
    its own (:func:`_padded_feature_major_contraction`). Above its measured
    floor the output tail is the fused dual GEMM, below it the two-linear tail
    on the pair's rows. The two LayerNorms differ by mode: under torch.compile
    they stay compiler-visible and Inductor fuses them (LayerNorm-2 together
    with the permute of the contraction); an eager call runs the generic
    route's fused Triton ``layer_norm_transpose`` kernel instead, because
    ATen's eager LayerNorm is 4.9x slower than the Inductor kernel on these
    rows and its permuted LayerNorm-2 pays a strided copy (H200 at 1500 MHz,
    B4/S384: 1170 + 1591 + 996 us against 520 + 381 us; job 4169968).
    """
    del owner  # persistent policy, with an explicitly prepared aligned A5 substitution
    dtype = torch.bfloat16
    compiling = torch.compiler.is_compiling()
    batch, sequence, pair_width = int(x.shape[0]), int(x.shape[1]), int(x.shape[3])
    c_hidden = int(p_in_weight.shape[0]) // 2
    rows = batch * sequence * sequence
    padded = _persistent_padded_rows(rows)
    pad = padded - rows

    # LayerNorm-1 over the flat pair rows, into the tile-padded row space. Under
    # torch.compile the pad is a concatenation with a zero block: Inductor
    # realizes the LayerNorm kernel's output straight into the padded buffer
    # (no copy), exactly as it compiles the unpadded LayerNorm.
    x_rows = x.reshape(rows, pair_width)
    if compiling:
        x_in = torch.nn.functional.layer_norm(
            x_rows,
            (pair_width,),
            weight=norm_in_weight.to(dtype=dtype),
            bias=norm_in_bias.to(dtype=dtype),
            eps=eps,
        ).to(dtype=dtype)
        if pad:
            x_in = torch.cat(
                (x_in, torch.zeros((pad, pair_width), dtype=dtype, device=x.device))
            )
    else:
        x_in = _eager_layer_norm_rows(
            x_rows.view(1, rows, pair_width),
            norm_in_weight,
            norm_in_bias,
            eps,
            "bnd->bnd",
            rows,
            padded,
        ).to(dtype=dtype)

    # Gated, masked projection on whole row tiles. Only an explicitly prepared
    # aligned cell substitutes the training owner's A5 projection; a call with
    # symbolic sizes (default torch.compile after a shape change) names no cell
    # (and Dynamo cannot fold the lookup on SymInts), so it never does.
    mask_rows = mask.to(dtype=dtype).reshape(rows)
    if pad:
        mask_rows = torch.nn.functional.pad(mask_rows, (0, pad))
    else:
        mask_rows = mask_rows.contiguous()
    if (
        not pad
        and pair_width == 384
        and c_hidden == 256
        and has_static_value(batch)
        and has_static_value(sequence)
        and _inference_a5_projection_prepared(
            x.get_device(), batch, sequence, pair_width, c_hidden
        )
    ):
        gate_weight = g_in_weight.to(dtype=dtype)
        value_weight = p_in_weight.to(dtype=dtype)
        gate_bias = g_in_bias.to(dtype=dtype)
        value_bias = p_in_bias.to(dtype=dtype)
        # The training owner's CuTeDSL dual GEMM writes the same feature-major
        # a/b as the KF kernel; the split (a|b) parameters are the two contiguous
        # row halves of the packed 512-wide weights.
        projected_a, projected_b = (
            trimul_cutedsl_projection_training_split_parameters_no_logits(
                x_in.view(batch, sequence, sequence, pair_width),
                value_weight[:256],
                value_bias[:256],
                gate_weight[:256],
                gate_bias[:256],
                value_weight[256:].contiguous(),
                value_bias[256:].contiguous(),
                gate_weight[256:].contiguous(),
                gate_bias[256:].contiguous(),
                mask_rows.view(batch, sequence, sequence),
                direction == "outgoing",
            )
        )
    else:
        projected_a, projected_b = trimul_kf_inference_projection(
            x_in,
            g_in_weight.to(dtype=dtype),
            p_in_weight.to(dtype=dtype),
            g_in_bias.to(dtype=dtype),
            p_in_bias.to(dtype=dtype),
            mask_rows,
        )

    # Triangular contraction on the pair's rows only. The projections are
    # released here: the route's peak is the contraction stage.
    if pad:
        contracted = _padded_feature_major_contraction(
            projected_a, projected_b, batch, sequence, direction
        )  # [B, Ch, S, S]
        update = contracted.permute(0, 2, 3, 1)
        eager_layout = "bdn->bnd"
    else:
        contracted = _split_feature_major_contraction(
            projected_a.view(c_hidden, batch, sequence, sequence),
            projected_b.view(c_hidden, batch, sequence, sequence),
            direction,
        )  # [Ch, B, S, S]
        update = contracted.permute(1, 2, 3, 0)
        eager_layout = "dbn->bnd"
    del projected_a, projected_b

    # LayerNorm-2 into the tile-padded row space (compiled: over the permuted
    # contraction as on an aligned cell, then the zero block).
    if compiling:
        update_in = (
            torch.nn.functional.layer_norm(
                update,
                (c_hidden,),
                weight=norm_out_weight.to(dtype=dtype),
                bias=norm_out_bias.to(dtype=dtype),
                eps=eps,
            )
            .to(dtype=dtype)
            .reshape(rows, c_hidden)
        )
        if pad:
            update_in = torch.cat(
                (update_in, torch.zeros((pad, c_hidden), dtype=dtype, device=x.device))
            )
    else:
        update_in = _eager_layer_norm_rows(
            contracted.view(*contracted.shape[:2], sequence * sequence),
            norm_out_weight,
            norm_out_bias,
            eps,
            eager_layout,
            rows,
            padded,
        )
    del contracted, update

    # Output tail sigmoid(x_in Wg^T + bg) * (update Wu^T + bu): one fused FP32
    # dual GEMM above its measured row floor, else the two-linear tail.
    if _output_tail_cell_supported(batch, sequence) and _trimul_extension_available(
        "dual_gemm_x0_x1"
    ):
        out = trimul_cutedsl_x0x1_output_tail(
            x_in,
            update_in,
            g_out_weight.to(dtype=dtype),
            p_out_weight.to(dtype=dtype),
            g_out_bias.to(dtype=dtype),
            p_out_bias.to(dtype=dtype),
        )
        return out[:rows].view(batch, sequence, sequence, pair_width)
    projected = torch.nn.functional.linear(
        update_in[:rows], p_out_weight.to(dtype=dtype), p_out_bias.to(dtype=dtype)
    )
    gate = torch.sigmoid(
        torch.nn.functional.linear(
            x_in[:rows], g_out_weight.to(dtype=dtype), g_out_bias.to(dtype=dtype)
        )
    )
    return (projected * gate).view(batch, sequence, sequence, pair_width)


def _blackwell_inference_contract(
    x: torch.Tensor,
    mask: Optional[torch.Tensor],
    norm_in_weight: torch.Tensor,
    norm_in_bias: torch.Tensor,
    p_in_weight: torch.Tensor,
    p_in_bias: Optional[torch.Tensor],
    g_in_weight: torch.Tensor,
    g_in_bias: Optional[torch.Tensor],
    norm_out_weight: torch.Tensor,
    norm_out_bias: torch.Tensor,
    p_out_weight: torch.Tensor,
    p_out_bias: Optional[torch.Tensor],
    g_out_weight: torch.Tensor,
    g_out_bias: Optional[torch.Tensor],
    precision: int,
) -> Optional[tuple[tuple[int, int], int]]:
    """Metadata contract shared by the Blackwell owners and their native floor.

    Returns ``(capability, pair_width)`` for a no-grad (compiled or eager; never
    export or scripting), square BF16 (or BF16-autocast) call on an exact (10, 0),
    (10, 3) or (12, 0) device whose parameters have the RFD4 shapes with hidden width
    256,
    else ``None``. Capability is read once per device as a trace-time constant and
    never widened to a major version.
    """
    if (
        torch._jit_internal.is_scripting()
        or is_in_export_mode()
        or torch.is_grad_enabled()
        or x.device.type != "cuda"
        or x.ndim != 4
        or not all(type(dimension) is int for dimension in x.shape)
        or x.shape[1] != x.shape[2]
        or not x.is_contiguous()
    ):
        return None
    capability = trimul_blackwell_capability(x.device)
    if capability is None:
        return None
    autocast_enabled = torch.is_autocast_enabled()
    bf16_autocast = (
        autocast_enabled and torch.get_autocast_dtype("cuda") == torch.bfloat16
    )
    if autocast_enabled and not bf16_autocast:
        return None
    if x.dtype != torch.bfloat16 and not (bf16_autocast and x.dtype == torch.float32):
        return None
    if precision not in (Precision.NONE.value, Precision.DEFAULT.value):
        return None
    if (
        mask is None
        or mask.shape != x.shape[:-1]
        or mask.device != x.device
        or not mask.is_contiguous()
        or mask.requires_grad
        or (
            mask.dtype != torch.bfloat16
            and not (bf16_autocast and mask.dtype == torch.float32)
        )
    ):
        return None
    if any(bias is None for bias in (p_in_bias, g_in_bias, p_out_bias, g_out_bias)):
        return None
    pair_width = int(x.shape[3])
    tensors_and_shapes = (
        (norm_in_weight, (pair_width,)),
        (norm_in_bias, (pair_width,)),
        (p_in_weight, (512, pair_width)),
        (p_in_bias, (512,)),
        (g_in_weight, (512, pair_width)),
        (g_in_bias, (512,)),
        (norm_out_weight, (256,)),
        (norm_out_bias, (256,)),
        (p_out_weight, (pair_width, 256)),
        (p_out_bias, (pair_width,)),
        (g_out_weight, (pair_width, pair_width)),
        (g_out_bias, (pair_width,)),
    )
    allowed_dtypes = (
        (torch.bfloat16, torch.float32) if bf16_autocast else (torch.bfloat16,)
    )
    if not all(
        tensor.shape == shape
        and tensor.device == x.device
        and tensor.dtype in allowed_dtypes
        for tensor, shape in tensors_and_shapes
    ):
        return None
    # The LayerNorm affines stay visible to Inductor; every operand that can reach a
    # custom ABI must be contiguous.
    if not all(
        tensor.is_contiguous()
        for tensor in (
            p_in_weight,
            p_in_bias,
            g_in_weight,
            g_in_bias,
            p_out_weight,
            p_out_bias,
            g_out_weight,
            g_out_bias,
        )
    ):
        return None
    return capability, pair_width


def _use_blackwell_inference_route(
    x: torch.Tensor,
    mask: Optional[torch.Tensor],
    norm_in_weight: torch.Tensor,
    norm_in_bias: torch.Tensor,
    p_in_weight: torch.Tensor,
    p_in_bias: Optional[torch.Tensor],
    g_in_weight: torch.Tensor,
    g_in_bias: Optional[torch.Tensor],
    norm_out_weight: torch.Tensor,
    norm_out_bias: torch.Tensor,
    p_out_weight: torch.Tensor,
    p_out_bias: Optional[torch.Tensor],
    g_out_weight: torch.Tensor,
    g_out_bias: Optional[torch.Tensor],
    precision: int,
) -> bool:
    """Whether the embedded Blackwell owners admit this call.

    (10, 0) and (10, 3), each with its own SASS image: the Kernel Factory input
    projection (pair width 256/384/512, hidden 256, ``B*S*S`` a multiple of 256) and
    the output tail (pair 384, ``B*S*S`` a multiple of 128). Both stages require
    at least ``2**17`` rows.
    (12, 0): the fused Triton projection owner (``trimul_sm120_projection_triton``:
    hidden 256, pair width 128..512 in steps of 64, ``B >= 1``, ``S >= 64``,
    ``B*S*S`` a multiple of 64 from ``2**15`` rows) and the output tail (pair 384,
    the same cell bounds below ``2**31`` rows, with per-launch row chunking).
    With both implementations installed, every admitted pair-384 tail cell
    also has a projection owner. Missing implementations may leave one stage
    on the reference in compiled mode.
    A compiled call is admitted when either stage has an owner: the other stage
    runs its compiler-visible reference formula inside
    :func:`_tri_mul_blackwell_inference` and Inductor fuses it. On (12, 0) the
    projection alone measured 1.66-1.69x (pair 256) and 1.45-1.52x (pair 512)
    over RFD4's compiled module against 1.20-1.30x for the reference formula
    (RTX PRO 6000 at 2250 MHz, job 4172895, B 1..16 x S 128..512). An eager call
    is admitted only when both stages have an owner: its glue is plain eager
    PyTorch, and a reference stage would run unfused, slower than the generic
    route it replaces.
    """
    if not CUEQ_TRIMUL_BLACKWELL_INFERENCE:
        return False
    contract = _blackwell_inference_contract(
        x,
        mask,
        norm_in_weight,
        norm_in_bias,
        p_in_weight,
        p_in_bias,
        g_in_weight,
        g_in_bias,
        norm_out_weight,
        norm_out_bias,
        p_out_weight,
        p_out_bias,
        g_out_weight,
        g_out_bias,
        precision,
    )
    if contract is None:
        return False
    capability, pair_width = contract
    batch, sequence = int(x.shape[0]), int(x.shape[1])
    projection_admitted, tail_admitted = _blackwell_stage_owners(
        capability, batch, sequence, pair_width, 256
    )
    if not torch.compiler.is_compiling():
        return projection_admitted and tail_admitted
    return projection_admitted or tail_admitted


def _tri_mul_blackwell_inference(
    x: torch.Tensor,
    mask: torch.Tensor,
    norm_in_weight: torch.Tensor,
    norm_in_bias: torch.Tensor,
    p_in_weight: torch.Tensor,
    p_in_bias: torch.Tensor,
    g_in_weight: torch.Tensor,
    g_in_bias: torch.Tensor,
    norm_out_weight: torch.Tensor,
    norm_out_bias: torch.Tensor,
    p_out_weight: torch.Tensor,
    p_out_bias: torch.Tensor,
    g_out_weight: torch.Tensor,
    g_out_bias: torch.Tensor,
    direction: str,
    eps: float,
) -> torch.Tensor:
    """Compiler-visible TriMul around the embedded Blackwell owners.

    Each owner is asked with its metadata-only ``route_supported``; a stage it
    declines runs the reference formula of :func:`_tri_mul_torch` so the graph
    stays whole. Owned stages retain their documented, validated rounding
    contracts, which are not bitwise identical to the reference. The two LayerNorms are
    ATen calls under torch.compile (Inductor fuses them) and the fused Triton
    ``layer_norm_transpose`` in an eager call, as in the SM90 route.
    """
    dtype = torch.bfloat16
    compiling = torch.compiler.is_compiling()
    if compiling:
        x_in = torch.nn.functional.layer_norm(
            x,
            x.shape[-1:],
            weight=norm_in_weight.to(dtype=dtype),
            bias=norm_in_bias.to(dtype=dtype),
            eps=eps,
        ).to(dtype=dtype)
    else:
        x_in = layer_norm_transpose(
            x,
            norm_in_weight.to(dtype=x.dtype),
            norm_in_bias.to(dtype=x.dtype),
            eps=eps,
            layout="bijd->bijd",
        ).to(dtype=dtype)
    x_projection = x_in.contiguous()
    gate_weight = g_in_weight.to(dtype=dtype)
    value_weight = p_in_weight.to(dtype=dtype)
    gate_bias = g_in_bias.to(dtype=dtype)
    value_bias = p_in_bias.to(dtype=dtype)
    projection_mask = mask.to(dtype=dtype).contiguous()
    if trimul_sm100_inference_route_supported(
        x_projection, gate_weight, value_weight, gate_bias, value_bias, projection_mask
    ):
        projected_a, projected_b = trimul_sm100_inference_projection(
            x_projection,
            gate_weight,
            value_weight,
            gate_bias,
            value_bias,
            projection_mask,
        )
        update = _split_feature_major_contraction(
            projected_a, projected_b, direction
        ).permute(1, 2, 3, 0)
    elif trimul_sm120_projection_route_supported(
        x_projection, gate_weight, value_weight, gate_bias, value_bias, projection_mask
    ):
        # (12, 0): one fused Triton dual GEMM writes the masked, gated feature-major
        # halves directly (1794 B/row) instead of the compiled reference's two BF16
        # [R, 512] GEMM outputs plus a pointwise re-read (6658 B/row).
        projected_a, projected_b = trimul_sm120_inference_projection(
            x_projection,
            gate_weight,
            value_weight,
            gate_bias,
            value_bias,
            projection_mask,
        )
        update = _split_feature_major_contraction(
            projected_a, projected_b, direction
        ).permute(1, 2, 3, 0)
    else:
        projected = torch.nn.functional.linear(
            x_projection, value_weight, value_bias
        ) * torch.sigmoid(
            torch.nn.functional.linear(x_projection, gate_weight, gate_bias)
        )
        projected = projected * projection_mask.unsqueeze(-1)
        a, b = torch.chunk(projected, 2, dim=-1)
        if direction == "outgoing":
            update = torch.matmul(a.permute(0, 3, 1, 2), b.permute(0, 3, 2, 1))
        else:
            update = torch.matmul(a.permute(0, 3, 2, 1), b.permute(0, 3, 1, 2))
        update = update.permute(0, 2, 3, 1)
    if compiling:
        update = torch.nn.functional.layer_norm(
            update,
            update.shape[-1:],
            weight=norm_out_weight.to(dtype=dtype),
            bias=norm_out_bias.to(dtype=dtype),
            eps=eps,
        ).to(dtype=dtype)
    else:
        # the contraction is a permuted view of a contiguous feature-major tensor:
        # [D, B, I, J] from the owners' batched GEMM, [B, D, I, J] from the
        # reference matmul; the fused kernel normalizes over D and writes
        # [B, I, J, D] in one pass from either
        feature_major = update.permute(3, 0, 1, 2)
        if feature_major.is_contiguous():
            layout = "dbij->bijd"
        else:
            feature_major = update.permute(0, 3, 1, 2)
            layout = "bdij->bijd"
        update = layer_norm_transpose(
            feature_major,
            norm_out_weight.to(dtype=dtype),
            norm_out_bias.to(dtype=dtype),
            eps=eps,
            layout=layout,
        )
    gate_out_weight = g_out_weight.to(dtype=dtype)
    update_out_weight = p_out_weight.to(dtype=dtype)
    gate_out_bias = g_out_bias.to(dtype=dtype)
    update_out_bias = p_out_bias.to(dtype=dtype)
    update = update.contiguous()
    if trimul_output_tail_route_supported(
        x_projection,
        update,
        gate_out_weight,
        update_out_weight,
        gate_out_bias,
        update_out_bias,
    ):
        return trimul_output_tail_blackwell(
            x_projection,
            update,
            gate_out_weight,
            update_out_weight,
            gate_out_bias,
            update_out_bias,
        )
    projected = torch.nn.functional.linear(update, update_out_weight, update_out_bias)
    gate = torch.sigmoid(
        torch.nn.functional.linear(x_in, gate_out_weight, gate_out_bias)
    )
    return projected * gate


def _prod(nums):
    out = 1
    for n in nums:
        out = out * n
    return out


def ensure_dims(ten: torch.Tensor, n: int) -> torch.Tensor:
    """Ensure tensor has exactly n dimensions by adding or collapsing dimensions as needed.

    If tensor has fewer than n dimensions, adds 1-sized dimensions at the beginning.
    If tensor has more than n dimensions, collapses leading dimensions into the first dimension.

    Args:
        ten: Input tensor
        n: Target number of dimensions

    Returns:
        Tensor with exactly n dimensions
    """
    current_dims = len(ten.shape)

    if current_dims < n:
        # Add 1-sized dimensions at the beginning
        while len(ten.shape) < n:
            ten = ten.unsqueeze(0)
    elif current_dims > n:
        # Collapse leading dimensions into the first dimension
        # Keep the last n-1 dimensions as they are
        ten = ten.flatten(0, current_dims - n)

    return ten


def _calculate_fan(linear_weight_shape, fan="fan_in"):
    fan_out, fan_in = linear_weight_shape
    if fan == "fan_in":
        f = fan_in
    elif fan == "fan_out":
        f = fan_out
    elif fan == "fan_avg":
        f = (fan_in + fan_out) / 2
    else:
        raise ValueError("Invalid fan option")
    return f


def trunc_normal_init_(weights, scale=1.0, fan="fan_in"):
    shape = weights.shape
    f = _calculate_fan(shape, fan)
    scale = scale / max(1, f)
    a = -2
    b = 2
    if truncnorm is not None and np is not None:
        std = math.sqrt(scale) / truncnorm.std(a=a, b=b, loc=0, scale=1)
        size = _prod(shape)
        samples = truncnorm.rvs(a=a, b=b, loc=0, scale=std, size=size)
        samples = np.reshape(samples, shape)
        with torch.no_grad():
            weights.copy_(torch.tensor(samples, device=weights.device))
    else:
        # Exact standard deviation of standard normal truncated to [-2, 2]
        std = math.sqrt(scale) / 0.87962566103423978
        with torch.no_grad():
            torch.nn.init.trunc_normal_(weights, mean=0.0, std=std, a=a * std, b=b * std)


def lecun_normal_init_(weights):
    trunc_normal_init_(weights, scale=1.0)


def bias_init_zero_(bias):
    with torch.no_grad():
        bias.fill_(0.0)


def bias_init_one_(bias):
    with torch.no_grad():
        bias.fill_(1.0)


@torch.library.custom_op("cuequivariance::tri_mul_update", mutates_args=())
def _(
    x: torch.Tensor,
    mask: torch.Tensor,
    norm_in_weight: torch.Tensor,
    norm_in_bias: torch.Tensor,
    p_in_weight: torch.Tensor,
    p_in_bias: torch.Tensor,
    g_in_weight: torch.Tensor,
    g_in_bias: torch.Tensor,
    norm_out_weight: torch.Tensor,
    norm_out_bias: torch.Tensor,
    p_out_weight: torch.Tensor,
    p_out_bias: torch.Tensor,
    g_out_weight: torch.Tensor,
    g_out_bias: torch.Tensor,
    direction: str,
    eps: float,
    precision: int,
    valid_optional_inputs: int,
) -> torch.Tensor:
    return _tri_mul_update(
        x,
        mask if valid_optional_inputs & 0x1 else None,
        norm_in_weight,
        norm_in_bias,
        p_in_weight,
        p_in_bias if valid_optional_inputs & 0x2 else None,
        g_in_weight,
        g_in_bias if valid_optional_inputs & 0x4 else None,
        norm_out_weight,
        norm_out_bias,
        p_out_weight,
        p_out_bias if valid_optional_inputs & 0x8 else None,
        g_out_weight,
        g_out_bias if valid_optional_inputs & 0x10 else None,
        direction,
        eps,
        precision,
    )


@torch.library.register_fake("cuequivariance::tri_mul_update")
def _(
    x: torch.Tensor,
    mask: torch.Tensor,
    norm_in_weight: torch.Tensor,
    norm_in_bias: torch.Tensor,
    p_in_weight: torch.Tensor,
    p_in_bias: torch.Tensor,
    g_in_weight: torch.Tensor,
    g_in_bias: torch.Tensor,
    norm_out_weight: torch.Tensor,
    norm_out_bias: torch.Tensor,
    p_out_weight: torch.Tensor,
    p_out_bias: torch.Tensor,
    g_out_weight: torch.Tensor,
    g_out_bias: torch.Tensor,
    direction: str,
    eps: float,
    precision: int,
    valid_optional_inputs: int,
) -> torch.Tensor:
    return torch.empty_like(x)


def _tri_mul_update_dispatch(
    x: torch.Tensor,
    mask: Optional[torch.Tensor],
    norm_in_weight: torch.Tensor,
    norm_in_bias: torch.Tensor,
    p_in_weight: torch.Tensor,
    p_in_bias: Optional[torch.Tensor],
    g_in_weight: torch.Tensor,
    g_in_bias: Optional[torch.Tensor],
    norm_out_weight: torch.Tensor,
    norm_out_bias: torch.Tensor,
    p_out_weight: torch.Tensor,
    p_out_bias: Optional[torch.Tensor],
    g_out_weight: torch.Tensor,
    g_out_bias: Optional[torch.Tensor],
    direction: str,
    eps: float,
    precision: int,
) -> torch.Tensor:
    if is_in_export_mode():
        valid_optional_inputs = [True, True, True, True, True]
        dummy_mask = x.new_empty((1, 8), requires_grad=False)
        dummy_bias = x.new_empty((1, 8), requires_grad=False)
        if mask is None:
            mask = dummy_mask
            valid_optional_inputs[0] = False
        if p_in_bias is None:
            p_in_bias = dummy_bias
            valid_optional_inputs[1] = False
        if g_in_bias is None:
            g_in_bias = dummy_bias
            valid_optional_inputs[2] = False
        if p_out_bias is None:
            p_out_bias = dummy_bias
            valid_optional_inputs[3] = False
        if g_out_bias is None:
            g_out_bias = dummy_bias
            valid_optional_inputs[4] = False

        return torch.ops.cuequivariance.tri_mul_update(
            x,
            mask,
            norm_in_weight,
            norm_in_bias,
            p_in_weight,
            p_in_bias,
            g_in_weight,
            g_in_bias,
            norm_out_weight,
            norm_out_bias,
            p_out_weight,
            p_out_bias,
            g_out_weight,
            g_out_bias,
            direction,
            eps,
            precision,
            sum(int(b) << i for i, b in enumerate(valid_optional_inputs)),  # bitmask
        )

    return _tri_mul_update(
        x,
        mask,
        norm_in_weight,
        norm_in_bias,
        p_in_weight,
        p_in_bias,
        g_in_weight,
        g_in_bias,
        norm_out_weight,
        norm_out_bias,
        p_out_weight,
        p_out_bias,
        g_out_weight,
        g_out_bias,
        direction,
        eps,
        precision,
    )


def _tri_mul_mxfp8_cutlass_eager_impl(
    x: torch.Tensor,
    mask: Optional[torch.Tensor],
    g_in_weight: torch.Tensor,
    p_in_weight: torch.Tensor,
    g_in_bias: Optional[torch.Tensor],
    p_in_bias: Optional[torch.Tensor],
    direction: str,
) -> torch.Tensor:
    payload, scale = fused_sigmoid_gated_dual_gemm_mxfp8(
        x,
        g_in_weight,
        p_in_weight,
        mask,
        transpose_out=True,
        precision=None,
        b1=g_in_bias,
        b2=p_in_bias,
        scale_layout="swizzled",
        orientation=direction,
    )
    return triangle_mxfp8_einsum(
        payload,
        scale,
        direction=direction,
        backend="cutlass",
    )


def _owner_call_boundary(
    x: torch.Tensor, mask: Optional[torch.Tensor], precision: Optional[int]
) -> bool:
    """Whether a call is inside the inference owners' shared call boundary.

    No grad, default precision, a square 4-D CUDA ``x`` on SM90, an exact
    Blackwell owner capability or the exact (10, 7) library route, in BF16 (or
    FP32 under BF16 autocast) and, if a
    mask is given, a real non-differentiable ``[B, S, S]`` mask on the same device.
    Shape, layout and parameters are decided later by
    each owner; this is only the region in which the equivalent public
    spellings of one call (see :func:`_owner_call_spelling`) are normalised.
    """
    if (
        torch._jit_internal.is_scripting()
        or is_in_export_mode()
        or torch.is_grad_enabled()
        or precision not in (Precision.NONE.value, Precision.DEFAULT.value)
        or x.device.type != "cuda"
        or x.ndim != 4
        or x.shape[1] != x.shape[2]
    ):
        return False
    bf16_autocast = _sm90_bf16_autocast()
    if torch.is_autocast_enabled() and not bf16_autocast:
        return False
    if x.dtype != torch.bfloat16 and not (bf16_autocast and x.dtype == torch.float32):
        return False
    if not (
        _sm90_device(x.device)
        or trimul_blackwell_capability(x.device) is not None
        or trimul_sm107_inference_device(x.device)
    ):
        return False
    return mask is None or (
        mask.shape == x.shape[:-1]
        and mask.device == x.device
        and not mask.requires_grad
        and not mask.is_complex()
    )


def _owner_mask_spelling(
    x: torch.Tensor, mask: Optional[torch.Tensor], precision: Optional[int]
) -> Optional[torch.Tensor]:
    """The owners' spelling of an inference call's mask, or the mask unchanged.

    Inside :func:`_owner_call_boundary`, ``None`` (every pair position valid) is
    the all-ones BF16 mask and a mask of another real dtype (bool, integer,
    FP16, or FP32 outside autocast) is rounded once to a contiguous BF16 mask,
    exactly as the owners round it at their load sites; a BF16 mask, or an FP32
    mask under BF16 autocast, is returned as is. The mask is ``B*S*S`` elements,
    two bytes each, so the spelling costs one small fill or cast per call.
    Outside the boundary the mask is returned unchanged and the route is
    unaffected. :func:`_owner_mask_admitted` is this function's metadata twin.
    """
    if not _owner_call_boundary(x, mask, precision):
        return mask
    if mask is None:
        return torch.ones(x.shape[:-1], dtype=torch.bfloat16, device=x.device)
    if mask.dtype in _sm90_inference_dtypes():
        return mask
    return mask.to(dtype=torch.bfloat16, memory_format=torch.contiguous_format)


def _owner_mask_admitted(x: torch.Tensor, mask: Optional[torch.Tensor]) -> bool:
    """Whether the mask, as :func:`_owner_mask_spelling` would spell it, passes
    the mask half of :func:`_sm90_inference_call` -- decided from metadata alone.

    The metadata twin of the spelling, for the public query: nothing is
    allocated, converted or copied. Inside the owners' boundary ``None`` and a
    mask of another real dtype are spelled as fresh contiguous BF16 masks and
    pass; a BF16 mask (or an FP32 mask under BF16 autocast) is used as it is
    and passes only if contiguous. The caller checks the pair/mode boundary;
    singleton batch dimensions are inferred as at the public entry.
    """
    if mask is None:
        return True
    pair_shape = (1, *x.shape) if x.ndim == 3 else x.shape
    mask_shape = (1, *mask.shape) if mask.ndim == 2 else mask.shape
    return (
        mask_shape == pair_shape[:-1]
        and mask.device == x.device
        and not mask.requires_grad
        and not mask.is_complex()
        and (mask.dtype not in _sm90_inference_dtypes() or mask.is_contiguous())
    )


def _owner_call_spelling(
    x: torch.Tensor,
    mask: Optional[torch.Tensor],
    precision: Optional[int],
    p_in_weight: torch.Tensor,
    p_in_bias: Optional[torch.Tensor],
    g_in_weight: torch.Tensor,
    g_in_bias: Optional[torch.Tensor],
    p_out_weight: torch.Tensor,
    p_out_bias: Optional[torch.Tensor],
    g_out_weight: torch.Tensor,
    g_out_bias: Optional[torch.Tensor],
) -> tuple[Optional[torch.Tensor], ...]:
    """Normalise the equivalent public spellings of one no-grad inference call.

    Returns ``(mask, p_in_bias, g_in_bias, p_out_bias, g_out_bias)``: the mask as
    :func:`_owner_mask_spelling` spells it and every missing projection bias as
    a zero bias in its weight's dtype (the kernels add the bias, so a zero bias
    is exact and a ``Linear(bias=False)`` module reaches the same owners as one
    with biases). The metadata-only query of the owners that take spelled inputs runs
    first (the (10, 7) library route was decided before this point): switch-, call- or
    shape-declined inputs are returned unchanged, without fills or casts.
    Parameter shapes and layouts are still checked after spelling.
    """
    if not _spelled_owner_is_supported(
        x, mask=mask, c_hidden=p_in_weight.shape[0] // 2, precision=precision
    ):
        return mask, p_in_bias, g_in_bias, p_out_bias, g_out_bias
    biases = tuple(
        weight.new_zeros(weight.shape[0]) if bias is None else bias
        for weight, bias in (
            (p_in_weight, p_in_bias),
            (g_in_weight, g_in_bias),
            (p_out_weight, p_out_bias),
            (g_out_weight, g_out_bias),
        )
    )
    return (_owner_mask_spelling(x, mask, precision), *biases)


def _sm107_inference_owner(
    x: torch.Tensor,
    mask: Optional[torch.Tensor],
    precision: Optional[int],
    norm_in_weight: torch.Tensor,
    norm_in_bias: torch.Tensor,
    p_in_weight: torch.Tensor,
    p_in_bias: Optional[torch.Tensor],
    g_in_weight: torch.Tensor,
    g_in_bias: Optional[torch.Tensor],
    norm_out_weight: torch.Tensor,
    norm_out_bias: torch.Tensor,
    p_out_weight: torch.Tensor,
    p_out_bias: Optional[torch.Tensor],
    g_out_weight: torch.Tensor,
    g_out_bias: Optional[torch.Tensor],
    direction: str,
) -> bool:
    """Whether the (10, 7) library route takes this call, from metadata alone.

    The owners' call boundary with a BF16 pair (the library reads ``x`` as it is), then
    the route's own contract and admission (:func:`trimul_sm107_inference_route_supported`)
    on the raw optional inputs: absent projection biases select the library's no-bias
    kernels instead of being spelled as zeros.
    """
    return bool(
        _owner_call_boundary(x, mask, precision)
        and x.dtype == torch.bfloat16
        and trimul_sm107_inference_route_supported(
            x,
            mask,
            norm_in_weight,
            norm_in_bias,
            p_in_weight,
            p_in_bias,
            g_in_weight,
            g_in_bias,
            norm_out_weight,
            norm_out_bias,
            p_out_weight,
            p_out_bias,
            g_out_weight,
            g_out_bias,
            direction,
        )
    )


def _sm107_inference_owned(
    x: torch.Tensor,
    mask: Optional[torch.Tensor],
    precision: Optional[int],
    norm_in_weight: torch.Tensor,
    norm_in_bias: torch.Tensor,
    p_in_weight: torch.Tensor,
    p_in_bias: Optional[torch.Tensor],
    g_in_weight: torch.Tensor,
    g_in_bias: Optional[torch.Tensor],
    norm_out_weight: torch.Tensor,
    norm_out_bias: torch.Tensor,
    p_out_weight: torch.Tensor,
    p_out_bias: Optional[torch.Tensor],
    g_out_weight: torch.Tensor,
    g_out_bias: Optional[torch.Tensor],
    direction: str,
) -> bool:
    """Whether the (10, 7) library route will take this call in :func:`_tri_mul_update`: the CC 10.7
    order of the public entry in auto mode, where the library is asked before the Kernel Factory hook
    and the hook keeps every call the library does not take at admission. A decline after admission (a
    recoverable pre-launch failure) continues to the previous path as before, not to the hook; forced
    mode keeps its run-KF-or-raise contract.

    The dispatcher's own decision (:func:`_sm107_inference_owner`) as ``_tri_mul_update`` meets it: a
    training context is never the library's, and grad mode with no tensor requiring grad is the frozen
    call it re-enters under ``torch.no_grad``. One cached device check on every other device; fail-closed.
    """
    if x.device.type != "cuda" or not _owner_or_none(
        trimul_sm107_inference_device, x.device
    ):
        return False
    parameters = (
        norm_in_weight,
        norm_in_bias,
        p_in_weight,
        p_in_bias,
        g_in_weight,
        g_in_bias,
        norm_out_weight,
        norm_out_bias,
        p_out_weight,
        p_out_bias,
        g_out_weight,
        g_out_bias,
    )
    if torch.is_grad_enabled():
        if _is_training_context(x, mask, *parameters):
            return False
        with torch.no_grad():
            return bool(
                _owner_or_none(
                    _sm107_inference_owner, x, mask, precision, *parameters, direction
                )
            )
    return bool(
        _owner_or_none(
            _sm107_inference_owner, x, mask, precision, *parameters, direction
        )
    )


def _kf_inference_slot(device: torch.device) -> bool:
    """Whether a Kernel Factory inference kernel is registered for ``device``'s compute capability, the
    hook's own first check: only then can the hook take a call the (10, 7) library would, so only then is
    the CC 10.7 order evaluated (a cached trace-time constant)."""
    kf = _kf_module()
    return bool(kf.registry.has_kernel(device, kf.shapes.INFERENCE))


def _tri_mul_update(
    x: torch.Tensor,
    mask: Optional[torch.Tensor],
    norm_in_weight: torch.Tensor,
    norm_in_bias: torch.Tensor,
    p_in_weight: torch.Tensor,
    p_in_bias: Optional[torch.Tensor],
    g_in_weight: torch.Tensor,
    g_in_bias: Optional[torch.Tensor],
    norm_out_weight: torch.Tensor,
    norm_out_bias: torch.Tensor,
    p_out_weight: torch.Tensor,
    p_out_bias: Optional[torch.Tensor],
    g_out_weight: torch.Tensor,
    g_out_bias: Optional[torch.Tensor],
    direction: str,
    eps: float,
    precision: Optional[int],
) -> torch.Tensor:
    seq_len = x.shape[-2]
    mxfp8_shape_fallback = precision == TRIMUL_PRECISION_MXFP8 and seq_len % 32 != 0
    if mxfp8_shape_fallback:
        warn_eager_only(
            "precision='mxfp8' requires sequence length to be divisible by 32; "
            f"got S={seq_len}. Falling back to bfloat16 for this call.",
            stacklevel=2,
        )

    parameters = (
        norm_in_weight,
        norm_in_bias,
        p_in_weight,
        p_in_bias,
        g_in_weight,
        g_in_bias,
        norm_out_weight,
        norm_out_bias,
        p_out_weight,
        p_out_bias,
        g_out_weight,
        g_out_bias,
    )
    # Grad mode is decided by the tensors, not by the global switch alone: a
    # call under torch.enable_grad in which nothing requires grad (a frozen
    # model evaluated without torch.no_grad) cannot need a backward, so it is
    # the same inference call and takes the same owners. The owners' custom ops
    # are no-grad-only, hence the re-entry under torch.no_grad (a trace-time
    # constant under static-shape Dynamo, like the owners' other gates).
    if torch.is_grad_enabled() and not _is_training_context(x, mask, *parameters):
        with torch.no_grad():
            return _tri_mul_update(x, mask, *parameters, direction, eps, precision)
    # The (10, 7) library route is asked before the shared spelling: absent projection
    # biases are a key axis of its kernels and stay absent.
    if _owner_or_none(
        _sm107_inference_owner, x, mask, precision, *parameters, direction
    ):
        try:
            return trimul_sm107_inference(x, mask, *parameters, direction, eps)
        except TrimulSm107PreLaunchError:
            pass  # the cell is declined for the process (logged by the route): the previous path follows
    # Spell optional inputs only after metadata admits a possible owner.
    # Declined calls keep their original mask and biases without allocations;
    # the owner's parameter checks follow normalization.
    mask, p_in_bias, g_in_bias, p_out_bias, g_out_bias = _owner_call_spelling(
        x,
        mask,
        precision,
        p_in_weight,
        p_in_bias,
        g_in_weight,
        g_in_bias,
        p_out_weight,
        p_out_bias,
        g_out_weight,
        g_out_bias,
    )
    parameters = (
        norm_in_weight,
        norm_in_bias,
        p_in_weight,
        p_in_bias,
        g_in_weight,
        g_in_bias,
        norm_out_weight,
        norm_out_bias,
        p_out_weight,
        p_out_bias,
        g_out_weight,
        g_out_bias,
    )
    no_owner_path = _no_owner_path(x, int(p_in_weight.shape[0]) // 2, precision)
    if not torch._jit_internal.is_scripting() and not torch.compiler.is_compiling():
        # Eager. An owner cell never waits for a formula: at B16/S80 and B28/S64
        # the SM90 owners run 2.9-3.1x faster than the eager formula (H200 at
        # 1500 MHz, job 4170357); a cell no owner takes runs the path of
        # :func:`_no_owner_path` (reference below the rows floor, generic above).
        if (
            no_owner_path == "reference"
            and _sm90_inference_owner(x, mask, precision, *parameters) is None
            and _owner_or_none(
                _blackwell_public_inference_owner,
                x,
                direction,
                mask,
                c_hidden=int(p_in_weight.shape[0]) // 2,
                precision=precision,
            )
            is None
        ):
            return _tri_mul_torch(
                x,
                direction,
                mask,
                eps=eps,
                **_reference_weights(
                    norm_in_weight,
                    norm_in_bias,
                    p_in_weight,
                    p_in_bias,
                    g_in_weight,
                    g_in_bias,
                    norm_out_weight,
                    norm_out_bias,
                    p_out_weight,
                    p_out_bias,
                    g_out_weight,
                    g_out_bias,
                ),
            )

    # Blackwell (exact (10, 0) / (10, 3) / (12, 0)) inference owners behind closed-form
    # admission; inference-only and fail closed. A cell no owner admits runs the
    # path of :func:`_no_owner_path` below (the compiled reference under
    # torch.compile, the rows-floor rule eagerly).
    blackwell_arguments = (
        x,
        mask,
        norm_in_weight,
        norm_in_bias,
        p_in_weight,
        p_in_bias,
        g_in_weight,
        g_in_bias,
        norm_out_weight,
        norm_out_bias,
        p_out_weight,
        p_out_bias,
        g_out_weight,
        g_out_bias,
        precision,
    )
    if _use_blackwell_inference_route(*blackwell_arguments):
        if any(
            value is None
            for value in (mask, p_in_bias, g_in_bias, p_out_bias, g_out_bias)
        ):
            raise RuntimeError("Blackwell inference selector admitted a missing tensor")
        return _tri_mul_blackwell_inference(
            x,
            mask,
            norm_in_weight,
            norm_in_bias,
            p_in_weight,
            p_in_bias,
            g_in_weight,
            g_in_bias,
            norm_out_weight,
            norm_out_bias,
            p_out_weight,
            p_out_bias,
            g_out_weight,
            g_out_bias,
            direction,
            eps,
        )

    # SM90 no-grad inference route (torch.compile and eager): a cell an owner
    # takes runs the SM90 kernels in both modes.
    owner = _sm90_inference_owner(x, mask, precision, *parameters)
    if owner is not None:
        return _tri_mul_sm90_cutedsl_kf_inference(
            x, mask, *parameters, direction, eps, owner
        )

    # Every compiled BF16 call no owner takes runs the compiler-visible
    # reference formula, on every architecture and at every pair width, with or
    # without grad: in inference its one fused N = 4*c_hidden projection GEMM +
    # fused gate compile FASTER than the caller's own module, in training it
    # compiles to the caller's own graph (parity), while the generic Triton
    # route's gated dual GEMM (and its backward) loses to the cuBLAS GEMMs it
    # replaces. Measured against RFD4's compiled module (fullgraph, no CUDA
    # graphs, BF16 pair / FP32 parameters under autocast, fresh process per
    # arm, B {1, 4, 16} x S {128, 384, 1024} x Cz {256, 384, 512}, Ch 256;
    # ratio = module / path). Inference: L40S (8, 9) at 2100 MHz reference
    # 1.10-1.50x vs generic 0.60-0.87x (job 4171480); A100 (8, 0) at 1410 MHz
    # reference 1.13-1.30x vs generic 0.58-0.88x (job 4171482); H200 (9, 0) at
    # 1500 MHz, Cz 256 / 512 reference 1.16-1.32x vs generic 0.62-0.83x (job
    # 4171481). Training (fwd + bwd): H200 declined cells reference 0.98-1.01x
    # vs generic 0.61-0.82x (job 4171481); L40S reference 1.00x vs generic
    # 0.70-0.78x (job 4171916). Eager calls above the rows floor keep the
    # generic route, whose fused kernels beat the unfused eager formula there;
    # MXFP8/IEEE, FP16 and FP32-without-autocast calls continue on the generic
    # route.
    if no_owner_path == "reference":
        return _tri_mul_torch(
            x,
            direction,
            mask,
            eps=eps,
            **_reference_weights(*parameters),
        )

    # Continue with the generic implementation.
    # Input normalization
    x = layer_norm_transpose(
        x, norm_in_weight, norm_in_bias, eps=eps, layout="bijd->bijd"
    )
    x_in = x

    mxfp8_backend = (
        triangle_mxfp8_select_backend(seq_len, direction, device=x.device)
        if precision == TRIMUL_PRECISION_MXFP8
        else "bf16"
    )
    mxfp8_training_fallback = (
        precision == TRIMUL_PRECISION_MXFP8
        and mxfp8_backend == "cutlass"
        and _is_training_context(
            x,
            mask,
            norm_in_weight,
            norm_in_bias,
            p_in_weight,
            p_in_bias,
            g_in_weight,
            g_in_bias,
            norm_out_weight,
            norm_out_bias,
            p_out_weight,
            p_out_bias,
            g_out_weight,
            g_out_bias,
        )
    )
    if mxfp8_training_fallback:
        warn_eager_only(
            "precision='mxfp8' does not support training "
            "(requires_grad=True) yet; falling back to bfloat16 for this call. "
            "MXFP8 acceleration is inference-only until the backward path lands.",
            stacklevel=2,
        )

    use_mxfp8_cutlass = (
        precision == TRIMUL_PRECISION_MXFP8
        and mxfp8_backend == "cutlass"
        and not mxfp8_training_fallback
    )

    # MXFP8 only accelerates the first projection (the cutlass einsum path). The
    # fallback gated-gemm and the output gating are always standard gated-gemms,
    # which accept only precision modes 0-3, so MXFP8 must be downgraded to DEFAULT
    # before calling them (the MXFP8 value still drives the cutlass routing above).
    gemm_precision = (
        Precision.DEFAULT.value if precision == TRIMUL_PRECISION_MXFP8 else precision
    )

    if use_mxfp8_cutlass:
        x = _tri_mul_mxfp8_cutlass_eager_impl(
            x,
            mask,
            g_in_weight,
            p_in_weight,
            g_in_bias,
            p_in_bias,
            direction,
        )
    else:
        # Gated dual gemm
        ab = fused_sigmoid_gated_dual_gemm(
            x,
            g_in_weight,
            p_in_weight,
            mask,
            transpose_out=True,
            precision=gemm_precision,
            b1=g_in_bias,
            b2=p_in_bias,
        )
        a, b = torch.chunk(ab, 2, dim=0)

        # Triangular projection
        if direction == "outgoing":
            x = torch.einsum("dbik,dbjk->dbij", a, b)
        else:
            x = torch.einsum("dbki,dbkj->dbij", a, b)

    # Output normalization
    x_out = layer_norm_transpose(
        x, norm_out_weight, norm_out_bias, eps=eps, layout="dbij->bijd"
    )

    # Output gating
    x = fused_sigmoid_gated_dual_gemm_dual_x(
        x_in,
        x_out,
        g_out_weight,
        p_out_weight,
        precision=gemm_precision,
        b1=g_out_bias,
        b2=p_out_bias,
    )
    return x


def _sm90_training_routed(
    x: torch.Tensor,
    mask: Optional[torch.Tensor],
    projection_parameters: tuple[torch.Tensor, ...],
    norm_parameters: tuple[torch.Tensor, ...],
    output_parameters: tuple[torch.Tensor, ...],
    eps: float,
) -> bool:
    """The SM90 training route decision shared by both public entries (metadata only).

    Every term is a trace-time constant under static-shape Dynamo, so the
    compiled graph carries exactly one of the two paths; the last term
    prepares the cell on its first trace.  The kernels are BF16, so the
    operand contract is the two ways a model trains in BF16, one closed form:

    * under BF16 autocast, ``x`` FP32 or BF16 (the pair residual), the four
      LayerNorm parameters FP32 (contiguous: they reach the VJP kernel) or
      BF16 (cast up by the route), the eight projection and four output
      parameters any real dtype (cast to BF16 by the route, as autocast would);
    * without autocast, ``x`` and every parameter BF16.  A pure-FP32 call has
      no BF16 owner and keeps the formula.

    Also: a non-differentiable ``[B, S, S]`` mask of any real dtype, the
    module's parameter shapes on the pair device, contiguous projection
    parameters (pointer ABI; the public op's row slices of its packed
    ``[2*Ch, Cz]`` weights are contiguous), ``eps == 1e-5``, never export.
    """
    if torch.is_autocast_enabled("cuda"):
        dtypes = (
            torch.get_autocast_dtype("cuda") == torch.bfloat16
            and x.dtype in (torch.float32, torch.bfloat16)
            and all(
                tensor.dtype == torch.bfloat16
                or (tensor.dtype == torch.float32 and tensor.is_contiguous())
                for tensor in norm_parameters
            )
        )
    else:
        dtypes = x.dtype == torch.bfloat16 and all(
            tensor.dtype == torch.bfloat16
            for tensor in (*projection_parameters, *norm_parameters, *output_parameters)
        )
    if not (
        dtypes
        and x.device.type == "cuda"
        and x.ndim == 4
        and x.shape[1] == x.shape[2]
        and mask is not None
        and mask.shape == x.shape[:3]
        and not mask.requires_grad
        and float(eps) == 1.0e-5
        and not is_in_export_mode()
    ):
        return False
    pair_width, hidden = x.shape[3], projection_parameters[0].shape[0]
    # Dynamo reports symbolic dimensions as Python ints too. Its recognized
    # predicate must decline them before the constant-result readiness call.
    if not all(
        has_static_value(value)
        for value in (x.shape[0], x.shape[1], pair_width, hidden)
    ):
        return False
    shapes = (
        *(
            (tensor, (hidden, pair_width) if index % 2 == 0 else (hidden,))
            for index, tensor in enumerate(projection_parameters)
        ),
        (norm_parameters[0], (pair_width,)),
        (norm_parameters[1], (pair_width,)),
        (norm_parameters[2], (hidden,)),
        (norm_parameters[3], (hidden,)),
        (output_parameters[0], (pair_width, hidden)),
        (output_parameters[1], (pair_width,)),
        (output_parameters[2], (pair_width, pair_width)),
        (output_parameters[3], (pair_width,)),
    )
    return (
        all(
            tensor.shape == shape and tensor.device == x.device
            for tensor, shape in shapes
        )
        and all(tensor.is_contiguous() for tensor in projection_parameters)
        and _training_cell_ready(
            x.get_device(), x.shape[0], x.shape[1], pair_width, hidden
        )
    )


def _sm90_training_route(
    x: torch.Tensor,
    direction: str,
    mask: torch.Tensor,
    norm_in_weight: torch.Tensor,
    norm_in_bias: torch.Tensor,
    a_p_weight: torch.Tensor,
    a_p_bias: torch.Tensor,
    a_g_weight: torch.Tensor,
    a_g_bias: torch.Tensor,
    b_p_weight: torch.Tensor,
    b_p_bias: torch.Tensor,
    b_g_weight: torch.Tensor,
    b_g_bias: torch.Tensor,
    norm_out_weight: torch.Tensor,
    norm_out_bias: torch.Tensor,
    p_out_weight: torch.Tensor,
    p_out_bias: torch.Tensor,
    g_out_weight: torch.Tensor,
    g_out_bias: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """The SM90 training route of a call :func:`_sm90_training_routed` admitted.

    One body for both public entries: the input LayerNorm (compiler-visible,
    with the fused first-order VJP owner when ``x`` is FP32), the masked dual
    projection kernel on the eight (BF16-cast) projection parameters, the
    contraction as one batched GEMM, the output LayerNorm whose first-order
    VJP is the fused kernel on the saved contraction, and the x0x1 output tail
    kernel inside its own closed-form admission.  The LayerNorm parameters are
    used in FP32 (the identity for FP32 leaves; a BF16 leaf receives its
    gradient through the cast), the kernels' contract.  Returns ``[B, S, S, Cz]``.
    """
    pair_width, hidden_width = x.shape[-1], a_p_weight.shape[0]
    # Both LayerNorms run in FP32 on FP32 parameters (the identity for an FP32
    # residual and FP32 leaves; what autocast does for a BF16 residual; without
    # autocast the explicit upcast, as the formula spells it), then round to BF16.
    norm_in_weight, norm_in_bias, norm_out_weight, norm_out_bias = (
        tensor.float()
        for tensor in (norm_in_weight, norm_in_bias, norm_out_weight, norm_out_bias)
    )
    # Metadata-only admission of the input-LayerNorm VJP owner: the anchor returns
    # one alias per consumer so the first-order backward sums both BF16 gradients
    # inside the LayerNorm VJP kernel; off-contract dtypes keep the
    # compiler-visible LayerNorm backward.  All decisions are trace-time constants.
    ln1_owned = ln1_vjp_takes_direction(direction) and ln1_vjp_admitted(
        x.dtype,
        x.is_contiguous(),
        pair_width,
        norm_in_weight.dtype,
        norm_in_bias.dtype,
    )
    normalized = torch.nn.functional.layer_norm(
        x.float(), x.shape[-1:], weight=norm_in_weight, bias=norm_in_bias, eps=eps
    )
    projection_x = normalized.to(dtype=torch.bfloat16)
    gate_x = projection_x
    if ln1_owned:
        projection_x, gate_x = ln1_backward_anchor(
            projection_x, x, norm_in_weight, norm_in_bias, eps
        )
    # Binary masks are exact in BF16; a float mask is rounded once, as the
    # kernels would round it at their load sites.
    projection_mask = mask.to(dtype=torch.bfloat16).contiguous()
    a, b = trimul_cutedsl_projection_training_split_parameters_no_logits(
        projection_x,
        *(
            tensor.to(dtype=torch.bfloat16)
            for tensor in (
                a_p_weight,
                a_p_bias,
                a_g_weight,
                a_g_bias,
                b_p_weight,
                b_p_bias,
                b_g_weight,
                b_g_bias,
            )
        ),
        projection_mask,
        direction == "outgoing",
    )
    contracted = _split_feature_major_contraction(a, b, direction).permute(1, 2, 3, 0)
    # Keep this producer differentiable: the anchor delegates higher-order
    # gradients to it, even though its first-order VJP uses the saved contraction.
    normalized_output = torch.nn.functional.layer_norm(
        contracted.float(),
        contracted.shape[-1:],
        norm_out_weight,
        norm_out_bias,
        eps=eps,
    ).to(dtype=a.dtype)
    # The anchor saves the forward's own contraction (feature-major, the bmm
    # output layout) so the first-order VJP never recomputes that GEMM.
    normalized_output = post_a5_contract_ln2_backward_anchor(
        normalized_output,
        a,
        b,
        contracted.permute(3, 0, 1, 2).contiguous(),
        norm_out_weight,
        norm_out_bias,
        direction,
        eps,
    )
    # Output tail sigmoid(x0 @ Wg^T + bg) * (x1 @ Wu^T + bu) as one precompiled
    # asymmetric dual GEMM with a fused first-order VJP producer, inside the
    # routed cell, when the closed-form tail predicate admits it (S % 128 == 0
    # and B*S*S >= 2**17); trace-time constants only, fail-closed to the
    # compiler-visible two-linear tail below.
    if trimul_cutedsl_x0x1_training_tail_admitted(
        x.get_device(), x.shape[0], x.shape[1], pair_width, hidden_width
    ) and all(
        tensor.is_contiguous()
        for tensor in (g_out_weight, p_out_weight, g_out_bias, p_out_bias)
    ):
        return trimul_cutedsl_x0x1_training_output_tail(
            gate_x,
            normalized_output,
            g_out_weight.to(dtype=torch.bfloat16),
            p_out_weight.to(dtype=torch.bfloat16),
            g_out_bias.to(dtype=torch.bfloat16),
            p_out_bias.to(dtype=torch.bfloat16),
        ).view_as(x)
    gate = torch.nn.functional.linear(
        gate_x.reshape(-1, pair_width), g_out_weight, g_out_bias
    )
    update = torch.nn.functional.linear(
        normalized_output.reshape(-1, hidden_width), p_out_weight, p_out_bias
    )
    return (torch.sigmoid(gate) * update).view_as(x)


def triangle_multiplicative_update_split_parameters(
    x: torch.Tensor,
    direction: str,
    mask: Optional[torch.Tensor],
    norm_in_weight: torch.Tensor,
    norm_in_bias: torch.Tensor,
    a_p_weight: torch.Tensor,
    a_p_bias: torch.Tensor,
    a_g_weight: torch.Tensor,
    a_g_bias: torch.Tensor,
    b_p_weight: torch.Tensor,
    b_p_bias: torch.Tensor,
    b_g_weight: torch.Tensor,
    b_g_bias: torch.Tensor,
    norm_out_weight: torch.Tensor,
    norm_out_bias: torch.Tensor,
    p_out_weight: torch.Tensor,
    p_out_bias: torch.Tensor,
    g_out_weight: torch.Tensor,
    g_out_bias: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """TriMul on a module's separate A/B projection parameters, training or inference.

    Composition only; eligibility lives in the linked predicates. The mode is a
    trace-time constant:

    * without gradients the four leaves are packed into the ``p_in``/``g_in``
      layout and the call is :func:`triangle_multiplicative_update` (inference
      admission and native fallback are its own);
    * with gradients a cell :func:`_sm90_training_routed` admits (the SM90
      training owners' cells: the closed-form domain documented on
      :func:`triangle_multiplicative_update_training_shape_is_supported`, whose
      operand contract applies) runs :func:`_sm90_training_route`, shared with
      the public op; every other call, export and a preparation failure
      included, runs the compiler-visible PyTorch formula on the module's own
      leaves. The Kernel Factory training route is reached only through the
      packed :func:`triangle_multiplicative_update`: a True from the public
      training query on a KF-only cell (no SM90 owner) does not apply to this
      entry point, which runs the formula there.

    KF TriMul kernels are used for training only through the packed op
    (:func:`triangle_multiplicative_update`). In grad mode this split-parameter
    entry uses the SM90 training owner when it applies; otherwise it runs the
    PyTorch formula. It does not use KF in 0.13. Without gradients it calls the
    packed op, so inference takes KF wherever the packed op does.

    Nothing raises for routing; both paths return gradients to the caller's
    independent leaves.
    """
    if direction not in ("outgoing", "incoming"):
        raise ValueError("direction must be either 'outgoing' or 'incoming'")
    if x.ndim != 4 or x.shape[1] != x.shape[2]:
        raise ValueError("split-parameter TriMul requires x shaped [B,S,S,Cz]")
    if mask is not None and (mask.shape != x.shape[:-1] or mask.device != x.device):
        raise ValueError("mask must match x's B/S dimensions and device")
    pair_width = x.shape[-1]
    hidden_width = a_p_weight.shape[0]
    for name, tensor, expected_shape in (
        ("norm_in_weight", norm_in_weight, (pair_width,)),
        ("norm_in_bias", norm_in_bias, (pair_width,)),
        ("a_p_weight", a_p_weight, (hidden_width, pair_width)),
        ("a_p_bias", a_p_bias, (hidden_width,)),
        ("a_g_weight", a_g_weight, (hidden_width, pair_width)),
        ("a_g_bias", a_g_bias, (hidden_width,)),
        ("b_p_weight", b_p_weight, (hidden_width, pair_width)),
        ("b_p_bias", b_p_bias, (hidden_width,)),
        ("b_g_weight", b_g_weight, (hidden_width, pair_width)),
        ("b_g_bias", b_g_bias, (hidden_width,)),
        ("norm_out_weight", norm_out_weight, (hidden_width,)),
        ("norm_out_bias", norm_out_bias, (hidden_width,)),
        ("p_out_weight", p_out_weight, (pair_width, hidden_width)),
        ("p_out_bias", p_out_bias, (pair_width,)),
        ("g_out_weight", g_out_weight, (pair_width, pair_width)),
        ("g_out_bias", g_out_bias, (pair_width,)),
    ):
        if tensor.shape != expected_shape:
            raise ValueError(
                f"{name} must have shape {expected_shape}, got {tuple(tensor.shape)}"
            )
        if tensor.device != x.device:
            raise ValueError(f"{name} must be on {x.device}, got {tensor.device}")

    projection_parameters = (
        a_p_weight,
        a_p_bias,
        a_g_weight,
        a_g_bias,
        b_p_weight,
        b_p_bias,
        b_g_weight,
        b_g_bias,
    )
    norm_parameters = (norm_in_weight, norm_in_bias, norm_out_weight, norm_out_bias)
    output_parameters = (p_out_weight, p_out_bias, g_out_weight, g_out_bias)

    def packed_parameters() -> dict[str, torch.Tensor]:
        return {
            "norm_in_weight": norm_in_weight,
            "norm_in_bias": norm_in_bias,
            "p_in_weight": torch.cat((a_p_weight, b_p_weight), dim=0),
            "p_in_bias": torch.cat((a_p_bias, b_p_bias), dim=0),
            "g_in_weight": torch.cat((a_g_weight, b_g_weight), dim=0),
            "g_in_bias": torch.cat((a_g_bias, b_g_bias), dim=0),
            "norm_out_weight": norm_out_weight,
            "norm_out_bias": norm_out_bias,
            "p_out_weight": p_out_weight,
            "p_out_bias": p_out_bias,
            "g_out_weight": g_out_weight,
            "g_out_bias": g_out_bias,
        }

    if not _is_training_context(
        x, *projection_parameters, *norm_parameters, *output_parameters
    ):
        return triangle_multiplicative_update(
            x, direction, mask, eps=eps, **packed_parameters()
        )

    if not _sm90_training_routed(
        x, mask, projection_parameters, norm_parameters, output_parameters, eps
    ):
        return _tri_mul_torch(
            x,
            direction,
            mask,
            eps=eps,
            norm_in_weight=norm_in_weight,
            norm_in_bias=norm_in_bias,
            a_p_weight=a_p_weight,
            a_p_bias=a_p_bias,
            a_g_weight=a_g_weight,
            a_g_bias=a_g_bias,
            b_p_weight=b_p_weight,
            b_p_bias=b_p_bias,
            b_g_weight=b_g_weight,
            b_g_bias=b_g_bias,
            norm_out_weight=norm_out_weight,
            norm_out_bias=norm_out_bias,
            p_out_weight=p_out_weight,
            p_out_bias=p_out_bias,
            g_out_weight=g_out_weight,
            g_out_bias=g_out_bias,
        )
    return _sm90_training_route(
        x,
        direction,
        mask,
        norm_in_weight,
        norm_in_bias,
        *projection_parameters,
        norm_out_weight,
        norm_out_bias,
        *output_parameters,
        eps,
    )


def triangle_multiplicative_update_compiled_training_split_parameters(
    x: torch.Tensor,
    direction: str,
    mask: Optional[torch.Tensor],
    norm_in_weight: torch.Tensor,
    norm_in_bias: torch.Tensor,
    a_p_weight: torch.Tensor,
    a_p_bias: torch.Tensor,
    a_g_weight: torch.Tensor,
    a_g_bias: torch.Tensor,
    b_p_weight: torch.Tensor,
    b_p_bias: torch.Tensor,
    b_g_weight: torch.Tensor,
    b_g_bias: torch.Tensor,
    norm_out_weight: torch.Tensor,
    norm_out_bias: torch.Tensor,
    p_out_weight: torch.Tensor,
    p_out_bias: torch.Tensor,
    g_out_weight: torch.Tensor,
    g_out_bias: torch.Tensor,
    eps: float = 1e-5,
    precision: Optional[Precision | str] = None,
) -> torch.Tensor:
    """The pre-facade name of :func:`triangle_multiplicative_update_split_parameters`.

    Kept for callers that bind it (RFD4 branches that prepare the cell eagerly
    and hand over an FP32 residual with a BF16 mask); such calls take exactly
    the same route as before.  ``precision`` other than the default keeps the
    compiler-visible formula, as it did.

    KF TriMul kernels are used for training only through the packed op
    (:func:`triangle_multiplicative_update`). In grad mode this split-parameter
    entry uses the SM90 training owner when it applies; otherwise it runs the
    PyTorch formula. It does not use KF in 0.13. Without gradients it calls the
    packed op, so inference takes KF wherever the packed op does.
    """
    if _parse_precision(precision, a_p_weight, a_g_weight) not in (
        Precision.NONE.value,
        Precision.DEFAULT.value,
    ):
        return _tri_mul_torch(
            x,
            direction,
            mask,
            eps=eps,
            norm_in_weight=norm_in_weight,
            norm_in_bias=norm_in_bias,
            a_p_weight=a_p_weight,
            a_p_bias=a_p_bias,
            a_g_weight=a_g_weight,
            a_g_bias=a_g_bias,
            b_p_weight=b_p_weight,
            b_p_bias=b_p_bias,
            b_g_weight=b_g_weight,
            b_g_bias=b_g_bias,
            norm_out_weight=norm_out_weight,
            norm_out_bias=norm_out_bias,
            p_out_weight=p_out_weight,
            p_out_bias=p_out_bias,
            g_out_weight=g_out_weight,
            g_out_bias=g_out_bias,
        )
    return triangle_multiplicative_update_split_parameters(
        x,
        direction,
        mask,
        norm_in_weight,
        norm_in_bias,
        a_p_weight,
        a_p_bias,
        a_g_weight,
        a_g_bias,
        b_p_weight,
        b_p_bias,
        b_g_weight,
        b_g_bias,
        norm_out_weight,
        norm_out_bias,
        p_out_weight,
        p_out_bias,
        g_out_weight,
        g_out_bias,
        eps=eps,
    )


def triangle_multiplicative_update(
    x: torch.Tensor,
    direction: str = "outgoing",
    mask: Optional[torch.Tensor] = None,
    norm_in_weight: Optional[torch.Tensor] = None,
    norm_in_bias: Optional[torch.Tensor] = None,
    p_in_weight: Optional[torch.Tensor] = None,
    p_in_bias: Optional[torch.Tensor] = None,
    g_in_weight: Optional[torch.Tensor] = None,
    g_in_bias: Optional[torch.Tensor] = None,
    norm_out_weight: Optional[torch.Tensor] = None,
    norm_out_bias: Optional[torch.Tensor] = None,
    p_out_weight: Optional[torch.Tensor] = None,
    p_out_bias: Optional[torch.Tensor] = None,
    g_out_weight: Optional[torch.Tensor] = None,
    g_out_bias: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
    precision: Optional[Precision | str] = None,
) -> torch.Tensor:
    """Apply triangle multiplicative update.

    ``precision="mxfp8"`` is inference-only; training calls with
    ``requires_grad=True`` fall back to bfloat16 with a warning.

    Accelerated routes (SM90, exact (10, 0) / (10, 3) / (12, 0) Blackwell owners and the
    exact (10, 7) library route, which takes a BF16 pair only) serve
    no-grad calls -- ``torch.no_grad``, or grad mode with no tensor requiring
    grad -- with ``x`` a contiguous ``[B, S, S, Cz]`` in BF16 (or FP32 under
    BF16 autocast), parameters in the same dtype rule with contiguous
    projection weights, and a mask of any real or boolean dtype or ``None``
    (spelled as the all-valid mask; a boolean mask is cast once to BF16).
    Missing projection biases are treated as zero.
    Grad-enabled calls at default precision with a mask and all four biases run
    the SM90 training kernels of :func:`_sm90_training_route` when
    :func:`_sm90_training_routed` admits the call (an admitted cell, see
    :func:`triangle_multiplicative_update_training_shape_is_supported`; FP32 or
    BF16 ``x`` under BF16 autocast with FP32-contiguous or BF16 LayerNorm
    parameters, or BF16 ``x`` and BF16 parameters without autocast), reading
    the packed ``p_in_*``/``g_in_*`` as the a/b row halves.  Every other call
    takes the path it always took.
    Modules with separate A/B projection leaves train through
    :func:`triangle_multiplicative_update_split_parameters`. Shape admission is
    answered by :func:`triangle_multiplicative_update_inference_shape_is_supported`,
    the fused stages by :func:`triangle_multiplicative_update_inference_route`.

    With the switch enabled, default-precision BF16 calls (or FP32 under BF16
    autocast) with Ch256/Cz256..512 and no owner use the reference formula under
    ``torch.compile``, on every architecture, in inference and training. Eager
    calls use the reference below ``2**15`` pair rows and generic otherwise.
    Other calls retain the prior route-selection rule. The reference honors
    ``eps`` and casts weights to pair dtype; its BF16 rounding differs from
    the fused generic route, so route changes need not be bitwise identical.
    """
    # Input validation
    if direction not in ["outgoing", "incoming"]:
        raise ValueError("direction must be either 'outgoing' or 'incoming'")

    # Store original shape for output restoration
    original_shape = x.shape

    # Ensure x has 4 dimensions
    x = ensure_dims(x, 4)

    if mask is not None:
        # Ensure mask has 3 dimensions
        mask = ensure_dims(mask, 3)
        if mask.dtype == torch.bool:
            # A boolean pair mask is accepted as is and cast once, here, to the
            # pair's dtype (the same values every path multiplies by).
            mask = mask.to(dtype=x.dtype, memory_format=torch.contiguous_format)

    # Initialize default weights if not provided
    hidden_dim = x.shape[-1]
    if norm_in_weight is None:
        norm_in_weight = torch.empty(hidden_dim, device=x.device, dtype=x.dtype)
        bias_init_one_(norm_in_weight)
    if norm_in_bias is None:
        norm_in_bias = torch.empty(hidden_dim, device=x.device, dtype=x.dtype)
        bias_init_zero_(norm_in_bias)
    if p_in_weight is None:
        p_in_weight = torch.empty(
            2 * hidden_dim, hidden_dim, device=x.device, dtype=x.dtype
        )
        lecun_normal_init_(p_in_weight)
    if g_in_weight is None:
        g_in_weight = torch.empty(
            2 * hidden_dim, hidden_dim, device=x.device, dtype=x.dtype
        )
        lecun_normal_init_(g_in_weight)
    if norm_out_weight is None:
        norm_out_weight = torch.empty(hidden_dim, device=x.device, dtype=x.dtype)
        bias_init_one_(norm_out_weight)
    if norm_out_bias is None:
        norm_out_bias = torch.empty(hidden_dim, device=x.device, dtype=x.dtype)
        bias_init_zero_(norm_out_bias)
    if p_out_weight is None:
        p_out_weight = torch.empty(
            hidden_dim, hidden_dim, device=x.device, dtype=x.dtype
        )
        lecun_normal_init_(p_out_weight)
    if g_out_weight is None:
        g_out_weight = torch.empty(
            hidden_dim, hidden_dim, device=x.device, dtype=x.dtype
        )
        lecun_normal_init_(g_out_weight)

    precision = _parse_precision(precision, p_in_weight, g_in_weight)
    if precision == TRIMUL_PRECISION_BFLOAT16:
        x = x.to(dtype=torch.bfloat16)
        mask = _maybe_to_dtype(mask, torch.bfloat16)
        norm_in_weight = norm_in_weight.to(dtype=torch.bfloat16)
        norm_in_bias = norm_in_bias.to(dtype=torch.bfloat16)
        p_in_weight = p_in_weight.to(dtype=torch.bfloat16)
        p_in_bias = _maybe_to_dtype(p_in_bias, torch.bfloat16)
        g_in_weight = g_in_weight.to(dtype=torch.bfloat16)
        g_in_bias = _maybe_to_dtype(g_in_bias, torch.bfloat16)
        norm_out_weight = norm_out_weight.to(dtype=torch.bfloat16)
        norm_out_bias = norm_out_bias.to(dtype=torch.bfloat16)
        p_out_weight = p_out_weight.to(dtype=torch.bfloat16)
        p_out_bias = _maybe_to_dtype(p_out_bias, torch.bfloat16)
        g_out_weight = g_out_weight.to(dtype=torch.bfloat16)
        g_out_bias = _maybe_to_dtype(g_out_bias, torch.bfloat16)
        precision = Precision.DEFAULT.value

    # ONNX export (TorchScript or dynamo exporter) keeps the 0.12 route: only its
    # export op (tri_mul_update) has an ONNX translation and a TensorRT plugin.
    # CC 10.7 order in auto mode, where a KF inference kernel is registered for the device: the (10, 7)
    # library route is asked before the hook (``_sm107_inference_owned``), which keeps every call the
    # library does not take at admission; forced mode keeps its run-KF-or-raise contract.
    if (
        CUEQ_TRIMUL_KF_CAMPAIGN
        and precision in (Precision.NONE.value, Precision.DEFAULT.value)
        and not is_in_export_mode()
        and (
            CUEQ_TRIMUL_KF_CAMPAIGN == KF_CAMPAIGN_FORCED
            or not _kf_inference_slot(x.device)
            or not _sm107_inference_owned(
                x,
                mask,
                precision,
                norm_in_weight,
                norm_in_bias,
                p_in_weight,
                p_in_bias,
                g_in_weight,
                g_in_bias,
                norm_out_weight,
                norm_out_bias,
                p_out_weight,
                p_out_bias,
                g_out_weight,
                g_out_bias,
                direction,
            )
        )
    ):
        _kf_inference = _kf_module()

        kf_output = _kf_inference.route(
            CUEQ_TRIMUL_KF_CAMPAIGN,
            x,
            mask,
            direction,
            eps,
            (norm_in_weight, norm_in_bias, p_in_weight, g_in_weight),
            (norm_out_weight, norm_out_bias, p_out_weight, g_out_weight),
            (p_in_bias, g_in_bias, p_out_bias, g_out_bias),
        )
        if kf_output is not None:
            return kf_output.view(original_shape)

    # SM90 training route (grad-enabled, default precision, all four biases):
    # the packed ``[2*Ch, Cz]`` input weights are the split entry's eight leaves
    # as contiguous row-slice views (rows ``[:Ch]`` = a, ``[Ch:]`` = b), so both
    # public entries run one decision and one body, and autograd composes the
    # slice gradients into the packed parameters.  A declined call continues
    # below unchanged.
    norm_parameters = (norm_in_weight, norm_in_bias, norm_out_weight, norm_out_bias)
    output_parameters = (p_out_weight, p_out_bias, g_out_weight, g_out_bias)
    packed_input = (p_in_weight, p_in_bias, g_in_weight, g_in_bias)
    if (
        precision in (Precision.NONE.value, Precision.DEFAULT.value)
        and all(
            bias is not None for bias in (p_in_bias, g_in_bias, p_out_bias, g_out_bias)
        )
        and _is_training_context(
            x, mask, *packed_input, *norm_parameters, *output_parameters
        )
    ):
        half = p_in_weight.shape[0] // 2
        projection_parameters = tuple(
            tensor[rows]
            for rows in (slice(None, half), slice(half, None))
            for tensor in packed_input
        )
        if _sm90_training_routed(
            x, mask, projection_parameters, norm_parameters, output_parameters, eps
        ):
            return _sm90_training_route(
                x,
                direction,
                mask,
                norm_in_weight,
                norm_in_bias,
                *projection_parameters,
                norm_out_weight,
                norm_out_bias,
                *output_parameters,
                eps,
            ).view(original_shape)

    result = _tri_mul_update_dispatch(
        x,
        mask,
        norm_in_weight,
        norm_in_bias,
        p_in_weight,
        p_in_bias,
        g_in_weight,
        g_in_bias,
        norm_out_weight,
        norm_out_bias,
        p_out_weight,
        p_out_bias,
        g_out_weight,
        g_out_bias,
        direction,
        eps,
        precision,
    )
    return result.view(original_shape)
