# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.


from typing import Tuple

import torch
import triton

import cuequivariance_ops.triton as _triton_kernels
from cuequivariance_ops.triton import (
    Layout,
    layer_norm_transpose_backward_kernel,
    layer_norm_transpose_backward_single_pass_kernel,
    layer_norm_transpose_forward_kernel,
    layer_norm_transpose_forward_single_pass_kernel,
)

# Single-pass forward tiles, from the sweep on H200 (1500 MHz, job 4170357),
# B200 (1830 MHz, job 4170418) and RTX PRO 6000 (2250 MHz, job 4170420): every
# layout x D in {128, 256, 384} x {BF16, FP32}, TILE_N 2..256 x 2..16 warps.
# Two warps per block with the whole [TILE_N, TILE_D] row tile in registers,
# 64 FP32 values per thread for contiguous rows (TILE_N * TILE_D = 4096) and
# 128 for transposed loads (8192: a D row of the tile then spans 64 contiguous
# BF16 rows = 128-byte lines), are within 1 % of the best configuration at every
# shape on all three boards. H200 BF16 [R, 384]: 281 us (Inductor 283, chunked
# kernel 557); transposed [256, R]: 210 us (Inductor 291, chunked 422); B200
# 200 / 140 us (Inductor 229 / 194).
_SINGLE_PASS_MAX_TILE_D = 1024
_ROW_TILE_ELEMENTS = 4096
_TRANSPOSED_TILE_ELEMENTS = 8192
_SINGLE_PASS_WARPS = 2
_TRANSPOSED_LOAD_LAYOUTS = (Layout.BDN_BND, Layout.DBN_BND)
# Legacy configuration of the chunked three-pass kernel (rows wider than the
# single-pass tile): unchanged.
_MULTI_PASS_CONFIG = (False, 64, 64, 8)
# Whether the installed cuequivariance_ops kernel masks the lanes past D of a
# TILE_D > D tile. The kernel and this wrapper ship as separate wheels under
# one version string; a cuequivariance_ops wheel from before the masked single
# pass has no such flag, and its kernel would read and write past every row of
# a TILE_D > D tile (the lanes reach the moments: wrong output, not only a
# fault). Without the flag, rows that are not a power of two wide keep the
# chunked kernel.
_SINGLE_PASS_MASKS_LANES_PAST_D = getattr(
    _triton_kernels, "LAYER_NORM_TRANSPOSE_SINGLE_PASS_MASKS_LANES_PAST_D", False
)


def _forward_config(N, D, dtype, layout):
    """``(single_pass, TILE_N, TILE_D, num_warps)`` of the forward kernel.

    Rows up to 1024 wide run the single-pass kernel with the whole row in one
    register tile of ``TILE_D = next_power_of_2(D)`` columns (lanes past ``D``
    are masked). Layouts that load rows contiguously (``bnd``, ``bijd`` inputs)
    take ``TILE_N = 4096 // TILE_D`` rows per block; layouts that load the
    transposed input (``bdn``/``dbn``) take ``8192 // TILE_D`` rows so a D row
    of the tile spans 128 bytes of the contiguous N dimension in BF16. Two
    warps per block, never more rows than the input has. Rows wider than 1024
    keep the chunked kernel and its former configuration, and so do rows that
    are not a power of two wide when the installed kernel does not mask the
    lanes past ``D`` (``_SINGLE_PASS_MASKS_LANES_PAST_D``). Measured on H200,
    B200 and RTX PRO 6000 (module comment above).
    """
    TILE_D = triton.next_power_of_2(D)
    if TILE_D > _SINGLE_PASS_MAX_TILE_D:
        return _MULTI_PASS_CONFIG
    if TILE_D != D and not _SINGLE_PASS_MASKS_LANES_PAST_D:
        return _MULTI_PASS_CONFIG
    elements = (
        _TRANSPOSED_TILE_ELEMENTS
        if layout in _TRANSPOSED_LOAD_LAYOUTS
        else _ROW_TILE_ELEMENTS
    )
    TILE_N = max(1, min(elements // TILE_D, triton.next_power_of_2(max(int(N), 1))))
    return True, TILE_N, TILE_D, _SINGLE_PASS_WARPS


def _allocate_outputs_bwd(x, layout):
    if layout == Layout.BND_BND:
        B, N, D = x.shape
    elif layout == Layout.BDN_BND:
        B, D, N = x.shape
    elif layout == Layout.BND_BDN:
        B, N, D = x.shape
    elif layout == Layout.DBN_BND:
        D, B, N = x.shape
    elif layout == Layout.BND_DBN:
        B, N, D = x.shape
    else:
        raise ValueError
    TILE_D = 64
    TILE_N = 64 if x.dtype != torch.float32 else 32
    num_tiles = triton.cdiv(N, TILE_N)
    grad_w = torch.empty((B, num_tiles, D), dtype=torch.float32, device=x.device)
    grad_b = torch.empty((B, num_tiles, D), dtype=torch.float32, device=x.device)
    grad_x = torch.empty_like(x)
    return grad_x, grad_w, grad_b, B, N, D, TILE_D, TILE_N, num_tiles


def _allocate_outputs(x, layout):
    if layout == Layout.BND_BND:
        B, N, D = x.shape
        out = torch.empty(B, N, D, dtype=x.dtype, device=x.device)
    elif layout == Layout.BDN_BND:
        B, D, N = x.shape
        out = torch.empty(B, N, D, dtype=x.dtype, device=x.device)
    elif layout == Layout.BND_BDN:
        B, N, D = x.shape
        out = torch.empty(B, D, N, dtype=x.dtype, device=x.device)
    elif layout == Layout.DBN_BND:
        D, B, N = x.shape
        out = torch.empty(B, N, D, dtype=x.dtype, device=x.device)
    elif layout == Layout.BND_DBN:
        B, N, D = x.shape
        out = torch.empty(D, B, N, dtype=x.dtype, device=x.device)
    else:
        raise ValueError

    mean = torch.empty(B, N, dtype=torch.float32, device=x.device)
    rstd = torch.empty(B, N, dtype=torch.float32, device=x.device)
    return out, mean, rstd, B, N, D


def _layer_norm_transpose(
    x, w, b, eps, elementwise_affine, layout, out, mean, rstd, B, N, D
):
    use_single_pass_kernel, TILE_N, TILE_D, num_warps = _forward_config(
        N, D, x.dtype, layout
    )
    num_stages = 2

    x = x.contiguous()
    w = w.contiguous()
    b = b.contiguous()

    if use_single_pass_kernel:
        kernel = layer_norm_transpose_forward_single_pass_kernel
    else:
        kernel = layer_norm_transpose_forward_kernel

    grid = (triton.cdiv(N, TILE_N), B, 1)

    NEEDS_INT64 = B * N * D >= 2**31 - 1

    kernel[grid](
        x,
        w,
        b,
        out,
        mean,
        rstd,
        B,
        N,
        D=D,
        EPS=eps,
        TILE_N=TILE_N,
        TILE_D=TILE_D,
        ELEMENTWISE_AFFINE=elementwise_affine,
        LAYOUT=layout,
        NEEDS_INT64=NEEDS_INT64,
        num_warps=num_warps,
        num_stages=num_stages,
    )


@torch.library.custom_op("cuequivariance::layer_norm_transpose", mutates_args=())
def _(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    eps: float,
    elementwise_affine: bool,
    layout: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out, mean, rstd, B, N, D = _allocate_outputs(x, layout)
    _layer_norm_transpose(
        x, w, b, eps, elementwise_affine, layout, out, mean, rstd, B, N, D
    )
    return out, mean, rstd


_INTO_LAYOUTS = {
    "bnd->bnd": Layout.BND_BND,
    "bdn->bnd": Layout.BDN_BND,
    "dbn->bnd": Layout.DBN_BND,
}


def layer_norm_transpose_into(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    *,
    eps: float = 1e-5,
    layout: str = "bnd->bnd",
) -> torch.Tensor:
    """Eager, no-grad ``layer_norm_transpose`` written into the caller's ``out``.

    The forward kernel of :func:`layer_norm_transpose` launched directly on a
    buffer the caller owns, so a route can normalize into the first rows of a
    larger (padded) allocation without a second copy. ``layout`` is one of the
    ``[B, N, D]`` outputs: ``"bnd->bnd"`` (``x`` ``[B, N, D]``), ``"bdn->bnd"``
    (``x`` ``[B, D, N]``) or ``"dbn->bnd"`` (``x`` ``[D, B, N]``); ``out`` must
    be a contiguous ``[B, N, D]`` tensor of ``x``'s dtype and device (a view of
    the caller's buffer is fine). ``w`` and ``b`` are ``[D]`` in ``x``'s dtype.
    Not a custom op: it records no autograd and is not traceable by
    torch.compile (compiled callers use ``torch.nn.functional.layer_norm``).
    Returns ``out``.
    """
    if layout not in _INTO_LAYOUTS:
        raise ValueError(
            f"layout {layout!r} not supported; choose from {sorted(_INTO_LAYOUTS)}"
        )
    if x.ndim != 3:
        raise ValueError(f"expected a rank-3 input, got {tuple(x.shape)}")
    code = _INTO_LAYOUTS[layout]
    if code == Layout.BND_BND:
        B, N, D = x.shape
    elif code == Layout.BDN_BND:
        B, D, N = x.shape
    else:
        D, B, N = x.shape
    if tuple(out.shape) != (B, N, D) or not out.is_contiguous():
        raise ValueError(
            f"out must be a contiguous [{B}, {N}, {D}] tensor, got "
            f"{tuple(out.shape)} with strides {tuple(out.stride())}"
        )
    if out.dtype != x.dtype or out.device != x.device:
        raise ValueError("out must share the input's dtype and device")
    if w.shape != (D,) or b.shape != (D,) or w.dtype != x.dtype or b.dtype != x.dtype:
        raise ValueError("weight and bias must be [D] in the input's dtype")
    mean = torch.empty(B, N, dtype=torch.float32, device=x.device)
    rstd = torch.empty(B, N, dtype=torch.float32, device=x.device)
    _layer_norm_transpose(x, w, b, eps, True, code, out, mean, rstd, B, N, D)
    return out


def _layer_norm_transpose_bwd(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    elementwise_affine: bool,
    layout: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    grad_out = grad_out.contiguous()
    x = x.contiguous()
    w = w.contiguous()
    mean = mean.contiguous()
    rstd = rstd.contiguous()

    # TODO use heuristic another day
    # TODO check if backward needs different heuristic
    # use_single_pass_kernel, TILE_N, TILE_D, num_warps = _kernel_heuristic(
    #     B, N, D, x.dtype
    # )
    use_single_pass_kernel = False

    grad_x, grad_w, grad_b, B, N, D, TILE_D, TILE_N, num_tiles = _allocate_outputs_bwd(
        x, layout
    )

    num_warps = 8
    num_stages = 2

    if use_single_pass_kernel:
        kernel = layer_norm_transpose_backward_single_pass_kernel
    else:
        kernel = layer_norm_transpose_backward_kernel

    NEEDS_INT64 = B * N * D >= 2**31 - 1

    grid = (num_tiles, B, 1)
    kernel[grid](
        grad_out,
        x,
        w,
        mean,
        rstd,
        grad_x,
        grad_w,
        grad_b,
        B,
        N,
        D=D,
        TILE_N=TILE_N,
        TILE_D=TILE_D,
        ELEMENTWISE_AFFINE=elementwise_affine,
        LAYOUT=layout,
        NEEDS_INT64=NEEDS_INT64,
        num_warps=num_warps,
        num_stages=num_stages,
    )

    if not elementwise_affine:
        grad_w, grad_b = None, None

    return grad_x, grad_w, grad_b


@torch.library.custom_op("cuequivariance::layer_norm_transpose_bwd", mutates_args=())
def _(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    elementwise_affine: bool,
    layout: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    grad_x, grad_w, grad_b = _layer_norm_transpose_bwd(
        grad_out,
        x,
        w,
        mean,
        rstd,
        elementwise_affine,
        layout,
    )
    return grad_x, grad_w, grad_b


@torch.library.register_fake("cuequivariance::layer_norm_transpose_bwd")
def _(
    grad_out,
    x,
    w,
    mean,
    rstd,
    elementwise_affine,
    layout,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    grad_x, grad_w, grad_b, B, N, D, TILE_D, TILE_N, num = _allocate_outputs_bwd(
        x, layout
    )
    if not elementwise_affine:
        grad_w, grad_b = None, None

    return grad_x, grad_w, grad_b


@torch.library.register_fake("cuequivariance::layer_norm_transpose")
def _layer_norm_transpose_fake(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    eps: float,
    elementwise_affine: bool,
    layout: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out, mean, rstd, B, N, D = _allocate_outputs(x, layout)
    return out.contiguous(), mean.contiguous(), rstd.contiguous()


def _setup_context(ctx, inputs, output):
    ctx.inputs = inputs[4:]
    # ctx.save_for_backward(x, w, mean, rstd)
    ctx.save_for_backward(*inputs[:2], *output[1:])


def _layer_norm_transpose_backward(ctx, grad_out, mean, rstd):
    grad_out = grad_out.contiguous()
    elementwise_affine, layout = ctx.inputs
    x, w, mean, rstd = ctx.saved_tensors

    grad_x, grad_w, grad_b = torch.ops.cuequivariance.layer_norm_transpose_bwd(
        grad_out,
        x,
        w,
        mean,
        rstd,
        elementwise_affine,
        layout,
    )

    # this should have been inside backward op above - but for some reason, torch.compile wants it here
    if elementwise_affine:
        if grad_w is not None:
            grad_w = (
                grad_w.contiguous().view(-1, grad_w.shape[-1]).sum(dim=0).to(w.dtype)
            )
        if grad_b is not None:
            grad_b = (
                grad_b.contiguous().view(-1, grad_b.shape[-1]).sum(dim=0).to(w.dtype)
            )

    return grad_x, grad_w, grad_b, None, None, None


torch.library.register_autograd(
    "cuequivariance::layer_norm_transpose",
    _layer_norm_transpose_backward,
    setup_context=_setup_context,
)


def layer_norm_transpose(
    x, w, b, eps=1e-5, elementwise_affine=True, layout: str = "nd->nd"
):
    """Apply fused layer normalization with support for various input layouts.

    This function performs layer normalization on the input tensor with optional
    elementwise affine transformation. It supports various input layouts and can
    transform between different tensor shapes.

    The normalization process consists of two steps:
    1. Normalize the input by subtracting mean and dividing by standard deviation
    2. Apply an affine transformation: output = weight * normalized_input + bias

    Args:
        x (torch.Tensor): Input tensor. Shape depends on the layout.
        w (torch.Tensor): Weight tensor for scaling the normalized values. Shape should be (D,).
            These weights allow the network to learn the optimal scale for each feature.
            Only used if elementwise_affine=True.
        b (torch.Tensor): Bias tensor for shifting the normalized values. Shape should be (D,).
            These biases allow the network to learn the optimal offset for each feature.
            Only used if elementwise_affine=True.
        eps (float, optional): Small constant for numerical stability. Defaults to 1e-5.
        elementwise_affine (bool, optional): Whether to apply elementwise affine transformation.
            If False, weight and bias are not used (equivalent to weight=1, bias=0).
            Defaults to True.
        layout (str, optional): Input/output layout specification. Defaults to "nd->nd".
            Supported layouts:
            - "nd->nd": (N, D) -> (N, D)
            - "nd->dn": (N, D) -> (D, N)
            - "bnd->bnd": (B, N, D) -> (B, N, D)
            - "bdn->bnd": (B, D, N) -> (B, N, D)
            - "bnd->bdn": (B, N, D) -> (B, D, N)
            - "dbn->bnd": (D, B, N) -> (B, N, D)
            - "bnd->dbn": (B, N, D) -> (D, B, N)
            - "bijd->bijd": (B, I, J, D) -> (B, I, J, D)
            - "bijd->bdij": (B, I, J, D) -> (B, D, I, J)
            - "bdij->bijd": (B, D, I, J) -> (B, I, J, D)
            - "dbij->bijd": (D, B, I, J) -> (B, I, J, D)
            - "bijd->dbij": (B, I, J, D) -> (D, B, I, J)

    Returns:
        torch.Tensor: Normalized tensor with shape determined by the output layout.

    Raises:
        ValueError: If the specified layout is not supported.

    Example:
        >>> x = torch.randn(1, 128, 128, device="cuda", dtype=torch.float, requires_grad=True)
        >>> w = torch.randn(128, device="cuda", dtype=torch.float, requires_grad=True)
        >>> b = torch.randn(128, device="cuda", dtype=torch.float, requires_grad=True)
        >>> out = layer_norm_transpose(x, w, b, layout="bnd->bnd")
    """
    supported_layouts = (
        "nd->nd",
        "nd->dn",
        "dn->nd",
        "bnd->bnd",
        "bnd->bdn",
        "bdn->bnd",
        "dbn->bnd",
        "bnd->dbn",
        "bijd->bijd",
        "bijd->bdij",
        "bdij->bijd",
        "dbij->bijd",
        "bijd->dbij",
    )

    if layout == "nd->nd":
        N, D = x.shape
        B = 1
        x = x.contiguous().view(1, N, D)
        out_shape = (N, D)
        layout = Layout.BND_BND

    elif layout == "nd->dn":
        N, D = x.shape
        B = 1
        x = x.contiguous().view(1, N, D)
        out_shape = (D, N)
        layout = Layout.BND_BDN

    elif layout == "dn->nd":
        D, N = x.shape
        B = 1
        x = x.contiguous().view(1, D, N)
        out_shape = (N, D)
        layout = Layout.BDN_BND

    elif layout == "bnd->bnd":
        B, N, D = x.shape
        out_shape = (B, N, D)
        layout = Layout.BND_BND

    elif layout == "bdn->bnd":
        B, D, N = x.shape
        out_shape = (B, N, D)
        layout = Layout.BDN_BND

    elif layout == "bnd->bdn":
        B, N, D = x.shape
        out_shape = (B, D, N)
        layout = Layout.BND_BDN

    elif layout == "dbn->bnd":
        D, B, N = x.shape
        out_shape = (B, N, D)
        layout = Layout.DBN_BND

    elif layout == "bnd->dbn":
        B, N, D = x.shape
        out_shape = (D, B, N)
        layout = Layout.BND_DBN

    elif layout == "bijd->bijd":
        B, II, J, D = x.shape
        out_shape = (B, II, J, D)
        x = x.contiguous().view(B, II * J, D)
        layout = Layout.BND_BND

    elif layout == "bijd->bdij":
        B, II, J, D = x.shape
        out_shape = (B, D, II, J)
        x = x.contiguous().view(B, II * J, D)
        layout = Layout.BND_BDN

    elif layout == "bdij->bijd":
        B, D, II, J = x.shape
        out_shape = (B, II, J, D)
        x = x.contiguous().view(B, D, II * J)
        layout = Layout.BDN_BND

    elif layout == "dbij->bijd":
        D, B, II, J = x.shape
        out_shape = (B, II, J, D)
        x = x.contiguous().view(D, B, II * J)
        layout = Layout.DBN_BND

    elif layout == "bijd->dbij":
        B, II, J, D = x.shape
        out_shape = (D, B, II, J)
        x = x.contiguous().view(B, II * J, D)
        layout = Layout.BND_DBN

    else:
        raise ValueError(
            f"layout {layout} not supported. supported layouts are: {supported_layouts}"
        )

    out, _, _ = torch.ops.cuequivariance.layer_norm_transpose(
        x, w, b, eps, elementwise_affine, layout
    )
    return out.contiguous().view(*out_shape)
