# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Private compiler-visible operation and autograd boundary for APB flash."""

from types import ModuleType
from typing import Optional, Tuple

import torch

from cuequivariance_ops_torch._triton_op_compat import triton_op
from cuequivariance_ops_torch.utils import get_cuda_device_capability

try:
    from cuequivariance_ops_torch import _apb_flash_launch as _FLASH_MODULE
except (ImportError, ModuleNotFoundError):
    # A missing optional implementation must preserve the established path.
    _FLASH_MODULE = None

_CAPABILITY_UNSET = object()

# This is the architecture-wide private executable envelope, not a public
# profitability policy. Public routing uses exact-capability policies in
# _apb_route_policy; products sharing a capability share its measured boundary.
_APB_FLASH_RUNTIME_CAPABILITIES = frozenset(
    {(8, 0), (8, 9), (9, 0), (10, 0), (10, 3), (10, 7), (12, 0)}
)


def _require_flash_module() -> ModuleType:
    """Return the optional Triton module or raise a clear packaging error."""
    if _FLASH_MODULE is None:
        raise RuntimeError(
            "APB flash kernels are unavailable; the Triton module was not packaged"
        )
    return _FLASH_MODULE


def _flash_wholeop_shape_rejection_reason(
    *,
    batch: int,
    sequence: int,
    single_dim: int,
    pair_dim: int,
    num_heads: int,
    head_dim: int,
    compute_capability: Optional[tuple[int, int]],
    device: "torch.device | int | None" = None,
    norm_kind: str = "layer_norm",
) -> Optional[str]:
    """The shape/device half of the whole-op flash contract on trace-time ints.

    Everything the pre-projection contract decides from shapes and the device
    alone lives here, so the tensor-level check below and the public shape
    predicate cannot drift: the kernel envelope (``D == H * DH``, ``H <= 16``,
    ``D_z`` in the exact-width kernels), the int32 attention-bias index bound,
    the validated architectures and the shared-memory fit. ``None`` means the
    shape half is supported.
    """
    flash_module = _FLASH_MODULE
    if flash_module is None:
        return "the packaged APB flash runtime is unavailable"
    if num_heads <= 0 or head_dim <= 0:
        return "head count and projected channels must be positive"
    if not (
        single_dim == num_heads * head_dim
        and num_heads <= 16
        # Kernel capability, not policy: LayerNorm has the exact-width kernels,
        # RMSNorm only the three-sub-tile D_z=384 kernels.
        and pair_dim in ((128, 256) if norm_kind == "layer_norm" else (384,))
    ):
        return "tensor shapes are outside the validated APB flash envelope"
    # The whole-op kernels flatten [B, H, N, N] attention-bias offsets from
    # int32 Triton program IDs. The direct pair route promotes this case to
    # int64, but the whole-op forward and backward kernels do not.
    if batch * num_heads * sequence * sequence >= 2**31 - 1:
        return "the APB flash whole-op requires 64-bit attention-bias indexing"
    if compute_capability is None:
        return "CUDA compute capability could not be determined"
    if compute_capability not in _APB_FLASH_RUNTIME_CAPABILITIES:
        return "the APB flash route is not validated on this CUDA architecture"
    # Fail closed before a pipelined backward tile exceeds shared memory.
    shared_memory_supported = getattr(flash_module, "flash_smem_ok", None)
    if shared_memory_supported is not None and not shared_memory_supported(
        head_dim, sequence, device
    ):
        return "the projected head dimension exceeds the flash shared-memory limit"
    return None


def _flash_wholeop_preprojection_rejection_reason(
    s: torch.Tensor,
    z: torch.Tensor,
    mask: torch.Tensor,
    num_heads: int,
    projected_channels: int,
    w_proj_z: Optional[torch.Tensor],
    w_proj_g: torch.Tensor,
    w_proj_o: torch.Tensor,
    w_ln_z: Optional[torch.Tensor],
    b_ln_z: Optional[torch.Tensor],
    b_proj_z: Optional[torch.Tensor],
    b_proj_g: Optional[torch.Tensor],
    b_proj_o: Optional[torch.Tensor],
    attn_scale: Optional[float],
    return_z_proj: bool,
    multiplicity: int,
    *,
    eps: float = 1.0e-5,
    inf: float = 1.0e6,
    compute_capability=_CAPABILITY_UNSET,
    norm_kind: str = "layer_norm",
) -> Optional[str]:
    """Explain a statically unsupported whole-op call before Q/K/V projection.

    ``None`` means the raw-input contract is supported. Projected tensors still
    require the separate post-projection check below.
    """
    flash_module = _FLASH_MODULE
    if flash_module is None:
        return "the packaged APB flash runtime is unavailable"
    if norm_kind not in ("layer_norm", "rms_norm"):
        return "the requested normalization kind is not supported"
    if s.ndim != 3 or z.ndim != 4 or mask.ndim != 2:
        return "raw input ranks are outside the APB flash contract"
    if num_heads <= 0 or projected_channels <= 0:
        return "head count and projected channels must be positive"
    if projected_channels % num_heads != 0:
        return "projected channels must be divisible by the head count"

    autocast_lowp = torch.is_autocast_enabled("cuda")
    activation_dtype = torch.get_autocast_dtype("cuda") if autocast_lowp else s.dtype
    if autocast_lowp:
        # Native autocast lowers FP32 or preserves the active low-precision
        # dtype. Do not silently narrow FP64/integral inputs or reinterpret a
        # different low-precision source at the raw-pointer boundary.
        if s.dtype not in (torch.float32, activation_dtype):
            return "single input dtype is incompatible with the active autocast dtype"
        if z.dtype not in (torch.float32, activation_dtype):
            return "pair input dtype is incompatible with the active autocast dtype"
    pair_dtype = activation_dtype if autocast_lowp else z.dtype
    activation_device = s.device
    if activation_dtype not in (torch.bfloat16, torch.float16):
        return "the APB flash route requires BF16 or FP16 activations"
    if pair_dtype != activation_dtype or z.device != activation_device:
        return "single and pair inputs must share activation dtype and device"
    # The raw-pointer runtime treats the mask as a non-differentiable real
    # validity tensor. Keep complex masks and active mask gradients on the
    # public native path, which owns those semantics.
    if mask.device != activation_device or mask.is_complex() or mask.requires_grad:
        return "the mask must be real, non-differentiable, and on the input device"
    if activation_device.type != "cuda" or not torch.cuda.is_available():
        return "the APB flash route requires CUDA inputs"
    if multiplicity != 1:
        return "the APB flash route requires multiplicity=1"

    head_dim = projected_channels // num_heads
    # Preserve public knobs that the kernels specialize as constants.
    if return_z_proj or eps != 1.0e-5 or inf != 1.0e6:
        return "return_z_proj, eps, or inf differs from the APB flash specialization"
    if w_proj_z is None or w_ln_z is None:
        return "pair projection and pair-normalization weights are required"
    if norm_kind == "layer_norm" and b_ln_z is None:
        return "pair projection and complete pair LayerNorm parameters are required"
    if norm_kind == "rms_norm" and b_ln_z is not None:
        return "rms_norm is weight-only; b_ln_z must be None"
    if norm_kind == "rms_norm" and (
        not autocast_lowp
        or activation_dtype != torch.bfloat16
        or s.dtype != z.dtype
        or z.dtype not in (torch.float32, torch.bfloat16)
    ):
        return (
            "the RMSNorm D_z=384 route requires one FP32 or BF16 activation "
            "storage under BF16 autocast"
        )

    batch, sequence, channels = s.shape
    pair_batch, pair_rows, pair_columns, pair_dim = z.shape
    if not (
        batch == pair_batch
        and pair_rows == sequence
        and pair_columns == sequence
        and channels == projected_channels
        and tuple(mask.shape) == (batch, sequence)
        and tuple(w_proj_z.shape) == (num_heads, pair_dim)
        and tuple(w_proj_g.shape) == (channels, channels)
        and tuple(w_proj_o.shape) == (channels, channels)
        and tuple(w_ln_z.shape) == (pair_dim,)
        and (b_ln_z is None or tuple(b_ln_z.shape) == (pair_dim,))
    ):
        return "tensor shapes are outside the validated APB flash envelope"
    if compute_capability is _CAPABILITY_UNSET:
        try:
            capability = torch.cuda.get_device_capability(z.device)
        except (AssertionError, RuntimeError, ValueError):
            return "CUDA compute capability could not be determined"
    else:
        capability = compute_capability
    # The kernel envelope, index bound, architecture and shared-memory facts are
    # shape-only: one function serves this check and the public shape predicate.
    shape_reason = _flash_wholeop_shape_rejection_reason(
        batch=batch,
        sequence=sequence,
        single_dim=channels,
        pair_dim=pair_dim,
        num_heads=num_heads,
        head_dim=head_dim,
        compute_capability=capability,
        device=z.device,
        norm_kind=norm_kind,
    )
    if shape_reason is not None:
        return shape_reason

    parameter_dtypes = (
        (torch.float32,)
        if norm_kind == "rms_norm"
        else (
            (activation_dtype, torch.float32) if autocast_lowp else (activation_dtype,)
        )
    )
    for tensor in (w_proj_z, w_proj_g, w_proj_o, w_ln_z, b_ln_z):
        if tensor is None:
            continue
        if (
            tensor.dtype not in parameter_dtypes
            or tensor.device != activation_device
            or not tensor.is_contiguous()
        ):
            return "a required parameter has unsupported dtype, device, or layout"
    bias_sizes = (
        (b_proj_z, num_heads),
        (b_proj_g, channels),
        (b_proj_o, channels),
    )
    for bias, size in bias_sizes:
        if bias is not None and (
            bias.dtype not in parameter_dtypes
            or bias.device != activation_device
            or not bias.is_contiguous()
            or tuple(bias.shape) != (size,)
        ):
            return "an optional bias has unsupported shape, dtype, device, or layout"
    return None


def _flash_wholeop_preprojection_supported(*args, **kwargs) -> bool:
    """Return whether raw inputs satisfy the private APB flash contract."""
    return _flash_wholeop_preprojection_rejection_reason(*args, **kwargs) is None


def _flash_wholeop_supported(
    s: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    z: torch.Tensor,
    mask: torch.Tensor,
    num_heads: int,
    w_proj_z: torch.Tensor,
    w_proj_g: torch.Tensor,
    w_proj_o: torch.Tensor,
    w_ln_z: Optional[torch.Tensor],
    b_ln_z: Optional[torch.Tensor],
    b_proj_z: Optional[torch.Tensor],
    b_proj_g: Optional[torch.Tensor],
    b_proj_o: Optional[torch.Tensor],
    attn_scale: Optional[float],
    return_z_proj: bool,
    multiplicity: int,
    *,
    eps: float = 1.0e-5,
    inf: float = 1.0e6,
    compute_capability=_CAPABILITY_UNSET,
    norm_kind: str = "layer_norm",
) -> bool:
    """Compose the raw and projected whole-op support checks."""
    if q.ndim != 4:
        return False
    projected_channels = q.shape[1] * q.shape[3]
    if not _flash_wholeop_preprojection_supported(
        s,
        z,
        mask,
        num_heads,
        projected_channels,
        w_proj_z,
        w_proj_g,
        w_proj_o,
        w_ln_z,
        b_ln_z,
        b_proj_z,
        b_proj_g,
        b_proj_o,
        attn_scale,
        return_z_proj,
        multiplicity,
        eps=eps,
        inf=inf,
        compute_capability=compute_capability,
        norm_kind=norm_kind,
    ):
        return False
    capability = compute_capability
    if capability is _CAPABILITY_UNSET:
        capability = get_cuda_device_capability(z.device)
    allow_fp32_pair_storage = norm_kind == "rms_norm" and capability == (9, 0)
    return _flash_wholeop_projected_supported(
        s,
        q,
        k,
        v,
        z,
        num_heads,
        allow_fp32_pair_storage=allow_fp32_pair_storage,
    )


def _flash_wholeop_projected_rejection_reason(
    s: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    z: torch.Tensor,
    num_heads: int,
    *,
    allow_fp32_pair_storage: bool = False,
) -> Optional[str]:
    """Explain a projected-tensor contract rejection, or return ``None``."""
    if q.ndim != 4:
        return "projected Q must have B/H/N/D rank"
    activation_dtype = q.dtype
    activation_device = q.device
    # Kernels cast FP32 parameters at load sites under low-precision autocast.
    if (
        torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") != activation_dtype
    ):
        return "projected Q dtype does not match the active autocast dtype"
    for tensor in (s, k, v):
        if tensor.dtype != activation_dtype or tensor.device != activation_device:
            return "projected tensors must share activation dtype and device"
    if z.device != activation_device or (
        z.dtype != activation_dtype
        and not (allow_fp32_pair_storage and z.dtype == torch.float32)
    ):
        return "projected tensors must share activation dtype and device"
    if not (k.ndim == 4 and v.ndim == 4):
        return "projected K and V must have B/H/N/D rank"
    batch, heads, sequence, head_dim = q.shape
    if heads != num_heads:
        return "projected head count does not match num_heads"
    channels = heads * head_dim
    if not (
        tuple(k.shape) == (batch, heads, sequence, head_dim)
        and tuple(v.shape) == (batch, heads, sequence, head_dim)
        and tuple(s.shape) == (batch, sequence, channels)
    ):
        return "projected Q/K/V and single-input shapes are inconsistent"
    return None


def _flash_wholeop_projected_supported(*args, **kwargs) -> bool:
    """Return whether projected tensors satisfy the private runtime contract."""
    return _flash_wholeop_projected_rejection_reason(*args, **kwargs) is None


def _flash_runtime_available() -> bool:
    """Return whether the packaged flash runtime is importable."""
    return _FLASH_MODULE is not None


@triton_op(
    "cuequivariance::pair_update_finalize_masked_attention_bias",
    mutates_args=(),
)
def _pair_update_finalize_masked_attention_bias_op(
    pair_repr: torch.Tensor,
    transition: torch.Tensor,
    mask: torch.Tensor,
    w_ln_z: torch.Tensor,
    w_proj_z: torch.Tensor,
    b_proj_z: Optional[torch.Tensor],
    eps: float,
    inf: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Own the exact residual and already-masked next-layer APB.

    The launcher re-derives the schedule from ``pair_repr.device`` and the
    tensor metadata; the public wrapper has already applied the evidence
    envelope and the physical kernel gate before calling this op.
    """
    flash = _require_flash_module()
    return flash.run_pair_update_finalize_masked_attention_bias_narrow(
        pair_repr,
        transition,
        mask,
        w_ln_z,
        w_proj_z,
        b_proj_z,
        eps,
        inf,
    )


# Keep metadata CUDA-free even though the real launcher enters a device context.
@_pair_update_finalize_masked_attention_bias_op.register_fake
def _pair_update_finalize_masked_attention_bias_fake(
    pair_repr: torch.Tensor,
    transition: torch.Tensor,
    mask: torch.Tensor,
    w_ln_z: torch.Tensor,
    w_proj_z: torch.Tensor,
    b_proj_z: Optional[torch.Tensor],
    eps: float,
    inf: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FakeTensor metadata for the fused masked-APB handoff."""
    del transition, mask, w_ln_z, b_proj_z, eps, inf
    batch, sequence = pair_repr.shape[:2]
    heads = w_proj_z.shape[0]
    return pair_repr.new_empty(pair_repr.shape), pair_repr.new_empty(
        (batch, heads, sequence, sequence), dtype=torch.bfloat16
    )


def _run_flash_forward(
    s: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    z: torch.Tensor,
    mask: torch.Tensor,
    w_proj_z: torch.Tensor,
    w_proj_g: torch.Tensor,
    w_proj_o: torch.Tensor,
    w_ln_z: torch.Tensor,
    b_ln_z: Optional[torch.Tensor],
    b_proj_z: Optional[torch.Tensor],
    b_proj_g: Optional[torch.Tensor],
    b_proj_o: Optional[torch.Tensor],
    attn_scale: Optional[float] = None,
    norm_kind: str = "layer_norm",
) -> torch.Tensor:
    """Run inference through the compile-compatible private custom op."""
    tensors = (
        s,
        q,
        k,
        v,
        z,
        mask,
        w_proj_z,
        w_proj_g,
        w_proj_o,
        w_ln_z,
        b_ln_z,
        b_proj_z,
        b_proj_g,
        b_proj_o,
    )
    if torch.is_grad_enabled() and any(
        tensor is not None and tensor.requires_grad for tensor in tensors
    ):
        raise RuntimeError(
            "_run_flash_forward is inference-only; gradient-requiring inputs must "
            "use the training boundary"
        )
    return torch.ops.cuequivariance.apb_flash_forward(
        s,
        q,
        k,
        v,
        z,
        mask,
        w_proj_z,
        w_proj_g,
        w_proj_o,
        w_ln_z,
        b_ln_z,
        b_proj_z,
        b_proj_g,
        b_proj_o,
        attn_scale,
        False,
        norm_kind,
        False,
    )[0]


# Saved activations are explicit outputs because setup_context only sees I/O.


@torch.library.custom_op(
    "cuequivariance::apb_flash_forward",
    mutates_args=(),
    device_types="cuda",
)
def _apb_flash_fwd_op(
    s: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    z: torch.Tensor,
    mask: torch.Tensor,
    w_proj_z: torch.Tensor,
    w_proj_g: torch.Tensor,
    w_proj_o: torch.Tensor,
    w_ln_z: torch.Tensor,
    b_ln_z: Optional[torch.Tensor],
    b_proj_z: Optional[torch.Tensor],
    b_proj_g: Optional[torch.Tensor],
    b_proj_o: Optional[torch.Tensor],
    attn_scale: Optional[float],
    save_for_backward: bool,
    norm_kind: str,
    save_lowp: bool = False,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Run the packaged flash forward and expose saved tensors to autograd."""
    flash = _require_flash_module()
    return flash.run_fwd_narrow(
        s,
        q,
        k,
        v,
        z,
        mask,
        w_proj_z,
        w_proj_g,
        w_proj_o,
        w_ln_z,
        b_ln_z,
        b_proj_z=b_proj_z,
        b_proj_g=b_proj_g,
        b_proj_o=b_proj_o,
        attn_scale=attn_scale,
        save_for_backward=save_for_backward,
        norm_kind=norm_kind,
        save_lowp=save_lowp,
    )


@torch.library.register_fake("cuequivariance::apb_flash_forward")
def _apb_flash_fwd_fake(
    s: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    z: torch.Tensor,
    mask: torch.Tensor,
    w_proj_z: torch.Tensor,
    w_proj_g: torch.Tensor,
    w_proj_o: torch.Tensor,
    w_ln_z: torch.Tensor,
    b_ln_z: Optional[torch.Tensor],
    b_proj_z: Optional[torch.Tensor],
    b_proj_g: Optional[torch.Tensor],
    b_proj_o: Optional[torch.Tensor],
    attn_scale: Optional[float],
    save_for_backward: bool,
    norm_kind: str,
    save_lowp: bool = False,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Return FakeTensor metadata for the flash forward custom op."""
    batch, num_heads, sequence, head_dim = q.shape
    channels = num_heads * head_dim
    token_rows = batch * sequence
    pair_rows = batch * sequence * sequence
    out = q.new_empty((batch, sequence, channels))
    bias = q.new_empty((batch, num_heads, sequence, sequence))
    lse = q.new_empty(
        (batch, num_heads, sequence) if save_for_backward else (1,),
        dtype=torch.float32,
    )
    saved_dtype = q.dtype if q.dtype == torch.float16 or save_lowp else torch.float32
    o = q.new_empty(
        (token_rows, channels) if save_for_backward else (1,),
        dtype=saved_dtype,
    )
    y = q.new_empty((token_rows, channels))
    save_or_use_g = save_for_backward or sequence > 512
    g = q.new_empty(
        (token_rows, channels) if save_or_use_g else (1,),
        dtype=saved_dtype,
    )
    rstd_rows = pair_rows if save_for_backward else 1
    mean_rows = 1 if norm_kind == "rms_norm" else rstd_rows
    pair_mean = q.new_empty((mean_rows,), dtype=torch.float32)
    pair_rstd = q.new_empty((rstd_rows,), dtype=torch.float32)
    return (out, bias, lse, o, y, g, pair_mean, pair_rstd)


@torch.library.custom_op(
    "cuequivariance::apb_flash_backward",
    mutates_args=(),
    device_types="cuda",
)
def _apb_flash_bwd_op(
    grad_out: torch.Tensor,
    bias: torch.Tensor,
    lse: torch.Tensor,
    o: torch.Tensor,
    y: torch.Tensor,
    g: torch.Tensor,
    pair_mean: torch.Tensor,
    pair_rstd: torch.Tensor,
    s: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    z: torch.Tensor,
    mask: torch.Tensor,
    w_proj_z: torch.Tensor,
    w_proj_g: torch.Tensor,
    w_proj_o: torch.Tensor,
    w_ln_z: torch.Tensor,
    b_ln_z: Optional[torch.Tensor],
    b_proj_z: Optional[torch.Tensor],
    b_proj_g: Optional[torch.Tensor],
    b_proj_o: Optional[torch.Tensor],
    attn_scale: Optional[float],
    norm_kind: str,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Run the packaged flash backward and normalize gradient dtypes."""
    flash = _require_flash_module()
    (
        grad_s,
        grad_q,
        grad_k,
        grad_v,
        grad_z,
        grad_w_proj_z,
        grad_w_proj_g,
        grad_w_proj_o,
        grad_w_ln_z,
        grad_b_ln_z,
        grad_b_proj_z,
        grad_b_proj_g,
        grad_b_proj_o,
    ) = flash.run_bwd_narrow(
        bias,
        lse,
        o,
        y,
        g,
        pair_mean,
        pair_rstd,
        s,
        q,
        k,
        v,
        z,
        mask,
        w_proj_z,
        w_proj_g,
        w_proj_o,
        w_ln_z,
        b_ln_z,
        grad_out.contiguous(),
        b_proj_z=b_proj_z,
        b_proj_g=b_proj_g,
        b_proj_o=b_proj_o,
        attn_scale=attn_scale,
        norm_kind=norm_kind,
    )

    return (
        grad_s.to(s.dtype).contiguous(),
        grad_q.to(q.dtype).contiguous(),
        grad_k.to(k.dtype).contiguous(),
        grad_v.to(v.dtype).contiguous(),
        grad_z.to(z.dtype).contiguous(),
        grad_w_proj_z.to(w_proj_z.dtype).contiguous(),
        grad_w_proj_g.to(w_proj_g.dtype).contiguous(),
        grad_w_proj_o.to(w_proj_o.dtype).contiguous(),
        grad_w_ln_z.to(w_ln_z.dtype).contiguous(),
        grad_b_ln_z.to(b_ln_z.dtype).contiguous()
        if b_ln_z is not None and grad_b_ln_z is not None
        else grad_out.new_zeros(1),
        grad_b_proj_z.to(b_proj_z.dtype).contiguous()
        if b_proj_z is not None
        else grad_out.new_zeros(1),
        grad_b_proj_g.to(b_proj_g.dtype).contiguous()
        if b_proj_g is not None
        else grad_out.new_zeros(1),
        grad_b_proj_o.to(b_proj_o.dtype).contiguous()
        if b_proj_o is not None
        else grad_out.new_zeros(1),
    )


@torch.library.register_fake("cuequivariance::apb_flash_backward")
def _apb_flash_bwd_fake(
    grad_out: torch.Tensor,
    bias: torch.Tensor,
    lse: torch.Tensor,
    o: torch.Tensor,
    y: torch.Tensor,
    g: torch.Tensor,
    pair_mean: torch.Tensor,
    pair_rstd: torch.Tensor,
    s: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    z: torch.Tensor,
    mask: torch.Tensor,
    w_proj_z: torch.Tensor,
    w_proj_g: torch.Tensor,
    w_proj_o: torch.Tensor,
    w_ln_z: torch.Tensor,
    b_ln_z: Optional[torch.Tensor],
    b_proj_z: Optional[torch.Tensor],
    b_proj_g: Optional[torch.Tensor],
    b_proj_o: Optional[torch.Tensor],
    attn_scale: Optional[float],
    norm_kind: str,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Return FakeTensor metadata for the flash backward custom op."""
    return (
        torch.empty_like(s),
        torch.empty_like(q),
        torch.empty_like(k),
        torch.empty_like(v),
        torch.empty_like(z),
        torch.empty_like(w_proj_z),
        torch.empty_like(w_proj_g),
        torch.empty_like(w_proj_o),
        torch.empty_like(w_ln_z),
        torch.empty_like(b_ln_z) if b_ln_z is not None else s.new_zeros(1),
        # The one-element tensors provide only dtype/device metadata. Autograd
        # discards them for absent Optional inputs below; they never stand in
        # for the shape of ``s``.
        torch.empty_like(b_proj_z) if b_proj_z is not None else s.new_zeros(1),
        torch.empty_like(b_proj_g) if b_proj_g is not None else s.new_zeros(1),
        torch.empty_like(b_proj_o) if b_proj_o is not None else s.new_zeros(1),
    )


def _apb_flash_setup_context(ctx, inputs, output):
    """Save the forward inputs and explicit activation outputs for backward."""
    (
        s,
        q,
        k,
        v,
        z,
        mask,
        w_proj_z,
        w_proj_g,
        w_proj_o,
        w_ln_z,
        b_ln_z,
        b_proj_z,
        b_proj_g,
        b_proj_o,
        attn_scale,
        _save_for_backward,
        norm_kind,
        _save_lowp,
    ) = inputs
    _, bias, lse, o, y, g, pair_mean, pair_rstd = output
    # These tensors are saved-state plumbing, not differentiable API outputs.
    # The registered backward consumes them but intentionally defines gradients
    # only for the public attention output in slot zero.
    ctx.mark_non_differentiable(bias, lse, o, y, g, pair_mean, pair_rstd)
    ctx.attn_scale = attn_scale
    ctx.norm_kind = norm_kind
    ctx.save_for_backward(
        bias,
        lse,
        o,
        y,
        g,
        pair_mean,
        pair_rstd,
        s,
        q,
        k,
        v,
        z,
        mask,
        w_proj_z,
        w_proj_g,
        w_proj_o,
        w_ln_z,
        b_ln_z,
        b_proj_z,
        b_proj_g,
        b_proj_o,
    )


def _apb_flash_backward(ctx, grad_out, *_activation_grads):
    """Adapt custom-op backward outputs to the forward input signature."""
    (
        bias,
        lse,
        o,
        y,
        g,
        pair_mean,
        pair_rstd,
        s,
        q,
        k,
        v,
        z,
        mask,
        w_proj_z,
        w_proj_g,
        w_proj_o,
        w_ln_z,
        b_ln_z,
        b_proj_z,
        b_proj_g,
        b_proj_o,
    ) = ctx.saved_tensors
    grads = torch.ops.cuequivariance.apb_flash_backward(
        grad_out.contiguous(),
        bias,
        lse,
        o,
        y,
        g,
        pair_mean,
        pair_rstd,
        s,
        q,
        k,
        v,
        z,
        mask,
        w_proj_z,
        w_proj_g,
        w_proj_o,
        w_ln_z,
        b_ln_z,
        b_proj_z,
        b_proj_g,
        b_proj_o,
        ctx.attn_scale,
        ctx.norm_kind,
    )
    bias_grads = tuple(
        grad if bias is not None else None
        for grad, bias in zip(grads[-3:], (b_proj_z, b_proj_g, b_proj_o), strict=True)
    )
    # The backward custom-op schema always returns Tensor outputs, including
    # placeholders for absent Optional inputs. The registered autograd formula
    # must map those slots back to None before returning to PyTorch. grads
    # mirrors run_bwd_narrow's 13 outputs positionally:
    #   [0:5]  grad_s, grad_q, grad_k, grad_v, grad_z
    #   [5:9]  grad_w_bias, grad_w_g, grad_w_o, grad_w_ln_z
    #   [9]    grad_b_ln_z (placeholder when b_ln_z is None under rms_norm)
    #   [-3:]  grad_b_proj_z, grad_b_proj_g, grad_b_proj_o
    ln_beta_grad = grads[9] if b_ln_z is not None else None
    return (
        *grads[:5],
        None,
        *grads[5:9],
        ln_beta_grad,
        *bias_grads,
        None,
        None,
        None,
        None,
    )


torch.library.register_autograd(
    "cuequivariance::apb_flash_forward",
    _apb_flash_backward,
    setup_context=_apb_flash_setup_context,
)
