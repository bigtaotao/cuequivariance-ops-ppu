# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

import math
import os
import struct
import warnings
from enum import IntEnum
from typing import Dict, List, NamedTuple, Optional, Tuple

import torch

import cuequivariance_ops_torch._ext as ops
from cuequivariance_ops_torch._sm107_guard import _require_rubin_sm100f_build
from cuequivariance_ops_torch.utils import (
    is_in_export_mode,
    maybe_to,
    nvtx_range,
    warn_eager_only,
)

CUEQ_TRIATTN_FALLBACK_THRESHOLD: int = int(
    os.getenv("CUEQ_TRIATTN_FALLBACK_THRESHOLD", "100")
)
CUEQ_TORCH_COMPILE: int = int(os.getenv("CUEQ_TORCH_COMPILE", "0"))
# Debug-only: when set, triangle_attention raises (instead of silently clamping)
# if any kv_lengths value exceeds S_kv. Off by default and skipped under
# torch.compile because the check is a host sync (see _validate_kv_lengths).
CUEQ_TRIATTN_VALIDATE_KV_LENGTHS: int = int(
    os.getenv("CUEQ_TRIATTN_VALIDATE_KV_LENGTHS", "0")
)


class FwdBackend(IntEnum):
    """Forward kernel families; values mirror cudnn_fmha::FwdBackend."""

    GENERIC = 0
    SM100F = 1
    SM120F = 2
    SM107A = 3


_TORCH_COMPILE_MODES = {
    1: "default",
    2: "reduce-overhead",
    3: "max-autotune",
    4: "max-autotune-no-cudagraphs",
}


def _maybe_compile(fn):
    mode = _TORCH_COMPILE_MODES.get(CUEQ_TORCH_COMPILE)
    return torch.compile(fn, mode=mode) if mode is not None else fn


def _validate_fast_inference(
    fast: bool,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
) -> None:
    if not fast:
        return
    inference_only = not (
        q.requires_grad or k.requires_grad or v.requires_grad or bias.requires_grad
    )
    if not torch.jit.is_scripting() and torch.compiler.is_compiling():
        torch._check(inference_only)
    elif not inference_only:
        raise ValueError(
            "triangle_attention: fast=True is inference-only; detach q/k/v/bias "
            "or use fast=False for autograd"
        )


# Cache at module load time so torch.compile/dynamo can trace through the backend
# predicates without hitting nanobind functions, which Dynamo cannot trace.
_HAS_SM100F_SUPPORT: bool = ops.has_sm100f_support()
_HAS_SM107F: bool = ops.has_sm107f_support()
_HAS_SM107A_SUPPORT: bool = ops.has_sm107a_support()
# Head dimension -> canonical FP32 softmax scale of each compiled sm107a forward profile.
_SM107A_PROFILES: Dict[int, float] = (
    dict(ops.sm107a_profiles()) if _HAS_SM107A_SUPPORT else {}
)


def _float32_neighbourhood(value: float) -> Tuple[float, float, bool]:
    """The doubles that round to nearest to the float32 ``value``: the open interval
    between the midpoints to its two float32 neighbours, plus whether those midpoints
    themselves tie to ``value`` (round-to-nearest-even: an even significand)."""
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    below, above = (
        struct.unpack("<f", struct.pack("<I", bits + step))[0] for step in (-1, 1)
    )
    return (below + value) / 2, (value + above) / 2, bits % 2 == 0


# Scales the binding's float conversion maps onto each profile's FP32 value; computed once
# so the traced predicate only compares Python floats.
_SM107A_SCALE_BOUNDS: Dict[int, Tuple[float, float, bool]] = {
    head_dim: _float32_neighbourhood(scale)
    for head_dim, scale in _SM107A_PROFILES.items()
}


def _scale_rounds_to_profile(scale: float, head_dim: int) -> bool:
    """Whether ``scale`` reaches the sm107a kernels as the profile's FP32 scale."""
    low, high, ties_to_profile = _SM107A_SCALE_BOUNDS[head_dim]
    return low < scale < high or (ties_to_profile and (scale == low or scale == high))


_HAS_SM120F_SUPPORT: bool = ops.has_sm120f_support()


class BackendSupport(NamedTuple):
    """Compile-time kernel-family availability consumed by the fallback diagnosis.

    Mirrors the C++ CUDA_HAS_* build macros. Construct with keyword arguments
    at call time (the tests monkeypatch the _HAS_* module flags).
    """

    sm100f: bool
    sm107f: bool


# Which device compute-caps have already emitted the dense-mask off-fast-path
# warning this process. Rate-limits the banner to once per device_cc so a hot path
# that hits dense masks every call doesn't flood the log (5,360x in one CI run).
# Tests that assert the warning fires must clear this (see reset_offpath_warn_dedup).
_warned_dense_mask_offpath: set = set()

warnings.simplefilter("once")


@torch.jit.ignore
def _get_device_cc(device: torch.device) -> List[int]:
    """Get the CUDA compute capability of the device.

    Args:
        device: The torch CUDA device to query for compute capability.

    Returns:
        A list of two integers representing the major and minor version of the
        compute capability (e.g., [8, 0] for compute capability 8.0).
    """
    # Torch custom_op schema doesn't support Tuple[int, int], so we need to convert it to List[int]
    return list(torch.cuda.get_device_capability(device=device))


def _fallback_threshold():
    """
    Returns cached value of the environment variable
    """
    return CUEQ_TRIATTN_FALLBACK_THRESHOLD


@torch.jit.ignore
def _vectorizable_layout_ok(t: torch.Tensor) -> bool:
    """Check the SM100f/SM120f layout contract for a 5-D tensor [B, I, H, S, D]:
    - D-axis (dim 4) must be stride-1 (element stride)
    - all outer strides must be 16-byte aligned (required for 16-byte vector loads)
    - the S-row stride (dim 3) must fit int32
    Outer axis order is unconstrained, so permuted storage such as [B, I, S, H, D]
    is admitted.
    """
    strides = t.stride()
    if strides[4] != 1:
        return False
    if strides[3] > torch.iinfo(torch.int32).max:
        return False
    elem = t.element_size()
    return all((s * elem) % 16 == 0 for s in strides[:4])


@torch.jit.ignore
def _is_dense_permutation(t: torch.Tensor) -> bool:
    """True when t's strides are a permutation of a densely packed layout.

    Training needs this and not just _vectorizable_layout_ok: the kernels pair
    each input with its gradient in one stride set (q/dQ, k/dK, v/dV), and the
    gradients come from empty_like/zeros_like, which reproduce a tensor's
    strides only when it is dense. For a slice (fused QKV, padded allocation)
    empty_like compacts, so the gradient would disagree with its input.
    """
    expected = 1
    for stride, size in sorted(zip(t.stride(), t.shape)):
        if size != 1 and stride != expected:
            return False
        expected *= size
    return True


@torch.jit.ignore
def _layout_ok(t: torch.Tensor, require_dense: bool) -> bool:
    """Admission test for the vector-load layout contract. require_dense narrows
    it to dense permutations, which is what training needs."""
    if not _vectorizable_layout_ok(t):
        return False
    return _is_dense_permutation(t) if require_dense else True


@torch.jit.ignore
def _should_use_tf32(q) -> bool:
    """
    Whether or not TF32 triangle attention kernel should be used for q
    Always False for 16-bit types, otehrwise depends on global setting and env
    """
    if q.dtype != torch.float32:
        return False
    tf32_override = os.getenv("NVIDIA_TF32_OVERRIDE")
    return (
        tf32_override != "0" and torch.backends.cuda.matmul.allow_tf32
    ) or tf32_override == "1"


def _triangle_attention_torch(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    bias: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    out: Optional[torch.Tensor] = None,
    return_aux: bool = False,
    actual_s_kv: Optional[torch.Tensor] = None,
):
    """PyTorch reference implementation matching the CUDA API and precision.

    When ``actual_s_kv`` is provided, this function owns the zero-length row
    contract for output and auxiliary tensors.
    """

    if scale is None:
        scale = 1.0 / (query.shape[-1] ** 0.5)

    # Permute key for matrix multiplication
    inds: List[int] = [1, 0]
    zero_index = -1 * len(inds)
    first_inds = list(range(len(key.shape[:zero_index])))
    key = key.permute(first_inds + [zero_index + i for i in inds])

    # Compute attention scores
    a = torch.matmul(query * scale, key)

    # Add biases
    if mask is not None:
        mask_inf = 6e4 if query.dtype == torch.float16 else 1e9
        mask = -mask_inf * (~mask).to(dtype=a.dtype)
        biases = [mask, bias]
    else:
        biases = [bias]

    for b in biases:
        a = a + b.to(dtype=a.dtype)

    if a.size(-1) == 0:
        output = (
            torch.matmul(a, value) if out is None else torch.matmul(a, value, out=out)
        )
        if return_aux:
            softmax_lse = query.new_zeros(query.shape[:-1], dtype=torch.float32)
            softmax_max = torch.zeros_like(softmax_lse)
    else:
        if return_aux:
            softmax_max = a.max(dim=-1)[0].to(dtype=torch.float32)
            softmax_lse = torch.logsumexp(a, dim=-1).to(dtype=torch.float32)

        a = torch.nn.functional.softmax(a, -1)
        if out is None:
            output = torch.matmul(a, value)
        else:
            output = torch.matmul(a, value, out=out)

    # Handle output and auxiliary tensor values for rows where the attention (key/value) set is empty (zero-length rows)
    if actual_s_kv is not None:
        valid_output_rows = (actual_s_kv > 0).view(
            query.shape[0], query.shape[1], 1, 1, 1
        )
        if out is None:
            output = output * valid_output_rows.to(dtype=output.dtype)
        else:
            output.mul_(valid_output_rows.to(dtype=output.dtype))
        if return_aux:
            valid_aux_rows = valid_output_rows.view(
                query.shape[0], query.shape[1], 1, 1
            )
            softmax_lse = torch.where(
                valid_aux_rows, softmax_lse, torch.zeros_like(softmax_lse)
            )
            softmax_max = torch.where(
                valid_aux_rows, softmax_max, torch.zeros_like(softmax_max)
            )

    if return_aux:
        return output, softmax_lse, softmax_max
    return output


@torch.jit.ignore
def _can_run_sm100f_impl(
    q,
    k,
    training,
    mask: Optional[torch.Tensor] = None,
    actual_s_kv: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
):
    """
    Checks sm100f kernel support conditions for q and k on current device
    sm100f kernel requires:
    1. Compiled with CUDA 12.9+ (build-time requirement)
    2. cc 10.0, 10.3, or 10.7 (runtime device requirement)
    3. q, k and v are of dtype BF16 or FP16
    4. k.shape[3] (S_kv) is a positive multiple of 8 for forward
    5. q.shape[-1] (hidden dimension) is multiple of 8 and:
       - forward:  D <= 256
       - backward: D <= 128
    6. bias is of same dtype as q/k/v
    7. no arbitrary dense mask is provided; prefix masks must be passed as
       actual_s_kv / kv_lengths. The one exception is the backward of a
       forward the sm107a family ran with a dense mask
       (``_sm107a_boolean_backward``).

    The SM100f forward mask path only handles sequence-length/prefix masks
    reliably. The public API accepts arbitrary boolean masks, so route masked
    forwards away from SM100f until the SM100f mask kernel supports that
    contract.
    BF16 forward and backward use the same SM100f family on validated SM10.x
    devices when both kernel profiles accept the shape. The B300/sm_103
    backward reductions are not bitwise deterministic, matching the shipped
    0.10 route; sampled errors remain within the existing gradient tolerances.
    SM10.7 (Rubin) is admitted only when its family-compatible kernel was built.
    TODO: support FP32/TF32 in sm100f kernel
    """
    # Check if SM100f kernels were compiled (requires CUDA 12.9+)
    # Use cached module-level constant so torch.compile/dynamo can trace through this function
    # without hitting the nanobind (nb_func) __call__ which dynamo cannot trace.
    if not _HAS_SM100F_SUPPORT:
        return False, _get_device_cc(q.device)

    device_cc = _get_device_cc(q.device)
    # The internal generated-prefix wrapper form passes its prefix mask together
    # with the original lengths. Keep that representation eligible for SM100f:
    # the caller owns zero-length output postprocessing for this two-input form.
    if (
        mask is not None
        and actual_s_kv is None
        and not (training and _sm107a_boolean_backward(q, k, scale))
    ):
        return False, device_cc

    # Mirrors the two kSm100f catalog rows in backend_dispatch.cpp:
    # {10.0, 10.3} x sm100f fatbin, {10.7} x (sm100f && sm107f) fatbins.
    device_can_run_sm100f = device_cc in ([10, 0], [10, 3]) or (
        device_cc == [10, 7] and _HAS_SM107F
    )
    hidden_dim = q.shape[-1]

    run_sm100f = (
        device_can_run_sm100f
        and q.dtype in [torch.bfloat16, torch.float16]
        and hidden_dim <= (128 if training else 256)
        and hidden_dim % 8 == 0
        and k.shape[3] > 0
    )

    # only forward kernel has this limitation
    if run_sm100f and (not training) and k.shape[3] % 8 != 0:
        # When all other conditions are met except for S_kv % 8 == 0,
        # we issue a warning to let the user know so that they can pad their
        # input to use the kernel. We don't want to implicitly pad the input here
        # because we would otherwise have to handle the padding for backward pass
        # and because it's usually way more efficient to pad from the beginning
        # of the data or model workflow than padding at every triangle_attention API
        # call.
        run_sm100f = False
        warn_eager_only(
            "Can't use SM100f kernel because k.shape[3] (S_kv) is not a multiple of 8. Please consider padding for maximum performance on an SM100f-supported GPU."
        )
    return run_sm100f, device_cc


@torch.jit.ignore
def _can_run_sm100f(q, k, mask=None, actual_s_kv=None):
    """Forward SM100f eligibility (D <= 256); twin of ``_can_run_sm100f_bwd``."""
    return _can_run_sm100f_impl(q, k, False, mask, actual_s_kv)


@torch.jit.ignore
def _can_run_sm100f_bwd(q, k, mask=None, actual_s_kv=None, *, scale):
    """Backward SM100f eligibility; narrows to D <= 128. ``scale`` (None = the
    public default) steers only the dense-mask pairing with an sm107a forward."""
    return _can_run_sm100f_impl(q, k, True, mask, actual_s_kv, scale)


@torch.jit.ignore
def _can_run_sm107a(q, k, scale):
    """Forward sm107a eligibility: the Rubin BF16 forward family.

    Mirrors the kSm107a catalog row in backend_dispatch.cpp and the launcher
    checks in run_fmha_sm107.cu:
    1. the extension was built with sm107a support (CUDA 13.4+) and cc == 10.7
    2. q, k and v are BF16
    3. q.shape[-1] is a compiled profile (16, 32, 64 or 128)
    4. k.shape[3] (S_kv) is a positive multiple of 8 above 64: lengths that fit
       the 64-key tile are rejected by the 128-key profiles, while the 64-key
       D=128 profile takes any positive length
    5. the softmax scale is the profile's canonical 1/sqrt(D): ``None`` or any
       double that rounds to the compiled FP32 value (``D ** -0.5`` and
       ``1 / math.sqrt(D)`` both do), matching the binding's float conversion
    Dense Boolean masks, kv_lengths and unmasked inputs are all consumed
    in-kernel; fully masked rows return zero output and LSE/MAX of -1e9.
    Returns ``(run_sm107a, device_cc)``.
    """
    device_cc = _get_device_cc(q.device)
    hidden_dim = q.shape[-1]
    run_sm107a = (
        _HAS_SM107A_SUPPORT
        and device_cc == [10, 7]
        and q.dtype == torch.bfloat16
        and hidden_dim in _SM107A_PROFILES
        and k.shape[3] > 0
        and k.shape[3] % 8 == 0
        and (k.shape[3] > 64 or hidden_dim == 128)
        and (scale is None or _scale_rounds_to_profile(scale, hidden_dim))
    )
    return run_sm107a, device_cc


@torch.jit.ignore
def _sm107a_boolean_backward(q, k, scale):
    """Whether the SM100f backward may consume a dense Boolean mask: only behind
    a forward the sm107a family ran, and only for S_kv > 64 (the short-key D=128
    forward profile keeps the generic backward)."""
    return _can_run_sm107a(q, k, scale)[0] and k.shape[3] > 64


@torch.jit.ignore
def _can_run_sm120f(q, k):
    """Checks SM120f kernel support for q and k on the current device.

    SM120 cannot run the SM100f tcgen05 kernels, so SM120f uses a dedicated mma.sync
    forward kernel (run_fmha_sm120). It requires:
    1. the extension was built with SM120f support and cc == 12.0
    2. q, k and v are of dtype BF16 or FP16
    3. k.shape[3] (S_kv) is a positive multiple of 8 (forward and backward)
    4. q.shape[-1] (hidden dimension) is one of 16, 32, 64, or 128
    5. masking is applied inside the kernel, with no PyTorch fallback: a dense
       boolean mask of any pattern is used as-is, and kv_lengths (int32 per-row
       prefix lengths) are consumed directly on-device rather than first being
       expanded into a dense prefix mask. Both forms work for every supported
       dtype and hidden dimension.

    One predicate gates both passes: the SM120f forward and backward profiles
    are identical (mirroring the C++ kSm120f catalog row in
    backend_dispatch.cpp, whose fwd and bwd shapes share ``sm120f_shape``),
    so ``_can_run_sm120f_bwd`` delegates to this same selection.
    Returns ``(run_sm120f, device_cc)``.

    Like SM100f, the SM120f kernel reads triangle bias in the q/k/v element
    type. ``_convert_bias`` therefore rounds user bias to ``q.dtype`` before
    dispatch.
    """
    device_cc = _get_device_cc(q.device)

    # Mirrors the kSm120f catalog row in backend_dispatch.cpp (exact CC 12.0).
    device_can_run_sm120f = tuple(device_cc) == (12, 0)
    hidden_dim = q.shape[-1]
    run_sm120f = (
        _HAS_SM120F_SUPPORT
        and device_can_run_sm120f
        and q.dtype in [torch.bfloat16, torch.float16]
        and all(dim > 0 for dim in q.shape)
        and all(dim > 0 for dim in k.shape)
        and hidden_dim in (16, 32, 64, 128)
    )

    if run_sm120f and k.shape[3] % 8 != 0:
        run_sm120f = False
        warn_eager_only(
            "Can't use SM120f kernel because k.shape[3] (S_kv) is not a multiple of 8. "
            "Please consider padding for maximum performance on Blackwell."
        )
    return run_sm120f, device_cc


@torch.jit.ignore
def _select_forward_backend(q, k, mask, actual_s_kv, scale, training):
    """Resolve the forward backend; catalog order (backend_dispatch.cpp): sm107a,
    then SM100f, then SM120f. ``scale`` is the user's softmax scale (None = the
    public default). ``training`` keeps a dense-Boolean-mask forward off sm107a
    when no backward pairs with it (``_sm107a_boolean_backward``), so both passes
    stay on one family."""
    run_sm107a, device_cc = _can_run_sm107a(q, k, scale)
    if (
        run_sm107a
        and training
        and mask is not None
        and actual_s_kv is None
        and not _sm107a_boolean_backward(q, k, scale)
    ):
        run_sm107a = False
    if run_sm107a:
        return FwdBackend.SM107A, device_cc
    run_sm100f, _ = _can_run_sm100f(q, k, mask, actual_s_kv)
    run_sm120f, _ = _can_run_sm120f(q, k)
    if run_sm100f:
        return FwdBackend.SM100F, device_cc
    if run_sm120f:
        return FwdBackend.SM120F, device_cc
    return FwdBackend.GENERIC, device_cc


@torch.jit.ignore
def _select_backward_backend(q, k, mask, actual_s_kv, scale):
    """Backward twin: SM100f narrows to its training profile (D <= 128) and
    also serves the sm107a forward family, whose kernels are forward-only;
    SM120f needs no narrowing -- its forward and backward profiles are identical."""
    run_sm100f, device_cc = _can_run_sm100f_bwd(q, k, mask, actual_s_kv, scale=scale)
    run_sm120f, _ = _can_run_sm120f(q, k)
    if run_sm100f:
        return FwdBackend.SM100F, device_cc
    if run_sm120f:
        return FwdBackend.SM120F, device_cc
    return FwdBackend.GENERIC, device_cc


@torch.jit.ignore
def _can_run_sm120f_bwd(q, k, mask, actual_s_kv):
    """Whether backward can use the production SM120f 16-bit family.

    It reuses the forward eligibility check instead of a backward-only one
    because -- unlike SM100f, which narrows to ``D <= 128`` for backward -- the
    SM120f forward and backward kernels accept the identical profile. Sharing the
    check keeps both passes on the same route, so backward consumes the same
    ``q.dtype``-rounded bias the forward used to produce ``lse``; that match is
    required for the recomputed gradients to be correct.

    FP16 and BF16 take the same route (only the in-kernel element and MMA types
    differ), and every supported hidden dim accepts int32 ``kv_lengths`` natively.
    """
    # The scale steers only the SM100f/sm107a dense-mask pairing, which cannot change
    # whether SM120f is selected.
    backend, device_cc = _select_backward_backend(q, k, mask, actual_s_kv, None)
    return backend == FwdBackend.SM120F, device_cc


@torch.jit.ignore
def _diagnose_triangle_attention_fallback(
    dtype: torch.dtype,
    device_cc: List[int],
    hidden_dim: int,
    s_kv: int,
    has_mask: bool,
    has_kv_lengths: bool,
    support: BackendSupport,
    training: bool,
):
    """Diagnose why a kernel is unavailable, as (reason, remedy) strings.

    Returns ``None`` when the inputs ARE kernel-eligible — in that case any
    fallback is the benign short-sequence heuristic, which the user need not act
    on. Pure / host-side (no tensors, no CUDA) so it is unit-testable on CPU.
    """
    if dtype == torch.float32:
        if hidden_dim > 32 or hidden_dim % 4 != 0:
            return (
                f"the float32 kernel requires hidden_dim % 4 == 0 and <= 32, got {hidden_dim}",
                "reduce hidden_dim to a multiple of 4 that is <= 32, or use fp16/bf16 for larger dims",
            )
        return None
    if dtype not in (torch.float16, torch.bfloat16):
        return (
            f"dtype {dtype} is unsupported (use float16/bfloat16, or float32 with hidden_dim <= 32)",
            "cast q/k/v to torch.float16 or torch.bfloat16",
        )
    if device_cc[0] == 12:
        # Across the whole 12.x family the specialized SM120f kernel targets
        # exactly cc 12.0, but the generic 16-bit kernel is binary-compatible
        # across the minor versions and stays valid for every D <= 128 divisible
        # by 8 and for arbitrary S_kv.
        if hidden_dim % 8 != 0 or hidden_dim > 128:
            return (
                f"hidden_dim {hidden_dim} is unsupported by the generic 16-bit kernel "
                "(needs %8 == 0 and <= 128)",
                "use a hidden_dim that is a multiple of 8 and <= 128",
            )
        return None
    if device_cc[0] == 8:
        # PPU-ZW810E / generic SM80 Triton Flash Triangle Attention supports
        # fp16/bf16 for D <= 128 divisible by 8 and arbitrary S_kv.
        if hidden_dim % 8 != 0 or hidden_dim > 128:
            return (
                f"hidden_dim {hidden_dim} is unsupported by the PPU/SM80 16-bit kernel "
                "(needs %8 == 0 and <= 128)",
                "use a hidden_dim that is a multiple of 8 and <= 128",
            )
        return None
    # fp16 / bf16 -> the SM100f fast path. Report the first failing condition,
    # mirroring _can_run_sm100f, so the remedy points at the real blocker.
    if not support.sm100f:
        return (
            "this build has no SM100f kernels (they require a CUDA 12.9+ build)",
            "rebuild cuequivariance-ops against CUDA 12.9 or newer",
        )
    if device_cc == [10, 7] and not support.sm107f:
        return (
            "this build has no sm_107f triangle-attention kernels for Rubin",
            "use a Rubin build with CUDA 13.4 or newer so libTriAttnSM100F contains 107f",
        )
    if device_cc not in ([10, 0], [10, 3], [10, 7]):
        return (
            f"GPU compute capability {device_cc[0]}.{device_cc[1]} is not the "
            "supported SM100f family (10.0 / 10.3 / 10.7)",
            "run on a B200 (sm_100), B300 (sm_103), or Rubin (sm_107) GPU",
        )
    max_d = 128 if training else 256
    if hidden_dim % 8 != 0 or hidden_dim > max_d:
        pass_name = "backward" if training else "forward"
        return (
            f"hidden_dim {hidden_dim} is unsupported by SM100f (needs %8 == 0 and "
            f"<= {max_d} for the {pass_name} pass)",
            f"use a hidden_dim that is a multiple of 8 and <= {max_d}",
        )
    if has_mask and not has_kv_lengths:
        return (
            "a dense boolean mask routes to the fallback — SM100f handles only "
            "right-padded / prefix (sequence) masks",
            "for right-padded masks pass kv_lengths=cuet.mask_to_kv_lengths(mask) "
            "instead of mask=",
        )
    if s_kv % 8 != 0:
        return (
            f"the key/value sequence length S_kv={s_kv} is not a multiple of 8 "
            "(required by the SM100f forward kernel)",
            "pad the key/value sequence length to a multiple of 8",
        )
    return None


@torch.jit.ignore
def _warn_triangle_attention_fallback(reason: str, remedy: str):
    """Emit a prominent, one-time warning that the slow PyTorch reference path
    is in use, with the reason and how to reach the fast SM100f kernel."""
    bar = "=" * 74
    warnings.warn(
        "\n"
        + bar
        + "\ncuequivariance triangle_attention: FALLING BACK to the slow PyTorch\n"
        "reference path instead of the fast SM100f kernel.\n"
        f"  Why: {reason}.\n"
        f"  Fix: {remedy}.\n"
        "  (Short sequences also fall back by design; tune the cutoff with the\n"
        "   CUEQ_TRIATTN_FALLBACK_THRESHOLD environment variable.)\n" + bar,
        stacklevel=3,
    )


@torch.jit.ignore
def _maybe_warn_dense_mask_offpath(
    mask: Optional[torch.Tensor],
    actual_s_kv: Optional[torch.Tensor],
    device_cc: List[int],
    dtype: torch.dtype,
    hidden_dim: int,
    s_kv: int,
    on_fast_path: bool,
    training: bool = False,
):
    """First line of defense: a dense boolean ``mask`` on an SM100f-capable GPU
    silently routes off the fast SM100f kernel (the generic CUDA kernel for
    D<=128, or the Torch reference otherwise). That is easy to miss — the perf
    is just quietly worse — so make it loud.

    Only fires when the dense mask is the SOLE blocker — i.e. passing
    ``kv_lengths`` instead WOULD reach SM100f. ``kv_lengths`` users are already on
    the fast path and stay silent.

    The public dispatch gates this helper eager-only. ``warnings.warn`` is not
    traceable under ``torch.compile(fullgraph=True)``.
    """
    if on_fast_path:
        return  # already on a fast path (SM100f, or sm107a consuming the mask)
    if not _HAS_SM100F_SUPPORT or device_cc not in ([10, 0], [10, 3], [10, 7]):
        return  # SM100f-only diagnostic; do not fire on SM80/PPU or non-SM100f builds
    if device_cc[0] == 12:
        # SM120f consumes the boolean mask in-kernel and _can_run_sm120f ignores
        # mask/kv_lengths, so on CC 12.x a mask is never the blocker and switching
        # to kv_lengths cannot change the backend; the advice below is SM100f-only.
        return
    if mask is None or actual_s_kv is not None:
        return  # not the dense-mask case (kv_lengths callers are fine)
    # Only advise "switch to kv_lengths" when that would actually reach SM100f.
    # Reuse the single source of truth (_diagnose_triangle_attention_fallback)
    # instead of re-deriving eligibility here — a hand-rolled copy already drifted
    # from _can_run_sm100f twice and would keep drifting across build, device,
    # dtype, dimension, mask, and sequence gates.
    # has_mask=False +
    # has_kv_lengths=True asks exactly "would the kv_lengths path be eligible here?"
    if (
        _diagnose_triangle_attention_fallback(
            dtype,
            device_cc,
            hidden_dim,
            s_kv,
            has_mask=False,
            has_kv_lengths=True,
            support=BackendSupport(sm100f=_HAS_SM100F_SUPPORT, sm107f=_HAS_SM107F),
            training=training,
        )
        is not None
    ):
        return  # switching to kv_lengths wouldn't help; the real blocker is elsewhere
    # Rate-limit: warn once per device compute-cap per process. The dispatch calls
    # this on every dense-mask forward, so without dedup the banner floods the log
    # (5,360x in one CI run). Once-per-device is loud enough to be seen without
    # becoming grep-noise.
    key = tuple(device_cc)
    if key in _warned_dense_mask_offpath:
        return
    _warned_dense_mask_offpath.add(key)
    bar = "=" * 74
    warnings.warn(
        "\n"
        + bar
        + "\ncuequivariance triangle_attention: NOT using the fast SM100f kernel.\n"
        "A dense boolean `mask` was passed on an SM100f-capable GPU, which routes\n"
        "this call OFF the SM100f fast path onto a slower kernel.\n"
        "  Fix: if your mask is right-padded (a prefix / sequence mask), pass\n"
        "       kv_lengths=cuet.mask_to_kv_lengths(mask) instead of mask= to use\n"
        "       the SM100f length fast path. Build kv_lengths once per forward and\n"
        "       reuse it across blocks.\n" + bar,
        stacklevel=3,
    )


def _convert_bias(
    bias, q, use_direct_path: bool, direct_path_name: str = "Blackwell SM100F/SM120F"
):
    """Convert bias to the dtype consumed by a generic SM80 or Blackwell SM100F/SM120F direct path."""
    if use_direct_path:
        # Both Blackwell direct paths require bias to have q's 16-bit element type.
        if bias.dtype != q.dtype:
            warn_eager_only(
                f"{direct_path_name} kernel expects bias to be of the same dtype as q so it's going to be cast to {q.dtype}. Check if you can change your code for maximum performance on Blackwell."
            )
            bias = bias.to(q.dtype)
    else:
        # The generic SM80 kernel requires FP32 bias.
        if bias.dtype != torch.float32:
            warn_eager_only(
                "Generic kernel expects bias to be float32 so it's going to be cast to torch.float32. Check if you can change your code for maximum performance."
            )
            bias = bias.to(torch.float32)
    # Normalize only after conversion so a LayoutLeft FP32 bias headed for a
    # BF16/FP16 direct path is copied once at the smaller destination dtype.
    return bias.contiguous()


def mask_to_kv_lengths(mask: torch.Tensor) -> torch.Tensor:
    """Convert a right-padded boolean mask to per-row key/value lengths.

    The accepted mask shape is ``[B, N, 1, 1, K]``. For ``B == 1`` the leading
    batch dimension may be omitted, matching ``triangle_attention`` mask
    handling. The mask must be prefix-shaped along the last dimension: all
    ``True`` values first, followed by all ``False`` values.
    """
    mask_bool = mask.to(dtype=torch.bool)
    while len(mask_bool.shape) < 5:
        mask_bool = mask_bool.unsqueeze(0)
    if mask_bool.ndim != 5 or mask_bool.shape[2:4] != (1, 1):
        raise ValueError(
            "mask_to_kv_lengths: mask must have shape (B, N, 1, 1, K) "
            f"after adding leading singleton dimensions, got {tuple(mask_bool.shape)}"
        )
    lengths = mask_bool.to(dtype=torch.int32).sum(dim=-1, keepdim=True).to(torch.int32)
    prefix = (
        torch.arange(mask_bool.shape[-1], device=mask_bool.device).view(
            1, 1, 1, 1, mask_bool.shape[-1]
        )
        < lengths
    )
    if not bool(torch.all(mask_bool == prefix).item()):
        raise ValueError("mask_to_kv_lengths: mask must be right-padded/prefix-shaped")
    return lengths.detach().contiguous()


def _validate_kv_lengths(
    kv_lengths: Optional[torch.Tensor],
    B: int,
    N: int,
    S_kv: int,
    device: torch.device,
) -> Optional[torch.Tensor]:
    if kv_lengths is None:
        return None
    if kv_lengths.dtype != torch.int32:
        raise ValueError(
            "triangle_attention: kv_lengths must have dtype torch.int32, "
            f"got {kv_lengths.dtype}"
        )
    if kv_lengths.device != device:
        raise ValueError(
            "triangle_attention: kv_lengths must be on the same device as q/k/v, "
            f"got {kv_lengths.device} vs {device}"
        )
    if kv_lengths.shape != (B, N, 1, 1, 1):
        raise ValueError(
            "triangle_attention: kv_lengths must have shape (B, N, 1, 1, 1) "
            f"matching q/k/v, got {tuple(kv_lengths.shape)}"
        )
    actual_s_kv = kv_lengths.detach().reshape(B, N)
    # Debug-only loud check: surface an out-of-range length instead of silently
    # clamping it. Costs a host sync (.item()), so it is opt-in (via
    # CUEQ_TRIATTN_VALIDATE_KV_LENGTHS) and skipped under torch.compile. It never
    # affects correctness — the clamp below always runs regardless.
    if CUEQ_TRIATTN_VALIDATE_KV_LENGTHS and not torch.compiler.is_compiling():
        if bool((actual_s_kv > S_kv).any().item()):
            raise ValueError(
                "triangle_attention: kv_lengths contains values > S_kv="
                f"{S_kv}; lengths must be <= S_kv. (This check is opt-in via "
                "CUEQ_TRIATTN_VALIDATE_KV_LENGTHS; without it, out-of-range values "
                "are clamped to S_kv.)"
            )
    # Clamp lengths to S_kv. A length > S_kv would otherwise drive the SM100f
    # kernel's KV tile-loop count and load-OOB bound (oob_M) past the end of the
    # K/V/bias buffers — an out-of-bounds read. Clamping the data here protects
    # every downstream path that consumes this value (the grad custom op, the
    # int32 mask-op inference route, and the backward via ctx.actual_s_kv), since
    # they all read these array values directly in the kernel. Device-side, so no
    # host sync / torch.compile graph break.
    actual_s_kv = actual_s_kv.clamp_max(S_kv).contiguous()
    return actual_s_kv


def _prefix_mask_from_actual_s_kv(actual_s_kv: torch.Tensor, S_kv: int) -> torch.Tensor:
    return torch.arange(S_kv, device=actual_s_kv.device).view(
        1, 1, 1, 1, S_kv
    ) < actual_s_kv.view(actual_s_kv.shape[0], actual_s_kv.shape[1], 1, 1, 1)


def _actual_s_kv_for_sm100f(
    actual_s_kv: Optional[torch.Tensor],
    s_kv: int,
) -> Optional[torch.Tensor]:
    if actual_s_kv is None:
        return None
    # The SM100f kernels use positive lengths as the prefix-mask fast path.
    # Low end: clamp zero rows to one for numerical safety; the Python wrapper
    # zeroes the corresponding output rows, and the upstream gradient entering the
    # custom op is therefore zero for those rows.
    # High end: clamp to s_kv — a length > s_kv would drive the kernel's KV
    # tile-loop / load-OOB bound past the K/V/bias buffers (OOB read). This also
    # guards the TRT path, which reaches the kernel through here without going via
    # _validate_kv_lengths.
    return actual_s_kv.clamp(min=1, max=s_kv).contiguous()


def _prepare_forward_mask_and_lengths(
    mask: Optional[torch.Tensor],
    actual_s_kv: Optional[torch.Tensor],
    s_kv: int,
    run_sm100f: bool,
    run_sm120f: bool,
    run_generic: bool,
    run_sm107a: bool,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    sm120f_kv_lengths = run_sm120f and mask is None and actual_s_kv is not None
    generic_kv_lengths = run_generic and mask is None and actual_s_kv is not None
    if generic_kv_lengths:
        mask = _prefix_mask_from_actual_s_kv(actual_s_kv, s_kv).contiguous()
    if run_sm107a and mask is not None:
        # The kernel classifies the Boolean mask into this int32 lengths workspace;
        # a fresh buffer keeps caller lengths (two-input form) untouched.
        actual_s_kv = torch.empty(mask.shape[:2], device=mask.device, dtype=torch.int32)
    elif run_sm100f or run_sm107a:
        actual_s_kv = _actual_s_kv_for_sm100f(actual_s_kv, s_kv)
    elif sm120f_kv_lengths:
        actual_s_kv = actual_s_kv.contiguous()
    else:
        # Boolean-mask SM120f and generic routes consume the mask, not lengths.
        actual_s_kv = None
    return mask, actual_s_kv


def _zero_invalid_rows(
    t: torch.Tensor, actual_s_kv: torch.Tensor, B: int, N: int
) -> torch.Tensor:
    """Zero the rows whose effective kv length is 0 (fully-masked).

    `_actual_s_kv_for_sm100f` clamps zero-length rows to 1 so the kernel does not
    NaN; the matching output rows are zeroed here to honor the contract.
    """
    valid_rows = (actual_s_kv > 0).view(B, N, 1, 1, 1)
    return t * valid_rows.to(dtype=t.dtype)


# TODO: support needs_input_grad
@torch.library.custom_op(
    "cuequivariance::triangle_attention_bwd",
    mutates_args=(),
    device_types="cuda",
)
def _(
    d_o: torch.Tensor,
    o: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    mask: Optional[torch.Tensor],
    actual_s_kv: Optional[torch.Tensor],
    lse: torch.Tensor,
    scale: Optional[float],
) -> List[torch.Tensor]:
    """
    Custom Torch operation for backward pass of triangle attention.

    Layout contract (matches the forward op):
      - restored B300 BF16 SM100f training q, k, v, bias: fully contiguous
      - generic and SM120f q, k, v, bias: fully contiguous
      - lse, mask: fully contiguous
      - o, d_o: this op materializes contiguous copies when needed (d_o is the
        upstream gradient so its layout is not guaranteed)
    External callers (e.g. fused custom autograd.Functions that invoke this
    op directly) must uphold the contract for q/k/v/bias/lse/mask.
    """
    _require_rubin_sm100f_build(q.device)
    B = q.shape[0]
    N = q.shape[1]
    H = q.shape[2]
    S_qo = q.shape[3]
    S_kv = k.shape[3]
    hidden_dim = q.shape[-1]

    if k.shape != (B, N, H, S_kv, hidden_dim):
        raise ValueError(
            "triangle_attention_bwd: input k must have shape (B, N, H, S_kv, hidden_dim) but got: "
            f"{k.shape}"
        )
    if v.shape != (B, N, H, S_kv, hidden_dim):
        raise ValueError(
            "triangle_attention_bwd: input v must have shape (B, N, H, S_kv, hidden_dim) but got: "
            f"{v.shape}"
        )
    if bias.shape != (B, 1, H, S_qo, S_kv):
        raise ValueError(
            "triangle_attention_bwd: input bias must have shape (B, 1, H, S_qo, S_kv) but got: "
            f"{bias.shape}"
        )
    if mask is not None and mask.shape != (B, N, 1, 1, S_kv):
        raise ValueError(
            "triangle_attention_bwd: input mask must have shape (B, N, 1, 1, S_kv) but got: "
            f"{mask.shape}"
        )

    if d_o.shape != (B, N, H, S_qo, hidden_dim):
        raise ValueError(
            "triangle_attention_bwd: input d_o must have shape (B, N, H, S_qo, hidden_dim) but got: "
            f"{d_o.shape}"
        )

    if o.shape != (B, N, H, S_qo, hidden_dim):
        raise ValueError(
            "triangle_attention_bwd: input o must have shape (B, N, H, S_qo, hidden_dim) but got: "
            f"{o.shape}"
        )

    if lse.shape != (B, N, H, S_qo):
        raise ValueError(
            "triangle_attention_bwd: input lse must have shape (B, N, H, S_qo, 1) but got: "
            f"{lse.shape}"
        )

    # There are usage cases, e.g., custom autograd.Function that fuses TriAttn
    # with other ops, which requires manual calling of triangle_attention_bwd
    # so we need to re-establish the sm100f run condition here and make sure bias and mask are OK
    backend, device_cc = _select_backward_backend(q, k, mask, actual_s_kv, scale)
    run_sm100f_bwd = backend == FwdBackend.SM100F
    run_sm120f_bwd = backend == FwdBackend.SM120F
    run_generic_bwd = backend == FwdBackend.GENERIC
    if (
        run_sm100f_bwd
        and device_cc == [10, 3]
        and q.dtype == torch.bfloat16
        and any(not tensor.is_contiguous() for tensor in (q, k, v, bias))
    ):
        raise ValueError(
            "direct B300 BF16 triangle_attention_bwd SM100f calls require "
            "contiguous q/k/v/bias because gradient buffers use their kernel strides"
        )
    sm120f_kv_lengths = run_sm120f_bwd and mask is None and actual_s_kv is not None
    generic_kv_lengths = run_generic_bwd and mask is None and actual_s_kv is not None
    if sm120f_kv_lengths:
        # Direct custom-op callers do not pass through _validate_kv_lengths.
        # Normalize their layout here; the device kernel clamps values into the
        # supported [0, S_kv] semantics while preserving zero-length rows.
        actual_s_kv = actual_s_kv.contiguous()
    if generic_kv_lengths:
        # The generic kernel can't consume prefix lengths; express them as the
        # equivalent dense prefix mask. (SM100f/SM120f consume lengths directly.)
        mask = _prefix_mask_from_actual_s_kv(actual_s_kv, S_kv).contiguous()
    bias = _convert_bias(
        bias,
        q,
        run_sm100f_bwd or run_sm120f_bwd,
        "SM120f" if run_sm120f_bwd else "SM100f",
    )
    if mask is not None:
        mask = mask.to(dtype=torch.bool).detach().contiguous()

    if run_sm100f_bwd or run_sm120f_bwd:
        # SM100f's backward packs K and V into one TMA descriptor,
        # so they must agree there. SM120f carries an independent
        # pack per tensor and needs no copy.
        if run_sm100f_bwd and k.stride() != v.stride():
            k = k.contiguous()
            v = v.contiguous()
        # compute_dot_do_o derives one offset from do_strides and applies it to
        # both pointers, so o and d_o must share strides. d_o is the upstream
        # gradient: its layout comes from whatever consumed o, not from o, so
        # the wrapper cannot assume they agree. require_dense is conservative --
        # the kernel only needs vectorizable strides for this pair.
        if (
            not _layout_ok(o, True)
            or not _layout_ok(d_o, True)
            or o.stride() != d_o.stride()
        ):
            o = o.contiguous()
            d_o = d_o.contiguous()
    else:
        d_o = d_o.contiguous()
        o = o.contiguous()

    if run_sm100f_bwd or run_sm120f_bwd:
        # Gradients ride their input's stride pack and zeros_like/empty_like only
        # reproduce dense strides, so a slice reaching this op directly (fused
        # autograd Functions call it) is normalised to what the fake advertises.
        q, k, v = (t if _layout_ok(t, True) else t.contiguous() for t in (q, k, v))
        # Base pointers must be 16-byte aligned as well, the bias included (see
        # the forward op).
        q, k, v, o, d_o, bias = (
            t.clone() if t.data_ptr() % 16 else t for t in (q, k, v, o, d_o, bias)
        )

    d_q = torch.zeros_like(q)
    d_k = torch.empty_like(k)
    d_v = torch.empty_like(v)
    d_tb = torch.zeros_like(bias, dtype=q.dtype if run_sm100f_bwd else torch.float32)
    d_o_dot = q.new_empty(q.shape[:-1], dtype=torch.float32)
    if q.dtype == torch.float32:
        dq_fp32_buf = d_q
    elif run_sm100f_bwd:
        dq_fp32_buf = torch.zeros_like(q, dtype=torch.float32)
    elif run_sm120f_bwd:
        dq_fp32_buf = None
    else:
        dq_fp32_buf = q.new_zeros(q.shape, dtype=torch.float32)
    stream = torch.cuda.current_stream().cuda_stream
    use_tf32 = _should_use_tf32(q)

    d_tb_fp32_buf = None
    if run_sm100f_bwd:
        # sm100f kernel requires an additional fp32 buffer for triangle_bias,
        # which has to be zero initialized and with a shape along the (S_qo, S_kv)
        # multiple of 64 and 128
        shape_d_tb_fp32_buf = list(d_tb.shape)
        shape_d_tb_fp32_buf[-2] = math.ceil(shape_d_tb_fp32_buf[-2] / 64) * 64
        shape_d_tb_fp32_buf[-1] = math.ceil(shape_d_tb_fp32_buf[-1] / 128) * 128
        d_tb_fp32_buf = torch.zeros(
            shape_d_tb_fp32_buf, dtype=torch.float32, device=d_tb.device
        )

    ops.triangle_attention_bwd(
        d_q,
        d_k,
        d_v,
        d_tb,
        d_o_dot,
        dq_fp32_buf,
        d_tb_fp32_buf,
        d_o.detach(),
        o.detach(),
        lse.detach(),
        q.detach(),
        k.detach(),
        v.detach(),
        mask,
        actual_s_kv,
        bias.detach(),
        scale,
        use_tf32,
        device_cc,
        stream,
    )

    return d_q, d_k, d_v, d_tb


@torch.library.register_fake(
    "cuequivariance::triangle_attention_bwd",
)
def _(
    d_o: torch.Tensor,
    o: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    mask: Optional[torch.Tensor],
    actual_s_kv: Optional[torch.Tensor],
    lse: torch.Tensor,
    scale: Optional[float],
) -> List[torch.Tensor]:
    """
    Fake Torch operation for backward pass of triangle attention
    """
    # On sm100f, if q/k/v are TMA-compatible (possibly non-contiguous), the real kernel
    # preserves their strides in the gradient outputs (via zeros_like without contiguous).
    # On non-sm100f, q/k/v are made contiguous, so gradients are contiguous too.
    # The fake kernel must match this behavior to avoid inductor stride assertion failures.
    # d_tb dtype must match the actual implementation: q.dtype for SM100f; the
    # generic and SM120f paths both expose their FP32 accumulation buffer.
    run_sm100f, _ = _can_run_sm100f_bwd(q, k, mask, actual_s_kv, scale=scale)
    run_sm120f, _ = _can_run_sm120f_bwd(q, k, mask, actual_s_kv)
    d_tb_dtype = q.dtype if run_sm100f else torch.float32
    # Mirror the real op: SM100f copies a disagreeing k/v pair before the kernel.
    if run_sm100f and k.stride() != v.stride():
        k, v = k.contiguous(), v.contiguous()

    def _grad_like(x):
        # empty_like reproduces x's strides only when x is dense, and the kernels
        # give an input and its gradient one stride set, so anything looser must
        # fall back to contiguous.
        if (run_sm100f or run_sm120f) and _layout_ok(x, True):
            return torch.empty_like(x)  # preserve strides (may be non-contiguous)
        return torch.empty_like(x, memory_format=torch.contiguous_format)

    return (
        _grad_like(q),
        _grad_like(k),
        _grad_like(v),
        torch.empty(bias.shape, dtype=d_tb_dtype, device=bias.device).contiguous(),
    )


@torch.jit.script
def ensure_dims(ten: torch.Tensor, n: int) -> torch.Tensor:
    while len(ten.shape) < n:
        ten = ten.unsqueeze(0)
    return ten


@torch.library.custom_op(
    "cuequivariance::triangle_attention",
    mutates_args=(),
    device_types="cuda",
)
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    actual_s_kv: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    use_native_row_zeroing: bool = True,
    fast: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Custom Torch operation for forward pass of triangle attention.

    Layout contract: restored B300 BF16 SM100f training q/k/v/bias must be
    contiguous. Other SM100f q/k/v may be TMA-compatible (see
    _vectorizable_layout_ok), while bias remains contiguous. Generic and SM120f
    q/k/v/bias must be contiguous. The user-facing triangle_attention() wrapper
    enforces this. Direct callers must satisfy the layout contract and detach
    requires-grad tensors before inference under torch.no_grad().

    Masking contract: user code should pass either ``mask`` or ``actual_s_kv``.
    The internal generated-prefix wrapper form may pass both its prefix mask and
    the original lengths so the opaque op can reselect SM100f. In that two-input
    form, the caller—not this opaque op—owns zero-length output and auxiliary
    postprocessing. The public compiled path likewise passes
    ``use_native_row_zeroing=False`` so its functional postprocessing remains
    visible to Inductor; eager inference leaves the native epilogue enabled.

    FIXME: softmax_lse and softmax_max dtype consistency with q/k/v
    """
    _require_rubin_sm100f_build(q.device)
    stream: torch.cuda.streams.Stream = torch.cuda.current_stream()
    stream_id: int = stream.cuda_stream

    training = (
        q.requires_grad or k.requires_grad or v.requires_grad or bias.requires_grad
    )
    backend, device_cc = _select_forward_backend(
        q, k, mask, actual_s_kv, scale, training
    )
    run_sm107a = backend == FwdBackend.SM107A
    run_sm100f = backend == FwdBackend.SM100F
    run_sm120f = backend == FwdBackend.SM120F
    run_generic = backend == FwdBackend.GENERIC
    if (
        run_sm100f
        and training
        and device_cc == [10, 3]
        and q.dtype == torch.bfloat16
        and q.shape[-1] <= 128
        and any(not tensor.is_contiguous() for tensor in (q, k, v, bias))
    ):
        raise ValueError(
            "direct B300 BF16 triangle_attention custom-op SM100f training calls "
            "require contiguous q/k/v/bias because gradient buffers use their "
            "kernel strides; use the public triangle_attention() wrapper to "
            "normalize layouts"
        )

    # Captured before any normalisation below so the native row-zero epilogue sees the
    # caller's original lengths: _actual_s_kv_for_sm100f clamps min=1, which erases the
    # zeros the epilogue needs to find. The epilogue is gated on `not training` (defined
    # above) so inference uses the on-device path while training keeps the
    # autograd-visible Python one.
    raw_actual_s_kv = actual_s_kv
    mask, actual_s_kv = _prepare_forward_mask_and_lengths(
        mask,
        actual_s_kv,
        k.shape[3],
        run_sm100f,
        run_sm120f,
        run_generic,
        run_sm107a,
    )
    bias = _convert_bias(
        bias,
        q,
        run_sm100f or run_sm120f or run_sm107a,
        "SM120f" if run_sm120f else "sm107a" if run_sm107a else "SM100f",
    )

    # The vector-load contract also needs a 16-byte-aligned base pointer, which
    # strides cannot express: an offset view such as x[..., 1:33] passes the
    # layout test and faults in the kernel. clone() keeps a dense tensor's
    # strides and compacts a slice exactly as empty_like does, so the output
    # allocated below still matches what the fake kernel advertises. The bias
    # is contiguous but may keep a storage offset; the SM100f, SM120f and sm107a
    # kernels all stage it with 16-byte copies, so it gets the same repair.
    if run_sm100f or run_sm120f or run_sm107a:
        q, k, v, bias = (t.clone() if t.data_ptr() % 16 else t for t in (q, k, v, bias))
    # SM120f reads Boolean masks as 16-bit key pairs.
    if run_sm120f and mask is not None and mask.data_ptr() % 2:
        mask = mask.clone()
    # The sm107a kernels read Boolean mask rows with 8-byte loads: the same base contract.
    if run_sm107a and mask is not None and mask.data_ptr() % 8:
        mask = mask.clone()

    # O rides Q's stride set. The kernel does not require it -- it takes its own
    # o_strides -- but the CUDA-free surface JAX uses folds q and o into a single
    # pack, so matching here gives both frontends one output contract. dO does
    # not follow O, so the backward still normalises the o/dO pair.
    o = torch.empty_like(q)
    softmax_lse = q.new_empty(q.shape[:-1], dtype=torch.float32)
    softmax_max = q.new_empty(q.shape[:-1], dtype=torch.float32)

    # Call kernel
    ops.triangle_attention(
        o,
        softmax_lse,
        softmax_max,
        q.detach(),
        k.detach(),
        v.detach(),
        mask,
        actual_s_kv,
        bias.detach(),
        scale,
        _should_use_tf32(q),
        device_cc,
        stream_id,
        fast,
    )
    if (
        use_native_row_zeroing
        and (run_sm100f or run_sm107a)
        and raw_actual_s_kv is not None
        and mask is None
        and not training
    ):
        ops.zero_invalid_triangle_attention_rows(
            o, softmax_lse, softmax_max, raw_actual_s_kv, stream_id
        )
    return o, softmax_lse, softmax_max


@torch.library.register_fake(
    "cuequivariance::triangle_attention",
)
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    actual_s_kv: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    use_native_row_zeroing: bool = True,
    fast: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fake Torch operation for forward pass of triangle attention.

    IMPORTANT: the fake kernel must advertise the strides the real one produces,
    or TorchInductor emits wrong stride metadata. O rides Q's stride set, so
    empty_like is what matches; lse/max stay contiguous.
    """
    return (
        torch.empty_like(q),
        q.new_empty(q.shape[:-1], dtype=torch.float).contiguous(),
        q.new_empty(q.shape[:-1], dtype=torch.float).contiguous(),
    )


def _backward(ctx, d_output, *args):
    """
    Autograd fixture for backward pass of triangle attention
    """
    q, k, v, bias, o, lse = ctx.saved_tensors
    d_q, d_k, d_v, dbias = torch.ops.cuequivariance.triangle_attention_bwd(
        d_output,
        o,
        q,
        k,
        v,
        bias,
        ctx.mask,
        ctx.actual_s_kv,
        lse,
        ctx.scale,
    )
    return d_q, d_k, d_v, dbias, None, None, None, None, None


def _setup_context(ctx, inputs, output):
    """
    Autograd fixture for backward pass of triangle attention
    """
    q, k, v, bias, mask, actual_s_kv, scale, _use_native_row_zeroing, fast = inputs
    _validate_fast_inference(fast, q, k, v, bias)
    o, lse, _ = output
    ctx.save_for_backward(q, k, v, bias, o, lse)
    ctx.mask = mask.detach().clone() if mask is not None else None
    ctx.actual_s_kv = (
        actual_s_kv.detach().contiguous().clone() if actual_s_kv is not None else None
    )
    ctx.scale = scale


torch.library.register_autograd(
    "cuequivariance::triangle_attention",
    _backward,
    setup_context=_setup_context,
)


@torch.library.custom_op(
    "cuequivariance::triangle_attention_mask",
    mutates_args=(),
    device_types="cuda",
)
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    mask: torch.Tensor,
    scale: float,
    fast: bool = False,
) -> torch.Tensor:
    _require_rubin_sm100f_build(q.device)
    # The `mask` slot is dtype-overloaded so the ONNX/TRT surface needs no extra
    # optional tensor input (TRT does not support optional tensors): an int32
    # tensor encodes per-row kv_lengths; a bool tensor carries a dense mask.
    if mask.dtype == torch.int32:
        o, _, _ = torch.ops.cuequivariance.triangle_attention(
            q, k, v, bias, None, mask, scale=scale, fast=fast
        )
    else:
        o, _, _ = torch.ops.cuequivariance.triangle_attention(
            q, k, v, bias, mask, scale=scale, fast=fast
        )
    return o


@torch.library.register_fake(
    "cuequivariance::triangle_attention_mask",
)
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    mask: torch.Tensor,
    scale: float,
    fast: bool = False,
) -> torch.Tensor:
    """
    Fake kernel for triangle_attention_mask.

    IMPORTANT: the fake kernel must advertise the strides the real one produces.
    It forwards to triangle_attention, whose O rides Q's stride set.
    """
    return torch.empty_like(q)


@torch.library.custom_op(
    "cuequivariance::triangle_attention_nomask",
    mutates_args=(),
    device_types="cuda",
)
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    scale: float,
    fast: bool = False,
) -> torch.Tensor:
    _require_rubin_sm100f_build(q.device)
    o, _, _ = torch.ops.cuequivariance.triangle_attention(
        q, k, v, bias, scale=scale, fast=fast
    )
    return o


@torch.library.register_fake(
    "cuequivariance::triangle_attention_nomask",
)
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    scale: float,
    fast: bool = False,
) -> torch.Tensor:
    """
    Fake kernel for triangle_attention_nomask.

    IMPORTANT: the fake kernel must advertise the strides the real one produces.
    It forwards to triangle_attention, whose O rides Q's stride set.
    """
    return torch.empty_like(q)


@nvtx_range("cuequivariance::triangle_attention")
@_maybe_compile
def triangle_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    return_aux: bool = False,
    kv_lengths: Optional[torch.Tensor] = None,
    fast: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Triangle (pair-biased) attention.

    Args:
        q: Query tensor ``[B, N, H, S_qo, D]``.
        k: Key tensor ``[B, N, H, S_kv, D]``.
        v: Value tensor ``[B, N, H, S_kv, D]``.
        bias: Triangle bias ``[B, 1, H, S_qo, S_kv]``. The sm107a, SM100f and
            SM120f kernels consume it rounded to ``q.dtype``; other kernels consume
            FP32.
        mask: Optional dense boolean mask ``[B, N, 1, 1, S_kv]`` (``True`` =
            valid). Any pattern is supported: the sm107a, SM120f and generic
            SM80 kernels consume the materialized mask directly. Fully masked
            rows on sm107a return zero output and LSE/MAX of -1e9.
            Mutually exclusive with ``kv_lengths``.
        scale: Softmax scale for the q·k product; defaults to ``1/sqrt(D)`` when
            ``None``.
        return_aux: If ``True``, also return the softmax log-sum-exp and max.
            On sm107a, a fully masked Boolean row has zero output and
            ``lse == max == -1e9``. Both precision modes return natural-log LSE.
        kv_lengths: Optional per-row effective key length ``[B, N, 1, 1, 1]``,
            ``int32``. Row ``i`` attends the contiguous prefix
            ``[0, kv_lengths[i])``. On Blackwell this selects a length fast path,
            including native device-length handling for FP16/BF16
            on SM120f; on other GPUs the lengths are expressed as
            an equivalent dense prefix mask and run on the generic CUDA kernel.
            Routing is host-static and introduces no ``torch.compile`` graph
            break; use it for right-padded / sequence masks. Mutually exclusive
            with ``mask`` (passing both raises ``ValueError``). Each length must
            satisfy ``0 <= kv_lengths[b, n] <= S_kv``; values above ``S_kv`` are
            clamped to ``S_kv`` (the row attends the full key sequence). Set the
            ``CUEQ_TRIATTN_VALIDATE_KV_LENGTHS=1`` environment variable to raise
            ``ValueError`` on an out-of-range length instead (debug; eager-only,
            adds a host sync). Length-only zero rows retain zero output/LSE/MAX;
            a dense Boolean empty row on sm107a instead uses the -1e9 auxiliary
            sentinel described above.
        fast: Softmax arithmetic of the sm107a forward route (compute capability
            10.7, BF16, ``D`` in {16, 32, 64, 128} at the default scale).
            ``False`` (default) uses FP32 exponentials and sums of unrounded
            FP32 probabilities; ``True`` uses packed BF16 exponentials and
            tensor-core sums of BF16 probabilities. Both accumulate in FP32 and
            feed BF16 probabilities to the value product; neither is bitwise
            exact. Other routes ignore its arithmetic choice. Must be a static
            Python bool. ``True`` is inference-only: no q/k/v/bias input may
            require gradients, including inside ``torch.no_grad()``. Use
            ``False`` for training or detach the inputs for Fast inference.
            Forward validation against FP64 uses output ``atol=rtol=0.03``
            for Fast and ``0.01`` for Accurate, on the actual kernel inputs
            (including bias rounded to BF16). The Fast LSE diagnostic compares
            ``lse / ln(2)`` with ``atol=rtol=0.01``; returned LSE remains natural
            log. This diagnostic does not define a Fast backward operation.

    Returns:
        The attention output ``[B, N, H, S_qo, D]``; or, when ``return_aux`` is
        ``True``, a tuple ``(output, lse, max)``.

        .. note::
           The output carries ``q``'s stride set, so it is contiguous only when
           ``q`` is. Callers that require a contiguous buffer -- ``.view()``,
           ``.data_ptr()``, or handing the result to a kernel with its own
           contiguity assumption -- must call ``.contiguous()`` themselves.
           ``lse`` and ``max`` are always contiguous. Inputs outside the
           vector-load layout contract are copied here; the JAX frontend
           rejects them instead, so JAX callers must pre-conform.
    """
    # To achieve runtime q.shape check along specific axes for sm100f kernel,
    # we need to make sure q.ndim is 5
    # FIXME: understand the usage requirement from ensure_dims and replace
    # ensure_dims with more specific assertion than silently prepending singleton
    # dimensions.

    if not isinstance(fast, bool):
        raise ValueError("triangle_attention: fast must be a static bool")
    _validate_fast_inference(fast, q, k, v, bias)

    if mask is not None and kv_lengths is not None:
        raise ValueError(
            "triangle_attention: pass either `mask` or `kv_lengths`, not both. "
            "`kv_lengths` selects a prefix-length path; a dense `mask` uses "
            "the Boolean-mask path."
        )

    q = ensure_dims(q, 5)
    k = ensure_dims(k, 5)
    v = ensure_dims(v, 5)
    bias = ensure_dims(bias, 5)
    _require_rubin_sm100f_build(q.device)

    # Handle mask if provided
    if mask is not None:
        # mask is never differentiable
        mask = ensure_dims(mask.to(dtype=torch.bool), 5).detach().contiguous()

    B = q.shape[0]
    N = q.shape[1]
    H = q.shape[2]
    S_qo = q.shape[3]
    S_kv = k.shape[3]
    hidden_dim = q.shape[-1]

    if hidden_dim == 0:
        raise ValueError("triangle_attention: hidden_dim must be positive")
    empty_attention = B == 0 or N == 0 or H == 0 or S_qo == 0 or S_kv == 0

    if k.shape != (B, N, H, S_kv, hidden_dim):
        raise ValueError(
            "triangle_attention: input k must have shape (B, N, H, S_kv, hidden_dim) but got: "
            f"{k.shape}"
        )
    if v.shape != (B, N, H, S_kv, hidden_dim):
        raise ValueError(
            "triangle_attention: input v must have shape (B, N, H, S_kv, hidden_dim) but got: "
            f"{v.shape}"
        )
    if bias.shape != (B, 1, H, S_qo, S_kv):
        raise ValueError(
            "triangle_attention: input bias must have shape (B, 1, H, S_qo, S_kv) but got: "
            f"{bias.shape}"
        )
    if mask is not None and mask.shape != (B, N, 1, 1, S_kv):
        raise ValueError(
            "triangle_attention: input mask must have shape (B, N, 1, 1, S_kv) but got: "
            f"{mask.shape}"
        )
    actual_s_kv = _validate_kv_lengths(kv_lengths, B, N, S_kv, q.device)

    """
    torch.get_autocast_dtype breaks jit.script() here
    and we don't want this conversion inside the custom op
    (because then we have no way of saving casted q,k,v for backward except returning them)
    Since scripting under autocast is not super reliable anyway, we just do autocast here.
    Chances that q, k and v are not cast by this time are slim, too - so the worst that can
    happen is we lose some efficiency in that exotic case of autocast + jit.script().
    """
    # Handle autocast first to get the actual dtype we'll be working with
    if not torch._jit_internal.is_scripting():
        if torch.is_autocast_enabled():
            autocast_dtype = torch.get_autocast_dtype("cuda")
            q = maybe_to(q, autocast_dtype)
            k = maybe_to(k, autocast_dtype)
            v = maybe_to(v, autocast_dtype)

    # Now check the actual dtype we're working with
    dtype = q.dtype
    FORCE_FALLBACK = 1000000

    actual_threshold = (
        100 if torch._jit_internal.is_scripting() else CUEQ_TRIATTN_FALLBACK_THRESHOLD
    )

    requires_grad_inputs = (
        q.requires_grad or k.requires_grad or v.requires_grad or bias.requires_grad
    )
    training = torch.is_grad_enabled() and requires_grad_inputs
    if requires_grad_inputs and not training:
        # The opaque custom op cannot otherwise distinguish inference under
        # torch.no_grad() from training solely by inspecting requires_grad.
        # Detaching the work tensors keeps its route aligned with this wrapper.
        q = q.detach()
        k = k.detach()
        v = v.detach()
        bias = bias.detach()

    # Decide forward eligibility once for all dtypes. Backward independently
    # applies the SM100f D <= 128 profile.
    if torch._jit_internal.is_scripting():
        backend = FwdBackend.GENERIC
        device_cc = [0, 0]
    else:
        backend, device_cc = _select_forward_backend(
            q, k, mask, actual_s_kv, scale, training
        )
    can_sm107a = backend == FwdBackend.SM107A
    can_sm100f = backend == FwdBackend.SM100F
    can_sm120f = backend == FwdBackend.SM120F
    can_generic = backend == FwdBackend.GENERIC
    sm120f_kv_lengths = can_sm120f and mask is None and actual_s_kv is not None
    generic_kv_lengths = can_generic and mask is None and actual_s_kv is not None

    # Loud, first-line-of-defense warning when a dense mask on an SM100f-capable
    # GPU keeps this call off the fast path. Placed here — before the fallback
    # threshold split below — so it covers the generic-CUDA-kernel path (D<=128,
    # long S) too, not only the Torch reference branch.
    if not torch.jit.is_scripting() and not torch.compiler.is_compiling():
        _maybe_warn_dense_mask_offpath(
            mask,
            actual_s_kv,
            device_cc,
            dtype,
            hidden_dim,
            S_kv,
            can_sm100f or can_sm107a,
            training,
        )

    if dtype == torch.float16 or dtype == torch.bfloat16:
        # Check if we can use the kernel backend based on hidden_dim restrictions
        # Otherwise use fallback
        max_d = 256 if (can_sm100f and not training) else 128

        if (hidden_dim > max_d) or hidden_dim % 8 != 0:
            actual_threshold = FORCE_FALLBACK
            if return_aux:
                raise ValueError(
                    f"return_aux requires hidden_dim % 8 == 0 and hidden_dim <= {max_d} for {dtype}, "
                    f"got hidden_dim={hidden_dim}"
                )

        # Make threshold higher for small hidden dimensions
        elif hidden_dim < 32:
            actual_threshold = max(actual_threshold, 200)

    elif dtype == torch.float32:
        # Check kernel restrictions
        if hidden_dim > 32 or hidden_dim % 4 != 0:
            actual_threshold = FORCE_FALLBACK
            if return_aux:
                raise ValueError(
                    f"return_aux requires hidden_dim % 4 == 0 and <= 32 for {dtype}, "
                    f"got hidden_dim={hidden_dim}"
                )
        # Make threshold higher for small hidden dimensions
        elif hidden_dim < 32:
            actual_threshold = max(actual_threshold, 200)

    # The generic CUDA fallback can't consume prefix lengths; express them as
    # the equivalent dense prefix mask so the normal dispatch uses the fast
    # generic CUDA kernel instead of the slow Torch reference. (SM100f/SM120f
    # consume lengths directly.) actual_s_kv is kept so fully-masked output
    # rows are still zeroed and the fallback warning still reports the real
    # reason; the base op ignores the lengths on the generic route.
    if generic_kv_lengths:
        mask = _prefix_mask_from_actual_s_kv(actual_s_kv, S_kv).contiguous()

    if return_aux and actual_threshold != FORCE_FALLBACK:
        actual_threshold = 0
    else:
        if not torch.jit.is_scripting():
            if is_in_export_mode() and actual_threshold != FORCE_FALLBACK:
                # Force no fallback, TRT plugin has internal fallback
                actual_threshold = 0

    # Falling back to Torch if threshold is not met
    if empty_attention or q.size(3) <= actual_threshold:
        # Make the (slow) fallback loud + actionable: explain why the kernel was
        # not used and how to reach it. Returns None for kernel-eligible inputs
        # (so a benign short-sequence fallback stays quiet). The diagnosis mirrors
        # the SM100f/SM120f gates only; sm107a consumes dense masks natively.
        if (
            not empty_attention
            and not can_sm107a
            and not torch.jit.is_scripting()
            and not torch.compiler.is_compiling()
        ):
            _fallback_diag = _diagnose_triangle_attention_fallback(
                dtype,
                device_cc,
                hidden_dim,
                S_kv,
                mask is not None,
                actual_s_kv is not None,
                BackendSupport(sm100f=_HAS_SM100F_SUPPORT, sm107f=_HAS_SM107F),
                training,
            )
            if _fallback_diag is not None:
                _warn_triangle_attention_fallback(_fallback_diag[0], _fallback_diag[1])
        fallback_mask = (
            _prefix_mask_from_actual_s_kv(actual_s_kv, S_kv)
            if actual_s_kv is not None
            else mask
        )
        return _triangle_attention_torch(
            q,
            k,
            v,
            bias,
            fallback_mask,
            scale,
            return_aux=return_aux,
            actual_s_kv=actual_s_kv,
        )

    # Enforce the custom_op input layout contract here so the op bodies
    # (and their bwd counterparts) can assume q/k/v/bias are TMA-compatible
    # (sm100f) or fully contiguous without re-checking. No .detach() — grad
    # must still flow back through the copy.
    sm103_bf16_fast_backward = (
        can_sm100f
        and training
        and device_cc == [10, 3]
        and dtype == torch.bfloat16
        and hidden_dim <= 128
    )
    if can_sm100f or can_sm120f or can_sm107a:
        # Inference may consume padded vectorizable views. Training hands
        # q/k/v's strides to their gradients, so it admits only dense
        # permutations; the restored B300 BF16 backward route narrows further
        # to contiguous.
        if sm103_bf16_fast_backward and not q.is_contiguous():
            q = q.contiguous()
        elif not sm103_bf16_fast_backward and not _layout_ok(q, training):
            q = q.contiguous()
        if sm103_bf16_fast_backward and not k.is_contiguous():
            k = k.contiguous()
        elif not sm103_bf16_fast_backward and not _layout_ok(k, training):
            k = k.contiguous()
        if sm103_bf16_fast_backward and not v.is_contiguous():
            v = v.contiguous()
        elif not sm103_bf16_fast_backward and not _layout_ok(v, training):
            v = v.contiguous()
    else:
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
    # Training saves the opaque-op input for backward, so normalize its layout
    # before the custom-op boundary. Ordinary inference lets _convert_bias cast
    # first and then normalize, avoiding a redundant FP32 LayoutLeft copy.
    # Preserve the established export graph/layout contract.
    if training or is_in_export_mode():
        bias = bias.contiguous()

    if scale is None:
        scale = 1.0 / (q.shape[-1] ** 0.5)

    if torch.jit.is_scripting():
        use_real_op = True
        compiling = False
    else:
        use_real_op = not is_in_export_mode()
        compiling = torch.compiler.is_compiling()

    # Eager inference uses the row-conditional CUDA epilogue. While compiling,
    # keep the functional multiply/where visible outside the opaque op so
    # Inductor can lower it instead of paying for an unfusible extra launch.
    native_row_zeroing = (
        use_real_op
        and (can_sm100f or can_sm107a)
        and mask is None
        and not training
        and not compiling
    )
    needs_post_row_zeroing = (
        actual_s_kv is not None and not sm120f_kv_lengths and not native_row_zeroing
    )
    if use_real_op:
        output, sm_lse, sm_max = torch.ops.cuequivariance.triangle_attention(
            q,
            k,
            v,
            bias,
            mask,
            actual_s_kv,
            scale=scale,
            use_native_row_zeroing=native_row_zeroing,
            fast=fast,
        )
        if needs_post_row_zeroing:
            output = _zero_invalid_rows(output, actual_s_kv, B, N)
            if return_aux:
                valid_aux = (actual_s_kv > 0).view(B, N, 1, 1)
                sm_lse = torch.where(valid_aux, sm_lse, torch.zeros_like(sm_lse))
                sm_max = torch.where(valid_aux, sm_max, torch.zeros_like(sm_max))
        if return_aux:
            return output, sm_lse, sm_max
        return output
    else:
        if mask is None and actual_s_kv is None:
            output = torch.ops.cuequivariance.triangle_attention_nomask(
                q, k, v, bias, scale=scale, fast=fast
            )
        else:
            # The mask op carries either the bool dense mask or the int32
            # kv_lengths (dtype-routed inside the op + TRT plugin), so the
            # ONNX/TRT surface needs no separate kv_lengths op and no optional
            # actual_s_kv tensor input.
            mask_or_lengths = mask if mask is not None else actual_s_kv
            output = torch.ops.cuequivariance.triangle_attention_mask(
                q, k, v, bias, mask_or_lengths, scale=scale, fast=fast
            )
        if needs_post_row_zeroing:
            output = _zero_invalid_rows(output, actual_s_kv, B, N)
        return output
