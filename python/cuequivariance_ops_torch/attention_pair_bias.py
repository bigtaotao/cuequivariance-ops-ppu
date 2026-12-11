# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Public attention-with-pair-bias operations and route selection.

The directly callable pair-representation projection is owned by
``pair_repr_to_attention_bias``. Native full-operation preparation and fallback
helpers live in ``attention_pair_bias_torch``. This module also exposes the
inference-only projection of an already-normalized pair representation with an
arbitrary pairwise mask. Whole-operation flash execution and its measured
profitability policy remain private implementation details.
"""

import warnings
from typing import Optional

import torch

try:
    from torch.fx._symbolic_trace import is_fx_symbolic_tracing
except ImportError:  # Older PyTorch 2.11-based NVIDIA builds
    from torch.fx._symbolic_trace import (
        is_fx_tracing_symbolic_tracing as is_fx_symbolic_tracing,
    )

from cuequivariance_ops_torch import apb_kf_sm100_torch as _kf_sm100
from cuequivariance_ops_torch._apb_flash_runtime import (
    _flash_runtime_available,
    _flash_wholeop_preprojection_rejection_reason,
    _flash_wholeop_projected_rejection_reason,
    _flash_wholeop_shape_rejection_reason,
    _run_flash_forward,
)
from cuequivariance_ops_torch._apb_route_policy import (
    _apb_inference_storage_contract,
    _compiled_wholeop_profitable,
    _flash_inference_materialization_profitable,
    _pair_full_apb_inference_profitable,
    _pair_full_apb_preprojection_profitable,
    _pair_full_apb_training_profitable,
    _pair_update_finalize_admits,
    _pair_update_finalize_contract,
    _sm90_apb_training_admits,
    _sm100_apb_block_kf_admits,
    _wholeop_preprojection_profitable,
)
from cuequivariance_ops_torch.attention_pair_bias_torch import (
    _attention_pair_bias_torch,  # noqa: F401  (re-exported for callers/tests)
    _explicit_attention_with_bias,
    _prepare_attention_inputs,
)
from cuequivariance_ops_torch.pair_repr_to_attention_bias import (
    CUEQ_ATTENTION_PAIR_BIAS_FALLBACK_THRESHOLD,
    _pair_projection_has_static_empty_plane,
    _pair_projection_requires_native_semantics,
    pair_repr_to_attention_bias,
)
from cuequivariance_ops_torch.utils import (
    get_cuda_device_capability,
    is_in_export_mode,
    maybe_to,
    nvtx_range_pop,
    nvtx_range_push,
)

_WARNED_APB_FALLBACK_REASONS: set[str] = set()


def _apb_is_exporting() -> bool:
    """Distinguish export from ordinary Dynamo graphs across PyTorch versions."""
    return is_in_export_mode() or bool(
        getattr(torch.compiler, "_is_exporting_flag", False)
    )


@torch.jit.ignore
def _warn_apb_native_fallback(reason: Optional[str]) -> None:
    """Warn once per support rejection when APB reaches the native route."""
    if reason is None or reason in _WARNED_APB_FALLBACK_REASONS:
        return
    _WARNED_APB_FALLBACK_REASONS.add(reason)
    warnings.warn(
        "cuequivariance attention_pair_bias is using the native PyTorch path "
        f"because {reason}. Use the documented architecture-specific flash or "
        "pair+SDPA envelope to select an optimized route.",
        stacklevel=3,
    )


def _activation_dtypes_are_heterogeneous(
    single_repr: torch.Tensor, pair_repr: torch.Tensor
) -> bool:
    """Report a no-autocast single/pair activation dtype split."""
    # Autocast validates and equalizes both activation dtypes before routing.
    return (
        not torch.is_autocast_enabled("cuda") and single_repr.dtype != pair_repr.dtype
    )


def _validate_attention_pair_bias_domain(
    single_repr: torch.Tensor,
    pair_repr: torch.Tensor,
    w_proj_z: Optional[torch.Tensor],
    is_cached_z_proj: bool,
    *,
    compiling: bool,
) -> None:
    """Reject undefined full-operation domains before native or optimized work."""
    # Attention scores use ``single_repr``'s dtype, so reject any differing pair
    # activation before native and optimized routes can diverge. Dtypes are
    # static under Dynamo, so this specializes rather than guards.
    if _activation_dtypes_are_heterogeneous(single_repr, pair_repr):
        raise RuntimeError(
            "attention_pair_bias requires single_repr and pair_repr to share one "
            f"activation dtype, but got single_repr {single_repr.dtype} with "
            f"pair_repr {pair_repr.dtype}. Cast one input so both match, or run "
            "under CUDA autocast, which lowers them together."
        )

    batch = pair_repr.shape[0]
    if compiling:
        torch._check(batch >= 1)
        if not is_cached_z_proj:
            torch._check(
                w_proj_z is not None,
                lambda: "w_proj_z is required when is_cached_z_proj is False",
            )
            torch._check(pair_repr.shape[-1] >= 1)
        return

    if batch < 1:
        raise ValueError("pair_repr batch dimension must be >= 1")
    if not is_cached_z_proj and w_proj_z is None:
        raise ValueError("w_proj_z is required when is_cached_z_proj is False")
    if not is_cached_z_proj and pair_repr.shape[-1] < 1:
        raise ValueError("raw pair_repr feature dimension must be >= 1")


def _compiled_bf16_dtype_contract(
    single_repr: torch.Tensor,
    pair_repr: torch.Tensor,
    parameters: tuple[Optional[torch.Tensor], ...],
    *,
    training: bool,
) -> bool:
    """Admit only mode-specific compiled BF16 storage contracts with evidence.

    Under BF16 autocast: BF16 activation storage with FP32 parameters. Without
    autocast: training only, BF16 activations with BF16 parameters. This is the
    LayerNorm whole-op's contract and it is deliberately NOT the inference
    storage contract of the pair-update legs (``_apb_inference_storage_contract``):
    the wider spellings were MEASURED and refused (GAUSS3 2026-09-08, compiled
    whole-op vs the compiled formula on the same spelling, D_z=128/H=8/DH=32 at
    B4/N384 and B1/N512 (+B8/N256 on B200) and D_z=256/H=16/DH=32 at B4/N384,
    H200 1500 MHz jobs 4176056/4176341, B200 1830 MHz jobs 4176187/4176347):
    FP32 storage under autocast 0.84-0.92x (H200) / 0.63-0.69x (B200), BF16
    parameters under autocast 0.79-0.82x / 0.57-0.61x, BF16 storage without
    autocast 0.79-0.83x / 0.57-0.60x -- every one slower than the formula, whose
    BF16-parameter spellings are themselves 20-25 % faster than the
    FP32-parameter formula. (The shipped spelling measured 0.85-0.95x /
    0.64-0.71x at those cells; its policy boundary is recorded in the !731
    description, not changed here.)
    """
    if torch.is_autocast_enabled("cuda"):
        if torch.get_autocast_dtype("cuda") != torch.bfloat16:
            return False
        if (single_repr.dtype, pair_repr.dtype) != (
            torch.bfloat16,
            torch.bfloat16,
        ):
            return False
        parameter_dtype = torch.float32
    else:
        if not training or (
            single_repr.dtype,
            pair_repr.dtype,
        ) != (torch.bfloat16, torch.bfloat16):
            return False
        parameter_dtype = torch.bfloat16
    return all(
        parameter is None
        or (parameter.is_floating_point() and parameter.dtype == parameter_dtype)
        for parameter in parameters
    )


def pair_update_finalize_masked_attention_bias(
    pair_repr: torch.Tensor,
    transition: torch.Tensor,
    mask: torch.Tensor,
    w_ln_z: torch.Tensor,
    w_proj_z: torch.Tensor,
    b_proj_z: Optional[torch.Tensor] = None,
    eps: float = 1.0e-5,
    inf: float = 1.0e6,
    *,
    norm_kind: str = "rms_norm",
    b_ln_z: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Finalize a pair residual and optionally prepare one next-layer APB cache.

    Returns ``((pair_repr + transition) * pair_mask, cache)``. The cache is the
    next layer's ``[B, H, N, N]`` BF16 attention bias ``RMSNorm(updated) @
    w_proj_z^T + b_proj_z`` with the key-mask penalty ``-inf`` already folded
    in; consume it through ``attention_pair_bias_masked_cache``. It is produced
    only for no-grad calls satisfying both ``_apb_inference_storage_contract``
    and ``_pair_update_finalize_contract`` (BF16 autocast over an FP32 or BF16
    residual with FP32 or BF16
    parameters, or a BF16 residual with BF16 parameters without autocast) on
    the device's admitted shapes (``_pair_update_finalize_admits``: the (9, 0)
    cell, the (10, 0) band, the (12, 0) hull); everywhere else the exact
    ordinary masked pair update is returned with ``None``. On (10, 0) and
    (10, 3) the embedded Kernel Factory block (``apb_kf_sm100_torch``) produces
    the cache inside its own hull and takes precedence (under BF16 autocast:
    its producer kernel takes an FP32 residual); its consumer half then serves
    the next layer under autocast, the shape-generic body otherwise.

    The producer implements weight-only RMSNorm and nothing else: the caller
    states the next layer's pair-normalization semantics through ``norm_kind``
    (``"rms_norm"`` or ``"layer_norm"``) and ``b_ln_z`` (the LayerNorm bias).
    Omitting ``norm_kind`` asserts weight-only RMSNorm; it does not infer the
    normalization from the weights. LayerNorm callers must state it explicitly
    or use the module facade below.
    ``"layer_norm"`` is declined -- the exact update with ``None``, never a
    bias computed with the wrong normalization -- so the caller runs the next
    layer's own attention; ``rms_norm`` with a bias is a contract error. Read
    both from the module with
    :func:`pair_update_finalize_masked_attention_bias_from_modules`.
    """
    if norm_kind not in _APB_NORM_KINDS:
        raise ValueError(
            f"norm_kind must be 'layer_norm' or 'rms_norm', got {norm_kind!r}"
        )
    if norm_kind == "rms_norm" and b_ln_z is not None:
        raise ValueError("rms_norm is weight-only; b_ln_z must be None")
    if norm_kind != "rms_norm":
        # The kernel normalizes with RMSNorm; LayerNorm semantics (centering,
        # bias) cannot be honoured, so no cache is produced -- fail closed.
        pair_mask = mask[:, :, None] * mask[:, None, :]
        return (pair_repr + transition) * pair_mask[..., None], None
    # Grad mode is decided by the tensors, not by the global switch alone: a
    # producer call under torch.enable_grad in which nothing requires grad
    # (a frozen trunk evaluated without torch.no_grad) cannot need a backward
    # and takes the same fused producer, a no-grad-only custom op.
    if torch.is_grad_enabled() and not any(
        tensor is not None and tensor.requires_grad
        for tensor in (pair_repr, transition, mask, w_ln_z, w_proj_z, b_proj_z)
    ):
        with torch.no_grad():
            return pair_update_finalize_masked_attention_bias(
                pair_repr,
                transition,
                mask,
                w_ln_z,
                w_proj_z,
                b_proj_z,
                eps,
                inf,
                norm_kind=norm_kind,
                b_ln_z=b_ln_z,
            )
    if _kf_sm100.producer_route_supported(
        pair_repr, transition, mask, w_ln_z, w_proj_z, b_proj_z, eps, inf
    ):
        return _kf_sm100.pair_finalize_kf(pair_repr, transition, mask, w_ln_z, w_proj_z)
    supported = (
        not torch.is_grad_enabled()
        and _flash_runtime_available()
        and _apb_inference_storage_contract(
            (pair_repr.dtype,), (w_ln_z, w_proj_z, b_proj_z)
        )
        and _pair_update_finalize_contract(
            pair_repr,
            transition,
            mask,
            w_ln_z,
            w_proj_z,
            b_proj_z,
            get_cuda_device_capability(pair_repr.device),
        )
    )
    if supported:
        return torch.ops.cuequivariance.pair_update_finalize_masked_attention_bias(
            pair_repr,
            transition,
            mask,
            w_ln_z,
            w_proj_z,
            b_proj_z,
            eps,
            inf,
        )
    pair_mask = mask[:, :, None] * mask[:, None, :]
    return (pair_repr + transition) * pair_mask[..., None], None


def pair_update_finalize_masked_attention_bias_from_modules(
    pair_repr: torch.Tensor,
    transition: torch.Tensor,
    mask: torch.Tensor,
    *,
    pair_norm: torch.nn.Module,
    pair_proj: torch.nn.Linear,
    inf: float = 1.0e6,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """The producer with the next layer's pair-normalization semantics read from its modules.

    ``pair_norm`` is the next attention layer's ``torch.nn.RMSNorm`` or
    ``torch.nn.LayerNorm`` over the pair representation (kind, ``eps``, weight
    and bias are read from it; a non-affine module yields exact unit/zero
    affines) and ``pair_proj`` its ``nn.Linear(D_z, H)`` pair-bias projection.
    Returns ``((pair_repr + transition) * pair_mask, cache)`` exactly as
    :func:`pair_update_finalize_masked_attention_bias`; the cache is ``None``
    whenever the producer cannot honour the stated semantics (a LayerNorm pair
    norm: the kernel is weight-only RMSNorm) or declines the call (storage,
    shape, device, grad mode), and the caller then runs the layer's own
    attention (``attention_pair_bias_from_modules`` with ``pair_repr``,
    ``pair_norm`` and ``pair_proj``). Nothing is inferred from parameter
    presence; nothing raises for a supported module type. An RMSNorm module
    with ``eps=None`` uses the opmath dtype's epsilon: FP32 for FP16/BF16
    storage, otherwise the residual dtype, independently of device or autocast.
    """
    norm_kind, eps, w_ln_z, b_ln_z = _norm_module_parameters(
        pair_norm, "pair_norm", like=pair_proj.weight
    )
    if norm_kind is None:
        raise TypeError("pair_norm must be a LayerNorm or RMSNorm module")
    if eps is None:
        normalized_dtype = pair_repr.dtype
        if normalized_dtype in (torch.float16, torch.bfloat16):
            normalized_dtype = torch.float32
        eps = torch.finfo(normalized_dtype).eps
    return pair_update_finalize_masked_attention_bias(
        pair_repr,
        transition,
        mask,
        w_ln_z,
        pair_proj.weight,
        pair_proj.bias,
        eps,
        inf,
        norm_kind=norm_kind,
        b_ln_z=b_ln_z,
    )


_APB_NORM_KINDS = ("layer_norm", "rms_norm")
# Fallback diagnostic for RMSNorm calls not taken by the compiled SM90 training
# route (warned once for eager CUDA above the short-sequence threshold).
# Optimized inference uses the separate pair-update cache handoff.
_RMS_NORM_NATIVE_REASON = (
    "norm_kind='rms_norm' runs the native formula in attention_pair_bias; its "
    "optimized inference route is the pair-update cache handoff "
    "(pair_update_finalize_masked_attention_bias + attention_pair_bias_masked_cache)"
)


def _apb_cuda_device(device: "torch.device | int | str") -> Optional[torch.device]:
    """Normalize a device argument to an indexed CUDA device, or ``None``."""
    if type(device) is int:
        return torch.device("cuda", device) if device >= 0 else None
    if isinstance(device, str):
        device = torch.device(device)
    if not isinstance(device, torch.device) or device.type != "cuda":
        return None
    if device.index is None:
        try:
            return torch.device("cuda", torch.cuda.current_device())
        except (AssertionError, RuntimeError):
            return None
    return device


def attention_pair_bias_shape_is_supported(
    batch: int,
    sequence: int,
    single_dim: int,
    pair_dim: int,
    num_heads: int,
    head_dim: int,
    device: "torch.device | int | str",
    *,
    grad: bool,
    norm_kind: str,
) -> bool:
    """Whether the compiled attention-pair-bias call of this shape runs a cuEq kernel.

    Metadata-only and fail closed: a pure function of trace-time integers, the
    grad mode, the normalization kind and a CUDA device (index, ``torch.device``
    or string), safe under ``torch.compiler.assume_constant_result``. It answers
    for the compiled BF16-autocast call an outer framework makes through
    :func:`attention_pair_bias_from_modules` -- ``single_repr`` ``[B, N, D]``
    and ``pair_repr`` ``[B, N, N, D_z]`` in an admitted storage
    (``layer_norm``: BF16 storage with FP32 parameters under BF16 autocast for
    inference, BF16 storage with FP32 parameters under autocast or BF16
    throughout without for training -- :func:`_compiled_bf16_dtype_contract`;
    ``rms_norm`` inference through the pair-update finalizer: contiguous FP32
    residual plus BF16 transition, FP32 or BF16 parameters under BF16 autocast
    on standalone !731 -- the conjunction of ``_apb_inference_storage_contract``
    and ``_pair_update_finalize_contract``; BF16 residuals require !780's
    matched rounded-storage kernel), multiplicity 1, a token mask,
    complete pair-LayerNorm affine, default ``eps`` and ``inf``,
    ``return_z_proj`` off -- and composes the routing the facade applies to
    that call. Activation and parameter dtypes, parameter presence and
    contiguity are checked at the op boundary and can still decline a call
    this predicate admits; FP16 storage and FP32 storage without autocast are
    native on every device, and so is every LayerNorm inference call without
    autocast.

    * ``layer_norm``: the compiled whole-operation flash route, inference or
      training (``grad``): the shape half of the flash contract
      (``D == H * DH``, ``H <= 16``, ``D_z`` in the exact-width kernels, the
      int32 index bound, a validated architecture, the shared-memory fit) and
      the per-device profitability boundary.
    * ``rms_norm`` without ``grad``: a fused producer makes this layer's masked
      attention-bias cache for :func:`attention_pair_bias_masked_cache` -- on
      (10, 0) / (10, 3) the Kernel Factory APB block inside its hull
      (``_sm100_apb_block_kf_admits``, which takes precedence), else the fused
      pair-update finalizer on its device's admitted shapes
      (``_pair_update_finalize_admits``: the (9, 0) cell, the (10, 0) band, the
      (12, 0) hull) -- exactly the producer's own dispatch order.
    * ``rms_norm`` with ``grad``: the compiled whole-op RMSNorm training route
      (``_sm90_apb_training_admits``: the measured SM90 ``D_z=384`` row-floor hull) and
      the shape half of its flash contract.

    ``False`` means the facade would only run its compiler-visible formula for
    that call, so a caller may keep its own attention and skip the finalizer
    handoff for the layer. Unknown, non-CUDA or unavailable devices, non-``int``
    axes and unknown normalization kinds are ``False``, never an exception.
    """
    try:
        if (
            any(
                type(value) is not int or value <= 0
                for value in (
                    batch,
                    sequence,
                    single_dim,
                    pair_dim,
                    num_heads,
                    head_dim,
                )
            )
            or type(grad) is not bool
            or norm_kind not in _APB_NORM_KINDS
        ):
            return False
        cuda_device = _apb_cuda_device(device)
        if cuda_device is None:
            return False
        compute_capability = get_cuda_device_capability(cuda_device)
        if compute_capability is None:
            return False
        if norm_kind == "rms_norm" and grad:
            return bool(
                _flash_wholeop_shape_rejection_reason(
                    batch=batch,
                    sequence=sequence,
                    single_dim=single_dim,
                    pair_dim=pair_dim,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    compute_capability=compute_capability,
                    device=cuda_device,
                    norm_kind=norm_kind,
                )
                is None
                and _sm90_apb_training_admits(
                    compute_capability,
                    norm_kind=norm_kind,
                    batch=batch,
                    sequence=sequence,
                    single_dim=single_dim,
                    pair_dim=pair_dim,
                    num_heads=num_heads,
                    head_dim=head_dim,
                )
            )
        if norm_kind == "rms_norm":
            axes = dict(
                batch=batch, sequence=sequence, pair_dim=pair_dim, num_heads=num_heads
            )
            if (
                _kf_sm100.extension_available()
                and _kf_sm100.sm100_device_compatible(cuda_device)
                and _sm100_apb_block_kf_admits(compute_capability, **axes)
            ):
                return True
            return bool(
                _flash_runtime_available()
                and _pair_update_finalize_admits(compute_capability, **axes)
            )
        return bool(
            _flash_wholeop_shape_rejection_reason(
                batch=batch,
                sequence=sequence,
                single_dim=single_dim,
                pair_dim=pair_dim,
                num_heads=num_heads,
                head_dim=head_dim,
                compute_capability=compute_capability,
                device=cuda_device,
                norm_kind=norm_kind,
            )
            is None
            and _compiled_wholeop_profitable(
                training=grad,
                compute_capability=compute_capability,
                batch=batch,
                sequence=sequence,
                num_heads=num_heads,
                projected_channels=num_heads * head_dim,
                pair_dim=pair_dim,
                activation_dtype=torch.bfloat16,
                preprojection_supported=True,
            )
        )
    except (AssertionError, AttributeError, RuntimeError, TypeError, ValueError):
        return False


def attention_pair_bias_mask_from_normalized(
    normalized: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    pair_mask: torch.Tensor,
    mask_value: float = -10_000.0,
) -> torch.Tensor:
    """Project an already-normalized pair representation and apply a pair mask.

    ``normalized`` uses ``[B,U,V,D]`` layout, the projection parameters use
    ``[H,D]`` and ``[H]``, and the Boolean ``pair_mask`` uses ``[B,U,V]``.
    The result is contiguous head-major bias in ``[B,H,U,V]`` layout. Invalid
    entries are replaced with ``mask_value`` (matching ``masked_fill``), not
    incremented by it.

    BF16 ``D=256``, ``H=16``, and square ``U=V`` in ``{384,512}`` are the
    performance-validated configurations; other positive dimensions use the
    same shape-generic kernel. The operation is inference-only and uses native
    BF16/FP16 tensor-core inputs with FP32 accumulation. FP32 inputs retain the
    TF32x3 path.
    """
    if torch.is_autocast_enabled("cuda"):
        autocast_dtype = torch.get_autocast_dtype("cuda")
        normalized = maybe_to(normalized, autocast_dtype)
        weight = maybe_to(weight, autocast_dtype)
        bias = maybe_to(bias, autocast_dtype)
    return torch.ops.cuequivariance.attention_pair_bias_mask_from_normalized(
        normalized.contiguous(),
        weight.contiguous(),
        bias.contiguous(),
        pair_mask.contiguous(),
        mask_value,
    )


def _qkv_projection(
    w_proj_q: Optional[torch.Tensor],
    b_proj_q: Optional[torch.Tensor],
    w_proj_k: Optional[torch.Tensor],
    b_proj_k: Optional[torch.Tensor],
    w_proj_v: Optional[torch.Tensor],
    b_proj_v: Optional[torch.Tensor],
    w_proj_qkv: Optional[torch.Tensor],
    b_proj_qkv: Optional[torch.Tensor],
) -> tuple[Optional[torch.Tensor], ...]:
    """Resolve the Q/K/V projection leaves; a packed weight supplies missing ones.

    With ``w_proj_qkv`` and no split weights, the split weights (and, given
    ``b_proj_qkv``, the split biases) become row-chunk views of the packed
    tensors: no copy, and the packed tensors still drive the projection. The
    shapes are validated either way.
    """
    if w_proj_qkv is None:
        if b_proj_qkv is not None:
            raise ValueError("b_proj_qkv requires w_proj_qkv")
        if w_proj_q is None or w_proj_k is None or w_proj_v is None:
            raise ValueError(
                "w_proj_q, w_proj_k and w_proj_v are required without w_proj_qkv"
            )
        return w_proj_q, b_proj_q, w_proj_k, b_proj_k, w_proj_v, b_proj_v
    split_weights = (w_proj_q, w_proj_k, w_proj_v)
    if all(weight is None for weight in split_weights):
        if w_proj_qkv.ndim != 2 or w_proj_qkv.shape[0] % 3 != 0:
            raise ValueError(
                f"w_proj_qkv must have shape (3 * H * DH, D), got {tuple(w_proj_qkv.shape)}"
            )
        w_proj_q, w_proj_k, w_proj_v = w_proj_qkv.chunk(3, dim=0)
        if b_proj_qkv is not None:
            if b_proj_q is not None or b_proj_k is not None or b_proj_v is not None:
                raise ValueError(
                    "b_proj_qkv replaces the split Q/K/V biases; pass one form"
                )
            if b_proj_qkv.shape != (w_proj_qkv.shape[0],):
                raise ValueError(
                    f"b_proj_qkv must have shape {(w_proj_qkv.shape[0],)}, got "
                    f"{tuple(b_proj_qkv.shape)}"
                )
            b_proj_q, b_proj_k, b_proj_v = b_proj_qkv.chunk(3, dim=0)
        return w_proj_q, b_proj_q, w_proj_k, b_proj_k, w_proj_v, b_proj_v
    if any(weight is None for weight in split_weights):
        raise ValueError(
            "pass w_proj_q, w_proj_k and w_proj_v together, or none of them"
        )
    expected_weight_shape = (3 * w_proj_q.shape[0], w_proj_q.shape[1])
    if w_proj_qkv.shape != expected_weight_shape:
        raise ValueError(
            f"w_proj_qkv must have shape {expected_weight_shape}, got "
            f"{tuple(w_proj_qkv.shape)}"
        )
    if b_proj_qkv is not None and b_proj_qkv.shape != (3 * w_proj_q.shape[0],):
        raise ValueError(
            "b_proj_qkv must have shape "
            f"{(3 * w_proj_q.shape[0],)}, got {tuple(b_proj_qkv.shape)}"
        )
    return w_proj_q, b_proj_q, w_proj_k, b_proj_k, w_proj_v, b_proj_v


def _module_affine(
    parameter: Optional[torch.Tensor],
    normalized_shape,
    like: torch.Tensor,
    fill: float,
) -> torch.Tensor:
    """The module's affine tensor, or the exact unit/zero affine of a non-affine module."""
    if parameter is not None:
        return parameter
    return torch.full(
        tuple(normalized_shape), fill, dtype=like.dtype, device=like.device
    )


def _norm_module_parameters(
    module: Optional[torch.nn.Module], role: str, *, like: torch.Tensor
) -> tuple[
    Optional[str], Optional[float], Optional[torch.Tensor], Optional[torch.Tensor]
]:
    """Read (norm_kind, eps, weight, bias) from a standard normalization module.

    ``torch.nn.LayerNorm`` and ``torch.nn.RMSNorm`` are the two normalizations
    the operation implements; ``None`` and ``torch.nn.Identity`` mean "no
    normalization" (valid for the Q/K axes only). Any other module type is a
    contract error: the kind is decided by the module's semantics, never
    inferred from whether a bias tensor happens to be present (a bias-free
    LayerNorm still centers). A present module always yields weight (and, for
    LayerNorm, bias) tensors: a non-affine module yields exact unit / zero
    affines in ``like``'s dtype and device, because the operation reads "both
    affines ``None``" as "no normalization on this axis".
    """
    if module is None or isinstance(module, torch.nn.Identity):
        return None, None, None, None
    # A present module always yields its affine tensors: a non-affine module
    # (``elementwise_affine=False`` -> ``weight is None``; ``bias=False`` ->
    # ``bias is None``) yields exact unit / zero affines in ``like``'s dtype and
    # device, so the operation, which reads "both affines None" as "no
    # normalization on this axis", still normalizes. Multiplying by 1 and adding
    # 0 is exact in every floating dtype.
    if isinstance(module, torch.nn.RMSNorm):
        return (
            "rms_norm",
            module.eps,
            _module_affine(module.weight, module.normalized_shape, like, 1.0),
            None,
        )
    if isinstance(module, torch.nn.LayerNorm):
        return (
            "layer_norm",
            module.eps,
            _module_affine(module.weight, module.normalized_shape, like, 1.0),
            _module_affine(module.bias, module.normalized_shape, like, 0.0),
        )
    raise TypeError(
        f"{role} must be torch.nn.LayerNorm or torch.nn.RMSNorm (or Identity/None for "
        f"the Q/K axes), got {type(module).__name__}; pass its parameters to "
        "attention_pair_bias directly"
    )


def attention_pair_bias_from_modules(
    single_repr: torch.Tensor,
    pair_repr: Optional[torch.Tensor],
    mask: Optional[torch.Tensor],
    *,
    num_heads: int,
    single_norm: torch.nn.Module,
    qkv_proj: torch.nn.Linear,
    gate_proj: torch.nn.Linear,
    out_proj: torch.nn.Linear,
    pair_norm: Optional[torch.nn.Module] = None,
    pair_proj: Optional[torch.nn.Linear] = None,
    q_norm: Optional[torch.nn.Module] = None,
    k_norm: Optional[torch.nn.Module] = None,
    cached_pair_bias: Optional[torch.Tensor] = None,
    attn_scale: Optional[float] = None,
    inf: float = 1e6,
) -> torch.Tensor:
    """Attention with a pair bias from a module's standard PyTorch submodules.

    The one-call form of :func:`attention_pair_bias` for a model whose
    attention layer owns ``torch.nn.LayerNorm``/``torch.nn.RMSNorm`` and
    ``torch.nn.Linear`` submodules: weights, biases, ``eps`` and the
    normalization kind are read from the modules (``norm_kind`` by module type,
    ``eps`` from ``single_norm``; every norm module present must agree on both),
    the packed Q/K/V projection is passed as such, and a bias prepared by
    :func:`pair_update_finalize_masked_attention_bias` for this layer is
    consumed through :func:`attention_pair_bias_masked_cache` when given as
    ``cached_pair_bias`` (``pair_repr`` is then ignored). Routing, admission
    and the native fallback are those of the underlying entries; only the
    attention output is returned.

    Args:
        single_repr: Single/token representation ``(B * M, N, D)``.
        pair_repr: Raw pair representation ``(B, N, N, D_z)``; required unless
            ``cached_pair_bias`` is given.
        mask: Token mask ``(B, N)`` or ``(B * M, N)``, or ``None``.
        num_heads: Number of attention heads ``H``.
        single_norm: Normalization of ``single_repr`` (LayerNorm or RMSNorm).
        qkv_proj: ``nn.Linear(D, 3 * H * DH)`` packed Q/K/V projection.
        gate_proj: ``nn.Linear(D, H * DH)`` gate projection.
        out_proj: ``nn.Linear(H * DH, D)`` output projection.
        pair_norm: Normalization of ``pair_repr`` (same kind as
            ``single_norm``); required with ``pair_repr``.
        pair_proj: ``nn.Linear(D_z, H)`` pair-bias projection; required with
            ``pair_repr``.
        q_norm: Optional normalization of the projected query axis
            (``None``/``Identity`` for none).
        k_norm: Optional normalization of the projected key axis.
        cached_pair_bias: This layer's already normalized, projected and
            masked bias ``(B, H, N, N)`` from the preceding pair update.
        attn_scale: Optional attention-score scale (``None``: ``1/sqrt(DH)``).
        inf: Positive magnitude of the additive mask penalty.

    Returns:
        The attention output ``(B * M, N, D)``.
    """
    like = (
        qkv_proj.weight
    )  # dtype/device of the synthesized affines of non-affine norms
    norm_kind, eps, w_ln_a, b_ln_a = _norm_module_parameters(
        single_norm, "single_norm", like=like
    )
    if norm_kind is None:
        raise TypeError("single_norm must be a LayerNorm or RMSNorm module")
    axes = {"q_norm": q_norm, "k_norm": k_norm}
    if cached_pair_bias is None:
        if pair_repr is None or pair_norm is None or pair_proj is None:
            raise ValueError(
                "pair_repr, pair_norm and pair_proj are required without cached_pair_bias"
            )
        axes["pair_norm"] = pair_norm
    resolved = {
        role: _norm_module_parameters(module, role, like=like)
        for role, module in axes.items()
    }
    for role, (kind, module_eps, _, _) in resolved.items():
        if kind is not None and (kind != norm_kind or module_eps != eps):
            raise ValueError(
                f"{role} must use the same normalization kind and eps as single_norm "
                f"({norm_kind}, eps={eps})"
            )
    _, _, w_ln_q, b_ln_q = resolved["q_norm"]
    _, _, w_ln_k, b_ln_k = resolved["k_norm"]
    common = {
        "num_heads": num_heads,
        "w_ln_a": w_ln_a,
        "b_ln_a": b_ln_a,
        "w_proj_g": gate_proj.weight,
        "w_proj_o": out_proj.weight,
        "b_proj_o": out_proj.bias,
        "inf": inf,
        "eps": eps,
        "attn_scale": attn_scale,
        "w_ln_q": w_ln_q,
        "b_ln_q": b_ln_q,
        "w_ln_k": w_ln_k,
        "b_ln_k": b_ln_k,
        "b_proj_g": gate_proj.bias,
        "w_proj_qkv": qkv_proj.weight,
        "b_proj_qkv": qkv_proj.bias,
        "norm_kind": norm_kind,
    }
    if cached_pair_bias is not None:
        return attention_pair_bias_masked_cache(
            single_repr, cached_pair_bias, mask, is_cached_z_proj=True, **common
        )[0]
    _, _, w_ln_z, b_ln_z = resolved["pair_norm"]
    return attention_pair_bias(
        single_repr,
        pair_repr,
        mask,
        w_proj_z=pair_proj.weight,
        b_proj_z=pair_proj.bias,
        w_ln_z=w_ln_z,
        b_ln_z=b_ln_z,
        **common,
    )[0]


def attention_pair_bias(
    single_repr: torch.Tensor,
    pair_repr: torch.Tensor,
    mask: Optional[torch.Tensor],
    num_heads: int,
    w_ln_a: torch.Tensor,
    b_ln_a: Optional[torch.Tensor],
    w_proj_q: Optional[torch.Tensor] = None,
    b_proj_q: Optional[torch.Tensor] = None,
    w_proj_k: Optional[torch.Tensor] = None,
    w_proj_v: Optional[torch.Tensor] = None,
    w_proj_g: Optional[torch.Tensor] = None,
    w_proj_o: Optional[torch.Tensor] = None,
    w_proj_z: Optional[torch.Tensor] = None,
    b_proj_o: Optional[torch.Tensor] = None,
    b_proj_z: Optional[torch.Tensor] = None,
    w_ln_z: Optional[torch.Tensor] = None,
    b_ln_z: Optional[torch.Tensor] = None,
    inf: float = 1e6,
    eps: Optional[float] = 1e-5,
    attn_scale: Optional[float] = None,
    return_z_proj: bool = False,
    is_cached_z_proj: bool = False,
    *,
    b_proj_k: Optional[torch.Tensor] = None,
    b_proj_v: Optional[torch.Tensor] = None,
    w_ln_q: Optional[torch.Tensor] = None,
    b_ln_q: Optional[torch.Tensor] = None,
    w_ln_k: Optional[torch.Tensor] = None,
    b_ln_k: Optional[torch.Tensor] = None,
    b_proj_g: Optional[torch.Tensor] = None,
    w_proj_qkv: Optional[torch.Tensor] = None,
    b_proj_qkv: Optional[torch.Tensor] = None,
    norm_kind: str = "layer_norm",
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Compute attention with a pairwise bias from raw representation inputs.

    The operation normalizes and projects ``single_repr`` to Q/K/V, constructs
    a pair bias by normalizing and projecting ``pair_repr``, applies biased and
    masked softmax attention, gates the result from the normalized single
    representation, and applies the output projection. Q, K, V, and the gate
    all use the same normalized ``single_repr``; there is no separate gate
    input.

    Dimensions are ``B`` batch, ``M`` multiplicity (single-representation
    replicas), ``N`` sequence length, ``D`` single-representation feature
    dimension, ``H`` attention heads, ``DH`` head dimension, and ``D_z`` pair
    feature dimension. The attention projection width is ``H * DH``.

    Args:
        single_repr: Single/token representation of shape ``(B * M, N, D)``.
            LayerNorm and the Q/K/V/gate projections are applied internally.
        pair_repr: Raw pair representation of shape ``(B, N, N, D_z)``. When
            ``is_cached_z_proj`` is true, this is instead the already-projected
            unmasked bias of shape ``(B, H, N, N)``.
        mask: Attention mask of shape ``(B, N)`` or ``(B * M, N)`` where zero
            is masked and one is valid. ``None`` treats every position as valid.
            Each batch element must contain at least one valid position.
        num_heads: Number of attention heads ``H``.
        w_ln_a: Normalization weight for ``single_repr``, shape ``(D,)``.
        b_ln_a: Optional normalization bias for ``single_repr``, shape
            ``(D,)``.
        w_proj_q: Query-projection weight, shape ``(H * DH, D)``. Optional
            when ``w_proj_qkv`` is given, together with ``w_proj_k`` and
            ``w_proj_v`` (the three are then views of the packed weight).
        b_proj_q: Optional query-projection bias, shape ``(H * DH,)``.
        w_proj_k: Key-projection weight, shape ``(H * DH, D)``.
        w_proj_v: Value-projection weight, shape ``(H * DH, D)``.
        w_proj_g: Gate-projection weight, shape ``(H * DH, D)``. Required.
        w_proj_o: Output-projection weight, shape ``(D, H * DH)``. Required.
        w_proj_z: Pair-projection weight, shape ``(H, D_z)``. Required for raw
            ``pair_repr``; ignored and may be ``None`` for a cached projection.
        b_proj_o: Optional output-projection bias, shape ``(D,)``.
        b_proj_z: Optional pair-projection bias, shape ``(H,)``.
        w_ln_z: Optional pair-normalization weight, shape ``(D_z,)``.
        b_ln_z: Optional pair-normalization bias, shape ``(D_z,)``.
        inf: Positive magnitude of the additive mask penalty. Defaults to
            ``1e6``.
        eps: Normalization epsilon. Defaults to ``1e-5``. For RMSNorm, ``None``
            preserves PyTorch's per-input default, including CUDA autocast.
        attn_scale: Optional attention-score scale. ``None`` uses
            ``1 / sqrt(DH)``.
        return_z_proj: Return the unmasked pair projection for reuse when true.
            This excludes the whole-operation flash route; pair-plus-SDPA and
            native execution preserve the requested projection output.
        is_cached_z_proj: Treat ``pair_repr`` as an already-projected pair bias
            and skip its LayerNorm and linear projection when true.
        b_proj_k: Optional key-projection bias, shape ``(H * DH,)``.
        b_proj_v: Optional value-projection bias, shape ``(H * DH,)``.
        w_ln_q: Optional normalization weight for the full projected query axis,
            shape ``(H * DH,)``. Weight and bias are independently optional.
        b_ln_q: Optional normalization bias for the full projected query axis,
            shape ``(H * DH,)``.
        w_ln_k: Optional normalization weight for the full projected key axis,
            shape ``(H * DH,)``. Weight and bias are independently optional.
        b_ln_k: Optional normalization bias for the full projected key axis, shape
            ``(H * DH,)``.
        b_proj_g: Optional gate-projection bias, shape ``(H * DH,)``.
        w_proj_qkv: Optional packed Q/K/V projection weight of shape
            ``(3 * H * DH, D)``. When supplied, it takes precedence over the
            separate Q/K/V projection tensors for projection computation, and
            those may be omitted altogether (a module with one ``nn.Linear``
            for Q/K/V passes its weight and bias here and nothing else).
        b_proj_qkv: Optional packed Q/K/V projection bias of shape
            ``(3 * H * DH,)``. Requires ``w_proj_qkv``.
        norm_kind: Normalization applied to ``single_repr``, the optional Q/K
            axes, and ``pair_repr``. ``"layer_norm"`` (default) uses LayerNorm
            semantics. ``"rms_norm"`` matches
            ``torch.nn.RMSNorm`` (weight-only): every norm bias (``b_ln_a``,
            ``b_ln_q``, ``b_ln_k``, ``b_ln_z``) must be ``None``. RMSNorm
            routes are narrower than LayerNorm: compiled BF16-autocast
            training with homogeneous FP32 or BF16 activation storage and FP32
            parameters in the admitted SM90 ``D_z=384`` row-floor hull uses the
            whole-operation flash kernels; every other RMSNorm call,
            including all eager and inference calls, stays native. The
            inference handoff is ``pair_update_finalize_masked_attention_bias``
            plus ``attention_pair_bias_masked_cache``.
            The flash training contract is first-order gradients with direct
            calls or non-reentrant checkpointing (``use_reentrant=False``).
            Reentrant checkpointing and higher-order gradients are outside
            that contract. Pair-normalization weights are rounded to BF16
            in this route, including with FP32 pair storage.

    Returns:
        A tuple ``(output, z_proj)``. ``output`` has shape ``(B * M, N, D)``.
        ``z_proj`` is the reusable unmasked pair projection with shape
        ``(B, H, N, N)`` when ``return_z_proj`` is true, and ``None`` otherwise.

    Notes:
        - CPU and meta inputs always use the native PyTorch implementation.
        - In eager mode, sequences at or below
          ``CUEQ_ATTENTION_PAIR_BIAS_FALLBACK_THRESHOLD`` use the native full
          operation.
        - Above that eager gate, measured policy chooses among the private
          whole-operation flash runtime, pair projection plus PyTorch
          scaled-dot-product attention, and the native full operation. A
          whole-operation support miss does not disable an independently
          profitable pair route.
        - Eager whole-operation routing retains the H100-measured low-precision
          SM90 and B200 policy above the legacy sequence cutoff.
        - Compiled BF16 whole-operation routing keys on the exact CUDA compute
          capability, never on a product name: SM90 training and B200/B300,
          and batch-one inference above a per-capability sequence floor on
          ``(8, 0)``, ``(8, 9)``, ``(10, 7)`` and ``(12, 0)`` (training stays
          native there). Every route requires ``4 <= H <= 16``,
          ``8 <= DH <= 64``, and ``D_z in {128, 256}``; other compiled calls
          stay native. Compiled SM90 LayerNorm inference stays native; its eager
          policy above is separate. Eager calls on the compiled-only capabilities
          remain native without a warning; eager A100 retains its native-fallback
          diagnostic. SM90 compiled training also admits the ``D_z=384``
          RMSNorm route (``D=768``, ``H=12``, ``DH=64``, ``1 <= B <= 16``,
          ``128 <= N <= 1024``, ``B*N*N >= 2**18``) through its three-sub-tile
          kernels. This hull includes cells without per-cell measurements.
        - The directly callable pair primitive can select fused projection on
          B200 and B300 for homogeneous BF16/FP16 inference with ``H <= 32`` and
          ``D_z <= 512``; FP16 additionally requires ``max(U, V) >= 384``.
          Projection dots keep FP32 operands and follow
          ``torch.set_float32_matmul_precision``. Blackwell FP32 can fuse with
          TF32 enabled and ``320 <= D_z <= 512``. Within this full operation,
          eager B300 remains native and eligible compiled B300 calls use the
          whole-operation route described above.
        - Compiled, no-grad B200 H=4 calls with pre-projection pair width
          ``D_z=256``, complete pair LayerNorm
          weight/bias and at least ``384 * 384`` total pair rows precompute the
          affine projection terms once. Eager and all other calls retain the
          ordinary single fused launch.
        - When the pair-plus-SDPA component is selected, SM90 BF16 training can
          use its dedicated fused-forward/recompute-backward route. B200 BF16
          training uses fused LayerNorm-plus-projection backward for its
          validated envelope and the stable general backward otherwise.
          Supported whole-operation SM90/B200 training instead uses the
          packaged flash forward/backward runtime described above.
        - Independently optional pair LayerNorm weight/bias, differentiable
          floating masks, and statically empty pair planes retain native
          PyTorch semantics. Compiled BF16 autocast additionally accepts the
          measured BF16-activation/FP32-parameter storage contract.
        - Without autocast, ``single_repr`` and ``pair_repr`` must share one
          activation dtype. Any mismatch raises on every route.
        - A warmed compiled whole-operation flash execution is visible in a
          PyTorch profiler trace as ``cuequivariance::apb_flash_forward``.
        - Full-operation export uses native operations and FX symbolic tracing
          is unsupported. Direct pair projection retains its independent
          export, FakeTensor, and FX/custom-op contract.
        - ``M`` is inferred from input shapes so multiple single-representation
          replicas can share one pair representation.
    """

    compiling = torch.compiler.is_compiling()
    if not compiling and is_fx_symbolic_tracing():
        raise RuntimeError(
            "attention_pair_bias does not support torch.fx.symbolic_trace; "
            "trace pair_repr_to_attention_bias directly or use torch.export"
        )
    if norm_kind not in ("layer_norm", "rms_norm"):
        raise ValueError(
            f"norm_kind must be 'layer_norm' or 'rms_norm', got {norm_kind!r}"
        )
    if norm_kind == "rms_norm" and any(
        bias is not None for bias in (b_ln_a, b_ln_q, b_ln_k, b_ln_z)
    ):
        raise ValueError(
            "rms_norm is weight-only; b_ln_a, b_ln_q, b_ln_k, and b_ln_z must "
            "all be None"
        )
    w_proj_q, b_proj_q, w_proj_k, b_proj_k, w_proj_v, b_proj_v = _qkv_projection(
        w_proj_q,
        b_proj_q,
        w_proj_k,
        b_proj_k,
        w_proj_v,
        b_proj_v,
        w_proj_qkv,
        b_proj_qkv,
    )
    if w_proj_g is None or w_proj_o is None:
        raise ValueError("w_proj_g and w_proj_o are required")

    BM, N, _ = single_repr.shape
    _validate_attention_pair_bias_domain(
        single_repr,
        pair_repr,
        w_proj_z,
        is_cached_z_proj,
        compiling=compiling,
    )
    B = pair_repr.shape[0]

    assert BM % B == 0
    multiplicity = BM // B

    # A missing mask means all positions are valid; materialize it here so the
    # fused mask kernel (which dereferences mask.shape) is safe.
    if mask is None:
        mask = single_repr.new_ones((BM, N))

    # Keep one immutable view of the public inputs after all-valid mask
    # expansion. The optimized path may autocast or materialize its own tensors
    # below; native fallback must continue to receive these values.
    native_inputs = {
        "single_repr": single_repr,
        "pair_repr": pair_repr,
        "mask": mask,
        "num_heads": num_heads,
        "w_ln_a": w_ln_a,
        "b_ln_a": b_ln_a,
        "w_proj_q": w_proj_q,
        "b_proj_q": b_proj_q,
        "w_proj_k": w_proj_k,
        "w_proj_v": w_proj_v,
        "w_proj_g": w_proj_g,
        "w_proj_o": w_proj_o,
        "b_proj_o": b_proj_o,
        "w_proj_z": w_proj_z,
        "b_proj_z": b_proj_z,
        "w_ln_z": w_ln_z,
        "b_ln_z": b_ln_z,
        "inf": inf,
        "eps": eps,
        "attn_scale": attn_scale,
        "return_z_proj": return_z_proj,
        "is_cached_z_proj": is_cached_z_proj,
        "multiplicity": multiplicity,
        "b_proj_k": b_proj_k,
        "b_proj_v": b_proj_v,
        "w_ln_q": w_ln_q,
        "b_ln_q": b_ln_q,
        "w_ln_k": w_ln_k,
        "b_ln_k": b_ln_k,
        "b_proj_g": b_proj_g,
        "w_proj_qkv": w_proj_qkv,
        "b_proj_qkv": b_proj_qkv,
        "norm_kind": norm_kind,
    }

    flash_training = torch.is_grad_enabled() and any(
        tensor is not None and tensor.requires_grad
        for tensor in (
            single_repr,
            pair_repr,
            w_ln_a,
            b_ln_a,
            w_proj_q,
            b_proj_q,
            w_proj_k,
            w_proj_v,
            w_proj_g,
            w_proj_o,
            w_proj_z,
            w_ln_z,
            b_ln_z,
            b_proj_z,
            b_proj_g,
            b_proj_o,
            b_proj_k,
            b_proj_v,
            w_ln_q,
            b_ln_q,
            w_ln_k,
            b_ln_k,
            w_proj_qkv,
            b_proj_qkv,
        )
    )
    flash_parameters = (
        w_ln_a,
        b_ln_a,
        w_proj_q,
        b_proj_q,
        w_proj_k,
        w_proj_v,
        w_proj_g,
        w_proj_o,
        b_proj_o,
        w_proj_z,
        b_proj_z,
        w_ln_z,
        b_ln_z,
        b_proj_k,
        b_proj_v,
        w_ln_q,
        b_ln_q,
        w_ln_k,
        b_ln_k,
        b_proj_g,
        w_proj_qkv,
        b_proj_qkv,
    )
    # Resolve the immutable device property once for this dispatch and pass it
    # through every profitability and support decision below.
    compute_capability = get_cuda_device_capability(pair_repr.device)
    # The SM90 RMSNorm D_z=384 training route takes the caller's activation
    # storage as it is under BF16 autocast, FP32 (kept, normalized from that
    # storage directly) or the BF16 autocast residual, with FP32 parameters
    # (mode half of admission).
    sm90_training_admitted = (
        compiling
        and flash_training
        and not is_cached_z_proj
        and pair_repr.ndim == 4
        and _sm90_apb_training_admits(
            compute_capability,
            norm_kind=norm_kind,
            batch=B,
            sequence=N,
            single_dim=single_repr.shape[-1],
            pair_dim=pair_repr.shape[-1],
            num_heads=num_heads,
            head_dim=w_proj_q.shape[0] // num_heads,
        )
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
        and single_repr.dtype == pair_repr.dtype
        and pair_repr.dtype in (torch.float32, torch.bfloat16)
        and all(
            parameter is None
            or (parameter.is_floating_point() and parameter.dtype == torch.float32)
            for parameter in flash_parameters
        )
    )
    compiled_dtype_supported = (
        not compiling
        or sm90_training_admitted
        or _compiled_bf16_dtype_contract(
            single_repr,
            pair_repr,
            flash_parameters,
            training=flash_training,
        )
    )
    in_export_mode = _apb_is_exporting()

    # Preserve direct pair-operation semantics before any device capability
    # query, profitability policy, or input preparation can cross a custom-op
    # boundary. This covers heterogeneous raw inputs, independently optional
    # LayerNorm affine, active floating-mask gradients, static empty planes,
    # and the native full-operation export contract.
    # The LayerNorm-affine completeness rules do not describe rms_norm, whose
    # weight-only contract is enforced above and by the flash support check;
    # rms inputs that miss the flash contract fall to native further below.
    active_mask_gradient = (
        torch.is_grad_enabled()
        and isinstance(mask, torch.Tensor)
        and mask.requires_grad
    )
    if (
        not compiled_dtype_supported
        or active_mask_gradient
        or (
            norm_kind == "layer_norm"
            and _pair_projection_requires_native_semantics(
                pair_repr,
                mask,
                w_proj_z,
                b_proj_z,
                w_ln_z,
                b_ln_z,
                is_cached_z_proj,
                allow_heterogeneous_projection_inputs=(
                    compiling and torch.is_autocast_enabled("cuda")
                ),
            )
        )
        or _pair_projection_has_static_empty_plane(pair_repr, is_cached_z_proj)
        or in_export_mode
    ):
        return _attention_pair_bias_torch(**native_inputs)

    intentional_short_fallback = (
        not compiling and N <= CUEQ_ATTENTION_PAIR_BIAS_FALLBACK_THRESHOLD
    )

    def native_fallback(reason: Optional[str] = None):
        if (
            not compiling
            and pair_repr.device.type == "cuda"
            and not intentional_short_fallback
        ):
            _warn_apb_native_fallback(reason)
        return _attention_pair_bias_torch(**native_inputs)

    wholeop_rejection_reason = (
        None
        if is_cached_z_proj
        else _flash_wholeop_preprojection_rejection_reason(
            single_repr,
            pair_repr,
            mask,
            num_heads,
            w_proj_q.shape[0],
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
        )
    )
    if torch.is_autocast_enabled("cuda"):
        autocast_dtype = torch.get_autocast_dtype("cuda")
        # Preserve raw-input semantics before either optimized policy can
        # short-circuit the other's defensive dtype checks.
        if single_repr.dtype not in (torch.float32, autocast_dtype) or (
            pair_repr.dtype not in (torch.float32, autocast_dtype)
        ):
            return native_fallback(wholeop_rejection_reason)
    wholeop_preprojection_supported = (
        not is_cached_z_proj and wholeop_rejection_reason is None
    )
    final_native_rejection_reason = (
        "A100 pair projection plus SDPA is not profitable for the validated "
        "customer shapes"
        if compute_capability == (8, 0)
        else wholeop_rejection_reason
    )
    if compiling:
        activation_dtype = (
            torch.get_autocast_dtype("cuda")
            if torch.is_autocast_enabled("cuda")
            else single_repr.dtype
        )
        wholeop_route_profitable = not is_cached_z_proj and (
            _compiled_wholeop_profitable(
                training=flash_training,
                compute_capability=compute_capability,
                batch=pair_repr.shape[0],
                sequence=N,
                num_heads=num_heads,
                projected_channels=w_proj_q.shape[0],
                pair_dim=pair_repr.shape[-1],
                activation_dtype=activation_dtype,
                preprojection_supported=wholeop_preprojection_supported,
            )
        )
        pair_route_preprojection_profitable = False
    else:
        wholeop_route_profitable = (
            not is_cached_z_proj
            and _wholeop_preprojection_profitable(
                single_repr,
                pair_repr,
                num_heads,
                w_proj_q.shape[0],
                flash_training,
                compute_capability,
                CUEQ_ATTENTION_PAIR_BIAS_FALLBACK_THRESHOLD,
                preprojection_supported=wholeop_preprojection_supported,
            )
        )
        pair_route_preprojection_profitable = _pair_full_apb_preprojection_profitable(
            single_repr,
            pair_repr,
            num_heads,
            w_proj_q.shape[0],
            flash_training,
            compute_capability,
            is_cached_z_proj=is_cached_z_proj,
        )

    # RMSNorm has exactly one optimized route here, the compiled SM90 D_z=384
    # training cell; the pair route has no RMSNorm kernel and eager RMSNorm has
    # no evidence, so everything else stays native. The inference cache is
    # consumed outside this dispatcher. An inference call's decline is stated
    # as such (the flash contract's reason describes the training route).
    if norm_kind == "rms_norm":
        pair_route_preprojection_profitable = False
        wholeop_route_profitable = (
            sm90_training_admitted and wholeop_preprojection_supported
        )
        if not (wholeop_route_profitable or flash_training):
            final_native_rejection_reason = _RMS_NORM_NATIVE_REASON

    if not (wholeop_route_profitable or pair_route_preprojection_profitable):
        return native_fallback(final_native_rejection_reason)

    # Use original PyTorch implementation for short sequences in eager mode only.
    # (TorchScript is not supported; compile/ONNX are guarded and FX is rejected above.)
    if not (torch.compiler.is_compiling() or torch.onnx.is_in_onnx_export()):
        # Self-attention: the pair rep is square (N x N), and N is known from
        # single_repr, so the U*V pair-position count reduces to N vs the
        # threshold (both non-negative, so N*N <= T*T iff N <= T).
        if N <= CUEQ_ATTENTION_PAIR_BIAS_FALLBACK_THRESHOLD:
            return native_fallback()

    # Materialize activation inputs only after an optimized route wins. Native
    # fallback accepts arbitrary strides, while these contiguous layouts are
    # required by lower raw-pointer boundaries.
    single_repr = single_repr.contiguous()
    pair_repr = pair_repr.contiguous()
    mask = mask.contiguous()

    # Match optimized activation dtypes while preserving native fallback above.
    flash_pair_repr = pair_repr
    if torch.is_autocast_enabled("cuda"):
        autocast_dtype = torch.get_autocast_dtype("cuda")
        # Keep the caller's FP32 pair residual as the training custom-op input
        # on the measured cell. The pair kernels normalize from that storage
        # directly, avoiding a B*N*N*D_z BF16 copy that would otherwise remain
        # live for backward through every checkpointed layer. (A BF16 residual
        # on that cell is already in the activation dtype: no copy either way.)
        preserve_fp32_pair_storage = (
            sm90_training_admitted and pair_repr.dtype == torch.float32
        )
        if not preserve_fp32_pair_storage:
            single_repr = maybe_to(single_repr, autocast_dtype)
            flash_pair_repr = maybe_to(pair_repr, autocast_dtype)
    else:
        preserve_fp32_pair_storage = False

    input_dtype = single_repr.dtype

    normalized_single_repr, q, k, v = _prepare_attention_inputs(
        single_repr,
        num_heads,
        w_ln_a,
        b_ln_a,
        w_proj_q,
        b_proj_q,
        w_proj_k,
        w_proj_v,
        eps,
        b_proj_k=b_proj_k,
        b_proj_v=b_proj_v,
        w_ln_q=w_ln_q,
        b_ln_q=b_ln_q,
        w_ln_k=w_ln_k,
        b_ln_k=b_ln_k,
        w_proj_qkv=w_proj_qkv,
        b_proj_qkv=b_proj_qkv,
        norm_kind=norm_kind,
    )
    head_dim = q.shape[-1]
    # Keep projection views through route selection. Inference with
    # pre-projection pair width D_z=256 may materialize before the opaque
    # runtime, while D_z=128 normally defers materialization into that runtime;
    # training materializes only after its route is selected.
    s = normalized_single_repr

    # Use whole-op flash only for validated square low-precision inputs.
    # The registered flash op supports torch.compile, but not scripting, ONNX, or FX.
    flash_traceable = not (
        torch._jit_internal.is_scripting() or torch.onnx.is_in_onnx_export()
    )
    wholeop_route_profitable = wholeop_route_profitable and flash_traceable
    # CUDA autocast keeps LayerNorm in FP32, while the flash runtime consumes
    # activation tensors at Q/K/V precision. Cast only after whole-op routing
    # wins so pair/native paths do not pay for an unused materialization.
    if wholeop_route_profitable and torch.is_autocast_enabled("cuda"):
        s = maybe_to(s, q.dtype)
    projected_rejection_reason = (
        _flash_wholeop_projected_rejection_reason(
            s,
            q,
            k,
            v,
            flash_pair_repr,
            num_heads,
            allow_fp32_pair_storage=preserve_fp32_pair_storage,
        )
        if wholeop_route_profitable
        else None
    )
    flash_supported = wholeop_route_profitable and projected_rejection_reason is None

    # Saved activations amortize whole-op flash overhead only during training
    use_flash_wholeop = flash_supported and flash_training
    if use_flash_wholeop:
        # Only the raw-pointer training runtime requires contiguous projected inputs.
        s = s.contiguous()
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        nvtx_range_push("apb_flash_forward")
        # The low-precision saved state belongs to the measured SM90 cell
        # (either residual storage); the launcher derives the saved dtype from it.
        save_lowp = sm90_training_admitted
        out = torch.ops.cuequivariance.apb_flash_forward(
            s,
            q,
            k,
            v,
            flash_pair_repr,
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
            flash_training,
            norm_kind,
            save_lowp,
        )[0]
        nvtx_range_pop()
        if torch.is_autocast_enabled("cuda"):
            out = maybe_to(out, torch.get_autocast_dtype("cuda"))
        return out, None

    # Inference supports BF16 and native FP16 under the measured selector.
    use_flash_inference = not flash_training and flash_supported
    if use_flash_inference:
        # Preserve the D_z=256 policy exactly. On B200, D_z=128 also benefits
        # from materializing before the opaque runtime; other architectures
        # keep deferring those copies to run_fwd_narrow.
        if _flash_inference_materialization_profitable(flash_pair_repr) or (
            compute_capability == (10, 0) and flash_pair_repr.shape[-1] == 128
        ):
            s = s.contiguous()
            q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        out = _run_flash_forward(
            s,
            q,
            k,
            v,
            flash_pair_repr,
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
            norm_kind,
        )
        if torch.is_autocast_enabled("cuda"):
            out = maybe_to(out, torch.get_autocast_dtype("cuda"))
        return out, None

    use_pair_component = (
        not compiling
        and pair_route_preprojection_profitable
        and (
            (
                flash_training
                and _pair_full_apb_training_profitable(
                    q,
                    flash_pair_repr,
                    compute_capability,
                    is_cached_z_proj=is_cached_z_proj,
                )
            )
            or (
                not flash_training
                and _pair_full_apb_inference_profitable(
                    q,
                    flash_pair_repr,
                    compute_capability,
                    is_cached_z_proj=is_cached_z_proj,
                )
            )
        )
    )
    if not use_pair_component:
        return native_fallback(
            projected_rejection_reason or final_native_rejection_reason
        )

    # Compute the pairwise attention bias with fused LayerNorm, projection, and masking.
    # Classify the nested pair primitive with the full operation's effective
    # mode. Ambient grad mode alone does not make frozen full-APB inputs a
    # training call, and must not select an APB training-only pair route.
    with torch.set_grad_enabled(flash_training):
        bias, z_proj = pair_repr_to_attention_bias(
            flash_pair_repr,
            mask,
            w_proj_z,
            b_proj_z,
            w_ln_z,
            b_ln_z,
            num_heads=num_heads,
            multiplicity=multiplicity,
            eps=eps,
            inf=inf,
            return_z_proj=return_z_proj,
            is_cached_z_proj=is_cached_z_proj,
            _softmax_shift_invariant=flash_training and not return_z_proj,
            _caller_compute_capability=compute_capability,
        )

    # attention with pair bias + mask (via SDPA).
    with torch.nn.attention.sdpa_kernel(
        backends=[
            torch.nn.attention.SDPBackend.CUDNN_ATTENTION,
            torch.nn.attention.SDPBackend.FLASH_ATTENTION,
            torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION,
        ],
        set_priority=True,
    ):
        o = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=bias,
            is_causal=False,
            scale=attn_scale,
        )

    # Match the packaged runtime's head merge: transpose to [B*M, N, H, DH],
    # make that order contiguous, then concatenate H*DH for output projection.
    o = o.transpose(1, 2).contiguous().view(BM, N, num_heads * head_dim)

    # gate with sigmoid(Linear(normalized_single_repr)), then output projection
    g = torch.sigmoid(
        torch.nn.functional.linear(
            normalized_single_repr,
            maybe_to(w_proj_g, input_dtype),
            bias=maybe_to(b_proj_g, input_dtype),
        )
    )
    o = g * o
    o = torch.nn.functional.linear(
        o, maybe_to(w_proj_o, input_dtype), bias=maybe_to(b_proj_o, input_dtype)
    )

    return o, z_proj


def attention_pair_bias_masked_cache(
    single_repr: torch.Tensor,
    pair_repr: torch.Tensor,
    mask: Optional[torch.Tensor],
    num_heads: int,
    w_ln_a: torch.Tensor,
    b_ln_a: Optional[torch.Tensor],
    w_proj_q: Optional[torch.Tensor] = None,
    b_proj_q: Optional[torch.Tensor] = None,
    w_proj_k: Optional[torch.Tensor] = None,
    w_proj_v: Optional[torch.Tensor] = None,
    w_proj_g: Optional[torch.Tensor] = None,
    w_proj_o: Optional[torch.Tensor] = None,
    w_proj_z: Optional[torch.Tensor] = None,
    b_proj_o: Optional[torch.Tensor] = None,
    b_proj_z: Optional[torch.Tensor] = None,
    w_ln_z: Optional[torch.Tensor] = None,
    b_ln_z: Optional[torch.Tensor] = None,
    inf: float = 1e6,
    eps: Optional[float] = 1e-5,
    attn_scale: Optional[float] = None,
    return_z_proj: bool = False,
    is_cached_z_proj: bool = False,
    *,
    b_proj_k: Optional[torch.Tensor] = None,
    b_proj_v: Optional[torch.Tensor] = None,
    w_ln_q: Optional[torch.Tensor] = None,
    b_ln_q: Optional[torch.Tensor] = None,
    w_ln_k: Optional[torch.Tensor] = None,
    b_ln_k: Optional[torch.Tensor] = None,
    b_proj_g: Optional[torch.Tensor] = None,
    w_proj_qkv: Optional[torch.Tensor] = None,
    b_proj_qkv: Optional[torch.Tensor] = None,
    norm_kind: str = "layer_norm",
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Attend over a bias produced by ``pair_update_finalize_masked_attention_bias``.

    Companion to ``attention_pair_bias`` on the layer that follows a fused pair
    update: ``pair_repr`` is the finalizer's second output, the ``[B, H, N, N]``
    bias with the key-mask penalty already folded in, so ``mask`` is accepted
    for signature parity but not applied again. An unmasked projection returned
    by ``attention_pair_bias`` is not this cache. Replicas with different masks
    need separately masked caches or the ordinary attention path; a shared
    pre-masked cache cannot represent different key masks. The body is
    shape-generic PyTorch (normalization, Q/K/V projection, attention with the cached bias,
    gate and output projection). Differentiable Q/K/V or bias uses the explicit
    softmax formula; no-grad attention retains SDPA. Empty sequences are valid.
    The compiler traces this like the native path; nothing
    is admitted or rejected here, so a geometry the producer declined still
    runs. Inputs that are not a cache (``is_cached_z_proj`` false) take
    ``attention_pair_bias`` unchanged. ``return_z_proj`` returns the cache
    itself, as the native cached path does. On (10, 0) / (10, 3) the Kernel Factory
    block's consumer (``apb_kf_sm100_torch``) serves a cache its producer made
    when the RMSNorm parameters it needs are supplied; otherwise this body runs.
    """
    if norm_kind not in _APB_NORM_KINDS:
        raise ValueError(
            f"norm_kind must be 'layer_norm' or 'rms_norm', got {norm_kind!r}"
        )
    if torch.is_grad_enabled() and not any(
        tensor is not None and tensor.requires_grad
        for tensor in (
            single_repr,
            pair_repr,
            mask,
            w_ln_a,
            b_ln_a,
            w_proj_q,
            b_proj_q,
            w_proj_k,
            w_proj_v,
            w_proj_g,
            w_proj_o,
            w_proj_z,
            b_proj_o,
            b_proj_z,
            w_ln_z,
            b_ln_z,
            b_proj_k,
            b_proj_v,
            w_ln_q,
            b_ln_q,
            w_ln_k,
            b_ln_k,
            b_proj_g,
            w_proj_qkv,
            b_proj_qkv,
        )
    ):
        # Nothing requires grad: the same inference call, so the no-grad-only
        # Kernel Factory consumer serves it (grad mode decided by the tensors).
        with torch.no_grad():
            return attention_pair_bias_masked_cache(
                single_repr,
                pair_repr,
                mask,
                num_heads,
                w_ln_a,
                b_ln_a,
                w_proj_q,
                b_proj_q,
                w_proj_k,
                w_proj_v,
                w_proj_g,
                w_proj_o,
                w_proj_z,
                b_proj_o,
                b_proj_z,
                w_ln_z,
                b_ln_z,
                inf,
                eps,
                attn_scale,
                return_z_proj,
                is_cached_z_proj,
                b_proj_k=b_proj_k,
                b_proj_v=b_proj_v,
                w_ln_q=w_ln_q,
                b_ln_q=b_ln_q,
                w_ln_k=w_ln_k,
                b_ln_k=b_ln_k,
                b_proj_g=b_proj_g,
                w_proj_qkv=w_proj_qkv,
                b_proj_qkv=b_proj_qkv,
                norm_kind=norm_kind,
            )
    if not is_cached_z_proj:
        return attention_pair_bias(
            single_repr,
            pair_repr,
            mask,
            num_heads,
            w_ln_a,
            b_ln_a,
            w_proj_q,
            b_proj_q,
            w_proj_k,
            w_proj_v,
            w_proj_g,
            w_proj_o,
            w_proj_z,
            b_proj_o,
            b_proj_z,
            w_ln_z,
            b_ln_z,
            inf,
            eps,
            attn_scale,
            return_z_proj,
            is_cached_z_proj,
            b_proj_k=b_proj_k,
            b_proj_v=b_proj_v,
            w_ln_q=w_ln_q,
            b_ln_q=b_ln_q,
            w_ln_k=w_ln_k,
            b_ln_k=b_ln_k,
            b_proj_g=b_proj_g,
            w_proj_qkv=w_proj_qkv,
            b_proj_qkv=b_proj_qkv,
            norm_kind=norm_kind,
        )

    w_proj_q, b_proj_q, w_proj_k, b_proj_k, w_proj_v, b_proj_v = _qkv_projection(
        w_proj_q,
        b_proj_q,
        w_proj_k,
        b_proj_k,
        w_proj_v,
        b_proj_v,
        w_proj_qkv,
        b_proj_qkv,
    )
    if w_proj_g is None or w_proj_o is None:
        raise ValueError("w_proj_g and w_proj_o are required")
    if (
        norm_kind == "rms_norm"
        and mask is not None
        and b_ln_a is None
        and b_ln_q is None
        and b_ln_k is None
        and eps == 1.0e-5
        and inf == 1.0e6
        and _kf_sm100.consumer_route_supported(
            single_repr,
            pair_repr,
            mask,
            num_heads,
            w_ln_a,
            w_proj_qkv,
            b_proj_qkv,
            w_ln_q,
            w_ln_k,
            w_proj_g,
            b_proj_g,
            w_proj_o,
            b_proj_o,
        )
    ):
        # The packed QKV projection (the same parameters as the per-projection
        # chunks RFD4 passes beside it) is the Kernel Factory consumer's operand.
        out = _kf_sm100.masked_cache_attention_kf(
            single_repr,
            pair_repr,
            w_ln_a,
            w_proj_qkv,
            b_proj_qkv,
            w_ln_q,
            w_ln_k,
            w_proj_g,
            b_proj_g,
            w_proj_o,
            b_proj_o,
            attn_scale,
        )
        return out, (pair_repr if return_z_proj else None)

    s, q, k, v = _prepare_attention_inputs(
        single_repr,
        num_heads,
        w_ln_a,
        b_ln_a,
        w_proj_q,
        b_proj_q,
        w_proj_k,
        w_proj_v,
        eps,
        b_proj_k=b_proj_k,
        b_proj_v=b_proj_v,
        w_ln_q=w_ln_q,
        b_ln_q=b_ln_q,
        w_ln_k=w_ln_k,
        b_ln_k=b_ln_k,
        w_proj_qkv=w_proj_qkv,
        b_proj_qkv=b_proj_qkv,
        norm_kind=norm_kind,
    )
    if torch.is_autocast_enabled("cuda"):
        s = maybe_to(s, q.dtype)
    scale = q.shape[-1] ** -0.5 if attn_scale is None else attn_scale
    bias = maybe_to(pair_repr, q.dtype)
    if bias.shape[0] != q.shape[0]:
        # One cached bias per pair batch element, shared by its M replicas.
        bias = bias.repeat_interleave(q.shape[0] // bias.shape[0], dim=0)
    needs_gradient = torch.is_grad_enabled() and any(
        tensor.requires_grad for tensor in (q, k, v, bias)
    )
    if needs_gradient:
        out = _explicit_attention_with_bias(q, k, v, bias, scale)
    else:
        out = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=bias, scale=scale
        )
    out = out.transpose(1, 2).reshape(
        single_repr.shape[0], single_repr.shape[1], num_heads * q.shape[-1]
    )
    gate = torch.sigmoid(
        torch.nn.functional.linear(
            s, maybe_to(w_proj_g, s.dtype), bias=maybe_to(b_proj_g, s.dtype)
        )
    )
    out = gate * out
    out = torch.nn.functional.linear(
        out, maybe_to(w_proj_o, out.dtype), bias=maybe_to(b_proj_o, out.dtype)
    )
    if torch.is_autocast_enabled("cuda") and out.dtype != torch.float64:
        out = maybe_to(out, torch.get_autocast_dtype("cuda"))
    return out, (pair_repr if return_z_proj else None)


# Deprecated private alias: integrations built against the pre-!731 wheels bind
# the masked-cache consumer under this name (getattr on the package); keep it
# importable and identical to the public entry point. Prefer
# ``attention_pair_bias_masked_cache``.
_attention_pair_bias_masked_cache = attention_pair_bias_masked_cache
