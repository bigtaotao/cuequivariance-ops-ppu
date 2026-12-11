# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Public pair-representation-to-attention-bias operation and routing.

This module owns the directly callable pair primitive, its validation and
native-semantics policy, and its FakeTensor/export/compile dispatch. The native
reference lives in ``attention_pair_bias_torch``; the private Triton/custom-op
integration lives in ``_pair_repr_to_attention_bias_triton``.
"""

import os
from typing import Optional

import torch
from torch._subclasses.fake_tensor import FakeTensor

try:
    from torch.fx._symbolic_trace import is_fx_symbolic_tracing
except ImportError:  # Older PyTorch 2.11-based NVIDIA builds
    from torch.fx._symbolic_trace import (
        is_fx_tracing_symbolic_tracing as is_fx_symbolic_tracing,
    )

from cuequivariance_ops_torch._pair_repr_to_attention_bias_schema import (
    _SOFTMAX_SHIFT_INVARIANT_FLAG,
    _encode_capability_flags,
)
from cuequivariance_ops_torch._pair_repr_to_attention_bias_triton import (
    _device_capability,
    _fused_pair_projection_cheap_eligible,
    _fused_pair_projection_inputs_eligible,
    _fused_pair_projection_supported,
    _pair_repr_to_attention_bias_triton_forward,
)
from cuequivariance_ops_torch.attention_pair_bias_torch import (
    _pair_repr_to_attention_bias_torch,
)
from cuequivariance_ops_torch.utils import is_in_export_mode, maybe_to

CUEQ_ATTENTION_PAIR_BIAS_FALLBACK_THRESHOLD: int = int(
    os.getenv("CUEQ_ATTENTION_PAIR_BIAS_FALLBACK_THRESHOLD", "100")
)
_PAIR_TRITON_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_INTEGER_PAIR_MASK_DTYPES = (
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)


def _validate_pair_repr_inputs(
    z: torch.Tensor,
    mask: Optional[torch.Tensor],
    w_proj_z: Optional[torch.Tensor],
    b_proj_z: Optional[torch.Tensor],
    w_ln: Optional[torch.Tensor],
    b_ln: Optional[torch.Tensor],
    num_heads: int,
    multiplicity: int,
    is_cached_z_proj: bool,
    *,
    compiling: bool = False,
) -> None:
    """Validate eagerly or emit ``torch._check`` guards while compiling."""

    def check(condition, message: str) -> None:
        if compiling:
            # Dynamo cannot extract a message captured through this helper;
            # use the capture-free guard and retain the detailed eager error.
            torch._check(condition)
        elif not condition:
            raise ValueError(message)

    check(num_heads >= 1, "num_heads must be >= 1")
    check(multiplicity >= 1, "multiplicity must be >= 1")
    check(z.ndim == 4, "pair_repr must be 4D")
    check(
        z.is_floating_point() and not z.is_complex(),
        "pair_repr must have a real floating-point dtype",
    )

    batch = z.shape[0]
    check(batch >= 1, "pair_repr batch dimension must be >= 1")
    if is_cached_z_proj:
        check(
            z.shape[1] == num_heads,
            "cached pair_repr must be [B, H, U, V] with H == num_heads",
        )
        columns = z.shape[3]
    else:
        columns = z.shape[2]
        pair_dim = z.shape[3]
        check(pair_dim >= 1, "pair_repr feature dimension must be >= 1")
        check(
            w_proj_z is not None,
            "w_proj_z is required when is_cached_z_proj is False",
        )
        if w_proj_z is not None:
            check(
                (w_proj_z.ndim == 2)
                & (w_proj_z.shape[0] == num_heads)
                & (w_proj_z.shape[1] == pair_dim),
                "w_proj_z must have shape (num_heads, dim_z)",
            )
        if b_proj_z is not None:
            check(
                (b_proj_z.ndim == 1) & (b_proj_z.shape[0] == num_heads),
                "b_proj_z must have shape (num_heads,)",
            )
        for name, affine in (("w_ln", w_ln), ("b_ln", b_ln)):
            if affine is not None:
                check(
                    (affine.ndim == 1) & (affine.shape[0] == pair_dim),
                    f"{name} must have shape (dim_z,)",
                )

    for name, tensor in (
        ("mask", mask),
        ("w_proj_z", w_proj_z),
        ("b_proj_z", b_proj_z),
        ("w_ln", w_ln),
        ("b_ln", b_ln),
    ):
        if tensor is not None:
            check(
                tensor.device == z.device,
                f"{name} device must match pair_repr device",
            )

    if mask is not None:
        check(mask.ndim == 2, "mask must be 2D")
        check(not mask.is_complex(), "mask must be real-valued")
        check(mask.shape[1] == columns, "mask width must match the key dimension")
        check(
            (mask.shape[0] == batch) | (mask.shape[0] == batch * multiplicity),
            "mask batch must be B or B*multiplicity",
        )


def _pair_projection_requires_native_semantics(
    z: torch.Tensor,
    mask: Optional[torch.Tensor],
    w_proj_z: Optional[torch.Tensor],
    b_proj_z: Optional[torch.Tensor],
    w_ln: Optional[torch.Tensor],
    b_ln: Optional[torch.Tensor],
    is_cached_z_proj: bool,
    *,
    allow_heterogeneous_projection_inputs: bool = False,
) -> bool:
    """Preserve gradients, dtypes, and independently optional affine semantics."""
    # Triton casts pair values to FP32 internally. That is intentional for the
    # supported low-precision/FP32 kernels, but would silently narrow FP64.
    # Keep every other real floating-point dtype on the native implementation.
    if z.dtype not in _PAIR_TRITON_DTYPES:
        return True
    # The custom-op backward has no mask-gradient output. Floating masks are
    # differentiable in the native formula, so keep that public contract.
    if (
        torch.is_grad_enabled()
        and isinstance(mask, torch.Tensor)
        and mask.requires_grad
    ):
        return True
    if is_cached_z_proj:
        return False

    partial_layer_norm_affine = (w_ln is None) != (b_ln is None)
    heterogeneous_projection_inputs = any(
        tensor is not None and tensor.dtype != z.dtype
        for tensor in (w_proj_z, b_proj_z, w_ln, b_ln)
    )
    return partial_layer_norm_affine or (
        heterogeneous_projection_inputs and not allow_heterogeneous_projection_inputs
    )


def _pair_projection_has_static_empty_plane(
    z: torch.Tensor, is_cached_z_proj: bool
) -> bool:
    """Detect statically known empty U/V planes without coercing FX proxies."""
    if not isinstance(z, torch.Tensor):
        return False
    if is_cached_z_proj:
        rows, columns = z.shape[-2], z.shape[-1]
    else:
        rows, columns = z.shape[-3], z.shape[-2]
    # Static eager, FakeTensor, torch.compile(dynamic=False), and export shapes
    # are Python ints. Leave genuinely symbolic dimensions to the portable
    # custom-op graph, whose implementation also handles empty planes safely.
    return any(isinstance(dim, int) and dim == 0 for dim in (rows, columns))


def pair_repr_to_attention_bias(
    z: torch.Tensor,
    mask: Optional[torch.Tensor],
    w_proj_z: Optional[torch.Tensor],
    b_proj_z: Optional[torch.Tensor],
    w_ln: Optional[torch.Tensor],
    b_ln: Optional[torch.Tensor],
    num_heads: int,
    multiplicity: int,
    eps: float = 1e-5,
    inf: float = 1e6,
    return_z_proj: bool = False,
    is_cached_z_proj: bool = False,
    *,
    _softmax_shift_invariant: bool = False,
    _caller_compute_capability: Optional[tuple[int, int]] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Prepare the additive attention-logit bias from a pair representation.

    For raw z [B, U, V, D_z], computes Linear(LayerNorm(z)) per pair position
    and attention head, then adds the (1 - mask) * -inf padding penalty. The
    returned bias has shape [B * multiplicity, H, U, V]; no attention is
    performed here.

    When is_cached_z_proj=True, z is the unmasked projected pair bias
    [B, H, U, V]; LayerNorm and projection are skipped, and only the
    multiplicity expansion and the mask penalty are (re)applied. When ``mask``
    is ``None``, every key position is treated as valid.

    ``w_proj_z`` is required for a raw pair representation. When
    ``is_cached_z_proj=True``, the projection has already been applied, so
    ``w_proj_z`` is ignored and may be ``None``.

    Returns (bias, z_proj), where z_proj is the unmasked [B, H, U, V]
    projection when return_z_proj=True, otherwise None.

    Fused inference is available on B200 and B300 for homogeneous BF16/FP16
    data and affine inputs with ``H <= 32`` and ``D_z <= 512``; FP16 also requires
    ``max(U, V) >= 384``. Forward and backward projection dots use FP32
    operands and follow ``torch.set_float32_matmul_precision``. Blackwell FP32
    can fuse with TF32 enabled and ``320 <= D_z <= 512``. Other BF16/FP16/FP32
    CUDA calls use the generic Triton implementation, while CUDA FP64 retains
    native PyTorch semantics; non-floating and complex pair representations
    are rejected. Eager
    inference calls Triton directly to avoid dispatcher overhead. Eligible
    compiled no-grad Blackwell calls capture the fused implementation directly;
    training and remaining optimized compile, export, and FakeTensor execution
    retain the registered custom op. Uncached heterogeneous
    projection/LayerNorm dtypes, independently optional LayerNorm affine
    parameters, differentiable floating masks, and statically empty pair planes
    use native PyTorch to preserve public gradient and tensor-shape semantics.
    Eager small inputs, CPU, and meta inputs also use native PyTorch. On the
    measured Blackwell H=4, D_z=256 envelope, compiled inference with at least
    ``384 * 384`` total pair rows and complete LayerNorm weight/bias precomputes
    the affine projection terms once per call; eligible fused calls outside
    that prepack envelope retain the ordinary single fused launch.
    H100 BF16 training can use its dedicated fused-forward/recompute-backward
    route. B200 training can use the fused LayerNorm-plus-projection backward
    for validated ``D_z`` 128/256 shapes whose longest pair axis is at least
    512; B300 uses its independently measured launch only for ``D_z=256``.
    Unsupported shapes and devices retain the general route.

    ``_softmax_shift_invariant`` is an internal full-attention optimization:
    when the projected bias feeds softmax and is not returned, affine-bias
    gradients that cancel under a uniform logit shift are set to zero.
    ``_caller_compute_capability`` lets the full-attention caller pass its
    already-resolved device capability through the nested route decision. On
    H100 this also admits the validated integer-mask training path without a
    mask conversion or a second device query.

    """
    compiling = torch.compiler.is_compiling()
    # ``torch.compiler.is_exporting()`` is constant-folded to True in ordinary
    # Dynamo graphs on PyTorch 2.11. The underlying context flag remains false
    # for torch.compile and true for torch.export in both 2.11 and 2.12, so use
    # it to preserve the portable export boundary without misrouting compile.
    compiler_exporting = getattr(torch.compiler, "_is_exporting_flag", False)
    in_export_mode = is_in_export_mode() or compiler_exporting
    fx_tracing = not compiling and is_fx_symbolic_tracing()
    in_symbolic_mode = in_export_mode or fx_tracing
    # FX symbolic tracing supplies Proxy objects and must not coerce shape
    # metadata to bool. Export/FakeTensor inputs have concrete Tensor metadata,
    # so enforce the non-empty batch/feature contract when those sizes are
    # statically known even though full eager validation is intentionally
    # deferred in symbolic mode.
    if (compiling or in_symbolic_mode) and isinstance(z, torch.Tensor):
        if not z.is_floating_point() or z.is_complex():
            raise ValueError("pair_repr must have a real floating-point dtype")
        if isinstance(z.shape[0], int) and z.shape[0] == 0:
            raise ValueError("pair_repr batch dimension must be >= 1")
        if not is_cached_z_proj:
            if isinstance(z.shape[3], int) and z.shape[3] == 0:
                raise ValueError("pair_repr feature dimension must be >= 1")
            if w_proj_z is None:
                raise ValueError("w_proj_z is required when is_cached_z_proj is False")
    # CPU/meta callers retain eager diagnostics. CUDA validation is deferred
    # until a non-fused exit so the admitted Blackwell path keeps its original
    # Python predicate sequence and launch overhead.
    if compiling:
        _validate_pair_repr_inputs(
            z,
            mask,
            w_proj_z,
            b_proj_z,
            w_ln,
            b_ln,
            num_heads,
            multiplicity,
            is_cached_z_proj,
            compiling=True,
        )
    elif not in_symbolic_mode and z.device.type != "cuda":
        _validate_pair_repr_inputs(
            z,
            mask,
            w_proj_z,
            b_proj_z,
            w_ln,
            b_ln,
            num_heads,
            multiplicity,
            is_cached_z_proj,
        )
    # Every optimized/custom-op implementation consumes a concrete mask. Keep
    # ``None`` as a public all-valid shorthand, but materialize it once here so
    # eager-direct, autograd, compile, export, and FakeTensor routes share the
    # same safe boundary.
    if mask is None:
        if not compiling and not in_symbolic_mode and z.device.type == "cuda":
            # Preserve eager CUDA diagnostics before deriving an all-valid
            # mask from the pair layout. The ordinary tensor-mask hot path
            # keeps its deferred validation and measured predicate sequence.
            _validate_pair_repr_inputs(
                z,
                mask,
                w_proj_z,
                b_proj_z,
                w_ln,
                b_ln,
                num_heads,
                multiplicity,
                is_cached_z_proj,
            )
        columns = z.shape[-1] if is_cached_z_proj else z.shape[-2]
        mask = z.new_ones((z.shape[0] * multiplicity, columns))

    # A double-containing call needs native per-op dtype adaptation before
    # autocast: pre-rounding even its FP32 neighbors changes the result.
    # FX Proxy dtypes are not concrete; retain their existing symbolic route.
    native_fallback = False
    if not fx_tracing or all(
        tensor is None or isinstance(tensor, torch.Tensor)
        for tensor in (z, mask, w_proj_z, b_proj_z, w_ln, b_ln)
    ):
        native_fallback = any(
            tensor is not None and tensor.dtype == torch.float64
            for tensor in (z, mask, w_proj_z, b_proj_z, w_ln, b_ln)
        )
    # Retain the eager fallback for small square self-attention inputs.
    if not compiling and not in_symbolic_mode:
        # Number of pair positions (U*V). Layout differs by cache state:
        #   cached   z[B, H, U, V]     -> U*V = shape[-2]*shape[-1]
        #   uncached z[B, U, V, DIM_Z] -> U*V = shape[-3]*shape[-2]
        if is_cached_z_proj:
            num_pair_positions = z.shape[-2] * z.shape[-1]
        else:
            num_pair_positions = z.shape[-3] * z.shape[-2]
        native_fallback = native_fallback or (
            num_pair_positions <= CUEQ_ATTENTION_PAIR_BIAS_FALLBACK_THRESHOLD**2
        )
    if native_fallback:
        if not compiling and not in_symbolic_mode and z.device.type == "cuda":
            _validate_pair_repr_inputs(
                z,
                mask,
                w_proj_z,
                b_proj_z,
                w_ln,
                b_ln,
                num_heads,
                multiplicity,
                is_cached_z_proj,
            )
        out, z_proj = _pair_repr_to_attention_bias_torch(
            z,
            mask,
            w_proj_z,
            b_proj_z,
            w_ln,
            b_ln,
            num_heads,
            multiplicity,
            eps,
            inf,
            return_z_proj,
            is_cached_z_proj,
        )
        if torch.is_autocast_enabled("cuda"):
            autocast_dtype = torch.get_autocast_dtype("cuda")
            if out.dtype != torch.float64:
                out = maybe_to(out, autocast_dtype)
            if z_proj is not None and z_proj.dtype != torch.float64:
                z_proj = maybe_to(z_proj, autocast_dtype)
        return out, z_proj

    if torch.is_autocast_enabled("cuda"):
        autocast_dtype = torch.get_autocast_dtype("cuda")
        z = maybe_to(z, autocast_dtype)
        mask = maybe_to(mask, autocast_dtype)
        w_proj_z = maybe_to(w_proj_z, autocast_dtype)
        b_proj_z = maybe_to(b_proj_z, autocast_dtype)
        w_ln = maybe_to(w_ln, autocast_dtype)
        b_ln = maybe_to(b_ln, autocast_dtype)

    if _pair_projection_has_static_empty_plane(z, is_cached_z_proj):
        # Triton grids require at least one U and V program. Native PyTorch
        # preserves the valid empty tensor and zero-gradient contract in eager,
        # compile, FakeTensor, and static export graphs.
        return _pair_repr_to_attention_bias_torch(
            z,
            mask,
            w_proj_z,
            b_proj_z,
            w_ln,
            b_ln,
            num_heads,
            multiplicity,
            eps,
            inf,
            return_z_proj,
            is_cached_z_proj,
        )

    # Symbolic-trace arguments are FX Proxy objects, while make_fx uses Tensor
    # subclasses with concrete dtype metadata. Preserve the portable custom-op
    # graph for the former and native heterogeneous-dtype semantics for the
    # latter. Independently optional affine arguments remain decidable from
    # their Python ``None`` values in both modes.
    requires_native_semantics = not is_cached_z_proj and (
        (w_ln is None) != (b_ln is None)
    )
    if not fx_tracing or all(
        tensor is None or isinstance(tensor, torch.Tensor)
        for tensor in (z, mask, w_proj_z, b_proj_z, w_ln, b_ln)
    ):
        requires_native_semantics = _pair_projection_requires_native_semantics(
            z, mask, w_proj_z, b_proj_z, w_ln, b_ln, is_cached_z_proj
        )

    if requires_native_semantics:
        # The generic Triton route assumes projection and LayerNorm inputs have
        # z.dtype and consumes the LayerNorm affine as a pair. The native path
        # casts differentiably and supports independently optional weight/bias.
        if not compiling and not in_symbolic_mode and z.device.type == "cuda":
            _validate_pair_repr_inputs(
                z,
                mask,
                w_proj_z,
                b_proj_z,
                w_ln,
                b_ln,
                num_heads,
                multiplicity,
                is_cached_z_proj,
            )
        return _pair_repr_to_attention_bias_torch(
            z,
            mask,
            w_proj_z,
            b_proj_z,
            w_ln,
            b_ln,
            num_heads,
            multiplicity,
            eps,
            inf,
            return_z_proj,
            is_cached_z_proj,
        )

    grad_enabled = torch.is_grad_enabled()
    is_fake_tensor = not compiling and not grad_enabled and isinstance(z, FakeTensor)
    cheap_eligible = (
        not in_symbolic_mode
        and not is_fake_tensor
        and _fused_pair_projection_cheap_eligible(
            z,
            mask,
            grad_enabled,
            is_cached_z_proj,
            return_z_proj,
            num_heads=num_heads,
        )
    )
    if _caller_compute_capability is None:
        # Standalone training retains its narrower mask contract before any
        # capability query.
        cheap_eligible = cheap_eligible and _fused_pair_projection_inputs_eligible(
            z,
            mask,
            w_proj_z,
            b_proj_z,
            w_ln,
            b_ln,
            num_heads,
            multiplicity,
            grad_enabled=grad_enabled,
        )
        compute_capability = _device_capability(z.device) if cheap_eligible else None
    else:
        caller_admits_integer_mask = (
            grad_enabled
            and _caller_compute_capability == (9, 0)
            and mask is not None
            and mask.dtype in _INTEGER_PAIR_MASK_DTYPES
        )
        cheap_eligible = cheap_eligible and _fused_pair_projection_inputs_eligible(
            z,
            mask,
            w_proj_z,
            b_proj_z,
            w_ln,
            b_ln,
            num_heads,
            multiplicity,
            # The inference tensor gate admits the same homogeneous tensors
            # plus integer masks. The architecture policy still sees training.
            grad_enabled=grad_enabled and not caller_admits_integer_mask,
        )
        compute_capability = _caller_compute_capability if cheap_eligible else None
    use_fused_pair_projection = cheap_eligible and _fused_pair_projection_supported(
        z,
        mask,
        grad_enabled,
        is_cached_z_proj,
        compute_capability=compute_capability,
        w_ln=w_ln,
        b_ln=b_ln,
        num_heads=num_heads,
        return_z_proj=return_z_proj,
        cheap_eligible=True,
    )
    valid_optional_inputs = [True, True, True, True]
    if in_export_mode:
        dummy = torch.empty((1, 1), device=z.device, dtype=z.dtype)
        if b_proj_z is None:
            b_proj_z = dummy
            valid_optional_inputs[0] = False
        if w_ln is None:
            w_ln = dummy
            valid_optional_inputs[1] = False
        if b_ln is None:
            b_ln = dummy
            valid_optional_inputs[2] = False
        if mask is None:
            mask = dummy
            valid_optional_inputs[3] = False

    if use_fused_pair_projection and not grad_enabled:
        out_mask, z_proj, _, _, _ = _pair_repr_to_attention_bias_triton_forward(
            z,
            w_proj_z,
            b_proj_z,
            w_ln,
            b_ln,
            mask,
            num_heads,
            multiplicity,
            eps,
            inf,
            False,
            return_z_proj,
            is_cached_z_proj,
            use_fused_pair_projection=True,
            # The extra preparation launch regresses eager boundary shapes.
            # It is enabled only in the measured compiled-replay envelope.
            allow_prepared_weights=compiling,
            compute_capability=compute_capability,
        )
        return out_mask, z_proj

    # Triton implementations are CUDA-only. Reach this after the fused return
    # so valid promoted calls pay no extra CPU/meta branch.
    if not in_symbolic_mode and z.device.type != "cuda":
        return _pair_repr_to_attention_bias_torch(
            z,
            mask,
            w_proj_z,
            b_proj_z,
            w_ln,
            b_ln,
            num_heads,
            multiplicity,
            eps,
            inf,
            return_z_proj,
            is_cached_z_proj,
        )

    # Eager CUDA calls rejected by the fused route must validate before the
    # generic custom op can perform raw pointer arithmetic.
    if not compiling and not in_symbolic_mode:
        _validate_pair_repr_inputs(
            z,
            mask,
            w_proj_z,
            b_proj_z,
            w_ln,
            b_ln,
            num_heads,
            multiplicity,
            is_cached_z_proj,
        )

    # Eager inference does not need a dispatcher boundary: autograd, export,
    # FakeTensor, and compiler tracing all retain the registered custom op
    # below, while the direct call avoids measurable Python/dispatcher latency
    # around the same generic Triton launch.
    if (
        not compiling
        and not in_symbolic_mode
        and not grad_enabled
        and not is_fake_tensor
    ):
        out_mask, z_proj, _, _, _ = _pair_repr_to_attention_bias_triton_forward(
            z,
            w_proj_z,
            b_proj_z,
            w_ln,
            b_ln,
            mask,
            num_heads,
            multiplicity,
            eps,
            inf,
            False,
            return_z_proj,
            is_cached_z_proj,
            use_fused_pair_projection=False,
        )
        return out_mask, z_proj

    optional_input_flags = sum(
        int(present) << bit for bit, present in enumerate(valid_optional_inputs)
    )
    if _softmax_shift_invariant:
        optional_input_flags |= _SOFTMAX_SHIFT_INVARIANT_FLAG
    # Resolve capability in the torch wrapper and preserve that same private
    # route decision through AOTAutograd backward; this is not a public input.
    optional_input_flags |= _encode_capability_flags(compute_capability)
    # The custom-op schema keeps the projection weight non-optional for export
    # compatibility. Cached inputs never dereference it, so provide a tensor
    # placeholder when callers correctly omit the already-applied projection.
    op_w_proj_z = z if is_cached_z_proj and w_proj_z is None else w_proj_z
    out_mask, z_proj, _, _, _ = (
        torch.ops.cuequivariance.pair_repr_to_attention_bias_triton(
            z,
            op_w_proj_z,
            b_proj_z,
            w_ln,
            b_ln,
            mask,
            num_heads,
            multiplicity,
            eps,
            inf,
            torch.is_grad_enabled(),
            return_z_proj,
            is_cached_z_proj,
            optional_input_flags,
            use_fused_pair_projection,
        )
    )
    return out_mask, z_proj
