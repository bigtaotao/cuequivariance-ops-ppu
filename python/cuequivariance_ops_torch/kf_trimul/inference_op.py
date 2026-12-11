# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""Public-route owner of the frozen Kernel Factory TriMul inference exports.

The export registered for the input's GPU (``kf_trimul.registry``) runs
unchanged behind a functional custom op, whose fake implementation keeps the
CuTe compiler out of Dynamo's trace. The admitted shapes are the slot's allow list
in ``kf_trimul.shapes``. The exports are serialized, single-stream inference
kernels with per-call scratch; they are not concurrent-serving qualified.

``admits`` is the auto-mode check: anything it declines, including a kernel that
is unavailable on this install (missing cubin image, an image that does not load on
this GPU, or a CuTe DSL kernel without its runtime), keeps the existing cuEq route; an
image that fails to load at launch (``aot_host.ImageLoadError``) does too. ``supported`` is the forced-mode
check: an unadmitted input makes ``run`` raise, never silently fall back. Forced mode applies
to the calls KF takes at all (BF16 and grad-free, ``bf16_call``): every other call (FP32,
FP16, the BF16-pair + FP32-parameter AMP default, grad-enabled) keeps the existing cuEq
route even when forced.
"""

import importlib
import logging

import torch
from torch.fx.experimental.symbolic_shapes import has_static_value

from . import aot_host, registry, shapes

_LOGGER = logging.getLogger(__name__)

PARAMETER_NAMES = (
    "norm_in_weight",
    "norm_in_bias",
    "p_in_weight",
    "g_in_weight",
    "norm_out_weight",
    "norm_out_bias",
    "p_out_weight",
    "g_out_weight",
)
BIAS_NAMES = ("p_in_bias", "g_in_bias", "p_out_bias", "g_out_bias")
# Pair-mask dtypes the KF route takes; non-BF16 masks are converted to BF16 in
# ``launch`` (exact for 0/1 masks; the public op already casts bool to x's dtype).
MASK_DTYPES = (torch.bfloat16, torch.float16, torch.float32, torch.bool)


def kernel(device):
    return registry.kernel_for(device, shapes.INFERENCE)


def _cell_kernel(x, parameters, biases):
    """The kernel of this slot that owns the call's exact cell (sub-slots)."""
    b, n, _, c = x.shape
    return registry.kernel_for_cell(
        x.device,
        shapes.INFERENCE,
        b,
        n,
        c,
        parameters[6].shape[1],
        biases[0] is not None,
    )


def require_runtime(device=None):
    k = kernel(torch.device("cuda") if device is None else device)
    if k is None:
        raise RuntimeError("no KF TriMul inference kernel is registered for this GPU")
    registry.require_runtime(k)


def release_workspace():
    """Release the exports' compiled callables between CI variants."""
    registry.release_workspace()


def metadata_supported(x, mask, parameters, biases):
    """Every check except the runtime: registered kernel, allow list, layout."""
    if not x.is_cuda or x.ndim != 4 or x.dtype != torch.bfloat16:
        return False
    if not registry.has_kernel(x.device, shapes.INFERENCE):
        return False
    b, n, n2, c = x.shape
    d = parameters[6].shape[1]
    present = [t is not None for t in biases]
    if any(present) and not all(present):
        return False
    capability = registry.capability(x.device)
    if n != n2 or not shapes.admits_shape(
        capability,
        shapes.INFERENCE,
        b,
        n,
        c,
        d,
        all(present),
        registry.device_memory(x.device),
        registry.device_product(x.device),
    ):
        return False
    if not tensor_contract(x, mask, parameters, biases):
        return False
    return _cell_kernel(x, parameters, biases) is not None  # owning sub-slot registered


def tensor_contract(x, mask, parameters, biases):
    """The KF export ABI's tensor contract (any mode; callers detach for training):
    BF16, contiguous, on x's device, not requiring grad under grad mode; a [B, N, N]
    mask of a MASK_DTYPES dtype; the module's parameter and bias widths."""
    b, n, _, c = x.shape
    d = parameters[6].shape[1]
    tensors = (x, *parameters, *biases)
    if any(
        t is not None
        and (
            t.dtype != torch.bfloat16
            or t.device != x.device
            or not t.is_contiguous()
            or (torch.is_grad_enabled() and t.requires_grad)
        )
        for t in tensors
    ):
        return False
    if mask is not None and (
        mask.shape != (b, n, n)
        or mask.dtype not in MASK_DTYPES
        or mask.device != x.device
        or (torch.is_grad_enabled() and mask.requires_grad)
    ):
        return False
    widths = ((c,), (c,), (2 * d, c), (2 * d, c), (d,), (d,), (c, d), (c, c))
    if any(t.shape != shape for t, shape in zip(parameters, widths)):
        return False
    return all(
        t is None or t.shape == (width,)
        for t, width in zip(biases, (2 * d, 2 * d, c, c))
    )


def supported(x, mask, parameters, biases):
    """Forced-mode check: admitted metadata; an unavailable kernel raises."""
    if not metadata_supported(x, mask, parameters, biases):
        return False
    if not registry.available(x.device, shapes.INFERENCE) or not registry.runtime_ready(
        _cell_kernel(x, parameters, biases)
    ):
        raise RuntimeError(registry.RUNTIME_ERROR)
    return True


def admits(x, mask, parameters, biases):
    """Auto-mode check: admitted metadata and an available kernel, never raises."""
    return (
        metadata_supported(x, mask, parameters, biases)
        and registry.available(x.device, shapes.INFERENCE)
        and registry.runtime_ready(_cell_kernel(x, parameters, biases))
    )


def region_over_limit(capability, mode, b, n, c, d, has_bias, index) -> bool:
    """(B, N) is over the size limit of the kernel of region ``index`` of its class (REQ-23):
    a region row may pass it (one row per class), and such a point takes cuEq 0.12, never
    another region. One expression (shapes.slot_over_int32), so one guard."""
    rows = shapes.slot_regions(capability, mode).get((c, d, bool(has_bias)), ())
    return index < len(rows) and bool(
        shapes.slot_over_int32(rows[index][5], b, n, c, d)
    )


def region_size_rules(capability, mode, b, n, c, d, has_bias, index) -> bool:
    """The size rules of a symbolic call in region ``index``, in the route's order: True when
    it takes cuEq 0.12. The region kernel's limit comes first; it implies the global numel
    rule (B * N * N * C, checked next) because its width is never below C, so a region has
    two symbolic graphs, inside and over the limit, whether a point is over max(C, 2D) only
    or over C too (!945 review, Lotfi item 3). route() and the CPU graph test both call this."""
    if region_over_limit(capability, mode, b, n, c, d, has_bias, index):
        return True
    return bool(b * n * n * c >= shapes.INT32_ELEMENTS)


def _admits_region(x, mask, parameters, biases, index):
    """``admits`` for a symbolic-shape call that the range guards placed in region
    ``index`` of its class (``_specialize_on_cell``): no lookup by (B, N) (the sizes are
    symbolic); the memory bound becomes one more guard; the product rules and the
    runtime of the region's kernel are folded at trace time (``_region_ready``)."""
    if not x.is_cuda or x.ndim != 4 or x.dtype != torch.bfloat16:
        return False
    present = [t is not None for t in biases]
    if any(present) and not all(present):
        return False
    if not tensor_contract(x, mask, parameters, biases):
        return False
    b, n = x.shape[0], x.shape[1]
    c, d = parameters[6].shape  # static weights (x's C may be symbolic: dynamic=True)
    capability = registry.capability(x.device)
    if not bool(
        shapes.fits_memory(
            shapes.INFERENCE, b, n, c, d, registry.device_memory(x.device)
        )
    ):
        return False
    # the region's kernel's own size limit: route() already checked it first
    # (region_size_rules); the same expression here adds no guard
    if region_over_limit(capability, shapes.INFERENCE, b, n, c, d, all(present), index):
        return False
    return _region_ready(
        x.device,
        capability,
        shapes.INFERENCE,
        c,
        d,
        all(present),
        index,
        registry.device_product(x.device),
    )


def shape_admitted(mode, b, n, c, d, device, has_bias=None) -> bool:
    """The auto route's admission of a BF16 call of this shape, from scalars.

    The public shape queries (``triangle_multiplicative_update_{inference,training}
    _shape_is_supported``) OR this into their answer, so a framework that asks before
    calling (RFD4 does, and falls back to its own formula on False) calls the op for
    every cell this route takes. Mirrors ``route``'s shape-side checks: a registered,
    available kernel for the mode; the allow list with the device's memory and product
    limits; the owning kernel's runtime; in training ``training_route.admits``'s
    deterministic-algorithms rule and the two-op owner's recorded layouts. The dtype
    and tensor contract stay with the op boundary. ``has_bias`` None (a caller that
    does not say) admits a cell listed with either bias layout; a call in the other
    layout then keeps the existing route.
    """
    if device.type != "cuda" or not registry.has_kernel(device, mode):
        return False
    if mode == shapes.TRAINING and torch.are_deterministic_algorithms_enabled():
        return False
    capability = registry.capability(device)
    memory = registry.device_memory(device)
    product = registry.device_product(device)
    for bias in (False, True) if has_bias is None else (bool(has_bias),):
        if not shapes.admits_shape(capability, mode, b, n, c, d, bias, memory, product):
            continue
        owner = registry.kernel_for_cell(device, mode, b, n, c, d, bias)
        if not registry.runtime_ready(owner):
            continue
        if mode == shapes.TRAINING:
            from . import two_op

            # fused owners need the slot's inference kernel on the same cell
            if owner.abi == two_op.ABI:
                if not two_op._has_layouts(owner.package, c, d, bias, b, n):
                    continue
            elif not shape_admitted(shapes.INFERENCE, b, n, c, d, device, bias):
                continue
        if registry.available(device, mode):
            return True
    return False


@torch.library.custom_op(
    "cuequivariance::trimul_kf_campaign", mutates_args=(), device_types="cuda"
)
def run(
    x: torch.Tensor,
    mask: torch.Tensor | None,
    norm_in_weight: torch.Tensor,
    norm_in_bias: torch.Tensor,
    p_in_weight: torch.Tensor,
    g_in_weight: torch.Tensor,
    norm_out_weight: torch.Tensor,
    norm_out_bias: torch.Tensor,
    p_out_weight: torch.Tensor,
    g_out_weight: torch.Tensor,
    p_in_bias: torch.Tensor | None,
    g_in_bias: torch.Tensor | None,
    p_out_bias: torch.Tensor | None,
    g_out_bias: torch.Tensor | None,
    outgoing: bool,
    eps: float,
    admitted: bool,
) -> torch.Tensor:
    """TriMul inference on the KF kernel registered for ``x``'s GPU (``cuequivariance::trimul_kf_campaign``).

    Reached from ``triangle_multiplicative_update`` for default-precision,
    grad-free calls (route switch ``CUEQ_TRIMUL_KF_CAMPAIGN``); not meant to be
    called directly.

    Args:
        x: pair representation ``[B, N, N, C]``, BF16, contiguous; (B, N) one of the
            slot's exact allow-listed cells for (C, D, has_bias) (``kf_trimul.shapes``).
        mask: ``[B, N, N]`` pair mask (BF16, FP16, FP32 or bool; converted to BF16)
            or None (all valid).
        norm_in_weight, norm_in_bias: input LayerNorm affine, ``[C]``.
        p_in_weight, g_in_weight: input projection / gate weights, ``[2D, C]``
            (rows ``[:D]`` = a, ``[D:]`` = b).
        norm_out_weight, norm_out_bias: output LayerNorm affine, ``[D]``.
        p_out_weight: output projection, ``[C, D]``; g_out_weight: output gate,
            ``[C, C]``.
        p_in_bias, g_in_bias (``[2D]``), p_out_bias, g_out_bias (``[C]``): all four
            projection biases, or all None.
        outgoing: True for the outgoing update, False for incoming.
        eps: LayerNorm epsilon.
        admitted: True when the caller already ran the auto-mode admission
            (``admits``): the input is not re-validated. False (forced mode,
            ``CUEQ_TRIMUL_KF_CAMPAIGN=force``): the input is validated here.

    Returns:
        A new ``[B, N, N, C]`` BF16 tensor: the TriMul update.

    Raises:
        ValueError: forced mode and the input is outside the slot's allow list,
            the wrong dtype / layout, or has only some biases (no fallback runs).
        RuntimeError: forced mode and the registered kernel is unavailable on this
            install (missing cubin image, or CuTe DSL runtime for a cute_dsl kernel).

    The kernel itself uses KF's destination-passing ABI (``kf_trimul.registry``):
    ``run(x, mask, <8 parameters>, <4 biases>, outgoing, has_bias, eps, output)``;
    this op allocates ``output``, supplies zero placeholders for a bias-free call
    and makes every input contiguous and 16-byte aligned.
    """
    parameters = (
        norm_in_weight,
        norm_in_bias,
        p_in_weight,
        g_in_weight,
        norm_out_weight,
        norm_out_bias,
        p_out_weight,
        g_out_weight,
    )
    biases = (p_in_bias, g_in_bias, p_out_bias, g_out_bias)
    # The auto route admitted this call already (``admits``); forced calls validate
    # here and raise instead of falling back.
    if not admitted and not supported(x, mask, parameters, biases):
        raise ValueError(
            "Forced KF TriMul does not support this input; no fallback was run. "
            "Requires a KF kernel registered for this GPU (kf_trimul.registry), "
            "contiguous BF16 tensors, all or no projection biases, and a "
            "(C, D, has_bias, B, N) cell on this slot's exact allow list "
            "(kf_trimul.shapes). Unset CUEQ_TRIMUL_KF_CAMPAIGN (or set it to auto) "
            "to fall back to the existing route, or set it to 0 before import to "
            "disable KF."
        )
    if admitted and not registry.has_images(
        _cell_kernel(x, parameters, biases),
        registry.capability(x.device),
        x.shape[0],
        x.shape[1],
        x.shape[-1],
        p_out_weight.shape[1],
        p_in_bias is not None,
        outgoing,
    ):
        # auto: a router region admitted a point whose image this install lacks (the
        # regions are checked against the image manifests, so this is a safety net):
        # cuEq 0.12 for this call, nothing launched
        return _v012(x, mask, parameters, biases, outgoing, eps)
    try:
        return launch(x, mask, parameters, biases, outgoing, eps)
    except aot_host.LaunchRefusedError:
        if not admitted:
            raise  # forced: never fall back
        # auto: the runtime refused a cooperative launch before any work ran (the
        # 128/128 B1 N128 grid cannot be co-resident here, e.g. fewer SMs under MPS;
        # !945 review, item 7): cuEq 0.12 for this call, the slot stays available
        return _v012(x, mask, parameters, biases, outgoing, eps)
    except aot_host.ImageLoadError as error:
        if not admitted:
            raise  # forced: never fall back
        # auto: the kernel's image does not load on this GPU (nothing was launched).
        # Decline the slot from now on (logged once) and run this call on the existing
        # route.
        registry.mark_unavailable(x.device, shapes.INFERENCE, str(error))
        return _existing_route(x, mask, parameters, biases, outgoing, eps)


def _existing_route(x, mask, parameters, biases, outgoing, eps):
    """This call on the public op's existing (cuEq 0.12) route: the public op again,
    whose KF hook now declines (``registry.available`` is False for the slot)."""
    # the module, not the package's re-exported function of the same name
    tmu = importlib.import_module(
        "cuequivariance_ops_torch.triangle_multiplicative_update"
    )

    weights = dict(zip(PARAMETER_NAMES + BIAS_NAMES, (*parameters, *biases)))
    with torch.no_grad():
        return tmu.triangle_multiplicative_update(
            x,
            "outgoing" if outgoing else "incoming",
            mask=mask,
            eps=eps,
            precision=None,
            **weights,
        )


def _v012(x, mask, parameters, biases, outgoing, eps):
    """This call on cuEq 0.12's dispatch directly (the public op's last step), without
    the KF hook: used inside the op, where re-entering the public op would route here
    again. Precision NONE, the public op's default (the hook passes only NONE and
    DEFAULT, which 0.12 treats alike for the BF16 calls KF takes)."""
    tmu = importlib.import_module(
        "cuequivariance_ops_torch.triangle_multiplicative_update"
    )
    niw, nib, piw, giw, now_, nob, pow_, gow = parameters
    pib, gib, pob, gob = biases
    with torch.no_grad():
        return tmu._tri_mul_update_dispatch(
            x,
            mask,
            niw,
            nib,
            piw,
            pib,
            giw,
            gib,
            now_,
            nob,
            pow_,
            pob,
            gow,
            gob,
            "outgoing" if outgoing else "incoming",
            eps,
            tmu.Precision.NONE.value,
        ).view(x.shape)


def _zero_biases(device, d2, c, dtype):
    """The bias-free kernels never read these, but the FFI wants ABI-shaped tensors.

    Allocated per call and never cached: a call during torch.compile
    mode="reduce-overhead" warm-up allocates from the CUDA-graph pool without
    capturing, so a cached placeholder would stay alive in the pool and fail the
    graph ("Detected 4 tensor(s) in the cudagraph pool not tracked as outputs").
    One zeroed buffer serves all four (read-only) placeholders.
    """
    zeros = torch.zeros(max(d2, c), dtype=dtype, device=device)
    return zeros[:d2], zeros[:d2], zeros[:c], zeros[:c]


# CUEQ_TRIMUL_KF_CAMPAIGN=force (module flag 1, tmu.KF_CAMPAIGN_FORCED): KF on every BF16
# grad-free call, raising when it cannot run one; non-BF16 and grad-enabled calls keep
# cuEq 0.12 even forced (bf16_call). "1"/"on" in the environment mean auto, not forced.
FORCED = 1


# (capability, C, D, has_bias) classes where cuEq 0.12.0 itself rounds FP32 inputs to
# BF16 under BF16 autocast, so a KF call (which rounds) matches it. Measured
# 2026-10-02 (stage2/round_probe.py: FP32 vs pre-rounded inputs under autocast, with a
# run-to-run control): on H100, B200 and B300, for C=D 128/256/512 and 384/256 with and
# without bias, inference and training, 0.12 reads FP32 everywhere (its LayerNorms
# normalise the FP32 pair; only the GEMM operands are rounded), so the table is empty
# and FP32 under autocast keeps the 0.12 route. The rule KF applies in 0.13 is simply:
# the pair AND the parameters BF16 (or FP32 inputs with precision="bfloat16", which the
# op rounds first). The AMP default, a BF16 pair with FP32 parameters, keeps 0.12 too,
# with or without autocast: that is the rule, not a 0.12 rounding argument (0.12's SM90
# owner itself takes FP32 parameters under BF16 autocast and rounds them). An
# FP32-input KF variant is BIO-1329.
AUTOCAST_FP32_ROUNDED_CLASSES: frozenset[tuple[tuple[int, int], int, int, bool]] = (
    frozenset()
)


def _autocast_state() -> tuple[bool, torch.dtype | None]:
    """(CUDA autocast enabled, its dtype): the one place the precision rule reads it."""
    if not torch.is_autocast_enabled():
        return False, None
    return True, torch.get_autocast_dtype("cuda")


def _fp32_rounded(device, c, d, has_bias) -> bool:
    """FP32 under BF16 autocast reaches KF on this class (``AUTOCAST_FP32_ROUNDED_CLASSES``;
    ``has_bias`` None: either layout)."""
    if not AUTOCAST_FP32_ROUNDED_CLASSES:
        return False
    capability = registry.capability(device)
    return any(
        (capability, int(c), int(d), bias) in AUTOCAST_FP32_ROUNDED_CLASSES
        for bias in ((False, True) if has_bias is None else (bool(has_bias),))
    )


def bf16_call(x, parameters, biases) -> bool:
    """The calls KF takes (option A, 0.13): the pair AND every parameter BF16 (with or
    without BF16 autocast; autocast at any other dtype declines), and FP32 tensors under
    BF16 autocast only for the classes in ``AUTOCAST_FP32_ROUNDED_CLASSES`` (none in
    0.13). A BF16 pair with FP32 parameters (the AMP default) keeps the existing route
    (BIO-1329). FP32 without autocast and FP16 keep the existing route; so do
    'ieee' / 'mxfp8' (the hook only passes precision None / 'default';
    precision='bfloat16' has already rounded the tensors to BF16, as 0.12 does).
    ``call_dtype_admitted`` is the same rule from metadata (the public queries)."""
    autocast, autocast_dtype = _autocast_state()
    if autocast and autocast_dtype != torch.bfloat16:
        return False
    tensors = [t for t in (x, *parameters, *biases) if t is not None]
    if all(t.dtype == torch.bfloat16 for t in tensors):
        return True
    if not autocast or any(
        t.dtype not in (torch.bfloat16, torch.float32) for t in tensors
    ):
        return False
    if not x.is_cuda or x.ndim != 4:
        return False
    return _fp32_rounded(
        x.device,
        x.shape[-1],
        parameters[6].shape[1],
        all(t is not None for t in biases),
    )


def call_dtype_admitted(device, c, d, dtype, has_bias=None) -> bool:
    """``bf16_call`` from metadata, under the current autocast state: would a call
    whose pair and parameters are ``dtype`` (after any ``precision="bfloat16"``
    rounding: pass BF16 then) pass the precision rule? BF16: yes, unless autocast is
    on at another dtype; FP32: only under BF16 autocast on an
    ``AUTOCAST_FP32_ROUNDED_CLASSES`` class (none in 0.13, so FP32 under autocast
    keeps cuEq 0.12); anything else: no. The public support queries AND this with
    the shape admission, so they never claim KF for a call the route declines."""
    autocast, autocast_dtype = _autocast_state()
    if autocast and autocast_dtype != torch.bfloat16:
        return False
    if dtype == torch.bfloat16:
        return True
    if dtype != torch.float32 or not autocast:
        return False
    return _fp32_rounded(device, c, d, has_bias)


def _bf16(t):
    """Round to BF16 as cuEq 0.12's load sites do (plain RNE ``.to``; differentiable)."""
    return t if t is None or t.dtype == torch.bfloat16 else t.to(torch.bfloat16)


def mask_spelling(mask):
    """cuEq 0.12's ``_owner_mask_spelling``: None stays None (all-ones in ``launch``),
    BF16 (or FP32 under BF16 autocast) as is, any other dtype rounded once to a
    contiguous BF16 mask."""
    if mask is None or mask.dtype == torch.bfloat16:
        return mask
    if mask.dtype == torch.float32 and torch.is_autocast_enabled():
        return mask
    return mask.to(dtype=torch.bfloat16, memory_format=torch.contiguous_format)


def _cell_listed(x, parameters, biases, mode) -> bool:
    """Metadata-only allow-list check (before any rounding copy is made)."""
    if not x.is_cuda or x.ndim != 4 or x.shape[1] != x.shape[2]:
        return False
    present = [t is not None for t in biases]
    if any(present) and not all(present):
        return False
    b, n, _, c = x.shape
    return shapes.admits_shape(
        registry.capability(x.device),
        mode,
        b,
        n,
        c,
        parameters[6].shape[1],
        all(present),
        registry.device_memory(x.device),
        registry.device_product(x.device),
    )


# Compiled-shape cap (default torch.compile, automatic dynamic shapes). Dynamo gives
# each allow-listed cell its own graph of the caller's frame (``_specialize_on_cell``);
# torch.compile allows ``torch._dynamo.config.recompile_limit`` graphs per frame (8 by
# default) and then runs the whole frame eagerly for new shapes (fullgraph=True:
# raises). cuEq 0.12 needs two graphs (the first, static one and one dynamic), so a
# process gives at most ``compile_cap()`` = recompile_limit - 2 symbolic-shape traces
# this per-cell treatment: one per distinct pinned cell, one per trace that serves a
# router region (per compile: a region can need more than one graph), and one per trace
# that kept 0.12 while still excluding the not-yet-pinned cells (whose graph those cells
# then miss). After that, symbolic traces specialise only on cells that already have a KF
# graph (pinned, or compiled with static shapes in the same frame) and serve every
# other shape on one dynamic 0.12 graph. Process-wide (the caller's frame is not
# visible here), so a frame whose 0.12 route needs those two graphs (a fixed batch
# with a variable length, under default, fullgraph or dynamic=True compiles) stays
# within the limit; ``dynamic=False`` compiles are static and never counted. The
# state is read and written only inside ``torch.compiler.assume_constant_result``
# helpers: Dynamo runs them at trace time and folds the result, with no guard on the
# state (a guard would fail every earlier graph on the next write) and no graph break
# (fullgraph=True); the one-time log is emitted there too.
_COMPILE_PINNED: dict[tuple, None] = {}  # cells specialised on the symbolic path
_COMPILE_REGIONS: dict[tuple, None] = {}  # regions with a KF graph (class, index)
# compile ids of pre-cap symbolic traces that did not pin a cell: kept 0.12, or served
# a region. A region can need more than one graph (a guard of the trace splits it, e.g.
# the 2**31-element rule in ``route``), so region graphs count per compile, not per
# region; a compile that does both counts once.
_COMPILE_TRACES: set = set()
_COMPILE_STATIC: dict = {}  # Dynamo frame id -> cells it compiled statically on KF
_COMPILE_CAP_LOGGED: list[bool] = []


def compile_cap() -> int:
    """Symbolic-shape traces that may pin a cell or exclude the listed cells:
    ``torch._dynamo.config.recompile_limit - 2`` (``cache_size_limit`` on older
    torch), read now."""
    config = torch._dynamo.config
    limit = getattr(config, "recompile_limit", None)
    if limit is None:
        limit = getattr(config, "cache_size_limit", 8)
    return max(0, int(limit) - 2)


def reset_compile_cap() -> None:
    """Forget the compiled-shape cap's state (tests; after ``torch._dynamo.reset()``)."""
    _COMPILE_PINNED.clear()
    _COMPILE_REGIONS.clear()
    _COMPILE_TRACES.clear()
    _COMPILE_STATIC.clear()
    _COMPILE_CAP_LOGGED.clear()


def _compile_id():
    """(frame id, compile count) of the running Dynamo compile, or None."""
    from torch._guards import CompileContext

    compile_id = CompileContext.current_compile_id()
    if compile_id is None:
        return None
    return (
        getattr(compile_id, "frame_id", None),
        getattr(compile_id, "frame_compile_id", None),
    )


@torch.compiler.assume_constant_result
def _compile_plan(capability, mode, c, d, has_bias, memory, product):
    """(open, points, region_points) for a symbolic-shape trace of class
    (C, D, has_bias).

    Open (under the cap): every allow-listed (B, N) point of the class; the trace pins
    the call's cell or excludes them all. Closed: only the points that already have a
    KF graph (pinned in this process, or compiled with static shapes in this frame).
    ``region_points`` (closed only): ``(B, N, region index)`` of the unlisted region
    points this frame compiled with static shapes on KF; the trace excludes them like
    the listed points, so a revisit keeps its KF graph.
    """
    points = tuple(
        (pb, pn)
        for pb, pn in shapes.allowed_classes(capability, mode, product).get(
            (c, d, has_bias), ()
        )
        if shapes.admits_shape(
            capability, mode, pb, pn, c, d, has_bias, memory, product
        )
    )
    cap = compile_cap()
    if len(_COMPILE_PINNED) + len(_COMPILE_TRACES) < cap:
        return True, points, ()
    if not _COMPILE_CAP_LOGGED:
        _COMPILE_CAP_LOGGED.append(True)
        _LOGGER.warning(
            "cuEquivariance KF TriMul: compiled-shape cap (%d) reached; further new "
            "shapes use the cuEq 0.12 route. For KF on more shapes under "
            "torch.compile, use dynamic=False and raise "
            "torch._dynamo.config.recompile_limit.",
            cap,
        )
    compile_id = _compile_id()
    static = _COMPILE_STATIC.get(compile_id[0] if compile_id else None, ())
    cls = (tuple(capability), mode, c, d, has_bias)
    listed = set(points)
    rows = shapes.slot_regions(capability, mode).get((c, d, has_bias), ())
    region_points = tuple(
        sorted(
            (pb, pn, index)
            for *key, pb, pn in static
            if tuple(key) == cls and (pb, pn) not in listed
            for index, (b0, b1, n0, n1, step, _) in enumerate(rows)
            if b0 <= pb <= b1 and n0 <= pn <= n1 and pn % step == 0
        )
    )
    return (
        False,
        tuple(
            p for p in points if (*cls, *p) in _COMPILE_PINNED or (*cls, *p) in static
        ),
        region_points,
    )


@torch.compiler.assume_constant_result
def _compile_regions(capability, mode, c, d, has_bias, open_):
    """The regions of class (C, D, has_bias) a symbolic-shape trace may match:
    ``((index, b_lo, b_hi, n_lo, n_hi, n_multiple), ...)`` (plain ints: Dynamo compares
    them with sizes; the owner stays behind ``_region_ready``). Open (under the cap):
    every region; closed: only the regions that already have a KF graph."""
    rows = shapes.slot_regions(capability, mode).get((c, d, has_bias), ())
    cls = (tuple(capability), mode, c, d, has_bias)
    return tuple(
        (index, *row[:5])
        for index, row in enumerate(rows)
        if open_ or (*cls, index) in _COMPILE_REGIONS
    )


@torch.compiler.assume_constant_result
def _shadowed_cells(capability, mode, c, d, has_bias):
    """The listed (B, N) points of class (C, D, has_bias) that lie inside a region row
    of another kernel but over that kernel's own size limit (``slot_over_int32``),
    sorted. The region graph cannot run them (``_admits_region`` sends them to 0.12)
    while eager runs the listing kernel, so a symbolic-shape trace matches them before
    the regions (``_specialize_on_cell``). Listed points that the region's kernel can
    run stay on the region graph (both kernels are validated there)."""
    rows = shapes.slot_regions(capability, mode).get((c, d, bool(has_bias)), ())
    kept = []
    for pb, pn in shapes.slot_cells(capability, mode).get((c, d, bool(has_bias)), {}):
        owner = shapes.cell_slot(capability, mode, pb, pn, c, d, has_bias)
        for b0, b1, n0, n1, step, region_owner in rows:
            if b0 <= pb <= b1 and n0 <= pn <= n1 and pn % step == 0:
                if region_owner != owner and shapes.slot_over_int32(
                    region_owner, pb, pn, c, d
                ):
                    kept.append((pb, pn))
                break
    return tuple(sorted(kept))


@torch.compiler.assume_constant_result
def _region_ready(device, capability, mode, c, d, has_bias, index, product) -> bool:
    """The kernel of region ``index`` of class (C, D, has_bias) may run here: the
    product rules for its slot, an available slot, and the kernel's runtime."""
    rows = shapes.slot_regions(capability, mode).get((c, d, has_bias), ())
    if index >= len(rows):
        return False
    slot_key = rows[index][5]
    return (
        shapes.product_allows_slot(capability, slot_key, (c, d, has_bias), product)
        and registry.available(device, mode)
        and registry.runtime_ready(registry.KERNELS.get(slot_key))
    )


@torch.compiler.assume_constant_result
def _compile_pin(capability, mode, c, d, has_bias, b, n) -> bool:
    """Record a cell specialised on the symbolic path (idempotent)."""
    _COMPILE_PINNED.setdefault((tuple(capability), mode, c, d, has_bias, b, n), None)
    return True


@torch.compiler.assume_constant_result
def _compile_region(capability, mode, c, d, has_bias, index) -> bool:
    """Record a trace that serves region ``index`` of its class: the region has a KF
    graph, and the trace counts toward the cap once per compile (not per region)."""
    _COMPILE_REGIONS.setdefault((tuple(capability), mode, c, d, has_bias, index), None)
    _COMPILE_TRACES.add(_compile_id() or object())
    return True


@torch.compiler.assume_constant_result
def _compile_declined() -> bool:
    """Record a pre-cap symbolic trace that kept 0.12 (once per compile)."""
    _COMPILE_TRACES.add(_compile_id() or object())
    return True


@torch.compiler.assume_constant_result
def _compile_static(capability, mode, c, d, has_bias, b, n) -> bool:
    """Record a cell this frame compiled with static shapes on KF (not capped)."""
    compile_id = _compile_id()
    _COMPILE_STATIC.setdefault(compile_id[0] if compile_id else None, set()).add(
        (tuple(capability), mode, c, d, has_bias, b, n)
    )
    return True


@torch.compiler.assume_constant_result
def _exporting() -> bool:
    """torch.export is tracing (strict or non-strict; also the ONNX exporter's capture).

    torch's own flag, read at trace time: torch 2.11's Dynamo folds
    ``torch.compiler.is_exporting()`` to True in every compile, which would turn KF
    off under torch.compile.
    """
    return bool(getattr(torch.compiler, "_is_exporting_flag", False))


CELL = "cell"  # _specialize_on_cell: specialised on an exact listed cell
REGION = "region"  # _specialize_on_cell: inside a router region (B, N symbolic)


def region_index(batch, length, regions):
    """The index of the first of ``regions`` (``_compile_regions`` rows) that holds
    (``batch``, ``length``), else None. Traceable: on symbolic sizes each comparison is
    one simple Dynamo guard (decision W.1), and B and N stay symbolic. B is compared
    first, and ``shapes.slot_regions`` puts the widest B range first: a later row's
    points then fail an earlier row at the same comparison (its B range lies outside
    the earlier one, or inside it with its N range outside), so the guards give one
    graph per region (the B200 regions with the Blackwell generalists, one row per
    class, 2026-11-09). Another guard can still split a region's graph (the
    2**31-element rule in ``route``, the kernel's size limit in ``_admits_region``):
    ``_compile_region`` counts each compile, not each region."""
    for index, b_lo, b_hi, n_lo, n_hi, step in regions:
        if (
            bool(batch >= b_lo)
            and bool(batch <= b_hi)
            and bool(length >= n_lo)
            and bool(length <= n_hi)
            and (step == 1 or bool(length % step == 0))
        ):
            return index
    return None


def _specialize_on_cell(x, mask, parameters, biases, mode):
    """Symbolic-shape calls (Dynamo marks a dimension dynamic after a size change).

    Returns None (keep 0.12), ``(CELL, None)`` (specialised on a listed cell) or
    ``(REGION, index)`` for the region of the class that holds the call (B and N stay
    symbolic; decision W.1).

    First the listed points inside a region row but over that row kernel's size limit
    (``_shadowed_cells``, one guard each): the cell runs its listing kernel, as in eager.
    Then the regions: the call's (B, N) is
    compared with each region's bounds of its class (``shapes.SLOT_REGIONS``); each bound
    is one simple guard, so one graph serves a whole region. Then the other listed
    points:

    Without this, KF would serve only the first shape of a compiled function: after a
    second shape every later call (allow-listed or not) ran 0.12 on the dynamic graph.
    Walks this class's allow-listed (B, N) points with plain integer comparisons; each
    ``bool(size == value)`` becomes one simple Dynamo guard (``==`` or ``!=`` on one
    size), never a large boolean formula (an OR over ~70 points stalled Dynamo's
    symbolic solver for the next compile):
    - a point matches: specialise B and N (one graph per allow-listed cell, compiled
      once, replayed after) and return ``(CELL, None)``: KF runs;
    - none matches: the "!=" guards keep every allow-listed cell off this dynamic graph
      (each gets its own KF graph when it arrives); return None: 0.12.
    Under the compiled-shape cap only (``compile_cap``). Past it, only cells
    that already have a KF graph are matched (one ``!=`` guard per such cell, B never
    specialised on its own) and every other shape shares one dynamic 0.12 graph.
    Dimensions the user marked dynamic (``torch._dynamo.mark_dynamic``) are never
    specialised: 0.12.
    """
    if not x.is_cuda or x.ndim != 4 or len(parameters) < 7:
        return None
    if any(
        getattr(t, "_dynamo_dynamic_indices", None) for t in (x, mask) if t is not None
    ):
        # torch._dynamo.mark_dynamic on the op's inputs: specialising would raise
        # ConstraintViolationError; keep the dynamic graph (0.12). Read off the
        # input tensor (a value guard); a mark on a model input upstream is not visible
        # here, so torch raises its own error there (use maybe_mark_dynamic)
        return None
    if not all(has_static_value(size) for t in parameters for size in t.shape):
        return None  # symbolic weights: no cell to name; 0.12
    present = [t is not None for t in biases]
    if any(present) and not all(present):
        return None
    batch, length, width, _ = x.shape
    # (C, D) from the static weights: plain ints (x's channel size may be symbolic
    # under dynamic=True; the cell's specialisation below fixes it)
    c, d = parameters[6].shape
    has_bias = all(present)
    device = x.device
    capability = registry.capability(device)
    open_, points, region_points = _compile_plan(
        capability,
        mode,
        c,
        d,
        has_bias,
        registry.device_memory(device),
        registry.device_product(device),
    )
    regions = _compile_regions(capability, mode, c, d, has_bias, open_)
    if not (points or regions or region_points) or not bool(length == width):
        return None
    # listed cells inside a region row but over the row kernel's own size limit first:
    # the region graph sends them to 0.12 (_admits_region) while eager runs the listing
    # kernel (!945 review, item 5; H100: 256/256 bias B4 N1024, B8 N768, B16 N512 and
    # 384/256 B16 N512). One guard per such cell (B != pb or N != pn); a match
    # specialises B and N on the listing kernel.
    shadowed = _shadowed_cells(capability, mode, c, d, has_bias)
    for pb, pn in points:
        if (pb, pn) not in shadowed:
            continue
        if bool((batch == pb) & (length == pn)):
            if open_:
                _compile_pin(capability, mode, c, d, has_bias, pb, pn)
            _specialize(x, mask)
            return CELL, None
    index = region_index(batch, length, regions)
    if index is not None:
        _compile_region(capability, mode, c, d, has_bias, index)
        return REGION, index
    if not (points or region_points):  # region_points: closed plans only
        if open_:
            _compile_declined()  # this graph excludes every region: counts
        return None
    if open_:
        by_batch: dict[int, list[int]] = {}
        for pb, pn in points:
            by_batch.setdefault(pb, []).append(pn)
        for pb, lengths in sorted(by_batch.items()):
            if not bool(batch == pb):  # guard: B != pb (excludes this whole row)
                continue
            for pn in lengths:  # B == pb here (guarded); N against this row's points
                if bool(length == pn):
                    _compile_pin(capability, mode, c, d, has_bias, pb, pn)
                    _specialize(x, mask)
                    return CELL, None
            break  # guards: B == pb and N != each of the row's points
        _compile_declined()  # this graph excludes every listed cell: counts
        return None
    for pb, pn in points:  # past the cap: cells with a KF graph only
        if bool((batch == pb) & (length == pn)):  # one guard: B != pb or N != pn
            _specialize(x, mask)
            return CELL, None
    for pb, pn, index in region_points:  # unlisted region points compiled statically
        if bool((batch == pb) & (length == pn)):
            _specialize(x, mask)
            return REGION, index
    return None


def _specialize(x, mask):
    for t in (x, mask):
        if t is not None:
            for size in t.shape:
                if not has_static_value(size):
                    int(size)  # specialise (Dynamo guard), traceable


def route(flag, x, mask, direction, eps, inputs, outputs, biases):
    """The public op's KF hook: the KF output, or None to keep the existing route.

    ``flag`` is ``CUEQ_TRIMUL_KF_CAMPAIGN`` (non-zero here). Only the calls in
    ``bf16_call`` reach KF; FP32 tensors under BF16 autocast (only for the classes
    where 0.12 rounds them too) are rounded to BF16 first, and the output is BF16
    like 0.12's (gradients of FP32 leaves come back FP32 through the rounding). Grad-enabled
    calls go to the training route (``training_route``: auto admission only,
    never forced). Routing is by mode: a grad-enabled call needs a registered
    training kernel and the training list, a no-grad call an inference kernel and
    the inference list; otherwise the existing route runs.
    """
    if _exporting():
        # torch.export, strict or not (also the ONNX exporter's capture): exported
        # programs keep the 0.12 route, whose op ONNX and TensorRT translate
        return None
    parameters = (*inputs, *outputs)
    tensors = (x, mask, *parameters, *biases)
    training = torch.is_grad_enabled() and any(
        t.requires_grad for t in tensors if t is not None
    )
    mode = shapes.TRAINING if training else shapes.INFERENCE
    # routing by mode: a grad-enabled call needs a training kernel, a no-grad call an
    # inference kernel (training kernels never change inference routing). Checked
    # before any symbolic-shape specialisation, like the dtype policy: a GPU, mode or
    # dtype KF never serves must not specialise (or recompile) the caller's graph.
    if not registry.has_kernel(x.device, mode):
        return None
    if not bf16_call(x, parameters, biases):
        return None  # policy, even forced: only 0.12's BF16 calls reach KF
    static = all(has_static_value(size) for t in (x, *parameters) for size in t.shape)
    region = None  # symbolic call inside a region (its index in the class)
    if not static and not torch.compiler.is_dynamo_compiling():
        # symbolic sizes outside Dynamo (a FakeTensorMode / make_fx symbolic trace):
        # no cell to name, and none may reach the allow list's dict lookups; 0.12
        return None
    if not static:
        # symbolic shapes (default torch.compile after a shape change: automatic dynamic
        # shapes): specialise on an allow-listed cell, else keep 0.12 with guards that keep
        # every allow-listed cell off this graph (_specialize_on_cell; capped)
        if (training or flag != FORCED) and not registry.available(x.device, mode):
            return None  # auto: an unavailable kernel never specialises
        specialised = _specialize_on_cell(x, mask, parameters, biases, mode)
        if specialised is None:
            return None
        kind, index = specialised
        if kind == REGION:
            region = index  # the class's region index; B and N stay symbolic
            # the region's size rules first, its kernel's limit before the numel rule
            # below (one guard for both: two graphs per region, not three)
            c, d = parameters[6].shape
            if region_size_rules(
                registry.capability(x.device),
                mode,
                x.shape[0],
                x.shape[1],
                c,
                d,
                all(t is not None for t in biases),
                region,
            ):
                return None
    if any(
        t is not None and t.numel() >= shapes.INT32_ELEMENTS for t in (x, mask, *biases)
    ):
        return (
            None  # global 64-bit rule: any input / output of >= 2**31 elements -> 0.12
        )
    if (
        (training or flag != FORCED)
        and region is None
        and not _cell_listed(x, parameters, biases, mode)
    ):
        return None
    mask = mask_spelling(mask)
    x = _bf16(x)
    parameters = tuple(_bf16(t) for t in parameters)
    biases = tuple(_bf16(t) for t in biases)
    if training:
        # Grad-enabled: the public training route (never forced; auto admission).
        from . import training_route

        if training_route.admits(x, mask, parameters, biases):
            if static and torch.compiler.is_compiling():
                _record_static(x, parameters, biases, mode)
            return training_route.run(
                x, mask, parameters, biases, direction == "outgoing", eps
            )
        return None
    if flag != FORCED and not (
        admits(x, mask, parameters, biases)
        if region is None
        else _admits_region(x, mask, parameters, biases, region)
    ):
        return None
    if static and torch.compiler.is_compiling():
        _record_static(x, parameters, biases, mode)
    return run(
        x,
        mask,
        *parameters,
        *biases,
        direction == "outgoing",
        eps,
        flag != FORCED,  # auto: admitted above; forced: validate
    )


def _record_static(x, parameters, biases, mode):
    """A static-shape compile of a KF cell: remembered for this frame (not capped), so
    the frame's dynamic 0.12 graph past the cap keeps excluding it."""
    b, n, _, c = x.shape
    _compile_static(
        registry.capability(x.device),
        mode,
        c,
        parameters[6].shape[1],
        biases[0] is not None,
        b,
        n,
    )


def launch(x, mask, parameters, biases, outgoing, eps):
    """Run the registered export on an input the caller has already admitted.

    No admission check: the public route (auto: ``admits``; forced: ``supported``)
    and the CI gap probe (deliberately outside the allow list) call this.
    """
    export = registry.entry(_cell_kernel(x, parameters, biases))
    with torch.cuda.device(x.device), torch.no_grad():
        if mask is None:
            mask = torch.ones(x.shape[:-1], dtype=x.dtype, device=x.device)
        elif mask.dtype != torch.bfloat16 or not mask.is_contiguous():
            mask = mask.to(dtype=torch.bfloat16, memory_format=torch.contiguous_format)
        has_bias = biases[0] is not None
        if not has_bias:
            biases = _zero_biases(
                x.device, parameters[2].shape[0], x.shape[-1], x.dtype
            )
        # Every input contiguous (a no-op for the contiguous tensors admission requires),
        # then 16-byte aligned: contiguous sliced views can still violate the ABI.
        inputs = tuple(t.contiguous() for t in (x, mask, *parameters, *biases))
        inputs = tuple(t if t.data_ptr() % 16 == 0 else t.clone() for t in inputs)
        output = torch.empty_like(x)
        export.run(*inputs, bool(outgoing), has_bias, float(eps), output)
        return output


@run.register_fake
def _fake(
    x,
    mask,
    norm_in_weight,
    norm_in_bias,
    p_in_weight,
    g_in_weight,
    norm_out_weight,
    norm_out_bias,
    p_out_weight,
    g_out_weight,
    p_in_bias,
    g_in_bias,
    p_out_bias,
    g_out_bias,
    outgoing,
    eps,
    admitted,
):
    return torch.empty_like(x)
