# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Blackwell no-grad TriMul output tail: one fused dual BF16 GEMM per compute capability.

``out = sigmoid(x0 @ gate_weight.T + gate_bias) * (x1 @ update_weight.T + update_bias)``
with ``x0`` the LayerNorm-1 pair activation ``[B, S, S, 384]`` and ``x1`` the
LayerNorm-2 contraction ``[B, S, S, 256]``. Each physical owner is an embedded
CuTeDSL CUBIN launched from C++ (``cpp/trimul_cutedsl/output_tail_sm100`` for
compute capabilities (10, 0) and (10, 3), one sm_100a / sm_103a image each from the
same source, ``output_tail_sm120`` for (12, 0)); all round the two
GEMM outputs to BF16 exactly like the reference, keep the sigmoid and the product in
FP32 and store BF16 once, replacing the two BF16 GEMMs plus the fused sigmoid/product
kernel of the compiler-visible tail.

Admission is metadata-only and closed-form: an exact ``(major, minor)`` owner, pair
width 384, hidden width 256, ``B * S * S`` a multiple of the owner's row tile, at least
its row floor and below ``2**31`` rows (the 32-bit row index); the owners' per-row
cost is flat above the floor, measured from B1/S128 to B1/S4096 (16.8 M rows). Both
images address their operands with 32-bit element offsets, so one LAUNCH covers at
most ``(2**31 - 1) // 384`` rows: the op launches larger cells in row chunks (the
kernels are row-flat: every row's output depends on that row of x0/x1 only, so a
chunked launch is exact). Everything else fails closed to the compiler-visible tail. Inference only: no
autograd formula is registered and the route refuses grad-enabled calls.
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple, Optional

import torch

from cuequivariance_ops_torch.utils import get_cuda_device_capability

from .trimul_cutedsl_torch import _aligned_operand, _library
from .trimul_cutedsl_torch import (
    extension_available as _common_extension_available,
)

_PAIR_WIDTH = 384
_HIDDEN = 256
_BATCH_MIN = 1
# S64 measured with the owners forced below the former S >= 128 floor, compiled public op
# vs the compiled reference: B200 job 4178046 1.64-1.90x from B64 to B2048 (SM100 tail +
# projection), RTX PRO 6000 SE job 4178048 1.80-1.88x from B64 to B2048 (SM120 tail +
# projection); the per-owner rows floors stay.
_SEQUENCE_MIN = 64
# Largest flattened row count ONE launch may address: both images compute their global
# element offsets in 32-bit arithmetic, so every (row, feature) offset of the widest
# [rows, 384] operand must stay below 2**31 per launch (the SM100 image faulted with an
# illegal address at B8/S1024, B200 job 4158612, when launched once). Rounded down to a
# multiple of both row tiles (128 and 64): 5,592,320 rows per launch.
_LAUNCH_ROWS_MAX = ((2**31 - 1) // _PAIR_WIDTH) // 128 * 128
# The cell itself is bounded by the 32-bit row index only (rows < 2**31); the pair
# tensors, not the kernels, bound a cell on a board.
_ROWS_CEILING = 2**31 - 1


def row_chunks(rows: int, rows_multiple: int, rows_floor: int) -> list[tuple[int, int]]:
    """Split ``rows`` into the fewest equal-ish launches of at most ``_LAUNCH_ROWS_MAX`` rows.

    Every chunk is a multiple of ``rows_multiple`` and at least ``rows_floor`` (the SM100
    epilogue prologue reads tile 48); the chunks tile ``rows`` exactly. One launch below
    the per-launch bound (every cell up to B2/S1536 or B1/S2048); B2/S2048 and B1/S3072
    take two, B1/S4096 four.
    """
    if rows <= _LAUNCH_ROWS_MAX:
        return [(0, rows)]
    count = -(-rows // _LAUNCH_ROWS_MAX)
    per = -(-(-(-rows // count)) // rows_multiple) * rows_multiple
    chunks, start = [], 0
    while start < rows:
        size = min(per, rows - start)
        chunks.append((start, size))
        start += size
    if len(chunks) > 1 and chunks[-1][1] < rows_floor:
        start_prev, size_prev = chunks[-2]
        chunks[-2:] = [(start_prev, size_prev + chunks[-1][1])]
    return chunks


class _Owner(NamedTuple):
    """One embedded physical owner, its kernel row contract and its measured envelope."""

    family: str  # submodule of the trimul_cutedsl extension
    rows_multiple: int  # the kernel walks whole row tiles of this size
    rows_floor: int  # kernel-level floor (SM100: the epilogue prologue reads tile 48)
    # Measured complete-operator envelope (compiled public op vs compiled native, MIN
    # of rounds, locked clocks; MR report section 4): below ``perf_rows_floor`` the
    # composed graph loses to Inductor's fused native graph.
    perf_rows_floor: int
    # Smallest batch the composed operator wins at. SM120 carried ``batch_min=2``
    # while this tail was its only owner: at B == 1 the compiled-reference
    # projection stage fed ``bmm`` a permuted view whose strided copy Inductor
    # cannot fuse, and the composed graph paid that copy twice (0.73-1.01x at B1,
    # job 4158613). The (12, 0) Triton projection owner
    # (``trimul_sm120_projection_triton``) writes the contraction operands
    # feature-major itself, so no such copy exists inside an owned cell and B == 1
    # is admitted under the same row floor as every other batch: RTX PRO 6000 SE
    # job 4170257, RFD4 E2E B1/S256 0.90x -> 1.29x, B1/S512 0.92x -> 1.40x,
    # B1/S1024 0.77x -> 1.40x over native (operator 1.65-1.86x), peak memory
    # below native at every cell.
    batch_min: int


_OWNERS = {
    # B200 job 4158612: 0.71-0.87x below 2**17 rows, 1.24-3.59x from 131 072 rows.
    (10, 0): _Owner(
        "output_tail_sm100",
        rows_multiple=128,
        rows_floor=49 * 128,
        perf_rows_floor=1 << 17,
        batch_min=1,
    ),
    # (10, 3): the same family from the same source, compiled as its own sm_103a image
    # (the registry of ``output_tail_sm100`` carries one image per exact SM); kernel
    # contract identical (128-row tiles, 49-tile prologue read). Envelope measured on
    # a 148-SM (10, 3) board at 1830 MHz (job 4171943, owners forced, complete
    # operator vs the compiled reference formula, MIN of rounds): 0.75x at 65 536 rows
    # (B1/S256), 1.17-1.19x at 131 072 rows (B8/S128, B2/S256), 1.28x at B1/S384,
    # 1.43-1.52x from 262 144 rows (hero B4/S384 1.50x) -- the (10, 0) floor transfers.
    (10, 3): _Owner(
        "output_tail_sm100",
        rows_multiple=128,
        rows_floor=49 * 128,
        perf_rows_floor=1 << 17,
        batch_min=1,
    ),
    # RTX PRO 6000 job 4158613: 1.10x at B2/S128 (32 768 rows), 1.15-1.24x above;
    # B == 1 admitted from 2**15 rows (B1/S256) with the projection owner (job 4170257).
    (12, 0): _Owner(
        "output_tail_sm120",
        rows_multiple=64,
        rows_floor=64,
        perf_rows_floor=1 << 15,
        batch_min=1,
    ),
}


def owner_for_capability(capability: Optional[tuple[int, int]]) -> Optional[_Owner]:
    """Return the physical owner of an exact ``(major, minor)`` capability, if any."""
    return _OWNERS.get(capability) if capability is not None else None


@lru_cache(maxsize=8)
@torch.compiler.assume_constant_result
def device_capability(device: torch.device | int) -> Optional[tuple[int, int]]:
    """Exact capability of ``device`` when an owner exists for it, else ``None``.

    Compute capability is immutable per device index, so the answer is a trace-time
    constant. Never widened to a major version: (10, 0) and (10, 3) each own an image
    of their own; (10, 7) and every other member of the family has none here.
    """
    capability = get_cuda_device_capability(device)
    return capability if capability in _OWNERS else None


def cell_supported(
    batch: int,
    sequence: int,
    pair_width: int,
    c_hidden: int,
    capability: Optional[tuple[int, int]],
) -> bool:
    """Closed-form admission of one square pair cell to the output tail.

    ``pair_width == 384 and c_hidden == 256``, ``S >= 64``, ``B >= owner.batch_min``,
    and ``rows = B * S * S`` a multiple of the owner's row tile, at least
    ``max(owner.rows_floor, owner.perf_rows_floor)`` and below ``2**31`` (32-bit row
    index; launches above 5,592,320 rows are chunked). NECESSARY, NOT SUFFICIENT:
    dtype, layout, device, grad-mode and extension guards apply at the call site.
    """
    owner = owner_for_capability(capability)
    if owner is None:
        return False
    if any(type(value) is not int for value in (batch, sequence, pair_width, c_hidden)):
        return False
    if pair_width != _PAIR_WIDTH or c_hidden != _HIDDEN:
        return False
    if batch < max(_BATCH_MIN, owner.batch_min) or sequence < _SEQUENCE_MIN:
        return False
    rows = batch * sequence * sequence
    if rows > _ROWS_CEILING:
        return False
    return rows % owner.rows_multiple == 0 and rows >= max(
        owner.rows_floor, owner.perf_rows_floor
    )


@lru_cache(maxsize=4)
@torch.compiler.assume_constant_result
def family_available(family: str) -> bool:
    """Whether the extension carries this embedded family."""
    if not _common_extension_available(family):
        return False
    try:
        return hasattr(getattr(_library(), family), "launch")
    except (AttributeError, ImportError, RuntimeError):
        return False


@torch.compiler.assume_constant_result
def family_available_uncached(family: str) -> bool:
    """Probe an embedded family without populating route caches."""
    try:
        return hasattr(getattr(_library(), family), "launch")
    except (AttributeError, ImportError, OSError, RuntimeError):
        return False


@torch.compiler.assume_constant_result
def owner_available(capability: Optional[tuple[int, int]]) -> bool:
    """Whether an embedded owner for this exact capability is installed."""
    owner = owner_for_capability(capability)
    if owner is None or not family_available(owner.family):
        return False
    try:
        family = getattr(_library(), owner.family)
        return bool(family.image_available(10 * capability[0] + capability[1]))
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError):
        return False


def _validate_inputs(
    x0: torch.Tensor,
    x1: torch.Tensor,
    gate_weight: torch.Tensor,
    update_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    update_bias: torch.Tensor,
) -> None:
    """Validate the real/fake ABI before pointer work, preserving symbolic dimensions."""
    if x0.ndim != 4 or x1.ndim != 4:
        raise ValueError("x0 and x1 must be rank-4 [B,S,S,K]")
    for name, tensor, rank in (
        ("gate_weight", gate_weight, 2),
        ("update_weight", update_weight, 2),
        ("gate_bias", gate_bias, 1),
        ("update_bias", update_bias, 1),
    ):
        if tensor.ndim != rank:
            raise ValueError(f"{name} must be rank-{rank}")
    checks = (
        (x0.shape[0] >= _BATCH_MIN, f"batch must be >= {_BATCH_MIN}"),
        (x0.shape[1] >= _SEQUENCE_MIN, f"sequence must be >= {_SEQUENCE_MIN}"),
        (x0.shape[1] == x0.shape[2], "x0 pair axes must be square"),
        (
            x0.shape[0] * x0.shape[1] * x0.shape[2] <= _ROWS_CEILING,
            f"flattened rows must be <= {_ROWS_CEILING} (32-bit row index)",
        ),
        (x0.shape[3] == _PAIR_WIDTH, f"x0 trailing dimension must be {_PAIR_WIDTH}"),
        (x1.shape[0] == x0.shape[0], "x1 batch must match x0"),
        (x1.shape[1] == x0.shape[1], "x1 first pair axis must match x0"),
        (x1.shape[2] == x0.shape[2], "x1 second pair axis must match x0"),
        (x1.shape[3] == _HIDDEN, f"x1 trailing dimension must be {_HIDDEN}"),
        (
            gate_weight.shape[0] == _PAIR_WIDTH,
            "gate_weight output dimension must be 384",
        ),
        (
            gate_weight.shape[1] == _PAIR_WIDTH,
            "gate_weight input dimension must be 384",
        ),
        (
            update_weight.shape[0] == _PAIR_WIDTH,
            "update_weight output dimension must be 384",
        ),
        (
            update_weight.shape[1] == _HIDDEN,
            "update_weight input dimension must be 256",
        ),
        (gate_bias.shape[0] == _PAIR_WIDTH, "gate_bias dimension must be 384"),
        (update_bias.shape[0] == _PAIR_WIDTH, "update_bias dimension must be 384"),
    )
    for condition, message in checks:
        torch._check(condition, lambda message=message: message)
    tensors = (x0, x1, gate_weight, update_weight, gate_bias, update_bias)
    if any(tensor.dtype != torch.bfloat16 for tensor in tensors):
        raise TypeError("output tail operands must all be bfloat16")
    if any(tensor.device != x0.device for tensor in tensors):
        raise ValueError("output tail operands must share one device")
    if any(not tensor.is_contiguous() for tensor in tensors):
        raise ValueError("output tail operands must be contiguous")


@torch.library.custom_op(
    "cuequivariance::trimul_output_tail_blackwell",
    mutates_args=(),
    device_types="cuda",
)
def _output_tail(
    x0: torch.Tensor,
    x1: torch.Tensor,
    gate_weight: torch.Tensor,
    update_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    update_bias: torch.Tensor,
) -> torch.Tensor:
    if torch.is_grad_enabled():
        raise RuntimeError("Blackwell output tail is no-grad only")
    capability = device_capability(x0.device)
    owner = owner_for_capability(capability)
    if (
        owner is None
        or x0.ndim != 4
        or x0.shape[1] != x0.shape[2]
        or x0.shape[3] != _PAIR_WIDTH
        or tuple(x1.shape) != (*x0.shape[:-1], _HIDDEN)
        or not cell_supported(
            int(x0.shape[0]), int(x0.shape[1]), _PAIR_WIDTH, _HIDDEN, capability
        )
    ):
        raise ValueError(
            "Blackwell output tail requires an exact (10, 0), (10, 3) or (12, 0) device and "
            "x0 [B,S,S,384] / x1 [B,S,S,256] inside its closed-form cell contract"
        )
    _validate_inputs(x0, x1, gate_weight, update_weight, gate_bias, update_bias)
    if not owner_available(capability):
        raise RuntimeError(f"embedded owner for {capability} is not in this build")
    tensors = (x0, x1, gate_weight, update_weight, gate_bias, update_bias)
    x0, x1, gate_weight, update_weight, gate_bias, update_bias = (
        _aligned_operand(tensor) for tensor in tensors
    )
    rows = x0.shape[0] * x0.shape[1] * x0.shape[2]
    out = torch.empty(x0.shape, dtype=torch.bfloat16, device=x0.device)
    family = getattr(_library(), owner.family)
    stream = torch.cuda.current_stream(x0.device).cuda_stream
    with torch.cuda.device(x0.device):
        # One launch per <= _LAUNCH_ROWS_MAX rows: the kernels index each [rows, K] operand
        # with 32-bit element offsets, and every row's output depends on that row only.
        for start, size in row_chunks(int(rows), owner.rows_multiple, owner.rows_floor):
            params = family.LaunchParams()
            params.x0 = x0.data_ptr() + start * _PAIR_WIDTH * x0.element_size()
            params.x1 = x1.data_ptr() + start * _HIDDEN * x1.element_size()
            params.gate_weight = gate_weight.data_ptr()
            params.update_weight = update_weight.data_ptr()
            params.gate_bias = gate_bias.data_ptr()
            params.update_bias = update_bias.data_ptr()
            params.out = out.data_ptr() + start * _PAIR_WIDTH * out.element_size()
            params.rows = int(size)
            params.stream = stream
            family.launch(params)
    return out


@torch.library.register_fake("cuequivariance::trimul_output_tail_blackwell")
def _output_tail_fake(
    x0: torch.Tensor,
    x1: torch.Tensor,
    gate_weight: torch.Tensor,
    update_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    update_bias: torch.Tensor,
) -> torch.Tensor:
    _validate_inputs(x0, x1, gate_weight, update_weight, gate_bias, update_bias)
    return x0.new_empty(x0.shape)


_OP = torch.ops.cuequivariance.trimul_output_tail_blackwell.default  # bound at import


def route_supported(
    x0: torch.Tensor,
    x1: torch.Tensor,
    gate_weight: torch.Tensor,
    update_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    update_bias: torch.Tensor,
) -> bool:
    """Metadata-only, fail-closed admission of the Blackwell output tail.

    Shapes, dtypes, devices and contiguity only: never inspects data pointers or
    launches, so it is safe under Dynamo tracing (guarded constants). Parameters may
    still be FP32 under BF16 autocast; the caller casts them.
    """
    if torch.is_grad_enabled():
        return False
    if x0.device.type != "cuda" or x0.ndim != 4 or x1.ndim != 4:
        return False
    if not all(type(dimension) is int for dimension in (*x0.shape, *x1.shape)):
        return False
    capability = device_capability(x0.device)
    owner = owner_for_capability(capability)
    if owner is None or not owner_available(capability):
        return False
    batch, sequence = int(x0.shape[0]), int(x0.shape[1])
    if (
        x0.shape[2] != sequence
        or x0.shape[3] != _PAIR_WIDTH
        or tuple(x1.shape) != (batch, sequence, sequence, _HIDDEN)
        or not cell_supported(batch, sequence, _PAIR_WIDTH, _HIDDEN, capability)
    ):
        return False
    if x0.dtype != torch.bfloat16 or x1.dtype != torch.bfloat16:
        return False
    if not (x0.is_contiguous() and x1.is_contiguous()) or x1.device != x0.device:
        return False
    parameters = (
        (gate_weight, (_PAIR_WIDTH, _PAIR_WIDTH)),
        (update_weight, (_PAIR_WIDTH, _HIDDEN)),
        (gate_bias, (_PAIR_WIDTH,)),
        (update_bias, (_PAIR_WIDTH,)),
    )
    return all(
        tensor is not None
        and tensor.shape == shape
        and tensor.device == x0.device
        and tensor.dtype in (torch.bfloat16, torch.float32)
        and tensor.is_contiguous()
        for tensor, shape in parameters
    )


def trimul_output_tail_blackwell(
    x0: torch.Tensor,
    x1: torch.Tensor,
    gate_weight: torch.Tensor,
    update_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    update_bias: torch.Tensor,
) -> torch.Tensor:
    """Fused Blackwell no-grad output tail; callers must satisfy :func:`route_supported`."""
    return _OP(x0, x1, gate_weight, update_weight, gate_bias, update_bias)


__all__ = [
    "cell_supported",
    "row_chunks",
    "device_capability",
    "family_available",
    "family_available_uncached",
    "owner_available",
    "owner_for_capability",
    "route_supported",
    "trimul_output_tail_blackwell",
]
