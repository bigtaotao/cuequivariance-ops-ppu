# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Kernel Factory APB inference block for compute capabilities (10, 0) / (10, 3), as the
masked-cache handoff.

The block (pair-update finalizer of trunk layer ``i`` fused with the whole
attention-pair-bias of layer ``i + 1``) is split along the repository's public
two-call handoff so RFD4 needs no rewire:

* the PRODUCER behind ``pair_update_finalize_masked_attention_bias`` writes the
  exact FP32 masked residual update and the next layer's head-major BF16 bias
  cache ``[B, H, N, N]`` (key penalty included) in one launch;
* the CONSUMER behind ``attention_pair_bias_masked_cache`` runs single RMSNorm
  -> merged QKV|gate GEMM -> q/k RMSNorm + head-major repack -> flash attention
  with the additive cache and the sigmoid gate -> output projection in five
  PDL-chained launches.

The physical kernels are six embedded CUBINs per exact SM (sm_100a for (10, 0),
sm_103a for (10, 3)) launched from C++ through
the CUDA driver (``ops.trimul_cutedsl.apb_block_sm100``): no CuTeDSL or tvm-ffi
at runtime. Admission is fail-closed and SM-first: the extension must carry the
family, the device must report exactly ``(10, 0)`` or ``(10, 3)``, the shape must satisfy the
structural contract (RMSNorm, ``C=768``, ``D_z=384``, ``H=12``, ``DH=64``,
``N % 64 == 0``, Int32 index space) and lie inside the measured evidence
envelope (``_apb_route_policy._sm100_apb_block_kf_admits``). Everything else
stays on the existing routes.

Dtype contract. The GEMM weights are consumed as BF16 and the norm weights and
biases as FP32. Callers passing FP32 dense weights (the RFD4 parameter storage)
get the same round-to-nearest-even BF16 cast that CUDA autocast applies to
``F.linear`` on the native path, expressed as ordinary tensor ops outside the
custom op so the compiler sees them; BF16 inference copies (RFD4's
``prepare_cueq_inference`` packs) pass through untouched. Nothing is narrowed
silently: FP32 norm weights stay FP32, BF16 norm weights and biases are widened
exactly. The consumer's scratch belongs to the invocation: one ``torch.empty``
per call from the caching allocator on the current stream, so two calls of the
same shape released on two streams never share writable storage (audit finding
KC784-1: a cache keyed on ``(device, B, N)`` corrupted 5/5 two-stream trials on
B200, job 4175836, max abs error 0.875), and inside CUDA-graph capture the
allocation lands in the graph's private pool and replays at a fixed address.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

import torch
import torch.nn.functional as F

from cuequivariance_ops_torch._apb_route_policy import _sm100_apb_block_kf_admits
from cuequivariance_ops_torch.trimul_cutedsl_torch import _aligned_operand, _library
from cuequivariance_ops_torch.trimul_cutedsl_torch import (
    extension_available as _common_extension_available,
)
from cuequivariance_ops_torch.utils import get_cuda_device_capability

_CHANNELS = 768
_PAIR_DIM = 384
_HEADS = 12
_HEAD_DIM = 64
_EPS = 1.0e-5
_INF = 1.0e6
# Exactly the capabilities the embedded registry carries images for: (10, 0) as
# sm_100a and (10, 3) as sm_103a, six kernels each. Never widened to the major
# version: (10, 7) and other family members have no images here.
TARGET_CAPABILITIES = frozenset({(10, 0), (10, 3)})
_TARGET_SMS = tuple(sorted(10 * major + minor for major, minor in TARGET_CAPABILITIES))
_SEQUENCE_MULTIPLE = 64
# Every kernel indexes its operands in Int32 element offsets.
_INDEX_LIMIT = 2**31 - 1


def _family():
    return _library().apb_block_sm100


@lru_cache(maxsize=1)
@torch.compiler.assume_constant_result
def _extension_available() -> bool:
    if not _common_extension_available("apb_block_sm100"):
        return False
    try:
        family = _family()
        return hasattr(family, "launch_producer") and any(
            bool(family.images_available(sm)) for sm in _TARGET_SMS
        )
    except (AttributeError, ImportError, RuntimeError):
        return False


def extension_available() -> bool:
    """Return whether the embedded SM100 KF APB block launchers are installed."""
    return _extension_available()


@lru_cache(maxsize=8)
@torch.compiler.assume_constant_result
def sm100_device_compatible(device: torch.device | int) -> bool:
    """Whether ``device`` reports exactly a capability with embedded images of its own.

    Exact ``(major, minor)`` membership, and the build must carry every image of that
    SM (``images_available``); a family member without images fails closed.
    """
    capability = get_cuda_device_capability(device)
    if capability not in TARGET_CAPABILITIES:
        return False
    try:
        return bool(_family().images_available(10 * capability[0] + capability[1]))
    except (AttributeError, ImportError, RuntimeError):
        return False


def shape_supported(batch: int, sequence: int) -> bool:
    """Closed-form structural contract of the kernels on ``(B, N)`` alone.

    The pair CTA owns 64 keys and the attention tile is 64 wide, so ``N`` is a
    positive multiple of 64; the Int32 element offsets of the pair tensors
    (``B * N * N * 384``) and of the bias cache (``B * 12 * N * N``) must fit.
    """
    if batch < 1 or sequence < _SEQUENCE_MULTIPLE or sequence % _SEQUENCE_MULTIPLE:
        return False
    rows = batch * sequence * sequence
    return rows * _PAIR_DIM <= _INDEX_LIMIT and rows * _HEADS <= _INDEX_LIMIT


def _tensor_ok(tensor, shape, dtypes, device) -> bool:
    return (
        tuple(tensor.shape) == shape
        and tensor.dtype in dtypes
        and tensor.device == device
        and tensor.is_contiguous()
    )


def producer_contract(
    pair_repr: torch.Tensor,
    transition: torch.Tensor,
    mask: torch.Tensor,
    w_ln_z: torch.Tensor,
    w_proj_z: torch.Tensor,
    b_proj_z: Optional[torch.Tensor],
    eps: float,
    inf: float,
) -> bool:
    """Metadata-only contract of the producer kernel (architecture-free)."""
    if not (pair_repr.is_cuda and pair_repr.ndim == 4 and w_proj_z.ndim == 2):
        return False
    batch, sequence, columns, pair_dim = pair_repr.shape
    device = pair_repr.device
    f32 = (torch.float32,)
    return (
        sequence == columns
        and pair_dim == _PAIR_DIM
        and shape_supported(int(batch), int(sequence))
        and b_proj_z is None
        and eps == _EPS
        and inf == _INF
        and pair_repr.dtype == torch.float32
        and pair_repr.is_contiguous()
        and _tensor_ok(
            transition,
            (batch, sequence, sequence, _PAIR_DIM),
            (torch.bfloat16,),
            device,
        )
        and _tensor_ok(mask, (batch, sequence), (torch.bool,), device)
        and _tensor_ok(w_ln_z, (_PAIR_DIM,), f32, device)
        and _tensor_ok(w_proj_z, (_HEADS, _PAIR_DIM), f32, device)
    )


def producer_route_supported(
    pair_repr: torch.Tensor,
    transition: torch.Tensor,
    mask: torch.Tensor,
    w_ln_z: torch.Tensor,
    w_proj_z: torch.Tensor,
    b_proj_z: Optional[torch.Tensor],
    eps: float,
    inf: float,
) -> bool:
    """Admit the producer: extension, inference contract, exact (10, 0)/(10, 3), envelope."""
    if not (
        _extension_available()
        and not torch.is_grad_enabled()
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
        and producer_contract(
            pair_repr, transition, mask, w_ln_z, w_proj_z, b_proj_z, eps, inf
        )
        and sm100_device_compatible(pair_repr.device)
    ):
        return False
    return _sm100_apb_block_kf_admits(
        get_cuda_device_capability(pair_repr.device),
        batch=int(pair_repr.shape[0]),
        sequence=int(pair_repr.shape[1]),
        pair_dim=_PAIR_DIM,
        num_heads=_HEADS,
    )


def consumer_contract(
    single_repr: torch.Tensor,
    cache: Optional[torch.Tensor],
    mask: torch.Tensor,
    num_heads: int,
    w_ln_a: torch.Tensor,
    w_proj_qkv: Optional[torch.Tensor],
    b_proj_qkv: Optional[torch.Tensor],
    w_ln_q: Optional[torch.Tensor],
    w_ln_k: Optional[torch.Tensor],
    w_proj_g: torch.Tensor,
    b_proj_g: Optional[torch.Tensor],
    w_proj_o: torch.Tensor,
    b_proj_o: Optional[torch.Tensor],
) -> bool:
    """Metadata-only contract of the consumer (FP32/BF16 single, BF16/FP32 parameters).

    The single stream arrives as FP32 or as the caller's autocast BF16 storage
    (RFD4 records ``training_single_storage_dtype: autocast``); BF16 is widened
    exactly to the kernel's FP32 operand by the wrapper. ``cache`` is ``None``
    when the caller checks admission before the producer has run (the
    single-call entry); the public wrapper always passes it.
    """
    if not (single_repr.is_cuda and single_repr.ndim == 3):
        return False
    batch, sequence, channels = single_repr.shape
    if channels != _CHANNELS or num_heads != _HEADS:
        return False
    if any(
        t is None for t in (w_proj_qkv, b_proj_qkv, w_ln_q, w_ln_k, b_proj_g, b_proj_o)
    ):
        return False
    device = single_repr.device
    params = (torch.float32, torch.bfloat16)
    return (
        shape_supported(int(batch), int(sequence))
        and single_repr.dtype in (torch.float32, torch.bfloat16)
        and single_repr.is_contiguous()
        and (
            cache is None
            or _tensor_ok(
                cache, (batch, _HEADS, sequence, sequence), (torch.bfloat16,), device
            )
        )
        and _tensor_ok(mask, (batch, sequence), (torch.bool,), device)
        and _tensor_ok(w_ln_a, (_CHANNELS,), params, device)
        and _tensor_ok(w_proj_qkv, (3 * _CHANNELS, _CHANNELS), params, device)
        and _tensor_ok(b_proj_qkv, (3 * _CHANNELS,), params, device)
        and _tensor_ok(w_ln_q, (_CHANNELS,), params, device)
        and _tensor_ok(w_ln_k, (_CHANNELS,), params, device)
        and _tensor_ok(w_proj_g, (_CHANNELS, _CHANNELS), params, device)
        and _tensor_ok(b_proj_g, (_CHANNELS,), params, device)
        and _tensor_ok(w_proj_o, (_CHANNELS, _CHANNELS), params, device)
        and _tensor_ok(b_proj_o, (_CHANNELS,), params, device)
    )


def consumer_route_supported(
    single_repr: torch.Tensor,
    cache: Optional[torch.Tensor],
    mask: torch.Tensor,
    num_heads: int,
    w_ln_a: torch.Tensor,
    w_proj_qkv: Optional[torch.Tensor],
    b_proj_qkv: Optional[torch.Tensor],
    w_ln_q: Optional[torch.Tensor],
    w_ln_k: Optional[torch.Tensor],
    w_proj_g: torch.Tensor,
    b_proj_g: Optional[torch.Tensor],
    w_proj_o: torch.Tensor,
    b_proj_o: Optional[torch.Tensor],
) -> bool:
    """Admit the consumer: extension, inference contract, exact (10, 0)/(10, 3), envelope.

    The consumer keeps the BF16-autocast term on purpose (the finalizer legs
    take ``_apb_inference_storage_contract``, which also admits BF16 storage
    with BF16 parameters without autocast): MEASURED on B200 (GAUSS3
    2026-09-08, job 4176347, 1830 MHz, RFD4 handoff vs the compiled native
    formula on the same all-BF16 no-autocast storage) the consumer served the
    finalizer leg's cache at 1.149x / 1.250x / 1.121x (B4/N384, B1/N512,
    B8/N256) while the shape-generic masked-cache body served it at 1.226x /
    1.275x / 1.244x -- the consumer widens the BF16 stream to its FP32 operand
    and loses to the BF16 body there, so without autocast the body runs. The
    producer's storage half is its FP32-residual kernel contract, which only
    the autocast call meets.
    """
    if not (
        _extension_available()
        and not torch.is_grad_enabled()
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
        and consumer_contract(
            single_repr,
            cache,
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
        and sm100_device_compatible(single_repr.device)
    ):
        return False
    # The consumer's contract fixes D=768=H*DH and D_z through the cache shape.
    return _sm100_apb_block_kf_admits(
        get_cuda_device_capability(single_repr.device),
        batch=int(single_repr.shape[0]),
        sequence=int(single_repr.shape[1]),
        pair_dim=_PAIR_DIM,
        num_heads=_HEADS,
    )


def _workspace(device: torch.device, batch: int, sequence: int) -> torch.Tensor:
    """Invocation-owned consumer scratch: a fresh allocation on the current stream.

    Never cached across calls: the five consumer launches write it asynchronously,
    and a buffer shared by two same-shape calls on two streams is a data race
    (audit KC784-1, B200 job 4175836). The caching allocator hands the bytes back
    stream-ordered, so a later call on the same stream reuses them only after the
    launches that read them, and a call on another stream gets its own block;
    under CUDA-graph capture the allocation is part of the captured graph's pool.
    No host synchronisation is involved.
    """
    return torch.empty(
        (int(_family().consumer_workspace_bytes(batch, sequence)),),
        dtype=torch.uint8,
        device=device,
    )


def _kernel_operand(tensor: torch.Tensor) -> torch.Tensor:
    """Dense, 16-byte aligned storage for the pointer-only C++ ABI.

    Both are no-ops on the admitted path (fresh contiguous allocations) and copies
    for any other caller: ``.contiguous()`` for strided views, the shared
    ``_aligned_operand`` clone for storage-offset views, which stay contiguous and
    pass the metadata contract but land on a misaligned pointer (audit KC784-2: a
    Boolean ``storage[1:].view(B, N)`` mask, pointer % 16 == 1, raised in the C++
    launcher on B200 job 4175836).
    """
    return _aligned_operand(tensor.contiguous())


def _require(condition: bool) -> None:
    if not condition:
        raise RuntimeError(
            "the SM100 KF APB block requires its (10, 0) / (10, 3) contract"
        )


@torch.library.custom_op(
    "cuequivariance::apb_kf_sm100_pair_finalize", mutates_args=(), device_types="cuda"
)
def _pair_finalize(
    pair_repr: torch.Tensor,
    transition: torch.Tensor,
    mask: torch.Tensor,
    w_ln_z: torch.Tensor,
    w_proj_z: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    pair_repr, transition, mask, w_ln_z, w_proj_z = (
        _kernel_operand(t) for t in (pair_repr, transition, mask, w_ln_z, w_proj_z)
    )
    _require(
        not torch.is_grad_enabled()
        and sm100_device_compatible(pair_repr.device)
        and producer_contract(
            pair_repr, transition, mask, w_ln_z, w_proj_z, None, _EPS, _INF
        )
    )
    batch, sequence = int(pair_repr.shape[0]), int(pair_repr.shape[1])
    updated = torch.empty_like(pair_repr)
    cache = torch.empty(
        (batch, _HEADS, sequence, sequence),
        dtype=torch.bfloat16,
        device=pair_repr.device,
    )
    family = _family()
    params = family.ProducerParams()
    params.pair_repr = pair_repr.data_ptr()
    params.transition = transition.data_ptr()
    params.mask = mask.data_ptr()
    params.w_ln_z = w_ln_z.data_ptr()
    params.w_proj_z = w_proj_z.data_ptr()
    params.updated_pair = updated.data_ptr()
    params.cache = cache.data_ptr()
    params.batch = batch
    params.sequence = sequence
    params.stream = torch.cuda.current_stream(pair_repr.device).cuda_stream
    with torch.cuda.device(pair_repr.device):
        family.launch_producer(params)
    return updated, cache


@torch.library.register_fake("cuequivariance::apb_kf_sm100_pair_finalize")
def _pair_finalize_fake(
    pair_repr: torch.Tensor,
    transition: torch.Tensor,
    mask: torch.Tensor,
    w_ln_z: torch.Tensor,
    w_proj_z: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, sequence = pair_repr.shape[0], pair_repr.shape[1]
    return (
        pair_repr.new_empty(pair_repr.shape, dtype=torch.float32),
        pair_repr.new_empty(
            (batch, w_proj_z.shape[0], sequence, sequence), dtype=torch.bfloat16
        ),
    )


@torch.library.custom_op(
    "cuequivariance::apb_kf_sm100_masked_cache_attention",
    mutates_args=(),
    device_types="cuda",
)
def _masked_cache_attention(
    single_repr: torch.Tensor,
    cache: torch.Tensor,
    w_ln_a: torch.Tensor,
    w_qkv_gate: torch.Tensor,
    b_qkv_gate: torch.Tensor,
    w_ln_q: torch.Tensor,
    w_ln_k: torch.Tensor,
    w_proj_o: torch.Tensor,
    b_proj_o: torch.Tensor,
    attn_scale: float,
) -> torch.Tensor:
    (
        single_repr,
        cache,
        w_ln_a,
        w_qkv_gate,
        b_qkv_gate,
        w_ln_q,
        w_ln_k,
        w_proj_o,
        b_proj_o,
    ) = (
        _kernel_operand(t)
        for t in (
            single_repr,
            cache,
            w_ln_a,
            w_qkv_gate,
            b_qkv_gate,
            w_ln_q,
            w_ln_k,
            w_proj_o,
            b_proj_o,
        )
    )
    batch, sequence, channels = (int(x) for x in single_repr.shape)
    device = single_repr.device
    f32, bf16 = (torch.float32,), (torch.bfloat16,)
    _require(
        not torch.is_grad_enabled()
        and single_repr.is_cuda
        and sm100_device_compatible(device)
        and channels == _CHANNELS
        and shape_supported(batch, sequence)
        and single_repr.dtype == torch.float32
        and _tensor_ok(cache, (batch, _HEADS, sequence, sequence), bf16, device)
        and _tensor_ok(w_ln_a, (_CHANNELS,), f32, device)
        and _tensor_ok(w_qkv_gate, (4 * _CHANNELS, _CHANNELS), bf16, device)
        and _tensor_ok(b_qkv_gate, (4 * _CHANNELS,), f32, device)
        and _tensor_ok(w_ln_q, (_CHANNELS,), f32, device)
        and _tensor_ok(w_ln_k, (_CHANNELS,), f32, device)
        and _tensor_ok(w_proj_o, (_CHANNELS, _CHANNELS), bf16, device)
        and _tensor_ok(b_proj_o, (_CHANNELS,), f32, device)
    )
    output = torch.empty(
        (batch, sequence, channels), dtype=torch.bfloat16, device=device
    )
    workspace = _workspace(device, batch, sequence)
    family = _family()
    params = family.ConsumerParams()
    params.single_repr = single_repr.data_ptr()
    params.w_ln_a = w_ln_a.data_ptr()
    params.w_qkv_gate = w_qkv_gate.data_ptr()
    params.b_qkv_gate = b_qkv_gate.data_ptr()
    params.w_ln_q = w_ln_q.data_ptr()
    params.w_ln_k = w_ln_k.data_ptr()
    params.w_proj_o = w_proj_o.data_ptr()
    params.b_proj_o = b_proj_o.data_ptr()
    params.cache = cache.data_ptr()
    params.output = output.data_ptr()
    params.workspace = workspace.data_ptr()
    params.workspace_bytes = int(workspace.numel())
    params.batch = batch
    params.sequence = sequence
    params.attn_scale = float(attn_scale)
    params.stream = torch.cuda.current_stream(device).cuda_stream
    with torch.cuda.device(device):
        family.launch_consumer(params)
    return output


@torch.library.register_fake("cuequivariance::apb_kf_sm100_masked_cache_attention")
def _masked_cache_attention_fake(
    single_repr: torch.Tensor,
    cache: torch.Tensor,
    w_ln_a: torch.Tensor,
    w_qkv_gate: torch.Tensor,
    b_qkv_gate: torch.Tensor,
    w_ln_q: torch.Tensor,
    w_ln_k: torch.Tensor,
    w_proj_o: torch.Tensor,
    b_proj_o: torch.Tensor,
    attn_scale: float,
) -> torch.Tensor:
    return single_repr.new_empty(single_repr.shape, dtype=torch.bfloat16)


# Bound once at import so the traced graph carries the op, never a lookup.
_PRODUCER_OP = torch.ops.cuequivariance.apb_kf_sm100_pair_finalize.default
_CONSUMER_OP = torch.ops.cuequivariance.apb_kf_sm100_masked_cache_attention.default


def pair_finalize_kf(
    pair_repr: torch.Tensor,
    transition: torch.Tensor,
    mask: torch.Tensor,
    w_ln_z: torch.Tensor,
    w_proj_z: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Producer: exact FP32 masked update and the head-major BF16 bias cache."""
    return _PRODUCER_OP(pair_repr, transition, mask, w_ln_z, w_proj_z)


def masked_cache_attention_kf(
    single_repr: torch.Tensor,
    cache: torch.Tensor,
    w_ln_a: torch.Tensor,
    w_proj_qkv: torch.Tensor,
    b_proj_qkv: torch.Tensor,
    w_ln_q: torch.Tensor,
    w_ln_k: torch.Tensor,
    w_proj_g: torch.Tensor,
    b_proj_g: torch.Tensor,
    w_proj_o: torch.Tensor,
    b_proj_o: torch.Tensor,
    attn_scale: Optional[float],
) -> torch.Tensor:
    """Consumer: the attention-pair-bias block of the next layer from the cache.

    The dense weights meet the kernel as BF16 (the autocast cast of the native
    path when they arrive as FP32; a no-op for BF16 inference copies) and the
    merged QKV|gate operands as one contiguous tensor; norm weights and biases
    are FP32 (exact widening of BF16 copies). These are ordinary tensor ops in
    the caller's graph, so the compiler fuses or hoists them.
    """
    bf16, f32 = torch.bfloat16, torch.float32
    w_qkv_gate = torch.cat((w_proj_qkv.to(bf16), w_proj_g.to(bf16)), dim=0)
    b_qkv_gate = torch.cat((b_proj_qkv.to(f32), b_proj_g.to(f32)), dim=0)
    scale = _HEAD_DIM**-0.5 if attn_scale is None else float(attn_scale)
    return _CONSUMER_OP(
        single_repr.to(f32),
        cache,
        w_ln_a.to(f32),
        w_qkv_gate,
        b_qkv_gate,
        w_ln_q.to(f32),
        w_ln_k.to(f32),
        w_proj_o.to(bf16),
        b_proj_o.to(f32),
        scale,
    )


def native_block(
    single_repr: torch.Tensor,
    pair_repr: torch.Tensor,
    transition: torch.Tensor,
    mask: torch.Tensor,
    w_ln_z: torch.Tensor,
    w_proj_z: torch.Tensor,
    w_ln_a: torch.Tensor,
    w_proj_qkv: torch.Tensor,
    b_proj_qkv: torch.Tensor,
    w_ln_q: torch.Tensor,
    w_ln_k: torch.Tensor,
    w_proj_g: torch.Tensor,
    b_proj_g: torch.Tensor,
    w_proj_o: torch.Tensor,
    b_proj_o: torch.Tensor,
    attn_scale: Optional[float] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The exact ordinary formula of the block (the fallback and the oracle's shape).

    Dtypes are made explicit so the formula runs with or without CUDA autocast:
    norms in FP32, projections at the parameter/activation dtype they meet, the
    attention operands and the SDPA bias in BF16 (torch 2.10 rejects an FP32
    ``attn_mask`` with BF16 queries outside autocast; found by the SM120 lane's
    GPU tests on its equivalent fallback).
    """
    batch, sequence, channels = single_repr.shape
    bf16 = torch.bfloat16
    pair_mask = mask[:, :, None] & mask[:, None, :]
    updated = (pair_repr + transition) * pair_mask[..., None]
    z_norm = F.rms_norm(updated, (_PAIR_DIM,), weight=w_ln_z, eps=_EPS)
    z_proj = torch.einsum(
        "bijh->bhij", F.linear(z_norm.to(bf16), w_proj_z.to(bf16))
    ).contiguous()
    bias = (z_proj.float() + (1.0 - mask[:, None, None, :].float()) * (-_INF)).to(bf16)
    s = F.rms_norm(single_repr.float(), (channels,), weight=w_ln_a.float(), eps=_EPS)
    s16 = s.to(bf16)
    q, k, v = F.linear(s16, w_proj_qkv.to(bf16), b_proj_qkv.to(bf16)).chunk(3, dim=-1)
    q = F.rms_norm(q.float(), (channels,), weight=w_ln_q.float(), eps=_EPS)
    k = F.rms_norm(k.float(), (channels,), weight=w_ln_k.float(), eps=_EPS)
    q, k, v = (
        t.to(bf16).reshape(batch, sequence, _HEADS, _HEAD_DIM).transpose(1, 2)
        for t in (q, k, v)
    )
    scale = _HEAD_DIM**-0.5 if attn_scale is None else attn_scale
    o = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=scale)
    o = o.transpose(1, 2).reshape(batch, sequence, channels)
    gate = torch.sigmoid(F.linear(s16, w_proj_g.to(bf16), b_proj_g.to(bf16)))
    out = F.linear(gate * o, w_proj_o.to(bf16), b_proj_o.to(bf16))
    return updated, out.to(bf16)


def attention_pair_bias_block_kf(
    single_repr: torch.Tensor,
    pair_repr: torch.Tensor,
    transition: torch.Tensor,
    mask: torch.Tensor,
    w_ln_z: torch.Tensor,
    w_proj_z: torch.Tensor,
    w_ln_a: torch.Tensor,
    w_proj_qkv: torch.Tensor,
    b_proj_qkv: torch.Tensor,
    w_ln_q: torch.Tensor,
    w_ln_k: torch.Tensor,
    w_proj_g: torch.Tensor,
    b_proj_g: torch.Tensor,
    w_proj_o: torch.Tensor,
    b_proj_o: torch.Tensor,
    attn_scale: Optional[float] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Finalize the pair residual and run the next layer's APB block in one call.

    Returns ``(updated_pair FP32 [B, N, N, 384], output BF16 [B, N, 768])``.
    Both halves take the embedded (10, 0) kernels only when their route
    predicates hold; otherwise the exact ordinary formula runs. RFD4 uses the
    two public handoff calls instead; this entry serves callers and tests that
    hold the whole block.
    """
    # The token-side operands, named once for the three consumers below.
    token_parameters = (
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
    if producer_route_supported(
        pair_repr, transition, mask, w_ln_z, w_proj_z, None, _EPS, _INF
    ) and consumer_route_supported(single_repr, None, mask, _HEADS, *token_parameters):
        updated, cache = pair_finalize_kf(pair_repr, transition, mask, w_ln_z, w_proj_z)
        output = masked_cache_attention_kf(
            single_repr, cache, *token_parameters, attn_scale
        )
        return updated, output
    return native_block(
        single_repr,
        pair_repr,
        transition,
        mask,
        w_ln_z,
        w_proj_z,
        *token_parameters,
        attn_scale,
    )


__all__ = [
    "attention_pair_bias_block_kf",
    "consumer_contract",
    "consumer_route_supported",
    "extension_available",
    "masked_cache_attention_kf",
    "native_block",
    "pair_finalize_kf",
    "producer_contract",
    "producer_route_supported",
    "shape_supported",
    "sm100_device_compatible",
]
