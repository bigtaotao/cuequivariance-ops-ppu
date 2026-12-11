# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Measured profitability policy for public APB optimized routes.

Correctness and shape support stay in the runtime boundary. This module decides
whether a supported whole-op or pair-plus-SDPA route is worth taking.

Shape vocabulary used by every helper below. ``B`` is the pair batch, ``M`` the
single-representation multiplicity, ``N`` the sequence length, ``D`` the single
feature width, ``H`` the head count, ``DH`` the head dimension, and ``D_z`` the
raw pair feature width. The attention projection width is ``H * DH``.

- ``single_repr`` (raw, pre-projection): ``[B * M, N, D]``
- ``pair_repr``/``z`` (raw, pre-projection): ``[B, N, N, D_z]``
- ``pair_repr``/``z`` when ``is_cached_z_proj``: ``[B, H, N, N]``, the
  already-projected unmasked bias, so its last axis is ``N`` and carries no
  ``D_z`` to gate on
- ``q``/``k``/``v`` (post-projection): ``[B * M, H, N, DH]``
"""

from typing import NamedTuple

import torch

# Eager public activation is intentionally narrower than the private runtime's
# executable architecture envelope. Compiled routing uses the independently
# measured maps below; add an eager device only after separate route validation.
_APB_PUBLIC_ACTIVATION_CAPABILITIES = frozenset({(9, 0), (10, 0)})


class _CompiledWholeopPolicy(NamedTuple):
    inference_min_sequence: int
    training_min_sequence: int | None
    inference_batch: int | None = None


# One compiled whole-op profitability boundary per exact CUDA ``(major, minor)``.
# Products sharing a capability share its policy; an architecture without an
# entry stays native until it is measured. Keying on capability admits every
# product of an architecture on the strength of the products that were measured
# -- a stated decision, not a side effect: (8, 0) A100 PCIe 40 GB / SXM4 80 GB;
# (8, 9) RTX 4500 Ada (the product-qualified boundary N >= 384, B == 1) and L40S
# (job 4170409, 2100 MHz lock, NGC 26.05, BF16 activations + FP32 parameters
# under BF16 autocast, fresh process per arm, whole-op vs the compiled reference:
# B1/N384 0.885x and B1/N512 0.872x at D_z=128, B1/N384 0.837x at D_z=256 --
# losses -- B1/N1024 1.917x / 3.152x at D_z=128 / 256 -- wins; forced outside the
# batch-one policy: B4/N384 1.113x / 2.037x, B16/N256 2.024x, B1/N256 0.834x);
# (10, 7) VR200; (12, 0) RTX PRO 6000 Workstation and Server. The (8, 9) floor
# is therefore the intersection of both products' evidence, N >= 1024 at B == 1:
# every Ada part stays native where L40S measured a loss. The forced B > 1 wins
# on L40S argue for a rows floor (B*N*N) instead of B == 1; that widening waits
# for the same lattice on RTX 4500 Ada.
_COMPILED_WHOLEOP_POLICIES = {
    (8, 0): _CompiledWholeopPolicy(384, None, 1),
    (8, 9): _CompiledWholeopPolicy(1024, None, 1),
    (9, 0): _CompiledWholeopPolicy(384, 384),
    (10, 0): _CompiledWholeopPolicy(128, None),
    (10, 3): _CompiledWholeopPolicy(256, 384),
    (10, 7): _CompiledWholeopPolicy(768, None, 1),
    (12, 0): _CompiledWholeopPolicy(512, None, 1),
}
_COMPILED_TRAINING_BATCHES = frozenset({1, 2, 4, 8, 16})


# ---- one shape half for every APB pair-update leg ----------------------------
# The producers carry (B, N, D_z, H). Every leg admits the kernel widths
# ``D_z=384, H=12`` and, unless it passes its own bounds, the RFD4 hull
# ``128 <= N <= 1024`` from ``min_batch`` to 16 (the (10, 0) finalizer leg on the
# ``N % 128 == 0`` tile multiple; the (9, 0) finalizer from N=64 with no batch
# ceiling, EULER4; the (12, 0) finalizer and the Kernel Factory block on
# ``N % 64 == 0`` from N=64 with no batch or sequence ceiling, HERSCHEL
# de9fd956), with at least ``min_rows`` pair rows ``B*N*N`` (and at most
# ``max_rows`` where a kernel's index space or measurement ends). The floors are
# the measured points where the fused handoff stops paying for its fixed cost
# (GAUSS2 2026-09-07/08, RFD4 trunk, TriMul+APB vs TriMul-only, fresh process
# per arm); one floor constant per exact capability, device set = measured set.
_APB_PAIR_WIDTH = 384
_APB_HEADS = 12
_APB_BATCH_MAX = 16
_APB_SEQUENCE_MIN = 128
_APB_SEQUENCE_MAX = 1024
# (9, 0) inference finalizer (H200): rows > 2**17. Exactly 2**17 rows lost or sat at
# parity (B8/N128 1.006x, B2/N256 0.981x), 147 K rows won (B1/N384 1.026x), every
# cell from 2**18 rows won 1.024-1.030x.
_SM90_INFERENCE_ROW_FLOOR = 2**17 + 1
# (9, 0) finalizer batch and N: the kernel is int64-indexed and generic in B and N, so
# the former ``B <= 16`` / ``N >= 128`` hull was evidence, not a bound. MEASURED above it
# (H200 viking-cr-194 at 1500 MHz, job 4178254: the compiled handoff
# ``pair_update_finalize_masked_attention_bias -> attention_pair_bias_masked_cache`` vs
# the native masked update + ``attention_pair_bias``, fresh process per arm, palindrome,
# FP64 slice oracle 6.8-7.2e-3 vs native 7.2-7.7e-3): N128 B128 1.22x, B256 1.21x,
# B512 1.21x, B1024 1.21x; N64 B256 1.20x, B512 1.20x, B1024 1.20x, B2048 1.20x; peak
# memory 13-16 % below native at every cell. No batch ceiling, N >= 64; the rows floor
# keeps deciding the small cells (B32/N64 = exactly 2**17 rows stays declined).
_SM90_INFERENCE_SEQUENCE_MIN = 64
# (9, 0) RMSNorm training whole-op (H200): rows >= 2**18. B1/N384 (147 K) 1.004x and
# 2**17 rows 0.982x/0.985x lost; every cell from 2**18 rows won 1.012-1.024x.
_SM90_TRAINING_ROW_FLOOR = 2**18
# (10, 0) finalizer leg (B200): rows > 2**17 (B2/N256 at 2**17 0.978x; B1/N384 1.018x,
# B3/N256 1.019x); measured to 3.1 M rows (1.019x), capped at the KF hull.
_SM100_INFERENCE_ROW_FLOOR = 2**17 + 1
# (10, 0) Kernel Factory block (B200): rows >= 2**17 (B8/N128 1.039x, B2/N256 1.000x;
# <= 65 K rows 0.96-0.99x).
_SM100_KF_ROW_FLOOR = 2**17
# Conservative measured-hull cap (4,718,592 rows), below the native index limit.
_SM100_ROW_MAX = 8 * 768 * 768
# (12, 0) finalizer (RTX PRO 6000): B >= 2 and rows >= 2**16 (B4/N128 1.035x; B2/N128
# 0.999x; B1 loses 5-23 % at every N in the delivered configuration).
_SM120_BATCH_MIN = 2
_SM120_INFERENCE_ROW_FLOOR = 2**16


def _apb_pair_update_shape_admits(
    *,
    batch: int,
    sequence: int,
    pair_dim: int,
    num_heads: int,
    min_batch: int,
    min_rows: int,
    max_rows: int | None = None,
    sequence_multiple: int = 1,
    max_batch: int | None = _APB_BATCH_MAX,
    sequence_min: int = _APB_SEQUENCE_MIN,
    sequence_max: int | None = _APB_SEQUENCE_MAX,
) -> bool:
    """The shape half shared by every pair-update leg (see the constants above).

    Optional ceilings may be ``None`` for a leg with int64 offsets or a separate
    row bound. The (9, 0) finalizer removes only the batch ceiling and lowers
    the sequence floor to 64; it retains ``sequence_max=1024``.
    The Blackwell legs also retain their measured sequence floor of 64.
    """
    rows = batch * sequence * sequence
    return (
        (pair_dim, num_heads) == (_APB_PAIR_WIDTH, _APB_HEADS)
        and min_batch <= batch
        and (max_batch is None or batch <= max_batch)
        and sequence_min <= sequence
        and (sequence_max is None or sequence <= sequence_max)
        and sequence % sequence_multiple == 0
        and rows >= min_rows
        and (max_rows is None or rows <= max_rows)
    )


def _sm90_apb_training_admits(
    compute_capability: tuple[int, int] | None,
    *,
    norm_kind: str,
    batch: int,
    sequence: int,
    single_dim: int,
    pair_dim: int,
    num_heads: int,
    head_dim: int,
) -> bool:
    """Admit the compiled whole-op RMSNorm ``D_z=384`` training route on (9, 0).

    Shape half: ``D=768, D_z=384, H=12, DH=64``, ``1 <= B <= 16``,
    ``128 <= N <= 1024`` and ``B*N*N >= 2**18``; no sequence tile multiple.
    ``_flash_wholeop_shape_rejection_reason`` owns the int32 bias-index bound.
    The dispatcher owns compiled/grad-enabled BF16 autocast, homogeneous FP32
    or BF16 activation storage, and FP32 parameters. Historical measurement
    evidence is recorded in MR !780; admission is not a per-cell measurement.
    """
    return (
        compute_capability == (9, 0)
        and norm_kind == "rms_norm"
        and (single_dim, head_dim) == (768, 64)
        and _apb_pair_update_shape_admits(
            batch=batch,
            sequence=sequence,
            pair_dim=pair_dim,
            num_heads=num_heads,
            min_batch=1,
            min_rows=_SM90_TRAINING_ROW_FLOOR,
        )
    )


def _sm90_pair_update_finalize_admits(
    compute_capability: tuple[int, int] | None,
    *,
    batch: int,
    sequence: int,
    pair_dim: int,
    num_heads: int,
) -> bool:
    """Admit the fused pair-update finalizer (the inference cache producer) on (9, 0).

    Device half: the exact capability ``(9, 0)``, MEASURED on H200 (SXM, 141 GB,
    host clock lock 1500 MHz, jobs 4170022/4171358); H100 shares the capability
    and is admitted on that strength (operator-level 1.346x at the hero cell, no
    end-to-end measurement of its own). Shape half:
    ``_apb_pair_update_shape_admits`` with ``min_batch=1``, no batch ceiling,
    ``64 <= N <= 1024`` (``_SM90_INFERENCE_SEQUENCE_MIN``: MEASURED to B2048 and at N64,
    job 4178254, 1.20-1.22x at every cell) and the floor ``rows > 2**17``
    (``_SM90_INFERENCE_ROW_FLOOR``). Measured lattice (RFD4
    inference trunk, TriMul+APB vs TriMul-only, same TriMul route in both arms,
    identical peak allocation): every cell above the floor won -- B1/N384
    (147 K rows) 1.026x, B16/N128 and B4/N256 (2**18) 1.028x/1.029x, hero
    B4/N384 1.030x, B8/N256 1.025x, B16/N256 1.027x, B2/N384 1.027x, B8/N384
    1.028x, B16/N384 1.024x; at exactly 2**17 rows B8/N128 1.006x and B2/N256
    0.981x; below, the launch-bound trunk pass scatters 0.97-1.04x around
    parity (S100/S128 at B <= 4). Interior N and the cells beyond the measured
    lattice are admitted by the floor and the hull, not by a measurement of
    their own; the kernel is int64-indexed and generic in ``B``, ``N``.
    """
    return compute_capability == (9, 0) and _apb_pair_update_shape_admits(
        batch=batch,
        sequence=sequence,
        pair_dim=pair_dim,
        num_heads=num_heads,
        min_batch=1,
        min_rows=_SM90_INFERENCE_ROW_FLOOR,
        max_batch=None,
        sequence_min=_SM90_INFERENCE_SEQUENCE_MIN,
    )


def _sm100_pair_update_finalize_admits(
    compute_capability: tuple[int, int] | None,
    *,
    batch: int,
    sequence: int,
    pair_dim: int,
    num_heads: int,
) -> bool:
    """Admit the fused pair-update finalizer on (10, 0): the measured B200 hull.

    Device half: the exact capability ``(10, 0)``, MEASURED on B200 (one board,
    host clock lock 1830 MHz under the 1000 W power cap, jobs 4170245/4170464);
    every other (10, 0) part is admitted by the capability without a
    measurement of its own. Shape half: ``_apb_pair_update_shape_admits`` on the
    ``N % 128 == 0`` lattice with ``min_batch=1``, the floor ``rows > 2**17``
    (``_SM100_INFERENCE_ROW_FLOOR``) and the cap ``rows <= 8*768*768`` (the KF
    hull this leg backs). Measured (RFD4 inference trunk, finalizer leg forced
    with the KF block off, vs TriMul-only): B1-3 x N128..1024 -- every cell above
    the floor won 1.008-1.026x (B1/N384 1.018x, B3/N256 1.019x, B1/N512 1.026x,
    B3/N1024 3.1 M rows 1.019x; B1/N1024 and B2/N1024 1.009x/1.008x), B2/N256 at
    2**17 rows 0.978x, <= 65 K rows 0.97-0.99x; the earlier Packet B band
    (``4 <= B <= 16``, 262,144 < rows <= 2,359,296, hero 1.063x vs the compiled
    native block) lies inside this hull. Cells between 3.1 M and 4.7 M rows are
    admitted by the cap, not by a measurement of their own. The leg ships as the
    fallback carrier of the Kernel Factory block (``_sm100_apb_block_kf_admits``),
    which takes precedence wherever its extension is installed.
    """
    return compute_capability == (10, 0) and _apb_pair_update_shape_admits(
        batch=batch,
        sequence=sequence,
        pair_dim=pair_dim,
        num_heads=num_heads,
        min_batch=1,
        min_rows=_SM100_INFERENCE_ROW_FLOOR,
        max_rows=_SM100_ROW_MAX,
        sequence_multiple=128,
    )


def _sm120_pair_update_finalize_admits(
    compute_capability: tuple[int, int] | None,
    *,
    batch: int,
    sequence: int,
    pair_dim: int,
    num_heads: int,
) -> bool:
    """Admit the fused pair-update finalizer on (12, 0): the measured hull.

    Device half: the exact capability ``(12, 0)``, MEASURED on the RTX PRO 6000
    Blackwell Workstation and Server Editions (below); every other (12, 0) part
    is admitted by the capability without a measurement of its own. Shape half:
    ``_apb_pair_update_shape_admits`` on the ``N % 128 == 0`` lattice with
    ``min_batch=2`` and the floor ``rows >= 2**16`` (``_SM120_BATCH_MIN``,
    ``_SM120_INFERENCE_ROW_FLOOR``). GAUSS2 (RFD4 inference trunk on the Server
    Edition, job 4170465, TriMul+APB vs TriMul-only): every ``B >= 2`` cell with
    ``rows >= 2**16`` won 1.035-1.059x (B4/N128 1.035x, B8/N128 1.056x,
    B2/N256 1.059x, hero 1.052x, B16/N384 1.054x, B2/N1024 1.053x), B2/N128
    (32 K rows) 0.999x; at ``B = 1`` the delivered configuration lost against
    native at every N (final E2E span: 0.955x at N128 down to 0.771x at N1024,
    TriMul declined there so the arm is the finalizer plus the facade's RMSNorm
    fallback attention on the six uncached layers) -- the mechanism is not
    isolated, so ``B = 1`` stays out until re-measured on the parity fallback.
    The earlier hull measurement: ``D_z=384, H=12``,
    ``1 <= B <= 16``, ``128 <= N <= 1024`` with ``N % 128 == 0``. Measured
    lattice (Packet R, one RTX PRO 6000 Blackwell Workstation Edition board,
    2250 MHz): the 30 cells ``B in {1, 2, 4, 8, 16}`` x ``N in {128, 256, 384,
    512, 768, 1024}``, every one faster than the compiled native block
    (geomean 1.233x, min 1.093x at B1/N128, max 1.268x at B16/N1024); RFD4 E2E
    hero 1.0174x. The predicate is the closed-form hull of those points:
    interior batches (3, 5-7, 9-15) and widths (640, 896) are admitted by
    interpolation between measured neighbours, not by a measurement of their
    own. The Server Edition (same GB202 die, 188 SMs, 96 GB, same capability)
    was measured separately: operator hero B4/N384 1.320x vs the compiled
    native block (job 4156559, 2250 MHz) and, in the RFD4 100-step inference
    generation, the finalizer arm 1.051x over the TriMul-only arm at the hero
    (final E2E span, jobs 4164408/4165655/4167512). Every other (12, 0) part
    is admitted by this capability without a measurement of its own; the
    decision is stated in the MR body. On this capability the leg's only
    kernel is ``_pair_update_finalize_masked_bias_kernel`` (one launch per
    pair-update block; the attention itself runs through the consumer's SDPA),
    so a kernel census must count the finalizer, not an attention kernel, as
    the APB owner: the RFD4 span (jobs 4165655-4169440, 4170257) launched it at
    every admitted cell measured, B 1..16 x N 128..1024, and at no N=100 cell;
    the leg alone is 1.016x over native at B1/N256 with equal peak memory
    (job 4170257).
    """
    return compute_capability == (12, 0) and _apb_pair_update_shape_admits(
        batch=batch,
        sequence=sequence,
        pair_dim=pair_dim,
        num_heads=num_heads,
        min_batch=_SM120_BATCH_MIN,
        min_rows=_SM120_INFERENCE_ROW_FLOOR,
        # HERSCHEL (de9fd956): N=64 cells win +2.5-4 % at B >= 16 on RTX and B200 and
        # the finalizer forms its offsets in int64, so the lattice is N % 64 == 0 from
        # N=64 with no batch or sequence ceiling; GAUSS2's floors above exclude the
        # small cells (B4/N64 = 16,384 rows refused, B32/N64 = 131,072 admitted).
        sequence_multiple=64,
        sequence_min=64,
        sequence_max=None,
        max_batch=None,
    )


def _sm100_apb_block_kf_admits(
    compute_capability: tuple[int, int] | None,
    *,
    batch: int,
    sequence: int,
    pair_dim: int,
    num_heads: int,
) -> bool:
    """Admit the SM100-family Kernel Factory APB block on (10, 0) and (10, 3).

    Device half: the exact capabilities ``(10, 0)`` (MEASURED on B200, jobs
    4157391/4158017 and GAUSS2 4170245/4170464) and ``(10, 3)`` (its own sm_103a
    images, measured on the (10, 3) board of the RIEMANN3 lane); every other
    part of either capability is admitted without a measurement of its own.
    Shape half: ``_apb_pair_update_shape_admits`` with ``min_batch=1``, the
    floor ``rows >= 2**17`` (``_SM100_KF_ROW_FLOOR``) and the measured-hull cap. GAUSS2
    (B200, RFD4 inference trunk, the shipped KF route vs TriMul-only): every
    cell from 2**17 rows won 1.030-1.051x (B8/N128 1.039x, B4/N256 1.046x,
    B1/N384 1.043x, B3/N256 1.040x, hero 1.040x, B16/N512 1.030x, B4/N1024
    1.033x), B2/N256 at 2**17 rows 1.000x, and every cell at or below 65 K rows
    lost (B1/N128 0.968x, B2/N128 0.968x, B4/N128 0.989x, B1/N256 0.963x) --
    the fixed cost of the block against a launch-bound trunk pass.
    Both halves of the masked-cache handoff (``apb_kf_sm100_torch``) inside
    ``D_z=384, H=12``, ``1 <= B <= 16``, ``128 <= N <= 1024`` with
    ``N % 128 == 0`` and ``B*N*N <= 4,718,592`` (B8/N768, the largest measured
    cell). The separate Int32 element-offset bound is enforced by
    ``apb_kf_sm100_torch.shape_supported`` and the C++ launcher. Measured
    lattice (jobs 4157391/4158017, one B200, 1830 MHz):
    ``B in {1, 2, 4, 8, 16}`` x ``N in {128, 256, 384, 512, 768, 1024}``; every
    measured cell inside the hull >= 1.23x vs the (10, 0) finalizer leg and
    >= 1.26x vs the compiled native block; RFD4 E2E 1.0147x vs the leg. The
    predicate is the closed-form hull of those points: interior batches
    (3, 5-7, 9-15) and widths (640, 896) are admitted by interpolation, not by
    a measurement of their own. Takes precedence over the finalizer leg.
    (10, 3) runs the same six kernels as their own sm_103a images; its hull is the
    one measured on the (10, 3) board of the RIEMANN3 lane (see the MR body).
    """
    return compute_capability in ((10, 0), (10, 3)) and _apb_pair_update_shape_admits(
        batch=batch,
        sequence=sequence,
        pair_dim=pair_dim,
        num_heads=num_heads,
        min_batch=1,
        min_rows=_SM100_KF_ROW_FLOOR,
        max_rows=_SM100_ROW_MAX,
        # HERSCHEL (de9fd956): N % 64 == 0 from N=64, no batch or sequence ceiling --
        # the kernels' Int32 pair index space (max_rows) is the only upper bound.
        sequence_multiple=64,
        sequence_min=64,
        sequence_max=None,
        max_batch=None,
    )


def _pair_update_finalize_admits(
    compute_capability: tuple[int, int] | None,
    *,
    batch: int,
    sequence: int,
    pair_dim: int,
    num_heads: int,
) -> bool:
    """Admit the fused pair-update finalizer on any measured capability.

    One closed-form predicate per exact ``(major, minor)``; every other
    capability (``(10, 3)``, ``(10, 7)``, ...) has none and fails closed. The
    Kernel Factory block is not part of this disjunction: the public producer
    consults it first, on (10, 0) and (10, 3) only.
    """
    axes = dict(batch=batch, sequence=sequence, pair_dim=pair_dim, num_heads=num_heads)
    return (
        _sm90_pair_update_finalize_admits(compute_capability, **axes)
        or _sm100_pair_update_finalize_admits(compute_capability, **axes)
        or _sm120_pair_update_finalize_admits(compute_capability, **axes)
    )


def _pair_update_finalize_contract(
    pair_repr: torch.Tensor,
    transition: torch.Tensor,
    mask: torch.Tensor,
    w_ln_z: torch.Tensor,
    w_proj_z: torch.Tensor,
    b_proj_z: torch.Tensor | None,
    compute_capability: tuple[int, int] | None,
) -> bool:
    """Return whether the finalizer owns this call: admission plus storage.

    This is the producer's one boundary check; the private launcher trusts it.
    The storage half: a contiguous FP32 or BF16 pair residual (the kernel
    accumulates in FP32 and stores ``updated`` in the residual's dtype), BF16
    transition, Boolean token mask, FP32 or BF16 parameters, all on one CUDA
    device. BF16 parameters (Boltz/Protenix-style BF16-weight callers) are
    read through the kernel's dtype-generic pointers (RMSNorm weight -> FP32,
    projection -> BF16 operand, bias -> FP32); MEASURED on H200 with every trunk
    parameter in BF16: hero B4/N384 1.029x over the TriMul-only arm (FP32
    parameters: 1.030x), FP64-oracle deviation 6.0e-3 vs 5.9e-3 for the native
    BF16-weight arm (job 4171358).
    """
    if pair_repr.ndim != 4 or mask.ndim != 2:
        return False
    batch, sequence, _, pair_dim = pair_repr.shape
    num_heads = w_proj_z.shape[0]
    return (
        _pair_update_finalize_admits(
            compute_capability,
            batch=batch,
            sequence=sequence,
            pair_dim=pair_dim,
            num_heads=num_heads,
        )
        and pair_repr.is_cuda
        and pair_repr.dtype in (torch.float32, torch.bfloat16)
        and pair_repr.is_contiguous()
        and tuple(pair_repr.shape) == (batch, sequence, sequence, pair_dim)
        and transition.device == pair_repr.device
        and transition.dtype == torch.bfloat16
        and transition.is_contiguous()
        and tuple(transition.shape) == tuple(pair_repr.shape)
        and mask.device == pair_repr.device
        and mask.dtype == torch.bool
        and mask.is_contiguous()
        and tuple(mask.shape) == (batch, sequence)
        and tuple(w_ln_z.shape) == (pair_dim,)
        and tuple(w_proj_z.shape) == (num_heads, pair_dim)
        and (b_proj_z is None or tuple(b_proj_z.shape) == (num_heads,))
        and all(
            tensor is None
            or (
                tensor.device == pair_repr.device
                and tensor.dtype in (torch.float32, torch.bfloat16)
                and tensor.is_contiguous()
            )
            for tensor in (w_ln_z, w_proj_z, b_proj_z)
        )
    )


_APB_INFERENCE_STORAGE_DTYPES = (torch.float32, torch.bfloat16)


def _apb_inference_storage_contract(
    activations: tuple[torch.dtype, ...],
    parameters: tuple[torch.Tensor | None, ...],
) -> bool:
    """The storage half of the pair-update inference legs: which dtypes run them.

    Closed form on the caller's storage dtypes and the CUDA autocast state:

    * under BF16 autocast, FP32 or BF16 activation storage with FP32 or BF16
      parameters;
    * without autocast, BF16 activation storage with BF16 parameters.

    Refused: FP16 anywhere, any other autocast dtype, FP32 storage without
    autocast, and BF16 storage with FP32 parameters without autocast. Refusal
    keeps the native path, rather than raising. The LayerNorm whole-op does
    NOT use this helper; it keeps ``_compiled_bf16_dtype_contract``.

    This helper is necessary, not sufficient: the producer also requires
    ``_pair_update_finalize_contract``. Standalone !731 owns only an FP32
    residual plus BF16 transition; BF16 residuals and the no-autocast row need
    !780's matched rounded-storage kernel. Historical integrated handoff
    measurements: KC!731's "Storage contract of the pair-update legs" evidence
    (GAUSS3 2026-09-08, jobs 4176341/4176347).
    """
    present = tuple(parameter for parameter in parameters if parameter is not None)
    if torch.is_autocast_enabled("cuda"):
        return (
            torch.get_autocast_dtype("cuda") == torch.bfloat16
            and all(dtype in _APB_INFERENCE_STORAGE_DTYPES for dtype in activations)
            and all(
                parameter.dtype in _APB_INFERENCE_STORAGE_DTYPES
                for parameter in present
            )
        )
    return all(dtype == torch.bfloat16 for dtype in activations) and all(
        parameter.dtype == torch.bfloat16 for parameter in present
    )


def _compiled_wholeop_profitable(
    *,
    training: bool,
    compute_capability: tuple[int, int] | None,
    batch: int,
    sequence: int,
    num_heads: int,
    projected_channels: int,
    pair_dim: int,
    activation_dtype: torch.dtype,
    preprojection_supported: bool,
) -> bool:
    """Select the compiled LayerNorm whole-op using one boundary per device.

    The RMSNorm ``D_z=384`` training cell is admitted separately by
    ``_sm90_apb_training_admits``.
    """
    if (
        not preprojection_supported
        or activation_dtype != torch.bfloat16
        or not 4 <= num_heads <= 16
        or pair_dim not in (128, 256)
        or projected_channels % num_heads != 0
        or not 8 <= projected_channels // num_heads <= 64
    ):
        return False

    if not training and compute_capability == (9, 0) and pair_dim in (128, 256):
        return False

    policy = _COMPILED_WHOLEOP_POLICIES.get(compute_capability)
    if policy is None:
        return False

    if not training:
        if compute_capability in ((10, 0), (10, 3)) and pair_dim in (128, 256):
            return False
        return (
            sequence >= policy.inference_min_sequence
            and (policy.inference_batch is None or batch == policy.inference_batch)
            and not (
                compute_capability == (10, 0)
                and num_heads == 4
                and pair_dim == 128
                and sequence >= 2048
            )
        )

    if batch not in _COMPILED_TRAINING_BATCHES:
        return False
    if compute_capability == (10, 0):
        return sequence >= 384 or (sequence >= 128 and batch * sequence >= 768)
    return (
        policy.training_min_sequence is not None
        and sequence >= policy.training_min_sequence
    )


def _flash_inference_profitable_shape(
    *,
    dtype: torch.dtype,
    capability: tuple[int, int] | None,
    batch: int,
    num_heads: int,
    sequence: int,
    head_dim: int,
    pair_dim: int,
) -> bool:
    """Apply the measured whole-operation-versus-pair inference selector."""
    if dtype not in (torch.bfloat16, torch.float16):
        return False
    if capability not in _APB_PUBLIC_ACTIVATION_CAPABILITIES:
        return False
    # B200 whole-op register pressure grows sharply above D=64. Only the
    # shortest single-batch cases still repay the fused launch at that width.
    if capability == (10, 0) and head_dim > 64:
        return batch == 1 and sequence < 192
    # At short sequence lengths, eliminating the pair/SDPA launch boundary is
    # the dominant effect on both validated architectures.
    if sequence <= 256:
        return True
    # Beyond N=256, extra batch parallelism lets the vendor attention path
    # amortize its launches and beat the whole-operation kernel.
    if batch > 1:
        return False
    if capability == (10, 0):
        if dtype == torch.float16:
            # Locked-clock B200 sweeps keep whole-op through N=512. Pair+SDPA
            # first wins at N=640 for D_z=256, H=4 and at N=768 for D_z=128 with
            # sufficiently many medium-width heads.
            if sequence <= 512:
                return head_dim <= 64
            prefer_pair = (
                sequence >= 768
                and pair_dim == 128
                and 32 < head_dim <= 64
                and num_heads >= 14
            ) or (
                sequence >= 640
                and pair_dim == 256
                and head_dim <= 64
                and num_heads == 4
            )
            if prefer_pair:
                return False
        if sequence > 1024:
            return head_dim <= 16 or (
                pair_dim == 256 and num_heads <= 12 and head_dim <= 64
            )
        return head_dim <= 64 and (sequence < 512 or pair_dim == 256 or num_heads < 16)
    if capability == (9, 0):
        return sequence <= 512 or (pair_dim == 256 and head_dim <= 64) or head_dim <= 16
    return False


def _flash_inference_profitable(
    q: torch.Tensor,
    z: torch.Tensor,
    compute_capability: tuple[int, int] | None,
) -> bool:
    """Select whole-op inference using the shared metadata-level policy.

    Args:
        q: Projected query of shape ``[B * M, H, N, DH]``.
        z: Raw pair representation of shape ``[B, N, N, D_z]``.
        compute_capability: CUDA ``(major, minor)`` of the pair device.
    """
    batch, num_heads, sequence, head_dim = q.shape
    return _flash_inference_profitable_shape(
        dtype=q.dtype,
        capability=compute_capability,
        batch=batch,
        num_heads=num_heads,
        sequence=sequence,
        head_dim=head_dim,
        pair_dim=z.shape[-1],
    )


def _flash_inference_materialization_profitable(z: torch.Tensor) -> bool:
    """Materialize projected views only in the measured pair-dim-256 bucket.

    Args:
        z: Raw pair representation of shape ``[B, N, N, D_z]``.
    """
    return z.shape[-1] == 256


def _pair_full_apb_inference_profitable(
    q: torch.Tensor,
    z: torch.Tensor,
    compute_capability: tuple[int, int] | None,
    *,
    is_cached_z_proj: bool = False,
) -> bool:
    """Select the general SM90/B200 pair-plus-SDPA inference route.

    Args:
        q: Projected query of shape ``[B * M, H, N, DH]``. ``q.shape[3]`` is
            ``DH``, and ``q.shape[0]`` must equal the pair batch, so a
            multiplicity greater than one keeps this route native.
        z: Raw pair representation of shape ``[B, N, N, D_z]``, or the cached
            projected bias of shape ``[B, H, N, N]`` when ``is_cached_z_proj``
            is true.
        compute_capability: CUDA ``(major, minor)`` of the pair device.
        is_cached_z_proj: ``z`` is an already-projected ``[B, H, N, N]`` bias.
            Its trailing axis is ``N``, not ``D_z``, so the raw pair-width
            check does not apply and the pair kernel skips the pair LayerNorm
            and linear projection.
    """
    return (
        compute_capability in _APB_PUBLIC_ACTIVATION_CAPABILITIES
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.shape[0] == z.shape[0]
        and 8 <= q.shape[3] <= 64
        and q.shape[3] % 8 == 0
        and (is_cached_z_proj or z.shape[-1] in (128, 256))
    )


def _pair_full_apb_training_profitable(
    q: torch.Tensor,
    z: torch.Tensor,
    compute_capability: tuple[int, int] | None,
    *,
    is_cached_z_proj: bool = False,
) -> bool:
    """Keep pair-plus-SDPA training on the validated SM90 envelope.

    Args:
        q: Projected query of shape ``[B * M, H, N, DH]``; ``q.shape[2]`` is
            ``N`` and ``q.shape[3]`` is ``DH``.
        z: Raw pair representation of shape ``[B, N, N, D_z]``, or the cached
            projected bias of shape ``[B, H, N, N]`` when ``is_cached_z_proj``
            is true.
        compute_capability: CUDA ``(major, minor)`` of the pair device.
        is_cached_z_proj: See ``_pair_full_apb_inference_profitable``.
    """
    return (
        compute_capability == (9, 0)
        and q.dtype == torch.bfloat16
        and q.shape[0] == z.shape[0]
        and q.shape[2] <= 384
        and 8 <= q.shape[3] <= 64
        and q.shape[3] % 8 == 0
        and (is_cached_z_proj or z.shape[-1] in (128, 256))
    )


def _wholeop_sequence_profitable(
    sequence: int,
    compute_capability: tuple[int, int] | None,
    fallback_threshold: int,
) -> bool:
    """Apply the constant whole-operation cutoff before and after projection."""
    return (
        compute_capability in _APB_PUBLIC_ACTIVATION_CAPABILITIES
        and sequence > fallback_threshold
    )


def _wholeop_training_profitable(
    *,
    batch: int,
    num_heads: int,
    sequence: int,
    compute_capability: tuple[int, int] | None,
    fallback_threshold: int,
) -> bool:
    """Apply the measured whole-operation training profitability policy."""
    if not _wholeop_sequence_profitable(
        sequence,
        compute_capability,
        fallback_threshold,
    ):
        return False
    if compute_capability == (10, 0):
        return True
    return compute_capability == (9, 0) and batch * num_heads * sequence >= 512


def _wholeop_preprojection_profitable(
    single_repr: torch.Tensor,
    pair_repr: torch.Tensor,
    num_heads: int,
    projected_channels: int,
    training: bool,
    compute_capability: tuple[int, int] | None,
    fallback_threshold: int,
    *,
    preprojection_supported: bool,
) -> bool:
    """Select whole-op flash once from validated raw-input metadata.

    ``preprojection_supported`` is the runtime's complete raw-input support
    check. When it is true, the tensor ranks, square geometry, projection
    width, dtype, and architecture have already been validated, so the
    remaining decision is only the measured profitability policy.

    Args:
        single_repr: Raw single representation of shape ``[B * M, N, D]``;
            ``N`` is read from axis 1.
        pair_repr: Raw pair representation of shape ``[B, N, N, D_z]``. This
            route is never selected for a cached ``[B, H, N, N]`` bias, which
            the caller excludes before calling.
        num_heads: Head count ``H``.
        projected_channels: Attention projection width ``H * DH``.
        training: Whether any input requires gradients.
        compute_capability: CUDA ``(major, minor)`` of the pair device.
        fallback_threshold: Eager short-sequence cutoff in tokens.
        preprojection_supported: Runtime raw-input support verdict.
    """
    if not preprojection_supported:
        return False
    sequence = single_repr.shape[1]
    if training:
        return _wholeop_training_profitable(
            batch=pair_repr.shape[0],
            num_heads=num_heads,
            sequence=sequence,
            compute_capability=compute_capability,
            fallback_threshold=fallback_threshold,
        )
    if not _wholeop_sequence_profitable(
        sequence,
        compute_capability,
        fallback_threshold,
    ):
        return False
    activation_dtype = (
        torch.get_autocast_dtype("cuda")
        if torch.is_autocast_enabled("cuda")
        else single_repr.dtype
    )
    batch = pair_repr.shape[0]
    return _flash_inference_profitable_shape(
        dtype=activation_dtype,
        capability=compute_capability,
        batch=batch,
        num_heads=num_heads,
        sequence=sequence,
        head_dim=projected_channels // num_heads,
        pair_dim=pair_repr.shape[-1],
    )


def _pair_full_apb_preprojection_profitable(
    single_repr: torch.Tensor,
    pair_repr: torch.Tensor,
    num_heads: int,
    projected_channels: int,
    training: bool,
    compute_capability: tuple[int, int] | None,
    is_cached_z_proj: bool = False,
) -> bool:
    """Check the pair-plus-SDPA route before materializing Q/K/V projections.

    Args:
        single_repr: Raw single representation of shape ``[B * M, N, D]``.
        pair_repr: Raw pair representation of shape ``[B, N, N, D_z]``, or the
            cached projected bias of shape ``[B, H, N, N]`` when
            ``is_cached_z_proj`` is true. The cached branch unpacks
            ``[batch, cached_heads, sequence, column_count]`` and requires
            ``cached_heads == num_heads``; the raw branch unpacks
            ``[batch, sequence, column_count, pair_dim]`` and requires
            ``pair_dim in (128, 256)``.
        num_heads: Head count ``H``.
        projected_channels: Attention projection width ``H * DH``.
        training: Whether any input requires gradients.
        compute_capability: CUDA ``(major, minor)`` of the pair device.
        is_cached_z_proj: ``pair_repr`` is already projected, so the pair
            LayerNorm and linear projection are skipped downstream.
    """
    if pair_repr.device.type != "cuda":
        return False
    if compute_capability not in _APB_PUBLIC_ACTIVATION_CAPABILITIES:
        return False
    if torch.is_autocast_enabled("cuda"):
        activation_dtype = torch.get_autocast_dtype("cuda")
        # Native autocast converts FP32 activations or keeps the active low
        # precision dtype. Do not silently narrow FP64, integral, or a different
        # low-precision source at the optimized boundary.
        if single_repr.dtype not in (torch.float32, activation_dtype):
            return False
        if pair_repr.dtype not in (torch.float32, activation_dtype):
            return False
    else:
        activation_dtype = single_repr.dtype
    if activation_dtype not in (torch.bfloat16, torch.float16):
        return False
    if (
        single_repr.ndim != 3
        or pair_repr.ndim != 4
        or num_heads <= 0
        or projected_channels <= 0
        or projected_channels % num_heads != 0
    ):
        return False
    if is_cached_z_proj:
        batch, cached_heads, sequence, column_count = pair_repr.shape
        if cached_heads != num_heads:
            return False
        pair_width_supported = True
    else:
        batch, sequence, column_count, pair_dim = pair_repr.shape
        pair_width_supported = pair_dim in (128, 256)
    token_batch, token_sequence, _ = single_repr.shape
    if sequence != column_count or token_sequence != sequence:
        return False
    head_dim = projected_channels // num_heads
    return (
        token_batch == batch
        and 8 <= head_dim <= 64
        and head_dim % 8 == 0
        and pair_width_supported
        and (
            not training
            or (
                compute_capability == (9, 0)
                and activation_dtype == torch.bfloat16
                and sequence <= 384
            )
        )
    )
