# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
#

"""PyTorch allocation and launch boundary for the APB Triton kernels."""

from typing import NamedTuple

import torch
import triton

from cuequivariance_ops.triton._apb_flash_b200 import (
    _b200_dq_warps,
    _b200_fwd_attn_warps,
    _b200_pair_waves,
    _b200_use_midseq_stack,
    _use_pair_sufficient_stats,
)
from cuequivariance_ops.triton._apb_flash_backward import (
    _PAIR_BR,
    _attn_dkdv_native_kernel,
    _attn_dq_dbias_native_kernel,
    _dout_gate_bwd_delta_kernel,
    _gate_bwd_delta_gen_kernel,
    _grad_wbias_reduce_gen_kernel,
    _pair_bwd_kernel,
    _pair_sufficient_stats_finalize_kernel,
    _reduce_rows2_kernel,
)
from cuequivariance_ops.triton._apb_flash_common import _matmul_kernel
from cuequivariance_ops.triton._apb_flash_forward import (
    _PAIRF_BR,
    _PAIRF_H100_MIN_SEQ,
    _PAIRF_NW,
    _PAIRFP_BR,
    _PAIRFP_NS,
    _PAIRFP_NW,
    _PAIRFP_WAVES,
    _attn_fwd_save_fused_gate_kernel,
    _attn_fwd_save_kernel,
    _pair_bias_only_fwd_kernel,
    _pair_bias_only_fwd_persist_kernel,
    _pair_update_finalize_masked_bias_kernel,
)
from cuequivariance_ops_torch._triton_op_compat import wrap_triton
from cuequivariance_ops_torch.utils import get_cuda_device_capability

_MM_OUT_DTYPE_SUPPORTED = "dtype" in torch.ops.aten.mm.overloads()

# Launch schedule of ``_pair_update_finalize_masked_bias_kernel`` per exact
# compute capability: (BLOCK_R rows, TILE_K features, num_warps, num_stages).
# Admission lives in ``_apb_route_policy._pair_update_finalize_admits``; this is
# only how an admitted launch is tiled. (9, 0) and (10, 0) share the schedule
# measured on each (H200 / B200: best single schedule of the sweep, geomean
# loss 0.02% vs per-cell best); (12, 0) wants the wider row tile (RTX PRO 6000:
# at most 0.08% off the per-cell best, where (32, 32, 4, 3) loses up to 4.6%).
_PAIR_UPDATE_FINALIZE_SCHEDULES = {
    (9, 0): (32, 32, 4, 3),
    (10, 0): (32, 32, 4, 3),
    (12, 0): (64, 32, 4, 3),
}

# The fixed 32x128x64 projection matmul uses 110,592 bytes of shared memory at
# four stages. Devices below that compiled limit use three stages.
_MATMUL_FOUR_STAGE_SHARED_BYTES = 110_592


def _pair_forward_persistent_min_sequence(
    compute_capability: tuple[int, int], num_heads: int
) -> int | None:
    """Return the measured persistent pair-forward threshold for this device."""
    if compute_capability == (10, 0):
        return 1280 if num_heads == 16 else 2048
    if compute_capability == (9, 0):
        return _PAIRF_H100_MIN_SEQ
    return None


class _TiledPairSchedule(NamedTuple):
    """Launch schedule of the three-sub-tile RMSNorm D_z=384 training path."""

    pair_fwd_block_r: int
    pair_fwd_num_warps: int
    pair_fwd_num_stages: int
    attn_fwd_block_m: int  # forward attention row tile when saving for backward
    dq_block_m: int
    dkdv_num_stages: int
    pair_bwd_block_r: int
    pair_bwd_num_warps: int


# The whole SM90 recipe, measured at the admitted cell (see
# ``_apb_route_policy._sm90_apb_training_admits``). The kernels are generic in
# the row count; only this tiling is SM90-specific.
_SM90_TILED_PAIR_SCHEDULE = _TiledPairSchedule(
    pair_fwd_block_r=64,
    pair_fwd_num_warps=4,
    pair_fwd_num_stages=3,
    attn_fwd_block_m=64,
    dq_block_m=16,
    dkdv_num_stages=2,
    pair_bwd_block_r=32,
    pair_bwd_num_warps=8,
)


def _tiled_pair_path(is_rms: bool, pair_dim: int) -> bool:
    """Return whether the launch uses the three-sub-tile kernels (D_z=384).

    RMSNorm exists only as that path and that path is RMSNorm-only (the
    kernels static-assert both), so the two facts must agree; the public
    dispatcher never routes a mismatch here.
    """
    if is_rms != (pair_dim == 384):
        raise ValueError(
            "APB flash RMSNorm is the D_z=384 three-sub-tile path, which is "
            "RMSNorm-only; LayerNorm uses D_z in {128, 256}"
        )
    return pair_dim == 384


def _has_fp32_parameter(*tensors) -> bool:
    return any(t is not None and t.dtype == torch.float32 for t in tensors)


# Forward and backward stage different element widths. Forward keeps K/V in
# BF16/FP16 and stages only the score/bias tile in FP32; dQ promotes K/V for its
# TF32 dot products. Model them separately so forward does not inherit dQ's
# conservative four-byte K/V accounting.
def _device_smem_limit(dev) -> int:
    try:
        props = torch.cuda.get_device_properties(dev)
        return int(
            getattr(props, "shared_memory_per_block_optin", 0)
            or props.shared_memory_per_block
        )
    except Exception:
        return 227 * 1024  # sm_90/sm_100 conservative floor


def _fit_num_stages(
    dev, per_stage_bytes: int, want_stages: int, margin: int = 4096
) -> int:
    """Largest pipeline depth in [1, want_stages] whose staged SRAM tiles fit the device
    smem cap (margin covers the non-staged accumulator/scalar tiles). Pure resource guard:
    num_stages never changes numerics, and this only lowers a config that would otherwise
    exceed smem (for small N the loop trip count is already < want_stages, so it is free)."""
    if per_stage_bytes <= 0:
        return max(1, int(want_stages))
    budget = _device_smem_limit(dev) - int(margin)
    return max(1, min(int(want_stages), budget // int(per_stage_bytes)))


def _dq_per_stage_bytes(bn: int, dq_bm: int, bd: int) -> int:
    # Saved K/V are low precision; the dQ kernel stages their promoted FP32 tiles.
    return (2 * bn * bd + dq_bm * bn) * 4


def _fwd_per_stage_bytes(bn: int, fwd_bm: int, bd: int) -> int:
    # K/V are two bytes each; the score/bias tile remains FP32.
    return 2 * bn * bd * 2 + fwd_bm * bn * 4


def _dkdv_per_stage_bytes(
    bm: int, dkdv_bn: int, bd: int, do_dtype: torch.dtype = torch.float32
) -> int:
    # dK stages two-byte q/ds. dV stages p/dO in their selected dot dtype:
    # FP32 for default BF16 saves, low precision for FP16 or save_lowp BF16.
    tile_elements = bm * (bd + dkdv_bn)
    dv_operand_bytes = 4 if do_dtype == torch.float32 else 2
    return tile_elements * (2 + dv_operand_bytes)


def _matmul_num_stages(dev) -> int:
    """Fit the fixed projection matmul to the device shared-memory capacity."""
    return 3 if _device_smem_limit(dev) < _MATMUL_FOUR_STAGE_SHARED_BYTES else 4


def flash_smem_ok(DH: int, N: int, dev=None) -> bool:
    """True iff the flash whole-op FORWARD and BACKWARD kernels fit device shared memory at
    >=1 pipeline stage for this head_dim/seq. The op gate calls this to fall back (never
    crash) on head_dims too large for even a single-stage launch. Mirrors the per-launch
    block-size heuristics in run_fwd_narrow / run_bwd_narrow -- keep in sync with them."""
    # Triton tensor-core dot requires K >= 16. Head dimensions below 16 are padded and
    # masked exactly like other non-power-of-two tails (for example DH=24 -> BD=32).
    bd = max(16, triton.next_power_of_2(int(DH)))
    limit = _device_smem_limit(dev) - 4096
    attn_bm = 16 if N <= 128 else 32  # forward BLOCK_M
    dq_bm = 64 if N >= 128 else 16
    dkdv_bn = 64 if N >= 512 else 32
    return (
        _fwd_per_stage_bytes(64, attn_bm, bd) <= limit
        and _dq_per_stage_bytes(64, dq_bm, bd) <= limit  # dq backward: fp32 k, v, bias
        # No dtype is available at the public gate, so use the conservative
        # default for BF16 training's FP32 p/dO path.
        and _dkdv_per_stage_bytes(64, dkdv_bn, bd) <= limit
    )


def _launch_matmul(
    A,
    B,
    C,
    M,
    N,
    K,
    lda,
    ldb,
    ldc,
    a_t=False,
    b_t=False,
    add_c=False,
    use_lowp_mma=False,
    bias=None,
    round_before_bias=False,
):
    bm = 32
    bn = 128
    bk = 64
    grid = (triton.cdiv(M, bm), triton.cdiv(N, bn))
    _matmul_kernel[grid](
        A,
        B,
        C,
        C if bias is None else bias,
        M,
        N,
        K,
        lda,
        ldb,
        ldc,
        a_t,
        b_t,
        add_c,
        HAS_BIAS=bias is not None,
        ROUND_BEFORE_BIAS=round_before_bias,
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        USE_LOWP_MMA=use_lowp_mma,
        num_warps=4,
        num_stages=_matmul_num_stages(A.device),
    )


def run_pair_update_finalize_masked_attention_bias_narrow(
    pair_repr,
    transition,
    mask,
    w_ln_z,
    w_proj_z,
    b_proj_z,
    eps=1.0e-5,
    inf=1.0e6,
):
    """Launch the fused pair residual + next masked APB bias.

    The public producer is the one admission boundary
    (``_pair_update_finalize_contract``); this launcher trusts it and only
    tiles the kernel with the device's measured schedule. The kernel is itself
    generic in ``B``, ``N``, ``D_z`` and ``H <= BLOCK_H``.
    """
    B, N, _, DZ = pair_repr.shape
    H = w_proj_z.shape[0]
    pair_rows = B * N * N
    block_r, tile_k, num_warps, num_stages = _PAIR_UPDATE_FINALIZE_SCHEDULES[
        get_cuda_device_capability(pair_repr.device)
    ]
    # Triton launches on the current device and its selected stream.
    with torch.cuda.device(pair_repr.device):
        updated = torch.empty_like(pair_repr)
        bias = torch.empty((B, H, N, N), device=pair_repr.device, dtype=torch.bfloat16)
        wrap_triton(_pair_update_finalize_masked_bias_kernel)[
            (triton.cdiv(pair_rows, block_r),)
        ](
            pair_repr.view(pair_rows, DZ),
            transition.view(pair_rows, DZ),
            mask,
            w_ln_z,
            w_proj_z,
            b_proj_z if b_proj_z is not None else w_proj_z,
            updated.view(pair_rows, DZ),
            bias,
            pair_rows,
            N,
            BLOCK_R=block_r,
            TILE_K=tile_k,
            BLOCK_H=max(16, triton.next_power_of_2(H)),
            H=H,
            DZ=DZ,
            EPS=eps,
            INF=inf,
            HAS_BZ=b_proj_z is not None,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return updated, bias


def run_fwd_narrow(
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
    b_proj_z=None,
    b_proj_g=None,
    b_proj_o=None,
    attn_scale=None,
    save_for_backward=True,
    norm_kind="layer_norm",
    save_lowp=False,
):
    """Launch narrow fused APB forward and return its saved backward state."""
    if norm_kind not in ("layer_norm", "rms_norm"):
        raise ValueError(f"unsupported norm_kind {norm_kind!r}")
    is_rms = norm_kind == "rms_norm"
    if is_rms and b_ln_z is not None:
        raise ValueError("rms_norm has no pair-normalization bias; pass b_ln_z=None")
    B, H, S, DH = q.shape
    C = H * DH
    DZ = z.shape[-1]
    SCALE = float(DH**-0.5 if attn_scale is None else attn_scale)
    BH = 16
    BD = max(16, triton.next_power_of_2(DH))
    N = S
    M = B * S
    pair_rows = B * S * S
    dev = q.device
    fp32_params = _has_fp32_parameter(
        w_proj_z, w_proj_g, w_proj_o, w_ln_z, b_ln_z, b_proj_z, b_proj_g, b_proj_o
    )
    compute_capability = torch.cuda.get_device_capability(dev)
    tiled_pair = _tiled_pair_path(is_rms, DZ)
    tiled = _SM90_TILED_PAIR_SCHEDULE

    # Under low-precision autocast, module parameters remain FP32. Direct Triton loads preserve
    # correctness but repeatedly convert the same projection / LayerNorm weights for
    # every pair row or token. Materialize the weights once for the forward shapes where
    # reuse repays the cast launch. This happens *inside* the opaque custom forward op:
    # autograd still passes the original FP32 parameters to run_bwd_narrow, avoiding an
    # otherwise-visible cast-backward kernel and FP32 gradient buffer on the critical
    # backward path.
    fwd_w_proj_z = w_proj_z
    fwd_w_ln_z = w_ln_z
    fwd_b_ln_z = b_ln_z
    fwd_w_proj_g = w_proj_g
    if fp32_params and ((DZ == 256 and N >= 256) or tiled_pair):
        fwd_w_proj_z = w_proj_z.to(q.dtype)
        # Tiled RMSNorm rounds gamma to BF16 for both FP32 and BF16 pair storage.
        fwd_w_ln_z = w_ln_z.to(q.dtype)
        fwd_b_ln_z = b_ln_z.to(q.dtype) if b_ln_z is not None else None
    if fp32_params and 384 <= N <= 512 and B * N >= 1024:
        fwd_w_proj_g = w_proj_g.to(q.dtype)

    # Attention reads contiguous native [B,H,N,DH] q/k/v tensors via runtime strides.
    s_flat = s.reshape(M, C).contiguous()
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    sqb, sqh, sqm = H * N * DH, N * DH, DH  # native [B,H,N,DH] contiguous strides
    z_flat = z.reshape(pair_rows, DZ).contiguous()
    mask = mask.contiguous()

    saved_rows = pair_rows if save_for_backward else 1
    # RMSNorm has no mean; the kernels never write this slot, so hand back a
    # defined one-element placeholder instead of uninitialized memory.
    pair_mean = (
        torch.zeros((1,), device=dev, dtype=torch.float32)
        if is_rms
        else torch.empty((saved_rows,), device=dev, dtype=torch.float32)
    )
    pair_rstd = torch.empty((saved_rows,), device=dev, dtype=torch.float32)
    # Match the public pair-bias dtype. Values representable in BF16 may exceed FP16's
    # range, so conversion to q.dtype happens only at this final output boundary.
    bias = torch.empty((B, H, N, N), device=dev, dtype=q.dtype)
    b200 = compute_capability == (10, 0)
    # The persistent pair-forward kernel wins for D_z=128 once enough rows amortize
    # scheduling. D_z=256 doubles its per-row projection work and remains slower across
    # the measured H100/B200 validation range (through N=6144 on B200).
    persist_min = _pair_forward_persistent_min_sequence(compute_capability, H)
    _use_persist = persist_min is not None and DZ == 128 and N >= persist_min
    if _use_persist:
        _ptgt = max(
            1,
            torch.cuda.get_device_properties(dev).multi_processor_count * _PAIRFP_WAVES,
        )
        _rpp = max(
            _PAIRFP_BR,
            triton.cdiv(triton.cdiv(pair_rows, _ptgt), _PAIRFP_BR) * _PAIRFP_BR,
        )
        _progs = triton.cdiv(pair_rows, _rpp)
        _pair_bias_only_fwd_persist_kernel[(_progs,)](
            z_flat,
            fwd_w_proj_z,
            fwd_w_ln_z,
            fwd_b_ln_z,
            fwd_w_proj_z if b_proj_z is None else b_proj_z,
            bias,
            pair_mean,
            pair_rstd,
            pair_rows,
            N,
            ROWS_PER_PROG=_rpp,
            BLOCK_R=_PAIRFP_BR,
            BLOCK_P=DZ,
            BLOCK_H=BH,
            H=H,
            DZ=DZ,
            HAS_BZ=b_proj_z is not None,
            FP32_PARAMS=fp32_params,
            STORE_STATS=save_for_backward,
            num_warps=_PAIRFP_NW,
            num_stages=_PAIRFP_NS,
        )
    else:
        if tiled_pair:
            pair_block_p = 128
            pair_fwd_br = tiled.pair_fwd_block_r
            pair_num_warps = tiled.pair_fwd_num_warps
            pair_fwd_kwargs = {"num_stages": tiled.pair_fwd_num_stages}
        else:
            pair_block_p = DZ
            pair_fwd_br = _PAIRF_BR
            pair_num_warps = _PAIRF_NW
            pair_fwd_kwargs = {}
        _pair_bias_only_fwd_kernel[(triton.cdiv(pair_rows, pair_fwd_br),)](
            z_flat,
            fwd_w_proj_z,
            fwd_w_ln_z,
            # RMSNorm never loads LN_B; any valid pointer stands in for None.
            fwd_b_ln_z if fwd_b_ln_z is not None else fwd_w_ln_z,
            fwd_w_proj_z if b_proj_z is None else b_proj_z,
            bias,
            pair_mean,
            pair_rstd,
            pair_rows,
            N,
            BLOCK_R=pair_fwd_br,
            BLOCK_P=pair_block_p,
            BLOCK_H=BH,
            H=H,
            DZ=DZ,
            HAS_BZ=b_proj_z is not None,
            FP32_PARAMS=fp32_params,
            BF16_MMA=tiled_pair,
            STORE_STATS=save_for_backward,
            IS_RMSNORM=is_rms,
            num_warps=pair_num_warps,
            **pair_fwd_kwargs,
        )
    # `bias` is z_proj; the attention kernel applies the mask separately.
    lse = torch.empty(
        (B, H, N) if save_for_backward else (1,), device=dev, dtype=torch.float32
    )
    # O/g use FP32 for default BF16 saves, q.dtype for FP16 or save_lowp;
    # backward allocates dO in the saved O dtype.
    saved_dtype = q.dtype if q.dtype == torch.float16 or save_lowp else torch.float32
    o = torch.empty(
        (M, C) if save_for_backward else (1,), device=dev, dtype=saved_dtype
    )
    y = torch.empty((M, C), device=dev, dtype=q.dtype)
    save_or_use_g = save_for_backward or N > 512
    g = torch.empty((M, C) if save_or_use_g else (1,), device=dev, dtype=saved_dtype)
    if save_for_backward and tiled_pair:
        attn_bm = tiled.attn_fwd_block_m
    else:
        attn_bm = 16 if N <= 128 else 32
    if b200:
        attn_programs = B * H * ((N + attn_bm - 1) // attn_bm)
        sm_count = torch.cuda.get_device_properties(dev).multi_processor_count
        attn_num_warps = _b200_fwd_attn_warps(attn_programs, B * N * DH, sm_count)
    else:
        attn_num_warps = 4
    # Forward stages low-precision K/V and FP32 score/bias tiles. dQ has a
    # distinct, larger FP32-K/V model below.
    fwd_stages = _fit_num_stages(dev, _fwd_per_stage_bytes(64, attn_bm, BD), 3)
    # Fold the gate matmul into launch-bound small-N attention. Large N keeps the
    # standalone matmul; both paths add b_proj_g before the sigmoid.
    has_bg = b_proj_g is not None
    bg_ptr = b_proj_g if has_bg else w_proj_g
    if N <= 512:
        _attn_fwd_save_fused_gate_kernel[(triton.cdiv(N, attn_bm), B * H)](
            q,
            k,
            v,
            s_flat,
            fwd_w_proj_g,
            bias,
            mask,
            lse,
            o,
            y,
            g,
            sqb,  # stride_qb (native [B,H,N,DH])
            sqh,  # stride_qh
            sqm,  # stride_qm
            sqb,  # stride_vb (v shares q's native layout)
            sqh,  # stride_vh
            sqm,  # stride_vm
            bg_ptr,  # bias-support: b_proj_g (or dummy when HAS_BG=False)
            N,
            BLOCK_M=attn_bm,
            BLOCK_N=64,
            BLOCK_D=BD,
            BLOCK_K=128,
            H=H,
            DH=DH,
            C=C,
            SCALE=SCALE,
            INF=1.0e6,
            HAS_BG=has_bg,
            ROUND_FP16=q.dtype == torch.float16,
            FP32_PARAMS=fp32_params,
            SAVE_ACTIVATIONS=save_for_backward,
            num_warps=attn_num_warps,
            num_stages=fwd_stages,
        )
    else:
        # gate projection g = s @ w_proj_g^T (raw s; NO node-LN)
        _launch_matmul(
            s_flat,
            fwd_w_proj_g,
            g,
            M,
            C,
            C,
            C,
            C,
            C,
            a_t=False,
            b_t=True,
            use_lowp_mma=True,
            bias=b_proj_g,
        )
        _attn_fwd_save_kernel[(triton.cdiv(N, attn_bm), B * H)](
            q,
            k,
            v,
            g,
            bias,
            mask,
            lse,
            o,
            y,
            sqb,  # stride_qb (native [B,H,N,DH])
            sqh,  # stride_qh
            sqm,  # stride_qm
            sqb,  # stride_vb (v shares q's native layout)
            sqh,  # stride_vh
            sqm,  # stride_vm
            N,
            BLOCK_M=attn_bm,
            BLOCK_N=64,
            BLOCK_D=BD,
            H=H,
            DH=DH,
            C=C,
            SCALE=SCALE,
            INF=1.0e6,
            ROUND_FP16=q.dtype == torch.float16,
            SAVE_ACTIVATIONS=save_for_backward,
            num_warps=attn_num_warps,
            num_stages=fwd_stages,
        )

    # output projection out = y @ w_proj_o^T
    if tiled_pair:
        # On this cell the generic 32x128x64 Triton GEMM runs at ~74 TFLOP/s
        # (24 us) against ~8 us for the library GEMM. Low-precision operands,
        # FP32 accumulation, bias in the GEMM epilogue before the single output
        # rounding: the native reference's F.linear rounding point.
        w_o_lowp = w_proj_o.to(q.dtype)
        if b_proj_o is None:
            out = torch.mm(y, w_o_lowp.t())
        else:
            out = torch.addmm(b_proj_o.to(q.dtype), y, w_o_lowp.t())
    else:
        out = torch.empty((M, C), device=dev, dtype=q.dtype)
        _launch_matmul(
            y,
            w_proj_o,
            out,
            M,
            C,
            C,
            C,
            C,
            C,
            a_t=False,
            b_t=True,
            use_lowp_mma=True,
            bias=b_proj_o,
            round_before_bias=True,
        )
    # b_proj_o affects only the returned output, not the saved pre-projection tensors.
    return (
        out.view(B, N, C),
        bias,
        lse,
        o,
        y,
        g,
        pair_mean,
        pair_rstd,
    )


def run_bwd_narrow(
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
    d_out,
    b_proj_z=None,
    b_proj_g=None,
    b_proj_o=None,
    attn_scale=None,
    norm_kind="layer_norm",
):
    """Launch narrow fused APB backward from the forward-saved state."""
    if norm_kind not in ("layer_norm", "rms_norm"):
        raise ValueError(f"unsupported norm_kind {norm_kind!r}")
    is_rms = norm_kind == "rms_norm"
    if is_rms and b_ln_z is not None:
        raise ValueError("rms_norm has no pair-normalization bias; pass b_ln_z=None")
    B, H, S, DH = q.shape
    C = H * DH
    DZ = z.shape[-1]
    SCALE = float(DH**-0.5 if attn_scale is None else attn_scale)
    BH = 16
    BD = max(16, triton.next_power_of_2(DH))
    N = S
    M = B * S
    pair_rows = B * S * S
    dev = q.device
    fp32_params = _has_fp32_parameter(
        w_proj_z, w_proj_g, w_proj_o, w_ln_z, b_ln_z, b_proj_z, b_proj_g, b_proj_o
    )

    s_flat = s.reshape(M, C).contiguous()
    z_flat = z.reshape(pair_rows, DZ).contiguous()
    # Backward consumes contiguous native [B,H,N,DH] q/k/v tensors directly.
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    mask = mask.contiguous()
    d_out_flat = d_out.reshape(M, C).contiguous()
    do = torch.empty((M, C), device=dev, dtype=o.dtype)  # grad wrt attention output
    dg = torch.empty((M, C), device=dev, dtype=q.dtype)  # grad wrt gate projection
    delta = torch.empty((B, H, N), device=dev, dtype=torch.float32)
    grad_q = torch.empty_like(q)
    grad_k = torch.empty_like(k)
    grad_v = torch.empty_like(v)
    dbias = torch.empty_like(bias)
    pmat = torch.empty_like(bias)

    capability = torch.cuda.get_device_capability(dev)
    b200_attn_bwd = capability == (10, 0)
    tiled_pair = _tiled_pair_path(is_rms, DZ)
    tiled = _SM90_TILED_PAIR_SCHEDULE
    use_dkdv_bn128 = b200_attn_bwd and (
        (H == 16 and DH == 24 and N < 512 and B * N >= 384)
        or (H == 16 and DH == 48 and N >= 384)
    )
    # The deeper stack wins in B1 and batched padded-D32 mid-sequence regimes;
    # head/plane limits bound the latter's resource pressure. The existing BN128
    # dK/dV regime is already resource-heavy and keeps its default stack.
    b200_midseq_stack = b200_attn_bwd and _b200_use_midseq_stack(
        B, H, BD, N, use_dkdv_bn128
    )
    attn_bm = 8 if b200_midseq_stack else (16 if N <= 128 else 32)
    bn = 64
    sm_count = torch.cuda.get_device_properties(dev).multi_processor_count
    # Fuse the output-projection dgrad with gate backward when the original BM32xBN128
    # GEMM supplies at most one third of a B200 wave. Non-power-of-two head tiles are admitted at
    # the launch floor (N<=128), while larger padded heads retain the efficient generic
    # GEMM. C<=128 covers the low-width regime where launch and dy traffic dominate.
    dout_grid = triton.cdiv(M, 32) * triton.cdiv(C, 128)
    use_fused_dout_gate = (
        b200_attn_bwd
        and 3 * dout_grid <= sm_count
        and (N <= 128 or DH == BD or C <= 128)
    )
    if use_fused_dout_gate:
        _dout_gate_bwd_delta_kernel[(triton.cdiv(N, attn_bm), B * H)](
            d_out_flat,
            w_proj_o,
            g,
            o,
            do,
            dg,
            delta,
            N,
            BLOCK_M=attn_bm,
            BLOCK_K=64,
            BLOCK_D=BD,
            H=H,
            DH=DH,
            C=C,
            ROUND_FP16=q.dtype == torch.float16,
            num_warps=4,
            num_stages=3,
        )
    else:
        # dy = d_out @ w_proj_o, then gate backward + FlashAttention row delta.
        if q.dtype == torch.float16 and not fp32_params:
            dy = torch.mm(d_out_flat, w_proj_o)
        elif _MM_OUT_DTYPE_SUPPORTED and not fp32_params:
            dy = torch.mm(d_out_flat, w_proj_o, out_dtype=torch.float32)
        elif _MM_OUT_DTYPE_SUPPORTED and tiled_pair:
            # cuBLAS with FP32 accumulation beats the generic Triton matmul on
            # this cell; the 768x768 cast is the cheapest way to reach it.
            dy = torch.mm(d_out_flat, w_proj_o.to(q.dtype), out_dtype=torch.float32)
        else:
            dy = torch.empty((M, C), device=dev, dtype=torch.float32)
            _launch_matmul(
                d_out_flat,
                w_proj_o,
                dy,
                M,
                C,
                C,
                C,
                C,
                C,
                a_t=False,
                b_t=False,
                use_lowp_mma=True,
            )
        _gate_bwd_delta_gen_kernel[(triton.cdiv(N, attn_bm), B * H)](
            dy,
            g,
            o,
            do,
            dg,
            delta,
            N,
            BLOCK_M=attn_bm,
            BLOCK_D=BD,
            H=H,
            DH=DH,
            C=C,
            ROUND_FP16=q.dtype == torch.float16,
            num_warps=4,
        )
    if N >= 512:
        dq_bm = 32
        dq_stages = 2
    elif N >= 200:
        dq_bm = 32
        dq_stages = 3
    else:
        dq_bm = 64 if N >= 128 else 16
        dq_stages = 3
    # Finer dQ tiles pay off when the default launch supplies at most one third of a
    # B200 wave. This covers underfilled low-B/H grids without penalizing well-filled
    # B2/H16 cases where the extra programs only add overhead.
    dq_programs = B * H * triton.cdiv(N, dq_bm)
    if (
        b200_attn_bwd
        and dq_bm > 16
        and (dq_bm == 64 or BD >= 32)
        and 3 * dq_programs <= sm_count
    ):
        dq_bm = 16
    if b200_midseq_stack:
        dq_bm = 16
        dq_stages = 4
    # High-register small-N attention is launch-underfilled. Fine dQ/dK-dV ownership
    # wins across B1/B2, H4/H8/H12/H16 and D=80/96/128 at N<=128, but regresses once
    # larger batches/sequences already provide enough programs.
    b200_highbd_smalln = b200_attn_bwd and BD == 128 and N <= 128
    if b200_highbd_smalln:
        dq_bm = 8
    if tiled_pair:
        dq_bm = tiled.dq_block_m
    # BLOCK_D = max(16, next_pow2(DH)): large head dimensions pressure shared memory,
    # while the minimum tile width keeps D=8 on the same masked implementation.
    # Clamp the pipeline depth to fit (numerically identical; free when N has < dq_stages iters).
    dq_stages = _fit_num_stages(dev, _dq_per_stage_bytes(bn, dq_bm, BD), dq_stages)
    dq_programs = B * H * triton.cdiv(N, dq_bm)
    dq_num_warps = _b200_dq_warps(dq_programs, BD, C, sm_count) if b200_attn_bwd else 4
    _attn_dq_dbias_native_kernel[(triton.cdiv(N, dq_bm), B * H)](
        q,
        k,
        v,
        do,
        bias,
        mask,
        lse,
        delta,
        grad_q,
        dbias,
        pmat,
        N,
        BLOCK_M=dq_bm,
        BLOCK_N=bn,
        BLOCK_D=BD,
        H=H,
        DH=DH,
        C=C,
        SCALE=SCALE,
        INF=1.0e6,
        ROUND_FP16=q.dtype == torch.float16,
        num_warps=dq_num_warps,
        num_stages=dq_stages,
    )
    dkdv_bn = 128 if use_dkdv_bn128 else (64 if N >= 512 else 32)
    if b200_highbd_smalln:
        dkdv_bn = 16
    # dkdv writes grad_k/grad_v DIRECTLY into native [B,H,N,DH] buffers (no _from_flat).
    # Same smem clamp, using the dV dot width selected from dO storage dtype.
    dkdv_bm = 128 if b200_midseq_stack else 64
    dkdv_stages = (
        4 if b200_midseq_stack else (tiled.dkdv_num_stages if tiled_pair else 3)
    )
    dkdv_stages = _fit_num_stages(
        dev, _dkdv_per_stage_bytes(dkdv_bm, dkdv_bn, BD, do.dtype), dkdv_stages
    )
    _attn_dkdv_native_kernel[(triton.cdiv(N, dkdv_bn), B * H)](
        q,
        do,
        pmat,
        dbias,
        grad_k,
        grad_v,
        N,
        BLOCK_M=dkdv_bm,
        BLOCK_N=dkdv_bn,
        BLOCK_D=BD,
        H=H,
        DH=DH,
        C=C,
        SCALE=SCALE,
        num_warps=4,
        num_stages=dkdv_stages,
    )

    # grad_s = dg @ w_proj_g   (g_proj = s @ w_proj_g^T  ->  d/ds = dg @ w_proj_g)
    if _MM_OUT_DTYPE_SUPPORTED and not fp32_params:
        grad_s_flat = torch.mm(dg, w_proj_g)
    elif tiled_pair:
        # Library GEMM with the rounding of the generic Triton launch it replaces
        # (low-precision operands, FP32 accumulation, one output rounding).
        grad_s_flat = torch.mm(dg, w_proj_g.to(dg.dtype))
    else:
        grad_s_flat = torch.empty((M, C), device=dev, dtype=s_flat.dtype)
        _launch_matmul(
            dg,
            w_proj_g,
            grad_s_flat,
            M,
            C,
            C,
            C,
            C,
            C,
            a_t=False,
            b_t=False,
            use_lowp_mma=fp32_params,
        )
    # grad_w_proj_g = dg^T @ s. GEMM accumulation stays FP32; low-precision
    # parameters receive the final rounded result directly from the GEMM epilogue.
    if _MM_OUT_DTYPE_SUPPORTED and w_proj_g.dtype == torch.float32:
        grad_w_g = torch.mm(dg.transpose(0, 1), s_flat, out_dtype=torch.float32)
    elif _MM_OUT_DTYPE_SUPPORTED:
        grad_w_g = torch.mm(dg.transpose(0, 1), s_flat)
    else:
        grad_w_g = torch.empty_like(w_proj_g)
        _launch_matmul(dg, s_flat, grad_w_g, C, C, M, C, C, C, a_t=True, b_t=False)
    # grad_w_proj_o = d_out^T @ y
    if _MM_OUT_DTYPE_SUPPORTED and w_proj_o.dtype == torch.float32:
        grad_w_o = torch.mm(d_out_flat.transpose(0, 1), y, out_dtype=torch.float32)
    elif _MM_OUT_DTYPE_SUPPORTED:
        grad_w_o = torch.mm(d_out_flat.transpose(0, 1), y)
    else:
        grad_w_o = torch.empty_like(w_proj_o)
        _launch_matmul(d_out_flat, y, grad_w_o, C, C, M, C, C, C, a_t=True, b_t=False)

    # pair backward: grad_z + grad_ln_pair partials + grad_w_bias partials from ONE pair read
    b200_h16_p128 = b200_attn_bwd and H == 16 and DZ == 128
    # On B200 with D_z=128, four warps win across sequence lengths for H<=12. H16 is a
    # distinct register-pressure regime: four warps needs enough pair rows to fill
    # the GPU, but sharply regresses from N=512 onward, where eight warps wins.
    use_four_pair_warps = (
        b200_attn_bwd
        and DZ == 128
        and (H <= 12 or (H == 16 and N < 512 and pair_rows >= 2 * 128 * 128))
    )
    pair_num_warps = 4 if use_four_pair_warps else 8
    grad_z_flat = torch.empty((pair_rows, DZ), device=dev, dtype=z.dtype)
    pair_waves = (
        _b200_pair_waves(pair_rows, pair_num_warps, sm_count) if b200_attn_bwd else 1
    )
    _ptarget = pair_waves * sm_count
    pair_rpp = max(
        _PAIR_BR, triton.cdiv(triton.cdiv(pair_rows, _ptarget), _PAIR_BR) * _PAIR_BR
    )
    pair_progs = triton.cdiv(pair_rows, pair_rpp)
    use_pair_suffstats = (
        _use_pair_sufficient_stats(capability, H, BH, pair_rows) or tiled_pair
    )
    # A LayerNorm beta projects to one constant per head across every key. Softmax
    # translation invariance makes both its input gradient and its contribution to
    # grad_w_proj_z identically zero. Use that identity in the guarded sufficient-
    # statistics path; elsewhere retain the independently validated device policy.
    omit_ln_beta = (
        is_rms
        or use_pair_suffstats
        or b200_h16_p128
        or (capability == (9, 0) and H * DZ < 4096)
    )
    pair_part_w = torch.empty((pair_progs, DZ), device=dev, dtype=torch.float32)
    pair_part_wbias = torch.empty(
        (pair_progs * BH, DZ), device=dev, dtype=torch.float32
    )
    pair_launch_kwargs = {}
    if b200_h16_p128 and N >= 512:
        # Avoid the 168-register allocation quantum in this measured B200 pressure regime.
        pair_launch_kwargs["maxnreg"] = 160
    elif b200_attn_bwd and z.dtype == torch.bfloat16 and DZ == 256:
        # D_z=256 reaches 232-246 registers; this cap improves broad scheduling without spills.
        pair_launch_kwargs["maxnreg"] = 224
    # The three-sub-tile path holds three live feature tiles per row block, so
    # it runs the halved row tile with eight warps; exact widths keep their
    # historical launch untouched.
    pair_block_p = 128 if tiled_pair else DZ
    pair_bwd_br = tiled.pair_bwd_block_r if tiled_pair else _PAIR_BR
    if tiled_pair:
        pair_num_warps = tiled.pair_bwd_num_warps
    _pair_bwd_kernel[(pair_progs,)](
        z_flat,
        w_proj_z,
        w_ln_z,
        # RMSNorm never loads LN_B (beta omitted); any valid pointer stands in.
        b_ln_z if b_ln_z is not None else w_ln_z,
        dbias,
        pair_mean,
        pair_rstd,
        grad_z_flat,
        pair_part_w,
        pair_part_wbias,
        pair_rows,
        N,
        ROWS_PER_PROG=pair_rpp,
        BLOCK_R=pair_bwd_br,
        BLOCK_P=pair_block_p,
        BLOCK_H=BH,
        DZ=DZ,
        H=H,
        OMIT_LN_BETA=omit_ln_beta,
        USE_SUFFSTATS=use_pair_suffstats,
        FP32_PARAMS=fp32_params,
        IS_RMSNORM=is_rms,
        num_warps=pair_num_warps,
        **pair_launch_kwargs,
    )
    grad_w_ln_z = torch.empty_like(w_ln_z)
    # RMSNorm has no beta. Both reduction variants fully initialize OUT_BLN:
    # the generic reducer writes its exact-zero column, while the sufficient-
    # statistics finalizer unconditionally stores zero for every valid DZ lane.
    # The caller therefore safely discards this non-aliased dummy buffer.
    grad_b_ln_z = torch.empty_like(b_ln_z if b_ln_z is not None else w_ln_z)
    grad_w_bias = torch.empty_like(w_proj_z)
    grad_b_proj_z = torch.empty_like(b_proj_z) if b_proj_z is not None else None
    # The sufficient-statistics path reduces R[h,p] across programs before its
    # final algebra, so keep that intermediate in FP32. Only the completed
    # parameter gradient is rounded to the reference dtype.
    pair_raw_wbias = (
        torch.empty((H, DZ), device=dev, dtype=torch.float32)
        if use_pair_suffstats
        else grad_w_bias
    )
    blk_pw = 64
    reduce_heads = H if use_pair_suffstats else H + 1
    _grad_wbias_reduce_gen_kernel[(triton.cdiv(DZ, blk_pw), reduce_heads)](
        pair_part_wbias,
        pair_part_w,
        pair_raw_wbias,
        grad_w_ln_z,
        grad_b_ln_z,
        grad_b_proj_z if grad_b_proj_z is not None else grad_b_ln_z,
        NPROG=pair_progs,
        H=H,
        DZ=DZ,
        BLOCK_P=blk_pw,
        BLOCK_H=BH,
        WRITE_BPZ=grad_b_proj_z is not None and not use_pair_suffstats,
        num_warps=4,
    )
    if use_pair_suffstats:
        _pair_sufficient_stats_finalize_kernel[(triton.cdiv(DZ, blk_pw),)](
            pair_raw_wbias,
            w_proj_z,
            w_ln_z,
            z_flat,
            grad_w_bias,
            grad_w_ln_z,
            grad_b_ln_z,
            grad_b_proj_z if grad_b_proj_z is not None else grad_b_ln_z,
            H=H,
            DZ=DZ,
            BLOCK_P=blk_pw,
            BLOCK_H=BH,
            FP32_PARAMS=fp32_params,
            BF16_PARAM_ROUNDING=DZ == 384,
            HAS_BPZ=grad_b_proj_z is not None,
            num_warps=4,
        )

    grad_s = grad_s_flat.reshape(B, S, C)
    grad_z = grad_z_flat.reshape(B, S, S, DZ)

    # b_proj_z is a constant per-head shift across every key, so softmax translation
    # invariance makes its gradient identically zero. Avoid numerical reduction noise.
    #   dg [M,C] (PRE-sigmoid gate grad) -> reduce tokens for b_proj_g[c].
    #   d_out_flat [M,C] (output grad) -> reduce tokens for b_proj_o[c].
    if (
        b_proj_g is not None
        and b_proj_o is not None
        and tiled_pair
        and _MM_OUT_DTYPE_SUPPORTED
    ):
        # The one-column-per-program Triton reduction reads both [M, C] matrices
        # with a C-element stride (~17 us here); a ones-row GEMM is a coalesced,
        # deterministic column sum with FP32 accumulation and FP32 output.
        ones_row = torch.ones((1, M), device=dev, dtype=dg.dtype)
        grad_b_proj_g = torch.mm(ones_row, dg, out_dtype=torch.float32).view(C)
        grad_b_proj_o = torch.mm(ones_row, d_out_flat, out_dtype=torch.float32).view(C)
        grad_b_proj_g = grad_b_proj_g.to(b_proj_g.dtype)
        grad_b_proj_o = grad_b_proj_o.to(b_proj_o.dtype)
    elif b_proj_g is not None and b_proj_o is not None:
        grad_b_proj_g = torch.empty_like(b_proj_g)
        grad_b_proj_o = torch.empty_like(b_proj_o)
        _reduce_rows2_kernel[(C,)](
            dg,
            d_out_flat,
            grad_b_proj_g,
            grad_b_proj_o,
            N_ROWS=M,
            N_COLS=C,
            BLOCK_R=1024,
            num_warps=4,
        )
    else:
        grad_b_proj_g = dg.float().sum(dim=0) if b_proj_g is not None else None
        grad_b_proj_o = d_out_flat.float().sum(dim=0) if b_proj_o is not None else None
    return (
        grad_s,
        grad_q,
        grad_k,
        grad_v,
        grad_z,
        grad_w_bias,
        grad_w_g,
        grad_w_o,
        grad_w_ln_z,
        grad_b_ln_z if b_ln_z is not None else None,
        grad_b_proj_z,
        grad_b_proj_g,
        grad_b_proj_o,
    )
