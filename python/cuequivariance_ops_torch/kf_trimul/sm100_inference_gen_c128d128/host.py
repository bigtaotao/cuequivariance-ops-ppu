# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""B200 v2 generalist TriMul inference for C/D = 128/128, on prebuilt cubins (BIO-1364).

KF campaign 4anfxfwv2s7mz1bt1rdwmj21vc, kernel 75dd828c8e, round 8. The export's host side
(``cpp/trimul_cutedsl/generation_inputs/kf_trimul_sm100_inference_gen_c128d128/kernel.py``: ``run()`` and every helper it
calls, VERBATIM) with its compiled whole-layer callable replaced by ``FAMILY.launch``: the same
configuration choice, grid sizes, launch arguments and stream order. Scratch comes from the
PyTorch caching allocator per call (the export keeps a per-stream workspace instead; every element
a call reads is written earlier in the same call, so the output does not depend on it). ``Family(..., sms=148)`` declines any other device.
"""

import torch

from ..aot_host import Family

FAMILY = Family("kf_trimul_sm100_inference_gen_c128d128", {(10, 0): "sm_100a"}, sms=148)


def available(device=None) -> bool:
    return FAMILY.available(device)


def _num_sms(device):
    """The images' SM count (Family declines any other device)."""
    return FAMILY.sms


class _Launch:
    """The export's compiled callable for one image: positional tensors, then float32 and
    int32 scalars, in the export's call order (the image's launch signature)."""

    def __init__(self, key):
        self.key = key

    def __call__(self, *args):
        tensors = [a for a in args if isinstance(a, torch.Tensor)]
        f32 = [a for a in args if isinstance(a, float)]
        i32 = [int(a) for a in args if isinstance(a, int)]
        assert len(tensors) + len(f32) + len(i32) == len(args), self.key
        FAMILY.launch(self.key, FAMILY.device(tensors[0])[0], tensors, f32=f32, i32=i32)


def _pipeline(key):
    """The export's ``_pipeline(key)`` -> callable: the image of ``key``."""
    return _Launch(tuple(key))


# ---- verbatim from the export ----
def _con_cfg(N):
    """Static128x128 tiles, or paired256x256 for ceil(N/128)==2 and N>384."""
    two = N > 384 or (N + 127) // 128 == 2
    return (True, 256) if two else (False, 128)


def _proj_cfg(B, N):
    """Combined a/b projection for large N or more than 2^16 input pairs (measured:
    split a/b tiles 1-2 % faster up to 2^16 positions, combined 2.3 % faster at
    N = 320 and 7-10 % faster from 2^18 positions on)."""
    return N > 384 or B * N * N > (1 << 16) or (N > 256 and N % 8 != 0)


def _use_cublas(B, N):
    """Contraction route (closed-form size rule, no compile-key change): permitted
    FP32-accumulating cuBLAS for N % 8 == 0 with N > 192 or at least 2^18 positions;
    the CuTe tensor-core contraction for ragged N and small aligned inputs, where
    the extra library launch costs more than it saves (N = 128: +15 %). Measured
    in-process: N = 384 -4 %, B = 4 N = 384 -5.5 %, B = 16 N = 256 -4 %, N = 200
    -1.8 %, B = 16 N = 160 -1.5 %, others within 0.5 %."""
    return N % 8 == 0 and (N > 192 or B * N * N >= (1 << 18))


def _proj_prefetch(B, N):
    """L2 prefetch distance of the combined projection (a run-time kernel argument):
    off from 2^19 input positions on, where it measured 5-13% slower; three tiles
    below, where it is neutral to 1% faster."""
    return 0 if B * N * N >= (1 << 19) else 3


def _key(B, N, outgoing, has_bias):
    # ragged N: padded cuBLAS contraction, contraction fields fixed to (False, 0)
    two_c, nt_c = _con_cfg(N) if N % 8 == 0 else (False, 0)
    # tma_store: N % 8 == 0 lets the a/b planes and prod be stored with TMA boxes
    return (
        "trimul_c128d128",
        bool(has_bias),
        bool(outgoing),
        two_c,
        nt_c,
        N % 8 == 0,
        _proj_cfg(B, N),
    )


def compile_keys(B, N, C, D, outgoing, has_bias):
    """Host-only: the compile keys a call with these arguments compiles (one per call).

    Key = (class, has_bias, outgoing, contraction 2-CTA, contraction N tile,
    TMA store, combined projection). For N % 8 == 0 the CuTe contraction (used
    below the cuBLAS threshold) has paired256x256 tiles when ceil(N/128)==2 or
    N>384, and one-CTA128x128 otherwise; the N tile follows the 2-CTA flag.
    Ragged N contracts with padded cuBLAS only: contraction fields (False, 0).
    Combined projection applies when N>384, B*N*N>2^16, or ragged N>256.
    Aligned: 2 contraction x 2 projection regimes; ragged: 2 projection regimes;
    six combinations x two directions x two bias modes = 24 keys.
    Low-count ragged shapes use shared affine input normalization; aligned
    low-count shapes use a half-scaled-gate16-column epilogue. B and N remain
    runtime arguments, and all28 keys are covered by campaign workloads.
    """
    _check_shape(B, N, C, D)
    return [_key(B, N, outgoing, has_bias)]


def _check_shape(B, N, C, D):
    if (C, D) != (128, 128):
        raise ValueError(f"trimul: only C = D = 128 is supported, got C = {C}, D = {D}")
    if N < 128:
        raise ValueError(
            f"trimul: N = {N} < 128 is not supported (route small N elsewhere)"
        )
    if B < 1:
        raise ValueError(f"trimul: B = {B} < 1")
    # Every global offset is 64-bit (Int64 strides); the remaining 32-bit index math
    # (per-position statistics, tile counters) needs B * N * N < 2^27.
    if B * N * N >= (1 << 27):
        raise ValueError(
            f"trimul: B * N * N = {B * N * N} >= 2^27 positions is beyond the declared limit"
        )


def _scratch(dev, nb, nf):
    """Per-call scratch (bf16 a/b planes + product, fp32 rstd) from the PyTorch caching
    allocator on the current stream. Nothing is retained across calls: the allocator
    reuses the blocks stream-ordered, a CUDA graph capture takes them from its private
    pool, and calls on concurrent streams never share writable scratch, so memory stays
    bounded by one call's needs. Every kernel writes the scratch it reads in the same
    call (the projection stores the zero padding columns of ragged a/b rows)."""
    wsb = torch.empty((nb,), device=dev, dtype=torch.bfloat16)
    wsf = torch.empty((nf,), device=dev, dtype=torch.float32) if nf > 0 else None
    return wsb, wsf


def _rs_elems(B, N):
    """bf16 elements of the fp32 rstd scratch that the ragged layout places right after
    the b planes (rounded to 64). It exceeds the (Np - N) * Np over-read of the last
    padded b plane (Np - N < 64 <= N), so every GEMM operand element was written."""
    return (2 * B * N * N + 63) // 64 * 64


def _cublas_contract_padded(wsb, B, N, D, Np, Np128, outgoing):
    """Ragged N: the a/b planes have rows padded to Np (a multiple of 64) whose padding
    columns hold exact zeros, so the reduction over columns (outgoing) runs to Np and
    the column extents of the product (incoming) are Np; the product rows have the
    aligned stride Np128 (plane stride Np * Np128)."""
    L = B * D
    plane = N * Np
    ps = Np * Np128
    # the fp32 rstd scratch (written by the projection) follows the b planes
    p_off = 2 * L * plane + _rs_elems(B, N)
    if outgoing:
        # P[i, j] = sum_k a[i, k] b[j, k], k over the zero-padded columns. Rows i, j
        # in [N, Np) read the first rows of the next plane, or (last b plane) the
        # head of the rstd scratch: all written by the projection of this call; they
        # only produce product rows / columns >= N, which are never read.
        a = wsb.as_strided((L, Np, Np), (plane, Np, 1), storage_offset=0)
        bt = wsb.as_strided((L, Np, Np), (plane, 1, Np), storage_offset=L * plane)
    else:  # P[i, j] = sum_k a[k, i] b[k, j], k over rows; i, j over padded columns
        a = wsb.as_strided((L, Np, N), (plane, 1, Np), storage_offset=0)
        bt = wsb.as_strided((L, N, Np), (plane, Np, 1), storage_offset=L * plane)
    p = wsb.as_strided((L, Np, Np), (ps, Np128, 1), storage_offset=p_off)
    # cuBLAS runs under the caller's torch matmul settings (no process-global flag change)
    torch.bmm(a, bt, out=p)


def _cublas_contract(wsb, B, N, D, Np, NNp, outgoing):
    """Metadata-only views over the call's a/b/product scratch, followed by GEMM."""
    L = B * D
    plane = N * Np
    a_stride = (plane, Np, 1) if outgoing else (plane, 1, Np)
    bt_stride = (plane, 1, Np) if outgoing else (plane, Np, 1)
    a = wsb.as_strided((L, N, N), a_stride, storage_offset=0)
    bt = wsb.as_strided((L, N, N), bt_stride, storage_offset=L * plane)
    p = wsb.as_strided((L, N, N), (NNp, N, 1), storage_offset=2 * L * plane)
    # Ordinary same-stream cuBLAS launch waits for the complete projection.
    # The subsequent PDL-enabled output performs griddepcontrol_wait before
    # consuming product scratch; a primary without an early trigger releases
    # that dependency only when it completes.
    # cuBLAS runs under the caller's torch matmul settings (no process-global flag change)
    torch.bmm(a, bt, out=p)


@torch.no_grad()
def run(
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
    has_bias,
    eps,
    output,
):
    B, N, _, C = x.shape
    D = p_in_weight.shape[0] // 2
    _check_shape(B, N, C, D)
    NN = N * N
    key = _key(B, N, outgoing, has_bias)
    combined_proj = key[6] or not key[5]
    Np = ((N + 63) // 64 * 64) if combined_proj else ((N + 7) // 8 * 8)
    NNp = (NN + 7) // 8 * 8
    dev = x.device
    # SM count read per call from the device (sizes the persistent grids only)
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    f = _pipeline(key)
    two_c, nt_c = key[3], key[4]
    L = B * D
    ragged = N % 8 != 0
    # ragged cuBLAS product: rows padded to a multiple of 128 (aligned ldc), after the
    # fp32 rstd scratch, which shares the bf16 buffer: [a | b | rstd | product]
    Np128 = (N + 127) // 128 * 128
    ab_elems = 2 * L * N * Np
    if ragged:
        wsb, _ = _scratch(dev, ab_elems + _rs_elems(B, N) + L * Np * Np128, 0)
        wsf = wsb[ab_elems : ab_elems + 2 * B * NN].view(torch.float32)
    else:
        wsb, wsf = _scratch(dev, ab_elems + L * NNp, B * NN)
    mt = B * ((NN + 127) // 128)
    pt = B * ((N + 1) // 2) * ((N + 63) // 64)
    g_proj = min(pt, sms)
    if not combined_proj:
        pt = mt if N % 8 == 0 else B * N * ((N + 127) // 128)
        g_proj = 2 * min(pt, sms // 2)
    g_out = min(mt, sms)
    Vc = 2 if two_c else 1
    g_con = 0
    if not ragged:
        tiles_c = L * ((N + 128 * Vc - 1) // (128 * Vc)) * ((N + nt_c - 1) // nt_c)
        g_con = Vc * min(tiles_c, sms // Vc)
    args = (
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
        output,
        wsb,
        wsf,
        float(eps),
        g_proj,
        g_con,
        g_out,
        _proj_prefetch(B, N),
    )
    if ragged:
        f(*args, 0)
        _cublas_contract_padded(wsb, B, N, D, Np, Np128, outgoing)
        f(*args, 1)
    elif _use_cublas(B, N):
        f(*args, 0)
        _cublas_contract(wsb, B, N, D, Np, NNp, outgoing)
        f(*args, 1)
    else:
        f(*args, 2)


# ---- end of verbatim code ----


def image_keys(B, N, C, D, has_bias, outgoing) -> list:
    """Every image one call launches (the cubin host contract; tests check coverage): the
    export's own ``compile_keys``."""
    return [key for key in compile_keys(B, N, C, D, bool(outgoing), bool(has_bias))]
