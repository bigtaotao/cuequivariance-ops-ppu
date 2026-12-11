# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""B200 v2 generalist TriMul inference for C/D = 384/256, on prebuilt cubins (BIO-1364).

KF campaign kk0206qe850771mz10ky5e05d8, kernel d9382cc6ff, round 2. The export's host side
(``cpp/trimul_cutedsl/generation_inputs/kf_trimul_sm100_inference_gen_c384d256/kernel.py``: ``run()`` and every helper it
calls, VERBATIM) with its compiled whole-layer callable replaced by ``FAMILY.launch``: the same
configuration choice, grid sizes, launch arguments and stream order. Scratch comes from the
PyTorch caching allocator per call (the export keeps a per-stream workspace instead; every element
a call reads is written earlier in the same call, so the output does not depend on it). ``Family(..., sms=148)`` declines any other device.
"""

import torch

from ..aot_host import Family

FAMILY = Family("kf_trimul_sm100_inference_gen_c384d256", {(10, 0): "sm_100a"}, sms=148)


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


class _Geometry:
    """The ``Pipeline`` fields run() reads (Pipeline.__init__, verbatim formulas)."""

    def __init__(self, C, D):
        TN, NT, NBp = _proj_cfg(C, D)
        self.R = NBp * NT
        self.W = self.R * C + C * C + C * D
        self.uvl = 2 * self.R + 4 * C
        self.NTo = _out_cfg(C)


def _pipeline(*args):
    """The export's ``_pipeline(...)`` -> (callable, Pipeline): the image of key (KIND, *args)."""
    return _Launch(("pipe", *args)), _Geometry(args[0], args[1])


def _workspace(device, *sizes):
    """The export's ``_workspace(..., nb, nf)``: (bf16 [nb], fp32 [nf]) scratch, allocated per
    call on the current stream (nothing is kept between calls)."""
    nb, nf = sizes[-2], sizes[-1]
    dev = torch.device("cuda", device) if isinstance(device, int) else device
    return (
        torch.empty((nb,), device=dev, dtype=torch.bfloat16),
        torch.empty((nf,), device=dev, dtype=torch.float32),
    )


# ---- verbatim from the export ----
def _use_2cta(C):
    # measured: 2-CTA + 16-warp projection epilogue wins for C >= 256 and C == 32 but
    # loses 2-19% for C = 64/128, which keep the 1-CTA / 8-warp configuration
    return C >= 256 or C == 32


_INT32_MAX = (1 << 31) - 1


def _proj_cfg(C, D):
    TN = min(128, 2 * D)
    NT = 2 * TN
    NBp = (2 * D) // TN
    return TN, NT, NBp


def _out_cfg(C):
    return C if C <= 128 else 128


def _use_par(C, D):
    # resident-x projection: x tile + weight ring + epilogue staging must fit
    TN, NT, NBp = _proj_cfg(C, D)
    return _use_2cta(C) and NBp > 1 and C * 256 + 2 * NBp * NT * 4 <= 112 * 1024


def _use_ar(C, D):
    # resident-A output GEMM: both A tiles (prod, x) must fit next to the weight ring
    return _use_2cta(C) and C // _out_cfg(C) > 1 and (C + D) * 256 <= 160 * 1024


def _check_class(C, D):
    # This build carries the resident-A 2-CTA projection / output GEMMs only; their
    # width loops need C % 128 == 0 and D % 64 == 0 (no silently dropped channels).
    if not (C % 128 == 0 and D % 64 == 0 and _use_par(C, D) and _use_ar(C, D)):
        raise NotImplementedError(
            f"trimul sm100 kernel: unsupported channel class (C={C}, D={D}); "
            "this build serves C % 128 == 0, D % 64 == 0 with resident-A GEMMs "
            "(e.g. C = 384, D = 256)"
        )


def _grid(B, NN, NB, two_cta, sms):
    if two_cta:
        return 2 * min(B * ((NN + 255) // 256) * NB, sms // 2)
    return min(B * ((NN + 127) // 128) * NB, sms)


def _con_cfg(N):
    """(two_cta, NT) of the contraction tiles by size regime: 1-CTA 128 x 128 tiles for
    N <= 128 (no tile waste at N = 128), 2-CTA 256 x 192 tiles for 128 < N <= 192 (one
    cluster tile covers the plane; a 192-column tile instead of 256 cuts the padded MMA
    work by a quarter there), 1-CTA 128 x 192 tiles for 256 < N <= 384 (N = 384 is 3 x 2
    tiles; 18 % less shared-memory traffic per MMA than 128 x 128 tiles), 2-CTA 256 x 256
    tiles otherwise (for 192 < N <= 256 one cluster tile covers the plane with the same
    MMA waste as 2 x 2 128-tiles but half the operand traffic)."""
    if N <= 128:
        return (False, 128)
    if 256 < N <= 384:
        return (False, 192)
    if N <= 192:
        return (True, 192)
    return (True, 256)


def compile_keys(B, N, C, D, outgoing, has_bias):
    """Compile keys a call with these arguments compiles (host-only: no GPU, no compile).

    One whole-layer image per (C, D, has_bias, outgoing, contraction regime); B, N, the
    N % 8 store path and the SM count are run-time arguments of that image."""
    two_c, nt_c = _con_cfg(int(N))
    return [("pipe", int(C), int(D), bool(has_bias), bool(outgoing), two_c, nt_c)]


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
    if N < 128:
        raise ValueError(
            f"trimul sm100 kernel: N = {N} < 128 is not supported (route to the fallback)"
        )
    _check_class(C, D)
    NN = N * N
    Np = (N + 7) // 8 * 8
    NNp = (NN + 7) // 8 * 8
    dev = x.device
    sms = _num_sms(dev)
    TN, NT, NBp = _proj_cfg(C, D)
    # 32-bit guard: per-position indices (B*N*N) and the static tile schedules are int32
    if B * NN > _INT32_MAX or B * ((NN + 255) // 256) * NBp * sms > _INT32_MAX:
        raise ValueError(
            f"trimul sm100 kernel: B * N * N = {B * NN} exceeds the 32-bit index range"
        )
    two_c, nt_c = _con_cfg(N)
    f, g = _pipeline(C, D, bool(has_bias), bool(outgoing), two_c, nt_c)
    L = B * D
    wsb, wsf = _workspace(dev, g.W + 2 * L * N * Np + L * NNp, g.uvl + B * NN)
    # the projection tiles padded positions (row stride N rounded up to 32) for ragged N
    g_proj = _grid(B, N * ((N + 31) // 32 * 32) if N % 8 else NN, NBp, True, sms)
    g_out = _grid(B, NN, C // g.NTo, True, sms)
    Vc = 2 if two_c else 1
    tiles_c = L * ((N + 128 * Vc - 1) // (128 * Vc)) * ((N + nt_c - 1) // nt_c)
    g_con = Vc * min(tiles_c, sms // Vc)
    f(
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
        1 if N % 8 else 0,
        g_proj,
        g_con,
        g_out,
    )


# ---- end of verbatim code ----


def image_keys(B, N, C, D, has_bias, outgoing) -> list:
    """Every image one call launches (the cubin host contract; tests check coverage): the
    export's own ``compile_keys``."""
    return [key for key in compile_keys(B, N, C, D, bool(outgoing), bool(has_bias))]
