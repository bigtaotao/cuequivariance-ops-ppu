# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""B300 v2 generalist TriMul inference for C/D = 384/256, on prebuilt cubins (BIO-1364).

KF campaign 1ck66tkggh4kb3fez3e9mj6tyw, kernel 03f6dca8ca, round 8. The export's host side
(``cpp/trimul_cutedsl/generation_inputs/kf_trimul_sm103_inference_gen_c384d256/kernel.py``: ``run()`` and every helper it
calls, VERBATIM) with its compile factories replaced by ``_Launch`` (one prebuilt image per
compile key, launched by ``FAMILY.launch`` with the same arguments in the same order). Scratch,
configuration choice, grid sizes and stream order are the export's. Two image sets (B300 148 SMs, GB300 152 SMs; ``aot_host.Families``)
are picked by the device's SM count; any other SM count is declined.
"""

import torch

from ..aot_host import (
    BoundedCache,
    Families,
    Family,
    check_arity,
    device_sms,
    param_kinds,
)

FAMILY = Family("kf_trimul_sm103_inference_gen_c384d256", {(10, 3): "sm_103a"}, sms=148)
_ARCH = "sm_103a"


class _Launch:
    """The export's compiled callable for one image: its positional call mapped onto
    FAMILY.launch by the image's parameter kinds (t tensor, f f32, i i32, b bool, l i64; from
    the generated manifest)."""

    def __init__(self, key):
        self.key = tuple(key)

    def __call__(self, *args):
        tensors = [a for a in args if isinstance(a, torch.Tensor)]
        family = _family(tensors[0])
        kinds = param_kinds(_PARAMS, family, self.key, _ARCH)
        check_arity(self.key, args, kinds)
        lists = {"t": [], "f": [], "i": [], "l": []}
        for kind, value in zip(kinds, args):
            if kind == "t":
                lists["t"].append(value)
            elif kind == "f":
                lists["f"].append(float(value))
            elif kind == "l":
                lists["l"].append(int(value))
            else:  # i32 and bool
                lists["i"].append(int(value))
        family.launch(
            self.key,
            family.device(lists["t"][0])[0],
            lists["t"],
            f32=lists["f"],
            i32=lists["i"],
            i64=lists["l"],
        )


# GB300 (152 SMs): the same kernel's images built for its SM count and cluster constants.
FAMILY_GB300 = Family(
    "kf_trimul_sm103_inference_gen_c384d256_gb300", {(10, 3): "sm_103a"}, sms=152
)


FAMILIES = Families(FAMILY, FAMILY_GB300)


def _family(tensor):
    """The image set for the tensor's device: picked by its SM count, read once per device
    (!956 review item 7; no device-property query per launch)."""
    return FAMILIES.for_device(tensor.device)


def available(device=None) -> bool:
    return FAMILIES.available(device)


def loads_all(device) -> bool:
    """Every image of the device's set loads there (checked once, before the first call)."""
    return FAMILIES.loads_all(device)


def unavailable_reason(device) -> str | None:
    """Why the device's image set declined it (the GB300 set's reason on a GB300)."""
    return FAMILIES.unavailable_reason(device)


class _Images(dict):
    """The export's compile cache, holding every key: the prebuilt image of each key."""

    def __contains__(self, key):
        return True

    def __missing__(self, key):
        value = self[tuple(key)] = _Launch(key)
        return value

    def get(self, key, default=None):
        return self[tuple(key)]


_KERNELS = _Images()

# The export's compile modules: never called by the prebuilt route (every key has its image).
projk = bmmk = outk = None


def _max_clusters(dev, size):
    """The export's ``_max_clusters``: cutlass HardwareInfo's answer for the device's SM count,
    measured on each validated product (the families decline other devices)."""
    return _MAX_CLUSTERS[device_sms(dev)][size]


_MAX_CLUSTERS = {148: {1: 148, 2: 74, 4: 33, 8: 15}, 152: {1: 152, 2: 76, 4: 36, 8: 15}}

# (buffer bytes, view key) -> per view (dtype, size, stride, element offset): metadata only,
# no tensor (the export cached the views themselves, which kept the buffer alive)
_VIEW_LAYOUTS = BoundedCache(
    1024
)  # per (buffer size, shape) view layouts, bounded and locked


class _ViewLayouts:
    """The export's per-buffer view cache, rebuilt on each per-call buffer: run() stores the
    views of a new shape once (their layout is recorded); later calls of that shape get the
    same views of their own buffer, one ``as_strided`` each."""

    def __init__(self, buf):
        self.buf = buf

    def get(self, key):
        layout = _VIEW_LAYOUTS.get((self.buf.numel(), key))
        if layout is None:
            return None
        typed = {}
        views = []
        for dtype, size, stride, offset in layout:
            base = typed.get(dtype)
            if base is None:
                n = self.buf.numel() // dtype.itemsize * dtype.itemsize
                base = typed[dtype] = self.buf[:n].view(dtype)
            views.append(base.as_strided(size, stride, offset))
        return tuple(views)

    def __setitem__(self, key, views):
        start = self.buf.data_ptr()
        _VIEW_LAYOUTS[(self.buf.numel(), key)] = tuple(
            (
                v.dtype,
                tuple(v.shape),
                v.stride(),
                (v.data_ptr() - start) // v.element_size(),
            )
            for v in views
        )


def _workspace(dev, nbytes):
    """The export's ``_workspace``: (buffer, view cache), allocated per call (nothing kept)."""
    buf = torch.empty(nbytes, device=dev, dtype=torch.uint8)
    return buf, _ViewLayouts(buf)


# ---- verbatim from the export ----
C_CLASS = 384


D_CLASS = 256


NPAD_ALIGN = 64


BMM_2CTA_MIN_N = 385


BMM_2CTA_MID_LO = 224


L2_EVICT_NORMAL = 0x1000000000000000


L2_EVICT_FIRST = 0x12F0000000000000


L2_EVICT_LAST = 0x14F0000000000000


L2_HINT_BYTES = 640 * 1024 * 1024


L2_AB_HINT_BYTES = 128 * 1024 * 1024


L2_X_HINT_BYTES = 96 * 1024 * 1024


def _check(B, N, C, D):
    if C != C_CLASS or D != D_CLASS:
        raise ValueError(
            f"trimul C384/D256 kernel: unsupported channel class (C={C}, D={D})"
        )
    if N < 128:
        raise ValueError(
            f"trimul C384/D256 kernel: N={N} < 128 is not supported (route small N elsewhere)"
        )
    npad = (N + NPAD_ALIGN - 1) // NPAD_ALIGN * NPAD_ALIGN
    if N * npad * max(C, 2 * D) >= 2**31 or B * N * N >= 2**31:
        raise ValueError(
            f"trimul C384/D256 kernel: B={B}, N={N} exceeds the 32-bit per-batch-element limit"
        )


def _bmm_two_cta(N):
    # 2-CTA 256 x 256 tiles above 384 and for 224 < N <= 256 (one tile per channel plane, the B operand split
    # between the two CTAs of the pair)
    return N >= BMM_2CTA_MIN_N or BMM_2CTA_MID_LO < N <= 256


def _bmm_tile_n(N):
    # 1-CTA contraction tile width: 128 x 256 for 128 < N <= 224, 128 x 192 for 256 < N <= 384
    # (one / two N tiles per row panel), 128 x 128 for N <= 128; 2-CTA 256 x 256 otherwise
    if N <= 128 or _bmm_two_cta(N):
        return 128
    return 256 if N <= 256 else 192


def compile_keys(B, N, C, D, outgoing, has_bias):
    """Compile keys a call with these arguments uses (host only; no GPU, no compile)."""
    _check(B, N, C, D)
    return [
        ("proj_stats", C, D),
        ("bmm", C, D, bool(outgoing), _bmm_two_cta(N), _bmm_tile_n(N)),
        ("outg", C, D),
    ]


def _carve(buf, offset, shape, dtype):
    n = 1
    for s in shape:
        n *= s
    nbytes = n * (4 if dtype == torch.float32 else 2)
    t = buf[offset : offset + nbytes].view(dtype).view(shape)
    return t, offset + (nbytes + 1023) // 1024 * 1024


def _scratch_views(ws, B, N, D, Npad, og):
    """Kernel views of the scratch planes (metadata only; cached per workspace buffer and shape)."""
    BN = B * N
    L = D * B
    off = 0
    ab, off = _carve(ws, off, (2 * D, BN, Npad), torch.bfloat16)
    U, off = _carve(ws, off, (L, N, Npad), torch.bfloat16)
    stats, off = _carve(
        ws, off, (BN, N, 2), torch.float32
    )  # LayerNorm_in (mean, rstd) per position
    abT = ab.permute(0, 2, 1)[:, :N, :]
    if og:  # U[i, j] = sum_k a[i, k] b[j, k]
        av = ab[:D].view(L, N, Npad).permute(1, 2, 0)[:, :N]
        bv = ab[D:].view(L, N, Npad).permute(1, 2, 0)[:, :N]
    else:  # U[i, j] = sum_k a[k, i] b[k, j]
        av = ab[:D].view(L, N, Npad).permute(2, 1, 0)[:N]
        bv = ab[D:].view(L, N, Npad).permute(2, 1, 0)[:N]
    cv = U[:, :, :N].permute(1, 2, 0)
    u3 = U.view(D, BN, Npad).permute(2, 0, 1)[:N]
    return abT, av, bv, cv, u3, stats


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
    _check(B, N, C, D)
    og = bool(outgoing)
    hb = 1 if bool(has_bias) else 0
    eps = float(eps)
    dev = x.device
    M = B * N * N
    BN = B * N
    Npad = (N + NPAD_ALIGN - 1) // NPAD_ALIGN * NPAD_ALIGN
    L = D * B
    # L2 policy (monotone size rule): small intermediates stay L2-resident between the stages.
    if M * D * 6 <= L2_HINT_BYTES:
        l2_last, l2_first = L2_EVICT_LAST, L2_EVICT_FIRST
    else:
        l2_last = l2_first = L2_EVICT_NORMAL
    l2_ab = L2_EVICT_FIRST if M * D * 4 <= L2_AB_HINT_BYTES else L2_EVICT_NORMAL
    # x is read again by stage 3: when x and U fit in L2 together, stage 1 loads x evict-last
    l2_x = L2_EVICT_LAST if M * (C + D) * 2 <= L2_X_HINT_BYTES else L2_EVICT_NORMAL

    ab_bytes = 2 * D * BN * Npad * 2
    u_bytes = L * N * Npad * 2
    st_bytes = BN * N * 2 * 4
    ws, vcache = _workspace(dev, ab_bytes + u_bytes + st_bytes + 3 * 1024)
    views = None if vcache is None else vcache.get((B, N, og))
    if views is None:
        views = _scratch_views(ws, B, N, D, Npad, og)
        if vcache is not None:
            vcache[(B, N, og)] = views
    abT, av, bv, cv, u3, stats = views

    tiles = (
        BN * ((N + 63) // 64) + 1
    ) // 2  # both 2-CTA stages: pairs of 64-position segments
    grid2 = 2 * min((tiles + 1) // 2, _max_clusters(dev, 2))
    x3 = x.view(BN, N, C).permute(1, 2, 0)
    out3 = output.view(BN, N, C).permute(1, 2, 0)

    # 1. input stage (a / b planes and the LayerNorm_in statistics; the output gate is computed by stage 3)
    kp = _KERNELS.get(("proj_stats", C, D))
    if kp is None:
        kp = _KERNELS[("proj_stats", C, D)] = projk.compile_proj3(C, D, 0, False, True)
    kp(
        x3,
        p_in_weight,
        g_in_weight,
        g_out_weight,
        abT,
        out3,
        mask.view(BN, N),
        mask.view(-1),
        stats,
        norm_in_weight,
        norm_in_bias,
        p_in_bias,
        g_in_bias,
        g_out_bias,
        eps,
        grid2,
        hb,
        l2_x,
    )

    # 2. contraction
    two = _bmm_two_cta(N)
    tn = _bmm_tile_n(N)
    kkey = ("bmm", C, D, og, two, tn)
    kb = _KERNELS.get(kkey)
    if kb is None:
        kb = _KERNELS[kkey] = bmmk.compile_bmm(two, av, bv, cv, None if two else tn)
    kb(av, bv, cv, _max_clusters(dev, 2 if two else 1), l2_last, l2_ab)

    # 3. output stage: output gate from x (LayerNorm_in with the exported statistics) + LN_out(U) projection
    wpo = p_out_weight.as_strided((C, D, 1), (D, 1, C * D))
    wgo = g_out_weight.as_strided((C, C, 1), (C, 1, C * C))
    ko = _KERNELS.get(("outg", C, D))
    if ko is None:
        ko = _KERNELS[("outg", C, D)] = outk.compile_outg(C, D)
    ko(
        x3,
        u3,
        wgo,
        wpo,
        out3,
        stats,
        norm_in_weight,
        norm_in_bias,
        norm_out_weight,
        norm_out_bias,
        p_out_bias,
        g_out_bias,
        eps,
        grid2,
        hb,
        l2_first,
    )


# ---- end of verbatim code ----


def image_keys(B, N, C, D, has_bias, outgoing) -> list:
    """Every image one call launches (the cubin host contract; tests check coverage): the
    export's own ``compile_keys``."""
    return [
        tuple(key) for key in compile_keys(B, N, C, D, bool(outgoing), bool(has_bias))
    ]


# Parameter kinds of every image (from the generated manifests): t tensor, f f32, i i32,
# b bool, l i64.
_PARAMS = {
    "kf_trimul_sm103_inference_gen_c384d256_bmm_384_256_0_0_128_sm103a": "tttill",
    "kf_trimul_sm103_inference_gen_c384d256_bmm_384_256_0_0_192_sm103a": "tttill",
    "kf_trimul_sm103_inference_gen_c384d256_bmm_384_256_0_0_256_sm103a": "tttill",
    "kf_trimul_sm103_inference_gen_c384d256_bmm_384_256_0_1_128_sm103a": "tttill",
    "kf_trimul_sm103_inference_gen_c384d256_bmm_384_256_1_0_128_sm103a": "tttill",
    "kf_trimul_sm103_inference_gen_c384d256_bmm_384_256_1_0_192_sm103a": "tttill",
    "kf_trimul_sm103_inference_gen_c384d256_bmm_384_256_1_0_256_sm103a": "tttill",
    "kf_trimul_sm103_inference_gen_c384d256_bmm_384_256_1_1_128_sm103a": "tttill",
    "kf_trimul_sm103_inference_gen_c384d256_gb300_bmm_384_256_0_0_128_sm103a": "tttill",
    "kf_trimul_sm103_inference_gen_c384d256_gb300_bmm_384_256_0_0_192_sm103a": "tttill",
    "kf_trimul_sm103_inference_gen_c384d256_gb300_bmm_384_256_0_0_256_sm103a": "tttill",
    "kf_trimul_sm103_inference_gen_c384d256_gb300_bmm_384_256_0_1_128_sm103a": "tttill",
    "kf_trimul_sm103_inference_gen_c384d256_gb300_bmm_384_256_1_0_128_sm103a": "tttill",
    "kf_trimul_sm103_inference_gen_c384d256_gb300_bmm_384_256_1_0_192_sm103a": "tttill",
    "kf_trimul_sm103_inference_gen_c384d256_gb300_bmm_384_256_1_0_256_sm103a": "tttill",
    "kf_trimul_sm103_inference_gen_c384d256_gb300_bmm_384_256_1_1_128_sm103a": "tttill",
    "kf_trimul_sm103_inference_gen_c384d256_gb300_outg_384_256_sm103a": "ttttttttttttfiil",
    "kf_trimul_sm103_inference_gen_c384d256_gb300_proj_stats_384_256_sm103a": "ttttttttttttttfiil",
    "kf_trimul_sm103_inference_gen_c384d256_outg_384_256_sm103a": "ttttttttttttfiil",
    "kf_trimul_sm103_inference_gen_c384d256_proj_stats_384_256_sm103a": "ttttttttttttttfiil",
}
