# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""B300 v2 generalist TriMul inference for C/D = 512/512, on prebuilt cubins (BIO-1364).

KF campaign t4fx7c6z0n3qh12cn5y5hmyxar, kernel b4b4b07a1d, round 7. The export's host side
(``cpp/trimul_cutedsl/generation_inputs/kf_trimul_sm103_inference_gen_c512d512/kernel.py``: ``run()`` and every helper it
calls, VERBATIM) with its compile factories replaced by ``_Launch`` (one prebuilt image per
compile key, launched by ``FAMILY.launch`` with the same arguments in the same order). Scratch,
configuration choice, grid sizes and stream order are the export's. Two image sets (B300 148 SMs, GB300 152 SMs; ``aot_host.Families``)
are picked by the device's SM count; any other SM count is declined.
"""

import math

import torch

from ..aot_host import (
    Families,
    Family,
    check_arity,
    device_sms,
    param_kinds,
)

FAMILY = Family("kf_trimul_sm103_inference_gen_c512d512", {(10, 3): "sm_103a"}, sms=148)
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
    "kf_trimul_sm103_inference_gen_c512d512_gb300", {(10, 3): "sm_103a"}, sms=152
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


def _kernel(key, build):
    """The export's ``_kernel(key, build)``: the prebuilt image of ``key`` (``build`` unused)."""
    return _Launch(key)


# The export's compile modules: never called by the prebuilt route (every key has its image).
simt = proj_panel = proj_ring = bmmk = out_small = out_tmem = None


def _max_clusters(dev, size):
    """The export's ``_max_clusters``: cutlass HardwareInfo's answer for the device's SM count,
    measured on each validated product (the families decline other devices)."""
    return _MAX_CLUSTERS[device_sms(dev)][size]


_MAX_CLUSTERS = {148: {1: 148, 2: 74, 4: 33, 8: 15}, 152: {1: 152, 2: 76, 4: 36, 8: 15}}


def _workspace(dev, nbytes):
    """The export's ``_workspace``: byte scratch, allocated per call (nothing kept)."""
    return torch.empty((nbytes,), device=dev, dtype=torch.uint8)


# ---- verbatim from the export ----
NPAD_ALIGN = 64


PANEL_MAX_TILES = (
    128  # input stage: full-K weight panels for at most one tile row of work
)


OUT_SMALL_MAX_TILES = (
    128  # output stage: SMEM-normalized U path for at most one tile row of work
)


BMM_2CTA_MIN_N = 385


BMM_2CTA_SMALL = (
    129,
    256,
)


BMM_2CTA_N192 = 192


BMM_N192 = (
    257,
    384,
)


RING_J = 64


RING_CM = 1


OUT_J = 64


FLAT_J = (
    64  # N % 8 == 0: ring / tmem stages tile the flat B*N*N positions as rows of 64
)


L2_EVICT_NORMAL = 0x1000000000000000


L2_EVICT_FIRST = 0x12F0000000000000


L2_EVICT_LAST = 0x14F0000000000000


L2_HINT_BYTES = 640 * 1024 * 1024


L2_AB_HINT_BYTES = 128 * 1024 * 1024


def _is_main_class(C, D):
    return C == 512 and D == 512


def _plan(B, N, C, D, outgoing, has_bias):
    """Compile keys of one call, in launch order (host arithmetic only)."""
    B, N, C, D = int(B), int(N), int(C), int(D)
    if not _is_main_class(C, D):
        return [("simt", C, D)]
    if N < 128:
        raise ValueError(f"trimul C=D=512 kernel requires N >= 128 (got N={N})")
    tiles = B * N * ((N + 127) // 128)
    return [
        ("proj", C, D, "panel" if tiles <= PANEL_MAX_TILES else "ring"),
        ("bmm", bool(outgoing), _bmm_kind(N)),
        ("out", C, D, "small" if tiles <= OUT_SMALL_MAX_TILES else "tmem"),
    ]


def _bmm_kind(N):
    if BMM_2CTA_SMALL[0] <= N <= BMM_2CTA_N192:
        return "2cta192"
    if N >= BMM_2CTA_MIN_N or BMM_2CTA_SMALL[0] <= N <= BMM_2CTA_SMALL[1]:
        return "2cta"
    return "1cta192" if BMM_N192[0] <= N <= BMM_N192[1] else "1cta"


def compile_keys(B, N, C, D, outgoing, has_bias):
    """The compile keys a call with these arguments compiles (host code only: no GPU, no compile)."""
    return _plan(B, N, C, D, outgoing, has_bias)


def _carve(buf, offset, shape, dtype):
    nbytes = math.prod(shape) * dtype.itemsize
    t = buf[offset : offset + nbytes].view(dtype).view(shape)
    return t, offset + ((nbytes + 255) // 256) * 256


def _dummy_stats(dev):
    """The export's placeholder statistics tensor (never read by the kernels), allocated per
    call: a tensor cached from a first call made during torch.compile reduce-overhead warm-up
    would come from the CUDA-graph pool and fail the graph (!956 review, Lotfi item 3; the
    op's own placeholders follow the same rule, inference_op._zero_biases)."""
    return torch.zeros((1, 1, 2), device=dev, dtype=torch.float32)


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
    if C % 8 != 0 or D % 8 != 0:
        raise ValueError(
            f"trimul requires C % 8 == 0 and D % 8 == 0 (got C={C}, D={D})"
        )
    keys = _plan(B, N, C, D, outgoing, has_bias)
    if keys[0][0] == "simt":
        return simt.run(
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
        )
    kproj, kbmm, kout = keys
    dev = x.device
    BN = B * N
    M = BN * N
    if M >= 1 << 31:
        # position offsets inside the kernels are 32-bit (element offsets go through 64-bit TMA descriptors);
        # unreachable for tensors that fit in device memory, but never overflow silently
        raise ValueError(f"trimul kernel requires B*N*N < 2^31 (got B={B}, N={N})")
    # N % 8 == 0 but not a multiple of 64: unpadded intermediate rows, and the ring input / TMEM output stages see
    # the B*N*N positions as flat rows of FLAT_J (no j-tail tiles). N % 64 == 0 keeps the (b, i) row tiles (no tail
    # either; measured 1-4 % faster than flat rows). Other N: rows padded to a multiple of 64.
    flat = N % 8 == 0 and N % 64 != 0
    Npad = N if flat else (N + NPAD_ALIGN - 1) // NPAD_ALIGN * NPAD_ALIGN
    tiles = BN * ((N + 127) // 128)
    hb = 1 if bool(has_bias) else 0
    eps = float(eps)
    # L2 policy (monotone size rule): while the a/b + U intermediates are small enough to be served largely
    # from L2, the contraction stores U evict-last and the output stage reads U / s and writes the output
    # evict-first; larger problems use the normal policy. a/b operand reads are evict-first while small.
    if M * D * 6 <= L2_HINT_BYTES:
        l2_last, l2_first = L2_EVICT_LAST, L2_EVICT_FIRST
    else:
        l2_last = l2_first = L2_EVICT_NORMAL
    l2_ab = L2_EVICT_FIRST if M * D * 4 <= L2_AB_HINT_BYTES else L2_EVICT_NORMAL

    n_ab = 2 * D * BN * Npad * 2
    n_u = D * BN * Npad * 2
    n_s = BN * N * C * 2
    ws = _workspace(dev, n_ab + n_u + n_s + 3 * 256)
    off = 0
    ab, off = _carve(ws, off, (2 * D, BN, Npad), torch.bfloat16)
    U, off = _carve(ws, off, (D * B, N, Npad), torch.bfloat16)
    S, off = _carve(ws, off, (BN, N, C), torch.bfloat16)
    stats = _dummy_stats(dev)

    x3 = x.view(BN, N, C).permute(1, 2, 0)
    s3 = S.permute(1, 2, 0)
    ab3 = ab.permute(0, 2, 1)[:, :N, :]
    mk2 = mask.view(BN, N)
    if flat:
        RF = M // FLAT_J
        x3f = x.view(RF, FLAT_J, C).permute(1, 2, 0)
        s3f = S.view(RF, FLAT_J, C).permute(1, 2, 0)
        ab3f = ab.view(2 * D, RF, FLAT_J).permute(0, 2, 1)
        mk2f = mask.view(RF, FLAT_J)
        u3f = U.view(D, RF, FLAT_J).permute(2, 0, 1)
        out3f = output.view(RF, FLAT_J, C).permute(1, 2, 0)
        rows_g, cols_g = RF, FLAT_J
    else:
        x3f, s3f, ab3f, mk2f = x3, s3, ab3, mk2
        rows_g, cols_g = BN, N
    grid2 = 2 * min((tiles + 1) // 2, _max_clusters(dev, 2))
    if kproj[3] == "panel":
        kp = _kernel(kproj, lambda: proj_panel.compile_proj3(C, D, True, False))
        grid_in = grid2
    else:
        kp = _kernel(
            kproj,
            lambda: proj_ring.compile_proj4(C, D, 0, True, False, RING_J, RING_CM),
        )
        rows = 128 // RING_J
        tiles_in = (rows_g + rows - 1) // rows * ((cols_g + RING_J - 1) // RING_J)
        cs = 2 * RING_CM
        grid_in = cs * min((tiles_in + cs - 1) // cs, _max_clusters(dev, cs))
    if kproj[3] == "panel":
        kp(
            x3,
            p_in_weight,
            g_in_weight,
            g_out_weight,
            ab3,
            s3,
            mask.view(BN, N),
            mask.view(-1),
            stats,
            norm_in_weight,
            norm_in_bias,
            p_in_bias,
            g_in_bias,
            g_out_bias,
            eps,
            grid_in,
            hb,
        )
    else:
        kp(
            x3f,
            p_in_weight,
            g_in_weight,
            g_out_weight,
            ab3f,
            s3f,
            mk2f,
            mask.view(-1),
            stats,
            norm_in_weight,
            norm_in_bias,
            p_in_bias,
            g_in_bias,
            g_out_bias,
            eps,
            grid_in,
            hb,
            L2_EVICT_LAST,
            L2_EVICT_NORMAL,
            L2_EVICT_NORMAL,
        )

    L = D * B
    Uv = U[:, :, :N]
    og = bool(outgoing)
    if og:  # U[i, j] = sum_k a[i, k] b[j, k]   (k = column of the pair grid)
        av = ab[:D].view(L, N, Npad).permute(1, 2, 0)[:, :N]
        bv = ab[D:].view(L, N, Npad).permute(1, 2, 0)[:, :N]
    else:  # U[i, j] = sum_k a[k, i] b[k, j]   (k = row of the pair grid)
        av = ab[:D].view(L, N, Npad).permute(2, 1, 0)[:N]
        bv = ab[D:].view(L, N, Npad).permute(2, 1, 0)[:N]
    cv = Uv.permute(1, 2, 0)
    kb = _kernel(
        kbmm,
        lambda: bmmk.compile_bmm(
            kbmm[2] in ("2cta", "2cta192"),
            av,
            bv,
            cv,
            192 if kbmm[2] in ("1cta192", "2cta192") else None,
            None,
        ),
    )
    kb(av, bv, cv, l2_last, l2_ab)

    u3 = U.view(D, BN, Npad).permute(2, 0, 1)[:N]
    wpo = p_out_weight.as_strided((C, D, 1), (D, 1, C * D))
    wgo = g_out_weight.as_strided((C, C, 1), (C, 1, C * C))
    out3 = output.view(BN, N, C).permute(1, 2, 0)
    if kout[3] == "small":
        ko = _kernel(kout, lambda: out_small.compile_out3(C, D, 3, 0))
        grid_out = grid2
    else:
        ko = _kernel(kout, lambda: out_tmem.compile_out3(C, D, 3, 0, OUT_J))
        rows = 128 // OUT_J
        tiles_out = (rows_g + rows - 1) // rows * ((cols_g + OUT_J - 1) // OUT_J)
        grid_out = 2 * min((tiles_out + 1) // 2, _max_clusters(dev, 2))
        if flat:
            x3, u3, out3, s3 = x3f, u3f, out3f, s3f
    if kout[3] == "small":
        ko(
            x3,
            u3,
            wpo,
            wgo,
            out3,
            s3,
            norm_in_weight,
            norm_in_bias,
            norm_out_weight,
            norm_out_bias,
            p_out_bias,
            g_out_bias,
            stats,
            eps,
            grid_out,
            hb,
            l2_first,
        )
    else:
        ko(
            x3,
            u3,
            wpo,
            wgo,
            out3,
            s3,
            norm_in_weight,
            norm_in_bias,
            norm_out_weight,
            norm_out_bias,
            p_out_bias,
            g_out_bias,
            stats,
            eps,
            grid_out,
            hb,
            l2_first,
            L2_EVICT_LAST,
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
    "kf_trimul_sm103_inference_gen_c512d512_bmm_0_1cta192_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c512d512_bmm_0_1cta_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c512d512_bmm_0_2cta192_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c512d512_bmm_0_2cta_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c512d512_bmm_1_1cta192_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c512d512_bmm_1_1cta_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c512d512_bmm_1_2cta192_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c512d512_bmm_1_2cta_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c512d512_gb300_bmm_0_1cta192_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c512d512_gb300_bmm_0_1cta_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c512d512_gb300_bmm_0_2cta192_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c512d512_gb300_bmm_0_2cta_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c512d512_gb300_bmm_1_1cta192_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c512d512_gb300_bmm_1_1cta_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c512d512_gb300_bmm_1_2cta192_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c512d512_gb300_bmm_1_2cta_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c512d512_gb300_out_512_512_small_sm103a": "tttttttttttttfiil",
    "kf_trimul_sm103_inference_gen_c512d512_gb300_out_512_512_tmem_sm103a": "tttttttttttttfiill",
    "kf_trimul_sm103_inference_gen_c512d512_gb300_proj_512_512_panel_sm103a": "ttttttttttttttfii",
    "kf_trimul_sm103_inference_gen_c512d512_gb300_proj_512_512_ring_sm103a": "ttttttttttttttfiilll",
    "kf_trimul_sm103_inference_gen_c512d512_out_512_512_small_sm103a": "tttttttttttttfiil",
    "kf_trimul_sm103_inference_gen_c512d512_out_512_512_tmem_sm103a": "tttttttttttttfiill",
    "kf_trimul_sm103_inference_gen_c512d512_proj_512_512_panel_sm103a": "ttttttttttttttfii",
    "kf_trimul_sm103_inference_gen_c512d512_proj_512_512_ring_sm103a": "ttttttttttttttfiilll",
}
