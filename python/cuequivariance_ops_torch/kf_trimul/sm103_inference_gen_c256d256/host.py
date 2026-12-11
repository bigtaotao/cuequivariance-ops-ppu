# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""B300 v2 generalist TriMul inference for C/D = 256/256, on prebuilt cubins (BIO-1364).

KF campaign v1nek0a7cd5vz10tt9jcc837dc, kernel 23b68aa51f, round 8. The export's host side
(``cpp/trimul_cutedsl/generation_inputs/kf_trimul_sm103_inference_gen_c256d256/kernel.py``: ``run()`` and every helper it
calls, VERBATIM) with its compile factories replaced by ``_Launch`` (one prebuilt image per
compile key, launched by ``FAMILY.launch`` with the same arguments in the same order). Scratch,
configuration choice, grid sizes and stream order are the export's. Two image sets (B300 148 SMs, GB300 152 SMs; ``aot_host.Families``)
are picked by the device's SM count; any other SM count is declined.
"""

import torch

from ..aot_host import (
    Families,
    Family,
    check_arity,
    device_sms,
    param_kinds,
)

FAMILY = Family("kf_trimul_sm103_inference_gen_c256d256", {(10, 3): "sm_103a"}, sms=148)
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
    "kf_trimul_sm103_inference_gen_c256d256_gb300", {(10, 3): "sm_103a"}, sms=152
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


def _get(key, build):
    """The export's ``_get(key, build)``: the prebuilt image of ``key`` (``build`` unused)."""
    return _Launch(key)


# The export's compile modules: never called by the prebuilt route (every key has its image).
xping8l = xping16 = projpos16 = projpos5 = bmmk = outk3t = None


def _max_clusters(dev, size):
    """The export's ``_max_clusters``: cutlass HardwareInfo's answer for the device's SM count,
    measured on each validated product (the families decline other devices)."""
    return _MAX_CLUSTERS[device_sms(dev)][size]


_MAX_CLUSTERS = {148: {1: 148, 2: 74, 4: 33, 8: 15}, 152: {1: 152, 2: 76, 4: 36, 8: 15}}


def _workspace(dev, elems):
    """The export's ``_workspace``: bf16 scratch, allocated per call (nothing kept). The export
    zero-fills its persistent buffer once only; its kernels write every element they read
    (checked: bitwise equal to the export with NaN-filled scratch, GB300 2026-11-10)."""
    return torch.empty((elems,), device=dev, dtype=torch.bfloat16)


# ---- verbatim from the export ----
C_CLASS = 256


D_CLASS = 256


NPAD_ALIGN = 8


L2_EVICT_NORMAL = 0x1000000000000000


L2_EVICT_FIRST = 0x12F0000000000000


L2_EVICT_LAST = 0x14F0000000000000


L2_HINT_BYTES = 640 * 1024 * 1024


L2_AB_HINT_BYTES = 128 * 1024 * 1024


XPOS_MIN_TILES = 6144


BMM_2CTA_MIN_N = 385


BMM_2CTA_LOW_N = 128


BMM_2CTA_LOW_MAX_N = 256


BMM_MID_TILE_N = 192


BMM_CLUSTER_MID = (1, 2)


BMM_CLUSTER_2CTA = (2, 1)


TP = 128


def _regimes(B, N, has_bias):
    if N % NPAD_ALIGN == 0:
        tiles = (B * N * N + TP - 1) // TP
    else:
        tiles = B * N * ((N + TP - 1) // TP)
    if has_bias:
        proj = "positions16" if tiles >= XPOS_MIN_TILES else "xping16"
    else:
        proj = "positions5" if tiles >= XPOS_MIN_TILES else "xping8l"
        if proj == "xping8l" and N % NPAD_ALIGN != 0 and 0 < N % TP <= TP // 2:
            # odd N whose last 128-position tile per row is at most half full: 32-position row groups, four per
            # tile (e.g. N = 191: 287 instead of 382 tiles)
            proj = "xping8lg"
    if N >= BMM_2CTA_MIN_N or BMM_2CTA_LOW_N < N <= BMM_2CTA_LOW_MAX_N:
        two = 1
    elif N > BMM_2CTA_LOW_MAX_N:
        two = 2  # 1-CTA, 128 x BMM_MID_TILE_N tiles
    else:
        two = 0
    return proj, two


def _out_kind(B, N):
    # odd N whose last 128-position tile per row is at most half full: the output stage tiles each row in
    # 64-position groups, two per tile (N = 191: 287 instead of 382 tiles)
    if N % NPAD_ALIGN != 0 and 0 < N % TP <= TP // 2:
        return "3g"
    # every other size: the TMEM-staged LayerNorm_out variant with one U stage and a 7-box s/output ring (1-4 %
    # faster than the former in-place SMEM LayerNorm out3 above 6144 tiles, which it replaces)
    return "3t"


def compile_keys(B, N, C, D, outgoing, has_bias):
    """Compile keys a call with these arguments uses (host only, no GPU)."""
    proj, two = _regimes(B, N, bool(has_bias))
    return [
        ("proj", C, D, proj),
        ("bmm", bool(outgoing), two),
        ("out3", C, D, _out_kind(B, N)),
    ]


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
    if C != C_CLASS or D != D_CLASS:
        raise ValueError(f"trimul C=256/D=256 kernel called with C={C}, D={D}")
    if N < 128:
        raise ValueError(f"trimul kernel requires N >= 128 (got N={N})")
    M = B * N * N
    if M >= 1 << 31:
        raise ValueError(
            f"trimul kernel requires B*N*N < 2^31 (flat position index), got {M}"
        )
    BN = B * N
    Npad = (N + NPAD_ALIGN - 1) // NPAD_ALIGN * NPAD_ALIGN
    if M * D * 6 <= L2_HINT_BYTES:
        l2_last, l2_first = L2_EVICT_LAST, L2_EVICT_FIRST
    else:
        l2_last = l2_first = L2_EVICT_NORMAL
    l2_ab = L2_EVICT_FIRST if M * D * 4 <= L2_AB_HINT_BYTES else L2_EVICT_NORMAL
    hb = 1 if bool(has_bias) else 0
    eps = float(eps)
    dev = x.device
    proj, two = _regimes(B, N, hb == 1)
    # flat views only where they remove a partial tile per row (N % 128 == 0 tiles rows exactly)
    flat = N % NPAD_ALIGN == 0 and N % TP != 0
    R, NR = (M, 1) if flat else (N, BN)
    tiles = NR * ((R + TP - 1) // TP)
    grid2 = 2 * min((tiles + 1) // 2, _max_clusters(dev, 2))
    # odd N, no bias: the xping8l input stage tiles each pair-grid row in 32-position groups, four per tile (no
    # partial 128-position tile per row, so e.g. N = 191 needs 287 instead of 382 tiles); other cases as above
    grp = proj == "xping8lg"
    if grp:
        tiles_x = (NR * ((R + 31) // 32) + 3) // 4
        grid_x = 2 * min((tiles_x + 1) // 2, _max_clusters(dev, 2))
    else:
        grid_x = grid2

    # scratch: ab[2D, BN, Npad] | U[D*B, N, Npad] | S[BN, Npad, C]
    n_ab = 2 * D * BN * Npad
    n_u = D * BN * Npad
    n_s = BN * Npad * C
    ws = _workspace(dev, n_ab + n_u + n_s)
    ab = ws[:n_ab].view(2 * D, BN, Npad)
    U = ws[n_ab : n_ab + n_u].view(D * B, N, Npad)
    S = ws[n_ab + n_u : n_ab + n_u + n_s]
    stats = _dummy_stats(dev)
    Rp = M if flat else Npad  # row stride of the position rows in ab / S / U

    x3 = x.view(NR, R, C).permute(1, 2, 0)  # (R, C, NR)
    s3 = S.view(NR, Rp, C)[:, :R, :].permute(1, 2, 0)  # (R, C, NR), row stride Rp * C
    abv = ab.view(2 * D, NR, Rp)
    mk2 = mask.view(NR, R)
    mk1 = mask.view(-1)
    if proj == "positions5" or proj == "positions16":
        pmod = projpos5 if proj == "positions5" else projpos16
        kpos = _get(("proj", C, D, proj), lambda: pmod.compile_projpos(C, D, 0))
        wp3 = p_in_weight.as_strided((2 * D, C, 1), (C, 1, 2 * D * C))
        wg3 = g_in_weight.as_strided((2 * D, C, 1), (C, 1, 2 * D * C))
        wo3 = g_out_weight.as_strided((C, C, 1), (C, 1, C * C))
        kpos(
            x3,
            wp3,
            wg3,
            wo3,
            abv,
            s3,
            mk2,
            mk1,
            norm_in_weight,
            norm_in_bias,
            p_in_bias,
            g_in_bias,
            g_out_bias,
            eps,
            grid2,
            hb,
        )
    else:
        mod = {"xping8l": xping8l, "xping8lg": xping8l, "xping16": xping16}[proj]
        kxp = _get(
            ("proj", C, D, proj),
            lambda: (
                mod.compile_xping(C, D, 0, True, False, grp)
                if grp
                else mod.compile_xping(C, D, 0, True, False)
            ),
        )
        kxp(
            x3,
            p_in_weight,
            g_in_weight,
            g_out_weight,
            abv.permute(0, 2, 1)[:, :R, :],
            s3,
            mk2,
            mk1,
            stats,
            norm_in_weight,
            norm_in_bias,
            p_in_bias,
            g_in_bias,
            g_out_bias,
            eps,
            grid_x,
            hb,
        )

    L = D * B
    og = bool(outgoing)
    if og:  # U[i, j] = sum_k a[i, k] b[j, k]   (k = column of the pair grid)
        av = ab[:D].view(L, N, Npad).permute(1, 2, 0)[:, :N]
        bv = ab[D:].view(L, N, Npad).permute(1, 2, 0)[:, :N]
    else:  # U[i, j] = sum_k a[k, i] b[k, j]   (k = row of the pair grid)
        av = ab[:D].view(L, N, Npad).permute(2, 1, 0)[:N]
        bv = ab[D:].view(L, N, Npad).permute(2, 1, 0)[:N]
    cv = U[:, :, :N].permute(1, 2, 0)
    kb = _get(
        ("bmm", og, two),
        lambda: bmmk.compile_bmm(
            two == 1,
            av,
            bv,
            cv,
            BMM_MID_TILE_N if two == 2 else None,
            BMM_CLUSTER_2CTA if two == 1 else (BMM_CLUSTER_MID if two == 2 else None),
        ),
    )
    kb(av, bv, cv, l2_last, l2_ab)

    u3 = U.view(D, NR, Rp).permute(2, 0, 1)[:R]  # (R, D, NR), positions contiguous
    wpo = p_out_weight.as_strided((C, D, 1), (D, 1, C * D))
    wgo = g_out_weight.as_strided((C, C, 1), (C, 1, C * C))
    out3 = output.view(NR, R, C).permute(1, 2, 0)
    okind = _out_kind(B, N)
    # both kinds are out3t (TMEM-staged LayerNorm_out); "3g" tiles rows in 64-position groups
    ko = _get(
        ("out3", C, D, okind), lambda: outk3t.compile_out3(C, D, 3, 0, okind == "3g")
    )
    grid_o = grid2
    if okind == "3g":
        tiles_o = (NR * ((R + 63) // 64) + 1) // 2
        grid_o = 2 * min((tiles_o + 1) // 2, _max_clusters(dev, 2))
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
        grid_o,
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
    "kf_trimul_sm103_inference_gen_c256d256_bmm_0_0_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c256d256_bmm_0_1_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c256d256_bmm_0_2_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c256d256_bmm_1_0_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c256d256_bmm_1_1_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c256d256_bmm_1_2_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c256d256_gb300_bmm_0_0_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c256d256_gb300_bmm_0_1_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c256d256_gb300_bmm_0_2_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c256d256_gb300_bmm_1_0_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c256d256_gb300_bmm_1_1_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c256d256_gb300_bmm_1_2_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c256d256_gb300_out3_256_256_3g_sm103a": "tttttttttttttfiil",
    "kf_trimul_sm103_inference_gen_c256d256_gb300_out3_256_256_3t_sm103a": "tttttttttttttfiil",
    "kf_trimul_sm103_inference_gen_c256d256_gb300_proj_256_256_positions16_sm103a": "tttttttttttttfii",
    "kf_trimul_sm103_inference_gen_c256d256_gb300_proj_256_256_positions5_sm103a": "tttttttttttttfii",
    "kf_trimul_sm103_inference_gen_c256d256_gb300_proj_256_256_xping16_sm103a": "ttttttttttttttfii",
    "kf_trimul_sm103_inference_gen_c256d256_gb300_proj_256_256_xping8l_sm103a": "ttttttttttttttfii",
    "kf_trimul_sm103_inference_gen_c256d256_gb300_proj_256_256_xping8lg_sm103a": "ttttttttttttttfii",
    "kf_trimul_sm103_inference_gen_c256d256_out3_256_256_3g_sm103a": "tttttttttttttfiil",
    "kf_trimul_sm103_inference_gen_c256d256_out3_256_256_3t_sm103a": "tttttttttttttfiil",
    "kf_trimul_sm103_inference_gen_c256d256_proj_256_256_positions16_sm103a": "tttttttttttttfii",
    "kf_trimul_sm103_inference_gen_c256d256_proj_256_256_positions5_sm103a": "tttttttttttttfii",
    "kf_trimul_sm103_inference_gen_c256d256_proj_256_256_xping16_sm103a": "ttttttttttttttfii",
    "kf_trimul_sm103_inference_gen_c256d256_proj_256_256_xping8l_sm103a": "ttttttttttttttfii",
    "kf_trimul_sm103_inference_gen_c256d256_proj_256_256_xping8lg_sm103a": "ttttttttttttttfii",
}
