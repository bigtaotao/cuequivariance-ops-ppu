# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""B300 v2 generalist TriMul inference for C/D = 128/128, on prebuilt cubins (BIO-1364).

KF campaign 13fxaa63v92wn0gsjd4esy5wvr, kernel 91eacd823c, round 8. The export's host side
(``cpp/trimul_cutedsl/generation_inputs/kf_trimul_sm103_inference_gen_c128d128/kernel.py``: ``run()`` and every helper it
calls, VERBATIM) with its compile factories replaced by ``_Launch`` (one prebuilt image per
compile key, launched by ``FAMILY.launch`` with the same arguments in the same order). Scratch,
configuration choice, grid sizes and stream order are the export's. Two image sets (B300 148 SMs, GB300 152 SMs; ``aot_host.Families``)
are picked by the device's SM count; any other SM count is declined.
"""

import math

import torch

from ..aot_host import Families, Family, check_arity, param_kinds

FAMILY = Family("kf_trimul_sm103_inference_gen_c128d128", {(10, 3): "sm_103a"}, sms=148)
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
    "kf_trimul_sm103_inference_gen_c128d128_gb300", {(10, 3): "sm_103a"}, sms=152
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


_CODE = _Images()

# The export's compile modules: never called by the prebuilt route (every key has its image).
projection = projection_g2 = contraction = output_stage = None


def _workspace(device, plane, positions):
    """The export's ``_workspace``: (a/b, u, stats) scratch, allocated per call (nothing kept)."""
    return (
        torch.empty((2 * 128 * plane,), device=device, dtype=torch.bfloat16),
        torch.empty((128 * plane,), device=device, dtype=torch.bfloat16),
        torch.empty((2 * positions,), device=device, dtype=torch.float32),
    )


# ---- verbatim from the export ----
_SMS = {}


L2_NORMAL = 0x1000000000000000


L2_FIRST = 0x12F0000000000000


L2_LAST = 0x14F0000000000000


_PF_LO = 1 << 18


_PF_HI = 1 << 20


_G2_MIN = 1 << 15


_G2_MAX = 1 << 20


def _chunk_batches(B, N):
    """Distinct batch counts of the launches run() issues for (B, N) (see the chunking in run)."""
    npad = _npad(N)
    chunk = max(8, ((1 << 24) // (N * npad) // 8) * 8)
    if B <= chunk:
        return [B]
    return sorted({min(chunk, B - b0) for b0 in range(0, B, chunk)})


def compile_keys(B, N, C, D, outgoing, has_bias):
    """At most seven host artifacts in total; projection/output each include both bias variants.

    Projection key: two-group variant for 2^15 < B*N^2 <= 2^20 per launch, single-group otherwise (two values).

    Contraction key: direction (two values), paired 256x256 (N>384, 192<N<=256, or 128<N<=192 with
    B*N^2 >= 2^18 per launch) versus single-CTA 128x128 tiles otherwise (two values).
    B, N, epsilon, SM count and L2 policy are never compilation constants.
    """
    if C != 128 or D != 128:
        raise ValueError("This kernel supports C=D=128")
    keys = []
    for bc in _chunk_batches(B, N):
        pkey = _proj_key(bc * N * N, C, D)
        if pkey not in keys:
            keys.append(pkey)
    for bc in _chunk_batches(B, N):
        bkey = ("contraction", bool(outgoing), _two_cta(N, bc * N * N))
        if bkey not in keys:
            keys.append(bkey)
    keys.append(("output_two_rows_step", C, D))
    return keys


def _proj_g2(positions):
    return _G2_MIN < positions <= _G2_MAX


def _proj_key(positions, C, D):
    if _proj_g2(positions):
        return ("projection_two_groups", C, D)
    return ("projection_two_rows_step_shuffle_syncfix", C, D)


def _npad(N):
    """Row stride of the intermediate planes: a multiple of 64 (128-byte rows), unless that pads the planes
    by more than 1/8, then a multiple of 32. Pad columns are never read (all views keep the real N)."""
    npad = (N + 63) // 64 * 64
    if (npad - N) * 8 > N:
        npad = (N + 31) // 32 * 32
    return npad


def _two_cta(N, positions):
    """Contraction size regime: paired 256x256 tiles above 384 and in (128, 256], where one paired
    tile spans the whole padded plane and each operand panel is read once; 128x128 tiles otherwise.
    A short single launch with a narrow tail (128 < N <= 192, B*N^2 < 2^18) also uses 128x128
    tiles: narrow tail MMAs and every SM beat half-empty paired tiles on 74 clusters."""
    if 128 < N <= 192 and positions < (1 << 18):
        return False
    return N > 384 or 128 < N <= 256


def _contraction_grid(N, capacity, two_cta):
    """Rotate short-tail work across persistent clusters without new compile keys.

    Each plane has q*q cluster tiles. A stride coprime to that period prevents
    a persistent cluster from repeatedly seeing only full or only edge tiles.
    The adjustment uses tensor dimensions, never tensor contents, and applies
    only where the contraction actually emits narrower MMA instructions.
    """
    tile = 256 if two_cta else 128
    if 0 < N % tile <= 64:
        q = (N + tile - 1) // tile
        while math.gcd(capacity, q) != 1:
            capacity -= 1
    return capacity


def _sms(device):
    if device not in _SMS:
        _SMS[device] = torch.cuda.get_device_properties(device).multi_processor_count
    return _SMS[device]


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
        raise ValueError("TriMul requires N >= 128")
    if C != 128 or D != 128:
        raise ValueError("This kernel supports C=D=128")
    npad = _npad(N)
    if N * npad * D >= 2**31:
        raise ValueError("One channel-plane batch must have N*Npad*D < 2^31 elements")
    # Every chunk starts at a multiple of eight batches. Even for odd N its
    # BF16 mask base is 16-byte aligned. This bounds all scalar mask/statistics
    # indices while the channel-first tensor offsets retain their 64-bit strides.
    chunk = max(8, ((1 << 24) // (N * npad) // 8) * 8)
    if B <= chunk:
        _run_chunk(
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
    else:
        for b0 in range(0, B, chunk):
            b1 = min(b0 + chunk, B)
            _run_chunk(
                x[b0:b1],
                mask[b0:b1],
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
                output[b0:b1],
            )


def _run_chunk(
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
        raise ValueError("TriMul requires N >= 128")
    npad = _npad(N)
    if N * npad * D >= 2**31:
        raise ValueError("One channel-plane batch must have N*Npad*D < 2^31 elements")
    bn = B * N
    positions = bn * N
    ab, u, stats = _workspace(x.device, bn * npad, positions)
    # Unpadded planes (npad == N, N % 64 != 0: N = 160, 224) are contiguous over all B*N*N positions.
    # The projection then walks them as 2 rows and the output stage as 4 rows of B*N*N/2 resp.
    # B*N*N/4 positions (both multiples of 64 here), so no 64-column strip is partly empty
    # (N = 160: 17% fewer tiles). Same artifacts; only the runtime views change.
    flat = npad == N and N % 64 != 0 and positions % 256 == 0
    prow, pcol = (2, positions // 2) if flat else (bn, N)
    orow, ocol = (4, positions // 4) if flat else (bn, N)
    ab = ab.view(2 * D, bn, npad)
    u = u.view(D * B, N, npad)
    x3 = x.view(bn, N, C).permute(1, 2, 0)
    out3 = output.view(bn, N, C).permute(1, 2, 0)
    wpi = p_in_weight.as_strided((2 * D, C, 1), (C, 1, 2 * D * C))
    wgi = g_in_weight.as_strided((2 * D, C, 1), (C, 1, 2 * D * C))
    wpo = p_out_weight.as_strided((C, D, 1), (D, 1, C * D))
    wgo = g_out_weight.as_strided((C, C, 1), (C, 1, C * C))
    # output pair tiles (four rows x 64 columns); the row-view count keeps the earlier grid rule
    output_tiles = (
        ((orow + 3) // 4) * ((ocol + 63) // 64)
        if flat
        else (bn * ((N + 127) // 128) + 1) // 2
    )
    projection_tiles = ((prow + 1) // 2) * ((pcol + 63) // 64)
    sms = _sms(x.device)
    hb = int(bool(has_bias))
    eps = float(eps)
    two_cta = _two_cta(N, positions)
    pkey = _proj_key(positions, C, D)
    bkey = ("contraction", bool(outgoing), two_cta)
    okey = ("output_two_rows_step", C, D)
    if pkey not in _CODE:
        _CODE[pkey] = (
            projection_g2 if _proj_g2(positions) else projection
        ).compile_proj2(C, D, 0, False, 1)
    out3p = output.view(prow, pcol, C).permute(1, 2, 0)
    _CODE[pkey](
        x.view(prow, pcol, C).permute(1, 2, 0),
        wpi,
        wgi,
        ab.view(2 * D, prow, pcol) if flat else ab,
        mask.view(prow, pcol),
        mask.view(-1),
        stats.view(prow, pcol, 2),
        norm_in_weight,
        norm_in_bias,
        p_in_bias,
        g_in_bias,
        wgo,
        out3p,
        g_out_bias,
        eps,
        2 * min(projection_tiles, sms // 2),
        hb,
        L2_FIRST if 64 * 1024**2 < positions * D * 4 <= 160 * 1024**2 else L2_NORMAL,
    )
    if outgoing:
        av = ab[:D].view(D * B, N, npad).permute(1, 2, 0)[:, :N]
        bv = ab[D:].view(D * B, N, npad).permute(1, 2, 0)[:, :N]
    else:
        av = ab[:D].view(D * B, N, npad).permute(2, 1, 0)[:N]
        bv = ab[D:].view(D * B, N, npad).permute(2, 1, 0)[:N]
    uv = u[:, :, :N].permute(1, 2, 0)
    if bkey not in _CODE:
        _CODE[bkey] = contraction.compile_bmm(two_cta, av, bv, uv)
    # U is re-read by the output stage: keep it in L2 up to 640 MB of stage traffic, and up to 1 GB when
    # every channel plane is a single paired tile (each a/b panel is read once, so U cannot evict re-reads)
    single = two_cta and N <= 256
    l2c = (
        L2_LAST
        if positions * D * 6 <= (1024 if single else 640) * 1024**2
        else L2_NORMAL
    )
    # 2-CTA tiles with N <= 256 cover a whole channel plane: every a/b panel is read once.
    l2ab = (
        L2_FIRST
        if positions * D * 4 <= 128 * 1024**2 or (two_cta and N <= 256)
        else L2_NORMAL
    )
    bmm_grid = _contraction_grid(N, sms // (2 if two_cta else 1), two_cta)
    _CODE[bkey](av, bv, uv, bmm_grid, l2c, l2ab)
    if okey not in _CODE:
        _CODE[okey] = output_stage.compile_out3(C, D, 0, 0)
    if flat:
        u3 = u.view(D, orow, ocol).permute(2, 0, 1)
        x3 = x.view(orow, ocol, C).permute(1, 2, 0)
        out3 = output.view(orow, ocol, C).permute(1, 2, 0)
    else:
        u3 = u.view(D, bn, npad).permute(2, 0, 1)[:N]
    l2f = L2_FIRST if positions * D * 6 <= 640 * 1024**2 else L2_NORMAL
    _CODE[okey](
        x3,
        u3,
        wpo,
        wgo,
        out3,
        out3,
        norm_in_weight,
        norm_in_bias,
        norm_out_weight,
        norm_out_bias,
        p_out_bias,
        g_out_bias,
        stats.view(orow, ocol, 2),
        eps,
        2 * min(output_tiles, sms // 2),
        hb,
        l2f,
        1 if _PF_LO <= positions <= _PF_HI else 0,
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
    "kf_trimul_sm103_inference_gen_c128d128_contraction_0_0_sm103a": "tttill",
    "kf_trimul_sm103_inference_gen_c128d128_contraction_0_1_sm103a": "tttill",
    "kf_trimul_sm103_inference_gen_c128d128_contraction_1_0_sm103a": "tttill",
    "kf_trimul_sm103_inference_gen_c128d128_contraction_1_1_sm103a": "tttill",
    "kf_trimul_sm103_inference_gen_c128d128_gb300_contraction_0_0_sm103a": "tttill",
    "kf_trimul_sm103_inference_gen_c128d128_gb300_contraction_0_1_sm103a": "tttill",
    "kf_trimul_sm103_inference_gen_c128d128_gb300_contraction_1_0_sm103a": "tttill",
    "kf_trimul_sm103_inference_gen_c128d128_gb300_contraction_1_1_sm103a": "tttill",
    "kf_trimul_sm103_inference_gen_c128d128_gb300_output_two_rows_step_128_128_sm103a": "tttttttttttttfiili",
    "kf_trimul_sm103_inference_gen_c128d128_gb300_projection_two_groups_128_128_sm103a": "ttttttttttttttfiil",
    "kf_trimul_sm103_inference_gen_c128d128_gb300_projection_two_rows_step_shuffle_syncfix_128_128_sm103a": "ttttttttttttttfiil",
    "kf_trimul_sm103_inference_gen_c128d128_output_two_rows_step_128_128_sm103a": "tttttttttttttfiili",
    "kf_trimul_sm103_inference_gen_c128d128_projection_two_groups_128_128_sm103a": "ttttttttttttttfiil",
    "kf_trimul_sm103_inference_gen_c128d128_projection_two_rows_step_shuffle_syncfix_128_128_sm103a": "ttttttttttttttfiil",
}
