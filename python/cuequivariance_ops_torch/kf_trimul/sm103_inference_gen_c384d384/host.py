# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""B300 v2 generalist TriMul inference for C/D = 384/384, on prebuilt cubins (BIO-1364).

KF campaign hgypn6hc7n3mnb2pmvgy1q157c, kernel 75d9e3e4c5, round 8. The export's host side
(``cpp/trimul_cutedsl/generation_inputs/kf_trimul_sm103_inference_gen_c384d384/kernel.py``: ``run()`` and every helper it
calls, VERBATIM) with its compile factories replaced by ``_Launch`` (one prebuilt image per
compile key, launched by ``FAMILY.launch`` with the same arguments in the same order). Scratch,
configuration choice, grid sizes and stream order are the export's. Two image sets (B300 148 SMs, GB300 152 SMs; ``aot_host.Families``)
are picked by the device's SM count; any other SM count is declined.
"""

# The verbatim export code keeps its unused locals.
# ruff: noqa: F841
import torch

from ..aot_host import (
    Families,
    Family,
    check_arity,
    device_sms,
    param_kinds,
)

FAMILY = Family("kf_trimul_sm103_inference_gen_c384d384", {(10, 3): "sm_103a"}, sms=148)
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
    "kf_trimul_sm103_inference_gen_c384d384_gb300", {(10, 3): "sm_103a"}, sms=152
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
proj3 = bmmk = outk = simt = None


def _max_clusters(dev, size):
    """The export's ``_max_clusters``: cutlass HardwareInfo's answer for the device's SM count,
    measured on each validated product (the families decline other devices)."""
    return _MAX_CLUSTERS[device_sms(dev)][size]


_MAX_CLUSTERS = {148: {1: 148, 2: 74, 4: 33, 8: 15}, 152: {1: 152, 2: 76, 4: 36, 8: 15}}


# ---- verbatim from the export ----
NPAD_ALIGN = 8


L2_EVICT_NORMAL = 0x1000000000000000


L2_EVICT_FIRST = 0x12F0000000000000


L2_EVICT_LAST = 0x14F0000000000000


L2_HINT_BYTES = 640 * 1024 * 1024


L2_AB_HINT_BYTES = 128 * 1024 * 1024


MASK_INDEX_LIMIT = (1 << 31) - (1 << 20)


def _fast_class(C, D):
    return C == 384 and D == 384


def compile_keys(B, N, C, D, outgoing, has_bias):
    """Compile keys a call with these arguments uses (host only: no GPU, no compilation)."""
    if N < 128:
        raise ValueError(
            f"trimul: N = {N} < 128 is not supported (route small N elsewhere)"
        )
    if not _fast_class(C, D):
        return [("simt", C, D)]
    seg = _seg_tiles(N)
    return [
        ("proj", C, D, seg),
        ("bmm", bool(outgoing), _bmm_cfg(N)),
        ("out", C, D, seg),
    ]


def _seg_tiles(N):
    """Input / output stage tiling class (closed-form rule of N): True when the pair grid is row-tiled (N % 8 != 0)
    and a row's last 128-position tile would be at most half full (0 < N % 128 <= 64); such tiles are pairs of
    consecutive 64-position row segments."""
    return N % 8 != 0 and 0 < N % 128 <= 64


def _bmm_cfg(N):
    """Contraction tile class, a closed-form rule of the size regime of N:
    0: 1-CTA 128x128 tiles (N <= 128, one tile per plane);
    1: 2-CTA 256x256 tiles (128 < N <= 256: one tile per plane; N > 384);
    2: 1-CTA 128x192 tiles in (1, 2) clusters that multicast the shared A panel (256 < N <= 384: a plane is
       3 x 1 cluster tiles, 1.5x less L2->SMEM operand traffic than 128x128 tiles)."""
    if N <= 128:
        return 0
    if N <= 256 or N > 384:
        return 1
    return 2


def _compile_bmm(cfg, av, bv, cv):
    if cfg == 1:
        return bmmk.compile_bmm(True, av, bv, cv, None, None)
    if cfg == 2:
        return bmmk.compile_bmm(False, av, bv, cv, 192, (1, 2))
    return bmmk.compile_bmm(False, av, bv, cv, None, None)


def _workspace(dev, nbytes):
    """Per-call scratch from the PyTorch caching allocator on the current stream: memory stays bounded (no
    buffers outlive the call), CUDA-graph capture uses the graph's private pool, and concurrent streams never
    share writable scratch."""
    return torch.empty(nbytes, dtype=torch.uint8, device=dev)


def _carve(buf, offset, shape, dtype):
    n = 1
    for s in shape:
        n *= s
    nbytes = n * torch.empty((), dtype=dtype).element_size()
    t = buf[offset : offset + nbytes].view(dtype).view(shape)
    return t, offset + ((nbytes + 1023) // 1024) * 1024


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
    og,
    hb,
    eps,
    output,
):
    B, N, _, C = x.shape
    D = p_in_weight.shape[0] // 2
    dev = x.device
    M = B * N * N
    BN = B * N
    Npad = (N + NPAD_ALIGN - 1) // NPAD_ALIGN * NPAD_ALIGN
    # L2 policy (monotone size rule, run-time kernel arguments)
    if M * D * 6 <= L2_HINT_BYTES:
        l2_last, l2_first = L2_EVICT_LAST, L2_EVICT_FIRST
    else:
        l2_last = l2_first = L2_EVICT_NORMAL
    l2_ab = L2_EVICT_FIRST if M * D * 4 <= L2_AB_HINT_BYTES else L2_EVICT_NORMAL

    ab_bytes = 2 * D * BN * Npad * 2
    u_bytes = D * BN * Npad * 2
    s_bytes = BN * N * C * 2
    st_bytes = 64
    total = 0
    for nb in (ab_bytes, u_bytes, s_bytes, st_bytes):
        total += (nb + 1023) // 1024 * 1024
    ws = _workspace(dev, total)
    off = 0
    ab, off = _carve(ws, off, (2 * D, BN, Npad), torch.bfloat16)
    U, off = _carve(ws, off, (D * B, N, Npad), torch.bfloat16)
    S, off = _carve(ws, off, (BN, N, C), torch.bfloat16)
    stats, off = _carve(
        ws, off, (1, 2, 2), torch.float32
    )  # placeholder: statistics are not exported

    if N % 8 == 0:
        # Npad == N: the pair grid is one contiguous run of M positions in x, S, mask, ab and U, so the input and
        # output stages walk flat 128-position tiles across row boundaries (no partial last tile per row).
        x3 = x.view(1, M, C).permute(1, 2, 0)
        s3 = S.view(1, M, C).permute(1, 2, 0)
        ab3 = ab.view(2 * D, 1, M).permute(0, 2, 1)
        mk2 = mask.view(1, M)
        u3 = U.view(D, 1, M).permute(2, 0, 1)
        out3 = output.view(1, M, C).permute(1, 2, 0)
        tiles = (M + 127) // 128
        ptiles = tiles
        segm = False
    else:
        x3 = x.view(BN, N, C).permute(1, 2, 0)
        s3 = S.permute(1, 2, 0)
        ab3 = ab.permute(0, 2, 1)[:, :N, :]
        mk2 = mask.view(BN, N)
        u3 = U.view(D, BN, Npad).permute(2, 0, 1)[:N]
        out3 = output.view(BN, N, C).permute(1, 2, 0)
        # 0 < N % 128 <= 64: the input and output stages tile the rows as pairs of 64-position row segments (two
        # half boxes per tile), so a row's short tail shares a tile with the next segment instead of padding a
        # whole 128-position tile; otherwise 128-position tiles within a row (same tile count, one box)
        segm = _seg_tiles(N)
        if segm:
            tiles = (BN * ((N + 63) // 64) + 1) // 2
        else:
            tiles = BN * ((N + 127) // 128)
        ptiles = tiles
    grid2 = 2 * min((tiles + 1) // 2, _max_clusters(dev, 2))
    gridp = grid2

    kp = _get(
        ("proj", C, D, segm), lambda: proj3.compile_proj3(C, D, 0, True, False, segm)
    )
    kp(
        x3,
        p_in_weight,
        g_in_weight,
        g_out_weight,
        ab3,
        s3,
        mk2,
        mask.view(-1),
        stats,
        norm_in_weight,
        norm_in_bias,
        p_in_bias,
        g_in_bias,
        g_out_bias,
        eps,
        gridp,
        hb,
    )

    L = D * B
    Uv = U[:, :, :N]
    if og:  # U[i, j] = sum_k a[i, k] b[j, k]   (k = column of the pair grid)
        av = ab[:D].view(L, N, Npad).permute(1, 2, 0)[:, :N]
        bv = ab[D:].view(L, N, Npad).permute(1, 2, 0)[:, :N]
    else:  # U[i, j] = sum_k a[k, i] b[k, j]   (k = row of the pair grid)
        av = ab[:D].view(L, N, Npad).permute(2, 1, 0)[:N]
        bv = ab[D:].view(L, N, Npad).permute(2, 1, 0)[:N]
    cv = Uv.permute(1, 2, 0)
    cfg = _bmm_cfg(N)
    kb = _get(("bmm", og, cfg), lambda: _compile_bmm(cfg, av, bv, cv))
    kb(av, bv, cv, l2_last, l2_ab)

    wpo = p_out_weight.as_strided((C, D, 1), (D, 1, C * D))
    wgo = g_out_weight.as_strided((C, C, 1), (C, 1, C * C))
    ko = _get(("out", C, D, segm), lambda: outk.compile_out3(C, D, 3, 0, segm))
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
        gridp,
        hb,
        l2_first,
    )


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
            f"trimul: N = {N} < 128 is not supported (route small N elsewhere)"
        )
    if C % 8 != 0 or D % 8 != 0:
        raise ValueError(f"trimul: C = {C} and D = {D} must be multiples of 8")
    if not _fast_class(C, D):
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
    if 8 * N * N >= MASK_INDEX_LIMIT:
        raise ValueError(f"trimul: N = {N} exceeds the supported maximum 16383")
    og = bool(outgoing)
    hb = 1 if bool(has_bias) else 0
    eps = float(eps)
    # Batch chunks keep the flat mask index below 2^31; every chunk base stays 16-byte aligned for every tensor
    # (chunk * N * N * 2 bytes is a multiple of 16 for the mask; x / output rows are C * 2 = 768 bytes).
    step = 8 // _gcd(N * N, 8)
    chunk = max(step, (MASK_INDEX_LIMIT // (N * N)) // step * step)
    for b0 in range(0, B, chunk):
        b1 = min(B, b0 + chunk)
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
            og,
            hb,
            eps,
            output[b0:b1],
        )


def _gcd(a, b):
    while b:
        a, b = b, a % b
    return a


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
    "kf_trimul_sm103_inference_gen_c384d384_bmm_0_0_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c384d384_bmm_0_1_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c384d384_bmm_0_2_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c384d384_bmm_1_0_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c384d384_bmm_1_1_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c384d384_bmm_1_2_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c384d384_gb300_bmm_0_0_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c384d384_gb300_bmm_0_1_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c384d384_gb300_bmm_0_2_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c384d384_gb300_bmm_1_0_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c384d384_gb300_bmm_1_1_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c384d384_gb300_bmm_1_2_sm103a": "tttll",
    "kf_trimul_sm103_inference_gen_c384d384_gb300_out_384_384_0_sm103a": "tttttttttttttfiil",
    "kf_trimul_sm103_inference_gen_c384d384_gb300_out_384_384_1_sm103a": "tttttttttttttfiil",
    "kf_trimul_sm103_inference_gen_c384d384_gb300_proj_384_384_0_sm103a": "ttttttttttttttfii",
    "kf_trimul_sm103_inference_gen_c384d384_gb300_proj_384_384_1_sm103a": "ttttttttttttttfii",
    "kf_trimul_sm103_inference_gen_c384d384_out_384_384_0_sm103a": "tttttttttttttfiil",
    "kf_trimul_sm103_inference_gen_c384d384_out_384_384_1_sm103a": "tttttttttttttfiil",
    "kf_trimul_sm103_inference_gen_c384d384_proj_384_384_0_sm103a": "ttttttttttttttfii",
    "kf_trimul_sm103_inference_gen_c384d384_proj_384_384_1_sm103a": "ttttttttttttttfii",
}
