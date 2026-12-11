# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""Host side of the prebuilt SM90 AVO TriMul kernel (BF16 triangle multiplicative update).

Validation, weight packing, scratch and path selection for the CUDA entry points of the
extension's ``trimul_cutedsl.zhifan_sm90`` submodule (built at wheel build from
cpp/trimul_cutedsl/zhifan_sm90/). ``aot.py`` loads this file as a private module and sets
``_LIB`` to that submodule; nothing here compiles code at run time.
"""

import torch

_LIB = None  # the extension's zhifan_sm90 submodule (set by aot.py)
_SUPPORTED_C = (32, 64, 128, 256, 384, 512)

# PER-CALL HOST WORK WAS THE COST, NOT THE KERNELS.
#
# Measured under kernelcatcher CI (torch.compile fullgraph, no CUDA graphs,
# end-to-end latency of one call): this kernel floors at ~0.357 ms at every N,
# while its GPU time at B1/N128/C32 is 0.013 ms. Upstream therefore cached the
# packed weights and a launch plan across calls, keyed on (weight tensor, ._version).
#
# That key cannot see every weight change. `p.data = t`, `p.data.copy_(t)` and
# `module.cpu(); module.cuda()` / `module.to(...)` (nn.Module._apply assigns `.data`)
# change a weight's values or address without bumping ._version, so a cached pack
# went stale (wrong output, no error) and a cached plan read the old, freed weight
# storage. No key fixes `p.data.copy_(t)`: pointer, storage, version and metadata all
# stay the same while the values change. So nothing derived from the weights is kept
# between calls: the weights are packed on every call (one small kernel), and no
# plan stores weight pointers.
#
# Scratch (ab/product/stats/scratch: ~3 GiB at B1/N2048, ~13 GiB summed over the cuEq
# cells) is allocated per call from the current stream's caching allocator, like every
# other KF slot. A per-(shape, stream) cache pinned it for the life of the process, out of
# reach of torch.cuda.empty_cache(); per-call blocks go back to the allocator when the
# call returns, are stream-ordered (no sharing between overlapping streams), and under
# CUDA-graph capture belong to the graph.


def release_workspace():
    """Return the caching allocator's free blocks (this module keeps no buffers).

    kernelcatcher's adapter calls this between cells.
    """
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass


def _cudagraph_tree_active(device_index):
    """True when torch.compile(mode="reduce-overhead") CUDA-graph trees are live.

    Their warmup runs inside the graph's private memory pool while
    is_current_stream_capturing() is still False. Upstream selects its paths as
    under capture there (the direct weight-load paths for C <= 64 and C = 512);
    kept so the kernels a graph records are unchanged.
    """
    try:
        if not torch._C._is_key_in_tls("tree_manager_containers"):
            return False
        from torch._inductor import cudagraph_trees

        return cudagraph_trees.get_container(device_index).tree_manager is not None
    except Exception:
        return False


def _check(status, operation):
    if status:
        raise RuntimeError(f"{operation} failed ({status})")


def _contiguous(tensor, name, shape, device):
    if tensor is None or tuple(tensor.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if tensor.dtype != torch.bfloat16 or tensor.device != device or not tensor.is_cuda:
        raise ValueError(f"{name} must be CUDA bfloat16 on {device}")
    return tensor.contiguous()


def _ptr(tensor):
    return 0 if tensor is None else tensor.data_ptr()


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
    output=None,
    out=None,
):
    # `output` is the name KF v4/v6 use and the name kernelcatcher's adapter
    # passes; `out` is kept as an alias so nothing that already calls it breaks.
    if output is None:
        output = out
    # When has_bias is false the bias slots carry no information (callers pass
    # placeholders); the kernels never read them.
    if not has_bias:
        p_in_bias = g_in_bias = p_out_bias = g_out_bias = None
    if x.ndim != 4 or x.shape[1] != x.shape[2]:
        raise ValueError("x must have shape [B,N,N,C]")
    B, N, _, C = x.shape
    if B <= 0 or N <= 0 or C not in _SUPPORTED_C:
        raise ValueError(f"Expected B,N > 0 and C in {_SUPPORTED_C}")
    if not x.is_cuda or x.dtype != torch.bfloat16:
        raise ValueError("x must be CUDA bfloat16")
    has_bias = bool(has_bias)
    incoming = not bool(outgoing)
    eps = float(eps)
    device = x.device

    # The cuBLAS handle and all raw launches must use the input device's
    # current stream, even when another CUDA device is current on entry.
    with torch.cuda.device(device):
        if _LIB is None:
            raise RuntimeError("the zhifan_sm90 extension submodule is not loaded")
        x = x.contiguous()
        scalar_input = x.data_ptr() % 16 != 0
        if scalar_input:
            x = x.clone()
        if mask is not None:
            mask = _contiguous(mask, "mask", (B, N, N), device)
        options = {"device": device, "dtype": torch.bfloat16}
        # Dynamic tensors are checked on every call.
        # Do not silently replace a caller's output with a contiguous copy.
        out = output
        if out is not None:
            if (
                out.shape != (B, N, N, C)
                or out.dtype != torch.bfloat16
                or out.device != device
                or not out.is_cuda
            ):
                raise ValueError("out must be [B,N,N,C] bfloat16 on the input device")
            if not out.is_contiguous() or out.data_ptr() % 16:
                raise ValueError("out must be contiguous and 16-byte aligned")
        stream = torch.cuda.current_stream(device).cuda_stream
        capturing = torch.cuda.is_current_stream_capturing() or _cudagraph_tree_active(
            device.index
        )

        if p_in_weight.ndim != 2:
            raise ValueError("p_in_weight must have shape [2*D,C]")
        D = p_in_weight.shape[0] // 2
        if D not in _SUPPORTED_C:
            raise ValueError(f"D must be in {_SUPPORTED_C}")
        CPAD = ((C + 63) // 64) * 64
        DPAD = ((D + 63) // 64) * 64
        count = B * D
        # Dense [D,B,N,N] planes let aligned batches share the fused row kernels.
        general_narrow = (
            C == D
            and C in (128, 256)
            and N > 100
            and N % 8 == 0
            and (has_bias or eps != 1e-5)
        )
        narrow = general_narrow or (
            C == D
            and C in (128, 256)
            and not has_bias
            and eps == 1e-5
            and (B == 1 or (N > 100 and N % 8 == 0))
        )
        pitch = N * N if narrow and B > 1 else ((N * N + 63) // 64) * 64 + 64
        if (
            narrow
            and C == 256
            and B > 1
            and 64 % B == 0
            and (N >= 768 or (N == 512 and B >= 16))
        ):
            # Keep batches dense and pad the fused channel stride by 128 bytes.
            pitch += 64 // B
        norm_in_weight = _contiguous(norm_in_weight, "norm_in_weight", (C,), device)
        norm_in_bias = _contiguous(norm_in_bias, "norm_in_bias", (C,), device)
        norm_out_weight = _contiguous(norm_out_weight, "norm_out_weight", (D,), device)
        norm_out_bias = _contiguous(norm_out_bias, "norm_out_bias", (D,), device)
        p_in_weight = _contiguous(p_in_weight, "p_in_weight", (2 * D, C), device)
        g_in_weight = _contiguous(g_in_weight, "g_in_weight", (2 * D, C), device)
        p_out_weight = _contiguous(p_out_weight, "p_out_weight", (C, D), device)
        g_out_weight = _contiguous(g_out_weight, "g_out_weight", (C, C), device)
        if has_bias:
            p_in_bias = _contiguous(p_in_bias, "p_in_bias", (2 * D,), device)
            g_in_bias = _contiguous(g_in_bias, "g_in_bias", (2 * D,), device)
            p_out_bias = _contiguous(p_out_bias, "p_out_bias", (C,), device)
            g_out_bias = _contiguous(g_out_bias, "g_out_bias", (C,), device)
        else:
            p_in_bias = g_in_bias = p_out_bias = g_out_bias = None

        # Path selection as upstream's: it packed the weights (and reused the pack) on
        # eager calls and loaded them directly under capture, where packs were not cached.
        # Only C <= 64 and C = 512 have direct paths; the cuEq sub-slot owns C = D = 128.
        project_ctas = B * ((N * N + 63) // 64)
        raw_weights = (
            capturing
            and C <= 64
            and project_ctas <= (3072 if C == 32 else 2048 if D == 64 else 4096)
            and all(
                t.data_ptr() % 16 == 0
                for t in (p_in_weight, g_in_weight, p_out_weight, g_out_weight)
            )
        )
        raw32, raw64 = raw_weights and C == 32, raw_weights and C == 64
        raw512 = (
            capturing
            and B == 1
            and C == D == 512
            and N == 128
            and not has_bias
            and all(
                t.data_ptr() % 16 == 0
                for t in (p_in_weight, g_in_weight, p_out_weight, g_out_weight)
            )
        )
        if raw512 and out is not None:
            # Pregating writes out while other CTAs still read inputs and raw weights.
            out_begin = out.data_ptr()
            out_end = out_begin + out.numel() * out.element_size()
            raw512 = all(
                t is None
                or out_end <= t.data_ptr()
                or t.data_ptr() + t.numel() * t.element_size() <= out_begin
                for t in (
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
                )
            )

        # CUDA pads only GEMM reduction widths and interleaves gate/value rows.
        # Contraction planes retain the logical D, without padded channels.
        compact64 = C == D == 64 and B * N * N >= 131072
        project_tile = (
            64 if D >= 64 and (C <= 128 or C >= 384) and not compact64 else 32
        )

        # The pack depends on the weights and on C/D/project_tile/narrow, never on B or N.
        # It is rebuilt on every call: see the header comment for why it is not cached.
        def _build_pack():
            if raw512:
                # Projection builds affine metadata and flags from live BF16 norms.
                return {
                    "gp": None,
                    "pop": p_out_weight,
                    "gop": g_out_weight,
                    "affine": None,
                    "identity": torch.empty((2,), device=device, dtype=torch.int32),
                }
            fold_gate = D == 256 and C in (256, 384)
            gp_ = None if raw_weights else torch.empty((4 * D, CPAD), **options)
            # TMA can read the original row-major weights when no padding is needed.
            pop_ = (
                p_out_weight
                if C == CPAD and D == DPAD and p_out_weight.data_ptr() % 16 == 0
                else torch.empty((CPAD, DPAD), **options)
            )
            gop_ = (
                torch.empty((2 * C + 4, C), **options)
                if fold_gate
                else g_out_weight
                if C == CPAD and g_out_weight.data_ptr() % 16 == 0
                else torch.empty((CPAD, CPAD), **options)
            )
            affine_ = (
                torch.empty((4, C + 4), device=device, dtype=torch.float32)
                if narrow or (C in (384, 512) and 64 <= D <= C)
                else None
            )
            identity_ = torch.empty((2,), device=device, dtype=torch.int32)
            if not raw_weights:
                _check(
                    _LIB.launch_wide_pack(
                        p_in_weight.data_ptr(),
                        g_in_weight.data_ptr(),
                        p_out_weight.data_ptr(),
                        g_out_weight.data_ptr(),
                        gp_.data_ptr(),
                        pop_.data_ptr(),
                        gop_.data_ptr(),
                        norm_in_weight.data_ptr(),
                        norm_in_bias.data_ptr(),
                        norm_out_weight.data_ptr(),
                        norm_out_bias.data_ptr(),
                        _ptr(affine_),
                        identity_.data_ptr(),
                        C,
                        D,
                        project_tile,
                        stream,
                    ),
                    "CUDA weight pack launch",
                )
                if fold_gate and C != 256:
                    _check(
                        _LIB.launch_fold_output_gate(
                            gop_.data_ptr(),
                            norm_in_weight.data_ptr(),
                            norm_in_bias.data_ptr(),
                            C,
                            stream,
                        ),
                        "CUDA folded gate preparation",
                    )
            return {
                "gp": gp_,
                "pop": pop_,
                "gop": gop_,
                "affine": affine_,
                "identity": identity_,
            }

        pack = _build_pack()
        gp, pop, gop = pack["gp"], pack["pop"], pack["gop"]
        affine, identity = pack["affine"], pack["identity"]

        # Scratch, per call (see the header comment).
        def _build_work():
            return {
                "ab": torch.empty((2, B, D, pitch), **options),
                "product": torch.empty((B, D, pitch), **options),
                "stats": torch.empty(
                    (0,)
                    if compact64 and B * N * N >= 262144 and N * N % 64 == 0
                    else (B, 2, N * N),
                    device=device,
                    dtype=torch.float32,
                ),
                "scratch": (
                    torch.empty((3, C, N * N), **options)
                    if narrow and N <= 100
                    else None
                ),
            }

        work = _build_work()
        ab, product, stats = work["ab"], work["product"], work["stats"]
        if out is None:
            out = torch.empty((B, N, N, C), **options)

        if raw512:
            _check(
                _LIB.launch_pipeline_raw512(
                    x.data_ptr(),
                    _ptr(mask),
                    norm_in_weight.data_ptr(),
                    norm_in_bias.data_ptr(),
                    norm_out_weight.data_ptr(),
                    norm_out_bias.data_ptr(),
                    p_in_weight.data_ptr(),
                    g_in_weight.data_ptr(),
                    pop.data_ptr(),
                    gop.data_ptr(),
                    identity.data_ptr(),
                    ab.data_ptr(),
                    product.data_ptr(),
                    stats.data_ptr(),
                    out.data_ptr(),
                    torch.cuda.current_blas_handle(),
                    pitch,
                    incoming,
                    eps,
                    stream,
                ),
                "CUDA raw C512 pipeline launch",
            )
            return out
        if not raw_weights:
            _check(
                _LIB.launch_pipeline(
                    x.data_ptr(),
                    _ptr(mask),
                    norm_in_weight.data_ptr(),
                    norm_in_bias.data_ptr(),
                    norm_out_weight.data_ptr(),
                    norm_out_bias.data_ptr(),
                    gp.data_ptr(),
                    pop.data_ptr(),
                    gop.data_ptr(),
                    _ptr(p_in_bias),
                    _ptr(g_in_bias),
                    _ptr(p_out_bias),
                    _ptr(g_out_bias),
                    _ptr(affine),
                    identity.data_ptr(),
                    ab.data_ptr(),
                    product.data_ptr(),
                    stats.data_ptr(),
                    out.data_ptr(),
                    _ptr(work["scratch"]),
                    torch.cuda.current_blas_handle(),
                    B,
                    N,
                    C,
                    D,
                    pitch,
                    narrow,
                    general_narrow,
                    scalar_input,
                    has_bias,
                    incoming,
                    eps,
                    stream,
                ),
                "CUDA TriMul pipeline launch",
            )
            return out
        if raw32:
            _check(
                _LIB.launch_wide_project_raw32(
                    x.data_ptr(),
                    _ptr(mask),
                    norm_in_weight.data_ptr(),
                    norm_in_bias.data_ptr(),
                    p_in_weight.data_ptr(),
                    g_in_weight.data_ptr(),
                    p_out_weight.data_ptr(),
                    g_out_weight.data_ptr(),
                    pop.data_ptr(),
                    gop.data_ptr(),
                    norm_out_weight.data_ptr(),
                    norm_out_bias.data_ptr(),
                    _ptr(p_in_bias),
                    _ptr(g_in_bias),
                    ab.data_ptr(),
                    B,
                    N,
                    C,
                    D,
                    pitch,
                    has_bias,
                    eps,
                    stream,
                    identity.data_ptr(),
                    stats.data_ptr(),
                ),
                "CUDA raw C32 project launch",
            )
        elif raw64:
            _check(
                _LIB.launch_wide_project_raw64(
                    x.data_ptr(),
                    _ptr(mask),
                    norm_in_weight.data_ptr(),
                    norm_in_bias.data_ptr(),
                    p_in_weight.data_ptr(),
                    g_in_weight.data_ptr(),
                    p_out_weight.data_ptr(),
                    pop.data_ptr(),
                    norm_out_weight.data_ptr(),
                    norm_out_bias.data_ptr(),
                    _ptr(p_in_bias),
                    _ptr(g_in_bias),
                    ab.data_ptr(),
                    B,
                    N,
                    C,
                    D,
                    pitch,
                    has_bias,
                    eps,
                    stream,
                    identity.data_ptr(),
                    stats.data_ptr(),
                ),
                "CUDA raw C64 project launch",
            )
        a_ptr = ab.data_ptr()
        b_ptr = a_ptr + count * pitch * 2
        _check(
            _LIB.launch_contract(
                torch.cuda.current_blas_handle(),
                a_ptr,
                b_ptr,
                product.data_ptr(),
                N,
                count,
                pitch,
                incoming,
            ),
            "cuBLAS contraction",
        )
        _check(
            _LIB.launch_wide_finish(
                x.data_ptr(),
                product.data_ptr(),
                norm_in_weight.data_ptr(),
                norm_in_bias.data_ptr(),
                norm_out_weight.data_ptr(),
                norm_out_bias.data_ptr(),
                pop.data_ptr(),
                gop.data_ptr(),
                _ptr(p_out_bias),
                _ptr(g_out_bias),
                out.data_ptr(),
                B,
                N,
                C,
                D,
                pitch,
                has_bias,
                eps,
                stream,
                identity.data_ptr(),
                stats.data_ptr(),
            ),
            "CUDA finish launch",
        )
        return out
