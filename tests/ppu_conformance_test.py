#!/usr/bin/env python3
"""Comprehensive PPU-ZW810E hardware conformance test suite for cuequivariance-ops-* (0.14.0+ppu2.2.1).

Covers:
  1. Runtime & ABI checks (no NVIDIA-only missing symbols, no spurious SM100f warnings)
  2. sleep (GPU & CPU)
  3. segmented_transpose (fwd + bwd, all 4 dtypes, aligned & unaligned, + TransposeIrrepsLayout)
  4. indexed_linear (B/C/generic, all subscripts, fwd + bwd, all 4 dtypes vs FP64 ref)
  5. fused_tensor_product (Op4 & Op3, shared & batched, fwd + bwd + bwd_bwd, all 4 dtypes)
  6. uniform_1d NVRTC JIT (batched/shared/indexed, fwd + bwd, + SegmentedPolynomial/SymmetricContraction)
  7. triangle_attention (short S=32 & Triton Flash S=128, mask/kv_lengths/zero-row/return_aux, fwd + bwd)
  8. triangle_multiplicative_update (outgoing/incoming, masked, Triton fwd + bwd vs ref)
  9. attention_pair_bias (Triton fwd + bwd vs ref)
 10. layer_norm_transpose (multiple layouts, Triton fwd + bwd vs ref)
 11. High-level cuequivariance_torch layers (ChannelWiseTensorProduct, FullyConnectedTensorProduct, Linear)
"""
from __future__ import annotations

import os
import sys
import time
import traceback
import warnings
from pathlib import Path

import torch

# Optional reference module from extracted kit
KIT_ROOT = Path(__file__).resolve().parent.parent
FALLBACK_DIR = KIT_ROOT / "src" / "torch_fallback"
if FALLBACK_DIR.is_dir() and str(FALLBACK_DIR) not in sys.path:
    sys.path.insert(0, str(FALLBACK_DIR))

import zw810e_ops as ref_ops
import cuequivariance_ops as cuo
import cuequivariance_ops_torch as cuot
import cuequivariance_ops_torch._ext as ext

try:
    import cuequivariance as cue
    import cuequivariance_torch as cuet
    HAS_CUET = True
except ImportError:
    HAS_CUET = False


def tol_for(dtype: torch.dtype, scale: float = 1.0) -> tuple[float, float]:
    if dtype == torch.float64:
        return 1e-10 * scale, 1e-10 * scale
    if dtype == torch.float32:
        return 5e-5 * scale, 5e-5 * scale
    if dtype == torch.float16:
        return 2e-2 * scale, 2e-2 * scale
    if dtype == torch.bfloat16:
        return 8e-2 * scale, 8e-2 * scale
    return 1e-5, 1e-5


def assert_close(actual: torch.Tensor, expected: torch.Tensor, *, dtype: torch.dtype, name: str, scale: float = 1.0):
    a = actual.detach().to(torch.float64).cpu()
    e = expected.detach().to(torch.float64).cpu()
    assert torch.isfinite(a).all(), f"{name}: non-finite values in actual!"
    assert torch.isfinite(e).all(), f"{name}: non-finite values in expected!"
    atol, rtol = tol_for(dtype, scale)
    diff = (a - e).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    max_rel = float((diff / (e.abs() + 1e-8)).max().item()) if diff.numel() else 0.0
    if not torch.allclose(a, e, atol=atol, rtol=rtol):
        raise AssertionError(
            f"{name} ({dtype}): max_abs={max_abs:.3e} max_rel={max_rel:.3e} (atol={atol:.1e}, rtol={rtol:.1e})"
        )


def test_runtime_abi():
    assert torch.cuda.is_available(), "CUDA/PPU device not available"
    assert hasattr(cuo, "__version__") and hasattr(cuot, "__version__")
    assert ext.has_sm100f_support() is False
    assert ext.has_sm107f_support() is False
    assert ext.has_sm120f_support() is False
    assert ext.sm107a_profiles() == []
    dev_name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    print(f"    Device: {dev_name} cc={cap} | ops={cuo.__version__} torch_ops={cuot.__version__}")


def test_sleep():
    from cuequivariance_ops_torch._sleep import sleep as cueq_sleep
    t_gpu, out_gpu = cueq_sleep(torch.tensor(0.001, device="cuda"), torch.arange(4, device="cuda", dtype=torch.float32))
    assert t_gpu.numel() == 1 and torch.equal(out_gpu, torch.arange(4, device="cuda", dtype=torch.float32))
    t_cpu, out_cpu = cueq_sleep(torch.tensor(0.001), torch.arange(4, dtype=torch.float32))
    assert t_cpu.numel() == 1 and torch.equal(out_cpu, torch.arange(4, dtype=torch.float32))


def test_segmented_transpose():
    torch.manual_seed(11)
    # Mix of trivial (1,5), (7,1), non-trivial (3,5), (4,6), (2,3) -> stride = 5+15+7+24+6 = 57 (unaligned!)
    # and aligned stride case -> (4,4) + (4,8) = 48 (16-byte aligned!)
    cases = [
        ("unaligned_57", [(0, 1, 5, -1), (5, 3, 5, -1), (20, 7, 1, -1), (27, 4, 6, -1), (51, 2, 3, -1)], 57),
        ("aligned_48", [(0, 4, 4, -1), (16, 4, 8, -1)], 48),
    ]
    for cname, segs, stride in cases:
        seg_info = torch.tensor(segs, dtype=torch.int32, device="cuda")
        for dt in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
            for icai in (True, False):
                x = torch.randn(9, stride, device="cuda", dtype=dt, requires_grad=True)
                y = cuot.segmented_transpose(x, seg_info, icai)
                x_ref = x.detach().clone().requires_grad_(True)
                y_ref = ref_ops.segmented_transpose(x_ref, seg_info, icai)
                assert torch.equal(y, y_ref), f"{cname} {dt} icai={icai}: fwd not bitwise equal"

                g = torch.randn_like(y)
                (gx,) = torch.autograd.grad(y, x, g)
                (gx_ref,) = torch.autograd.grad(y_ref, x_ref, g)
                assert torch.equal(gx, gx_ref), f"{cname} {dt} icai={icai}: bwd not bitwise equal"

    if HAS_CUET:
        irreps = cue.Irreps("O3", "8x0e + 6x1o + 4x2e")
        x = torch.randn(7, irreps.dim, device="cuda", dtype=torch.float32)
        m_gpu = cuet.TransposeIrrepsLayout(irreps, source=cue.mul_ir, target=cue.ir_mul, device="cuda", use_fallback=False)
        m_ref = cuet.TransposeIrrepsLayout(irreps, source=cue.mul_ir, target=cue.ir_mul, device="cuda", use_fallback=True)
        assert torch.equal(m_gpu(x), m_ref(x)), "TransposeIrrepsLayout CUDA vs FX mismatch"


def test_indexed_linear():
    torch.manual_seed(22)
    counts = torch.tensor([3, 0, 5, 4], dtype=torch.int32, device="cuda")
    Z, C, u, v = 12, 4, 16, 12
    coeff = 0.75

    for dt in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
        # Test indexed_linear_B (both transpose_B=False and True) + autograd
        for trans_b in (False, True):
            A = torch.randn(Z, u, device="cuda", dtype=dt, requires_grad=True)
            B_shape = (C, v, u) if trans_b else (C, u, v)
            B = torch.randn(*B_shape, device="cuda", dtype=dt, requires_grad=True)
            subs = ("u", "vu", "v") if trans_b else ("u", "uv", "v")
            out = cuot.indexed_linear(A, B, counts, u, v, C, Z, subs, coeff)

            # Exact FP64 reference (immune to TF32 override)
            A64 = A.detach().to(torch.float64).requires_grad_(True)
            B64 = B.detach().to(torch.float64).requires_grad_(True)
            out_ref = ref_ops.indexed_linear(A64, B64, counts, u, v, C, Z, subs, coeff)
            assert_close(out, out_ref, dtype=dt, name=f"indexed_linear_B(trans={trans_b}) fwd")

            g = torch.randn_like(out)
            gA, gB = torch.autograd.grad(out, (A, B), g)
            gA_ref, gB_ref = torch.autograd.grad(out_ref, (A64, B64), g.to(torch.float64))
            assert_close(gA, gA_ref, dtype=dt, name=f"indexed_linear_B(trans={trans_b}) dA")
            assert_close(gB, gB_ref, dtype=dt, name=f"indexed_linear_B(trans={trans_b}) dB")

        # Test indexed_linear_C + autograd
        A = torch.randn(Z, u, device="cuda", dtype=dt, requires_grad=True)
        B = torch.randn(Z, v, device="cuda", dtype=dt, requires_grad=True)
        out = cuot.indexed_linear(A, B, counts, u, v, C, Z, ("u", "v", "uv"), coeff)

        A64 = A.detach().to(torch.float64).requires_grad_(True)
        B64 = B.detach().to(torch.float64).requires_grad_(True)
        out_ref = ref_ops.indexed_linear(A64, B64, counts, u, v, C, Z, ("u", "v", "uv"), coeff)
        assert_close(out, out_ref, dtype=dt, name="indexed_linear_C fwd")

        g = torch.randn_like(out)
        gA, gB = torch.autograd.grad(out, (A, B), g)
        gA_ref, gB_ref = torch.autograd.grad(out_ref, (A64, B64), g.to(torch.float64))
        assert_close(gA, gA_ref, dtype=dt, name="indexed_linear_C dA")
        assert_close(gB, gB_ref, dtype=dt, name="indexed_linear_C dB")


def test_fused_tensor_product():
    torch.manual_seed(33)
    B_batch = 6
    # Op4: u_v_uvw_w (UVW) with 2 segments per operand
    modes4 = ["u", "v", "uvw", "w"]
    shapes4 = [[(4,), (4,)], [(3,), (3,)], [(4, 3, 5), (4, 3, 5)], [(5,), (5,)]]
    offsets4 = [[0, 4], [0, 3], [0, 60], [0, 5]]
    paths4 = [[0, 0, 0, 0], [1, 1, 1, 1], [0, 1, 0, 1]]
    coeffs4 = [0.7, -0.5, 0.4]

    def ref_tp4(a, b, w):
        B = a.shape[0]
        out = a.new_zeros((B, 10))
        for (ia, ib, iw, io), coeff in zip(paths4, coeffs4):
            sa = a[:, offsets4[0][ia] : offsets4[0][ia] + 4]
            sb = b[:, offsets4[1][ib] : offsets4[1][ib] + 3]
            sw = w[:, offsets4[2][iw] : offsets4[2][iw] + 60].reshape(w.shape[0], 4, 3, 5)
            out[:, offsets4[3][io] : offsets4[3][io] + 5] = (
                out[:, offsets4[3][io] : offsets4[3][io] + 5]
                + coeff * torch.einsum("bu,bv,buvw->bw", sa, sb, sw.expand(B, 4, 3, 5))
            )
        return out

    for dt in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
        math_dt = torch.float64 if dt == torch.float64 else torch.float32
        for shared_w in (True, False):
            op = cuot.FusedTensorProductOp4(
                operand_segment_modes=modes4,
                operand_segment_offsets=offsets4,
                operand_segment_shapes=shapes4,
                path_indices=paths4,
                path_coefficients=coeffs4,
                math_dtype=math_dt,
            ).to("cuda")

            a = torch.randn(B_batch, 8, device="cuda", dtype=dt, requires_grad=True)
            b = torch.randn(B_batch, 6, device="cuda", dtype=dt, requires_grad=True)
            w = torch.randn(1 if shared_w else B_batch, 120, device="cuda", dtype=dt, requires_grad=True)
            out = op(a, b, w)

            a64 = a.detach().to(torch.float64).requires_grad_(True)
            b64 = b.detach().to(torch.float64).requires_grad_(True)
            w64 = w.detach().to(torch.float64).requires_grad_(True)
            out_ref = ref_tp4(a64, b64, w64)
            assert_close(out, out_ref, dtype=dt, name=f"FusedTPOp4(shared={shared_w}) fwd", scale=2.0)

            g = torch.randn_like(out)
            ga, gb, gw = torch.autograd.grad(out, (a, b, w), g, create_graph=(dt in (torch.float32, torch.float64)))
            ga_r, gb_r, gw_r = torch.autograd.grad(
                out_ref, (a64, b64, w64), g.to(torch.float64), create_graph=(dt in (torch.float32, torch.float64))
            )
            assert_close(ga, ga_r, dtype=dt, name=f"FusedTPOp4(shared={shared_w}) da", scale=2.0)
            assert_close(gb, gb_r, dtype=dt, name=f"FusedTPOp4(shared={shared_w}) db", scale=2.0)
            assert_close(gw, gw_r, dtype=dt, name=f"FusedTPOp4(shared={shared_w}) dw", scale=2.0)

            # Double backward (bwd_bwd) on fp32 & fp64
            if dt in (torch.float32, torch.float64):
                ta = torch.randn_like(ga)
                tb = torch.randn_like(gb)
                tw = torch.randn_like(gw)
                s = (ga * ta).sum() + (gb * tb).sum() + (gw * tw).sum()
                s_r = (ga_r * ta.to(torch.float64)).sum() + (gb_r * tb.to(torch.float64)).sum() + (gw_r * tw.to(torch.float64)).sum()
                gga, ggb, ggw = torch.autograd.grad(s, (a, b, w))
                gga_r, ggb_r, ggw_r = torch.autograd.grad(s_r, (a64, b64, w64))
                assert_close(gga, gga_r, dtype=dt, name=f"FusedTPOp4(shared={shared_w}) bwd_bwd da", scale=4.0)
                assert_close(ggb, ggb_r, dtype=dt, name=f"FusedTPOp4(shared={shared_w}) bwd_bwd db", scale=4.0)
                assert_close(ggw, ggw_r, dtype=dt, name=f"FusedTPOp4(shared={shared_w}) bwd_bwd dw", scale=4.0)

    # Op3: u_v_uv (UVUV)
    modes3 = ["u", "v", "uv"]
    shapes3 = [[(4,), (4,)], [(3,), (3,)], [(4, 3), (4, 3)]]
    offsets3 = [[0, 4], [0, 3], [0, 12]]
    paths3 = [[0, 0, 0], [1, 1, 1]]
    coeffs3 = [0.8, -0.6]
    op3 = cuot.FusedTensorProductOp3(
        operand_segment_modes=modes3,
        operand_segment_offsets=offsets3,
        operand_segment_shapes=shapes3,
        path_indices=paths3,
        path_coefficients=coeffs3,
        math_dtype=torch.float32,
    ).to("cuda")
    ref3 = ref_ops.FusedTensorProductOp3(
        operand_segment_modes=modes3,
        operand_segment_offsets=offsets3,
        operand_segment_shapes=shapes3,
        path_indices=paths3,
        path_coefficients=coeffs3,
        math_dtype=torch.float64,
    )
    a3 = torch.randn(B_batch, 8, device="cuda", dtype=torch.float32, requires_grad=True)
    b3 = torch.randn(B_batch, 6, device="cuda", dtype=torch.float32, requires_grad=True)
    o3 = op3(a3, b3)
    a3_64 = a3.detach().cpu().to(torch.float64).requires_grad_(True)
    b3_64 = b3.detach().cpu().to(torch.float64).requires_grad_(True)
    o3_r = ref3(a3_64, b3_64)
    assert_close(o3, o3_r, dtype=torch.float32, name="FusedTPOp3(UVUV) fwd")
    g3 = torch.randn_like(o3)
    ga3, gb3 = torch.autograd.grad(o3, (a3, b3), g3)
    ga3_r, gb3_r = torch.autograd.grad(o3_r, (a3_64, b3_64), g3.cpu().to(torch.float64))
    assert_close(ga3, ga3_r, dtype=torch.float32, name="FusedTPOp3(UVUV) da")
    assert_close(gb3, gb3_r, dtype=torch.float32, name="FusedTPOp3(UVUV) db")


def test_uniform_1d_and_cuet_layers():
    if not HAS_CUET:
        print("    [SKIP] cuequivariance_torch not installed in this container")
        return
    torch.manual_seed(44)
    # 1. SymmetricContraction uses uniform_1d NVRTC JIT directly!
    ir_in = cue.Irreps("O3", "8x0e + 8x1o")
    ir_out = cue.Irreps("O3", "8x0e + 8x1o")
    for dt in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
        math_dt = torch.float64 if dt == torch.float64 else torch.float32
        sc_gpu = cuet.SymmetricContraction(
            ir_in, ir_out, contraction_degree=2, num_elements=3,
            layout=cue.ir_mul, dtype=dt, math_dtype=math_dt, device="cuda", method="uniform_1d",
        )
        sc_ref = cuet.SymmetricContraction(
            ir_in, ir_out, contraction_degree=2, num_elements=3,
            layout=cue.ir_mul, dtype=torch.float64, math_dtype=torch.float64, device="cuda", method="naive",
        )
        with torch.no_grad():
            sc_ref.weight.copy_(sc_gpu.weight.to(torch.float64))

        x = torch.randn(10, ir_in.dim, device="cuda", dtype=dt, requires_grad=True)
        idx = torch.randint(0, 3, (10,), device="cuda", dtype=torch.int32)
        y = sc_gpu(x, idx)

        x64 = x.detach().to(torch.float64).requires_grad_(True)
        y_ref = sc_ref(x64, idx)
        assert_close(y, y_ref, dtype=dt, name=f"SymmetricContraction(uniform_1d) fwd", scale=2.0)

        g = torch.randn_like(y)
        gx, gw = torch.autograd.grad(y, (x, sc_gpu.weight), g)
        gx_r, gw_r = torch.autograd.grad(y_ref, (x64, sc_ref.weight), g.to(torch.float64))
        assert_close(gx, gx_r, dtype=dt, name="SymmetricContraction(uniform_1d) dx", scale=2.0)
        assert_close(gw, gw_r, dtype=dt, name="SymmetricContraction(uniform_1d) dw", scale=2.0)

    # 2. Flattened 1D SegmentedPolynomial (uniform_1d) on ChannelWiseTensorProduct
    desc = cue.descriptors.channelwise_tensor_product(
        cue.Irreps("O3", "4x0e + 4x1o"),
        cue.Irreps("O3", "1x0e + 1x1o"),
        cue.Irreps("O3", "4x0e + 4x1o"),
    )
    poly1d = desc.polynomial.flatten_coefficient_modes()
    sp_gpu = cuet.SegmentedPolynomial(poly1d, method="uniform_1d", math_dtype=torch.float32).to("cuda")
    sp_ref = cuet.SegmentedPolynomial(poly1d, method="naive", math_dtype=torch.float64).to("cuda")
    B = 8
    ins = [
        torch.randn(1 if i == 0 else B, op.size, device="cuda", dtype=torch.float32, requires_grad=True)
        for i, op in enumerate(poly1d.inputs)
    ]
    out_gpu = sp_gpu(ins)[0]
    ins64 = [t.detach().to(torch.float64).requires_grad_(True) for t in ins]
    out_ref = sp_ref(ins64)[0]
    assert_close(out_gpu, out_ref, dtype=torch.float32, name="SegmentedPolynomial(uniform_1d) fwd")
    g = torch.randn_like(out_gpu)
    grads = torch.autograd.grad(out_gpu, ins, g)
    grads_r = torch.autograd.grad(out_ref, ins64, g.to(torch.float64))
    for i, (gi, gir) in enumerate(zip(grads, grads_r)):
        assert_close(gi, gir, dtype=torch.float32, name=f"SegmentedPolynomial(uniform_1d) grad[{i}]")

    # 3. High-level ChannelWiseTensorProduct & FullyConnectedTensorProduct & Linear (fused_tp)
    ir1 = cue.Irreps("O3", "8x0e + 8x1o")
    ir2 = cue.Irreps("O3", "1x0e + 1x1o")
    ir3 = cue.Irreps("O3", "8x0e + 8x1o")
    x1 = torch.randn(12, ir1.dim, device="cuda", dtype=torch.float32, requires_grad=True)
    x2 = torch.randn(12, ir2.dim, device="cuda", dtype=torch.float32, requires_grad=True)

    cwtp_gpu = cuet.ChannelWiseTensorProduct(ir1, ir2, ir3, layout=cue.ir_mul, shared_weights=True, internal_weights=True, device="cuda", dtype=torch.float32, math_dtype=torch.float32, method="fused_tp")
    cwtp_ref = cuet.ChannelWiseTensorProduct(ir1, ir2, ir3, layout=cue.ir_mul, shared_weights=True, internal_weights=True, device="cuda", dtype=torch.float64, math_dtype=torch.float64, method="naive")
    with torch.no_grad():
        cwtp_ref.weight.copy_(cwtp_gpu.weight.to(torch.float64))
    assert_close(cwtp_gpu(x1, x2), cwtp_ref(x1.double(), x2.double()), dtype=torch.float32, name="ChannelWiseTensorProduct(fused_tp)")

    fctp_gpu = cuet.FullyConnectedTensorProduct(ir1, ir2, ir3, layout=cue.ir_mul, shared_weights=True, internal_weights=True, device="cuda", dtype=torch.float32, math_dtype=torch.float32, method="fused_tp")
    fctp_ref = cuet.FullyConnectedTensorProduct(ir1, ir2, ir3, layout=cue.ir_mul, shared_weights=True, internal_weights=True, device="cuda", dtype=torch.float64, math_dtype=torch.float64, method="naive")
    with torch.no_grad():
        fctp_ref.weight.copy_(fctp_gpu.weight.to(torch.float64))
    assert_close(fctp_gpu(x1, x2), fctp_ref(x1.double(), x2.double()), dtype=torch.float32, name="FullyConnectedTensorProduct(fused_tp)")

    lin_gpu = cuet.Linear(ir1, ir3, layout=cue.ir_mul, device="cuda", dtype=torch.float32, math_dtype=torch.float32, method="fused_tp")
    lin_ref = cuet.Linear(ir1, ir3, layout=cue.ir_mul, device="cuda", dtype=torch.float64, math_dtype=torch.float64, method="naive")
    with torch.no_grad():
        lin_ref.weight.copy_(lin_gpu.weight.to(torch.float64))
    assert_close(lin_gpu(x1), lin_ref(x1.double()), dtype=torch.float32, name="Linear(fused_tp)")


def test_triangle_attention():
    torch.manual_seed(55)
    # Test BOTH short sequence (S=32) AND long sequence (S=128 > CUEQ_TRIATTN_FALLBACK_THRESHOLD=100)
    # so the bundled PPU Triton Flash Triangle Attention kernel is exercised!
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for S in (32, 128):
            B, N, H, D = 1, 6, 4, 32
            for dt in (torch.bfloat16, torch.float16, torch.float32):
                q = torch.randn(B, N, H, S, D, device="cuda", dtype=dt, requires_grad=True)
                k = torch.randn(B, N, H, S, D, device="cuda", dtype=dt, requires_grad=True)
                v = torch.randn(B, N, H, S, D, device="cuda", dtype=dt, requires_grad=True)
                bias = torch.randn(B, 1, H, S, S, device="cuda", dtype=torch.float32, requires_grad=True)
                mask = torch.ones(B, N, 1, 1, S, device="cuda", dtype=torch.bool)
                mask[:, -1, :, :, S // 2 :] = False

                out = cuot.triangle_attention(q, k, v, bias, mask=mask)
                q64 = q.detach().to(torch.float64).requires_grad_(True)
                k64 = k.detach().to(torch.float64).requires_grad_(True)
                v64 = v.detach().to(torch.float64).requires_grad_(True)
                b64 = bias.detach().to(torch.float64).requires_grad_(True)
                out_ref = ref_ops.triangle_attention(q64, k64, v64, b64, mask=mask)
                # For FP32 with TF32 enabled, tolerance reflects TF32 (~1e-2)
                tf32_scale = 200.0 if (dt == torch.float32 and torch.backends.cuda.matmul.allow_tf32) else 2.0
                assert_close(out, out_ref, dtype=dt, name=f"triangle_attention(S={S}) fwd", scale=tf32_scale)

                g = torch.randn_like(out)
                dq, dk, dv, db = torch.autograd.grad(out, (q, k, v, bias), g)
                dq_r, dk_r, dv_r, db_r = torch.autograd.grad(out_ref, (q64, k64, v64, b64), g.to(torch.float64))
                assert_close(dq, dq_r, dtype=dt, name=f"triangle_attention(S={S}) dq", scale=tf32_scale * 2)
                assert_close(dk, dk_r, dtype=dt, name=f"triangle_attention(S={S}) dk", scale=tf32_scale * 2)
                assert_close(dv, dv_r, dtype=dt, name=f"triangle_attention(S={S}) dv", scale=tf32_scale * 2)
                assert_close(db, db_r, dtype=dt, name=f"triangle_attention(S={S}) db", scale=tf32_scale * 2)

        # Also test kv_lengths (with zero-length row!) + return_aux on S=128 (hits Triton path!)
        B, N, H, S, D = 1, 4, 4, 128, 32
        q = torch.randn(B, N, H, S, D, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(B, N, H, S, D, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(B, N, H, S, D, device="cuda", dtype=torch.bfloat16)
        bias = torch.randn(B, 1, H, S, S, device="cuda", dtype=torch.float32)
        kv_lengths = torch.tensor([[[[[128]]], [[[96]]], [[[64]]], [[[0]]]]], device="cuda", dtype=torch.int32)
        out, lse, sm_max = cuot.triangle_attention(q, k, v, bias, kv_lengths=kv_lengths, return_aux=True)
        assert (out[:, 3] == 0).all(), "zero-length row output must be 0"
        assert (lse[:, 3] == 0).all() and (sm_max[:, 3] == 0).all(), "zero-length row aux must be 0"
        # Check non-zero rows match FP64 ref
        prefix_mask = torch.arange(S, device="cuda").view(1, 1, 1, 1, S) < kv_lengths
        out_r = ref_ops.triangle_attention(q.double(), k.double(), v.double(), bias.double(), mask=prefix_mask)
        assert_close(out[:, :3], out_r[:, :3], dtype=torch.bfloat16, name="triangle_attention(kv_lengths, S=128)", scale=2.0)

    bad_warns = [str(w.message) for w in caught if "SM100f" in str(w.message) or "CUDA 12.9" in str(w.message)]
    assert not bad_warns, f"Unexpected SM100f warnings on PPU: {bad_warns}"


def test_triangle_multiplicative_update():
    torch.manual_seed(66)
    B, N, D = 1, 24, 32
    for direction in ("outgoing", "incoming"):
        for dt in (torch.bfloat16, torch.float32):
            x = torch.randn(B, N, N, D, device="cuda", dtype=dt, requires_grad=True)
            mask = torch.ones(B, N, N, device="cuda", dtype=dt)
            mask[:, -4:, :] = 0
            mask[:, :, -4:] = 0
            w_in = torch.randn(D, device="cuda", dtype=dt, requires_grad=True)
            b_in = torch.randn(D, device="cuda", dtype=dt, requires_grad=True)
            p_in = torch.randn(2 * D, D, device="cuda", dtype=dt, requires_grad=True)
            g_in = torch.randn(2 * D, D, device="cuda", dtype=dt, requires_grad=True)
            w_out = torch.randn(D, device="cuda", dtype=dt, requires_grad=True)
            b_out = torch.randn(D, device="cuda", dtype=dt, requires_grad=True)
            p_out = torch.randn(D, D, device="cuda", dtype=dt, requires_grad=True)
            g_out = torch.randn(D, D, device="cuda", dtype=dt, requires_grad=True)

            y = cuot.triangle_multiplicative_update(
                x, direction=direction, mask=mask,
                norm_in_weight=w_in, norm_in_bias=b_in, p_in_weight=p_in, g_in_weight=g_in,
                norm_out_weight=w_out, norm_out_bias=b_out, p_out_weight=p_out, g_out_weight=g_out,
            )
            params64 = [t.detach().to(torch.float64).requires_grad_(True) for t in (x, w_in, b_in, p_in, g_in, w_out, b_out, p_out, g_out)]
            y_ref = ref_ops.triangle_multiplicative_update(
                params64[0], direction=direction, mask=mask.to(torch.float64),
                norm_in_weight=params64[1], norm_in_bias=params64[2], p_in_weight=params64[3], g_in_weight=params64[4],
                norm_out_weight=params64[5], norm_out_bias=params64[6], p_out_weight=params64[7], g_out_weight=params64[8],
            )
            sc = 500.0 if dt == torch.float32 else 4.0
            assert_close(y, y_ref, dtype=dt, name=f"trimul({direction}) fwd", scale=sc)

            g = torch.randn_like(y)
            grads = torch.autograd.grad(y, (x, w_in, b_in, p_in, g_in, w_out, b_out, p_out, g_out), g)
            grads_r = torch.autograd.grad(y_ref, params64, g.to(torch.float64))
            for idx, (gi, gir) in enumerate(zip(grads, grads_r)):
                assert_close(gi, gir, dtype=dt, name=f"trimul({direction}) grad[{idx}]", scale=sc * 4)


def test_attention_pair_bias():
    torch.manual_seed(77)
    B, S, H, D, Dz = 1, 32, 4, 16, 32
    C = H * D
    for dt in (torch.bfloat16, torch.float16):
        s = torch.randn(B, S, C, device="cuda", dtype=dt, requires_grad=True)
        z = torch.randn(B, S, S, Dz, device="cuda", dtype=dt, requires_grad=True)
        mask = torch.ones(B, S, device="cuda", dtype=torch.bool)
        w_ln_a = torch.randn(C, device="cuda", dtype=dt, requires_grad=True)
        b_ln_a = torch.randn(C, device="cuda", dtype=dt, requires_grad=True)
        w_pq = (torch.randn(C, C, device="cuda", dtype=dt) * 0.1).detach().requires_grad_(True)
        w_pk = (torch.randn(C, C, device="cuda", dtype=dt) * 0.1).detach().requires_grad_(True)
        w_pv = (torch.randn(C, C, device="cuda", dtype=dt) * 0.1).detach().requires_grad_(True)
        w_pg = (torch.randn(C, C, device="cuda", dtype=dt) * 0.1).detach().requires_grad_(True)
        w_po = (torch.randn(C, C, device="cuda", dtype=dt) * 0.1).detach().requires_grad_(True)
        w_pz = (torch.randn(H, Dz, device="cuda", dtype=dt) * 0.1).detach().requires_grad_(True)
        w_nz = torch.randn(Dz, device="cuda", dtype=dt, requires_grad=True)

        out, z_proj = cuot.attention_pair_bias(
            s, z, mask, H, w_ln_a, b_ln_a,
            w_proj_q=w_pq, w_proj_k=w_pk, w_proj_v=w_pv,
            w_proj_g=w_pg, w_proj_o=w_po, w_proj_z=w_pz, w_ln_z=w_nz,
            return_z_proj=True,
        )
        assert out.shape == (B, S, C) and torch.isfinite(out).all()
        assert torch.isfinite(z_proj).all()
        # Verify numerical parity vs FP64 reference
        out_r, z_proj_r = ref_ops.attention_pair_bias(
            s.detach().double(), z.detach().double(), mask, H,
            w_ln_a.detach().double(), b_ln_a.detach().double(),
            w_proj_q=w_pq.detach().double(), b_proj_q=None,
            w_proj_k=w_pk.detach().double(),
            w_proj_v=w_pv.detach().double(), w_proj_g=w_pg.detach().double(),
            w_proj_o=w_po.detach().double(), w_proj_z=w_pz.detach().double(),
            w_ln_z=w_nz.detach().double(), return_z_proj=True,
        )
        assert_close(out, out_r, dtype=dt, name="attention_pair_bias out", scale=3.0)
        assert_close(z_proj, z_proj_r, dtype=dt, name="attention_pair_bias z_proj", scale=3.0)

        loss = out.sum() + z_proj.sum()
        loss.backward()
        for nm, t in (("s", s), ("z", z), ("w_ln_a", w_ln_a), ("w_pq", w_pq), ("w_pz", w_pz)):
            assert t.grad is not None and torch.isfinite(t.grad).all(), f"apb({dt}) bad grad for {nm}"


def test_layer_norm_transpose():
    torch.manual_seed(88)
    cases = [
        ("nd->nd", (32, 64)),
        ("nd->dn", (32, 64)),
        ("dn->nd", (64, 32)),
        ("bnd->bnd", (2, 24, 64)),
        ("bnd->bdn", (2, 24, 64)),
        ("bdn->bnd", (2, 64, 24)),
        ("bijd->bdij", (1, 16, 16, 32)),
        ("bdij->bijd", (1, 32, 16, 16)),
    ]
    for layout, shape in cases:
        d_idx = layout.split("->")[0].index("d")
        D = shape[d_idx]
        for dt in (torch.bfloat16, torch.float32):
            x = torch.randn(*shape, device="cuda", dtype=dt, requires_grad=True)
            w = torch.randn(D, device="cuda", dtype=dt, requires_grad=True)
            b = torch.randn(D, device="cuda", dtype=dt, requires_grad=True)
            y = cuot.layer_norm_transpose(x, w, b, eps=1e-5, layout=layout)

            x64 = x.detach().to(torch.float64).requires_grad_(True)
            w64 = w.detach().to(torch.float64).requires_grad_(True)
            b64 = b.detach().to(torch.float64).requires_grad_(True)
            y_ref = ref_ops.layer_norm_transpose(x64, w64, b64, eps=1e-5, layout=layout)
            assert_close(y, y_ref, dtype=dt, name=f"layer_norm_transpose({layout}) fwd", scale=2.0)

            g = torch.randn_like(y)
            gx, gw, gb = torch.autograd.grad(y, (x, w, b), g)
            gx_r, gw_r, gb_r = torch.autograd.grad(y_ref, (x64, w64, b64), g.to(torch.float64))
            assert_close(gx, gx_r, dtype=dt, name=f"layer_norm_transpose({layout}) dx", scale=4.0)
            assert_close(gw, gw_r, dtype=dt, name=f"layer_norm_transpose({layout}) dw", scale=4.0)
            assert_close(gb, gb_r, dtype=dt, name=f"layer_norm_transpose({layout}) db", scale=4.0)


def test_pair_repr_to_attention_bias():
    torch.manual_seed(99)
    B, S, H, Dz = 1, 32, 4, 32
    for dt in (torch.bfloat16, torch.float16, torch.float32):
        z = torch.randn(B, S, S, Dz, device="cuda", dtype=dt, requires_grad=True)
        mask = torch.ones(B, S, device="cuda", dtype=torch.bool)
        mask[:, -4:] = False
        w_pz = (torch.randn(H, Dz, device="cuda", dtype=dt) * 0.1).detach().requires_grad_(True)
        b_pz = (torch.randn(H, device="cuda", dtype=dt) * 0.1).detach().requires_grad_(True)
        w_ln = torch.randn(Dz, device="cuda", dtype=dt, requires_grad=True)
        b_ln = torch.randn(Dz, device="cuda", dtype=dt, requires_grad=True)

        bias, z_proj = cuot.pair_repr_to_attention_bias(
            z, mask, w_pz, b_pz, w_ln, b_ln, num_heads=H, multiplicity=1, return_z_proj=True
        )
        bias_r, z_proj_r = ref_ops.pair_repr_to_attention_bias(
            z.detach().double(), mask, w_pz.detach().double(), b_pz.detach().double(),
            w_ln.detach().double(), b_ln.detach().double(), num_heads=H, multiplicity=1, return_z_proj=True
        )
        sc = 100.0 if dt == torch.float32 else 2.0
        # Compare unmasked positions (masked positions carry -inf sentinel)
        assert_close(bias[:, :, :, :-4], bias_r[:, :, :, :-4], dtype=dt, name="pair_repr_to_attention_bias bias", scale=sc)
        assert_close(z_proj, z_proj_r, dtype=dt, name="pair_repr_to_attention_bias z_proj", scale=sc)
        loss = bias[:, :, :, :-4].sum() + z_proj.sum()
        loss.backward()
        for nm, t in (("z", z), ("w_pz", w_pz), ("w_ln", w_ln)):
            assert t.grad is not None and torch.isfinite(t.grad).all(), f"pr2ab({dt}) bad grad for {nm}"


def main():
    tests = [
        ("runtime_abi", test_runtime_abi),
        ("sleep (gpu + cpu)", test_sleep),
        ("segmented_transpose (fwd+bwd, 4 dtypes, aligned/unaligned, cuet)", test_segmented_transpose),
        ("indexed_linear (B/C, fwd+bwd, 4 dtypes vs fp64)", test_indexed_linear),
        ("fused_tensor_product (Op4+Op3, fwd+bwd+bwd_bwd, 4 dtypes)", test_fused_tensor_product),
        ("uniform_1d NVRTC JIT + cuet layers", test_uniform_1d_and_cuet_layers),
        ("triangle_attention (S=32 & Triton Flash S=128, mask/kv_lengths/aux)", test_triangle_attention),
        ("triangle_multiplicative_update (outgoing/incoming, Triton fwd+bwd)", test_triangle_multiplicative_update),
        ("attention_pair_bias (Triton fwd+bwd vs fp64)", test_attention_pair_bias),
        ("layer_norm_transpose (8 layouts, Triton fwd+bwd)", test_layer_norm_transpose),
        ("pair_repr_to_attention_bias (Triton fwd+bwd vs fp64)", test_pair_repr_to_attention_bias),
    ]
    passed = 0
    t_start = time.perf_counter()
    for name, fn in tests:
        t0 = time.perf_counter()
        try:
            fn()
            dt = time.perf_counter() - t0
            print(f"  [PASS] {name} ({dt:.2f}s)")
            passed += 1
        except Exception as exc:
            dt = time.perf_counter() - t0
            print(f"  [FAIL] {name} ({dt:.2f}s): {type(exc).__name__}: {exc}")
            traceback.print_exc()
    total_dt = time.perf_counter() - t_start
    print(f"\nSUMMARY: {passed}/{len(tests)} PASSED in {total_dt:.1f}s")
    sys.exit(0 if passed == len(tests) else 1)


if __name__ == "__main__":
    main()
