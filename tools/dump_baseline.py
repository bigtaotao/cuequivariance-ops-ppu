#!/usr/bin/env python3
"""dump_baseline.py — 在 NVIDIA 机器上生成移植回归基线（.npz）

用途：移植到真武 810E 前，先固定一批 (输入, 输出) 作为 golden；PPU 上逐步比对。

设计原则：
  * 只用公开 API（cuequivariance_torch 高层 + cuequivariance_ops_torch 低层），不碰内部实现；
  * 全部 float64 / 固定 seed，保证可复现；
  * 每个用例单独存一个 .npz，附带 meta.json（shape/dtype/参数），便于逐条 diff。

用法:
    python tools/dump_baseline.py --out baseline/ [--device cuda] [--dtype float64]
    python tools/dump_baseline.py --out baseline/ --only tp,transpose
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import traceback

import numpy as np
import torch

RESULTS: list[dict] = []


def save(out: pathlib.Path, name: str, **tensors):
    out.mkdir(parents=True, exist_ok=True)
    payload = {k: v.detach().cpu().numpy() for k, v in tensors.items()}
    np.savez_compressed(out / f"{name}.npz", **payload)
    RESULTS.append({"case": name, "arrays": {k: list(v.shape) for k, v in payload.items()}})
    print(f"  [ok] {name}: " + ", ".join(f"{k}{tuple(v.shape)}" for k, v in payload.items()))


def case_tensor_product(out: pathlib.Path, device, dtype):
    """MACE/NeQuIP 里最典型的一层：FullyConnectedTensorProduct，含反向。"""
    import cuequivariance as cue
    from cuequivariance_torch import operations as ops

    torch.manual_seed(0)
    irreps_in1 = cue.Irreps("O3", "8x0e + 4x1o + 2x2e")
    irreps_in2 = cue.Irreps("O3", "6x0e + 3x1o")
    irreps_out = cue.Irreps("O3", "4x0e + 2x1o + 1x2e")

    m = ops.FullyConnectedTensorProduct(
        irreps_in1, irreps_in2, irreps_out, device=device, dtype=dtype
    )
    x1 = torch.randn(16, irreps_in1.dim, device=device, dtype=dtype)
    x2 = torch.randn(16, irreps_in2.dim, device=device, dtype=dtype)
    x1.requires_grad_(True)
    x2.requires_grad_(True)

    y = m(x1, x2)
    (g1, g2) = torch.autograd.grad(y.square().sum(), (x1, x2))
    save(out, "tp_fctp", x1=x1, x2=x2, y=y, grad_x1=g1, grad_x2=g2,
         weight=m.weight)

    # 4 操作数（FusedTensorProductOp4 路径）
    m4 = ops.ChannelWiseTensorProduct(
        irreps_in1, irreps_in2, irreps_out, device=device, dtype=dtype
    )
    y4 = m4(x1, x2)
    save(out, "tp_channel_wise", x1=x1, x2=x2, y=y4, weight=m4.weight)


def case_segmented_transpose(out: pathlib.Path, device, dtype):
    from cuequivariance_ops_torch import segmented_transpose

    torch.manual_seed(1)
    # (num_segments, num_rows, num_cols) 典型用法：把 segment 维转置
    x = torch.randn(8, 5, 7, device=device, dtype=dtype)
    seg = torch.tensor([3, 5, 7, 7, 9, 11, 13, 17], device=device, dtype=torch.int32)
    y = segmented_transpose(x, seg, 1)          # dim=1
    save(out, "segmented_transpose", x=x, segments=seg, y=y)


def case_indexed_linear(out: pathlib.Path, device, dtype):
    from cuequivariance_ops_torch import indexed_linear

    torch.manual_seed(2)
    num_graphs, num_edges, in_dim, out_dim = 4, 12, 16, 8
    x = torch.randn(num_graphs, num_edges, in_dim, device=device, dtype=dtype)
    w = torch.randn(in_dim, out_dim, device=device, dtype=dtype)
    idx = torch.randint(0, in_dim, (num_graphs, num_edges), device=device,
                        dtype=torch.int32)
    y = indexed_linear(x, w, idx)
    save(out, "indexed_linear", x=x, w=w, index=idx, y=y)


def case_layer_norm_transpose(out: pathlib.Path, device, dtype):
    from cuequivariance_ops_torch import layer_norm_transpose

    torch.manual_seed(3)
    x = torch.randn(4, 32, 24, device=device, dtype=dtype)
    gamma = torch.randn(24, device=device, dtype=dtype)
    beta = torch.randn(24, device=device, dtype=dtype)
    y = layer_norm_transpose(x, gamma, beta)
    save(out, "layer_norm_transpose", x=x, gamma=gamma, beta=beta, y=y)


def case_triangle_attention(out: pathlib.Path, device, dtype):
    from cuequivariance_ops_torch import triangle_attention

    torch.manual_seed(4)
    B, S, H, D = 1, 32, 4, 16
    q = torch.randn(B, S, H, D, device=device, dtype=dtype)
    k = torch.randn(B, S, H, D, device=device, dtype=dtype)
    v = torch.randn(B, S, H, D, device=device, dtype=dtype)
    bias = torch.randn(B, H, S, S, device=device, dtype=dtype)
    mask = torch.zeros(B, S, S, device=device, dtype=torch.bool)
    y = triangle_attention(q, k, v, bias, mask)
    save(out, "triangle_attention", q=q, k=k, v=v, bias=bias,
         mask=mask.to(torch.uint8), y=y)


def case_trimul(out: pathlib.Path, device, dtype):
    from cuequivariance_ops_torch.triangle_multiplicative_update import (
        triangle_multiplicative_update,
    )

    torch.manual_seed(5)
    x = torch.randn(1, 24, 24, 32, device=device, dtype=dtype)
    y = triangle_multiplicative_update(x, direction="outgoing")
    save(out, "trimul_outgoing", x=x, y=y)


CASES = {
    "tp": case_tensor_product,
    "transpose": case_segmented_transpose,
    "indexed_linear": case_indexed_linear,
    "layer_norm": case_layer_norm_transpose,
    "attn": case_triangle_attention,
    "trimul": case_trimul,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="baseline")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="float64", choices=["float64", "float32"])
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    wanted = [s for s in args.only.split(",") if s] or list(CASES)

    print(f"device={device} dtype={dtype} cases={wanted}")
    failures = []
    for name in wanted:
        try:
            CASES[name](out, device, dtype)
        except Exception:
            failures.append(name)
            print(f"  [FAIL] {name}\n{traceback.format_exc()}", file=sys.stderr)

    (out / "meta.json").write_text(json.dumps({
        "device": str(device), "dtype": args.dtype,
        "torch": torch.__version__,
        "cases": RESULTS, "failures": failures,
    }, indent=2))
    print(f"\nwrote {out}/meta.json   ok={len(RESULTS)} fail={len(failures)}")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
