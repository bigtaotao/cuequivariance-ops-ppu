# 移植手册：按模型结构选路线（含"零 kernel"应急开关）

> 关键发现：`cuequivariance_torch` 的高层算子大多带 **`method="naive"`（纯 PyTorch）** 分支。
> 这意味着在真武上**不等任何 kernel 编译完成**，就能先把 MACE / NeQuIP / AlphaFold3 类模型跑通（慢，但正确）。
> 本手册给出「先跑通、再加速」的具体路径。

---

## 1. 高层算子 → 原生依赖 → 应急开关

来源：`src/upstream-0.14.0/cuequivariance_torch/cuequivariance_torch/operations/*.py`

| 模型里的层 | 类 | 默认 method | 原生依赖 | 纯 PyTorch 开关 |
|---|---|---|---|---|
| 全连接张量积（MACE/NeQuIP 主体） | `FullyConnectedTensorProduct` | `fused_tp` | `fused_tensor_product_*`（P0） | `method="naive"` |
| 逐通道张量积 | `ChannelWiseTensorProduct` | `uniform_1d`（形状不一致时自动 `naive`） | `uniform_1d` JIT（P0） | `method="naive"` |
| 线性层 | `Linear` | **`naive`**（本来就是 PyTorch） | `indexed_linear`（仅 `fused_tp` 时） | 默认即安全 |
| 球谐函数 | `SphericalHarmonics` | `uniform_1d` | `uniform_1d` JIT | `method="naive"` |
| 旋转（Wigner D） | `Rotation` / `Inversion` | `uniform_1d` | `uniform_1d` JIT | `method="naive"` |
| 对称收缩（MACE 的 A 部分） | `SymmetricContraction` | `uniform_1d` | `uniform_1d` JIT | `method="naive"` |
| 三角注意力 | `triangle_attention` | cuDNN FMHA / SM100f | `cudnn_fmha::*`（441 个，P2） | 内置 `_triangle_attention_torch`（`seq_len ≤ CUEQ_TRIATTN_FALLBACK_THRESHOLD` 时自动走） |
| 三角乘法更新 | `triangle_multiplicative_update` | 专用 kernel / CuTe DSL | P2 | `precision=` 或自写 torch 版 |

**结论**：把构造参数统一改成 `method="naive"`（或用 `use_fallback=True`，已标 deprecated），
整条前向/反向都能在 **任何 torch device** 上跑 —— 这就是真武上的"第 0 天"方案。

```python
from cuequivariance_torch import operations as ops

tp = ops.FullyConnectedTensorProduct(irreps_in1, irreps_in2, irreps_out,
                                     method="naive",  # ← 不依赖任何 CUDA kernel
                                     device="cuda", dtype=torch.float32)
```

⚠️ `triangle_attention` 的 torch 后备有阈值（默认 100，环境变量 `CUEQ_TRIATTN_FALLBACK_THRESHOLD`），
超过就强制走 SM100f kernel → 在真武上会失败。显式设 `CUEQ_TRIATTN_FALLBACK_THRESHOLD=100000` 可强制走 torch 路径。

---

## 2. 三条落地路线（按时间排序）

### 路线 0：Day-0 正确性（0.5 天）

```bash
export CUEQ_TRIATTN_FALLBACK_THRESHOLD=100000
# 代码里所有 cuequivariance_torch 层加 method="naive"
python train.py --max-steps 10
```

验收：loss 与 NVIDIA 基线同量级；不追求速度。  
产出：确认 PPU 的 PyTorch（`pytorch-for-sail`）+ acBLAS 能正确执行基本 matmul/einsum。

### 路线 1：换回原生 kernel（1–2 周）

按 `docs/MIGRATION-ZW810E.md` 的步骤 1–3，把 P0 kernel 编出来：

```
method="fused_tp"          → 需要 fused_tensor_product（先 fallback 版）
method="uniform_1d"        → 需要 uniform_1d JIT（hgrtc 或 AOT）
```

> 注意：`method="uniform_1d"` 要求"所有 segment 形状一致"，否则自动退 `naive` —— 这是原库的既有行为，不是移植 bug。

### 路线 2：attention/trimul（2–4 周）

- `triangle_attention`：换 FlashAttention-for-sail + 自己写 triangle mask epilogue（原库的 `zero_invalid_triangle_attention_rows_sm100` 只是把无效行清零，逻辑简单）。
- `triangle_multiplicative_update`：先用 `src/torch_fallback` 版本，再按 profile 用 Triton-for-sail 重写外层。

---

## 3. 各层"最少要移植什么"

| 模型 | 必移算子 | 可暂时 naive |
|---|---|---|
| MACE / NeQuIP | `fused_tensor_product`（fwd+bwd）、`uniform_1d`（symmetric contraction / SH） | `Linear` |
| AlphaFold3 pairformer | `triangle_attention`、`triangle_multiplicative_update`、`attention_pair_bias` | layer norm 可换 torch |
| 通用等变网络 | `segmented_transpose`（layout 转换，几乎必用） | 其余 |

`segmented_transpose` 特别值得早做：它出现在 **每个** `TransposeIrrepsLayout` 里
（`operations/*.py` 里到处 `cuet.TransposeIrrepsLayout`），是纯访存 kernel，移植成本最低、收益最直接。

---

## 4. 常见坑（按出现频率排序）

1. **`use_fallback` 已 deprecated**：仍可用，但会走 `method` 映射；新代码直接写 `method=`。
2. **`TransposeIrrepsLayout(use_fallback=...)`**：这个 primitive 也有 fallback 开关，形状不匹配时用它。
3. **`Linear` 默认就是 naive**：所以"Linear 很快"這件事在真武上不成立，热点通常在这里 → 后续用 acBLAS 手写 batched GEMM。
4. **`torch.compile`**：wheel 里 `CUEQ_TORCH_COMPILE` 默认 0；PPU 上先关掉，等 kernel 稳定再开。
5. **fp32 tensor core**：见 MIGRATION 第 6 节，会影响 `Linear`/`indexed_linear` 的数值对齐。

---

## 5. 证据

- `operations/tp_fully_connected.py:48-51,137-148`（`fused_tp` / `naive`）
- `operations/symmetric_contraction.py:51-55,180-201`（`uniform_1d` / `naive`，形状一致性检查）
- `operations/spherical_harmonics.py:45-66`、`operations/rotation.py:41-115`
- `operations/linear.py:48-51,120-131`（默认 `naive`）
- `decomp/wheel-torch/cuequivariance_ops_torch/triangle_attention.py:29-31,158-163,224`（阈值与 `_triangle_attention_torch`）
- `decomp/wheel-torch/cuequivariance_ops_torch/fused_tensor_product.py:28-59`（mode 整数 → 名字）
