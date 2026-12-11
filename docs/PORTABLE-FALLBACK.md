# 纯 PyTorch 后备实现（ZW810E / PPU 逃生通道）

**一句话**：`src/torch_fallback/zw810e_ops.py` 用纯 `torch`（einsum / matmul / layer_norm，
无 CUDA、无 Triton、不 import cuequivariance）重新实现了 `cuequivariance_ops_torch` 0.14.0
里**全部 8 类核心算子的语义**，在任意 torch 支持的 device/dtype 上都能跑，并用
`tests/test_torch_fallback.py` 对着「官方文档语义 + 上游 numpy 参考数学 + 逐路径暴力循环」
三个独立 oracle 做了逐用例验证（308 项全过，见 `tests/test_torch_fallback.log`）。
它的用途是：当 ZW810E 上的 PyTorch-for-sail 还跑不了 ``libcue_ops.so`` / ``_ext`` 里的
kernel 时，把 Python 层原样接管过去，先让模型**算得对**，再等原生 kernel 移植。

> 本文英文正文 + 中文摘要混排；所有 file:line 均指
> `cuequivariance_ops_torch_cu13-0.14.0-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64/cuequivariance_ops_torch/`
> 里的 Python 源码（下称 *wheel*）。

---

## 1. 覆盖范围 / Coverage

| # | wheel 中的 API（文件:行） | 本后备实现 | 语义来源 | 验证方式 |
|---|---|---|---|---|
| 1 | `fused_tensor_product.fused_tensor_product` (`fused_tensor_product.py:878`)、`FusedTensorProductOp4` (`:918`)、`FusedTensorProductOp3` (`:1135`) | `fused_tensor_product`, `FusedTensorProductOp3/Op4`, `tensor_product_path_table` | `path_offsets_and_dims` 路径表 + `ConnectionModeT` 角色表（见 §1 表） | 13 个 mode 字符串 / 11 个 `ConnectionModeT` 全测；3 个 oracle（torch 逐路径 einsum、numpy 逐路径、上游 `primitive_compute_last_operand`）全部 1e-10（fp64） |
| 2 | `segmented_transpose.segmented_transpose` (`segmented_transpose.py:67`) | `segmented_transpose` | 上游 FX 参考 `_transpose_segments_fx`（`cuequivariance_torch/primitives/transpose.py:134`） | 双向 + roundtrip + 反向 |
| 3 | `indexed_linear.indexed_linear_B` (`:25`, kUVV)、`indexed_linear_C` (`:99`, kUUV)、`indexed_linear` (`:206`) | `indexed_linear_B/C`, `indexed_linear`, `indexed_linear_shared/indexed/batched` | `run_indexed_linear_B/C` 头注释（`indexed_linear.hh:47-54`）+ `GemvModeT`/`WeightSharedModeT`（`common/common.hpp:83-84`） | 逐段暴力循环对照；6 种 subscript 重写；fwd+bwd |
| 4 | `fused_layer_norm_torch.layer_norm_transpose` (`:406`) | `layer_norm_transpose` (= `fused_layer_norm`) | 官方 docstring 的 13 种 layout | 13 种 layout × affine ± × 手写 mean/var 参考 |
| 5 | `gated_gemm_torch.fused_sigmoid_gated_dual_gemm` (`:1075`)、`_dual_x` (`:1128`) | `fused_sigmoid_gated_dual_gemm`, `sigmoid_gated_dual_gemm_forward/backward` | 官方 docstring + wheel 内 `K1 != K2` 分解（`gated_gemm_torch.py:1226-1244`） | 暴力公式 fwd；解析 bwd（含 `grad_mask`）对 autograd；fp16/bf16 |
| 6 | `triangle_multiplicative_update.triangle_multiplicative_update` (`:3832`) | `triangle_multiplicative_update` | wheel 内部参考 `_tri_mul_torch` (`:429`) + `_contraction_operands` (`:354`) | outgoing/incoming × mask ± × bias ± ；手写 LayerNorm 的独立参考；gradcheck |
| 7 | `attention_pair_bias.attention_pair_bias` (`:806`) | `attention_pair_bias`, `pair_repr_to_attention_bias` | wheel 内 eager 参考 `attention_pair_bias_torch._attention_pair_bias_torch` (`attention_pair_bias_torch.py:211`) | 独立参考（手写 LN/softmax/einsum）；multiplicity=2；cached z_proj；全参数梯度 |
| 8 | `triangle_attention.triangle_attention` (`:1453`) | `triangle_attention`, `trimul_triangle_attention` | 官方公式（`triangle.py:63-72` 的 docstring 数学式）+ wheel 内参考 `_triangle_attention_torch` (`triangle_attention.py:224`) | 独立 einsum 参考；mask/scale；`return_aux` 的 lse/max；梯度 |

`ConnectionModeT` 覆盖（11 个枚举值 / 13 个 mode 字符串，全部通过）：

| mode 字符串 | `ConnectionModeT` | int | 操作数角色 (in0, in1, in2, out) |
|---|---|---|---|
| `u_u_u` | UUU | 0 | u, u, –, u |
| `u_v_uv` | UVUV | 1 | u, v, –, uv |
| `u_uv_v` | UUVV | 2 | u, uv, –, v |
| `u__u` | U1U1 | 3 | u, 1, –, u |
| `_v_v` | 1V1V | 4 | 1, v, –, v |
| `u__u_u` | UVU | 5 | u, v(≡1), uv(≡u), u |
| `u__uw_w` | U1W | 6 | u, 1, uw, w |
| `u__uv_v` | U1W | 7 | u, 1, u·w, w |
| `_v_vw_w` | 1VW | 8 | 1, v, vw, w |
| `u_v_uv_u` | UVU | 9 | u, v, uv, u |
| `u_v_uv_v` | UVV | 10 | u, v, uv, v |
| `u_u_uw_w` | UUW | 11 | u, u, uw, w |
| `u_v_uvw_w` | UVW | 12 | u, v, uvw, w |

（int 值就是 wheel 里 `mode_mappings_to_int` 的实际编号；`U1W`/`UVU` 因为有两个 mode
字符串而各占两个 int，`MODE_TO_INT` 取后者，与 wheel 的 `mode_mappings_to_int` 一致。）

### 为什么 `ConnectionModeT` 只要角色表就够了

原生 kernel 只读路径表 `path_offsets_and_dims`（列 = `off_in0, off_in1, off_in2,
off_out, u, v, w, -1`），算子行为完全由「哪个操作数占 u/v/w」决定 —— 这就是
`CONNECTION_MODE_ROLES`。因此后备实现**不需要** CSR、不需要按 output 段排序，只要
逐路径做一次 einsum 并把结果累加进对应段即可；反向则是同一张表上的转置收缩
（等价于原生 kernel 的 `tp_path_offsets_dgrad_in*` 三张表）。

---

## 2. 不覆盖的部分 / Not covered

| 缺失 | 说明 |
|---|---|
| **flash-attention 级别的融合 softmax kernel** | `triangle_attention` 的 sm100f/sm107a/sm120f、`_apb_flash_*`、FMHA 路径。后备实现是「算完整 score 矩阵再 softmax」，显存 O(N²) 且没有在线 softmax → 长序列（N≳1k）会明显慢/占显存。 |
| Triton / CuTe DSL / Kernel-Factory 路线 | `*_triton.py`、`trimul_cutedsl_*`、`kf_trimul/*`、`trimul_sm100/sm107/sm120_*`、`triangle_mxfp8_*`（mxfp8 定点 GEMM）、`apb_kf_sm100_torch`。这些是**性能路线**，语义已由后备实现覆盖。 |
| `uniform_1d` / `deprecated.py` 里的 JIT 变体 | `TensorProductUniform1d/3x1d/4x1d` 需要 NVRTC(`hgrtc`) 运行时编译；本模块只覆盖它们对应的**数学**（都是 `fused_tensor_product` 的特例，可用 `FusedTensorProductOp3/4` 直接表达）。 |
| `symmetric_tensor_contraction`、`Pairformer 合并方向 trimul`、`SphericalHarmonics` | 属于 codegen/上层组合，不在 0.14.0 wheel 的 Python 里单列；本模块不含。 |
| ONNX / TensorRT exporter | `onnx.py`、`tensorrt.py` 依赖 `torch.ops.cuequivariance.*` 的 schema（本模块是普通 Python 函数）。 |
| `mask_to_kv_lengths` / `kv_lengths` 快速路径 | 只是 mask→lengths 的辅助函数（纯 torch，可原样用），其「快速路径」收益取决于上面的 flash kernel。 |
| 精度细节 | 原生 kernel 在 sm100 上会把 bias 转 bf16、TF32/TF32x3 可切换；后备实现始终按 §3 的规则做 float32 数学，**数值更准但不会 bit-match TF32**。 |

---

## 3. 数值与 dtype 规则

* `float64` → 全程 float64（测试的 oracle 精度：atol 1e-10）。
* `float32` / `float16` / `bfloat16` → 内部累加用 **float32**（与原生 `MathT=float32` 一致），
  输出 cast 回输入 dtype（测试：fp32 atol 1e-4；fp16/bf16 见 `TOL`，4e-3 / 4e-2）。
* LayerNorm 统计量：输入 fp64 用 fp64，否则 fp32（与 `_tri_mul_torch` 的 `statistics` 规则一致）。
* 所有算子只用 `torch.einsum / matmul / layer_norm / softmax`，
  **无 `torch.cuda.*`、无 `.cuda()`、无 `device="cuda"` 字面量**，因此 CPU / CUDA / PPU
  (`torch.device("cuda")` 由 torch-for-sail 映射) 通用；支持任意前导 batch 维。

---

## 4. 性能：与原生 kernel 的预期倍率

本机实测（**CPU**，torch 2.6.0+cpu，8 线程，AMD/Intel x86；仅作数量级参考）：

| 场景 | 后备实现 |
|---|---|
| 融合 TP，16 条路径，`u=v=w=16`，batch 1024 | **16.8 ms** 前向（≈8 GFLOP/s）；前向+反向 **217 ms** |
| `triangle_multiplicative_update`，B=1 N=128 C=64 | **21 ms** |
| `triangle_attention`，B=1 N=32 H=4 K=32 D=16 | **0.4 ms** |
| `trimul_triangle_attention`（整块），N=32 C=64 H=4 | **4.5 ms** |

结构性的预期（GPU 类设备 vs 原生融合 kernel）：

| 算子 | 后备实现的开销 | 预期 vs 原生 |
|---|---|---|
| `fused_tensor_product` | 每个「形状组」1 次 einsum（同形状路径会合并成带 `p` 轴的批量 einsum），前向 1 个 kernel、反向每输入 1 个 kernel + 1 次 scatter-add | **~5–30×** 慢（fp32 无 tensor core + 多 kernel + 段 gather） |
| `segmented_transpose` | 每段 1 次 reshape/transpose + 1 次 `cat` | **~2–10×**（纯搬运，原生是单 kernel） |
| `indexed_linear (kUVV/kUUV)` | 每段 1 次 GEMM（原生是 C 段一起 launch） | **~2–8×**，段数多时更差 |
| `layer_norm_transpose` | 1 次 `layer_norm` + `movedim/permute` | **~1.5–4×** |
| `fused_sigmoid_gated_dual_gemm` | 2 次 GEMM + 逐元素 | **~1.5–3×**（原生只是把 epilogue 融进 GEMM） |
| `triangle_multiplicative_update` | 4 次投影 GEMM（或 1 次大 GEMM）+ 1 次 bmm + 2 次 LN | **~3–10×** |
| `attention_pair_bias` | 3 次 QKV GEMM + 显式 softmax 注意力 + 输出 GEMM | **~3–15×**（无 flash） |
| `triangle_attention` | `O(N²·D)` score 矩阵 + softmax | **~5–30×**（无 flash；N 大时显存 O(N²)） |

一句话：**推理能跑通、训练也能跑通（前反向都实现了），代价是 3–30 倍时间和
O(N²) 显存**；这正好是「先正确、后加速」的取舍。

---

## 5. 接进 `cuequivariance_ops_torch` 的 monkeypatch 指南

### 5.1 patch 点清单（wheel 内部）

| 目标 | 位置 |
|---|---|
| 包级导出（Python 层唯一稳定接口） | `cuequivariance_ops_torch/__init__.py:25`（`layer_norm_transpose`）、`:26`（`fused_tensor_product` / `Op3` / `Op4` / `int_mappings_to_mode` / `tensor_product_info_as_ctype`）、`:33`（`indexed_linear`）、`:34`（`segmented_transpose`）、`:37`（`triangle_attention`、`mask_to_kv_lengths`） |
| 同上，但在 `try:` 块里（需要 triton 才导入） | `__init__.py:67`（`attention_pair_bias` 一族）、`:80`（`triangle_multiplicative_update` 一族） |
| 模块级函数（直接 patch 模块属性也生效） | `segmented_transpose.py:67`、`fused_tensor_product.py:878`、`indexed_linear.py:25/99/206`、`fused_layer_norm_torch.py:406`、`gated_gemm_torch.py:1075/1128`、`triangle_multiplicative_update.py:3832`、`attention_pair_bias.py:806`、`triangle_attention.py:1453` |
| C++ 扩展入口（pybind） | `cuequivariance_ops_torch/_ext/__init__.py:12`（`from .cuequivariance_ops_torch_ext import *`）；用到的地方：`fused_tensor_product.py:17`、`segmented_transpose.py:13`、`indexed_linear.py:15`、`triangle_attention.py:20`、`_sleep.py:13`、`_sm107_guard.py:13`、`tensorrt.py:17`、`uniform_1d.py:16`、`triangle_mxfp8_einsum_torch.py:14` |
| ctypes 的 `libcue_ops.so` | `cuequivariance_ops/__init__.py`（wheel 里 `import cuequivariance_ops` 时就 `CDLL` 加载） |

`cuequivariance_torch`（真正给模型用的那层）是**函数内延迟导入**的，所以「先 patch
包属性、再跑模型」一定生效：

* `cuequivariance_torch/primitives/triangle.py:199` → `from cuequivariance_ops_torch import triangle_attention as f`
* `.../triangle.py:314` → `... triangle_multiplicative_update as f`
* `.../triangle.py:456` → `... attention_pair_bias as f`
* `.../primitives/transpose.py:172` → `... segmented_transpose`
* `.../primitives/segmented_polynomial_fused_tp.py:30`、`:54` → `import cuequivariance_ops_torch as ops`（用 `ops.fused_tensor_product(...)`）
* `.../primitives/segmented_polynomial_indexed_linear.py:130` → `... indexed_linear`

### 5.2 方案 A（推荐）：patch 包级 API

适用于 wheel 的 `.so` 能加载、只是 kernel 跑不对/跑不了的情况；
也可用于「只装了 wheel 的 Python 文件」的部署。

```python
import sys, types, torch
sys.path.insert(0, "/path/to/ZW810E-CUEQ-KIT/src")
import zw810e_ops as fb                     # src/torch_fallback/zw810e_ops.py

import cuequivariance_ops_torch as cuo      # 若 libcue_ops.so 加载失败见方案 B

# --- 直接可替换的 1:1 接口 ------------------------------------------------
cuo.segmented_transpose = fb.segmented_transpose
cuo.fused_tensor_product = fb.fused_tensor_product
cuo.FusedTensorProductOp3 = fb.FusedTensorProductOp3
cuo.FusedTensorProductOp4 = fb.FusedTensorProductOp4
cuo.indexed_linear = fb.indexed_linear
cuo.layer_norm_transpose = fb.layer_norm_transpose
cuo.triangle_attention = fb.triangle_attention

# 子模块属性也一起换（有人直接 from ... import 子模块）
import cuequivariance_ops_torch.segmented_transpose as m_seg
m_seg.segmented_transpose = fb.segmented_transpose
import cuequivariance_ops_torch.fused_layer_norm_torch as m_ln
m_ln.layer_norm_transpose = fb.layer_norm_transpose
import cuequivariance_ops_torch.indexed_linear as m_il
m_il.indexed_linear = fb.indexed_linear
m_il.indexed_linear_B = fb.indexed_linear_B
m_il.indexed_linear_C = fb.indexed_linear_C

# 需要 triton 才导入的两个（__init__.py:67 / :80）；absent 时直接赋值即可
cuo.attention_pair_bias = fb.attention_pair_bias
cuo.triangle_multiplicative_update = fb.triangle_multiplicative_update
import cuequivariance_ops_torch.gated_gemm_torch as m_gg
m_gg.fused_sigmoid_gated_dual_gemm = fb.fused_sigmoid_gated_dual_gemm
m_gg.fused_sigmoid_gated_dual_gemm_dual_x = fb.fused_sigmoid_gated_dual_gemm
```

**这些关键字后备实现都接受**（drop-in）：`triangle_multiplicative_update(..., precision=)`
（接受并忽略，无 TF32 概念）、`triangle_attention(..., kv_lengths=)`
（会被翻译成等价的 prefix mask，数值与传 mask 完全一致）、
`attention_pair_bias(..., return_z_proj=, is_cached_z_proj=, norm_kind=)`。

**⚠️ 两个实测坑（2026-12-10 在 `venv2` 上跑通的对应用例）：**

1. `import cuequivariance_ops_torch` 本身会无条件 import `trimul_cutedsl_torch` 等，
   没有 `triton` 时直接 `ModuleNotFoundError`（`fused_layer_norm_torch.py:15` 也
   `import triton`）。所以「没有 triton」的机器上不要 import 包，而是**直接 import 子模块**
   （`import cuequivariance_ops_torch.triangle_attention as m_ta`）。
2. `from cuequivariance_ops_torch import triangle_attention as f` 取的是**包属性**；
   一旦你 `import cuequivariance_ops_torch.triangle_attention`，Python 会把这个包属性
   覆盖成**模块对象**。因此顺序必须是：先 import 子模块 → 再 patch 子模块属性 →
   最后再 patch 包属性。（顺序搞反就会得到 `TypeError: 'module' object is not callable`。）

按上面顺序 patch 之后，上游 `cuequivariance_torch.primitives.triangle.triangle_attention`
（`triangle.py:199` 的延迟导入）确认会走到后备实现。

### 5.3 方案 B：`_ext` / `libcue_ops.so` 加载不进来时

`import cuequivariance_ops_torch` 本身会 `import cuequivariance_ops`（`__init__.py:12`）
并 `CDLL("libcue_ops.so")`。ZW810E 上若这一步就失败，先在 `sys.modules` 里塞桩：

```python
import sys, types
stub = types.ModuleType("cuequivariance_ops")
stub.__path__ = []                       # 让 `import cuequivariance_ops.triton` 也走桩
sys.modules["cuequivariance_ops"] = stub
sys.modules["cuequivariance_ops.triton"] = types.ModuleType("cuequivariance_ops.triton")
sys.modules["cuequivariance_ops.triton.utils"] = types.ModuleType("cuequivariance_ops.triton.utils")
sys.modules["cuequivariance_ops.triton.utils"].Precision = __import__("enum").IntEnum(
    "Precision", "NONE DEFAULT TF32 TF32x3 IEEE")
```

`_ext` 扩展是**模块级 import**（见 §5.1 的清单），所以要在 import 那些模块前把
`cuequivariance_ops_torch._ext` 换成桩模块：

```python
import sys, types, torch
ext = types.ModuleType("cuequivariance_ops_torch._ext")
class _Unsupported:
    def __getattr__(self, name):
        raise RuntimeError(f"native _ext.{name} not available; use zw810e_ops")
sys.modules["cuequivariance_ops_torch._ext"] = ext
sys.modules["cuequivariance_ops_torch._ext.cuequivariance_ops_torch_ext"] = ext
```

桩模块里建议实现一个 `__getattr__`，让 `_sm107_guard.py:15` 的
`ops.has_sm107_support()` 这类**探测调用**返回 `False`：

```python
def _ext_getattr(name):
    if name.startswith(("has_", "is_", "get_")):
        return lambda *a, **k: False
    raise AttributeError(name)
ext.__getattr__ = _ext_getattr
```

然后**只 import 你需要的那几个模块**（它们不再触碰 `_ext`，但会用到
`torch.library.custom_op` 注册，注册本身在 CPU 上可用），再按方案 A patch。
（这套流程已在 `torch==2.6.0+cpu`、无 triton、无 `.so` 的环境下实测跑通：
`import cuequivariance_ops_torch.triangle_attention` + patch 后，
上游 `cuequivariance_torch` 的 `triangle_attention` 返回的正是后备实现的结果。）
如果连 `torch.library.custom_op(..., device_types="cuda")` 的注册都想绕开，
直接用后备实现，不要 import wheel 的模块 —— 这也是最干净的做法。

### 5.4 方案 C：只改 `torch.ops.cuequivariance.*`（给已经编译/导出的图用）

wheel 的 kernel 都是 `torch.library.custom_op("cuequivariance::<name>", device_types="cuda")`
注册的（`segmented_transpose.py:16`、`fused_tensor_product.py:234`、
`indexed_linear.py:167/187`、`fused_layer_norm_torch.py:173`、`gated_gemm_torch.py:907/956`）。
如果某条路径（例如 `torch.compile` 之后的 FX graph）直接调 `torch.ops.cuequivariance.X`，
就在**注册之前**用同名 `torch.library.custom_op` 重注册，或在加载后 override：

```python
torch.library.impl("cuequivariance::segmented_transpose", ["CUDA", "CPU"],
                   lambda t, info, flag: fb.segmented_transpose(t, info, bool(flag)))
```

⚠️ 这些 op 的 schema 里 `device_types="cuda"`，在 PPU 上若 `torch.device("cuda")`
可用但 kernel 不存在，override 必须把 `["CUDA"]` 显式列进去。

---

## 6. 语义陷阱（移植时容易踩）

1. **`FusedTensorProductOp4` 的 docstring 例子自相矛盾**：它给
   `shapes=[[[16],[16]], [[16],[16]], [[16,8],[16,8]], [[16],[16]]]` 配 `u=v=16`，
   但 `kUVU` 要求权重段是 `(u, v)`，即 `(16,16)`；kernel 只能按 `u*v` 读，
   所以那个例子本身的 `torch.Size(1024, 16)` 与表也不一致（按表算 stride_out=32）。
   后备实现的 `tensor_product_path_table` 会**显式报错**指出这种不一致。
2. **`triangle_multiplicative_update` 的 `mask` 是乘在两个收缩操作数上的**
   （`_contraction_operands`，`triangle_multiplicative_update.py:389-393`），
   不是乘在输出上；即 `out[i,j] = Σ_k a[i,k]m[i,k]·b[j,k]m[j,k]`。
3. **`triangle_attention` 的 mask 惩罚是 `-1e9`**（fp16 用 `-6e4`），
   bias 在 softmax 前**不乘 scale**（`triangle_attention.py:251-259`）。
4. **`attention_pair_bias` 的 `inf` 惩罚是 `(1 - mask) * -inf`**，且 bias 会按
   multiplicity `repeat_interleave`；`is_cached_z_proj=True` 时 `pair_repr` 直接当
   bias 用（`attention_pair_bias_torch.py:96-112`）。
5. **`indexed_linear` 只做下标重写**：只有 `("u","v","uv")`、`("u","uv","v")`、
   `("u","vu","v")` 三种会真正落到 B/C kernel；`SUBDICT` 里另外 6 个带 `w`
   的模式（`"uv,wu,wv"` 等）是 `IndexedLinear` 层先 reshape 再调用的
   （`segmented_polynomial_indexed_linear.py:345-405`），不要指望 `indexed_linear` 直接吃。
6. **`segmented_transpose` 的方向**由 `input_contiguous_as_info` 决定：
   `True` = 输入按 `(u,v)` 存、输出 `(v,u)`；`False` = 反过来。

---

## 7. 复现测试

```bash
cd /home/lyt/work/cueq/ZW810E-CUEQ-KIT
/home/lyt/work/cueq/venv2/bin/python tests/test_torch_fallback.py \
    | tee tests/test_torch_fallback.log
```

* 退出码 0 = 全过（当前 **308/308**，含 13 个 mode 字符串 × 前向/反向/gradcheck、
  3 个独立 oracle、fp16/bf16 冒烟、6 种 indexed_linear 下标重写、13 种 layout、
  trimul/APB/triangle-attention 的 fwd+bwd）。
* 依赖：`torch`、`numpy`；第三个 oracle（上游 `primitive_compute_last_operand`）
  还需要 `cuequivariance` core（纯 numpy + scipy + opt_einsum，仓库里在
  `src/upstream-0.14.0/`），缺失时该列记为 SKIP 而不是失败。
* 环境：`/home/lyt/work/cueq/venv2`（python 3.13 + `torch==2.6.0+cpu`，178 MB
  `+cpu` wheel 从阿里云 pytorch-wheels 镜像安装，**未走代理**；`numpy`/`scipy`/
  `opt_einsum` 从清华 pypi 镜像装）。

---

## 8. 未能验证的部分（诚实清单）

1. **没有 GPU / PPU，也没有装两个 wheel**：所有对照都是「文档语义 + 上游 numpy 参考数学 +
   独立暴力循环」，**没有**逐比特对过 `libcue_ops.so` 的 CUDA kernel 输出。因此：
   * TF32 / TF32x3 / bf16-mask 之类「精度开关」的差异无法验证（后备实现固定 fp32 数学）；
   * kernel 的边界行为（例如 `0 长段`、`u/v/w = 1`、stride 对齐要求）只按文档与路径表实现，
     没有和硬件对拍。
2. **`indexed_linear` 的 6 个带 `w` 的 subscript**（`"uv,wu,wv"` 等）未直接测试：
   在 wheel 里它们由 `IndexedLinear` 层先 reshape 再调用，本模块的 `indexed_linear`
   只负责另外 6 种（已测）。要支持前者请用 `indexed_linear_B/C` 直接调。
3. **`FusedTensorProductOp4` 的官方 docstring 例子**自相矛盾（见 §6.1），无法作为 oracle；
   后备实现对这种 spec 会**报错**而不是给出结果。
4. **性能数字全部是 CPU 实测**；GPU/PPU 那一列是「按 kernel 数量 + 无 tensor core」推断的
   数量级，需要在真机上复测。
5. `precision=` / `kv_lengths=` 只验证了「接受 + 语义等价（kv_lengths 与等价 mask 数值一致）」，
   没有验证它们真的会选到更快的 kernel（那是 wheel 内部的启发式）。

## 9. 文件清单

| 路径 | 内容 |
|---|---|
| `src/torch_fallback/zw810e_ops.py` | 全部后备算子（单文件、只依赖 torch；每个函数都有 shapes/dtypes docstring） |
| `src/torch_fallback/__init__.py` | 重新导出 |
| `tests/test_torch_fallback.py` | 308 项验证 + 覆盖率矩阵打印 |
| `tests/test_torch_fallback.log` | 最近一次运行输出（含 mode 覆盖矩阵） |
| `docs/PORTABLE-FALLBACK.md` | 本文 |
