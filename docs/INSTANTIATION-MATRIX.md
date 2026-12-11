# 模板实例化矩阵（决定 PPU 上编译爆炸的规模）

数据来源：`decomp/inventory/kernels.csv`（由 PTX 的 998 个 kernel 符号反推），不是头文件里的声明。

---

## 1. `fused_tensor_product_*`（P0/P1 主角）

| 家族 | 实例数 | dtype 组合（5 种） | ConnectionModeT | 模板整数 |
|---|---|---|---|---|
| `fused_tensor_product_fwd_kernel`（优化版） | 110 | 5 × 11 × **2（`shared_b` 布尔模板）** | 0..10 全 | `8`（staging 向量宽） |
| `fused_tensor_product_bwd_kernel` | 110 | 同上 | 0..10 全 | `8` |
| `fused_tensor_product_bwd_bwd_kernel` | 110 | 同上 | 0..10 全 | `8` |
| `fused_tensor_product_fwd_fallback_kernel` | 55 | 5 × 11 | 0..10 全 | `8` |
| `fused_tensor_product_fallback_bwd_kernel` | 55 | 同上 | 0..10 全 | `8` |
| `fused_tensor_product_fallback_bwd_bwd_kernel` | 55 | 同上 | 0..10 全 | `8` |

**dtype 组合（`DataA, DataB, DataWeight, DataOut, MathT`）**

```
float,  float,  float,  float,  float      # 全 fp32
float,  float,  float,  float,  double     # fp32 数据 + fp64 累加（高精度参考路径）
double, double, double, double, double     # 全 fp64
__half, __half, __half, __half, float      # fp16 数据 + fp32 累加
__nv_bfloat16 ×4,               float      # bf16 数据 + fp32 累加
```

**`ConnectionModeT`（11 种，取值来自 `common/common.hpp`）**

| 值 | 枚举 | 含义 |
|---|---|---|
| 0 | `kUVW` | 标准权重张量积（MACE/NeQuIP 默认） |
| 1 | `k1VW` | U 为球谐（省一路输入） |
| 2 | `kU1W` | V 为球谐 |
| 3 | `kUVU` | 输出接回 A |
| 4 | `kUVV` | 输出接回 B |
| 5 | `kUUW` | A 复用两次 |
| 6 | `kUUU` | 三路同源 |
| 7 | `kUVUV` | FullTP（无权重，4 操作数） |
| 8 | `k1V1V` | FullTP + U 球谐 |
| 9 | `kU1U1` | FullTP + V 球谐 |
| 10 | `kUUVV` | Linear |

**注意：Python 层传的整数 ≠ C++ 枚举值。** `cuequivariance_ops_torch/fused_tensor_product.py:28-54` 用一个内部字典把 0..12 映射到**名字字符串**，再由 pybind 侧转成 `ConnectionMode`：

| Python 整数 | 名字 | 是否 op4（需要 in2） |
|---|---|---|
| 0 | UUU | 否 |
| 1 | UVUV | 否 |
| 2 | UUVV | 否 |
| 3 | U1U1 | 否 |
| 4 | 1V1V | 否 |
| 5 | UVU | 是 |
| 6 | U1W | 是 |
| 7 | U1W（重复名，独立整数） | 是 |
| 8 | 1VW | 是 |
| 9 | UVU（重复名） | 是 |
| 10 | UVV | 是 |
| 11 | UUW | 是 |
| 12 | UVW | 是 |

所以移植时**按名字对齐**，不要按整数对齐（`int_mappings_to_mode` 是包内私有约定，而 `ConnectionModeT` 是 C++ ABI 约定）。

**迁移含义**：优化版 330 个实例 + fallback 165 个 = **495 个 device 函数**。其中“×2”只是 `shared_b` 布尔模板（决定是否把 B 暂存到 shared memory），移植时可合并为一个运行期分支；11 种 mode 也可合并成 switch（代价是丢失编译期常量折叠）。`sailify` + `hgcc` 逐个编译会非常慢（模板 + 每个 mode 独立代码路径）。

建议：
1. 第一版只编 **fallback 55 个**（正确性优先），实测编译时间；
2. 用 `KC_ONLY_MODES="0,7"` 之类的宏裁剪掉当前模型不用的 mode（`src/native/CMakeLists.txt` 预留了 `KC_TP_MODES`）；
3. 优化版按 profile 结果逐个开，不要一次全开。

---

## 2. `segmented_transpose`

| 项目 | 值 |
|---|---|
| 实例数 | 26（`segmented_transpose_kernel`）+ 8（`..._fallback_kernel`） |
| dtype | `float` / `double` / `__half` / `__nv_bfloat16` |
| 模板参数 | `<T, int Vec=4, bool Transposed>`；实际组合 `(4,true)/(4,false)`，以及 `Vec=(1|2|4|8)` 的实例化 |
| 迁移含义 | 访存型，逐个手写即可；数量小，`Vec` 可按 dtype 取 16B 对齐（fp32→4，fp16→8） |

---

## 3. 非实例化型（编译规模不随模板增长）

| 家族 | 形态 | 迁移含义 |
|---|---|---|
| `uniform_1d` | 运行时 NVRTC 生成 | **编译期无成本，运行期有 JIT 成本**；PPU 上换 hgrtc 或改 AOT |
| `indexed_linear` | 1 个 host 符号，内部调 cuBLAS | 只需 1 份 host 代码 + acBLAS 绑定 |
| `triangle_mxfp8_einsum_cutlass` | 1 个 CUTLASS kernel | 依赖 cutlass 3.x；PPU 有移植版 |
| `cudnn_fmha` | 443 个（含 35 个 sm90 / 84 个 sm100 SASS） | 不重建，用 FlashAttention-for-sail |

---

## 4. 复现

```bash
python3 - <<'PY'
import csv, collections
rows = list(csv.DictReader(open('decomp/inventory/kernels.csv')))
for fam in ('fused_tensor_product_fwd','fused_tensor_product_fwd_fallback','segmented_transpose'):
    sub = [r for r in rows if r['family'] == fam]
    print(fam, len(sub))
    print('  dtypes', collections.Counter(r['dtype_args'] for r in sub))
    print('  modes ', collections.Counter(r['connection_mode_id'] for r in sub))
PY
```
