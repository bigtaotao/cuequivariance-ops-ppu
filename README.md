# cuequivariance-ops-ppu (`0.14.0+ppu2.2.1`)

平头哥真武 **PPU-ZW810E**（PPU SDK 2.2.1 / CUDA Wrapper 13.0 / `sm_80`→`ppu_10` / Python 3.12 / PyTorch 2.11.0 / Triton 3.7.1）原生源码构建版 `cuequivariance-ops-cu13` 与 `cuequivariance-ops-torch-cu13`。

彻底解决 NVIDIA 官方预编译 wheel 在 PPU 上加载报错 `undefined symbol: __nvrtcCPEx, version libnvrtc.so.13` 以及引入 `nvidia-*` 影子包覆盖 PPU SDK 动态库的问题。

## 预编译产物（[`dist/`](dist/)）

- [`dist/cuequivariance_ops_cu13-0.14.0+ppu2.2.1-py3-none-linux_x86_64.whl`](dist/cuequivariance_ops_cu13-0.14.0+ppu2.2.1-py3-none-linux_x86_64.whl)
  - 原生 PPU `libcue_ops.so`（直连 PPU SDK 2.2.1 `libcublas.so.13` / `libnvrtc.so.13` / `libcuda.so` / `libcudart.so.13`）
  - 零 `nvidia-*` 运行时依赖
- [`dist/cuequivariance_ops_torch_cu13-0.14.0+ppu2.2.1-cp312-cp312-linux_x86_64.whl`](dist/cuequivariance_ops_torch_cu13-0.14.0+ppu2.2.1-cp312-cp312-linux_x86_64.whl)
  - PyTorch 2.11 / Python 3.12 pybind11 原生扩展 `_ext`（`$ORIGIN` RPATH 自动定位 `libcue_ops.so`）
  - 内置 PPU-ZW810E TensorCore Autotuned Triton Flash Triangle Attention（含精确分块反向，支持 `mask`、`kv_lengths`、零长度行、`return_aux`）
  - 原生运行 PPU Triton 3.7.1 算子：`triangle_multiplicative_update`、`attention_pair_bias`、`pair_repr_to_attention_bias`、`layer_norm_transpose`
  - 入口自动检测并补齐 `/usr/local/PPU_SDK/ppu-smi/bin` 到 `PATH`，防止容器覆写 `PATH` 导致 Triton PPU 后端检测失败
- [`dist/SHA256SUMS.txt`](dist/SHA256SUMS.txt) — wheel 校验和

## 快速安装（离线、零 `nvidia-*` 依赖）

在 PPU SDK 2.2.1 + PyTorch 2.11 + Python 3.12 容器内执行：

```bash
pip install --no-deps --no-index --find-links ./dist \
  cuequivariance-ops-cu13==0.14.0+ppu2.2.1 \
  cuequivariance-ops-torch-cu13==0.14.0+ppu2.2.1
```

如环境中已有旧的占位包（例如 `cuequivariance-ops-torch-ppu`），先卸载再安装：

```bash
pip uninstall -y cuequivariance-ops-torch-ppu cuequivariance-ops-torch-cu13 cuequivariance-ops-cu13
pip install --no-deps --no-index --find-links ./dist \
  cuequivariance-ops-cu13==0.14.0+ppu2.2.1 \
  cuequivariance-ops-torch-cu13==0.14.0+ppu2.2.1
```

## 从源码一键复现编译

全新 clone 本仓库后，直接在 PPU SDK 2.2.1 容器（如 `base-torch2-ppu-perf.sif` 或 `foundry-ppu-perf.sif`）中运行：

```bash
apptainer exec base-torch2-ppu-perf.sif bash build_ppu_wheels.sh
```

脚本会自动完成：
1. 调用 PPU `nvcc` 编译 `src/ppu_native/*.cu` 与 `src/native/src/gpu_utilities.cu` 生成 `libcue_ops.so`；
2. 编译 PyTorch pybind11 扩展 `cuequivariance_ops_torch_ext.cpython-312-x86_64-linux-gnu.so`；
3. 基于 `python/` 目录组装完整包结构并调用 `tools/package_ppu_wheels.py` 生成 PEP-427 wheel 与 `dist/SHA256SUMS.txt`。

## 实机验收与性能表现（PPU-ZW810E）

### 1. 算子一致性测试（11/11 PASS）

```bash
APPTAINERENV_CUDA_VISIBLE_DEVICES=0 apptainer exec --writable-tmpfs --cleanenv \
  foundry-ppu-perf.sif python3 tests/ppu_conformance_test.py
```

覆盖 `runtime_abi`、`sleep`、`segmented_transpose`、`fused_tensor_product`（全部 11 种连接模式 fwd/bwd/bwd_bwd）、`indexed_linear`、`uniform_1d`、`triangle_attention`、`triangle_multiplicative_update`、`attention_pair_bias`、`layer_norm_transpose`、`pair_repr_to_attention_bias`。

### 2. 真实模型层速度与显存对照（RF3 Pairformer, `d_pair=128, bf16`）

| 序列长度 `L` | `TriangleAttention` (`cuEq` vs SDPA) | `TriangleAttention` 峰值显存 | `TriangleMultiplication` (`cuEq` vs Vanilla) | 余弦相似度 |
| :---: | :---: | :---: | :---: | :---: |
| `256` | `1.32 ms` vs `3.03 ms` (**`2.29x`**) | `459` vs `850 MB` (**-46%**) | `1.14 ms` vs `1.31 ms` (**`1.15x`**) | `0.999993` / `0.999975` |
| `384` | `2.18 ms` vs `8.56 ms` (**`3.93x`**) | `722` vs `2563 MB` (**-72%**) | `1.58 ms` vs `3.06 ms` (**`1.93x`**) | `0.999993` / `0.999970` |
| `512` | `4.17 ms` vs `19.18 ms` (**`4.60x`**) | `907` vs `5716 MB` (**-84%**) | `2.48 ms` vs `5.52 ms` (**`2.23x`**) | `0.999993` / `0.999967` |

### 3. 下游蛋白/小分子模型实机验证

- **Boltz-2 (`2.2.1`)**：CDK2 `1AQ1` 全流程 `use_kernels=true` 零回退（`symmRMSD=0.292 Å`、`ipTM=0.9909`）
- **Protenix (`2.0.0`)**：CDK2 `1AQ1` `--triangle_attention=cuequivariance --triangle_multiplicative=cuequivariance` 零回退（`symmRMSD=0.268 Å`、`ipTM=0.9915`）
- **Foundry (`RFD3 / RF3`)**：`foundry.SHOULD_USE_CUEQUIVARIANCE=True`，RF3 真实 `TriangleAttention` / `TriangleMultiplication` 与镜像内 11/11 回归全部通过
- **MACE-OFF23 (`0.3.17`)**：`CUET_AVAILABLE=True`，`small` FP64 能量差 `2.91e-11 eV`、力差 `8.44e-15 eV/Å`，`medium` PPU CUDA vs `cueq naive` 差异 `0.0`

## 关键移植与修复说明

1. `src/ppu_native/segmented_transpose.cu`：修正 `detail::launch()` 中 `input_contiguous_as_info` 与模板参数 `B` 极性反转及 fallback 64-bit 偏移。
2. `src/ppu_native/fused_tensor_product.cu`：补齐 `bwd`/`bwd_bwd` 共享操作数原子累加（`atomicAdd`）及空指针保护。
3. `src/ppu_native/indexed_linear.cu`：修正设备侧 `counts` 解引用与 host 函数指针 UB，接入 PPU `libcublas.so.13`（acBLAS `cublasGemmEx`）分组 GEMM。
4. `src/ppu_native/uniform1d_reference.cu`：改用 PPU `libnvrtc.so.13`（`--gpu-architecture=sm_80` + `nvrtcGetCUBIN`）生成无外部头文件自包含代码，修复 `cuLaunchKernel` 参数间接层、`+ kc_k` 偏移与 `CUmodule` 缓存。
5. `src/ppu_native/_ppu_triangle_attention.py` & `_ppu_tri_attn_triton.py`：内置无外部依赖的 PPU-ZW810E TensorCore Triton Flash Triangle Attention 与精确分块反向。
6. `python/cuequivariance_ops*`：`pynvml` / `platformdirs` / `tqdm` 改为可选，自动识别 PPU-ZW810E，自动补齐 PPU SDK `PATH`，消除缺失系统级 tuning cache 时的冗余 warning。

更多底层移植背景与反编译分析文档见 [`docs/KIT_README.md`](docs/KIT_README.md) 与 [`docs/MIGRATION-ZW810E.md`](docs/MIGRATION-ZW810E.md)。
