# cuEquivariance 0.14.0 → 真武 810E（ZW810E）迁移方案

本文只讲**怎么把这两个闭源 wheel 变成能在 PPU 上跑的代码**。原理与证据见 [`REVERSE-ENGINEERING.md`](REVERSE-ENGINEERING.md)，算子语义见 [`OPS-SEMANTICS.md`](OPS-SEMANTICS.md)。

---

## 1. 目标平台速写（决定方案形状的事实）

| 事实 | 内容 | 对移植的含义 |
|---|---|---|
| 芯片 | 平头哥 真武 810E（PPU），96 GB HBM2e，PCIe 5.0 x16，7×ICN | 显存足够，瓶颈在算力与编译产物质量 |
| 软件栈 | T-Head SAIL SDK（v2.1 → 兼容 CUDA 13.0 API；v2.2.0 为最后完整栈版本） | 可以用 CUDA 生态的**源码**，不能用 CUDA 的**二进制** |
| 编译器 | `hgcc`，基于 clang/LLVM，"完整兼容 CUDA C/C++ 编程语言规范" | 源码级迁移可行 |
| **关键限制 1** | `hgcc` **不直接读 CUDA 源码**，要先过 T-Head 的 `sailify`（CUDA→SAIL 源码转换器） | 构建脚本必须加一步 sailify |
| **关键限制 2** | device 编译流程 `CUDA C++ → llvm(hgvm) IR → device binary`，**不产出 PTX** | 任何依赖 PTX（生成/加载/inline 整段）的路径都要改 |
| **关键限制 3** | 不支持大多数 Texture/Surface 扩展与 inline PTX；PTX 8.7+ 新指令可能"编得过、跑时报错" | 重建源码要**禁用** tcgen05/TMA/wgmma 等 Blackwell 特性，走 sm_80/90 风格代码 |
| **关键限制 4** | mma 相关 inline PTX 只支持"部分" dense/sparse mma（u8/s8/tf32/bf16/f16），且**性能有损** | 有 tensor core 的 kernel 建议改用 PPU 专用 tensor core PTX 或 acBLAS |
| JIT | 运行时 JIT 库 `hgrtc`（对应 NVRTC）；`hgfatbin`/`hglink`/`hgjitlink` 齐全 | NVRTC 调用点 1:1 换成 hgrtc |
| BLAS | `acBLAS`/`acBLASLt`（对应 cuBLAS/cuBLASLt）；**FP32 GEMM 默认走 tensor core** | 需要 bit 对齐时 `export PPU_FP32_TENSOR_OVERRIDE=0` |
| DNN | `acDNN`（对应 cuDNN，仅支持列表内 API；**MultiHeadAttn 只支持前向**） | cuDNN FMHA 的 441 个 kernel 不要指望，改用 FlashAttention-for-sail |
| 生态 | PyTorch-for-sail（`torch.device("cuda")` 可用）、Triton-for-sail 3.5/3.6、FlashAttention-for-sail、cutlass 3.3/3.4/3.6 移植版 | Python 层零改动；热点算子有替代实现 |

> 以上均来自 T-Head/阿里云公开文档（SDK Release Note v2.1、SAIL 开源公告）与 SGLang 的 SAIL 平台适配 PR。具体 flag 以你机器上的 `PPU_SDK` 文档为准。本仓库中不确定处标 `# CHECK-SDK`。

---

## 2. 为什么不能"装个 wheel 就跑"

`libcue_ops.so` 是 **x86-64 host + NVIDIA fatbin（sm_75…sm_121a）**，`NEEDED` 里写着：

```
libnvrtc.so.13  libcublas.so.13  libcublasLt.so.13  libcuda.so.1
```

PPU 上这四样分别是 `hgrtc`、`acblas`、`acblasLt`、`libcuda`（CUDA Wrapper 提供同名兼容层，但 **device 代码必须重编**）。所以：

- ✅ Python 层（186 个 .py）可以原样复用；
- ❌ 两个 `.so` 必须重建。

---

## 3. 总体架构：四处替换

```
┌──────────────────────────────────────────────────────────────┐
│ cuequivariance_ops_torch/*.py   （原样，零改动）              │
│   ├─ ctypes.CDLL(".../libcue_ops.so")  ──① 换成 PPU 重编库    │
│   └─ pybind ext (_ext/*.so)            ──① 换成 PPU 重编扩展  │
├──────────────────────────────────────────────────────────────┤
│ libcue_ops.so（重建）                                         │
│   ├─ fused_tensor_product / segmented_transpose  纯 kernel    │
│   ├─ indexed_linear  ──② cuBLAS → acBLAS                     │
│   ├─ uniform_1d JIT  ──③ NVRTC → hgrtc（+ sailify 生成串）    │
│   └─ triangle_attention/trimul ──④ cuDNN FMHA → FA-for-sail   │
└──────────────────────────────────────────────────────────────┘
```

---

## 4. 步骤 0：先在 NVIDIA 机器上留基线（半天，必做）

没有基线就没有"移植正确"的定义。

```bash
# 在一台有 GPU 的机器上（wheel 直接装）
pip install cuequivariance-ops-cu13==0.14.0 cuequivariance-ops-torch-cu13==0.14.0
python -m pytest --pyargs cuequivariance_ops_torch -q   # 若包内带测试
python tools/dump_baseline.py --out baseline/           # 本仓库提供：固定 seed 的输入/输出 .npz
```

`tools/dump_baseline.py` 覆盖：`fused_tensor_product`(11 种 mode × f32/f16/bf16)、`segmented_transpose`、`indexed_linear`(3 种权重模式)、`fused_layer_norm`、`gated_gemm`、`triangle_multiplicative_update`、`attention_pair_bias`。**把这批 .npz 连同 shape/stride 一起带进 PPU 环境**，后面每一步都用它做回归。

> 没有 NVIDIA 机器也能做：`run_uniform_1d_cpu` / `run_indexed_linear_C` 等 CPU 参考路径在 `.so` 里就有，`tools/cpu_reference.py` 直接 ctypes 调它们产出基线（无需 GPU）。精度会与 GPU 略有差异，但足以验证**索引/形状**正确性。

---

## 5. 步骤 1：源码重建 + sailify + hgcc

### 5.1 拿到源码

```bash
cd ZW810E-CUEQ-KIT/src/native
ls src/            # fused_tensor_product.cu / segmented_transpose.cu / indexed_linear.cu / uniform1d_reference.cu
ls include/        # 原 wheel 头文件（common/common.hpp, equivariance/*.hh）
```

`src/native` 的导出符号与 `libcue_ops.so` **逐字一致**（mangled name 见 `decomp/inventory/symbols.txt`），所以 Python 的 ctypes 调用不需要改一行。

### 5.2 sailify + 编译

```bash
export PPU_SDK=/usr/local/PPU_SDK          # CHECK-SDK: 你的安装路径
bash src/port/scripts/build_ppu.sh
# 内部等价于：
#   sailify --in src/native --out build/sailified        # CUDA → SAIL 源码
#   hgcc -shared -fPIC --gpu-architecture=ppu_10 \       # CHECK-SDK: 810E 对应 ppu_10? 以 ppu-smi 为准
#        -I$PPU_SDK/include -Ibuild/sailified/include \
#        build/sailified/**/*.cu -o libcue_ops.so \
#        -L$PPU_SDK/lib -lacblas -lacblasLt -lhgrtc -lhggcrt1
```

CMake 用户直接用 `src/port/cmake/ppu-toolchain.cmake`：

```bash
cmake -B build -DCMAKE_TOOLCHAIN_FILE=src/port/cmake/ppu-toolchain.cmake \
      -DPORT_BACKEND=generic -DKC_ENABLE_TENSOR_CORE=OFF ..
```

### 5.3 源码里的 PPU 注意事项（已在 `src/port/kc_port.h` 处理）

| 原代码写法 | PPU 上的处理 |
|---|---|
| `createpolicy.fractional.L2::evict_last` / `ld.global.L2::cache_hint`（原库大量使用，见 PTX） | inline PTX 里的 eviction policy **被忽略但可编译**；`kc_port.h` 提供 `KC_LDG_HINT()` 空实现 |
| `__builtin_assume` / `__builtin_expect` | 保留；`hgcc` 有 `__builtin_assume_uniform()` 扩展可用 |
| `warpSize` 假设 32 | 保留 32 假设（PPU warp 语义按 CUDA 兼容层），但**用 `KC_WARP` 宏**；若 SDK 报 mismatch 只改一处 |
| `cuda::std::` / `cub::` | 原库自带 CUB 11 个 kernel（`decomp/inventory` 有清单）；PPU 上优先用 `acSPARSE`/自写 scan，避免依赖 CUB 版本 |
| `__nv_bfloat16` / `__half` | PPU 支持；但**累加一律显式 float**（原库也是这么做的：模板参数 `MathT=float`） |
| `cudaLaunchKernelExC` / graph | CUDA Wrapper 支持；`cudaLaunchAttributeLaunchCompletionEvent` 也支持 |

### 5.4 三个必须保留的行为（否则数值对不上）

1. **输出先清零、kernel 只累加**。PTX 是 `ld.global → fma.rn → st.global`，没有 store-only 路径；原库靠调用方 `zero_()` 保证。移植版若改成覆盖写，bwd 的多 path 累加会错。
2. **反向是原子加，且精度 = 存储精度**（f16/bf16 的 `noftz` 变体）。原库的反向本身带舍入；移植时若用 fp32 累加会更准，但对不齐 baseline —— 验收按“统计等价”而非 bit-exact。
3. **`b` 操作数按收缩维 stride 访问，`a` 连续**。重建时不要假设两者都连续，否则 `Li8` 向量化会读错。

### 5.5 编译期自检

```bash
bash tests/compile_check.sh     # NVIDIA 侧先过一遍（sm_80/sm_90 PTX），保证源码本身没问题
# PPU 侧：
hgcc -ptx?  ← 不存在。PPU 无 PTX 阶段，改用 hgobjdump 看 device 段
hgobjdump -sass libcue_ops.so | head
```

---

## 6. 步骤 2：`indexed_linear`：cuBLAS → acBLAS

原实现（`equivariance/indexed_linear.hh` + 导出符号 `run_indexed_linear_B/C`）本质是：

```
out[p, :, :] = alpha * A[p, :, :] @ W[idx[p], :, :] (+ beta * C)
```

- `kUVV`（权重共享/Batched/Indexed 三种）、`kUUV`（GEMV 形态）；
- 权重索引在 device 上（`int const*`），所以不能简单上 `torch.matmul`。

迁移做法（`src/native/src/indexed_linear.cu` 已给）：

| 子情形 | PPU 实现 |
|---|---|
| `WeightSharedModeT::kShared` | 单次 `acblasSgemmStridedBatched` |
| `kBatched` | 同上，batch = P |
| `kIndexed` | 先 `gather` 权重到连续缓冲（或直接用 `acblasGemmBatchedEx` + 指针数组），再一次 batched GEMM |
| `kUVV` 的 GEMV 模式 | ⚠️ acBLAS **Gemv 仅支持 host 指针** → 走 `acblasSgemm` with n=1，或自写 GEMV kernel |

**精度陷阱（必须写进 CI）**：acBLAS 的 FP32 GEMM 默认开 tensor core，结果与 FP32 FMA 不完全一致（官方文档明确说 `matrixMulCUBLAS` 示例会因此失败）。需要 bit 级对齐时：

```bash
export PPU_FP32_TENSOR_OVERRIDE=0
```

---

## 7. 步骤 3：`uniform_1d`：NVRTC → hgrtc（这是最容易被忽略的一环）

原库**大量算子是运行时生成的**：`compile_uniform_1d_cuda(...)` 拿一段拼好的 CUDA 源码字符串，用 NVRTC 编译、`cuModuleLoad` 加载、`execute_uniform_1d_cuda(handle, batch, ...)` 执行。所以：

- `.so` 里找不到这些 kernel（PTX 只有 998 个 kernel 符号，而实际算子实例是"每 shape 一份"）；
- 想 port，**必须把生成器一起 port**，否则模型换一个隐维度就直接 JIT 失败。

两个办法，建议都做：

**A. 短期：hgrtc 直接替换**
```
nvrtcCreateProgram → hgrtcCreateProgram
nvrtcCompileProgram(..., "--gpu-architecture=compute_90") → hgrtcCompileProgram(..., "--gpu-architecture=ppu_10")
cuModuleLoadData → hgModuleLoadData
```
注意：hgrtc **没有 PTX 语义**，`-ptx` 参数要去掉；生成的源码要先过 `sailify`（`src/codegen/uniform1d_codegen.py --emit sail` 直接产 SAIL 风格源码，省一次转换）。

**B. 长期：AOT 预编译**
模型结构固定 ⇒ 所有 `(dtype, extents, path 数, batch)` 组合在 warmup 阶段就能枚举完。用 `tools/capture_uniform1d.py`（在 NVIDIA 机器上拦 NVRTC，导出真实生成源码，见 §9）拿到**原厂生成源码全集**，在 PPU 上一次性 `hgcc` 编成 fatbin，运行时只做 `execute`。这样连 hgrtc 都不依赖，启动更快。

`src/codegen/uniform1d_codegen.py` 的契约（与 `equivariance/uniform1d/api.hh` 对齐）：

```python
gen = Uniform1DCodegen(
    name="tp_u2v1w0", math_dtype="f32", operand_extent=8,
    num_inputs=3, num_outputs=1, num_index=2,
    buffer_dim=[SCALAR, ONE_D], buffer_num_segments=[...],
    batch_dim=[[BATCHED, SHARED], [INDEXED, BATCHED], ...],
    index_configuration=[...], index_extent=[...],
    dtypes=["f32","f32","f32"], operations=[...],
    num_paths=[...], path_indices_start=[...], path_coefficients_start=[...],
    path_indices=[...], path_coefficients=[...], batch_sizes=[...])
src = gen.emit("cuda")     # 或 "sail"
```

---

## 8. 步骤 4：attention / trimul：cuDNN FMHA → FlashAttention-for-sail

`libcue_ops.so` 里 **443/998 个 kernel 是 `cudnn_fmha::*`**（含 sm100/sm107/sm120 专用实现）。这些是 cuDNN 内部 kernel，反编译价值低、重建成本高。

| 原算子 | 依赖 | PPU 替代 |
|---|---|---|
| `triangle_attention` / `attention_pair_bias`（前向+反向） | cuDNN FMHA（`run_fmha*`）+ 自定义 `zero_invalid_triangle_attention_rows_sm100` | **FlashAttention-for-sail**（PPU 已移植 2.4.2–2.8.2）+ 自己的 triangle mask epilogue |
| `triangle_multiplicative_update`（trimul） | 自研 sm90/sm100 kernel + CuTe DSL Python | 先用 `src/torch_fallback` 跑通，再用 Triton-for-sail 重写外层（内层仍是 GEMM → acBLAS） |
| `kf_trimul`（sm100/sm103 推理专用） | 专用 cubin + manifest（`cubin_manifests/*.json`） | 只能重写；manifest 里记录了每 shape 的 cubin 哈希，可作为"原厂行为"参照 |

⚠️ acDNN 的 `MultiHeadAttn` **只支持前向**，所以反向必须走 FA-for-sail 或自写。

---

## 9. 反编译工具：把 JIT 源码也抓下来

`tools/nvrtc_capture.c` 是一个 `LD_PRELOAD` 钩子：拦 `nvrtcCreateProgram`，把每一份运行时生成的 CUDA 源码落盘。

```bash
# NVIDIA 机器上
LD_PRELOAD=./tools/nvrtc_capture.so NVRTC_DUMP_DIR=./captured \
python -c "import cuequivariance_ops_torch as t; ..."   # 跑你的模型/测试
ls captured | head    # 每 shape 一份 .cu，就是原厂 JIT 源码
```

这是整套反编译里**性价比最高的一步**：`uniform_1d` 的生成逻辑不用猜，直接拿原厂输出当 golden。

---

## 10. Kernel 分级：先搬什么

| 优先级 | 家族 | 数量 | 难度 | 做法 |
|---|---|---|---|---|
| **P0** | `fused_tensor_product_fwd/bwd/bwd_bwd`（fallback） | 165 | ★ | 纯 FMA + 路径循环，`src/native` 已逐行还原；先保证正确性 |
| **P0** | `segmented_transpose` | 34 | ★ | 访存型，直接重写 |
| **P0** | `uniform_1d` JIT | ∞（运行时） | ★★ | §7，生成器 port + AOT 缓存 |
| **P1** | `fused_tensor_product_*`（优化版，含 shared-mem 分块/向量化） | 330 | ★★ | 从 fallback 版演进；用 Asight Compute 对着原 PTX 的 tiling 参数调 |
| **P1** | `indexed_linear` | 0（调 cuBLAS） | ★★ | §6 |
| **P2** | `triangle_mxfp8_einsum_cutlass` | 1 | ★★★ | PPU 有 cutlass 3.x 移植版；FP8 要确认 PPU 是否支持 e4m3 |
| **P2** | attention / trimul / kf_trimul | 441+ | ★★★ | §8，能用库就用库 |
| **P3** | CUB 内嵌 kernel（scan/sort） | 11 | ★ | 直接用 PPU 库或重写；只在 `indexed_linear` 的 workspace 计算里用到 |

**里程碑**：P0 全绿 = 语义通了（MACE/NeQuIP 小模型能跑通前反向）；P1 全绿 = 性能可用；P2 决定 Transformer 类模型。

---

## 11. 数值/语义风险清单（逐条可验证）

| # | 风险 | 触发条件 | 检查方法 | 处置 |
|---|---|---|---|---|
| 1 | FP32 GEMM 走 tensor core | 任何 `indexed_linear` | 与基线比 `allclose(1e-6)` | `PPU_FP32_TENSOR_OVERRIDE=0` |
| 2 | half/bf16 累加顺序变化 | tensor product | 相对误差 < 5e-3 | 显式 fp32 累加器（原库同） |
| 3 | inline PTX 被忽略 | L2 eviction hint | 无功能影响 | 忽略 |
| 4 | PTX 8.7+ 指令 | 若照抄 sm_100 路径（tcgen05/TMA） | 运行时报错 | 编译期 `KC_ARCH_SM80=1` 走保守路径 |
| 5 | 128-bit atomic 不支持 | 若自写 reduction | 运行时错 | 用 32/64-bit 或 CAS 循环 |
| 6 | Dynamic Parallelism | 原库未用 | — | 保持不用 |
| 7 | `-gencode` / `-Xcudafe` 被 hgcc 拒绝 | 构建脚本 | 编译报错 | 用 `--gpu-architecture=`；丢弃这两个 flag |
| 8 | PyTorch 版本差异 | `_triton_op_compat.py` 有兼容层 | 导入即知 | 用 PyTorch-for-sail 对应版本 |
| 9 | `per-channel` 量化 epilogue | 不在 ops 包内 | — | 与本包无关 |
| 10 | **输出是累加而不是覆盖**（`ld→fma→st`），kernel 不幂等 | 所有 tensor-product kernel | 重复调用两次看是否翻倍 | 调用方必须先 `zero_()`；移植版保留该语义 |
| 11 | 反向用**存储精度原子加**：`atom.global.add.f16/bf16.noftz`，部分 fallback 退化成 `ATOM.E.CAS` 自旋 | 所有 bwd/bwd_bwd | 看 `decomp/inventory/kernels.csv` 的 tags | PPU 上先查是否支持 f16/bf16 atomicAdd；不支持则 fp32 staging + 期末转换（结果更准，但不再 bit-exact） |
| 12 | `segmented_transpose` 硬编码 128 线程 + 16 B 向量 + shared memory 分块（每迭代 512 B/线程） | layout 转换 | 行宽不整除 16 B 时行为 | 保留 `align16` 行填充；PPU 上先写标量版对齐数值，再做向量化 |

---

## 12. 验收矩阵（建议直接进 CI）

| 层级 | 内容 | 通过标准 |
|---|---|---|
| L1 编译 | `tests/compile_check.sh`（NVIDIA sm_80/90）+ `build_ppu.sh`（PPU） | 零 error；warnings 记录在案 |
| L2 索引 | `tests/run_generator_tests.py`（纯 Python，暴力对照） | 全 shape 一致 |
| L3 数值 | 对 §4 的 `baseline/*.npz` 逐算子比对 | fp32 1e-4；fp64 1e-10；fp16/bf16 5e-3 |
| L4 反向 | `torch.autograd.gradcheck`（fp64，小 shape） | 通过 |
| L5 端到端 | MACE / NeQuIP 单 batch 训练 10 step | loss 曲线与基线偏差 < 1e-3 相对 |
| L6 性能 | Asight Compute 采集热点 | P0 算子 ≥ 原库 30%，P1 ≥ 60%（首版目标） |

---

## 13. 排期建议（1 人）

| 周 | 工作 |
|---|---|
| W1 | 步骤 0 基线 + 步骤 1 编译通 + segmented_transpose/tensor product fallback 数值对齐 |
| W2 | uniform_1d 生成器 port（hgrtc 或 AOT）+ 全算子 L3 绿 |
| W3 | indexed_linear→acBLAS；attention 换 FA-for-sail；端到端 L5 |
| W4 | 性能（P1 优化版 kernel、tiling、向量化）；稳定性 |

---

## 14. 明确的未知（需要你在 PPU 机器上确认）

1. `--gpu-architecture` 对 810E 的取值（`ppu_10`？`ppu_15`？）→ `ppu-smi` / `PPU_SDK/release.yaml` 里有。
2. `sailify` 对 **模板 + `__restrict__` + `#pragma unroll` + lambda** 的覆盖度 → 先拿 `src/native` 跑一遍，报错处我们已预留 `KC_*` 宏。
3. hgrtc 是否支持"从源码字符串直接编"（NVRTC 的 `nvrtcCreateProgram` 等价物）→ 若不支持，只能走 AOT（§7B）。
4. acBLAS 是否支持 `GemmBatchedEx` 的指针数组模式 → 若不支持，gather 权重后再 GEMM（多一次显存往返）。
5. PPU 上 `warpSize` 与 `__shfl_sync` 语义是否与 CUDA 完全一致 → 影响 `segmented_transpose` 的 warp 级 transpose。
