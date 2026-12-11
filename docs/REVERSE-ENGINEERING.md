# 反编译方法与证据链

目标：从 `cuequivariance-ops-cu13==0.14.0` / `cuequivariance-ops-torch-cu13==0.14.0` 两个**闭源 wheel** 出发，得到可用于移植的源码或等价物。

先给结论：**这个库对反编译非常"友好"** —— 它把完整 PTX 打包在 `.nv_fatbin` 里，而且核心算子是纯 FMA 循环，不是 tensor-core 魔法。真正困难的部分（运行时 JIT 生成 + cuDNN FMHA）有另外的取巧办法（§6、§7）。

---

## 1. 制品清单

| 文件 | 大小 | 说明 |
|---|---|---|
| `cuequivariance_ops/lib/libcue_ops.so` | 152,160,200 B | 全部自研 kernel + JIT + host 调度；**stripped** |
| `cuequivariance_ops_torch/_ext/cuequivariance_ops_torch_ext…so` | 184,439,680 B | pybind11 扩展；只导出 `PyInit_…` |
| `cuequivariance_ops/equivariance/*.hh/.cuh/.h` | 2,897 行 | 官方 C++ API（**是源码**，直接可用） |
| `cuequivariance_ops_torch/*.py` | 186 个文件 | Python 编排层（**是源码**） |
| `cuequivariance_ops/triton/*.py` | 14 个文件 | Triton 实现（**是源码**） |

> 所以"没有源码"严格说是"**没有 CUDA 源码**"；头文件 + Python + Triton 都是全的，这给反编译提供了强约束（签名、shape、语义都能对上）。

---

## 2. 工具链（全部可 pip 安装，无需 4 GB 的 CUDA Toolkit）

```bash
pip install nvidia-cuda-cuobjdump nvidia-cuda-nvdisasm nvidia-cuda-nvcc nvidia-cuda-runtime nvidia-cuda-cccl
export CUDA_HOME=/home/linuxbrew/.linuxbrew/lib/python3.15/site-packages/nvidia/cu13
export PATH=$CUDA_HOME/bin:$PATH
cuobjdump --version   # 13.5.76
```

`nvcc` 只用来编译我们重建的源码做自检（`-ptx -arch=sm_80/90`），不需要 GPU。

---

## 3. 第一步：符号与 ELF 结构

`libcue_ops.so` 被 strip 过（无 `.symtab`），但 `.dynsym` 保留了 **109 个导出符号**：

```bash
nm -D --defined-only libcue_ops.so | c++filt | sort
```

按命名空间分组（完整清单见 `decomp/inventory/symbols.txt`）：

| 命名空间 | 代表符号 | 含义 |
|---|---|---|
| `kernelcatcher::tensor_product` | `fused_tensor_product_fwd/bwd/bwd_bwd<…>`、`segmented_transpose<T>` | 等变张量积（MACE/NeQuIP 的核心） |
| `kernelcatcher::equivariance::uniform_1d` | `compile_uniform_1d_cuda`、`execute_uniform_1d_cuda`、`run_uniform_1d_cpu` | **运行时 JIT 生成器**（§6） |
| `kernelcatcher::equivariance::indexed_linear` | `run_indexed_linear_B/C` | 带索引权重的 GEMM（调 cuBLAS） |
| `kernelcatcher::triangle_mxfp8_einsum_cutlass` | `run_forward` | CUTLASS FP8 einsum |
| `cudnn_fmha::*` | `run_fmha_sm100_for_dtype`、`should_use_sm107a_fwd`… | cuDNN 的 FMHA（441 个 kernel） |
| `kernelcatcher::gpu_utilities` | `run_sleep`、`event_elapsed` | 杂项 |

**关键推断**：`NEEDED` 只有 `libnvrtc` / `libcublas` / `libcublasLt` / `libcuda`，**没有 `libcudnn`** —— 说明 FMHA 的 device 代码是**静态编进 `.so`** 的，而 GEMM 是运行时调 cuBLAS。这两点直接决定了移植策略（§MIGRATION 的 ②④）。

---

## 4. 第二步：把 fatbin 拆出来

```bash
cuobjdump -lelf libcue_ops.so      # 20 个 cubin：sm_75/80/86/89/90/100/103/107/120/121a（各两份）
cuobjdump -lptx libcue_ops.so      # PTX 只有 sm_100 / sm_120 / sm_121a —— 133 MB
cuobjdump -ptx  libcue_ops.so > libcue_ops.ptx.all     # 998 个唯一 kernel，2,228 个 body
cuobjdump -sass -arch sm_90 libcue_ops.so > sm90.sass  # 590 个函数，212 MB
cuobjdump -sass -arch sm_100 libcue_ops.so > sm100.sass # 275 MB
```

**为什么 PTX 是金矿**：PTX 保留完整类型（`.f32/.f16/.b16`）、完整参数列表（`.param` 带 sizeof）、以及**未做寄存器分配的结构**。对纯 FMA 代码，PTX 基本就是"去掉了 for/if 语法糖的 C"。

架构覆盖也说明了一件事：

| 产物 | 架构 |
|---|---|
| cubin | sm_75, 80, 86, 89, 90, 100, 103, 107, 120, 121a |
| PTX | sm_100, sm_120, sm_121a |

→ 代码里有**多套实现**（sm80 风格 / sm90 风格 / Blackwell 风格）。**移植到 PPU 应该抄 sm_80/90 那套**（无 TMA、无 tcgen05、无 wgmma），因为 PPU 明确说 PTX 8.7+ 新指令"可能编得过但跑时报错"。

---

## 5. 第三步：PTX → CUDA C++（示范：核心前向算子）

### 5.1 这个 kernel 只有 245 行

`fused_tensor_product_fwd_fallback_kernel<float,float,float,float,float, ConnectionModeT::kUVW, 8>` 的完整 PTX 已抽到 `decomp/fwd_fallback_mode0_f32.ptx`，共 **245 行**。

### 5.2 参数布局直接读出来

```
.param .align 16 .b8 …_param_0[32],   ← fused_tensor_product_fwd_params<float…>
.param .align 16 .b8 …_param_1[32],   ← tp_info<float>
.param .align 16 .b8 …_param_2[32]    ← tp_data_sizes
```

前 20 行是 `ld.param.*`，把结构体字段偏移全部暴露了：

| 结构体 | 偏移 | 类型 | 字段 |
|---|---|---|---|
| `fwd_params` (32 B) | 0 / 8 / 16 / 24 | 4×ptr | `out, in_a, in_b, weight` |
| `tp_info<float>` (32 B) | 0 / 8 / 16 | 3×ptr | `path_csr_offsets, path_offsets_and_dims, path_cg_values` |
| | 24 / 28 | 2×i32 | `num_target_segments, num_paths` |
| `tp_data_sizes` (32 B) | 0 | i64 | `batch_size` |
| | 8 / 9 / 10 | 3×bool | `shared_a, shared_b, shared_w` |
| | 12 / 16 / 20 / 24 | 4×i32 | `stride_a, stride_b, stride_w, stride_o` |

（`common/common.hpp` 里的 `tp_info` 定义与 PTX 完全对上 —— 交叉验证通过。）

### 5.3 并行结构

```ptx
mov.u32  %r16, %ctaid.x;          // grid.x = batch(mode 0 下 A/B/W 共享方式由 shared_* 决定)
mov.u32  %r17, %tid.x;
shr.u32  %r49, %r17, 5;           // warp_id = tid / 32
setp.ge.s32 %p3, %r49, %r10;      // if (warp_id >= num_target_segments) return;
@%p3 bra $L__BB1_23;
...
add.s32 %r49, %r49, 8;            // ← 关键：stride 8
setp.lt.s32 %p21, %r49, %r10;
@%p21 bra $L__BB1_2;
```

→ **block 固定 8 个 warp（256 线程），grid = batch**；每个 warp 按 `+8` 跨步遍历 target segment。
（`KERNEL-INVENTORY.md` §6.3 把这一点标为“fallback: 8 warps hard-coded”，与这里一致。）

### 5.4 内层算法

```ptx
ld.global.L2::cache_hint.L1::evict_last.u32 %r50, [%rd25];  // path_csr_offsets[seg]
ld.global…u32 %r18, [%rd26];                                // path_csr_offsets[seg+1]
setp.ge.s32 %p4, %r50, %r18;  @%p4 bra $L__BB1_22;          // 空 segment 跳过
…
ld.global…v4.u32 {%r19,%r20,%r21,%r22}, [%rd28];            // path[8] 前 4 个 int
ld.global…v4.u32 {%r23,%r24,%r25,%r26}, [%rd29];            // path[8] 后 4 个 int
ld.global…u32 %r27, [%rd30];                                // cg[path]
```

每个 path 是 **8 个 int32**（`path_offsets_and_dims` 每 32 B 一条），语义为：

```
{a_index, b_index, w_index, out_offset,
 dim_a,  dim_b,  dim_c,  flags}
```

（具体字段含义见 `docs/UNIFORM1D-CODEGEN.md`；`src/native/src/tp_params.h` 有逐字段注释与证据行号。）

再看 lane 分工 —— 这是原作者的优化技巧，也是"为什么它是 fallback 但仍然不慢"的原因：

```ptx
mov.s32 %r28, %laneid;
and.b32 %r33, %r32, -16;      // lane & ~15
sub.s32 %r51, %r28, %r33;     // lane % 16
shr.s32 %r1,  %r32, 4;        // lane / 16  → 0 或 1
setp.ge.s32 %p5, %r51, %r25;
@%p5 bra $L__BB1_21;          // 每个 16-lane 组按 stride 16 覆盖 contracted 维
```

→ 32 个 lane 分成 **2 组 × 16**，每组独立处理一份输出（对应 `u` 维的两个分量），组内按 16 步长归约。这解释了 `Li8`（每条 path 的 8 个 int）与 `operand_extent` 的关系。

### 5.5 重建结果

`src/native/src/fused_tensor_product.cu` 里是等价 CUDA C++：保留 warp-per-target、16-lane 分组、fp32 累加、CG 系数乘加；用 `KC_LDG_HINT()` 宏替代 `createpolicy` inline PTX（PPU 上忽略该 hint）。51 个 fallback 实例（5 种 dtype × 11 种 `ConnectionModeT`）用模板 + 显式实例化覆盖。

> 优化版（`fused_tensor_product_fwd_kernel`，110 个实例）是 fallback 的分块/向量化变体，PTX 更长（~1.5–3 k 行）。策略：**先用 fallback 版保证正确，再按 PTX 里的 shared-memory tile 参数逐项加优化**，不要一开始就抄。

---

## 6. 第四步：SASS 统计（判断"要不要 tensor core"）

```bash
grep -c HMMA libcue_ops.sm90.sass     # 2048 (HMMA.16816) + 224 (HMMA.1688)
grep -c WGMMA libcue_ops.sm90.sass    # 0
```

整个 152 MB 库里（sm_90 路径）只有 **2,272 条 HMMA**，没有 WGMMA。原因：GEMM 全交给 cuBLAS 了，自研 kernel 都是逐元素/归约型。

**这对移植是极好的消息**：PPU 上不需要先解决 tensor core 映射，P0 算子用标量 FMA 就能功能对齐；性能优化放到 P1。

PTX 侧（sm_100/120/121a）则是另一套：

| 指令 | 出现次数 |
|---|---|
| `mma.sync` | 27,712 |
| `tcgen05` | 15,140 |
| `ldmatrix` | 14,448 |
| `cp.async.bulk`（TMA） | 3,243 |
| `setmaxnreg` | 724 |

→ 若照抄 sm_100 路径，PPU 很可能运行时报错（PTX 8.7+）。**编译期开关 `KC_ARCH_SM80` 强制走保守路径。**

---

## 7. 第五步：JIT 生成器（`uniform_1d`）—— 两个取巧办法

### 7.1 为什么必须单独处理

`compile_uniform_1d_cuda(...)` 的入参是一整段**运行时拼出来的 CUDA 源码**。`.so` 里因此**没有任何 uniform_1d kernel**（998 个 kernel 里一个都没有）。这也解释了为什么算子实例数随 shape 爆炸。

### 7.2 办法 A：拦 NVRTC，拿原厂源码（最强证据）

`tools/nvrtc_capture.c`：

```c
// LD_PRELOAD 钩子，拦 nvrtcCreateProgram，把 src 落盘
nvrtcResult nvrtcCreateProgram(nvrtcProgram *prog, const char *src,
                               const char *name, int n, const char **hdrs,
                               const char **incs) { dump(name, src); return real(...); }
```

在 NVIDIA 机器上跑一遍模型 warmup，`captured/` 里就是**逐 shape 的原厂生成源码**。这是整套反编译里最划算的一步：不用猜生成规则，直接拿到 golden 源码 + 可当 AOT 输入。

### 7.3 办法 B：按头文件语义重写生成器

`equivariance/uniform1d/api.hh` 的宏 `KC_UNIFORM_1D_PROBLEM_ARGUMENTS` 把 19 个参数全列出来了；`batch_dimension.hh` 甚至用注释写清了索引表达式语言：

```
kBatched: idx(i) = batch_idx_i
kShared : idx(i) = 0
kIndexed: idx(i) = idx_r[idx(i) of r]     // 递归组合
特殊规则: 指向 "primary transposed index buffer" 时短路成 tr_idx_i
```

`src/codegen/uniform1d_codegen.py` 就是照这份契约实现的生成器（含 `emit("cuda")` / `emit("sail")` 两种后端），并用 `tests/run_generator_tests.py` 与暴力实现做逐元素对照。

---

## 8. 第六步：交叉验证（防止"反编译出自洽的错误"）

四路互证，任一路对不上就回头查：

| 路 | 来源 | 验证什么 |
|---|---|---|
| 1 | `common/common.hpp`、`equivariance/*.hh` | 函数签名、`tp_info`/`tp_data_sizes` 布局、`ConnectionModeT` 枚举值 |
| 2 | PTX `.param` + `ld.param` 偏移 | 上述结构的**实际二进制布局**（编译器不会骗人） |
| 3 | `cuequivariance_torch/*.py` + `src/upstream-0.14.0` | 每个算子的 shape/dtype/语义、backend 选择逻辑 |
| 4 | `.so` 里的 `run_uniform_1d_cpu` / `run_indexed_linear_C` | **CPU 参考实现**：可直接 ctypes 调用产出 golden，无需 GPU |

第 4 路尤其重要：它让我们在**没有 GPU 的机器上**也能验证索引/形状推导是否正确。

---

## 9. 完整复现命令

```bash
# 0) 取 wheel（国内镜像，不走代理）
curl -sS https://pypi.tuna.tsinghua.edu.cn/simple/cuequivariance-ops-cu13/ | grep -o 'href="[^"]*0\.14\.0[^"]*x86_64[^"]*"'
# 见 decomp/WHEELS.sha256 校验

# 1) 解包
unzip -q cuequivariance_ops_cu13-0.14.0-*.whl -d x/ops
unzip -q cuequivariance_ops_torch_cu13-0.14.0-*.whl -d x/torch

# 2) 符号
nm -D --defined-only x/ops/cuequivariance_ops/lib/libcue_ops.so | c++filt > decomp/inventory/symbols.txt

# 3) fatbin
cuobjdump -lptx x/ops/…/libcue_ops.so
cuobjdump -ptx  x/ops/…/libcue_ops.so > decomp/libcue_ops.ptx.all
cuobjdump -sass -arch sm_90  x/ops/…/libcue_ops.so > decomp/libcue_ops.sm90.sass
cuobjdump -sass -arch sm_100 x/ops/…/libcue_ops.so > decomp/libcue_ops.sm100.sass

# 4) 拆分 + 清单
python3 tools/split_ptx.py --input decomp/libcue_ops.ptx.all --out decomp/ptx
python3 tools/sass_report.py --input decomp/libcue_ops.sm90.sass --out decomp/inventory/sass_sm90.csv
python3 tools/kernel_inventory.py --ptx decomp/ptx --sass decomp/inventory/sass_sm90.csv \
        --out decomp/inventory/kernels

# 5) 重建源码自检（无 GPU）
bash tests/compile_check.sh
```

---

## 10. 边界：哪些是"证据"，哪些是"推断"

| 内容 | 状态 |
|---|---|
| 导出符号、参数布局、`ConnectionModeT` 枚举值 | **证据**（PTX + 头文件双证） |
| kernel 家族数量、arch 覆盖、SASS 资源 | **证据**（`cuobjdump` 统计，可复现） |
| `fused_tensor_product` fallback 的算法结构 | **强证据**（245 行 PTX 逐行可读） |
| 优化版 kernel 的 tiling 细节 | **部分推断**（PTX 可读但未逐行还原） |
| `uniform_1d` 生成器的精确代码形态 | **推断**（按 `api.hh`/`batch_dimension.hh` 契约 + PTX 核对；原厂源码需 §7.2 抓取） |
| `cudnn_fmha` 441 个 kernel 的内部实现 | **未还原**（不需要：用 FA-for-sail 替换） |
| `indexed_linear` 的 cuBLAS 调用参数 | **推断**（来自头文件签名 + 导出符号；数值行为对得上即可） |

**诚实结论**：P0/P1 的算子（张量积、转置、索引 GEMM）我们已经能给出**可编译、行为等价**的源码；P2 的 attention 系是"用库替换"而不是"反编译重建"。
