# cuEquivariance 0.14.0 → 真武 810E（ZW810E）移植工具包

> 输入：两个**只有 wheel、没有源码**的闭源包  
> `cuequivariance-ops-cu13==0.14.0`（152 MB `libcue_ops.so`，含全部 CUDA kernel）  
> `cuequivariance-ops-torch-cu13==0.14.0`（184 MB pybind 扩展，含 Python 编排层）  
> 输出：可编译的 CUDA C++ 源码骨架 + 每个 kernel 的 PTX/SASS 反汇编 + 纯 PyTorch 等价实现 + 真武 810E（T-Head SAIL）迁移方案。

---

## 0. 先读这三段（结论）

1. **ops 包确实是闭源的**：wheel 里只有 `libcue_ops.so` + 头文件，Python 侧 `LicenseRef-NvidiaProprietary`。官方 GitHub `NVIDIA/cuEquivariance` 的 v0.14.0 tag **不含** `cuequivariance_ops` 的 C++/CUDA 源码 —— 所以反编译是唯一路径，本包就是对它的完整还原。
2. **反编译的结果比预期好**：`libcue_ops.so` 的 `.nv_fatbin` 里带着 **sm_100/120/121a 的完整 PTX**（133 MB，998 个 kernel），PTX 是接近源码的可读中间表示；sm_90 的 SASS 也完整（590 个函数）。核心算子 `fused_tensor_product_fwd_fallback` 只有 **245 行 PTX**，我们已逐行还原成 CUDA C++。
3. **迁移真武 810E 不是"重写"，是"四处替换"**：PPU 的 `hgcc` 编译器**源码级兼容 CUDA C/C++**，但不吃 CUDA 源码原文（要先过 `sailify` 转换）、不产出 PTX、部分 inline PTX 受限。因此移植 = ①源码重建 ②cuBLAS→acBLAS ③NVRTC→hgrtc ④cuDNN FMHA→FlashAttention-for-sail。详见 [`docs/MIGRATION-ZW810E.md`](docs/MIGRATION-ZW810E.md)。

---

## 1. 目录结构

```
ZW810E-CUEQ-KIT/
├── START-HERE.md                   ← 拿到包先看这个（PPU 三步走）
├── README.md                       ← 本文件（整体说明 + 事实卡 + 验证结果）
├── PPU-CHECK/                      ★ 上机检测：RUNBOOK / CHECKLIST / 一键脚本 / 设备端一致性测试
├── docs/
│   ├── MIGRATION-ZW810E.md         ★ 迁移总方案（先读这个）
│   ├── VERIFICATION.md             ★ 已完成的验证记录（可复核）
│   ├── REVERSE-ENGINEERING.md      ★ 反编译方法、证据链、可复现命令、边界
│   ├── KERNEL-INVENTORY.md         ★ 998 个 kernel 的清单/资源/家族分类（1038 行）
│   ├── INSTANTIATION-MATRIX.md     ★ 模板实例化矩阵（编译爆炸规模、mode 整数陷阱）
│   ├── PORTING-COOKBOOK.md         ★ 按模型结构选路线（含 method="naive" 零 kernel 应急开关）
│   ├── API-SURFACE.md              ★ libcue_ops.so 导出的 109 个符号 ↔ 头文件 ↔ Python 调用点
│   ├── OPS-SEMANTICS.md            ★ 每个公开算子的数学定义、形状、dtype、后端选择
│   ├── UNIFORM1D-CODEGEN.md        ★ 运行时 CUDA 代码生成器（JIT）逆向
│   ├── DRIVER-MAP.md               ★ python → ctypes → C 符号 → kernel 家族 → 可移植性判定
│   └── PORTABLE-FALLBACK.md        ★ 纯 PyTorch 回退后端覆盖范围与接线方法
├── src/
│   ├── upstream-0.14.0/            官方 v0.14.0 源码（Python 层，供交叉验证）
│   ├── native/                     ★ 重建的 CUDA C++（可编译，按原符号导出）
│   ├── codegen/                    ★ uniform_1d JIT 生成器（Python，后端可换）
│   ├── torch_fallback/             ★ 纯 PyTorch 等价实现（任何 device 可跑）
│   └── port/                       真武适配层：kc_port.h / ppu_compat.h / CMake toolchain / 构建脚本
├── decomp/
│   ├── ptx/                        按 kernel 拆分的 PTX（sm_100/120/121a）
│   ├── sass/                       sm_90 / sm_100 SASS 摘要与关键片段
│   ├── inventory/                  kernels.csv / kernels.json
│   └── WHEELS.sha256               原始 wheel 校验和
├── tools/                          split_ptx.py / sass_report.py / kernel_inventory.py / nvrtc_capture
└── tests/                          生成器一致性测试、编译检查、torch 回退数值测试
```

---

## 2. 五分钟上手

```bash
cd ZW810E-CUEQ-KIT

# (1) 看规模与家族分布
column -s, -t decomp/inventory/kernels.csv | head

# (2) 编译重建出的 CUDA 源码（需要 CUDA 13 toolkit；本机用的是 pip 版 nvcc）
export CUDA_HOME=/home/linuxbrew/.linuxbrew/lib/python3.15/site-packages/nvidia/cu13
export PATH=$CUDA_HOME/bin:$PATH
bash tests/compile_check.sh          # 对 sm_80 / sm_90 各出一次 PTX，验证源码自洽

# (3) 跑 uniform_1d 生成器一致性测试（纯 Python，无需 GPU）
python3 tests/run_generator_tests.py

# (4) 跑纯 PyTorch 回退后端的数值测试（需要 torch，CPU 即可）
python3 tests/test_torch_fallback.py
```

到真武机器上（有 `PPU_SDK` / `hgcc`）后：

```bash
export PPU_SDK=/usr/local/PPU_SDK
bash src/port/scripts/build_ppu.sh          # sailify → hgcc → libcue_ops.so
python3 src/port/scripts/abi_smoke.py build/out/libcue_ops.so   # 校验 109 个导出符号
```

---

## 3. 事实卡（可核查）

| 项目 | 值 |
|---|---|
| ops wheel | `cuequivariance_ops_cu13-0.14.0-py3-none-manylinux_2_24_x86_64.whl` |
| ops sha256 | `ac5b0394d71200874667fa0273e3da3acdec2f019de9489c1fff1ba583ffe0d8` |
| torch wheel | `cuequivariance_ops_torch_cu13-0.14.0-cp313-cp313-manylinux_2_27_x86_64.whl` |
| torch sha256 | `d39ee13a1205574df7882c5abdf815f9a12bc5f43e8191f1e0123145820506cf` |
| `libcue_ops.so` | 152,160,200 B，ELF x86-64，**stripped**，`.nv_fatbin` 段，导出 109 个动态符号 |
| 依赖 | `libnvrtc.so.13`、`libcublas.so.13`、`libcublasLt.so.13`、`libcuda.so.1` |
| pybind 扩展 | 184,439,680 B，仅导出 `PyInit_cuequivariance_ops_torch_ext`（+ 一个 `all`） |
| 嵌入架构 | cubin：sm_75/80/86/89/90/100/103/107/120/121a；PTX：sm_100/120/121a |
| kernel 数量 | PTX 里 2,228 个 entry、**998 个唯一 kernel 符号**（sm_100 基线 590 个符号 + 409 个仅存于 `*f`/`sm_107a` 切片的 arch-conditional kernel）；sm_90 SASS 590 个函数 |
| 家族分布 | cudnn_fmha 443；fused_tensor_product 优化版 330（fwd/bwd/bwd_bwd 各 110）；fallback 版 165；segmented_transpose 34；index_grouping 11；CUB 11；indexed_linear 1；triangle_mxfp8 1；杂项 2 |
| 运行时 JIT | `uniform_1d` 走 NVRTC **运行时生成 CUDA 源码**并编译（这解释了为什么 .so 里找不到这些 kernel） |
| GEMM | 不自己实现，调用 cuBLAS（所以 SASS 里 tensor-core 指令极少：HMMA.16816 ×2048、HMMA.1688 ×224） |
| 许可证 | `LicenseRef-NvidiaProprietary`（ops 包） |

---

## 4. 三条路线，按你的时间预算选

| 路线 | 工作内容 | 适用 | 风险 |
|---|---|---|---|
| **A. 源码重编译（推荐主线）** | 用 `src/native/` + `src/codegen/`，`sailify` 后用 `hgcc` 编成 `libcue_ops.so`，Python 层零改动 | 要性能、要长期维护 | 需处理 inline PTX/NVRTC/cuDNN 三处差异 |
| **B. 纯 PyTorch 回退** | `src/torch_fallback/` 直接替换算子实现，先跑通正确性 | 两周内要出结果、模型侧可改 | 性能差 2–10×，注意 fp32 累加 |
| **C. Triton / CuTe 重写** | wheel 里已带 14 个 Triton kernel 源码 + 多个 CuTe-DSL Python kernel；`triton-for-sail` 支持 3.5/3.6 | 只关心少数热点算子 | CuTe-DSL 依赖 CUTLASS 后端，需确认 PPU 版 cutlass3.x 是否带 Python DSL |

**建议**：B 先做正确性基线（1 天）→ A 做主线（1–2 周）→ 只对 attention/trimul 用 C（FlashAttention-for-sail 已有 PPU 版）。

---

## 5. 这个包的边界（别踩）

- 重建源码是**行为等价**，不是 bit-exact：浮点求和顺序、`__half` 累计顺序可能不同。判定标准见 `tests/`（fp32 1e-4 / fp64 1e-10；half/bf16 用 fp32 累加后 5e-3）。
- `cudnn_fmha` 的 441 个 kernel **没有重建**（那是 cuDNN 内部实现），走 FlashAttention-for-sail 替换。
- `uniform_1d` 生成器给的是**语义等价**实现 + PTX 结构对照，不保证生成代码逐指令一致。
- PPU 侧命令（`sailify`、`hgcc` 参数）来自 T-Head 公开文档与 SGLang 平台适配 PR，**具体以你机器上的 SDK 文档为准**；`src/port/scripts/` 里所有不确定的地方都标了 `# CHECK-SDK`。

---

## 6. 验证结果（摘要，详见 [`docs/VERIFICATION.md`](docs/VERIFICATION.md)）

| 项目 | 结果 |
|---|---|
| 反编译覆盖 | 2,228 个 PTX body / **998 个唯一 kernel**，全部拆分为单文件并统计资源 |
| 重建源码编译 | `sm_80` 与 `sm_90` 双架构 **8/8 目标 OK**（`tests/compile.log`） |
| 重建 kernel 数 | `fused_tensor_product` **165 个** = 原库 165；`segmented_transpose` **34 个** = 原库 34（逐一相等） |
| ABI | `segmented_transpose` 34 个 kernel 符号 mangled name **逐字节相同**；host wrapper 4/4 相同 |
| 纯 torch 后端 | **308/308 检查通过**（13 种 mode 前向/反向/gradcheck、fp16/bf16、13 种 layer-norm layout…） |
| uniform_1d 生成器 | **PASS**：11 个用例误差 0，生成的 10 个 kernel 在 host 执行 `max|diff|=1.07e-07` |
| 未验证 | 无 GPU，重建 kernel 未在真机跑过；`cudnn_fmha` 443 个未重建（有意）；PPU 侧命令待你机器确认 |
