# START HERE — 真武 810E 核验包

这个文件夹里是「cuEquivariance 0.14.0 反编译 + 重建源码 + 迁移方案 + 检测脚本」的**全部内容**，
不需要联网、不需要额外仓库。

## 你有 3 分钟？先跑这两条

```bash
cd <本文件夹>
bash PPU-CHECK/check_env.sh     # 只读，看环境是否符合预期
less PPU-CHECK/out/env.txt
```

## 你有 30 分钟？跑完整检测

```bash
bash PPU-CHECK/run_all.sh -a ppu_10     # 架构参数按 check_env 的结果改
cat PPU-CHECK/out/SUMMARY.txt
cat PPU-CHECK/out/tp_gpu.txt            # ← 最关键：设备端 fwd/bwd 与 CPU 参考逐元素对比
```

结束后把 `PPU-CHECK/out/ppu-check-report-*.tar.gz` 回传即可。

---

## 这个包里有什么

| 目录 | 内容 | 你要不要看 |
|---|---|---|
| `PPU-CHECK/` | **检测手册 + 一键脚本 + 预期值 + 回传模板** | ★★★ 先看这个 |
| `docs/MIGRATION-ZW810E.md` | 迁移总方案（四处替换、kernel 分级、风险、排期） | ★★★ |
| `docs/REVERSE-ENGINEERING.md` | 反编译方法与证据（PTX 逐段解读） | ★★ |
| `docs/VERIFICATION.md` | 已完成的验证记录（数字可复核） | ★★ |
| `docs/KERNEL-INVENTORY.md` | 998 个 kernel 的清单与资源 | ★ |
| `docs/OPS-SEMANTICS.md` / `UNIFORM1D-CODEGEN.md` / `API-SURFACE.md` / `DRIVER-MAP.md` | 算子语义 / JIT 生成器 / 符号表 | ★ |
| `src/native/` | **重建的 CUDA C++**（可编译，导出同名符号） | ★★★ |
| `src/codegen/` | `uniform_1d` JIT 生成器（cuda / zw810e 两种后端） | ★★ |
| `src/torch_fallback/` | 纯 PyTorch 后端（任何 device 可跑，308/308 测试通过） | ★★ 应急用 |
| `src/port/` | PPU 适配层：`kc_port.h`、CMake toolchain、`build_ppu.sh` | ★★ |
| `tests/` | 已有测试与日志（含编译检查、生成器测试、torch 测试） | ★ |
| `decomp/` | 证据：2 个 wheel、拆分后的 PTX（2,225 个文件）、SASS（xz）、符号表、inventory | 核验时查 |

## 三句话讲清它是什么

1. `cuequivariance-ops-cu13` 是**闭源 wheel**（只有 `libcue_ops.so`），但它的 PTX 完整留在 `.nv_fatbin` 里 —— 我们把它全部拆出来（998 个 kernel），并据此重建了 `fused_tensor_product` / `segmented_transpose` / `indexed_linear` 的 CUDA C++ 源码，编译出的 kernel 名字与原库**逐字节一致**。
2. 主算子**不用 tensor core**（495 个 kernel 里 MMA 数量为 0），全是 FFMA + shared memory + shfl，所以移植到 PPU 不需要模拟 tensor core。
3. PPU 的 `hgcc` 源码级兼容 CUDA C++，但**必须先过 `sailify`、且不产 PTX**；所以迁移是"源码重编 + 四个替换"（源码 / cuBLAS→acBLAS / NVRTC→hgrtc / cuDNN FMHA→FlashAttention-for-sail），细节在 `docs/MIGRATION-ZW810E.md`。

## 卡住了？

- 编译报错 → `PPU-CHECK/RUNBOOK.md` 第 3 节（按报错关键词查修法）
- 数值不对 → `PPU-CHECK/RUNBOOK.md` 第 4 节（按"哪些 mode 错"分四类）
- 想知道为什么这么改 → `docs/REVERSE-ENGINEERING.md`（每个结论都有 PTX/头文件出处）
