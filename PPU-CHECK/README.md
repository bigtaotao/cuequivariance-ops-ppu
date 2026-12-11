# PPU-CHECK — 真武 810E 检测包

```
PPU-CHECK/
├── RUNBOOK.md          ★ 逐步手册（环境→编译→ABI→设备一致性→失败分类）
├── CHECKLIST.md        ★ 打印勾选清单
├── REPORT-TEMPLATE.md  回传模板
├── expected.json       预期值（kernel 数、符号数、测试结论、已知偏差）
├── check_env.sh        只读环境采集 → out/env.txt
├── run_all.sh          一键 6 步检测 → out/SUMMARY.txt + 报告 tar.gz
├── tests/
│   └── tp_gpu_conformance.cu   ★ 设备端 fwd/bwd vs CPU 参考（11 种 mode + 多 batch）
└── out/                运行产物（日志 + 报告包）
```

## 两条命令

```bash
bash PPU-CHECK/check_env.sh
bash PPU-CHECK/run_all.sh -a ppu_10
```

## `tp_gpu_conformance` 验什么

| 组 | 内容 | 判定 |
|---|---|---|
| 1 | 11 种 `ConnectionModeT` 的前向（2 段 × 2 path，段偏移故意错开） | 与 CPU 参考逐元素比对，`max|diff| ≤ 1e-5` |
| 2 | kUVW 的手写公式锚点（独立于下标代数实现） | `≤ 1e-6` |
| 3 | `batch=3`、`shared=false` 的批索引路径 | `≤ 1e-5` |
| 4 | 反向 `dA/dB/dW`（走原子加） | `≤ 1e-4` |

CPU 参考用的是 `tp_sum_contracted`，它已被 `tests/tp_cpu_conformance.cpp` 对 11 种 mode 的**手写 einsum** 验证过 —— 所以"设备 == CPU 参考"成立即说明设备端索引/布局/launch 全对。

## 已知会在 PPU 上出现的偏差（不算失败）

见 `expected.json` 的 `known_ppu_deviations`：

1. inline PTX 的 L2 eviction hint 被忽略（`kc_port.h` 已降级为普通解引用）；
2. f16/bf16 原子加可能退化成 CAS → 反向末位不同；
3. `acBLAS` 的 FP32 GEMM 默认走 tensor core → 需要严格 FP32-FMA 时 `export PPU_FP32_TENSOR_OVERRIDE=0`。
