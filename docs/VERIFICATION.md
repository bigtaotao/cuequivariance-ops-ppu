# 验证记录（可复跑）

所有结论都对应可执行命令。环境：无 GPU 的 Linux x64，CUDA 13.5（pip 版），torch 2.6.0+cpu。

---

## 1. 反编译产物自洽性

```bash
python3 tools/kernel_inventory.py --ptx decomp/ptx --sass decomp/inventory/sass.tsv \
        --out decomp/inventory/kernels
```

| 指标 | 结果 |
|---|---|
| PTX entry 总数 | 2,228 |
| 唯一 kernel 符号 | 998 |
| 按 kernel 拆分的 `.ptx` 文件 | 2,225（3 个重名 entry 合并） |
| sm_90 SASS 函数 | 590 |
| sm_100 SASS 函数 | 639 |
| `cuobjdump -res-usage` 记录 | 6,313 |

→ 见 `decomp/inventory/kernels.csv`（998 行 × 28 列）。

## 2. 重建源码能否编译

```bash
bash tests/compile_check.sh          # 对 sm_80 与 sm_90 各出一遍 PTX
```

| 文件 | 结果 | 生成 kernel 数 | 原库对应家族 |
|---|---|---|---|
| `fused_tensor_product.cu` | OK | **165** | 165（fallback fwd/bwd/bwd_bwd：55×3）✅ |
| `segmented_transpose.cu` | OK | **34** | 34（26 + 8）✅ |
| `indexed_linear.cu` | OK | 1 | 1 ✅ |
| `uniform1d_reference.cu` | OK | 0（host 参考实现） | — |

`summary: 8 target(s) OK, 0 target(s) FAILED`（`tests/compile.log`）。

**kernel 数量与原库逐一相等**，这是"重建覆盖了正确实例集"的最直接证据。

## 3. ABI 一致性

```bash
bash tests/compile_check.sh    # 末尾带 ABI check
```

| 检查 | 结果 |
|---|---|
| `segmented_transpose` kernel entry 的 mangled name 集合 | **34/34 与原 fatbin 符号表逐字节相同** |
| host wrapper 模板实例（`.dynsym`） | **4/4 相同**（均为 WEAK） |
| 共享库构建 | `build/native/libcue_ops_port.so`（5.3 MB）+ `cue_ops_port_link_test` |

## 4. 纯 PyTorch 回退后端的数值正确性

```bash
/home/lyt/work/cueq/venv2/bin/python tests/test_torch_fallback.py | tee tests/test_torch_fallback.log
```

| 指标 | 结果 |
|---|---|
| 检查项 | **308** |
| 通过 | **308** |
| 失败 | **0** |
| 覆盖 | 13 种 mode 的前向（3 个独立 oracle）+ 解析反向 + `gradcheck`；segmented_transpose 双向；indexed_linear 三种权重模式 + 6 种 subscript；layer_norm 13 种 layout；gated dual GEMM 前反向（含 `grad_mask`）；trimul 出入方向 × mask × gate；attention_pair_bias；triangle_attention（mask/scale/aux/kv_lengths）；fp16/bf16；3-D batch |
| 精度 | fp64 `1e-10`、fp32 `1e-4` |

oracle 三路独立：按 mode 字符串逐 path 的 torch 循环、独立 numpy 循环、上游 `primitive_compute_last_operand`。

## 5. uniform_1d 生成器

```bash
python3 src/codegen/uniform1d_codegen.py /tmp/demo.cu     # 能生成可读 CUDA
python3 tests/run_generator_tests.py                     # 生成器索引数学 vs 暴力实现
```

| 检查 | 结果 |
|---|---|
| 11 个构造用例（shared-only / all-batched / indexed / mixed / 多算子 / scalar / 零 path / 双 batch 轴 / fp16 / int64 index） | 全部 `max|err| = 0.000e+00`（与暴力实现、C++ 参考解释器、host 执行三方一致） |
| 生成 kernel 的 host 执行（含 nvcc 编译） | 10 个 kernel 实际执行，`max|diff| = 1.07e-07` |
| 参数校验 | 6 个负例 + 1 个正例全过 |
| 后端 | `generic` 与 `zw810e` 两种 emitter 均可生成且可编译 |
| 结果 | **PASS** |

## 6. 未验证的部分（诚实清单）

- 没有 GPU，**重建 kernel 未在真机上执行**；数值行为由 `tests/tp_cpu_conformance.cpp`（CPU 参考）与纯 torch 后端间接保证。
- `cudnn_fmha` 443 个 kernel 未重建（有意为之，用 FlashAttention-for-sail 替换）。
- 优化版（fast path）TP kernel 未重建，只重建了 fallback；二者语义相同、性能不同。
- PPU 侧命令（`sailify`/`hgcc` 参数）未在真武机器上跑过，全部标了 `# CHECK-SDK`。

## 7. 设备端一致性测试（供 PPU 机器执行）

新增 `PPU-CHECK/tests/tp_gpu_conformance.cu`：在设备上跑 11 种 `ConnectionModeT` 的前向、
`batch=3 && shared=false` 的批索引路径、以及 `kUVW/kUUW/kUVUV` 的反向，与同一份重建代码的
CPU 参考路径逐元素比较；kUVW 另加一个**手写公式**锚点（独立于下标代数实现）。

本地已用 nvcc 13.5 对 `sm_80` 编译通过（无 GPU，故未执行）：

```
nvcc -std=c++17 -O2 -arch=sm_80 --expt-relaxed-constexpr \
     -I src/native/include -I src/native/src \
     PPU-CHECK/tests/tp_gpu_conformance.cu src/native/src/fused_tensor_product.cu \
     -o /tmp/tp_gpu_conf        # OK, 4.7 MB
```

真机执行与判定标准见 `PPU-CHECK/RUNBOOK.md`。

## 8. ABI 覆盖率（重建库 vs 原库）

`src/port/scripts/abi_smoke.py` 对本地构建的 `libcue_ops_port.so`：

```
symbols: found 34/108   missing 0 critical + 74 optional
```

- **critical = 0**：Python 层按名字直接 `getattr` 的符号全部存在；
- 74 个 optional 里 65 个是 `cudnn_fmha::*`（有意不重建），9 个是 `std::vector<BatchDimension>`
  的弱模板实例（Python 不会按名调用）。
