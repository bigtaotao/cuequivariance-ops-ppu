# 真武 810E（PPU）检测与核验手册

> 目标：在 PPU 机器上，用 **同一份源码** 完成「环境确认 → 编译 → ABI → 设备端数值一致性」四件事，
> 产生一个可回传的报告包。全程不安装系统包、不改系统配置。

预计耗时：环境正常的话 **20–40 分钟**（含 hgcc 首次编译 495 个模板实例）。

---

## 0. 把文件夹放上去

```bash
# 本地
scp -r portkit user@ppu-host:/data/
# 或者用打包好的
scp ZW810E-CUEQ-KIT.tar.gz user@ppu-host:/data/ && ssh user@ppu-host 'cd /data && tar xzf ZW810E-CUEQ-KIT.tar.gz'
```

目录里应该看到：

```
portkit/
├── START-HERE.md          ← 你所在的位置
├── docs/                  ← 11 份文档（先看 MIGRATION-ZW810E.md）
├── src/native/            ← 重建的 CUDA C++（可编译）
├── src/codegen/           ← uniform_1d JIT 生成器
├── src/torch_fallback/    ← 纯 torch 后端
├── src/port/              ← PPU 适配层 + build_ppu.sh
├── tests/                 ← 已有测试与日志
├── PPU-CHECK/             ← 本手册 + 一键脚本（新增）
└── decomp/                ← 证据：PTX/SASS/符号表/inventory/wheel
```

---

## 1. 一条命令先看全貌

```bash
cd portkit
bash PPU-CHECK/check_env.sh          # 只读；输出 PPU-CHECK/out/env.txt
less PPU-CHECK/out/env.txt
```

**必须确认这 4 件事**，任何一条不满足先停下来：

| # | 检查项 | 期望 | 不满足怎么办 |
|---|---|---|---|
| 1 | `ppu-smi -L` 能看到 810E | 列出设备 | 驱动/SDK 未装好，先找 T-Head 支持 |
| 2 | `hgcc --version` 可用 | 打印版本 | `export PPU_SDK=/usr/local/PPU_SDK`，或 source SDK 的 env 脚本 |
| 3 | `sailify` 可用 | 在 PATH 或 `$PPU_SDK/bin` | 若确实没有，脚本会退化为"直接把 .cu 交给 hgcc"（可能失败） |
| 4 | torch 里 `torch.cuda.is_available()==True` 且 warp=32 | True / 32 | 装 `pytorch-for-sail`；warp≠32 需改 `KC_WARP`（告诉我们） |

同时记下 `PPU_SDK/release.yaml` 的版本号和 `ppu-smi` 的 HGGC 版本 —— 回传报告里要有。

---

## 2. 一键跑完全部检测

```bash
cd portkit
bash PPU-CHECK/run_all.sh -a ppu_10        # 架构参数以 check_env 的结果为准
```

脚本做 6 步，每步失败也继续，最后给 `PPU-CHECK/out/SUMMARY.txt`：

| 步骤 | 做什么 | 通过标准 |
|---|---|---|
| 0 | 环境采集 | 生成 `out/env.txt` |
| 1 | wheel 校验和 | `decomp/WHEELS.sha256` 全部 OK |
| 2 | CPU 侧测试 | `uniform1d_generator` = PASS；`torch_fallback` = 308 checks / 0 failed |
| 3 | 构建 `libcue_ops.so` | `build/out/libcue_ops.so` 存在 |
| 4 | ABI | `missing 0 critical`（109 个导出符号里关键项齐全） |
| 5 | **设备端一致性** | `tp_gpu_conformance` 打印 `RESULT: PASS` |
| 6 | 汇总 + 打包 | 生成 `ppu-check-report-*.tar.gz` |

跑完看：

```bash
cat PPU-CHECK/out/SUMMARY.txt
cat PPU-CHECK/out/tp_gpu.txt      # 设备端逐项结果，这是最关键的一份
```

**回传**：`PPU-CHECK/out/ppu-check-report-*.tar.gz`。

---

## 3. 如果第 3 步（构建）失败

这是最可能出问题的一步，按日志里第一个 error 分三类：

### 3.1 `sailify` 不认某个写法

```bash
grep -n "error" PPU-CHECK/out/build_ppu.txt | head
```

常见原因和我们预留的修法：

| 报错关键词 | 原因 | 修法 |
|---|---|---|
| `constructor` / `half(...)` / `bfloat16(...)` | sailify 对构造式转换支持有限 | 已经用 `kc_to_float()/kc_from_float()` 包了一层；若仍报错，把该行改成显式函数转换 |
| `__builtin_expect` | 老版本 sailify | `-DKC_NO_BUILTIN_EXPECT=1`（或删掉 `KC_LIKELY`） |
| `__restrict__` | 个别版本不认 | `-DKC_RESTRICT=` |
| `lambda`（设备端） | sailify 对 device lambda 支持有限 | 把该 lambda 改成 `__device__` 函数或宏 |
| `-gencode`/`-Xcudafe` | hgcc 拒绝这些 flag | 我们的脚本本来就没传；若你自己加了就去掉 |

### 3.2 `hgcc` 编译我们的 kernel 失败

先只编一个文件定位：

```bash
export PPU_SDK=/usr/local/PPU_SDK
sailify --input src/native/src/segmented_transpose.cu --output /tmp/st.cpp \
        -I src/native/include -I src/native/src
$PPU_SDK/bin/hgcc -std=c++17 -O2 --gpu-architecture=ppu_10 --expt-relaxed-constexpr \
        -I src/native/include -I src/native/src -c /tmp/st.cpp -o /tmp/st.o
```

`segmented_transpose.cu` 只有 34 个 kernel、没有模板爆炸，最适合定位编译问题。
`fused_tensor_product.cu` 有 165 个实例，首次编译可能要 10–30 分钟，**别以为卡死了**。

### 3.3 模板实例太多、编译太慢

```bash
# 只编一个 mode 先验证工具链
cmake -S src/native -B build/native -DPORT_BACKEND=generic -DKC_TP_MODES="0" && cmake --build build/native -j
```

---

## 4. 如果第 5 步（设备端一致性）失败

`out/tp_gpu.txt` 会逐条打印，例如：

```
device: ...  sm_X  warp=32
== 1) fwd, batch=1, 11 modes
  [ok] fwd UVW    batched=0  max|diff|=3.2e-08
  [XX] fwd 1VW    batched=0  max|diff|=1.7e-01
```

按这个顺序判断：

1. **只有个别 mode 错** → 该 mode 的 subscript 表/偏移解码错。把 `out/tp_gpu.txt` 发我，我按 mode 修 `tp_mode_table.h`。
2. **全部 mode 都错、且量级很大** → launch 几何或参数布局问题。先看 `device:` 行的 `warp=` 是否 32；再看 `max|diff|` 是否是"整段错位"（比如 1e-1 量级）。
3. **全部对、但 `batched=1` 的用例错** → `shared_a/b/w` 与 `stride_*` 语义（我们的 host 侧用 `batch>1` 推断 shared，可能和原库的 `shape[0]==1` 不同）。
4. **bwd 错、fwd 对** → 原子加路径。PPU 若不支持 f16/bf16 atomicAdd，`kc_port.h` 里会用 CAS；检查 `out/tp_gpu.txt` 里 dA/dB/dW 是哪一项错，并把 `kernels.csv` 里对应 mode 的 atomic tag 发我。

---

## 5. 想顺带验证"原厂 wheel 能不能直接跑"

```bash
pip install --no-index --find-links decomp/wheels cuequivariance-ops-cu13 cuequivariance-ops-torch-cu13
python -c "import cuequivariance_ops_torch as t; print(t.__version__)"
```

- **能 import 但一跑就崩** → 正常：`.so` 是 NVIDIA fatbin，PPU 只保证 API 层同签名，device 代码不是 PPU 的。
- 这一步的价值是确认 **Python 层 + ctypes 名字** 在 PPU 上没坏，方便后面用我们重建的 `.so` 直接替换。

---

## 6. 跑完请回传

1. `PPU-CHECK/out/ppu-check-report-*.tar.gz`（必须）
2. `PPU_SDK/release.yaml` 的内容（必须）
3. 如果失败：`out/build_ppu.txt` 或 `out/tp_gpu.txt` 的第一个 error 前后 30 行
4. 你的 `sailify --help` 输出（我们据此修正脚本里的 `# CHECK-SDK` 项）

报告模板见 [`REPORT-TEMPLATE.md`](REPORT-TEMPLATE.md)。
