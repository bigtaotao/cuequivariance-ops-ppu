# src/port — 真武 810E 适配层

这一层只做三件事：**抹平 CUDA / PPU 的编译差异**、**给出可复现的构建流程**、**在 ABI 层自检**。

```
src/port/
├── kc_port.h                     # 所有重建源码唯一 include 的适配头
├── cmake/ppu-toolchain.cmake     # hgcc 工具链（CMake 用户直接用）
└── scripts/
    ├── build_ppu.sh              # sailify → hgcc → libcue_ops.so
    └── abi_smoke.py              # 加载 .so 并逐个 dlsym，缺符号立刻报
```

## 1. `kc_port.h` 解决的具体问题

| PPU 限制（官方文档） | 头文件里的对策 |
|---|---|
| 不产出 PTX；inline PTX 的 cache policy 被忽略 | `KC_LDG_HINT()`：PPU 下退化为普通解引用 |
| 128-bit atomic 不支持 | `kc_atomic_add_f64()` 用 CAS 循环 |
| PTX 8.7+ 指令（tcgen05/TMA/wgmma）可能运行时报错 | `-DKC_ARCH_SM80=1` → `KC_CONSERVATIVE`，源码里所有高级特性走 `#if !KC_CONSERVATIVE` |
| `sailify` 对 constructor-style cast 支持有限 | `kc_to_float()` / `kc_from_float()` 统一函数式转换 |
| warp 语义按 CUDA 兼容层 | `KC_WARP` 单点可改 |
| `-gencode`/`-Xcudafe` 被 hgcc 拒绝 | CMake toolchain 只用 `--gpu-architecture=` |

## 2. 构建

```bash
export PPU_SDK=/usr/local/PPU_SDK
bash src/port/scripts/build_ppu.sh -a ppu_10 -j 16
```

`build_ppu.sh` 做四步：`sailify`（每文件转一次，产物在 `build/ppu/sailified/`）→ `hgcc -c` 并行编译 → `hgcc -shared` 链接 `hggcrt1/hggc/acblas/acblasLt/hgrtc` → `abi_smoke.py` 校验。

> 所有依赖 SDK 具体形态的地方都标了 `# CHECK-SDK`。第一次跑建议先只编 `segmented_transpose.cu` 单文件，确认 `sailify` 能吃下模板和 `__restrict__`。

## 3. ABI 契约

`abi_smoke.py` 读 `decomp/inventory/symbols.txt`（从原 `.so` 的 `.dynsym` 导出），逐个 `dlsym`：

```bash
python3 src/port/scripts/abi_smoke.py build/out/libcue_ops.so
# symbols: found 44/44   missing 0 critical + 64 optional
```

- **critical** = Python 层真正会 `getattr` 的符号（tensor_product / uniform_1d / indexed_linear / gpu_utilities）；
- **optional** = `cudnn_fmha::*`（441 个 kernel，按迁移文档第 8 节用 FlashAttention-for-sail 替换），缺失只警告。

## 4. 为什么不用 `torch.utils.cpp_extension`

`cuequivariance_ops_torch` 是**先 ctypes 加载 `libcue_ops.so`**，再加载 pybind 扩展。所以移植的最小闭环是：

1. `libcue_ops.so` 用同名符号重建（本目录）；
2. pybind 扩展（`_ext/*.so`）可选：如果只走 Python 层 + ctypes，**可以不重建**；但它链接 `libtorch`，PPU 上要用 `pytorch-for-sail` 的头文件重编，建议放第二步做。

`torch.utils.cpp_extension` 会用 `nvcc` 并传 `-gencode`，在 PPU 上必然失败；所以走 CMake 或 `build_ppu.sh`。
