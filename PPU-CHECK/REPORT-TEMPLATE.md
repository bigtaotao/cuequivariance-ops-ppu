# 回传报告模板（复制填写）

```yaml
kit: ZW810E-CUEQ-KIT v1.0
date: 2026-__-__
operator: ____
machine: ____（厂商/型号）
ppu:
  count: __
  ppu_smi: |
    <粘贴 ppu-smi -L 前 4 行>
  sdk_release_yaml: |
    <粘贴 /usr/local/PPU_SDK/release.yaml 全文>
  hggc_version: ____
  gpu_arch_flag: ppu___        # 你传给 hgcc 的 --gpu-architecture
  warp_size: 32
  torch: ____                  # 版本 + cuda_available
compile:
  sailify_path: ____
  sailify_help: |
    <粘贴 sailify --help 前 20 行>
  build_ok: true|false
  build_minutes: ____
  warnings_of_interest: |
    <粘贴任何 sailify/hgcc warning>
tests:
  summary: |
    <粘贴 PPU-CHECK/out/SUMMARY.txt 全文>
  tp_gpu: |
    <粘贴 PPU-CHECK/out/tp_gpu.txt 全文>
  abi: |
    <粘贴 PPU-CHECK/out/abi.txt 中 symbols 行 + 任何 missing>
failures:
  first_error: |
    <第一个 error 前后 30 行>
  hypothesis: ____
notes: |
  <任何与预期不符的现象：精度、性能、编译时间、缺失的原语>
artifacts:
  - PPU-CHECK/out/ppu-check-report-XXXX.tar.gz
```

## 我们拿到报告后会做什么

1. `tp_gpu.txt` 里若某个 mode 失败 → 直接定位到 `tp_mode_table.h` 的 subscript 行或 `fused_tensor_product.cu` 的偏移解码，改完给你补丁。
2. `build_ppu.txt` 里的 sailify/hgcc 报错 → 补 `src/port/kc_port.h` 的兼容宏，并更新 `RUNBOOK.md` 的 `# CHECK-SDK` 项。
3. 全部通过 → 进入性能阶段：用 `Asight Compute` 采 `segmented_transpose` / `fused_tensor_product`，对照 `docs/KERNEL-INVENTORY.md` 里的 tiling 提示做优化版 kernel。
