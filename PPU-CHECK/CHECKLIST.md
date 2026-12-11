# PPU 核验清单（打印用）

机器：____________________   日期：____________   操作人：____________

## A. 环境（10 分钟）

- [ ] `ppu-smi -L` 列出 810E，数量 ______
- [ ] `PPU_SDK` = ____________________，`release.yaml` 版本 ______
- [ ] `hgcc --version` 正常，版本 ______
- [ ] `sailify` 可用（路径 ____________________）；若不可用，记录替代方案
- [ ] `hgcc` 支持的 `--gpu-architecture` 取值：______（`ppu-smi`/文档确认）
- [ ] `python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"` → __________
- [ ] `warp_size` = ______（**必须是 32**，否则先告诉我们）
- [ ] `nproc` = ______ ；`free -g` = ______（编译 165 个模板实例需要内存）

## B. 一键检测（命令 + 结果）

- [ ] `bash PPU-CHECK/check_env.sh` → `out/env.txt` 已生成
- [ ] `bash PPU-CHECK/run_all.sh -a <arch>` 跑完
- [ ] `out/SUMMARY.txt` 的 FAIL count = ______

| 步骤 | PASS / FAIL / SKIP | 备注 |
|---|---|---|
| wheels_sha256 | | |
| uniform1d_generator | | |
| torch_fallback | | |
| build_ppu | | 耗时 ______ 分钟 |
| abi_smoke | | `symbols: found __/109` |
| tp_gpu_conformance | | `checks: __  fails: __` |

## C. 关键日志摘录（贴进来）

```
# out/env.txt 的前 40 行


# out/build_ppu.txt 的最后 30 行


# out/tp_gpu.txt 全文（最重要）

```

## D. 失败时额外收集

- [ ] `out/build_ppu.txt` 里第一个 `error:` 前后 30 行
- [ ] `out/tp_build.txt`（如果设备测试编译失败）
- [ ] `sailify --help` 输出
- [ ] 复现命令：____________________________________________

## E. 回传

- [ ] `PPU-CHECK/out/ppu-check-report-*.tar.gz`
- [ ] 本清单（填好）
- [ ] `PPU_SDK/release.yaml`
