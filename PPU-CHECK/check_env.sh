#!/usr/bin/env bash
# check_env.sh — 在 PPU 机器上先跑这个，收集环境事实
# 只读操作，不安装、不写系统目录；输出同时存到 PPU-CHECK/out/env.txt
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
OUT="$HERE/out"
mkdir -p "$OUT"
LOG="$OUT/env.txt"
: > "$LOG"

say() { echo "$@" | tee -a "$LOG"; }
run() { echo "\$ $*" >> "$LOG"; ( "$@" ) >> "$LOG" 2>&1; echo "  -> exit $?" | tee -a "$LOG"; }

say "== 时间 =="; date | tee -a "$LOG"
say ""
say "== 系统 =="
say "$(uname -a)"
say "glibc: $(ldd --version 2>/dev/null | head -1)"
say ""

say "== PPU 设备 =="
if command -v ppu-smi >/dev/null 2>&1; then
  run ppu-smi -L
  run ppu-smi --query-gpu=name,driver_version,memory.total --format=csv
else
  say "!! ppu-smi 不在 PATH（可能没装驱动/SDK，或需要 source 环境脚本）"
  ls -l /dev/alixpu* 2>/dev/null | tee -a "$LOG" || say "!! 没有 /dev/alixpu*"
fi
say ""

say "== SDK / 编译器 =="
say "PPU_SDK=${PPU_SDK:-<unset>}   PPU_HOME=${PPU_HOME:-<unset>}"
for c in hgcc sailify hgobjdump hgrtc ppu-gdb; do
  p="$(command -v "$c" 2>/dev/null || true)"
  if [ -z "$p" ] && [ -n "${PPU_SDK:-}" ] && [ -x "$PPU_SDK/bin/$c" ]; then p="$PPU_SDK/bin/$c"; fi
  say "  $c: ${p:-<not found>}"
done
[ -x "${PPU_SDK:-/nonexistent}/bin/hgcc" ] && { say ""; run "${PPU_SDK}/bin/hgcc" --version; }
[ -f "${PPU_SDK:-/nonexistent}/release.yaml" ] && { say ""; say "-- release.yaml --"; cat "${PPU_SDK}/release.yaml" | tee -a "$LOG"; }
say ""

say "== CUDA 兼容层 =="
for f in /usr/local/cuda/version.json /usr/local/cuda/version.txt; do
  [ -f "$f" ] && { say "-- $f --"; head -20 "$f" | tee -a "$LOG"; }
done
ldconfig -p 2>/dev/null | grep -E 'lib(hg|ac|cudart|cublas)' | head -20 | tee -a "$LOG"
say ""

say "== Python / torch =="
python3 -V | tee -a "$LOG"
python3 - <<'PY' 2>&1 | tee -a "$LOG"
try:
    import torch
    print("torch", torch.__version__, "cuda_available", torch.cuda.is_available(),
          "device_count", torch.cuda.device_count())
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print("device:", p.name, "cc", p.major, p.minor, "sm_count", p.multi_processor_count,
              "warp", getattr(p, "warp_size", "n/a"))
except Exception as e:
    print("torch import failed:", repr(e))
PY
say ""

say "== 本仓库 =="
say "root: $ROOT"
du -sh "$ROOT" 2>/dev/null | tee -a "$LOG"
say "wheel 校验："
( cd "$ROOT" && sha256sum -c decomp/WHEELS.sha256 2>&1 ) | tee -a "$LOG"
say ""
say "结果已写入 $LOG"
