#!/usr/bin/env bash
# run_all.sh — PPU 机器上的一键检测脚本
#
#   bash PPU-CHECK/run_all.sh [--skip-build] [--skip-torch] [-a ppu_10]
#
# 设计原则：
#   * 每一步都不中断（失败也继续），最后给一张 PASS/FAIL/SKIP 表；
#   * 所有输出落到 PPU-CHECK/out/ 并打成一个 tar.gz，方便回传；
#   * 不安装任何东西、不写系统目录。
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
OUT="$HERE/out"
mkdir -p "$OUT"
ARCH="${PPU_ARCH:-ppu_10}"
SKIP_BUILD=0
SKIP_TORCH=0
while [ $# -gt 0 ]; do
  case "$1" in
    --skip-build) SKIP_BUILD=1 ;;
    --skip-torch) SKIP_TORCH=1 ;;
    -a) ARCH="$2"; shift ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "unknown option: $1"; exit 2 ;;
  esac
  shift
done

declare -a NAMES=() STATUS=() NOTES=()
record() { NAMES+=("$1"); STATUS+=("$2"); NOTES+=("${3:-}"); }
hdr() { echo; echo "=============================================================="; echo "== $*"; echo "=============================================================="; }

export PPU_SDK="${PPU_SDK:-/usr/local/PPU_SDK}"
export LD_LIBRARY_PATH="$ROOT/build/out:${LD_LIBRARY_PATH:-}"

# ---------------------------------------------------------------- 0) 环境
hdr "0/6 环境"
if bash "$HERE/check_env.sh" >/dev/null 2>&1; then
  record "check_env" PASS "out/env.txt"
else
  record "check_env" FAIL "见 out/env.txt"
fi
sed -n '1,40p' "$OUT/env.txt" 2>/dev/null

# ---------------------------------------------------------------- 1) wheel 完整性
hdr "1/6 wheel 完整性"
if ( cd "$ROOT" && sha256sum -c decomp/WHEELS.sha256 ) >"$OUT/wheels.txt" 2>&1; then
  record "wheels_sha256" PASS
  tail -2 "$OUT/wheels.txt"
else
  record "wheels_sha256" FAIL "见 out/wheels.txt"
  cat "$OUT/wheels.txt"
fi

# ---------------------------------------------------------------- 2) 纯 CPU 测试（可跳过）
hdr "2/6 CPU 侧测试（不依赖 PPU）"
if python3 - <<'PY' >"$OUT/generator.txt" 2>&1
import subprocess, sys, os, glob
cands = [sys.executable, "/home/lyt/work/cueq/venv2/bin/python"]
py = None
for c in cands:
    if os.path.exists(c) and subprocess.run([c, "-c", "import torch"], capture_output=True).returncode == 0:
        py = c; break
sys.exit(0 if py else 3)
PY
then
  USING_TORCH=1
else
  USING_TORCH=0
fi

if [ -f "$ROOT/tests/run_generator_tests.py" ]; then
  ( cd "$ROOT" && python3 tests/run_generator_tests.py ) >"$OUT/generator.txt" 2>&1
  if grep -q 'RESULT: PASS' "$OUT/generator.txt"; then
    record "uniform1d_generator" PASS "见 out/generator.txt"
  else
    record "uniform1d_generator" FAIL "见 out/generator.txt"
  fi
  tail -3 "$OUT/generator.txt"
else
  record "uniform1d_generator" SKIP "缺 tests/run_generator_tests.py"
fi

if [ "$SKIP_TORCH" = 0 ]; then
  PY=""
  for c in "$ROOT/../venv2/bin/python" python3; do
    command -v "$c" >/dev/null 2>&1 || [ -x "$c" ] || continue
    if "$c" -c 'import torch' >/dev/null 2>&1; then PY="$c"; break; fi
  done
  if [ -n "$PY" ]; then
    ( cd "$ROOT" && "$PY" tests/test_torch_fallback.py ) >"$OUT/torch_fallback.txt" 2>&1
    if grep -q 'TOTAL: .* 0 failed' "$OUT/torch_fallback.txt"; then
      record "torch_fallback" PASS "$(grep 'TOTAL:' "$OUT/torch_fallback.txt" | tail -1)"
    else
      record "torch_fallback" FAIL "见 out/torch_fallback.txt"
    fi
    grep 'TOTAL:' "$OUT/torch_fallback.txt" | tail -1
  else
    record "torch_fallback" SKIP "没有可 import torch 的 python"
  fi
else
  record "torch_fallback" SKIP "--skip-torch"
fi

# ---------------------------------------------------------------- 3) 构建
hdr "3/6 构建 libcue_ops.so（sailify → hgcc）"
if [ "$SKIP_BUILD" = 1 ]; then
  record "build_ppu" SKIP "--skip-build"
elif [ ! -x "$PPU_SDK/bin/hgcc" ] && ! command -v hgcc >/dev/null 2>&1; then
  record "build_ppu" FAIL "找不到 hgcc（PPU_SDK=$PPU_SDK）"
else
  ( cd "$ROOT" && PPU_ARCH="$ARCH" bash src/port/scripts/build_ppu.sh -a "$ARCH" -j "$(nproc)" ) \
      >"$OUT/build_ppu.txt" 2>&1
  if [ -f "$ROOT/build/out/libcue_ops.so" ]; then
    record "build_ppu" PASS "$(ls -lh "$ROOT/build/out/libcue_ops.so" | awk '{print $5}')"
  else
    record "build_ppu" FAIL "见 out/build_ppu.txt"
  fi
  tail -15 "$OUT/build_ppu.txt"
fi

# ---------------------------------------------------------------- 4) ABI
hdr "4/6 ABI（109 个导出符号）"
if [ -f "$ROOT/build/out/libcue_ops.so" ]; then
  ( cd "$ROOT" && python3 src/port/scripts/abi_smoke.py build/out/libcue_ops.so ) \
      >"$OUT/abi.txt" 2>&1
  if grep -q 'missing 0 critical' "$OUT/abi.txt"; then
    record "abi_smoke" PASS "$(grep 'symbols:' "$OUT/abi.txt" | tail -1)"
  else
    record "abi_smoke" FAIL "见 out/abi.txt"
  fi
  grep -E 'symbols:|\[FAIL\]' "$OUT/abi.txt" | head -5
else
  record "abi_smoke" SKIP "没有 libcue_ops.so"
fi

# ---------------------------------------------------------------- 5) 设备端一致性
hdr "5/6 设备端一致性（fwd/bwd vs CPU 参考）"
if [ ! -f "$ROOT/build/out/libcue_ops.so" ]; then
  record "tp_gpu_conformance" SKIP "没有 libcue_ops.so"
elif ! command -v hgcc >/dev/null 2>&1 && [ ! -x "$PPU_SDK/bin/hgcc" ]; then
  record "tp_gpu_conformance" SKIP "没有 hgcc（非 PPU 机器）"
else
  TESTDIR="$ROOT/build/ppu-check"
  mkdir -p "$TESTDIR"
  SRC="$ROOT/PPU-CHECK/tests/tp_gpu_conformance.cu"
  SAILIFIED="$TESTDIR/tp_gpu_conformance.cpp"
  if command -v sailify >/dev/null 2>&1 || [ -x "$PPU_SDK/bin/sailify" ]; then
    SAILIFY="$(command -v sailify || echo "$PPU_SDK/bin/sailify")"
    "$SAILIFY" --input "$SRC" --output "$SAILIFIED" \
        -I "$ROOT/src/native/include" -I "$ROOT/src/native/src" >"$OUT/sailify.txt" 2>&1 \
      || cp "$SRC" "$SAILIFIED"
  else
    cp "$SRC" "$SAILIFIED"
    echo "sailify not found; feeding the CUDA source directly to hgcc" >"$OUT/sailify.txt"
  fi

  HGCC="$(command -v hgcc || echo "$PPU_SDK/bin/hgcc")"
  "$HGCC" -std=c++17 -O2 --gpu-architecture="$ARCH" --expt-relaxed-constexpr \
      -I "$ROOT/src/native/include" -I "$ROOT/src/native/src" \
      "$SAILIFIED" -L "$ROOT/build/out" -lcue_ops \
      -Wl,-rpath,"$ROOT/build/out" -o "$TESTDIR/tp_gpu_conformance" \
      >"$OUT/tp_build.txt" 2>&1
  if [ -x "$TESTDIR/tp_gpu_conformance" ]; then
    ( cd "$ROOT" && LD_LIBRARY_PATH="$ROOT/build/out" "$TESTDIR/tp_gpu_conformance" ) \
        >"$OUT/tp_gpu.txt" 2>&1
    if grep -q 'RESULT: PASS' "$OUT/tp_gpu.txt"; then
      record "tp_gpu_conformance" PASS "$(grep -E '^checks:' "$OUT/tp_gpu.txt" | tail -1)"
    else
      record "tp_gpu_conformance" FAIL "见 out/tp_gpu.txt"
    fi
    tail -20 "$OUT/tp_gpu.txt"
  else
    record "tp_gpu_conformance" FAIL "编译失败，见 out/tp_build.txt"
    tail -20 "$OUT/tp_build.txt"
  fi
fi

# ---------------------------------------------------------------- 6) 汇总
hdr "6/6 汇总"
{
  echo "PPU-CHECK summary  $(date)"
  echo "arch=$ARCH  PPU_SDK=$PPU_SDK"
  echo
  printf '%-24s %-6s %s\n' STEP STATUS NOTE
  fail=0
  for i in "${!NAMES[@]}"; do
    printf '%-24s %-6s %s\n' "${NAMES[$i]}" "${STATUS[$i]}" "${NOTES[$i]}"
    [ "${STATUS[$i]}" = FAIL ] && fail=$((fail+1))
  done
  echo
  echo "FAIL count: $fail"
} | tee "$OUT/SUMMARY.txt"

# 回传包
PKG="$OUT/ppu-check-report-$(date +%Y%m%d-%H%M%S).tar.gz"
tar czf "$PKG" -C "$OUT" . 2>/dev/null
echo
echo "报告已打包: $PKG"
echo "请把这个文件回传（含 env/build/abi/tp_gpu 全部日志）。"
exit 0
