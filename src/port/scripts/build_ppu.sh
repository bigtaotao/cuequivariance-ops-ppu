#!/usr/bin/env bash
# build_ppu.sh — 在真武 810E（T-Head SAIL SDK）上构建重建版 libcue_ops.so
#
# 流程: 源码树 → sailify（CUDA→SAIL）→ hgcc -shared → libcue_ops.so
# 产出可直接替换 wheel 里的 cuequivariance_ops/lib/libcue_ops.so（导出符号同名）。
#
# 用法:
#   export PPU_SDK=/usr/local/PPU_SDK
#   bash src/port/scripts/build_ppu.sh [-a ppu_10] [-j 16]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"   # portkit/
ARCH="${PPU_ARCH:-ppu_10}"
JOBS="$(nproc)"
while getopts "a:j:" opt; do
  case "$opt" in
    a) ARCH="$OPTARG" ;;
    j) JOBS="$OPTARG" ;;
    *) echo "usage: $0 [-a ppu_10] [-j N]"; exit 2 ;;
  esac
done

: "${PPU_SDK:=/usr/local/PPU_SDK}"          # CHECK-SDK
export PPU_SDK

HGCC="$PPU_SDK/bin/hgcc"
SAILIFY="$(command -v sailify || echo "$PPU_SDK/bin/sailify")"   # CHECK-SDK: sailify 位置
[ -x "$HGCC" ]    || { echo "找不到 hgcc: $HGCC"; exit 1; }
[ -x "$SAILIFY" ] || { echo "找不到 sailify: $SAILIFY（SAIL 开源包里，或 $PPU_SDK/bin）"; exit 1; }

SRC="$ROOT/src/native"
BUILD="$ROOT/build/ppu"
OUT="$ROOT/build/out"
mkdir -p "$BUILD/sailified" "$BUILD/obj" "$OUT"

echo "== 1/4 sailify"
INCS=(-I"$SRC/include" -I"$SRC/src" -I"$ROOT/src/port")
while IFS= read -r -d '' f; do
  rel="${f#"$SRC"/}"
  dst="$BUILD/sailified/${rel%.cu}.cpp"
  mkdir -p "$(dirname "$dst")"
  # CHECK-SDK: sailify 的参数名以 `sailify --help` 为准
  "$SAILIFY" --input "$f" --output "$dst" "${INCS[@]}"
done < <(find "$SRC" -name '*.cu' -print0)

echo "== 2/4 hgcc"
find "$BUILD/sailified" -name '*.cpp' -print0 | xargs -0 -P "$JOBS" -I{} bash -c '
  set -e
  f="$1"; o="'"$BUILD"'/obj/$(echo "${f#'"$BUILD"'/sailified/}" | tr / _).o"
  '"$HGCC"' -std=c++17 -O3 -fPIC -shared-libgcc \
    -DKC_TARGET_PPU=1 -DKC_ARCH_SM80=1 \
    --gpu-architecture='"$ARCH"' \
    '"${INCS[*]/#/-I}"' -I'"$PPU_SDK"'/include \
    -c "$f" -o "$o"
' _ {}

echo "== 3/4 link"
"$HGCC" -shared -o "$OUT/libcue_ops.so" "$BUILD"/obj/*.o \
  -L"$PPU_SDK/lib" -lhggcrt1 -lhggc -lacblas -lacblasLt -lhgrtc

echo "== 4/4 自检"
python3 "$ROOT/src/port/scripts/abi_smoke.py" "$OUT/libcue_ops.so"
ls -lh "$OUT/libcue_ops.so"
echo
echo "安装（覆盖 wheel 里的同名 .so）:"
echo "  cp $OUT/libcue_ops.so \$(python3 -c 'import cuequivariance_ops,os;print(cuequivariance_ops.root_dir())')/lib/"
