#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 portkit contributors
# SPDX-License-Identifier: Apache-2.0
#
# Compile-check every reconstructed CUDA source for every target architecture we
# care about, *without* a GPU.  Produces ../tests/compile.log.
#
#   tests/compile_check.sh              # sm_90 + sm_80, cuda backend
#   tests/compile_check.sh sm_90        # a single arch
#   ARCHS="80 90 100" tests/compile_check.sh
#
# Exit code 0 == every translation unit produced PTX for every arch.
#
# Why -ptx and not -cubin: -ptx needs no GPU and no ptxas; it proves the C++ /
# CUDA source is well formed and lets you diff our kernels against the shipped
# libcue_ops PTX (src/native/ptx/*.ptx).

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

: "${CUDA_HOME:=/home/linuxbrew/.linuxbrew/lib/python3.15/site-packages/nvidia/cu13}"
if [ -x "$CUDA_HOME/bin/nvcc" ]; then
  export PATH="$CUDA_HOME/bin:$PATH"
fi

NVCC="${NVCC:-nvcc}"
ARCHS="${*:-${ARCHS:-90 80}}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/build/compile_check}"
LOG="${LOG:-$REPO_ROOT/tests/compile.log}"

INCLUDES=(-I "$REPO_ROOT/src/native/include"
          -I "$REPO_ROOT/src/native/include/equivariance"
          -I "$REPO_ROOT/src/native/src")

mkdir -p "$OUT_DIR"
: > "$LOG"

{
  echo "compile_check.sh -- $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
  echo "nvcc:   $($NVCC --version | tail -2 | head -1)"
  echo "archs:  $ARCHS"
  echo "root:   $REPO_ROOT"
  echo
} >> "$LOG"

sources=()
for f in src/native/src/fused_tensor_product.cu \
         src/native/src/segmented_transpose.cu \
         src/native/src/indexed_linear.cu \
         src/native/src/uniform1d_reference.cu; do
  [ -f "$f" ] && sources+=("$f") || echo "compile_check: skipping missing $f" >> "$LOG"
done

fail=0
pass=0
for arch in $ARCHS; do
  echo "=== arch sm_$arch ===" >> "$LOG"
  for src in "${sources[@]}"; do
    base="$(basename "$src" .cu)"
    out="$OUT_DIR/${base}_sm${arch}.ptx"
    cmd="$NVCC -std=c++17 -ptx -arch=sm_${arch} ${INCLUDES[*]} $src -o $out"
    echo "\$ $cmd" >> "$LOG"
    if start=$(date +%s%N); "$NVCC" -std=c++17 -ptx -arch="sm_${arch}" "${INCLUDES[@]}" \
         "$src" -o "$out" >> "$LOG" 2>&1; then
      end=$(date +%s%N)
      ms=$(( (end - start) / 1000000 ))
      # report the kernel count and the PTX size as evidence of real codegen
      nk=$(grep -c '^\.visible \.entry\|^\.entry' "$out" 2>/dev/null || true)
      [ -z "$nk" ] && nk=0
      printf '  OK   %-40s %6s ms  %8s bytes  %3s kernels\n' \
             "$base" "$ms" "$(stat -c%s "$out")" "$nk" >> "$LOG"
      pass=$((pass + 1))
    else
      printf '  FAIL %s (sm_%s)\n' "$base" "$arch" >> "$LOG"
      fail=$((fail + 1))
    fi
    echo >> "$LOG"
  done
done

{
  echo "----------------------------------------------------------------"
  echo "summary: $pass target(s) OK, $fail target(s) FAILED"
} >> "$LOG"

tail -n 40 "$LOG"
exit $([ "$fail" -eq 0 ] && echo 0 || echo 1)
