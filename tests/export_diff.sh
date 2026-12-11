#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 portkit contributors
# SPDX-License-Identifier: Apache-2.0
#
# Compare the dynamic symbol table of the reconstructed library against the
# shipped cuEquivariance 0.14.0 `libcue_ops.so`.
#
#   tests/export_diff.sh build/native/libcue_ops_port.so \
#                        /path/to/cuequivariance_ops/lib/libcue_ops.so
#
# Exit code 0 iff every public entry point of the original (for the reconstructed
# families) is exported by ours with the *identical* mangled name.  Extra
# symbols in ours are reported but do not fail the check: they are inline
# helper instantiations that the original happens to hide.

set -uo pipefail

OURS="${1:-build/native/libcue_ops_port.so}"
THEIRS="${2:-/home/lyt/work/cueq/x/cuequivariance_ops_cu13-0.14.0-py3-none-manylinux_2_24_x86_64.manylinux_2_28_x86_64/cuequivariance_ops/lib/libcue_ops.so}"

for f in "$OURS" "$THEIRS"; do
  [ -f "$f" ] || { echo "export_diff: missing $f" >&2; exit 2; }
done

FAMILIES='fused_tensor_product|segmented_transpose|indexed_linear|uniform_1d'

nm -DC --defined-only "$OURS"   | grep -E ' [TW] ' | sed 's/^[0-9a-f]* [TW] //' \
  | grep -E "$FAMILIES" | sort -u > /tmp/export_diff_ours.txt
nm -DC --defined-only "$THEIRS" | grep -E ' [TW] ' | sed 's/^[0-9a-f]* [TW] //;s/@@all$//' \
  | grep -E "$FAMILIES" | sort -u > /tmp/export_diff_theirs.txt

# Public entry points = everything except std:: and the inline header helpers.
PUBLIC='(fused_tensor_product_(fwd|bwd|bwd_bwd)<|segmented_transpose<|run_indexed_linear_[BC]|get_indexed_linear_|uniform_1d::(run_uniform_1d|compile_uniform_1d|execute_uniform_1d))'
grep -E "$PUBLIC" /tmp/export_diff_ours.txt   > /tmp/export_diff_ours_pub.txt   || true
grep -E "$PUBLIC" /tmp/export_diff_theirs.txt > /tmp/export_diff_theirs_pub.txt || true

echo "public entry points:  ours=$(wc -l < /tmp/export_diff_ours_pub.txt)" \
     "original=$(wc -l < /tmp/export_diff_theirs_pub.txt)"

missing=$(comm -13 /tmp/export_diff_ours_pub.txt /tmp/export_diff_theirs_pub.txt)
extra=$(comm -23 /tmp/export_diff_ours_pub.txt /tmp/export_diff_theirs_pub.txt)

[ -n "$missing" ] && { echo "MISSING from ours:"; echo "$missing"; }
[ -n "$extra" ]   && { echo "EXTRA in ours:";   echo "$extra"; }

if [ -z "$missing" ] && [ -z "$extra" ]; then
  echo "OK: identical public symbol sets"
  exit 0
fi
echo "FAIL"
exit 1
