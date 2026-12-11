#!/usr/bin/env python3
"""abi_smoke.py — 校验重建的 libcue_ops.so 是否导出了与原库一致的符号

为什么需要：cuequivariance_ops_torch 用 ctypes 按 **mangled 名** 直接取符号
（见 wheel 里的 ctypes 绑定），少一个就 AttributeError。这个脚本在加载阶段就把
差异暴露出来，不用等到跑模型。

用法:
    python3 src/port/scripts/abi_smoke.py build/out/libcue_ops.so
    python3 src/port/scripts/abi_smoke.py build/out/libcue_ops.so --expect decomp/inventory/symbols.txt
"""
from __future__ import annotations

import argparse
import ctypes
import pathlib
import sys

DEFAULT_EXPECT = pathlib.Path(__file__).resolve().parents[3] / "decomp/inventory/symbols.txt"

# 这些符号属于"可选/未重建"（cudnn FMHA 由库替换），缺失只警告
OPTIONAL_PREFIXES = (
    "std::",              # incidental std::vector/once_flag weak instantiations
    "cudnn_fmha::",
    "kernelcatcher::triangle_mxfp8_einsum_cutlass",
    "_ZN12_GLOBAL__N_",
)
ALLOWED_MISSING = {"all"}


def demangle(name: str) -> str:
    import subprocess
    try:
        return subprocess.run(["c++filt", name], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return name


def load_expected(path: pathlib.Path) -> list[str]:
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        # nm 输出形如: "T _ZN...@@all" / "W void foo@@all"
        parts = line.split()
        sym = parts[-1].split("@@")[0]
        if sym and sym not in ALLOWED_MISSING:
            out.append(sym)
    return sorted(set(out))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("library")
    ap.add_argument("--expect", default=str(DEFAULT_EXPECT))
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    libpath = pathlib.Path(args.library).resolve()
    if not libpath.exists():
        print(f"no such file: {libpath}")
        return 2
    lib = ctypes.CDLL(str(libpath))

    expect = load_expected(pathlib.Path(args.expect)) if pathlib.Path(args.expect).exists() else []
    if not expect:
        print(f"[warn] 没有期望符号表（{args.expect}），只做加载测试")

    missing_critical, missing_optional, found = [], [], 0
    for sym in expect:
        try:
            ctypes.cast(getattr(lib, sym), ctypes.c_void_p)
            found += 1
            if args.verbose:
                print(f"  ok      {sym}")
        except AttributeError:
            dm = demangle(sym)
            if any(p in dm for p in OPTIONAL_PREFIXES):
                missing_optional.append(dm)
            else:
                missing_critical.append(dm)

    print(f"\nloaded: {libpath}")
    print(f"symbols: found {found}/{len(expect)}   missing "
          f"{len(missing_critical)} critical + {len(missing_optional)} optional")

    if missing_critical:
        print("\n[FAIL] 缺失（Python 层会 AttributeError）：")
        for m in missing_critical[:50]:
            print("   -", m)
        if len(missing_critical) > 50:
            print(f"   … 还有 {len(missing_critical) - 50} 个")
    if missing_optional:
        print("\n[info] 可选缺失（attention 系，按 MIGRATION 第 8 节用 FA-for-sail 替换）：")
        for m in missing_optional[:10]:
            print("   -", m)
        if len(missing_optional) > 10:
            print(f"   … 还有 {len(missing_optional) - 10} 个")

    return 1 if missing_critical else 0


if __name__ == "__main__":
    sys.exit(main())
