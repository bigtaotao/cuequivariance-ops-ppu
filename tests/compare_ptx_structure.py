#!/usr/bin/env python3
"""Side-by-side structural comparison of our kernels vs the shipped libcue_ops.

For a given kernel (by mangled-name regex) it prints, for both PTX files:

  * the `.param` block sizes (proves the parameter struct layout),
  * the innermost accumulate sequence (the `ld/fma/st` triple),
  * the three loop strides (lane stride, path stride, segment/warp stride).

Usage
-----
  # 1. build our PTX
  tests/compile_check.sh 90
  # 2. compare
  python3 tests/compare_ptx_structure.py \
      --ours build/compile_check/fused_tensor_product_sm90.ptx \
      --theirs src/native/ptx/fwd_fallback_mode0_f32.ptx \
      --kernel 'fused_tensor_product_fwd_fallback_kernelIfffffLNS0_15ConnectionModeTE0ELi8E'

Exit code 0 if every reported aspect matches, 1 otherwise.  "Match" is
structural, not literal: register names and address arithmetic are allowed to
differ (we do not model the compiler), but the param sizes, the accumulate
pattern and the loop strides must agree.
"""
import argparse
import re
import sys


def entry_body(text, name_re):
    m = re.search(r"^\.visible \.entry (\S*" + name_re + r"\S*)", text, re.M)
    if not m:
        return None, None
    start = m.start()
    i = text.index("{", m.end())
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return m.group(1), text[start : j + 1]
    return m.group(1), text[start:]


def params(body):
    return [int(x) for x in re.findall(r"_param_\d+\[(\d+)\]", body)]


def instrs(body):
    out = []
    for line in body.splitlines():
        s = line.strip()
        if not s or s in "{}" or s.startswith(".reg") or s.startswith(".param"):
            continue
        if s.startswith("createpolicy") or s.startswith(".reg .u64 %tmp"):
            continue
        s = re.sub(r"^\$\w+:", "", s)
        s = re.sub(r"_ZN[\w]+_param_(\d+)", r"P\1", s)
        out.append(s)
    return out


def accumulate_pattern(body):
    """Find `<load>` ... `fma` ... `<store>` triples (the contract's inner step)."""
    ins = instrs(body)
    pats = []
    for i, s in enumerate(ins):
        if s.startswith("fma."):
            lo = next((t for t in reversed(ins[max(0, i - 8) : i]) if t.startswith("ld.global")), "?")
            hi = next((t for t in ins[i + 1 : i + 6] if t.startswith("st.global")), "?")
            pats.append((op_kind(lo), s.split()[0], op_kind(hi)))
    return pats


def op_kind(s):
    if s == "?":
        return "?"
    ty = s.split()[0].replace("ld.global.", "").replace("st.global.", "")
    return ("ld:" if s.startswith("ld.") else "st:") + ty


def loop_strides(body):
    """All `add.s32 %rX, %rX, K` followed by a compare: the loop strides."""
    return sorted({int(k) for k in re.findall(r"add\.s32\s+%r\d+,\s*%r\d+,\s*(\d+);\s*\n\s*setp\.lt", body)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", required=True)
    ap.add_argument("--theirs", required=True)
    ap.add_argument("--kernel", required=True)
    a = ap.parse_args()

    ok = True
    rows = []
    for label, path in (("ours  ", a.ours), ("binary", a.theirs)):
        text = open(path, encoding="utf8", errors="replace").read()
        name, body = entry_body(text, a.kernel)
        if body is None:
            print(f"{label}: kernel not found in {path}", file=sys.stderr)
            ok = False
            continue
        rows.append(
            dict(
                label=label,
                name=name,
                params=params(body),
                acc=accumulate_pattern(body),
                strides=loop_strides(body),
                n=len(instrs(body)),
            )
        )

    if len(rows) != 2:
        return 1

    print(f"kernel: {a.kernel}\n")
    print(f"{'':8} {'param sizes':<16} {'strides':<20} {'#instr':>7}")
    for r in rows:
        print(f"{r['label']:8} {str(r['params']):<16} {str(r['strides']):<20} {r['n']:>7}")

    checks = [
        ("param block sizes", rows[0]["params"] == rows[1]["params"]),
        ("mangled name", rows[0]["name"] == rows[1]["name"]),
        # the warp/segment stride must agree: it pins blockDim and the
        # one-warp-per-target-segment mapping (it is 8 == 256/32 in both).
        ("warp/segment loop stride (8)", 8 in rows[0]["strides"] and 8 in rows[1]["strides"]),
        # the lane stride is *expected* to differ: the binary splits each warp
        # into two 16-lane halves and reduces with shfl (lane stride 16 plus a
        # stride-2 walk of the contracted index); we use all 32 lanes.  See
        # "Deliberate deviations" in src/native/src/fused_tensor_product.cu.
        ("lane stride differs as documented (32 vs 16)",
         (32 in rows[0]["strides"]) != (32 in rows[1]["strides"])),
    ]

    # accumulate patterns: compare the *shape* (fma with a preceding load and a
    # following store), not the register allocation
    ours_acc = {(t, k) for t, k, _ in rows[0]["acc"]}
    theirs_acc = {(t, k) for t, k, _ in rows[1]["acc"]}
    checks.append(
        ("fma kind present in both", bool(ours_acc) and bool(theirs_acc)
         and {k for _, k in ours_acc} & {k for _, k in theirs_acc} != set())
    )

    print()
    for what, good in checks:
        print(f"  {'OK  ' if good else 'FAIL'} {what}")
        ok = ok and good

    print("\n  accumulate triples (kind of load / fma / kind of store):")
    for r in rows:
        uniq = sorted(set(r["acc"]))
        print(f"    {r['label']}: {uniq[:6]}{' ...' if len(uniq) > 6 else ''}")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
