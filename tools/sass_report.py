#!/usr/bin/env python3
"""sass_report.py -- per-kernel report from a `cuobjdump -sass` dump, plus
authoritative register / stack / shared-memory numbers from
`cuobjdump -res-usage`.

Two independent parsers:

1. SASS text (`--sass`, repeatable)
     `cuobjdump -sass -arch sm_XX <lib>.so` prints, per function
         `\t\tFunction : <mangled_name>`
     followed by instruction lines of the form
         `        /*0010*/                   S2R R0, SR_TID.X ;   /* 0x... */`
     and a second hex-only comment line per instruction.  From that we take
         * instruction count (and the NOP-padded subset)
         * highest general/ uniform register index used (a *lower bound* on the
           real allocation -- use res-usage for the true value)
         * local-memory traffic (LDL/STL) as a stack-frame indicator
         * feature tags: MMA flavours, tcgen05, TMA, cp.async, ldmatrix,
           atomics/reductions, packed f32x2, fp8, f16/bf16 conversions
         * a small mnemonic histogram (top-N), useful for spotting e.g. `VIADD`
           integer-heavy kernels vs `FFMA`-heavy ones.

2. Resource usage (`--res-usage`, optional)
     `cuobjdump -res-usage <lib>.so` prints, per function,
         `  REG:10 STACK:0 SHARED:1024 LOCAL:0 CONSTANT[0]:536 ...`
     That is the authoritative per-arch register count, stack frame and static
     shared memory size, so it is what the inventory uses when available.

Usage
  python3 tools/sass_report.py --sass decomp/libcue_ops.sm90.sass \
      --res-usage decomp/res_usage.all.txt -o decomp/inventory/sass.json
"""
from __future__ import annotations

import argparse
import gzip
import json
import lzma
import os
import re
import sys
from collections import Counter
from typing import Dict, List, Optional


def open_text(path: str):
    """Open a plain / .gz / .xz text file for streaming reads."""
    if path.endswith(".xz"):
        return lzma.open(path, "rt", encoding="utf-8", errors="replace")
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")

RE_FATBIN = re.compile(r"^Fatbin (ptx|elf) code:")
RE_ARCH = re.compile(r"^arch = (\S+)")
RE_CODE_FOR = re.compile(r"^\tcode for (sm_\S+)")
RE_FUNC = re.compile(r"^\t\tFunction : (\S+)")
RE_INSTR = re.compile(r"^\s*/\*[0-9a-fA-F]{4}\*/\s+(?:@!?U?P\d+\s+)?([A-Z][A-Z0-9_.]*)")
RE_REGOP = re.compile(r"\bR(\d+)\b")
RE_UREGOP = re.compile(r"\bUR(\d+)\b")
# shared-memory operand with an immediate byte offset, e.g. `[R2+0x400]` or
# `[UR4+0x80]`; used as a *lower bound* on the per-kernel shared-memory footprint
RE_SMEM_IMM = re.compile(r"\[(?:UR?\d+)\+0x([0-9a-fA-F]+)\]")
SMEM_OPS = ("LDS", "STS", "LDSM", "STS", "UTMALDG", "UTMASTG", "LDGSTS")
# op-class counters: first matching prefix wins, so keep the list ordered
OPS_OF_INTEREST = [
    ("ffma", "FFMA"), ("ffma2", "FFMA2"), ("fadd", "FADD"), ("fmul", "FMUL"),
    ("lds", "LDS"), ("sts", "STS"), ("ldsm", "LDSM"),
    ("ldg", "LDG"), ("stg", "STG"), ("redg", "REDG"), ("atomg", "ATOM"),
    ("shfl", "SHFL"), ("bar", "BAR"), ("ldsm", "LDSM"), ("iadd", "IADD3"),
]
RE_RES_FUNC = re.compile(r"^\s*Function (\S+):\s*$")
RE_RES_KV = re.compile(r"([A-Z][A-Z0-9_\[\]]*):(\d+)")

# --- feature tags -------------------------------------------------------------
# Each entry: tag -> regex matched against the mnemonic (opcode) token only.
TAGS = {
    "mma_sync":      r"^(HMMA|IMMA|OMMA|QMMA|BMMA|DMMA)",
    "wgmma":         r"^(WGMMA|QGMMA)",
    "tcgen05_mma":   r"^UTC[A-Z]*MMA",       # UTCHMMA / UTCQMMA / ... (sm_100)
    "tcgen05_tmem":  r"^(LDTM|STTM)",        # tensor-memory load/store
    "tcgen05_cp":    r"^UTCCP",
    "tma":           r"^(UTMALDG|UTMASTG|UTMAREDG|UTMACCTL|UBLKCP)",
    "cp_async":      r"^LDGSTS",
    "ldmatrix":      r"^LDSM",
    "atomic":        r"^(ATOM|ATOMG|ATOMS|ATOMR)",
    "red":           r"^(RED(?!UX)|UTMAREDG)",   # global-memory reduction (red.global.add)
    "f32x2":         r"^(FADD2|FMUL2|FFMA2)$",
    "fp8":           r"(E4M3|E5M2|UE8M0)",
    "bf16_convert":  r"^(F2FP)",
    "f16_convert":   r"^(F2FP)$",
    "mufu":          r"^MUFU",
    "warp_vote":     r"^(VOTE|MATCH|REDUX)",
    "barrier":       r"^(BAR|BSSY|BSYNC|MEMBAR|DEPBAR|ERRBAR)",
}
TAG_RES = {k: re.compile(v) for k, v in TAGS.items()}
# bf16 vs f16 conversion needs the operand text, handled separately below.


def parse_sass(path: str) -> Dict[tuple, dict]:
    """Stream a cuobjdump -sass dump -> {(arch, name): record}."""
    out: Dict[tuple, dict] = {}
    arch = "unknown"
    in_elf = False
    cur: Optional[dict] = None
    hist: Optional[Counter] = None

    def flush():
        nonlocal cur, hist
        if cur is not None and hist is not None:
            cur["mnemonic_hist"] = dict(hist.most_common(12))
            m = re.match(r"^(__nv_bfloat16|float|double|__half|int|void)", "")
            out[(cur["arch"], cur["name"])] = cur
        cur, hist = None, None

    with open_text(path) as fh:
        for line in fh:
            m = RE_FATBIN.match(line)
            if m:
                in_elf = m.group(1) == "elf"
                continue
            m = RE_ARCH.match(line)
            if m:
                arch = m.group(1)
                continue
            m = RE_CODE_FOR.match(line)
            if m:
                arch = m.group(1)
                continue
            m = RE_FUNC.match(line)
            if m:
                flush()
                cur = {
                    "arch": arch,
                    "name": m.group(1),
                    "instrs": 0,
                    "nops": 0,
                    "max_reg": -1,
                    "max_ureg": -1,
                    "ldl": 0,
                    "stl": 0,
                    "smem_imm_max": 0,
                    "ops": {},
                    "tag_counts": {},
                }
                hist = Counter()
                continue
            if cur is None or not in_elf:
                continue
            m = RE_INSTR.match(line)
            if not m:
                continue
            op = m.group(1)
            cur["instrs"] += 1
            if op == "NOP":
                cur["nops"] += 1
            hist[op] += 1
            for tag, rx in TAG_RES.items():
                if rx.match(op):
                    cur["tag_counts"][tag] = cur["tag_counts"].get(tag, 0) + 1
            if "F2FP.BF16" in line:
                cur["tag_counts"]["bf16_convert"] = cur["tag_counts"].get("bf16_convert", 0) + 1
            elif "F2FP.F16" in line:
                cur["tag_counts"]["f16_convert"] = cur["tag_counts"].get("f16_convert", 0) + 1
            for r in RE_REGOP.findall(line):
                v = int(r)
                if v > cur["max_reg"]:
                    cur["max_reg"] = v
            for r in RE_UREGOP.findall(line):
                v = int(r)
                if v > cur["max_ureg"]:
                    cur["max_ureg"] = v
            if op.startswith("LDL"):
                cur["ldl"] += 1
            elif op.startswith("STL"):
                cur["stl"] += 1
            if op.startswith(SMEM_OPS):
                for h in RE_SMEM_IMM.findall(line):
                    v = int(h, 16)
                    if v > cur["smem_imm_max"]:
                        cur["smem_imm_max"] = v
            # coarse op-class counters (mnemonic prefix match)
            for cls, prefix in OPS_OF_INTEREST:
                if op.startswith(prefix):
                    cur["ops"][cls] = cur["ops"].get(cls, 0) + 1
                    break
    flush()
    return out


def parse_res_usage(path: str) -> Dict[tuple, dict]:
    """Stream `cuobjdump -res-usage` output -> {(arch, name): resources}."""
    out: Dict[tuple, dict] = {}
    arch = "unknown"
    pending: Optional[str] = None
    with open_text(path) as fh:
        for line in fh:
            m = RE_ARCH.match(line)
            if m:
                arch = m.group(1)
                continue
            m = RE_CODE_FOR.match(line)
            if m:
                arch = m.group(1)
                continue
            m = RE_RES_FUNC.match(line)
            if m:
                pending = m.group(1)
                continue
            if pending and "REG:" in line:
                kv = {k: int(v) for k, v in RE_RES_KV.findall(line)}
                out[(arch, pending)] = {
                    "reg": kv.get("REG"),
                    "stack": kv.get("STACK"),
                    "shared": kv.get("SHARED"),
                    "local": kv.get("LOCAL"),
                    "const0": kv.get("CONSTANT[0]"),
                    "texture": kv.get("TEXTURE"),
                    "surface": kv.get("SURFACE"),
                }
                pending = None
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sass", action="append", default=[], help="cuobjdump -sass dump")
    ap.add_argument("--res-usage", action="append", default=[],
                    help="cuobjdump -res-usage dump")
    ap.add_argument("-o", "--out", default="decomp/inventory/sass.json")
    ap.add_argument("--tsv", default=None, help="optional flat TSV output")
    args = ap.parse_args()

    if not args.sass:
        ap.error("at least one --sass dump is required")

    records: Dict[tuple, dict] = {}
    for path in args.sass:
        recs = parse_sass(path)
        for k, v in recs.items():
            if k in records:
                # same (arch,name) seen twice (e.g. sm_100 and sm_100f share a
                # dump): keep the larger, and remember both sources
                v["also_in"] = records[k].get("also_in", []) + [records[k]["source"]]
            v["source"] = os.path.basename(path)
            records[k] = v
        print(f"sass: {path}: {len(recs)} functions", file=sys.stderr)

    res: Dict[tuple, dict] = {}
    for path in args.res_usage:
        r = parse_res_usage(path)
        res.update(r)
        print(f"res-usage: {path}: {len(r)} functions", file=sys.stderr)

    for k, v in records.items():
        if k in res:
            v["res"] = res[k]
            v["regs_allocated"] = res[k]["reg"]
            v["stack_bytes"] = res[k]["stack"]
            v["shared_bytes"] = res[k]["shared"]
        else:
            v["res"] = None
            v["regs_allocated"] = None
            v["stack_bytes"] = None
            v["shared_bytes"] = None
        v["tags"] = sorted(v["tag_counts"])

    payload = {
        "records": [
            {**v, "instrs_no_nop": v["instrs"] - v["nops"]}
            for v in sorted(records.values(), key=lambda r: (r["arch"], -r["instrs"]))
        ]
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1)
    print(f"wrote {args.out}: {len(payload['records'])} records", file=sys.stderr)

    if args.tsv:
        with open(args.tsv, "w", encoding="utf-8") as fh:
            fh.write("arch\tname\tinstrs\tnops\tmax_reg\tregs_allocated\tstack\tshared\ttags\n")
            for r in payload["records"]:
                fh.write("\t".join(str(x) for x in (
                    r["arch"], r["name"], r["instrs"], r["nops"], r["max_reg"],
                    r["regs_allocated"], r["stack_bytes"], r["shared_bytes"],
                    ",".join(r["tags"]))) + "\n")
        print(f"wrote {args.tsv}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
