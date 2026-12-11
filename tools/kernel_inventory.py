#!/usr/bin/env python3
"""kernel_inventory.py -- join the PTX index with the SASS report and produce a
per-kernel inventory (CSV + JSON) plus a per-family summary.

Inputs (all produced by the other two tools):
  decomp/ptx/index.json           from split_ptx.py
  decomp/inventory/sass.json      from sass_report.py

Outputs:
  decomp/inventory/kernels.csv
  decomp/inventory/kernels.json
  decomp/inventory/families.json

Classification is by mangled/demangled name only -- nothing is guessed.  Where a
field cannot be derived from the artefacts it is left empty (CSV) / null (JSON).
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import re
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

# ConnectionModeT as documented in cuequivariance_ops/common/common.hpp
CONNECTION_MODES = {
    0: "kUVW", 1: "k1VW", 2: "kU1W", 3: "kUVU", 4: "kUVV", 5: "kUUW",
    6: "kUUU", 7: "kUVUV", 8: "k1V1V", 9: "kU1U1", 10: "kUUVV",
}
DTYPES = {"float", "double", "__half", "__nv_bfloat16", "int", "long", "char",
          "unsigned char", "short", "bool", "long long", "unsigned int"}

# ---------------------------------------------------------------------------
# family classification: ordered (regex, family).  The first match wins.
# ---------------------------------------------------------------------------
FAMILIES: List[Tuple[str, str]] = [
    (r"_ZN3cub|cub::",                                          "cub"),
    (r"fused_tensor_product_fwd_fallback_kernel",                "fused_tensor_product_fallback_fwd"),
    (r"fused_tensor_product_fallback_bwd_bwd_kernel",            "fused_tensor_product_fallback_bwd_bwd"),
    (r"fused_tensor_product_fallback_bwd_kernel",                "fused_tensor_product_fallback_bwd"),
    (r"fused_tensor_product_fwd_kernel",                         "fused_tensor_product_fwd"),
    (r"fused_tensor_product_bwd_bwd_kernel",                     "fused_tensor_product_bwd_bwd"),
    (r"fused_tensor_product_bwd_kernel",                         "fused_tensor_product_bwd"),
    (r"segmented_transpose_fallback_kernel",                     "segmented_transpose_fallback"),
    (r"segmented_transpose_kernel",                              "segmented_transpose"),
    (r"indexed_linear",                                          "indexed_linear"),
    (r"index_grouping",                                          "index_grouping"),
    (r"uniform_1d",                                              "uniform_1d_jit"),
    (r"cudnn|native_sm\d+_fprop|convert_d[qb]|compute_dot_do_o|mask_check",
                                                                  "fmha_cudnn"),
    (r"_ZN7cutlass|cutlass::",                                   "triangle_mxfp8"),
]

FEATURE_COLS = ["mma_sync", "wgmma", "tcgen05_mma", "tcgen05_tmem", "tcgen05_cp",
                "tma", "cp_async", "ldmatrix", "atomic", "red", "f32x2",
                "bf16_convert", "f16_convert", "fp8"]


def family_of(mangled: str, demangled: str) -> str:
    hay = mangled + " " + demangled
    for rx, fam in FAMILIES:
        if re.search(rx, hay):
            return fam
    return "misc"


def kernel_template_args(demangled: str) -> List[str]:
    """Top-level template arguments of the kernel function itself.

    `demangled` looks like
        void kernelcatcher::tensor_product::fused_tensor_product_fwd_kernel<
            float, float, float, float, float,
            (kernelcatcher::tensor_product::ConnectionModeT)0, 8, false>(
            kernelcatcher::...params<float,...>, ...)
    We take the '<...>' that immediately follows the kernel name, i.e. the first
    top-level angle bracket group of the *function* (parameter types that follow
    the closing ')' are ignored because they are after the first matched '>').
    """
    # find first '<' followed by something that is not part of a '::<'
    start = None
    for m in re.finditer(r"<", demangled):
        start = m.start()
        break
    if start is None:
        return []
    depth = 0
    for i in range(start, len(demangled)):
        c = demangled[i]
        if c == "<":
            depth += 1
        elif c == ">":
            depth -= 1
            if depth == 0:
                inner = demangled[start + 1:i]
                return split_top_level(inner)
    return []


def split_top_level(text: str) -> List[str]:
    parts, depth, cur = [], 0, []
    for c in text:
        if c in "<([" :
            depth += 1
        elif c in ">)]":
            depth -= 1
        if c == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(c)
    if cur:
        parts.append("".join(cur).strip())
    return [p for p in parts if p]


def parse_template(args: List[str]) -> dict:
    dtypes, ints, bools, modes, other = [], [], [], [], []
    for a in args:
        a2 = a.strip()
        if a2 in DTYPES:
            dtypes.append(a2)
            continue
        m = re.match(r"\(kernelcatcher::tensor_product::ConnectionModeT\)(\d+)", a2)
        if m:
            modes.append(int(m.group(1)))
            continue
        if re.fullmatch(r"-?\d+", a2):
            ints.append(int(a2))
            continue
        if a2 in ("true", "false"):
            bools.append(a2 == "true")
            continue
        other.append(a2)
    return {"dtypes": dtypes, "ints": ints, "bools": bools, "modes": modes,
            "other": other}


def demangle(names: List[str]) -> Dict[str, str]:
    """One c++filt call for all names (fast, no per-name process spawn)."""
    if not names:
        return {}
    proc = subprocess.run(["c++filt"], input="\n".join(names) + "\n",
                          capture_output=True, text=True, check=True)
    out = proc.stdout.splitlines()
    return {n: (out[i] if i < len(out) else n) for i, n in enumerate(names)}


def load_ptx(index_path: str) -> Dict[str, dict]:
    with open(index_path, encoding="utf-8") as fh:
        data = json.load(fh)
    per: Dict[str, dict] = {}
    for e in data["entries"]:
        r = per.setdefault(e["name"], {
            "name": e["name"], "archs": [], "n_params": e["n_params"],
            "param_bytes": e["param_bytes"], "params": e["params"],
            "regs": e["regs"], "maxntid": e["maxntid"], "reqntid": e["reqntid"],
            "maxnreg": e["maxnreg"], "extern_shared": e["extern_shared"],
            "static_shared_bytes": e["static_shared_bytes"],
            "shared_symbols": e["shared_symbols"], "files": {},
        })
        r["archs"].append(e["arch"])
        r["files"][e["arch"]] = e["file"]
    for r in per.values():
        r["archs"] = sorted(set(r["archs"]))
    return per


def load_res_usage(path: str) -> Dict[str, dict]:
    """name -> {arch: resources} from a `cuobjdump -res-usage` dump.

    Used as a fallback for kernels that exist only in a `.f`/`sm_107a` slice, for
    which `sass.json` (built from the sm_90/sm_100 SASS dumps) has no record.
    """
    import re as _re
    per: Dict[str, dict] = collections.defaultdict(dict)
    arch = "unknown"
    pending = None
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = _re.match(r"^arch = (\S+)", line)
            if m:
                arch = m.group(1)
                continue
            m = _re.match(r"^\s*Function (\S+):\s*$", line)
            if m:
                pending = m.group(1)
                continue
            if pending and "REG:" in line:
                kv = {k: int(v) for k, v in _re.findall(r"([A-Z][A-Z0-9_\[\]]*):(\d+)", line)}
                per[pending][arch] = {
                    "reg": kv.get("REG"), "stack": kv.get("STACK"),
                    "shared": kv.get("SHARED"), "local": kv.get("LOCAL"),
                    "const0": kv.get("CONSTANT[0]"),
                }
                pending = None
    return per


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ptx-index", default="decomp/ptx/index.json")
    ap.add_argument("--sass", default="decomp/inventory/sass.json")
    ap.add_argument("--res-usage", default="decomp/res_usage.all.txt",
                    help="raw res-usage dump, fallback for kernels absent from sass.json")
    ap.add_argument("-o", "--outdir", default="decomp/inventory")
    args = ap.parse_args()

    ptx = load_ptx(args.ptx_index)
    with open(args.sass, encoding="utf-8") as fh:
        sass = json.load(fh)["records"]
    sass_by_name: Dict[str, Dict[str, dict]] = collections.defaultdict(dict)
    for r in sass:
        sass_by_name[r["name"]][r["arch"]] = r

    all_names = sorted(set(ptx) | set(sass_by_name))
    dem = demangle(all_names)
    res_all = load_res_usage(args.res_usage) if os.path.exists(args.res_usage) else {}

    rows = []
    for name in all_names:
        d = dem.get(name, name)
        fam = family_of(name, d)
        targs = kernel_template_args(d)
        tp = parse_template(targs)
        p = ptx.get(name, {})
        s90 = sass_by_name.get(name, {}).get("sm_90")
        s100 = sass_by_name.get(name, {}).get("sm_100")
        # authoritative resources: prefer whatever arch is present, keep all
        res_by_arch = {}
        for arch, rec in sass_by_name.get(name, {}).items():
            if rec.get("res"):
                res_by_arch[arch] = rec["res"]
        res_arch = None
        ref = res_by_arch.get("sm_90") or (next(iter(res_by_arch.values())) if res_by_arch else None)
        if ref is not None:
            res_arch = "sm_90" if "sm_90" in res_by_arch else next(iter(res_by_arch))
        elif name in res_all:
            # kernel exists only in an arch-conditional slice (sm_100f / sm_107a / ...)
            res_arch = next(iter(res_all[name]))
            ref = res_all[name][res_arch]
            res_by_arch = dict(res_all[name])

        tags = set()
        for rec in (s90, s100):
            if rec:
                tags.update(rec.get("tags", []))

        row = {
            "name": name,
            "demangled": d,
            "family": fam,
            "dtype_args": tp["dtypes"],
            "connection_mode_id": tp["modes"][0] if tp["modes"] else None,
            "connection_mode": CONNECTION_MODES.get(tp["modes"][0]) if tp["modes"] else None,
            "tmpl_ints": tp["ints"],
            "tmpl_bools": tp["bools"],
            "tmpl_other": tp["other"],
            "n_params": p.get("n_params"),
            "param_bytes": p.get("param_bytes"),
            "ptx_regs_b32": p.get("regs", {}).get("b32"),
            "ptx_regs_b64": p.get("regs", {}).get("b64"),
            "maxntid": p.get("maxntid"),
            "extern_shared": p.get("extern_shared"),
            "static_shared_bytes": p.get("static_shared_bytes"),
            "archs_ptx": p.get("archs", []),
            "sass_archs": sorted(sass_by_name.get(name, {})),
            "instrs_sm90": s90["instrs"] if s90 else None,
            "instrs_sm90_no_nop": (s90["instrs"] - s90["nops"]) if s90 else None,
            "max_reg_sm90": s90["max_reg"] if s90 else None,
            "instrs_sm100": s100["instrs"] if s100 else None,
            "instrs_sm100_no_nop": (s100["instrs"] - s100["nops"]) if s100 else None,
            "max_reg_sm100": s100["max_reg"] if s100 else None,
            "reg": (ref or {}).get("reg"),
            "stack": (ref or {}).get("stack"),
            "smem": (ref or {}).get("shared"),
            "local": (ref or {}).get("local"),
            "res_by_arch": res_by_arch,
            "res_arch": res_arch,
            "tags": sorted(tags),
            "features": {f: any(f in (sass_by_name.get(name, {}).get(a, {}).get("tags") or [])
                                for a in ("sm_90", "sm_100")) for f in FEATURE_COLS},
            "file_example": (p.get("files", {}) or {}).get("sm_100"),
        }
        rows.append(row)

    os.makedirs(args.outdir, exist_ok=True)
    csv_path = os.path.join(args.outdir, "kernels.csv")
    cols = ["name", "family", "demangled", "dtype_args", "connection_mode",
            "connection_mode_id", "tmpl_ints", "tmpl_bools", "n_params",
            "param_bytes", "ptx_regs_b32", "ptx_regs_b64", "maxntid",
            "extern_shared", "static_shared_bytes", "archs_ptx", "sass_archs",
            "instrs_sm90", "instrs_sm90_no_nop", "max_reg_sm90",
            "instrs_sm100", "instrs_sm100_no_nop", "max_reg_sm100",
            "reg", "stack", "smem", "tags", "file_example"]
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            out = []
            for c in cols:
                v = r[c]
                if isinstance(v, list):
                    v = ";".join(str(x) for x in v)
                elif isinstance(v, bool):
                    v = "1" if v else "0"
                out.append("" if v is None else v)
            w.writerow(out)

    with open(os.path.join(args.outdir, "kernels.json"), "w", encoding="utf-8") as fh:
        json.dump({"n_kernels": len(rows),
                   "note": "reg/stack/smem come from cuobjdump -res-usage (authoritative, "
                           "taken for sm_90 when available); instrs_* are SASS instruction "
                           "counts from the sm_90 / sm_100 SASS dumps",
                   "kernels": rows}, fh, indent=1)

    # ---- per-family summary ------------------------------------------------
    fams: Dict[str, List[dict]] = collections.defaultdict(list)
    for r in rows:
        fams[r["family"]].append(r)

    def rng(vals):
        vals = [v for v in vals if isinstance(v, int)]
        return [min(vals), max(vals)] if vals else None

    summary = {}
    for fam, rs in sorted(fams.items(), key=lambda kv: -len(kv[1])):
        archs = sorted({a for r in rs for a in r["archs_ptx"]})
        tc = sorted({t for r in rs for t in r["tags"]
                     if t in ("mma_sync", "tcgen05_mma", "wgmma", "tcgen05_tmem")})
        summary[fam] = {
            "n_kernels": len(rs),
            "archs_ptx": archs,
            "n_with_sm90_sass": sum(1 for r in rs if r["instrs_sm90"] is not None),
            "n_with_sm100_sass": sum(1 for r in rs if r["instrs_sm100"] is not None),
            "reg_range": rng([r["reg"] for r in rs]),
            "stack_range": rng([r["stack"] for r in rs]),
            "smem_range": rng([r["smem"] for r in rs]),
            "instr_range_sm90": rng([r["instrs_sm90_no_nop"] for r in rs]),
            "instr_range_sm100": rng([r["instrs_sm100_no_nop"] for r in rs]),
            "dtypes": sorted({t for r in rs for t in r["dtype_args"]}),
            "connection_modes": sorted({r["connection_mode"] for r in rs
                                        if r["connection_mode"]}),
            "tensor_core_tags": tc,
            "n_tensor_core": sum(1 for r in rs if any(
                r["features"].get(k) for k in ("mma_sync", "tcgen05_mma", "wgmma"))),
            "tag_counts": dict(collections.Counter(t for r in rs for t in r["tags"])),
        }
    with open(os.path.join(args.outdir, "families.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)

    print(f"kernels: {len(rows)}  families: {len(fams)}")
    for fam, s in summary.items():
        print(f"  {fam:38s} n={s['n_kernels']:4d} archs={len(s['archs_ptx'])} "
              f"reg={s['reg_range']} smem={s['smem_range']} "
              f"instr90={s['instr_range_sm90']} tc={s['n_tensor_core']}")
    print(f"wrote {csv_path}, kernels.json, families.json in {args.outdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
