#!/usr/bin/env python3
"""split_ptx.py -- split a concatenated `cuobjdump -ptx` dump into one file per
kernel entry, plus a machine readable index.

Input  : a text file produced by `cuobjdump -ptx <lib>.so` (may contain several
         "Fatbin ptx code:" sections, each with its own `.version`/`.target`,
         and interleaved "Fatbin elf code:" headers that contain no PTX).
Output : <outdir>/<arch>/<mangled>.ptx        (one kernel body, verbatim)
         <outdir>/index.json                  (one record per extracted entry)

Only the standard library is used. The input is streamed line by line so the
133 MB dump never has to live in memory as one string.

Per-entry metadata that we can read straight out of PTX:
  * .param list            -> param count, param byte size (cuobjdump prints
                              by-value structs as `.param .align N .b8 x[SZ]`)
  * .reg declarations       -> declared virtual register counts (NOT the final
                              SASS register allocation -- use res-usage for that)
  * .maxntid / .reqntid / .maxnreg
  * .local declarations     -> PTX-visible local frame (usually empty)
  * module-scope `.shared`/`.extern .shared` symbols referenced by the body
                              -> static shared bytes / dynamic-shared flag
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import lzma
import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional

RE_FATBIN = re.compile(r"^Fatbin (ptx|elf) code:")
RE_ARCH = re.compile(r"^arch = (\S+)")
RE_VERSION = re.compile(r"^\.version\s+(\S+)")
RE_TARGET = re.compile(r"^\.target\s+(\S+)")
RE_ENTRY = re.compile(r"^(\.visible\s+)?\.entry\s+([^\s(]+)\s*\(")
RE_PARAM = re.compile(r"^\.param\s+(.*)$")
RE_REG = re.compile(r"^\.reg\s+\.(\w+)\s+%(\w+)<(\d+)>")
RE_LOCAL = re.compile(r"^\.local\s+(.*)$")
RE_MAXNTID = re.compile(r"^\.maxntid\s+(\d+)(?:\s*,\s*(\d+)(?:\s*,\s*(\d+))?)?")
RE_REQNTID = re.compile(r"^\.reqntid\s+(\d+)(?:\s*,\s*(\d+)(?:\s*,\s*(\d+))?)?")
RE_MAXNREG = re.compile(r"^\.maxnreg\s+(\d+)")
# module scope shared declarations, e.g.
#   .shared .align 16 .b8 _Z...E12temp_storage[30208];
#   .extern .shared .align 16 .b8 _ZN...8smem_tmpE[];
RE_SHARED = re.compile(r"^(\.extern\s+)?\.shared\s+(?:\.align\s+(\d+)\s+)?\.(\w+)\s+([A-Za-z0-9_$.]+)\s*\[\s*(\d*)\s*\]")

TYPE_BYTES = {
    "u8": 1, "s8": 1, "b8": 1,
    "u16": 2, "s16": 2, "b16": 2, "f16": 2,
    "u32": 4, "s32": 4, "b32": 4, "f32": 4,
    "u64": 8, "s64": 8, "b64": 8, "f64": 8,
    "pred": 1,
}


@dataclass
class Module:
    """One `Fatbin ptx code:` section: a PTX module with one .target."""
    section: int
    arch: str
    version: str = ""
    target: str = ""
    shared: Dict[str, int] = field(default_factory=dict)      # symbol -> bytes
    extern_shared: set = field(default_factory=set)           # symbol names


def open_text(path: str):
    """Open a plain / .gz / .xz text file for streaming reads."""
    if path.endswith(".xz"):
        return lzma.open(path, "rt", encoding="utf-8", errors="replace")
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def sanitize(name: str, maxlen: int = 180) -> str:
    """Filesystem safe, length bounded file stem for a mangled symbol."""
    safe = name.replace("/", "_")
    if len(safe) <= maxlen:
        return safe
    h = hashlib.sha1(name.encode()).hexdigest()[:12]
    return f"{safe[:maxlen - 14]}__{h}"


def parse_param(text: str):
    """Parse one `.param ...` declaration -> (type, bytes, is_ptr, align).

    cuobjdump prints by-value structs as `.param .align 16 .b8 <name>[32],`
    where the byte count sits in the array suffix of the *symbol* token, so the
    dimension has to be looked up independently of the type token.
    """
    toks = text.split()
    typ = None
    for t in toks:
        if t.startswith(".") and t[1:] in TYPE_BYTES:
            typ = t[1:]
            break
    is_ptr = ".ptr" in toks
    m = re.search(r"\.align\s+(\d+)", text)
    align = int(m.group(1)) if m else None
    m = re.search(r"\[\s*(\d+)\s*\]", text)
    dim = int(m.group(1)) if m else 1
    nbytes = TYPE_BYTES[typ] * dim if typ else None
    return typ, nbytes, is_ptr, align


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="concatenated cuobjdump -ptx output")
    ap.add_argument("-o", "--outdir", default="decomp/ptx", help="output directory")
    ap.add_argument("--index", default=None,
                    help="index json path (default <outdir>/index.json)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    index_path = args.index or os.path.join(args.outdir, "index.json")
    os.makedirs(args.outdir, exist_ok=True)

    entries: List[dict] = []
    mod: Optional[Module] = None
    section = -1
    in_ptx = False

    cur = None            # dict while inside an entry
    cur_lines: List[str] = []
    cur_depth = 0          # brace depth inside the entry body (PTX emits
                          # `{ .reg ... }` scoped blocks, so a line that is
                          # exactly "}" does NOT necessarily end the kernel)
    written: Dict[str, str] = {}   # relative path -> sha1 (collision detection)

    def finalize(entry: dict, lines: List[str]) -> None:
        """Write the .ptx file for one entry and append its index record."""
        body = "".join(lines)
        sha = hashlib.sha1(body.encode()).hexdigest()
        arch = entry["arch"]
        adir = os.path.join(args.outdir, arch)
        os.makedirs(adir, exist_ok=True)
        stem = sanitize(entry["name"])
        rel = os.path.join(arch, stem + ".ptx")
        n = 1
        while rel in written and written[rel] != sha:
            n += 1
            rel = os.path.join(arch, f"{stem}__v{n}.ptx")
        if rel not in written:
            with open(os.path.join(args.outdir, rel), "w", encoding="utf-8") as fh:
                fh.write(body)
            written[rel] = sha
        entry["file"] = rel
        entry["sha1"] = sha
        entry["n_lines"] = len(lines)
        entry["n_bytes"] = len(body)
        entries.append(entry)

    with open_text(args.input) as fh:
        for line in fh:
            # ---- section / module bookkeeping -------------------------------
            m = RE_FATBIN.match(line)
            if m:
                if cur is not None:                     # unterminated entry
                    finalize(cur, cur_lines)
                    cur, cur_lines = None, []
                in_ptx = (m.group(1) == "ptx")
                section += 1
                mod = None
                continue
            if not in_ptx:
                continue
            m = RE_ARCH.match(line)
            if m:
                mod = Module(section=section, arch=m.group(1))
                continue
            if mod is None:
                continue
            m = RE_VERSION.match(line)
            if m:
                mod.version = m.group(1)
                continue
            m = RE_TARGET.match(line)
            if m:
                mod.target = m.group(1)
                continue

            # ---- inside an entry body ---------------------------------------
            if cur is not None:
                cur_lines.append(line)
                s = line.strip()
                if s == "{":
                    cur_depth += 1
                elif s == "}":
                    cur_depth -= 1
                    if cur_depth <= 0:                   # end of the entry
                        finalize(cur, cur_lines)
                        cur, cur_lines, cur_depth = None, [], 0
                continue

            # ---- module level declarations ----------------------------------
            m = RE_SHARED.match(line)
            if m:
                is_extern = bool(m.group(1))
                sym = m.group(4)
                size = int(m.group(5)) if m.group(5) else 0
                if is_extern:
                    mod.extern_shared.add(sym)
                else:
                    mod.shared[sym] = max(size, 0)
                continue

            # ---- entry start ------------------------------------------------
            m = RE_ENTRY.match(line)
            if m:
                name = m.group(2)
                cur = {
                    "name": name,
                    "visible": bool(m.group(1)),
                    "arch": mod.arch,
                    "target": mod.target or mod.arch,
                    "ptx_version": mod.version,
                    "section": mod.section,
                    "params": [],
                    "param_bytes": 0,
                    "regs": {},
                    "local": [],
                    "maxntid": None,
                    "reqntid": None,
                    "maxnreg": None,
                    "shared_symbols": [],
                    "extern_shared": False,
                    "static_shared_bytes": 0,
                }
                cur_lines = [line]
                continue

    if cur is not None:
        finalize(cur, cur_lines)

    # `.param` lines sit between the `.entry foo(` line and the closing `)`, so
    # they are already part of the stored verbatim body; parse them from the
    # written file, which keeps the streaming loop simple.
    for e in entries:
        path = os.path.join(args.outdir, e["file"])
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
        params = []
        for line in text.splitlines():
            m = RE_PARAM.match(line)
            if m:
                typ, nbytes, is_ptr, align = parse_param(m.group(1))
                params.append({"type": typ, "bytes": nbytes, "ptr": is_ptr, "align": align})
            m = RE_REG.match(line)
            if m:
                e["regs"][m.group(1)] = e["regs"].get(m.group(1), 0) + int(m.group(3))
            m = RE_LOCAL.match(line)
            if m:
                e["local"].append(m.group(1).strip())
            m = RE_MAXNTID.match(line)
            if m:
                e["maxntid"] = [int(x) for x in m.groups() if x]
            m = RE_REQNTID.match(line)
            if m:
                e["reqntid"] = [int(x) for x in m.groups() if x]
            m = RE_MAXNREG.match(line)
            if m:
                e["maxnreg"] = int(m.group(1))
        e["params"] = params
        e["n_params"] = len(params)
        e["param_bytes"] = sum(p["bytes"] or 0 for p in params)
        e["param_bytes_known"] = sum(p["bytes"] or 0 for p in params if p["bytes"] is not None)

    # shared symbol attribution + module info, done after the fact so that
    # forward declarations later in the module are still visible.
    mod_shared: Dict[int, Dict[str, int]] = {}
    mod_extern: Dict[int, set] = {}
    for e in entries:
        mod_shared.setdefault(e["section"], {})
        mod_extern.setdefault(e["section"], set())
    with open_text(args.input) as fh:
        section = -1
        in_ptx = False
        for line in fh:
            m = RE_FATBIN.match(line)
            if m:
                in_ptx = m.group(1) == "ptx"
                section += 1
                continue
            if not in_ptx:
                continue
            m = RE_SHARED.match(line)
            if m:
                sym = m.group(4)
                if m.group(1):
                    mod_extern[section].add(sym)
                else:
                    mod_shared[section][sym] = int(m.group(5)) if m.group(5) else 0

    for e in entries:
        text = open(os.path.join(args.outdir, e["file"]), "r", encoding="utf-8").read()
        syms = []
        for sym, size in mod_shared.get(e["section"], {}).items():
            if sym in text:
                syms.append({"symbol": sym, "bytes": size})
        e["shared_symbols"] = syms
        e["static_shared_bytes"] = sum(s["bytes"] for s in syms)
        e["extern_shared"] = any(s in text for s in mod_extern.get(e["section"], set()))

    with open(index_path, "w", encoding="utf-8") as fh:
        json.dump({
            "source": os.path.abspath(args.input),
            "n_entries": len(entries),
            "entries": entries,
        }, fh, indent=1)

    if not args.quiet:
        by_arch: Dict[str, int] = {}
        for e in entries:
            by_arch[e["arch"]] = by_arch.get(e["arch"], 0) + 1
        print(f"wrote {len(entries)} entries under {args.outdir}")
        for a in sorted(by_arch):
            print(f"  {a:10s} {by_arch[a]:5d}")
        print(f"index: {index_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
