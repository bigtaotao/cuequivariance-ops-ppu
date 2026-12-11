#!/usr/bin/env python3
"""Slice .entry blocks out of a (huge) `cuobjdump -ptx` dump.

Usage:
  ptxslice.py list  <dump> [--pattern RE]
  ptxslice.py get   <dump> [--pattern RE] [--nth K] [-o OUT]
  ptxslice.py names <dump>            # unique mangled entry names

The dump format (from cuobjdump) repeats per-arch fatbin sections; each PTX
section contains ``.visible .entry NAME(`` ... ``\n}\n`` blocks.  Identical
entries therefore appear several times (once per arch section); ``--nth``
selects which occurrence to emit (default 0).
"""
import argparse
import re
import sys

ENTRY_START = re.compile(rb"^\.(?:visible\s+|weak\s+)*\.entry\s", re.M)
NAME_RE = re.compile(rb"\.(?:visible\s+|weak\s+)*\.entry\s+([^\s(]+)")


def _block_end(data, nl):
    """Return the offset just past the closing brace of an .entry body.

    Inline PTX scopes (``{ .reg .u64 %tmp; ... }``) are balanced, so a plain
    brace counter finds the real end of the entry body.
    """
    depth = 0
    i = nl
    n = len(data)
    started = False
    while i < n:
        c = data[i]
        if c == 0x7B:  # '{'
            depth += 1
            started = True
        elif c == 0x7D:  # '}'
            depth -= 1
            if started and depth == 0:
                return i + 1
        i += 1
    return n


def iter_entries(path):
    """Yield (name, start, end) for every .entry block in the dump."""
    with open(path, "rb") as f:
        data = f.read()
    starts = [m.start() for m in ENTRY_START.finditer(data)]
    for i, s in enumerate(starts):
        nl = data.index(b"\n", s)
        m = NAME_RE.match(data, s)
        name = m.group(1).decode() if m else "<unknown>"
        # block ends at the matching closing brace of the entry body, i.e. the
        # first line that is exactly "}" at column 0 *after* brace depth returns
        # to zero.  Inline PTX scopes (`{ .reg .u64 %tmp; ... }`) also end with a
        # "}" line, so a naive search stops too early.
        end = _block_end(data, nl)
        yield name, s, end


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "get", "names"])
    ap.add_argument("dump")
    ap.add_argument("--pattern", default=None, help="regex on mangled name")
    ap.add_argument("--nth", type=int, default=0)
    ap.add_argument("-o", "--out", default=None)
    a = ap.parse_args()

    rx = re.compile(a.pattern) if a.pattern else None
    if a.cmd == "names":
        seen = {}
        for name, _, _ in iter_entries(a.dump):
            if rx and not rx.search(name):
                continue
            seen[name] = seen.get(name, 0) + 1
        for k in sorted(seen):
            print(seen[k], k, sep="\t")
        return
    if a.cmd == "list":
        n = 0
        for name, s, e in iter_entries(a.dump):
            if rx and not rx.search(name):
                continue
            n += 1
            print(n - 1, s, e - s, name)
        return
    # get
    hit = -1
    with open(a.dump, "rb") as f:
        for name, s, e in iter_entries(a.dump):
            if rx and not rx.search(name):
                continue
            hit += 1
            if hit != a.nth:
                continue
            f.seek(s)
            blob = f.read(e - s)
            if a.out:
                with open(a.out, "wb") as g:
                    g.write(blob)
                print(f"wrote {len(blob)} bytes to {a.out}", file=sys.stderr)
            else:
                sys.stdout.write(blob.decode("utf8", "replace"))
            return
    print(f"pattern {a.pattern!r} not found (nth={a.nth})", file=sys.stderr)
    sys.exit(1)


if __name__ == "__main__":
    main()
