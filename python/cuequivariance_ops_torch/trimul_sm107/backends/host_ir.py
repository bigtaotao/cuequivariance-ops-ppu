# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
# ruff: noqa


"""The compiled host function's launch sequence, read from its lowered host IR (LLVM dialect whose only externs
are the runtime shims): per `_cudaLaunchKernelEx` call in program order, the kernel symbol, the static block dims,
the dynamic shared memory and the launch attributes (id -> first value word).  Pure text parsing, DSL-free."""

import re
from dataclasses import dataclass

CONFIG_TYPE = "struct<(array<3 x i32>, array<3 x i32>, i64, ptr, ptr, i32)>"  # CUlaunchConfig: grid, block, smem, stream, attrs, n
ATTRIBUTE_TYPE = (
    "struct<(i32, array<4 x i8>, array<64 x i8>)>"  # CUlaunchAttribute: id, pad, value
)
ATTR_CLUSTER_DIMENSION = 4
ATTR_PROGRAMMATIC_STREAM_SERIALIZATION = 6
_DEF = re.compile(r"^\s*(%[\w#]+) = (.*)$")
_STORE = re.compile(r"^\s*llvm\.store (%[\w#]+), (%[\w#]+) :")
_LAUNCH = re.compile(
    r"^\s*%[\w#]+ = llvm\.call @_cudaLaunchKernelEx\((%[\w#]+), (%[\w#]+), (%[\w#]+)\)"
)
_FUNC = re.compile(r"^\s*llvm\.func @(\S+)\(")


@dataclass(frozen=True)
class Launch:
    symbol: str
    block: tuple  # (x, y, z)
    smem: int  # dynamic shared memory bytes
    attributes: dict  # CUlaunchAttributeID -> the value words stored ((x, y, z) for CLUSTER_DIMENSION, (1,) for the PDL flag)

    @property
    def cluster(self):
        return tuple(self.attributes.get(ATTR_CLUSTER_DIMENSION, (1, 1, 1)))

    @property
    def pdl(self):
        # the DSL always writes the serialization attribute; the policy is its value (1 under PDL, 0 for an OFF build)
        return self.attributes.get(ATTR_PROGRAMMATIC_STREAM_SERIALIZATION, (0,)) == (1,)


def _constant(defs, name):
    d = defs.get(name)
    m = d and re.match(r"llvm\.mlir\.constant\((-?\d+) :", d)
    if not m:
        raise ValueError(f"{name} is not an integer constant: {d}")
    return int(m.group(1))


def _gep(defs, name):
    """(base, [indices]) of a getelementptr definition, else None."""
    d = defs.get(name)
    m = d and re.match(r"llvm\.getelementptr (%[\w#]+)\[([^\]]*)\]", d)
    return (m.group(1), [i.strip() for i in m.group(2).split(",")]) if m else None


def _function_bodies(text):
    """(name, lines) of every llvm.func with a body."""
    out, name, body = [], None, []
    for line in text.splitlines():
        m = _FUNC.match(line)
        if m and line.rstrip().endswith("{"):
            if name is not None:
                out.append((name, body))
            name, body = m.group(1), []
        elif name is not None:
            body.append(line)
    if name is not None:
        out.append((name, body))
    return out


def launches(ir_text, function=None):
    """The Launch records of the function whose name contains `function` (the only function with launches when None)."""
    bodies = [
        (n, b) for n, b in _function_bodies(ir_text) if any(_LAUNCH.match(l) for l in b)
    ]
    if function is not None:
        bodies = [(n, b) for n, b in bodies if function in n]
    if len(bodies) != 1:
        raise ValueError(
            f"expected one host function with launches, found {[n[:60] for n, _ in bodies]}"
        )
    lines = bodies[0][1]
    defs = {}
    stores = []  # (value, pointer) in order
    for l in lines:
        m = _DEF.match(l)
        if m:
            defs[m.group(1)] = m.group(2)
        m = _STORE.match(l)
        if m:
            stores.append((m.group(1), m.group(2)))
    stored_into = {}
    for v, p in stores:
        stored_into.setdefault(p, []).append(v)

    def resolve_config(cfg_value):
        """A config value = load(gep arr[0, 0]); the config struct was stored through another gep arr[0, 0]."""
        d = defs.get(cfg_value, "")
        m = re.match(r"llvm\.load (%[\w#]+)", d)
        if not m:
            raise ValueError(f"launch config {cfg_value} is not a load: {d}")
        g = _gep(defs, m.group(1))
        if not g:
            raise ValueError(f"launch config pointer {m.group(1)} is not a gep")
        arr = g[0]
        for p, vals in stored_into.items():
            gp = _gep(defs, p)
            if gp and gp[0] == arr and gp[1] == g[1]:
                for v in vals:
                    if CONFIG_TYPE in defs.get(v, ""):
                        return v
        raise ValueError(f"no config struct stored into {arr}")

    def field_store(cfg, indices):
        for p, vals in stored_into.items():
            g = _gep(defs, p)
            if g and g[0] == cfg and g[1] == indices:
                return vals[-1]
        raise ValueError(f"config {cfg}: no store into field {indices}")

    # attribute entries are written through pointers loaded from the config: associate them with the config whose
    # attrs array they index (entry = gep attrs[%i]; id at [0, 0]; the value at [0, 2], as words [0, k] of it)
    attr_arrays = {}  # attrs alloca -> [(which, word, value)] in store order
    for p, vals in stored_into.items():
        g = _gep(defs, p)
        if not g:
            continue
        word = "0"
        if ATTRIBUTE_TYPE not in defs.get(
            p, ""
        ):  # a value word: gep (gep entry[0, 2])[0, k]
            outer = _gep(defs, g[0])
            if (
                not outer
                or outer[1] != ["0", "2"]
                or ATTRIBUTE_TYPE not in defs.get(g[0], "")
                or len(g[1]) != 2
            ):
                continue
            word, g = g[1][1], outer
        if g[1] not in (["0", "0"], ["0", "2"]):
            continue
        entry = _gep(defs, g[0])
        if not entry:
            continue
        base = entry[0]
        for _ in range(8):  # load(gep cfg[0, 4]) -> the attrs alloca stored there
            d = defs.get(base, "")
            m = re.match(r"llvm\.load (%[\w#]+)", d)
            if m:
                g2 = _gep(defs, m.group(1))
                if g2 and g2[1] == ["0", "4"]:
                    base = field_store(resolve_config(g2[0]), ["0", "4"])
                    break
                base = m.group(1)
                continue
            g2 = _gep(defs, base)
            if g2:
                base = g2[0]
                continue
            break
        attr_arrays.setdefault(base, []).append((g[1][1], word, vals[-1]))
    out = []
    for l in lines:
        m = _LAUNCH.match(l)
        if not m:
            continue
        cfg_value, fn, _args = m.groups()
        fd = defs.get(fn, "")
        mk = re.match(r"llvm\.load (%[\w#]+)", fd)
        ms = mk and re.match(
            r"llvm\.mlir\.addressof @kernels_(\S+)", defs.get(mk.group(1), "")
        )
        if not ms:
            raise ValueError(
                f"launch {fn}: kernel handle does not come from a @kernels_ global ({fd})"
            )
        cfg = resolve_config(cfg_value)
        block = tuple(
            _constant(defs, field_store(cfg, ["0", "1", str(k)])) for k in range(3)
        )
        smem = _constant(defs, field_store(cfg, ["0", "2"]))
        attrs_alloca = field_store(cfg, ["0", "4"])
        entries = attr_arrays.get(attrs_alloca, [])
        attributes, current = {}, None
        for which, word, v in entries:
            if which == "0":
                current = _constant(defs, v)
                attributes.setdefault(current, {})
            elif current is not None:
                attributes[current][int(word)] = _constant(defs, v)
        out.append(
            Launch(
                ms.group(1),
                block,
                smem,
                {k: tuple(v[w] for w in sorted(v)) for k, v in attributes.items()},
            )
        )
    return tuple(out)
