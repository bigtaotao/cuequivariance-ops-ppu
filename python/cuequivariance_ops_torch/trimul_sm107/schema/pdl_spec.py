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


"""The PDL chain as a structural proof anchored to emission (the PDL specification): the declaration of every
kernel's accesses by role and ordering class, and the checker (R1-R7) over the emission records of `dsl/emission.py`,
the kernel sources (guard analysis) and the PTX census.  Data and pure functions; DSL-free."""

import ast
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from .source_lines import statement_line
from .widths import GLocation


class Ordering(Enum):
    WAIT_ORDERED = "wait_ordered"  # after the role's own griddepcontrol.wait (or the kernel-wide one)
    INDEPENDENT = "independent"  # before any wait: a forward input (x, mask) only
    BARRIER_ORDERED = (
        "barrier_ordered"  # after an mbarrier edge whose producer role waited
    )
    HEAD_ORDERED = "head_ordered"  # a workspace write ordered by the chain head's wait-then-trigger (previous forward)


HEAD = "WFold"  # the chain head: wait before trigger and before any write
FORWARD_INPUTS = frozenset({"x", "mask"})
WORKSPACE = frozenset(
    {"wcat", "wgo", "wpo", "uv", "T", "prod", "rstd", "claim_counter", "g"}
)
OUTPUT_STAGE_KERNELS = frozenset(
    {"OutGemmAR", "OutGemmWT", "OutGemmStreamed", "OutGemmRP"}
)  # the kernel classes of the output stage (R8: the only ones that write `out` without a declared writes_output fact)
ALL = "all"
ACCESS_KINDS = ("tma_load", "tma_store", "load", "store", "atomic")
WRITE_KINDS = ("tma_store", "store", "atomic")


@dataclass(frozen=True)
class Declared:
    role: str
    kind: str
    operand: str
    orderings: frozenset  # the Ordering values the access may take
    edge: str = ""  # BARRIER_ORDERED: the barrier edge that orders it


def _d(role, kind, operand, *orderings, edge=""):
    return Declared(role, kind, operand, frozenset(orderings), edge)


W, I, B, H = (
    Ordering.WAIT_ORDERED,
    Ordering.INDEPENDENT,
    Ordering.BARRIER_ORDERED,
    Ordering.HEAD_ORDERED,
)
# the the PDL specification table, per kernel class: (role, kind, operand) -> allowed ordering classes
DECLARATION = {
    "WFold": (
        _d(ALL, "load", "weights", W),
        _d(ALL, "load", "bias", W),
        _d(ALL, "store", "wcat", W, H),
        _d(ALL, "store", "wgo", W, H),
        _d(ALL, "store", "wpo", W, H),
        _d(ALL, "store", "uv", W, H),
    ),
    "ProjGemmAR": (
        _d("TMA", "tma_load", "x", I, W),
        _d("TMA", "tma_load", "wcat", W),
        _d("EPI", "load", "uv", W),
        _d("EPI", "store", "T", W),
        _d("STORE", "tma_store", "T", B, edge="st_staged"),
        _d("STATS", "load", "mask", I),
        _d("STATS", "store", "rstd", H),
    ),
    "ProjGemmARG": (  # GLocation.OUTPUT_IN_PLACE (the width table's datum); the WORKSPACE_VIEW form is in GATE_PLANE_DECLARATIONS
        _d("TMA", "tma_load", "x", I, W),
        _d("TMA", "tma_load", "wcat", W),
        _d("TMA", "tma_load", "wgo", W),
        _d("EPI", "load", "uv", W),
        _d("EPI", "store", "T", W),
        _d(
            "EPI", "tma_store", "out", W
        ),  # the gate plane into the output tensor, one kernel ahead of its reader
        _d("STORE", "tma_store", "T", B, edge="st_staged"),
        _d("STATS", "load", "mask", I),
        _d("STATS", "store", "rstd", H),
    ),
    "ProjGemmWS": (
        _d("TMA", "tma_load", "x", I, W),
        _d("TMA", "tma_load", "wcat", W),
        _d("EPI", "load", "uv", W),
        _d("STORE", "tma_store", "T", B, edge="st_staged"),
        _d("STORE", "store", "T", B, edge="st_staged"),
        _d("STATS", "load", "mask", I),
        _d("STATS", "store", "rstd", H),
    ),
    "ProjGemmStreamed": (
        _d("TMA", "tma_load", "x", W),
        _d("TMA", "tma_load", "wcat", W),
        _d("EPI", "load", "uv", W),
        _d("EPI", "tma_store", "T", W),
        _d("EPI", "store", "T", W),
        _d("STATS", "load", "mask", I),
        _d("STATS", "store", "rstd", B, H, edge="ab_full"),
    ),
    "OutGemmStreamed": (
        _d("TMA", "tma_load", "prod", W),
        _d("TMA", "tma_load", "wpo", W),
        _d("TMA", "tma_load", "x", W),
        _d("TMA", "tma_load", "wgo", W),
        _d("EPI", "load", "uv", W),
        _d("EPI", "tma_store", "out", W),
        _d("STATS", "load", "rstd", W),
    ),
    "Contract": (
        _d("TMA", "tma_load", "T", W),
        _d("EPI", "tma_store", "prod", B, edge="acc_full"),
        _d("EPI", "store", "prod", B, edge="acc_full"),
        _d("STORE", "tma_store", "prod", B, edge="st_staged"),
    ),
    "OutGemmAR": (
        _d("TMA", "tma_load", "prod", W),
        _d("TMA", "tma_load", "wgo", W),
        _d("TMA", "tma_load", "x", W),
        _d("TMA", "tma_load", "wpo", W),
        _d("TMA", "atomic", "claim_counter", W, H),
        _d("TMA", "store", "claim_counter", W, H),
        _d("EPI", "load", "uv", W),
        _d("EPI", "tma_store", "out", W),
        _d("STATS", "load", "rstd", W),
    ),
    "OutGemmRP": (  # GLocation.OUTPUT_IN_PLACE (the width table's datum); the WORKSPACE_VIEW form is in GATE_PLANE_DECLARATIONS
        _d("TMA", "tma_load", "prod", W),
        _d("TMA", "tma_load", "wpo", W),
        _d("EPI", "load", "uv", W),
        _d(
            "STORE", "tma_load", "out", W
        ),  # the gate plane, read in place one unit ahead of the store
        _d(
            "STORE", "tma_store", "out", W, B, edge="st_staged"
        ),  # the STORE warp waits itself: wait- and barrier-ordered
    ),
    "OutGemmWT": (
        _d("TMA", "tma_load", "x", I, W),
        _d("TMA", "tma_load", "wgo", W),
        _d("TMA", "tma_load", "wpo", W),
        _d("TMA", "tma_load", "prod", W),
        _d("EPI", "load", "uv", W),
        _d("STATS", "load", "rstd", W),
        _d("STORE", "tma_store", "out", B, edge="st_staged"),
    ),
}
# PTX memory instructions on global memory: `.global` or generic addressing (no state space); shared / local / param /
# the async shared-memory forms are not global accesses.  TMA: G2S carries `.shared::cluster.global`, S2G `.global.shared`.
_PRED = r"^\s*(?:@!?%?\w+\s+)?"  # an optional guard predicate (`@p` / `@!p`) before the opcode
_MEM = re.compile(_PRED + r"(?P<op>ld|st|atom|red)(?P<q>(\.[\w:]+)*)\s")
_TMA = re.compile(
    _PRED
    + r"cp\.(?:reduce\.)?async\.bulk\.tensor\.\dd\.(?P<dir>global\.shared|shared::cluster\.global|shared::cta\.global)"
)
GRIDDEPCONTROL = re.compile(_PRED + r"griddepcontrol\.(wait|launch_dependents)")
NOT_GLOBAL = (".shared", ".local", ".param", ".const", ".async")
STORE_MERGE_LINES = 2  # adjacent scalar stores vectorize into one instruction attributed up to two lines past the last statement
ATOMIC_LOC_UNRELIABLE = True  # cute.arch.atomic_add attributes its instruction to the entry's @cute.jit line: atomics match by count


# the kernels with a gate plane declare per GLocation: the in-place form is the DECLARATION entry (the width table's
# datum), the workspace-view form reads and writes the workspace name `g` instead of `out`
GATE_PLANE_DECLARATIONS = {
    ("ProjGemmARG", GLocation.WORKSPACE_VIEW.value): (
        _d("TMA", "tma_load", "x", I, W),
        _d("TMA", "tma_load", "wcat", W),
        _d("TMA", "tma_load", "wgo", W),
        _d("EPI", "load", "uv", W),
        _d("EPI", "store", "T", W),
        _d("EPI", "tma_store", "g", W),
        _d("STORE", "tma_store", "T", B, edge="st_staged"),
        _d("STATS", "load", "mask", I),
        _d("STATS", "store", "rstd", H),
    ),
    ("OutGemmRP", GLocation.WORKSPACE_VIEW.value): (
        _d("TMA", "tma_load", "prod", W),
        _d("TMA", "tma_load", "wpo", W),
        _d("EPI", "load", "uv", W),
        _d("STORE", "tma_load", "g", W),
        _d("STORE", "tma_store", "out", W, B, edge="st_staged"),
    ),
}


def declaration_of(kernel, g_location):
    """The kernel class's declaration; a kernel with a gate plane declares per GLocation (the trace carries the form)."""
    if g_location is not None:
        d = GATE_PLANE_DECLARATIONS.get((kernel, g_location))
        if d is not None:
            return d
    return DECLARATION.get(kernel)


def classify_ptx_op(line):
    """-> "tma_load" | "tma_store" | "load" | "store" | "atomic" | None for one PTX instruction line."""
    m = _TMA.match(line)
    if m:
        return "tma_store" if m.group("dir") == "global.shared" else "tma_load"
    m = _MEM.match(line)
    if not m or any(q in m.group("q") for q in NOT_GLOBAL):
        return None
    return {"ld": "load", "st": "store", "atom": "atomic", "red": "atomic"}[
        m.group("op")
    ]


@dataclass(frozen=True)
class Violation:
    rule: str
    kernel: str
    detail: str


@dataclass(frozen=True)
class Verdict:
    violations: tuple

    @property
    def ok(self):
        return not self.violations


# ----------------------------------------------------------------------------- the trace view
def _records(trace, kind):
    return [r for r in trace["records"] if r["kind"] == kind]


def _in_role(record, role):
    return ALL in record["role"] or role in record["role"] or role == ALL


def _waits_before(trace, role, position):
    return [
        w
        for w in _records(trace, "wait")
        if w["position"] < position and _in_role(w, role)
    ]


def _ordering(trace, record, role):
    """The ordering class the emission realises for `record` in `role`: WAIT_ORDERED when a wait of the role (or of
    every role) precedes it, else INDEPENDENT (pre-wait) -- barrier / head ordering is a declaration the chain check (R3) proves."""
    return W if _waits_before(trace, role, record["position"]) else I


def _edges(trace):
    return {
        e["operand"]: (tuple(e["role"]), tuple(e["consumer"]))
        for e in _records(trace, "edge")
    }


# ----------------------------------------------------------------------------- guard analysis (pattern iv)
UNSUPPORTED_GUARD = "unsupported guard form"  # a wait under an in-loop `if` the analysis cannot read: rejected, never "unguarded"


def guard_of(source, line):
    """For a `pdl.wait` at `line` of `source`: (variable, tested value, initial value before the loop, value set after the
    wait, loop line) of the first-iteration guard `if var == c:` inside a loop; None when the wait stands under no
    in-loop `if`; UNSUPPORTED_GUARD when it does but the test is not `name == constant`."""
    tree = ast.parse(source)
    path = []

    def visit(node, chain):
        for child in ast.iter_child_nodes(node):
            lo, hi = getattr(child, "lineno", None), getattr(child, "end_lineno", None)
            if lo is not None and lo <= line <= hi:
                path.append(child)
                visit(child, chain)
                return

    visit(tree, path)
    loops = [n for n in path if isinstance(n, (ast.For, ast.While))]
    if not loops:
        return None
    ifs = [
        n for n in path[path.index(loops[-1]) + 1 :] if isinstance(n, ast.If)
    ]  # only an `if` inside the innermost loop guards the wait; an enclosing one does not
    if not ifs:
        return None
    test = ifs[-1].test
    if not (
        isinstance(test, ast.Compare)
        and isinstance(test.left, ast.Name)
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.Eq)
        and isinstance(test.comparators[0], ast.Constant)
    ):
        return UNSUPPORTED_GUARD
    var, tested = test.left.id, test.comparators[0].value
    loop = loops[-1]

    def assigned(stmts):
        out = []
        for s in stmts:
            if (
                isinstance(s, ast.Assign)
                and len(s.targets) == 1
                and isinstance(s.targets[0], ast.Name)
                and s.targets[0].id == var
            ):
                v = s.value
                if (
                    isinstance(v, ast.Call)
                    and v.args
                    and isinstance(v.args[0], ast.Constant)
                ):
                    out.append(v.args[0].value)
                elif isinstance(v, ast.Constant):
                    out.append(v.value)
        return out

    # the initial value: an assignment to `var` in the block that holds the outermost enclosing loop, before it
    outer = next(
        n
        for n in reversed(path)
        if isinstance(n, (ast.For, ast.While)) and n is loops[0]
    )
    parent = path[path.index(outer) - 1] if path.index(outer) else tree
    init = [
        v
        for s in getattr(parent, "body", [])
        if s.lineno < outer.lineno
        for v in assigned([s])
    ]
    after = assigned([s for s in ifs[-1].body if s.lineno > line])
    return (
        var,
        tested,
        init[-1] if init else None,
        after[-1] if after else None,
        loop.lineno,
    )


# ----------------------------------------------------------------------------- the checker
def check(traces, pdl_enabled, sources=None, census=None):
    """R1-R7 over the emission traces (`emission.snapshot()`), the policy, the kernel sources (pattern iv, by file path)
    and the PTX census ({trace index: {(file, line) of global ops, griddepcontrol count}})."""
    v = []
    for ti, t in enumerate(traces):
        k = t["kernel"]
        decl = declaration_of(k, t.get("g_location"))
        if decl is None:
            v.append(Violation("DECL", k, "kernel class not declared"))
            continue
        waits, triggers = _records(t, "wait"), _records(t, "trigger")
        accesses = [r for r in t["records"] if r["kind"] in ACCESS_KINDS]
        edges = _edges(t)
        if not pdl_enabled:  # R5 OFF contract: nothing emitted; the launch carries the serialization attribute with value zero
            if waits or triggers or t["use_pdl"]:
                v.append(
                    Violation(
                        "R5",
                        k,
                        f"OFF policy but {len(waits)} waits, {len(triggers)} triggers, use_pdl={t['use_pdl']}",
                    )
                )
        else:
            if len(triggers) != 1 or not t["use_pdl"]:
                v.append(
                    Violation(
                        "R5",
                        k,
                        f"{len(triggers)} triggers, use_pdl={t['use_pdl']} (exactly one trigger and the PDL attribute expected)",
                    )
                )
            if k == HEAD:  # R1: the head waits before it triggers and before any write
                first_write = min(
                    [r["position"] for r in accesses if r["kind"] in WRITE_KINDS],
                    default=None,
                )
                if (
                    not waits
                    or (triggers and waits[0]["position"] > triggers[0]["position"])
                    or (first_write is not None and waits[0]["position"] > first_write)
                ):
                    v.append(
                        Violation(
                            "R1",
                            k,
                            "the chain head must wait before its trigger and before any write",
                        )
                    )
        for r in accesses:
            for role in r["role"]:
                d = next(
                    (
                        d
                        for d in decl
                        if d.kind == r["kind"]
                        and d.operand == r["operand"]
                        and (d.role == role or (role == ALL and k == HEAD))
                    ),
                    None,
                )
                if d is None:
                    v.append(
                        Violation(
                            "DECL",
                            k,
                            f"undeclared access {r['kind']} {r['operand']} in role {role} at {Path(r['file']).name}:{r['line']}",
                        )
                    )
                    continue
                if not pdl_enabled:
                    continue  # R2-R4 and R6 are vacuous without the chain
                realised = _ordering(t, r, role)
                if realised is W:
                    if W not in d.orderings:
                        v.append(
                            Violation(
                                "R4",
                                k,
                                f"{r['kind']} {r['operand']} ({role}) follows a wait but is declared {sorted(o.value for o in d.orderings)}",
                            )
                        )
                elif I in d.orderings:  # pre-wait: a forward input only (R2)
                    if r["operand"] not in FORWARD_INPUTS:
                        v.append(
                            Violation(
                                "R2",
                                k,
                                f"{r['kind']} {r['operand']} ({role}) is INDEPENDENT but not a forward input",
                            )
                        )
                elif (
                    B in d.orderings
                ):  # R3: the edge exists and its producers reach a wait
                    prod = edges.get(d.edge)
                    if prod is None:
                        v.append(
                            Violation(
                                "R3",
                                k,
                                f"{r['kind']} {r['operand']} ({role}) names edge {d.edge!r} but no such edge was recorded",
                            )
                        )
                    else:
                        if not _reaches_wait(t, edges, d.edge, set()):
                            v.append(
                                Violation(
                                    "R3",
                                    k,
                                    f"edge {d.edge!r} ordering {r['operand']} ({role}) reaches no waiting role",
                                )
                            )
                        if role not in prod[1] and ALL not in prod[1]:
                            v.append(
                                Violation(
                                    "R3",
                                    k,
                                    f"edge {d.edge!r} does not feed role {role}",
                                )
                            )
                elif H in d.orderings:  # R6: a workspace writer ordered by the head
                    if r["operand"] not in WORKSPACE or r["kind"] not in WRITE_KINDS:
                        v.append(
                            Violation(
                                "R6",
                                k,
                                f"{r['kind']} {r['operand']} ({role}) is HEAD_ORDERED but not a workspace write",
                            )
                        )
                else:
                    v.append(
                        Violation(
                            "R4",
                            k,
                            f"{r['kind']} {r['operand']} ({role}) at {Path(r['file']).name}:{r['line']} precedes every wait of its role",
                        )
                    )
        # R8: the output tensor as scratch -- a read of `out` needs the row's declared output-scratch fact under the
        # in-place gate plane; a write of `out` outside the output stage needs the row's declared writes_output fact
        in_place = t.get("g_location") == GLocation.OUTPUT_IN_PLACE.value
        for r in accesses:
            if r["operand"] != "out":
                continue
            roles = ", ".join(r["role"])
            if r["kind"] in WRITE_KINDS:
                if k not in OUTPUT_STAGE_KERNELS and not (
                    t.get("writes_output") and in_place
                ):
                    v.append(
                        Violation(
                            "R8",
                            k,
                            f"{r['kind']} out ({roles}) outside the output stage without a declared writes_output fact under the in-place gate plane",
                        )
                    )
            elif not (t.get("output_scratch") and in_place):
                v.append(
                    Violation(
                        "R8",
                        k,
                        f"{r['kind']} out ({roles}) reads the output tensor without a declared output-scratch fact under the in-place gate plane",
                    )
                )
        if (
            pdl_enabled and sources is not None
        ):  # R4 for the guarded wait (pattern iv): the guard's first-iteration invariant
            for w in waits:
                if w["file"] not in sources:
                    continue
                g = guard_of(sources[w["file"]], w["line"])
                if g == UNSUPPORTED_GUARD:
                    v.append(
                        Violation(
                            "R4",
                            k,
                            f"guarded wait at {Path(w['file']).name}:{w['line']}: {UNSUPPORTED_GUARD}",
                        )
                    )
                elif g is not None:
                    var, tested, init, after, loop_line = g
                    if init != tested or after is None or after == tested:
                        v.append(
                            Violation(
                                "R4",
                                k,
                                f"guarded wait at {Path(w['file']).name}:{w['line']}: {var} initialised {init}, tested {tested}, set {after} -- not a first-iteration guard",
                            )
                        )
        if census is not None:  # R7: completeness in both directions, per access kind
            v.extend(census_violations(k, accesses, census[ti]))
            expected = len(waits) + len(triggers)
            if census[ti]["griddepcontrol"] != expected:
                v.append(
                    Violation(
                        "R5",
                        k,
                        f"{census[ti]['griddepcontrol']} griddepcontrol instructions for {expected} records",
                    )
                )
    return Verdict(tuple(v))


def census_violations(kernel, accesses, census):
    """R7 for one kernel: TMA copies and generic loads match the recorded statement lines exactly (the instruction's
    source line is mapped to its enclosing statement like the records are); generic stores within STORE_MERGE_LINES past
    a recorded store; atomics by count (ATOMIC_LOC_UNRELIABLE); every record must be realised."""
    v = []
    recorded = {}
    for r in accesses:
        recorded.setdefault(r["kind"], set()).add((r["file"], r["line"]))
    emitted = {}
    for kind, site in census["accesses"]:
        if site is not None and site[0] is not None:
            site = (site[0], statement_line(site[0], site[1]))
        emitted.setdefault(kind, set()).add(site)

    def near(kind, site, sites):
        tol = STORE_MERGE_LINES if kind == "store" else 0
        return any(s[0] == site[0] and 0 <= site[1] - s[1] <= tol for s in sites)

    for kind in ("tma_load", "tma_store", "load", "store"):
        for site in sorted(emitted.get(kind, ()), key=repr):
            if site[0] is None or not near(kind, site, recorded.get(kind, ())):
                v.append(
                    Violation(
                        "R7",
                        kernel,
                        f"emitted {kind} without a record at {Path(site[0] or '?').name}:{site[1]}",
                    )
                )
        for site in sorted(recorded.get(kind, ()), key=repr):
            if not any(
                s[0] == site[0]
                and 0 <= s[1] - site[1] <= (STORE_MERGE_LINES if kind == "store" else 0)
                for s in emitted.get(kind, ())
            ):
                v.append(
                    Violation(
                        "R7",
                        kernel,
                        f"recorded {kind} without an emitted op at {Path(site[0]).name}:{site[1]}",
                    )
                )
    n_rec, n_emit = (
        len([r for r in accesses if r["kind"] == "atomic"]),
        census["atomics"],
    )
    if n_rec != n_emit:
        v.append(
            Violation(
                "R7", kernel, f"{n_emit} atomic instructions for {n_rec} atomic records"
            )
        )
    return v


def unexercised(traces):
    """Declared accesses no traced instance emitted (over a whole key set every entry is expected to appear)."""
    out = []
    for k, decl in DECLARATION.items():
        if not any(t["kernel"] == k for t in traces):
            continue
        seen = {
            (r["kind"], r["operand"], role)
            for t in traces
            if t["kernel"] == k
            for r in t["records"]
            for role in r["role"]
        }
        out += [
            (k, d.kind, d.operand, d.role)
            for d in decl
            if (d.kind, d.operand, d.role) not in seen
            and not (k == HEAD and (d.kind, d.operand, ALL) in seen)
        ]
    return out


def _reaches_wait(trace, edges, name, seen):
    producers, _ = edges[name]
    for role in producers:
        if _records(trace, "wait") and any(
            _in_role(w, role) for w in _records(trace, "wait")
        ):
            return True
        for other, (
            prod,
            cons,
        ) in edges.items():  # the producer is itself a consumer of another edge
            if other not in seen and (role in cons or ALL in cons):
                if _reaches_wait(trace, edges, other, seen | {name}):
                    return True
    return False


# ----------------------------------------------------------------------------- PTX census
def ptx_census(ptx_text):
    """Per kernel (in `.entry` order): the (kind, (file, line)) set of its global memory instructions (atomics counted
    separately), and the griddepcontrol count."""
    files = {
        int(m.group(1)): m.group(2)
        for m in re.finditer(r'^\s*\.file\s+(\d+)\s+"([^"]+)"', ptx_text, re.M)
    }
    out = []
    cur, loc = None, None
    for line in ptx_text.splitlines():
        if line.startswith(".visible .entry"):
            cur = {"accesses": set(), "atomics": 0, "griddepcontrol": 0}
            out.append(cur)
            loc = None
            continue
        if cur is None:
            continue
        m = re.match(r"\s*\.loc\s+(\d+)\s+(\d+)\s+(\d+)", line)
        if m:
            loc = (files[int(m.group(1))], int(m.group(2)))
            continue
        kind = classify_ptx_op(line)
        if kind == "atomic":
            cur["atomics"] += 1
        elif kind is not None:
            cur["accesses"].add((kind, loc))
        elif GRIDDEPCONTROL.match(line):
            cur["griddepcontrol"] += 1
    return out
