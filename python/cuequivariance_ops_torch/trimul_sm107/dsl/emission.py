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


"""Trace-time emission records (the PDL specification): the kernel classes record every griddepcontrol op, every global
access and every barrier edge as they emit it; `schema/pdl_spec.py` checks the records against the declaration.

Recording is pure Python at trace time -- it never changes the IR.  A record's site is the kernel source statement
that emitted the op (the DSL attributes the op's `.loc` to the same line), so the PTX census can match both ways."""

import sys
from dataclasses import dataclass, field
from pathlib import Path

from ..schema.source_lines import statement_line

STAGES_DIR = str(
    Path(__file__).parents[1] / "stages"
)  # as imported (not resolved): frames carry the import path
KINDS = ("wait", "trigger", "tma_load", "tma_store", "load", "store", "atomic", "edge")
ACCESS_KINDS = ("tma_load", "tma_store", "load", "store", "atomic")


@dataclass(frozen=True)
class Site:
    file: str
    line: int  # the enclosing statement's first line


@dataclass(frozen=True)
class Record:
    kind: str
    role: tuple  # the warp roles the emission belongs to ("all" before the role split)
    operand: str  # tensor / buffer name for accesses, barrier name for edges, "" for griddepcontrol
    position: int  # trace order within the kernel
    site: Site
    consumer: tuple = ()  # edges: the consuming roles


@dataclass
class KernelTrace:
    kernel: str  # kernel class name
    instance: str  # catalog row name
    records: list = field(default_factory=list)
    use_pdl: object = None  # the launch's PDL attribute, set at `end`
    cluster: tuple = ()
    facts: dict = field(
        default_factory=dict
    )  # the row's and the model's facts the checker reads (writes_output, output_scratch, g_location), present only where set


_stack = []
_traces = []


def begin(instance):
    """Open the trace of `instance`'s kernel (called in the stage's `__call__` before the kernel is traced)."""
    facts = {}
    row, model = instance.row, instance.model
    if getattr(row, "writes_output", False):
        facts["writes_output"] = True
    if getattr(row, "output_scratch", None) is not None:
        facts["output_scratch"] = row.output_scratch.value
    if getattr(model, "g_location", None) is not None:
        facts["g_location"] = model.g_location.value
    _stack.append(KernelTrace(type(instance).__name__, instance.row.name, facts=facts))


def end(use_pdl, cluster):
    """Close the current kernel trace with its launch attributes."""
    trace = _stack.pop()
    trace.use_pdl, trace.cluster = bool(use_pdl), tuple(cluster)
    _traces.append(trace)
    return trace


def reset():
    _stack.clear()
    _traces.clear()


def traces():
    return tuple(_traces)


def _site():
    f = sys._getframe(2)
    while f is not None and not f.f_code.co_filename.startswith(STAGES_DIR):
        f = f.f_back
    if f is None:
        raise RuntimeError(
            "an emission record must come from a kernel source under stages/"
        )
    return Site(f.f_code.co_filename, statement_line(f.f_code.co_filename, f.f_lineno))


def record(kind, role, operand, consumer=()):
    if kind not in KINDS:
        raise ValueError(f"unknown emission kind {kind!r}")
    if not _stack:
        raise RuntimeError(
            f"emission {kind} of {operand!r} outside a kernel trace (emission.begin was not called)"
        )
    trace = _stack[-1]
    roles = (role,) if isinstance(role, str) else tuple(role)
    trace.records.append(
        Record(kind, roles, operand, len(trace.records), _site(), tuple(consumer))
    )


def snapshot():
    """JSON-able records of every traced kernel, in trace order."""
    return [
        {
            "kernel": t.kernel,
            "instance": t.instance,
            "use_pdl": t.use_pdl,
            "cluster": list(t.cluster),
            **t.facts,
            "records": [
                {
                    "kind": r.kind,
                    "role": list(r.role),
                    "operand": r.operand,
                    "position": r.position,
                    "file": r.site.file,
                    "line": r.site.line,
                    "consumer": list(r.consumer),
                }
                for r in t.records
            ],
        }
        for t in _traces
    ]
