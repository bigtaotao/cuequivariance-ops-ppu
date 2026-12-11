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


"""Expression records over the runtime inputs {B, N, sm_count} (the manifest schema and parameter-ABI records): the ops of the route, grid and offset
expressions and their evaluator.  Data only -- the catalog builds them, `admission.admit_plan` evaluates them once on the host;
a kernel-side evaluator (the stage pipeline of a harness) may evaluate the same trees over DSL values with its own op table."""

from dataclasses import dataclass

OPS = (
    "const",
    "input",
    "add",
    "mul",
    "floordiv",
    "ceildiv",
    "min",
    "max",
    "mod",
    "roundup8",
    "ge",
    "lt",
    "eq",
    "and",
    "or",
)
INPUTS = ("B", "N", "sm_count")


@dataclass(frozen=True)
class Expr:
    op: str
    args: tuple  # Expr operands, or (value,) for const / (name,) for input

    def __post_init__(self):
        if self.op not in OPS:
            raise ValueError(f"unknown op {self.op}")
        if self.op == "input" and self.args[0] not in INPUTS:
            raise ValueError(f"unknown input {self.args[0]}")

    def canonical(self):
        if self.op in ("const", "input"):
            return [self.op, self.args[0]]
        return [self.op] + [a.canonical() for a in self.args]


def const(v):
    return Expr("const", (int(v),))


def inp(name):
    return Expr("input", (name,))


def _lift(x):
    return x if isinstance(x, Expr) else const(x)


def _binary(op):
    def build(a, b):
        return Expr(op, (_lift(a), _lift(b)))

    return build


add, mul, floordiv, ceildiv, emin, emax, mod, ge, lt, eq, and_, or_ = (
    _binary(o)
    for o in (
        "add",
        "mul",
        "floordiv",
        "ceildiv",
        "min",
        "max",
        "mod",
        "ge",
        "lt",
        "eq",
        "and",
        "or",
    )
)


def roundup8(a):
    return Expr("roundup8", (_lift(a),))


# evaluation over Python ints (the host side)
PY_OPS = {
    "add": lambda a, b: a + b,
    "mul": lambda a, b: a * b,
    "floordiv": lambda a, b: a // b,
    "ceildiv": lambda a, b: (a + b - 1) // b,
    "min": min,
    "max": max,
    "mod": lambda a, b: a % b,
    "roundup8": lambda a: (a + 7) // 8 * 8,
    "ge": lambda a, b: int(a >= b),
    "lt": lambda a, b: int(a < b),
    "eq": lambda a, b: int(a == b),
    "and": lambda a, b: int(
        bool(a) and bool(b)
    ),  # 0 / 1, as the C++ twin evaluates (never an operand)
    "or": lambda a, b: int(bool(a) or bool(b)),
}


def evaluate(expr, env, ops, bindings=None):
    """`env`: input name -> value; `ops`: the op table of the value domain; `bindings`: subtree -> value, consulted
    before descending (a caller holding a subtree's value, e.g. the grid it was passed)."""
    if bindings and expr in bindings:
        return bindings[expr]
    if expr.op == "const":
        return expr.args[0]
    if expr.op == "input":
        return env[expr.args[0]]
    return ops[expr.op](*(evaluate(a, env, ops, bindings) for a in expr.args))
