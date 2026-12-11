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


"""Source statements of a kernel file: the first line of the statement that holds a given line (a multi-line call is
one statement), shared by the emission records and the PTX census.  Standard library only."""

import ast
from pathlib import Path

_statement_starts = {}


def statement_line(filename, line):
    """The first line of the statement that contains `line` (a multi-line call records as its statement)."""
    starts = _statement_starts.get(filename)
    if starts is None:
        if not Path(
            filename
        ).exists():  # a notional source (synthetic records): the line stands
            return line
        tree = ast.parse(Path(filename).read_text())
        starts = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.stmt) and not isinstance(
                node,
                (
                    ast.If,
                    ast.For,
                    ast.While,
                    ast.With,
                    ast.FunctionDef,
                    ast.ClassDef,
                    ast.Try,
                ),
            ):
                for l in range(
                    node.lineno, getattr(node, "end_lineno", node.lineno) + 1
                ):
                    starts.setdefault(l, node.lineno)
        _statement_starts[filename] = starts
    return starts.get(line, line)
