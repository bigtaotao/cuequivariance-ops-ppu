# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""Which slots hold which kernel backend, read from ``registry.py`` without importing it.

CI (``ci/run-gpu-tests.sh``) installs the optional CuTe DSL JIT runtime only when the
GPU's slot holds a ``cute_dsl`` kernel, and runs the no-DSL cubin stage only when it
holds a ``cubin`` kernel. Importing the package to find out would load the compiled
extension, so this reads ``registry.KERNELS`` from the source with ``ast``. Pure
standard library; run it by path::

    python dsl_slots.py 9.0                   # exit 0 iff (9, 0) has a cute_dsl kernel
    python dsl_slots.py 10.0 --backend cubin  # exit 0 iff (10, 0) has a cubin kernel
    python dsl_slots.py 9.0 --backend cubin --product "NVIDIA H100 PCIe"
                                              # ... and KF serves that product

Exit status: 0 yes; 1 no (the reason is printed to stderr); 2 an error (bad arguments,
an unreadable registry or shapes source). Callers must treat 2 as a failure, never as
"no slot". ``--product`` (``torch.cuda.get_device_name()``) also requires the product
to be one KF runs on: in ``shapes.SUPPORTED_PRODUCTS`` for the capability and not in
``shapes.PRODUCT_DENYLIST`` (read from ``shapes.py`` by path, also without importing
the package), so a lane on a product KF declines by design (H100 PCIe: denied, and its
SM count differs from the images') skips the "KF must execute" stage instead of failing.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

REGISTRY = Path(__file__).with_name("registry.py")
SHAPES = Path(__file__).with_name("shapes.py")
YES, NO, ERROR = 0, 1, 2


def capabilities(
    path: Path = REGISTRY, backend: str = "cute_dsl"
) -> set[tuple[int, int]]:
    """Capabilities with at least one slot (any mode) registered with ``backend``."""
    tree = ast.parse(path.read_text())
    found: set[tuple[int, int]] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
            continue
        target = node.targets[0]
        # one statement per filled slot: KERNELS[((major, minor), MODE)] = Kernel(...)
        if not (
            isinstance(target, ast.Subscript)
            and isinstance(target.value, ast.Name)
            and target.value.id == "KERNELS"
        ):
            continue
        if backend_of(node.value) == backend:
            capability = ast.literal_eval(target.slice.elts[0])
            found.add(tuple(capability))
    return found


def backend_of(call: ast.Call) -> str | None:
    node = next((k.value for k in call.keywords if k.arg == "backend"), None)
    return node.value if isinstance(node, ast.Constant) else None


def cute_dsl_capabilities(path: Path = REGISTRY) -> set[tuple[int, int]]:
    return capabilities(path, "cute_dsl")


def _shapes_constant(name: str, path: Path = SHAPES):
    """A literal module-level constant of ``shapes.py`` (``SUPPORTED_PRODUCTS``,
    ``PRODUCT_DENYLIST``), read with ``ast`` like the registry."""
    tree = ast.parse(path.read_text())
    for node in tree.body:
        targets = (
            [node.target]
            if isinstance(node, ast.AnnAssign)
            else node.targets
            if isinstance(node, ast.Assign)
            else []
        )
        if any(isinstance(t, ast.Name) and t.id == name for t in targets):
            value = node.value
            # frozenset({...}) literals: evaluate the argument
            if (
                isinstance(value, ast.Call)
                and getattr(value.func, "id", "") == "frozenset"
            ):
                return (
                    frozenset(ast.literal_eval(value.args[0]))
                    if value.args
                    else frozenset()
                )
            if isinstance(value, ast.Dict):
                return {
                    ast.literal_eval(k): _literal_set(v)
                    for k, v in zip(value.keys, value.values)
                }
            return ast.literal_eval(value)
    raise LookupError(f"{name} not found in {path}")


def _literal_set(node):
    if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "frozenset":
        return frozenset(ast.literal_eval(node.args[0])) if node.args else frozenset()
    return ast.literal_eval(node)


def product_served(capability: tuple[int, int], product: str) -> str | None:
    """None when KF runs on ``product`` at ``capability``; else why not."""
    if product in _shapes_constant("PRODUCT_DENYLIST"):
        return f"{product!r} is in shapes.PRODUCT_DENYLIST (KF never runs there)"
    supported = _shapes_constant("SUPPORTED_PRODUCTS")
    if supported is not None and product not in supported.get(capability, frozenset()):
        return f"{product!r} is not in shapes.SUPPORTED_PRODUCTS for {capability}"
    return None


def main(argv: list[str]) -> int:
    try:
        major, minor = (int(part) for part in argv[1].split("."))
        backend = (
            argv[argv.index("--backend") + 1] if "--backend" in argv else "cute_dsl"
        )
        product = argv[argv.index("--product") + 1] if "--product" in argv else None
        if (major, minor) not in capabilities(backend=backend):
            print(
                f"no {backend} KF kernel registered for {(major, minor)}",
                file=sys.stderr,
            )
            return NO
        if product is not None:
            reason = product_served((major, minor), product)
            if reason is not None:
                print(reason, file=sys.stderr)
                return NO
        return YES
    except Exception as error:  # noqa: BLE001 - any failure is an error, never "no"
        print(f"dsl_slots.py: error: {type(error).__name__}: {error}", file=sys.stderr)
        return ERROR


if __name__ == "__main__":
    sys.exit(main(sys.argv))
