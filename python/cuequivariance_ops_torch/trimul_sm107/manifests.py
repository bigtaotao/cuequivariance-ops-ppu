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


"""The data manifests the library ships, under one path owner: the evidence policy, and per width [C, D] one gate-cell
document and one qualification record (the production widths, and the generic widths of the identity-key domain)."""

import importlib
from pathlib import Path

_DIR = Path(__file__).resolve().parent / "manifests"
_GATE_CELLS = "gate_cells_{C}_{D}.json"
_QUALIFICATION = "qualification_{C}_{D}.json"
_IDENTITY_KEYS = "identity_keys_{C}_{D}.json"  # a production width's identity-key manifest (the repository's tools manifests)
_IDENTITY_KEYS_GENERIC = (
    "identity_keys_generic.json"  # the generic widths' keys, one manifest
)


def gate_cells_path(C, D):
    return _DIR / _GATE_CELLS.format(C=int(C), D=int(D))


def qualification_path(C, D):
    return _DIR / _QUALIFICATION.format(C=int(C), D=int(D))


def evidence_policy_path():
    return _DIR / "evidence_policy.json"


def shipped_widths():
    """The widths that ship a qualification record, from the files (sorted (C, D) pairs)."""
    out = []
    for p in _DIR.glob(_QUALIFICATION.format(C="*", D="*")):
        C, D = p.stem[len("qualification_") :].split("_")
        out.append((int(C), int(D)))
    return sorted(out)


def identity_keys_name(C, D):
    """The file name of a production width's identity-key manifest (under the repository's tools manifests, never
    shipped)."""
    return _IDENTITY_KEYS.format(C=int(C), D=int(D))


def generic_identity_keys_name():
    """The file name of the generic identity-key manifest (the keys compiled and tested but never admitted)."""
    return _IDENTITY_KEYS_GENERIC


def identity_domain_names():
    """The identity-key domain's manifests: (width, file name) for every production width of the width table, then
    (None, the generic manifest) -- the one inventory the generator's --all, the tests and the identity tooling read."""
    # by name, never relative: an editable finder may import this module as the package of the manifests/ beside it
    widths = importlib.import_module(
        __name__.rpartition(".")[0] + ".schema.widths"
    )  # the table owns the production set; this module stays import-light for the adapter

    return [(w, identity_keys_name(*w)) for w in sorted(widths.PRODUCTION_WIDTHS)] + [
        (None, _IDENTITY_KEYS_GENERIC)
    ]
