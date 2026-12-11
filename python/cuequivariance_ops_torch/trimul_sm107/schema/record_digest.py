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


"""The record digest `trimul-sm107-record-digest/2`: the key's artifact identity (`Identity.cubin_sha`) as a versioned,
explicit projection of its launch-plan record -- what the launcher executes for the key, nothing about where it is stored.

Included: the key fields, `plan_id`, the ABI patterns, the workspace sizes and views, and per stage in order, per
candidate in index order, the row, the route and grid expressions and the kernel's projection: its executable identity
(the certificate's kernel-level components), its unit's module identity (the certificate's module-level components as
the unit has them: segments, module symbols, .nv.compat, callgraphs, cuinfo, tkinfo, finalizer options), static shared
size in its unit and in the forward image, the name-stripped
SASS record (hash, instruction count, resources), block, cluster, dynamic shared memory, PDL specification, launch and
load attributes, and the parameter records (slot, bytes, alignment, defined mask, the fields with kind, offset, width and
source tree) with every DESCRIPTOR's form semantics inlined (FORM_FIELDS) in place of the form id.  Excluded: physical
symbols, units, unit spellings, file names, codecs and chunks, table indices, `entry_sha`, provenance, the certificate
summary, evidence identities, footprints, register budgets, occupancy hints and the digest itself.  Standard library only:
the generator, the renderer and the loader load this module by path or import it, and compute the one value."""

import hashlib
import json

RECORD_DIGEST_SCHEMA = (
    "trimul-sm107-record-digest/2"  # /2: the unit's module identity per kernel
)
FORM_FIELDS = (
    "dtype",
    "rank",
    "major",
    "box",
    "element_strides",
    "swizzle",
    "l2_promotion",
    "oob_fill",
    "interleave",
    "template",
)  # a form's semantics as the launcher encodes them; `template` only for the word-template forms
KERNEL_FIELDS = (
    "executable_identity",
    "module_identity",
    "static_shared",
    "forward_static_shared",
    "sass",
    "block",
    "cluster",
    "dynamic_smem_bytes",
    "pdl_spec",
    "launch_attributes",
    "load_attributes",
)
PARAM_FIELDS = ("slot", "bytes", "align", "defined_mask")
FIELD_FIELDS = ("kind", "offset", "width", "source")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def form_semantics(form):
    """The fields of a form that enter the digest (a missing optional field is absent, never defaulted)."""
    return {f: form[f] for f in FORM_FIELDS if f in form}


def form_hash(form):
    """Diagnostics and content lookup only: the sha-256 of a form's inlined semantics, never part of the digest."""
    return hashlib.sha256(canonical(form_semantics(form)).encode()).hexdigest()


def _field(field, forms):
    out = {f: field[f] for f in FIELD_FIELDS}
    if field["kind"] == "DESCRIPTOR":
        descriptor = dict(field["source"]["descriptor"])
        form_id = descriptor.pop("form_id")
        descriptor["form"] = form_semantics(forms[form_id])
        out["source"] = dict(field["source"], descriptor=descriptor)
    return out


def kernel_projection(kernel, forms):
    out = {f: kernel[f] for f in KERNEL_FIELDS}
    out["params"] = [
        dict(
            {f: p[f] for f in PARAM_FIELDS},
            fields=[_field(field, forms) for field in p["fields"]],
        )
        for p in kernel["params"]
    ]
    return out


def projection(record, forms):
    """The digest's input as data (the frozen test vectors are canonical JSON of this)."""
    return {
        "schema": RECORD_DIGEST_SCHEMA,
        "key": record["key"],
        "plan_id": record["plan_id"],
        "abi": record["abi"],
        "workspace": record["workspace"],
        "stages": [
            {
                "stage": stage["stage"],
                "candidates": [
                    {
                        "row": c["row"],
                        "route": c["route"],
                        "grid": c["grid"],
                        "kernel": kernel_projection(
                            record["kernels"][c["kernel"]], forms
                        ),
                    }
                    for c in stage["candidates"]
                ],
            }
            for stage in record["stages"]
        ],
    }


def record_digest(record, forms):
    """sha-256 of the canonical JSON of `projection(record, forms)`."""
    return hashlib.sha256(canonical(projection(record, forms)).encode()).hexdigest()


def width_pool_digest(records):
    """The conservative pool of a width: sha-256 of the canonical sorted (tag, record digest) pairs of its keys -- any
    record change of any key moves it."""
    pairs = sorted((r["tag"], r["record_digest"]) for r in records)
    return hashlib.sha256(canonical([list(p) for p in pairs]).encode()).hexdigest()
