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


"""The native backend's Python twin (the launch backends): the launch-plan manifest, the leaf evaluator, the workspace
carver, the record-driven parameter packer, the tensor-map encoder, the PDL chain composer and the launcher over the
CUDA driver API -- the same lifecycle surface as `backends.jit` (`compile -> Program`, `prepare`, `bind`, `launch`,
`stage(name).launch`) over the key's stage units instead of a compiled host function.

The manifest is data extracted from the DSL's own host code by the generator and certified there; this module evaluates
parameter leaves only -- routes and grids arrive in the `Admission` and are copied, never re-evaluated.  cuda-python
is imported lazily: the package imports and the packer / certificates run without it; `prepare`, the driver encoder
and `launch` need it (and a device).

Undefined parameter bytes are zero: zero is legal for every byte outside a slot's defined mask (struct padding and the
descriptor words the DSL never stores)."""

import ctypes
import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path

from . import binding
from .binding import ITEM_BYTES
from ..schema import exprs as X
from ..schema import record_storage
from ..schema.record_digest import record_digest, width_pool_digest
from ..schema.abi import STAGE_NAMES, TENSOR_NAMES
from ..schema.admission import Backend, ExecutionForm, Identity, Scope
from ..toolchain import (
    DSL_DESCRIPTOR_WORD1_BIT1,
    DSL_VERSION,
    GPU_ARCH,
    TENSOR_MAP_ENCODER,
    WORD_TEMPLATE_FORMS,
)

MANIFEST_SCHEMA = "trimul-sm107-launch-plan/3"  # /3: the unit's module identity in the unit table and every kernel record
RECIPES = (
    "lineinfo",
    "shipped",
)  # the manifest's pinned recipe pair (the certificate's constants)
SHA256_HEX_DIGITS = 64
EXECUTABLES = ("forward",) + STAGE_NAMES
MAX_RANK_LEAF = 4  # tensor leaves (extent / stride) are addressed by (tensor, mode) with mode below this bound
PDL_POLICIES = ("ENABLED", "OFF")
FIELD_KINDS = ("CONST_BYTES", "POINTER_LEAF", "INT_LEAF", "SCALAR_LEAF", "DESCRIPTOR")
DESCRIPTOR_BYTES = 128  # the PTX slot of a tensor map
DESCRIPTOR_DEFINED_BYTES = 64  # words 0-7: the only bytes the DSL stores
INT_LEAF_BYTES = {"i32": 4, "i64": 8}
KIND_WRITE_BYTES = {
    "POINTER_LEAF": 8,
    "SCALAR_LEAF": 4,
    "DESCRIPTOR": DESCRIPTOR_BYTES,
}  # the bytes each kind's packer writes
DESCRIPTOR_ALIGN = 64
TMA_STRIDE_UNIT = 16  # descriptor stride fields count 16-byte units
SM_COUNT_INPUT = "sm_count"

# attribute names (the manifest's vocabulary) -> CUDA driver ids; the C++ twin's tables are pinned equal over the names
FUNCTION_ATTRIBUTE_IDS = {
    "SHARED_MEMORY_MODE": 17,
    "MAX_DYNAMIC_SHARED_SIZE_BYTES": 8,
    "NON_PORTABLE_CLUSTER_SIZE_ALLOWED": 14,
}
LAUNCH_ATTRIBUTE_IDS = {"CLUSTER_DIMENSION": 4, "PROGRAMMATIC_STREAM_SERIALIZATION": 6}
# the runtime-API ids the DSL's recorded host code uses for the same function attributes (the oracle decoder's table)
RUNTIME_FUNCTION_ATTRIBUTE_IDS = {
    "SHARED_MEMORY_MODE": 16,
    "MAX_DYNAMIC_SHARED_SIZE_BYTES": 8,
    "NON_PORTABLE_CLUSTER_SIZE_ALLOWED": 14,
}
ATTRIBUTE_NAMES = tuple(FUNCTION_ATTRIBUTE_IDS) + tuple(LAUNCH_ATTRIBUTE_IDS)
SHARED_MEMORY_MODE_ALLOW_OVERSIZED = (
    3  # CU_SHARED_MEMORY_MODE_ALLOW_OVERSIZED_SHARED_MEMORY
)
DEVICE_ATTRIBUTE_SMEM_OPTIN_MAX = (
    97  # CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN
)
FUNCTION_ATTRIBUTE_SHARED_SIZE_BYTES = (
    1  # CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: the kernel's static allocation
)
LOAD_PROTOCOL = (  # (attribute name, value) in order; the dynamic limit is replicated from the DSL and inert under mode 3
    ("SHARED_MEMORY_MODE", SHARED_MEMORY_MODE_ALLOW_OVERSIZED),
    ("MAX_DYNAMIC_SHARED_SIZE_BYTES", "attr97-static"),
    ("NON_PORTABLE_CLUSTER_SIZE_ALLOWED", 1),
)

# tensor-map form vocabulary (the manifest's strings) -> driver enum names
SWIZZLE_NAMES = {
    "NONE": "CU_TENSOR_MAP_SWIZZLE_NONE",
    "32B": "CU_TENSOR_MAP_SWIZZLE_32B",
    "64B": "CU_TENSOR_MAP_SWIZZLE_64B",
    "128B": "CU_TENSOR_MAP_SWIZZLE_128B",
}
L2_PROMOTION_NAMES = {
    "NONE": "CU_TENSOR_MAP_L2_PROMOTION_NONE",
    "64B": "CU_TENSOR_MAP_L2_PROMOTION_L2_64B",
    "128B": "CU_TENSOR_MAP_L2_PROMOTION_L2_128B",
    "256B": "CU_TENSOR_MAP_L2_PROMOTION_L2_256B",
}
OOB_FILL_NAMES = {
    "NONE": "CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE",
    "NAN": "CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA",
}
INTERLEAVE_NAMES = {"NONE": "CU_TENSOR_MAP_INTERLEAVE_NONE"}
DTYPE_NAMES = {"bf16": "CU_TENSOR_MAP_DATA_TYPE_BFLOAT16"}
# the word-1 flag fields of the hardware tensor map (the decoded template vocabulary; the encoder certificate decodes them)
FLAG_RANK_SHIFT, FLAG_RANK_MASK = 4, 0x7  # rank - 1 (three bits: ranks 2-5 read 1-4)
FLAG_DTYPE_SHIFT, FLAG_DTYPE_MASK = 7, 0xF
FLAG_INTERLEAVE_SHIFT, FLAG_INTERLEAVE_MASK = 11, 0x3
FLAG_SWIZZLE_SHIFT, FLAG_SWIZZLE_MASK = 13, 0x3
FLAG_OOB_NAN_BIT = 1 << 15
FLAG_L2_SHIFT, FLAG_L2_MASK = 17, 0x3
FLAG_DTYPE_CODES = {0b1010: "bf16"}  # hardware data-type codes
FLAG_SWIZZLE_CODES = {0: "NONE", 1: "32B", 2: "64B", 3: "128B"}
FLAG_L2_CODES = {0: "NONE", 1: "64B", 2: "128B", 3: "256B"}
FLAG_INTERLEAVE_CODES = {0: "NONE"}
SWIZZLE_SPAN_BYTES = {
    "NONE": None,
    "32B": 32,
    "64B": 64,
    "128B": 128,
}  # the inner box must span the swizzle atom
BOX_FIELD_SHIFT_W6 = 56  # box dim 0 - 1 lives in the top byte of word 6
BOX_FIELD_SHIFT_W7 = 8  # box dims 1.. - 1 occupy consecutive bytes of word 7
MIN_RANK, MAX_RANK = (
    2,
    5,
)  # the descriptor ranks the template covers (the kernels' tiles are 2-D to 5-D: the gate plane's map at [512, 512])
FLAG_LARGE_EXTENT_BIT = (
    1 << 21
)  # word-1 flag the encoder sets when the operand's byte extent reaches LARGE_EXTENT_BYTES
LARGE_EXTENT_BYTES = 1 << 17


def _cu():
    from cuda.bindings import driver as cu

    return cu


def _check(result):
    err, *values = result if isinstance(result, tuple) else (result,)
    cu = _cu()
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver call failed: {err}")
    return values[0] if len(values) == 1 else values


def _function_attribute(ident):
    """The driver's CUfunction_attribute of a pinned id; the id itself when the installed binding predates the member."""
    cu = _cu()
    try:
        return cu.CUfunction_attribute(ident)
    except ValueError:
        return ident


# ----------------------------------------------------------------------------- expressions
def expr_from_canonical(node):
    """The `Expr` of a manifest expression (the canonical nested-list form of `schema.exprs`)."""
    if not isinstance(node, list) or not node:
        raise ValueError(f"malformed expression {node!r}")
    op = node[0]
    if op == "const":
        return X.const(node[1])
    if op == "input":
        return X.inp(node[1])
    return X.Expr(op, tuple(expr_from_canonical(a) for a in node[1:]))


class ParamLeafEvaluator:
    """Evaluates the manifest's leaf expressions over {B, N, sm_count} and the declared tensor leaves (the extents and
    strides the entry declared dynamic, by (tensor, mode)).  Routes and grids are not evaluated here: they come from
    the `Admission`."""

    def __init__(self, B, N, sm_count, tensor_leaves):
        self.env = {"B": int(B), "N": int(N), SM_COUNT_INPUT: int(sm_count)}
        self.tensor_leaves = dict(
            tensor_leaves
        )  # (tensor, "extent" | "stride", mode) -> int

    def value(self, source):
        if "expr" in source:
            return int(
                X.evaluate(expr_from_canonical(source["expr"]), self.env, X.PY_OPS)
            )
        if "tensor" in source and source.get("leaf") in ("extent", "stride"):
            return int(
                self.tensor_leaves[
                    (source["tensor"], source["leaf"], int(source["mode"]))
                ]
            )
        raise ValueError(f"unknown leaf source {source!r}")

    def offset(self, canonical):
        return int(X.evaluate(expr_from_canonical(canonical), self.env, X.PY_OPS))


class WorkspaceCarver:
    """Byte offsets of the workspace views from the manifest's workspace record at (B, N)."""

    def __init__(self, workspace_record, evaluator):
        self.record, self.evaluator = workspace_record, evaluator

    def byte_offset(self, view):
        return self.evaluator.offset(self.record["views"][view]["byte_offset"])

    def elements(self, buffer):
        return self.evaluator.offset(
            self.record[{"wsb": "bf16_elems", "wsf": "f32_elems"}[buffer]]
        )


# ----------------------------------------------------------------------------- tensor maps
def decode_word1_flags(flags):
    """The form fields of a descriptor's word-1 flags (the low 32 bits): rank, dtype, interleave, swizzle, OOB fill, L2."""
    return {
        "rank": ((flags >> FLAG_RANK_SHIFT) & FLAG_RANK_MASK) + 1,
        "dtype": FLAG_DTYPE_CODES.get((flags >> FLAG_DTYPE_SHIFT) & FLAG_DTYPE_MASK),
        "interleave": FLAG_INTERLEAVE_CODES.get(
            (flags >> FLAG_INTERLEAVE_SHIFT) & FLAG_INTERLEAVE_MASK
        ),
        "swizzle": FLAG_SWIZZLE_CODES[
            (flags >> FLAG_SWIZZLE_SHIFT) & FLAG_SWIZZLE_MASK
        ],
        "oob_fill": "NAN" if flags & FLAG_OOB_NAN_BIT else "NONE",
        "l2_promotion": FLAG_L2_CODES[(flags >> FLAG_L2_SHIFT) & FLAG_L2_MASK],
    }


def form_id_of(form):
    return f"{form['dtype']}_r{form['rank']}_box{'x'.join(str(b) for b in form['box'])}_sw{form['swizzle']}_l2{form['l2_promotion']}_oob{form['oob_fill']}"


def operand_extent_bytes(form, dims, strides_bytes):
    """The operand's byte extent (dim 0 contiguous, the others strided): the large-extent flag's predicate, the DSL's rule."""
    return dims[0] * ITEM_BYTES[form["dtype"]] + sum(
        (d - 1) * s for d, s in zip(dims[1:], strides_bytes)
    )


def template_words(form, address, dims, strides_bytes, word1_flags):
    """Words 0-7 of a descriptor from its form, binding and word-1 flags constant -- the recorded template form, and the
    CPU side of the encoder certificate (the driver reproduces every bit of it but bit 1 and the large-extent flag, which
    both twins OR in).
    Field positions for ranks 2-5: strides (16-byte units) in w1[63:32], w2[31:0], w2[63:32], w3[31:0]; dims - 1 in w4
    and w5 as pairs and in w6[31:0]; box - 1 in w6[63:56] and the four low bytes of w7 (the fifth mode's fields are the
    210 driver-encoded descriptors of the [512, 512] gate plane read back; zero below rank 5)."""
    rank = form["rank"]
    if (
        not MIN_RANK <= rank <= MAX_RANK
        or len(dims) != rank
        or len(strides_bytes) != rank - 1
    ):
        raise ValueError(
            f"form {form_id_of(form)}: {len(dims)} dims / {len(strides_bytes)} strides for rank {rank}"
        )
    units = []
    for s in strides_bytes:
        if s % TMA_STRIDE_UNIT or s // TMA_STRIDE_UNIT >= 1 << 32:
            raise ValueError(
                f"stride {s} is not a multiple of {TMA_STRIDE_UNIT} bytes below 2^36"
            )
        units.append(s // TMA_STRIDE_UNIT)
    units += [0] * (MAX_RANK - 1 - len(units))
    d = [(x - 1) & 0xFFFFFFFF for x in dims] + [0] * (MAX_RANK - rank)
    box = list(form["box"]) + [1] * (MAX_RANK - rank)
    extent = operand_extent_bytes(form, dims, strides_bytes)
    flags = (int(word1_flags) & 0xFFFFFFFF & ~FLAG_LARGE_EXTENT_BIT) | (
        FLAG_LARGE_EXTENT_BIT if extent >= LARGE_EXTENT_BYTES else 0
    )
    w = [0] * 8
    w[0] = int(address)
    w[1] = flags | (units[0] << 32)
    w[2] = units[1] | (units[2] << 32)
    w[3] = units[3]
    w[4] = d[0] | (d[1] << 32)
    w[5] = d[2] | (d[3] << 32)
    w[6] = d[4] | ((box[0] - 1) << BOX_FIELD_SHIFT_W6)
    w[7] = (
        (box[1] - 1)
        | ((box[2] - 1) << BOX_FIELD_SHIFT_W7)
        | ((box[3] - 1) << (2 * BOX_FIELD_SHIFT_W7))
        | ((box[4] - 1) << (3 * BOX_FIELD_SHIFT_W7))
    )
    return w


def decode_descriptor_words(words):
    """(flags, address, dims, strides_bytes, box) read back from words 0-7 with the template's field positions; the
    flags carry the form constant only (the extent bit, a function of the binding, is masked out)."""
    flags = words[1] & 0xFFFFFFFF & ~FLAG_LARGE_EXTENT_BIT
    rank = decode_word1_flags(flags)["rank"]
    if not MIN_RANK <= rank <= MAX_RANK:
        raise ValueError(f"descriptor rank {rank} outside {MIN_RANK}-{MAX_RANK}")
    units = [
        words[1] >> 32,
        words[2] & 0xFFFFFFFF,
        words[2] >> 32,
        words[3] & 0xFFFFFFFF,
    ]
    strides = [u * TMA_STRIDE_UNIT for u in units[: rank - 1]]
    d = [
        words[4] & 0xFFFFFFFF,
        words[4] >> 32,
        words[5] & 0xFFFFFFFF,
        words[5] >> 32,
        words[6] & 0xFFFFFFFF,
    ]
    dims = [x + 1 for x in d[:rank]]
    b = [
        (words[6] >> BOX_FIELD_SHIFT_W6) & 0xFF,
        words[7] & 0xFF,
        (words[7] >> BOX_FIELD_SHIFT_W7) & 0xFF,
        (words[7] >> (2 * BOX_FIELD_SHIFT_W7)) & 0xFF,
        (words[7] >> (3 * BOX_FIELD_SHIFT_W7)) & 0xFF,
    ]
    box = [x + 1 for x in b[:rank]]
    return flags, words[0], dims, strides, box


def apply_word1_or(raw, large_extent):
    """The certified post-encode OR on a 128-byte tensor map: bit 1 always, the large-extent flag when the operand's extent
    reaches LARGE_EXTENT_BYTES (the DSL sets both, the driver neither); words 8-15 zeroed (never stored by the DSL, unused)."""
    buf = bytearray(raw[:DESCRIPTOR_DEFINED_BYTES]) + bytearray(
        DESCRIPTOR_BYTES - DESCRIPTOR_DEFINED_BYTES
    )
    w1 = (
        int.from_bytes(buf[8:16], "little")
        | DSL_DESCRIPTOR_WORD1_BIT1
        | (FLAG_LARGE_EXTENT_BIT if large_extent else 0)
    )
    buf[8:16] = w1.to_bytes(8, "little")
    return bytes(buf)


class TensorMapEncoder:
    """`cuTensorMapEncodeTiled` from the form semantics followed by the certified word-1 OR (`toolchain.TENSOR_MAP_ENCODER`
    = DRIVER_API); a form listed in `toolchain.WORD_TEMPLATE_FORMS` takes its recorded template instead.  A current
    CUDA context is the driver encoder's precondition."""

    _call_form = None  # the binding's accepted argument form of cuTensorMapEncodeTiled, probed once per process

    def __init__(self, forms, encoder=TENSOR_MAP_ENCODER):
        if encoder != TENSOR_MAP_ENCODER:
            raise ValueError(
                f"encoder {encoder!r} is not the pinned {TENSOR_MAP_ENCODER}"
            )
        self.forms = forms

    def encode(self, form_id, address, dims, strides_bytes):
        form = self.forms[form_id]
        large = operand_extent_bytes(form, dims, strides_bytes) >= LARGE_EXTENT_BYTES
        if form_id in WORD_TEMPLATE_FORMS:
            words = template_words(
                form,
                address,
                dims,
                strides_bytes,
                int(form["template"]["word1_flags"], 16),
            )
            return apply_word1_or(
                b"".join(w.to_bytes(8, "little") for w in words), large
            )
        return apply_word1_or(
            self._driver_encode(form, address, dims, strides_bytes), large
        )

    @staticmethod
    def _driver_encode(form, address, dims, strides_bytes):
        cu = _cu()
        rank = form["rank"]
        if len(dims) != rank or len(strides_bytes) != rank - 1:
            raise ValueError(f"form {form_id_of(form)}: binding rank mismatch")
        dtype = getattr(cu.CUtensorMapDataType, DTYPE_NAMES[form["dtype"]])
        interleave = getattr(
            cu.CUtensorMapInterleave, INTERLEAVE_NAMES[form["interleave"]]
        )
        swizzle = getattr(cu.CUtensorMapSwizzle, SWIZZLE_NAMES[form["swizzle"]])
        l2 = getattr(
            cu.CUtensorMapL2promotion, L2_PROMOTION_NAMES[form["l2_promotion"]]
        )
        oob = getattr(cu.CUtensorMapFloatOOBfill, OOB_FILL_NAMES[form["oob_fill"]])
        box, estr = list(form["box"]), list(form["element_strides"])
        U32, U64 = cu.cuuint32_t, cu.cuuint64_t
        # the bindings differ on whether typedef'd ints are plain ints or wrapper objects: the first accepted form is probed
        # once and reused; a rejection keeps its message only (a kept exception's traceback holds every caller frame -- a
        # captured graph among them -- until a cyclic GC pass, which can fall inside a later capture)
        forms = (
            (rank, list(dims), list(strides_bytes), box, estr),
            (
                rank,
                [U64(x) for x in dims],
                [U64(x) for x in strides_bytes],
                [U32(x) for x in box],
                [U32(x) for x in estr],
            ),
            (
                U32(rank),
                [U64(x) for x in dims],
                [U64(x) for x in strides_bytes],
                [U32(x) for x in box],
                [U32(x) for x in estr],
            ),
        )
        accepted = TensorMapEncoder._call_form
        message = None
        for i in range(len(forms)) if accepted is None else (accepted,):
            r, d, s, b, e = forms[i]
            try:
                tm = _check(
                    cu.cuTensorMapEncodeTiled(
                        dtype, r, int(address), d, s, b, e, interleave, swizzle, l2, oob
                    )
                )
                TensorMapEncoder._call_form = i
                break
            except TypeError as exc:
                message = str(exc)
        else:
            raise TypeError(message)
        return (
            ctypes.string_at(tm.getPtr(), DESCRIPTOR_BYTES)
            if hasattr(tm, "getPtr")
            else bytes(tm.opaque)
        )


# ----------------------------------------------------------------------------- parameters
def mask_from_hex(hex_mask, nbytes):
    mask = bytes.fromhex(hex_mask)
    if len(mask) != nbytes or any(b not in (0, 1) for b in mask):
        raise ValueError("malformed defined mask")
    return mask


def defined_bytes(blob, hex_mask):
    """The bytes of `blob` under the slot's defined mask (undefined bytes read as zero), for byte-exact comparisons."""
    mask = mask_from_hex(hex_mask, len(blob))
    return bytes(b if m else 0 for b, m in zip(blob, mask))


def field_width_of(field):
    """The bytes a field's kind writes: the width the packers copy, which the record must declare exactly."""
    kind = field["kind"]
    if kind == "CONST_BYTES":
        return len(bytes.fromhex(field["source"]["hex"]))
    if kind == "INT_LEAF":
        return INT_LEAF_BYTES[field["source"]["dtype"]]
    return KIND_WRITE_BYTES[kind]


def check_param_record(record):
    """The record's internal validity: fields inside the slot, non-overlapping, union == the defined mask, each width the
    bytes its kind writes."""
    n = record["bytes"]
    mask = mask_from_hex(record["defined_mask"], n)
    covered = bytearray(n)
    for f in record["fields"]:
        if f["kind"] not in FIELD_KINDS:
            raise ValueError(f"slot {record['slot']}: unknown field kind {f['kind']}")
        if f["width"] != field_width_of(f):
            raise ValueError(
                f"slot {record['slot']}: {f['kind']} field of {f['width']} bytes, its kind writes {field_width_of(f)}"
            )
        lo, hi = f["offset"], f["offset"] + f["width"]
        if lo < 0 or hi > n:
            raise ValueError(
                f"slot {record['slot']}: field [{lo}, {hi}) outside {n} bytes"
            )
        if any(covered[lo:hi]):
            raise ValueError(
                f"slot {record['slot']}: overlapping fields at [{lo}, {hi})"
            )
        width = DESCRIPTOR_DEFINED_BYTES if f["kind"] == "DESCRIPTOR" else f["width"]
        for i in range(lo, lo + width):
            covered[i] = 1
    if bytes(covered) != mask:
        raise ValueError(
            f"slot {record['slot']}: fields cover {bytes(covered).hex()} but the mask is {mask.hex()}"
        )


class ParamPacker:
    """`void* params[]` from the kernel's `ParamAbiRecord`s: zero-fill each slot (its PTX size), then every field at its
    offset / width from the bound values; defined bytes exactly reproduced, undefined bytes zero."""

    def __init__(self, evaluator, encoder, pointers, scalars):
        self.evaluator, self.encoder = evaluator, encoder
        self.pointers = dict(pointers)  # tensor name -> base address
        self.scalars = dict(scalars)  # "eps" -> float

    def pointer(self, source):
        return self.pointers[source["tensor"]] + self.evaluator.offset(
            source["byte_offset"]
        )

    def field_bytes(self, field):
        kind, src, width = field["kind"], field["source"], field["width"]
        if kind == "CONST_BYTES":
            b = bytes.fromhex(src["hex"])
        elif kind == "POINTER_LEAF":
            b = self.pointer(src).to_bytes(8, "little")
        elif kind == "INT_LEAF":
            value = self.evaluator.value(src)
            if src["dtype"] == "i32" and not -(2**31) <= value < 2**31:
                raise ValueError(
                    f"an i32 parameter leaf does not fit 32 bits: {value}"
                )  # the native twin throws std::out_of_range; never narrowed silently
            b = struct.pack("<i" if src["dtype"] == "i32" else "<q", value)
        elif kind == "SCALAR_LEAF":
            if src["dtype"] != "f32" or src["scalar"] != "eps":
                raise ValueError(f"unknown scalar leaf {src!r}")
            b = struct.pack("<f", float(self.scalars["eps"]))
        elif kind == "DESCRIPTOR":
            d = src["descriptor"]
            b = self.encoder.encode(
                d["form_id"],
                self.pointer(d["pointer"]),
                [self.evaluator.offset(e) for e in d["dims"]],
                [self.evaluator.offset(e) for e in d["strides_bytes"]],
            )
        else:
            raise ValueError(f"unknown field kind {kind}")
        if len(b) != width:
            raise ValueError(
                f"field {kind} at {field['offset']}: {len(b)} bytes for width {width}"
            )
        return b

    def pack(self, kernel_record):
        """One `bytes` per parameter slot, in slot order."""
        blobs = []
        for record in kernel_record["params"]:
            check_param_record(record)
            buf = bytearray(record["bytes"])
            for f in record["fields"]:
                buf[f["offset"] : f["offset"] + f["width"]] = self.field_bytes(f)
            blobs.append(bytes(buf))
        return blobs


# ----------------------------------------------------------------------------- manifest
@dataclass(frozen=True)
class Manifest:
    doc: dict
    path: object  # the launch plan directory (images under images/) or the merged manifest file

    @property
    def keys(self):
        return {k["tag"]: k for k in self.doc["keys"]}

    @property
    def forms(self):
        return self.doc["tma_forms"]

    @property
    def pdl_policy(self):
        return self.doc["pdl_policy"]

    def key(self, tag):
        try:
            return self.keys[tag]
        except KeyError:
            raise KeyError(f"key {tag} is not in the manifest") from None

    @property
    def units(self):
        return {u["id"]: u for u in self.doc["units"]}

    def unit_path(self, unit_id):
        base = Path(self.path)
        return confined_path(
            base if base.is_dir() else base.parent, self.units[unit_id]["file"]
        )

    def unit_bytes(self, unit_id):
        """The raw unit, verified against the header's sha-256 / size (the twin is the RAW reference loader)."""
        data = self.unit_path(unit_id).read_bytes()
        u = self.units[unit_id]
        if (
            hashlib.sha256(data).hexdigest() != u["raw_sha256"]
            or len(data) != u["raw_bytes"]
        ):
            raise ValueError(
                f"unit {unit_id[:16]} does not match the manifest's sha256 / size"
            )
        return data

    def unit_ids_of(self, tag):
        """The units the key's kernels name, in first-use order."""
        out = []
        for symbol in self.key(tag)["forward_image"]["kernels"]:
            uid = self.key(tag)["kernels"][symbol]["unit"]
            if uid not in out:
                out.append(uid)
        return out

    def units_available(self, tag):
        """Whether every unit the key names is in the header with its file present (nothing loaded)."""
        try:
            return all(self.unit_path(uid).is_file() for uid in self.unit_ids_of(tag))
        except (KeyError, ValueError):
            return False

    def artifact_id(self, tag):
        """The key's artifact identity: the package sources, the record digest (what the launcher executes for the
        key) and the native runtime identity."""
        return Identity(
            self.doc["library"]["source_sha"],
            self.key(tag)["record_digest"],
            self.doc["runtime_sha"],
        )

    def pool_id(self, tag):
        """The key's width pool identity (ledger.pool_link): the package sources, the width's pool digest -- the
        canonical sorted (tag, record digest) pairs of the width's keys, so any record change of any key moves it -- and
        the native runtime identity: where the native receipts of the width's keys pool, within the backend, under one
        runtime."""
        width = width_of(self.key(tag))
        return Identity(
            self.doc["library"]["source_sha"],
            width_pool_digest([r for r in self.doc["keys"] if width_of(r) == width]),
            self.doc["runtime_sha"],
        )


def width_of(rec):
    return (rec["key"]["C"], rec["key"]["D"])


def kernel_facts(rec):
    """{(stage, row): the kernel's name-stripped SASS record, candidate index and launch footprint} of a key record: what a
    JIT program compiled from the tree's sources reproduces (jit.Program.kernel_facts; the DSL test compares them)."""
    return {
        (k["identity"]["stage"], k["identity"]["row"]): {
            "sass": {
                f: v for f, v in k["sass"].items() if f != "shared"
            },  # the unit's static shared is the record's static_shared; a program compiled with line info
            # carries the forward's reserved pad (R1)
            "index": k["candidate"]["index"],
            "launch": {
                "block": list(k["block"]),
                "smem": k["dynamic_smem_bytes"],
                "cluster": list(k["cluster"]),
                "pdl": k["pdl_spec"]["use_pdl"],
            },
        }
        for k in rec["kernels"].values()
    }


def check_key_structure(key):
    """The structure the launchers index: exactly one stage entry per stage in STAGE_NAMES order; every candidate at its
    recorded index, its kernel record of that stage and row; every kernel record a candidate exactly once."""
    tag = key["tag"]
    if [s["stage"] for s in key["stages"]] != list(STAGE_NAMES):
        raise ValueError(
            f"key {tag}: stage order {[s['stage'] for s in key['stages']]} is not {list(STAGE_NAMES)}"
        )
    seen = []
    for stage in key["stages"]:
        if not stage["candidates"]:
            raise ValueError(f"key {tag}: stage {stage['stage']} has no candidate")
        for index, cand in enumerate(stage["candidates"]):
            k = key["kernels"].get(cand["kernel"])
            if k is None:
                raise ValueError(
                    f"key {tag}: candidate kernel {cand['kernel']} has no record"
                )
            if (
                k["identity"]["stage"],
                k["identity"]["row"],
                k["candidate"]["stage"],
                k["candidate"]["index"],
            ) != (stage["stage"], cand["row"], stage["stage"], index):
                raise ValueError(
                    f"key {tag}: candidate {stage['stage']}[{index}] {cand['row']} is not the kernel record's identity {k['identity']} / index {k['candidate']['index']}"
                )
            seen.append(cand["kernel"])
    if sorted(seen) != sorted(key["kernels"]):
        raise ValueError(
            f"key {tag}: the candidates name {len(seen)} kernels, the records hold {len(key['kernels'])}"
        )


def check_manifest(doc):
    """Schema, toolchain pins and record validity; a manifest from another DSL / encoder pin is refused."""
    if doc.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(
            f"manifest schema {doc.get('schema')!r} is not {MANIFEST_SCHEMA}"
        )
    tc = doc["toolchain"]
    pins = {
        "dsl": DSL_VERSION,
        "gpu_arch": GPU_ARCH,
        "tensor_map_encoder": TENSOR_MAP_ENCODER,
        "descriptor_word1_or": hex(DSL_DESCRIPTOR_WORD1_BIT1),
    }
    for name, want in pins.items():
        if tc.get(name) != want:
            raise ValueError(
                f"manifest toolchain {name} = {tc.get(name)!r}, the library pins {want!r}"
            )
    if tuple(tc.get("word_template_forms", ())) != tuple(WORD_TEMPLATE_FORMS):
        raise ValueError("manifest word_template_forms differ from the toolchain pin")
    if doc["pdl_policy"] not in PDL_POLICIES:
        raise ValueError(f"unknown pdl_policy {doc['pdl_policy']!r}")
    if (
        not isinstance(doc["certificate"]["sm_count"], int)
        or doc["certificate"]["sm_count"] <= 0
    ):
        raise ValueError(
            f"manifest certificate sm_count {doc['certificate']['sm_count']!r} is not a positive SM count"
        )
    if tuple(doc["attribute_names"]) != ATTRIBUTE_NAMES:
        raise ValueError("manifest attribute names differ from the twin's tables")
    for form_id, form in doc["tma_forms"].items():
        if (
            not MIN_RANK <= form["rank"] <= MAX_RANK
            or len(form["box"]) != form["rank"]
            or len(form["element_strides"]) != form["rank"]
        ):
            raise ValueError(
                f"form {form_id}: rank {form['rank']} with {len(form['box'])} box / {len(form['element_strides'])} element-stride entries (ranks {MIN_RANK}-{MAX_RANK}, one entry per mode)"
            )
        if form_id_of(form) != form_id:
            raise ValueError(f"form {form_id} does not describe itself")
        if (
            form["dtype"] not in DTYPE_NAMES
            or form["swizzle"] not in SWIZZLE_NAMES
            or form["l2_promotion"] not in L2_PROMOTION_NAMES
            or form["oob_fill"] not in OOB_FILL_NAMES
            or form["interleave"] not in INTERLEAVE_NAMES
        ):
            raise ValueError(f"form {form_id}: unknown semantics")
        span = SWIZZLE_SPAN_BYTES[form["swizzle"]]
        if span is not None and form["box"][0] * ITEM_BYTES[form["dtype"]] != span:
            raise ValueError(
                f"form {form_id}: the inner box does not span the swizzle atom"
            )
        if (form_id in WORD_TEMPLATE_FORMS) != ("template" in form):
            raise ValueError(
                f"form {form_id}: template presence does not follow the toolchain pin"
            )
    units = {u["id"]: u for u in doc["units"]}
    if len(units) != len(doc["units"]) or [u["id"] for u in doc["units"]] != sorted(
        units
    ):
        raise ValueError("manifest units are not unique and in id order")
    if tuple(sorted(doc["recipes"])) != tuple(sorted(RECIPES)) or any(
        set(doc["recipes"][r]) != {"tkinfo", "merc.finalizer_options", "e_flags"}
        for r in RECIPES
    ):
        raise ValueError("manifest recipes are not the pinned recipe pair")
    for u in doc["units"]:
        if u["stage"] not in STAGE_NAMES or not u["file"].startswith("units/"):
            raise ValueError(
                f"unit {u['id'][:16]}: stage / file outside the plan's form"
            )
        indices = [e["index"] for e in u["kernels"]]
        if not indices or sorted(indices) != list(range(len(indices))):
            raise ValueError(f"unit {u['id'][:16]}: kernel indices are not 0..n-1")
    for key in doc["keys"]:
        symbols = key["forward_image"]["kernels"]
        if sorted(symbols) != sorted(key["kernels"]):
            raise ValueError(
                f"key {key['tag']}: forward image kernels and kernel records differ"
            )
        check_key_structure(key)
        for symbol, k in key["kernels"].items():
            u = units.get(k["unit"])
            entry = (
                None
                if u is None
                else next(
                    (e for e in u["kernels"] if e["index"] == k["candidate"]["index"]),
                    None,
                )
            )
            if (
                entry is None
                or u["stage"] != k["candidate"]["stage"]
                or entry["symbol"] != k["unit_symbol"]
                or entry["executable_identity"] != k["executable_identity"]
                or u["module_identity"] != k["module_identity"]
            ):
                raise ValueError(
                    f"{symbol}: (unit, spelling, executable and module identity) names no unit kernel of candidate {k['candidate']}"
                )
            for name, value in k["launch_attributes"].items():
                if name not in LAUNCH_ATTRIBUTE_IDS:
                    raise ValueError(f"{symbol}: unknown launch attribute {name}")
            if k["launch_attributes"].get("PROGRAMMATIC_STREAM_SERIALIZATION") != (
                1 if doc["pdl_policy"] == "ENABLED" else 0
            ):
                raise ValueError(
                    f"{symbol}: the serialization attribute does not follow pdl_policy"
                )
            if [tuple(a[:2]) for a in k["load_attributes"]] != list(LOAD_PROTOCOL):
                raise ValueError(
                    f"{symbol}: load attributes are not the pinned protocol"
                )
            cluster = k["launch_attributes"].get("CLUSTER_DIMENSION")
            if (cluster is not None and list(cluster) != list(k["cluster"])) or (
                cluster is None and list(k["cluster"]) != [1, 1, 1]
            ):
                raise ValueError(
                    f"{symbol}: the cluster attribute {cluster} and the kernel's cluster {k['cluster']} disagree (the twins launch with one tuple)"
                )
            if [p["slot"] for p in k["params"]] != list(range(len(k["params"]))):
                raise ValueError(
                    f"{symbol}: parameter slots {[p['slot'] for p in k['params']]} are not 0..{len(k['params']) - 1} in order (the packers take list order)"
                )
            for record in k["params"]:
                check_param_record(record)
                for f in record["fields"]:
                    if f["kind"] != "DESCRIPTOR":
                        continue
                    d = f["source"]["descriptor"]
                    if d["form_id"] not in doc["tma_forms"]:
                        raise ValueError(f"{symbol}: unknown form {d['form_id']}")
                    rank = doc["tma_forms"][d["form_id"]]["rank"]
                    if len(d["dims"]) != rank or len(d["strides_bytes"]) != rank - 1:
                        raise ValueError(
                            f"{symbol}: descriptor binding with {len(d['dims'])} dims / {len(d['strides_bytes'])} strides for a rank-{rank} form"
                        )
        # the identities last: a structural defect is named as such before its digest consequences
        if key.get("record_digest") != record_digest(key, doc["tma_forms"]):
            raise ValueError(
                f"key {key['tag']}: the record digest is not the record's projection"
            )
    return doc


def confined_path(base, relative):
    """`base / relative` for a manifest-named file: relative, without parent references, inside `base`."""
    rel = Path(relative)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        raise ValueError(
            f"manifest path {relative!r} is not a relative path inside the plan directory"
        )
    return Path(base) / rel


def load_split_manifest(directory):
    """The committed form merged: the header with its key index (`manifest.json`) plus the records it names
    (`keys/<tag>.json`), each resolved from the storage form over the header's shared table (`shared.json`)."""
    directory = Path(directory)
    header = json.loads((directory / "manifest.json").read_text())
    keys = []
    if all(
        "kernels" in entry for entry in header["keys"]
    ):  # already full records (a merged document)
        return header
    for entry, record in record_storage.resolved_records(
        header, lambda name: confined_path(directory, name).read_bytes()
    ):
        if (
            record["tag"] != entry["tag"]
            or record["plan_id"] != entry["plan_id"]
            or record["forward_image"] != entry["forward_image"]
        ):
            raise ValueError(
                f"key {entry['tag']}: the key index and its record disagree"
            )
        keys.append(record)
    doc = {
        k: v for k, v in header.items() if k != "shared"
    }  # the storage pin is the file's
    doc["keys"] = keys
    return doc


def load_manifest(path):
    """A launch plan: the committed directory (header + key records + units) or the merged manifest file the wheel installs."""
    path = Path(path)
    doc = load_split_manifest(path) if path.is_dir() else json.loads(path.read_text())
    check_manifest(doc)
    return Manifest(doc, path)


def check_plan_identity(plan, record):
    """The one owner of the plan-identity refusal: the manifest record's plan is the catalog's resolved plan (the SM count
    is no plan input: `bind` holds the admission to the device's count, the evidence gate to its device of record)."""
    if record["plan_id"] != plan.plan_id:
        raise ValueError(
            f"manifest plan_id of key {plan.key.tag} is not the resolved plan's"
        )


# ----------------------------------------------------------------------------- program / bound
@dataclass(frozen=True)
class Executable:
    name: str
    stages: frozenset
    symbols: tuple  # the image's kernel symbols of these stages, in dispatch order
    candidates: dict  # symbol -> (stage, candidate index, row name)


@dataclass(frozen=True)
class AdmissionTransport:
    """The validated projection of an Admission handed to the native entry; produced by `bind` only."""

    plan_id: str
    artifact_id: Identity
    evidence_id: str
    routes: tuple  # ((stage, candidate index), ...) in stage order
    grids: tuple  # ((stage, (gx, gy, gz)), ...) in stage order
    required_scopes: frozenset


class Program:
    """One key's manifest record and the raw units its kernels name; `prepare` is the one readiness owner."""

    def __init__(self, plan, evidence_id, manifest, executables):
        self.plan, self.key, self.plan_id, self.evidence_id = (
            plan,
            plan.key,
            plan.plan_id,
            evidence_id,
        )
        self.manifest = manifest
        self.record = manifest.key(plan.key.tag)
        check_plan_identity(plan, self.record)
        self.units = {
            uid: manifest.unit_bytes(uid) for uid in manifest.unit_ids_of(plan.key.tag)
        }  # unit id -> raw bytes, in first-use order
        self.artifact_id = manifest.artifact_id(plan.key.tag)
        self.executables = dict(executables)
        self._loaded = {}  # (device, executable) -> frozenset of LOADED symbols
        self._kernels = {}  # device -> {symbol: (CUkernel, CUfunction)}
        self._library = {}  # device -> {unit id: CUlibrary}
        self._sm_count = {}
        self._context = {}

    @property
    def backend(self):
        return Backend.NATIVE

    def chain_spec(self):
        """The recorded PDL policy and the stage order, data."""
        return {"policy": self.manifest.pdl_policy, "order": STAGE_NAMES}

    def stage_candidates(self, stage):
        return next(s for s in self.record["stages"] if s["stage"] == stage)[
            "candidates"
        ]

    def prepare(self, device):
        """`cuLibraryLoadData` once per unit per device (the raw units), `cuLibraryGetKernel` per kernel by its spelling in
        its unit, the load protocol by attribute name, then `cuKernelGetFunction` with `cuFuncIsLoaded == LOADED` asserted
        (`cuFuncLoad` as the fallback) -- no launches."""
        if self.is_prepared(device):
            self._bind_context(device)
            return
        cu = _cu()
        dev = _check(cu.cuDeviceGet(device))
        primary = _check(cu.cuDevicePrimaryCtxRetain(dev))
        libraries = {}
        try:
            if _check(cu.cuCtxGetCurrent()) != primary:
                _check(cu.cuCtxSetCurrent(primary))
            sm_count = _check(
                cu.cuDeviceGetAttribute(
                    cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev
                )
            )
            optin = _check(
                cu.cuDeviceGetAttribute(
                    cu.CUdevice_attribute(DEVICE_ATTRIBUTE_SMEM_OPTIN_MAX), dev
                )
            )
            for uid, data in self.units.items():
                libraries[uid] = _check(
                    cu.cuLibraryLoadData(data, [], [], 0, [], [], 0)
                )
            kernels = {}
            for symbol in self.record["forward_image"]["kernels"]:
                k = self.record["kernels"][symbol]
                kernel = _check(
                    cu.cuLibraryGetKernel(
                        libraries[k["unit"]], k["unit_symbol"].encode()
                    )
                )
                static = _check(
                    cu.cuKernelGetAttribute(
                        _function_attribute(FUNCTION_ATTRIBUTE_SHARED_SIZE_BYTES),
                        kernel,
                        dev,
                    )
                )
                for name, value in LOAD_PROTOCOL:
                    v = optin - static if value == "attr97-static" else value
                    _check(
                        cu.cuKernelSetAttribute(
                            _function_attribute(FUNCTION_ATTRIBUTE_IDS[name]),
                            int(v),
                            kernel,
                            dev,
                        )
                    )
                function = _check(cu.cuKernelGetFunction(kernel))
                state = _check(cu.cuFuncIsLoaded(function))
                if state != cu.CUfunctionLoadingState.CU_FUNCTION_LOADING_STATE_LOADED:
                    _check(cu.cuFuncLoad(function))
                    state = _check(cu.cuFuncIsLoaded(function))
                if state != cu.CUfunctionLoadingState.CU_FUNCTION_LOADING_STATE_LOADED:
                    raise RuntimeError(
                        f"{symbol}: not loaded after cuFuncLoad ({state})"
                    )
                kernels[symbol] = (kernel, function)
        except BaseException:
            for library in libraries.values():
                cu.cuLibraryUnload(library)
            cu.cuDevicePrimaryCtxRelease(dev)
            raise
        # published together, after every step succeeded: a failed preparation leaves no state behind
        (
            self._context[device],
            self._sm_count[device],
            self._library[device],
            self._kernels[device],
        ) = primary, sm_count, libraries, kernels
        for name, exe in self.executables.items():
            self._loaded[(device, name)] = frozenset(
                s for s in exe.symbols if s in kernels
            )

    def sm_count(self, device):
        return self._sm_count[device]

    def _bind_context(self, device):
        """The retained primary context made current on this thread (the encoder's and the launch's precondition)."""
        cu = _cu()
        if _check(cu.cuCtxGetCurrent()) != self._context[device]:
            _check(cu.cuCtxSetCurrent(self._context[device]))

    def is_prepared(self, device):
        return all(
            device in state
            for state in (self._context, self._sm_count, self._library, self._kernels)
        )

    def ready(self, device, executable, symbols):
        exe = self.executables[executable]
        symbols = frozenset(symbols)
        return len(symbols) == len(exe.stages) and symbols <= self._loaded.get(
            (device, executable), frozenset()
        )

    def loaded_symbols(self, device, executable):
        """The symbols `prepare` loaded for an executable on a device (every kernel of the image, under the protocol)."""
        return self._loaded.get((device, executable), frozenset())

    def admitted_symbols(self, executable, admission):
        exe = self.executables[executable]
        out = []
        for stage in sorted(exe.stages, key=STAGE_NAMES.index):
            candidates = self.stage_candidates(stage)
            index = admission.routes.get(stage)
            if not isinstance(index, int) or not 0 <= index < len(candidates):
                raise ValueError(
                    f"admission route {stage}[{index!r}] names no candidate"
                )
            if candidates[index]["row"] != admission.selected.get(stage):
                raise ValueError(
                    f"admission route {stage}[{index}] is {candidates[index]['row']}, selected {admission.selected.get(stage)!r}"
                )
            out.append(candidates[index]["kernel"])
        return tuple(out)

    def bind(self, args, workspace, admission):
        """Allocation-free: identity fields, workspace model, layout, addresses verified as the JIT twin verifies them; the
        parameter blobs of the admitted kernels packed from the records; the transport projected from the Admission."""
        facts = tensor_facts(args, workspace)
        binding.check_admission(admission, self, facts)
        binding.check_workspace_model(workspace.model, self.plan.geometry, facts)
        binding.check_layout(facts, self.key, self.plan.geometry, self.plan.g_location)
        binding.check_addresses(facts)
        device = facts["device"]
        if not self.is_prepared(device):
            raise RuntimeError(f"program not prepared on device {device}")
        if admission.sm_count != self._sm_count[device]:
            raise ValueError(
                f"admission.sm_count {admission.sm_count} != device {device} multiprocessor count {self._sm_count[device]}"
            )
        for name in self.executables:
            self.admitted_symbols(name, admission)
        transport = AdmissionTransport(
            admission.plan_id,
            admission.artifact_id,
            admission.evidence_id,
            tuple((s, admission.routes[s]) for s in STAGE_NAMES),
            tuple((s, tuple(admission.grids[s])) for s in STAGE_NAMES),
            frozenset(admission.required_scopes),
        )
        B, N = facts["x"][0][0], facts["x"][0][1]
        pointers = {name: facts["address", name][0] for name in TENSOR_NAMES}
        evaluator = ParamLeafEvaluator(B, N, admission.sm_count, tensor_leaves(facts))
        packer = ParamPacker(
            evaluator,
            TensorMapEncoder(self.manifest.forms),
            pointers,
            {"eps": float(args.eps)},
        )
        blobs = {}
        for stage, index in transport.routes:
            symbol = self.stage_candidates(stage)[index]["kernel"]
            blobs[stage] = (symbol, packer.pack(self.record["kernels"][symbol]))
        return Bound(self, admission, transport, device, blobs)


@dataclass(frozen=True)
class Bound:
    program: Program
    admission: object
    transport: AdmissionTransport
    device: int
    blobs: dict  # stage -> (symbol, [slot bytes])

    def launch(self, stream):
        self._launch("forward", stream)

    def stage(self, name):
        if name not in STAGE_NAMES:
            raise ValueError(f"unknown stage {name!r}")
        return StageLaunch(self, name)

    def _launch(self, executable, stream):
        cu = _cu()
        handle = cu.CUstream(int(stream))
        context = self.program._context.get(self.device)
        if context is None:
            raise RuntimeError(f"no context was prepared for device {self.device}")
        if _check(cu.cuCtxGetCurrent()) != context:
            raise RuntimeError(
                f"the current CUDA context is not device {self.device}'s primary context the program was prepared under"
            )
        capturing = (
            _check(cu.cuStreamIsCapturing(handle))
            != cu.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE
        )
        form = ExecutionForm.GRAPH if capturing else ExecutionForm.EAGER
        if Scope(Backend.NATIVE, form) not in self.transport.required_scopes:
            raise RuntimeError(
                f"execution form {form.value} is not in the admission's required scopes"
            )
        symbols = self.program.admitted_symbols(executable, self.admission)
        if not self.program.ready(self.device, executable, symbols):
            raise RuntimeError(
                f"{executable} is not ready on device {self.device}: {sorted(symbols)}"
            )
        composer = PdlChainComposer(self.program.manifest.pdl_policy)
        grids = dict(self.transport.grids)
        for stage in composer.order(self.program.executables[executable].stages):
            symbol, blobs = self.blobs[stage]
            record = self.program.record["kernels"][symbol]
            Launcher.launch(
                self.program._kernels[self.device][symbol][1],
                record,
                grids[stage],
                blobs,
                composer.attributes(record),
                handle,
            )


@dataclass(frozen=True)
class StageLaunch:
    bound: Bound
    name: str

    def launch(self, stream):
        self.bound._launch(self.name, stream)


class PdlChainComposer:
    """The launches in stage order on one stream under the manifest's recorded policy: the serialization attribute on
    every launch, its value the policy (1 under ENABLED, 0 under OFF -- the DSL's own launch form)."""

    def __init__(self, policy):
        if policy not in PDL_POLICIES:
            raise ValueError(f"unknown pdl_policy {policy!r}")
        self.policy = policy

    def order(self, stages):
        return tuple(s for s in STAGE_NAMES if s in stages)

    def attributes(self, record):
        """(name, value) launch attributes of a record under the policy."""
        attrs = (
            [
                (
                    "CLUSTER_DIMENSION",
                    tuple(record["launch_attributes"]["CLUSTER_DIMENSION"]),
                )
            ]
            if "CLUSTER_DIMENSION" in record["launch_attributes"]
            else []
        )
        attrs.append(
            ("PROGRAMMATIC_STREAM_SERIALIZATION", 1 if self.policy == "ENABLED" else 0)
        )  # always passed, as the DSL does
        return tuple(attrs)


class Launcher:
    """`cuLaunchKernelEx` with the admitted record and the grid handed in: block and dynamic shared memory from the
    record, the cluster dimension and the serialization attribute only."""

    @staticmethod
    def launch(function, record, grid, blobs, attributes, stream):
        cu = _cu()
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = (int(g) for g in grid)
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = (int(b) for b in record["block"])
        cfg.sharedMemBytes = int(record["dynamic_smem_bytes"])
        cfg.hStream = stream
        attrs = []
        for name, value in attributes:
            a = cu.CUlaunchAttribute()
            a.id = cu.CUlaunchAttributeID(LAUNCH_ATTRIBUTE_IDS[name])
            if name == "CLUSTER_DIMENSION":
                a.value.clusterDim.x, a.value.clusterDim.y, a.value.clusterDim.z = value
            else:
                a.value.programmaticStreamSerializationAllowed = int(value)
            attrs.append(a)
        cfg.attrs, cfg.numAttrs = attrs, len(attrs)
        buffers = [ctypes.create_string_buffer(b, len(b)) for b in blobs]
        params = (ctypes.c_void_p * len(buffers))(
            *[ctypes.addressof(b) for b in buffers]
        )
        _check(cu.cuLaunchKernelEx(cfg, function, ctypes.addressof(params), 0))


# ----------------------------------------------------------------------------- binding checks (pure; no driver)
def tensor_facts(args, workspace):
    """The binding facts (`binding.tensor_facts`) read from torch-style tensors: `shape`, `stride()`, `dtype`,
    `data_ptr()`, `device`."""
    return binding.tensor_facts(
        args,
        workspace,
        lambda t: (t.device.type, t.device.index if t.device.index is not None else 0),
        lambda t: (t.shape, t.stride(), t.dtype),
    )


def tensor_leaves(facts):
    """Every tensor's extents and strides by (tensor, leaf, mode): the values the entry's declared dynamic positions take."""
    leaves = {}
    for name in TENSOR_NAMES:
        shape, stride, _dtype = facts[name]
        for mode, (e, s) in enumerate(zip(shape, stride)):
            leaves[(name, "extent", mode)] = int(e)
            leaves[(name, "stride", mode)] = int(s)
    return leaves


# ----------------------------------------------------------------------------- compile (= the key's manifest record)
def compile(plan, ledger, executables, manifest):
    """The native twin of `jit.compile`: the key's record and units from `manifest`, one `Executable` per exposed entry
    (the forward and the standalone stages share the units), the program pinning `ledger.evidence_id`."""
    record = manifest.key(plan.key.tag)
    built = {}
    for name in executables:
        if name not in EXECUTABLES:
            raise ValueError(f"unknown executable {name!r}")
        stages = frozenset(STAGE_NAMES) if name == "forward" else frozenset({name})
        candidates = {}
        for stage in record["stages"]:
            if stage["stage"] in stages:
                for i, c in enumerate(stage["candidates"]):
                    candidates[c["kernel"]] = (stage["stage"], i, c["row"])
        symbols = tuple(
            s for s in record["forward_image"]["kernels"] if s in candidates
        )
        built[name] = Executable(name, stages, symbols, candidates)
    return Program(plan, ledger.evidence_id, manifest, built)
