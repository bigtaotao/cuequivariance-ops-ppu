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


"""The committed launch plan's storage form `trimul-sm107-record-storage/1`: the key records factored over the values
they share.  Across the keys of one plan the kernel records (one per compiled instance signature), the stage tables, the
workspace record and the ABI record repeat verbatim; the committed form keeps one copy of each distinct value in
`shared.json` under its content id (the sha-256 of its canonical JSON) and the key record names the id in its place
(`{"shared": id}`).  The loader resolves a record before anything reads it, so the record digest -- a projection of the
resolved record -- and every identity are those of the unfactored record; a record without the storage marker is already
resolved (a scratch or synthetic plan).  Standard library only: the generator imports this module, the renderer loads it
by path, the loader imports it."""

import copy
import hashlib
import json

STORAGE_SCHEMA = "trimul-sm107-record-storage/1"
SHARED_FILE = "shared.json"
MARKER = "storage"  # the factored record's field naming the storage schema
REF = "shared"  # {REF: content id} in place of a shared value
SECTIONS = (
    "stages",
    "workspace",
    "abi",
)  # whole sections shared across the keys of a plan
KERNELS = "kernels"  # symbol -> kernel record: each record shared on its own


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def content_id(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def is_reference(value):
    return (
        isinstance(value, dict) and set(value) == {REF} and isinstance(value[REF], str)
    )


def factor(records):
    """-> (the factored records, the shared table): every shared section and kernel record replaced by its reference;
    the table's values are in content-id order."""
    table = {s: {} for s in SECTIONS + (KERNELS,)}
    out = []
    for rec in records:
        if rec.get(MARKER) is not None:
            raise ValueError(f"key {rec.get('tag')}: already factored")
        f = dict(rec)
        for s in SECTIONS:
            cid = content_id(rec[s])
            table[s][cid] = copy.deepcopy(rec[s])
            f[s] = {REF: cid}
        f[KERNELS] = {}
        for symbol, kernel in rec[KERNELS].items():
            cid = content_id(kernel)
            table[KERNELS][cid] = copy.deepcopy(kernel)
            f[KERNELS][symbol] = {REF: cid}
        f[MARKER] = STORAGE_SCHEMA
        out.append(f)
    shared = {"schema": STORAGE_SCHEMA}
    shared.update({s: dict(sorted(v.items())) for s, v in table.items()})
    return out, shared


def _value(shared, section, ref, where):
    if not is_reference(ref):
        raise ValueError(f"{where}: not a shared reference")
    value = shared.get(section, {}).get(ref[REF])
    if value is None:
        raise ValueError(
            f"{where}: shared {section} {ref[REF][:16]} is not in the table"
        )
    if content_id(value) != ref[REF]:
        raise ValueError(
            f"{where}: shared {section} {ref[REF][:16]} does not hash to its id"
        )
    return copy.deepcopy(value)


def resolve(record, shared):
    """The unfactored record.  A record without the marker is returned as it is; a factored record needs the table of
    its schema, every reference resolves to a value of its own content id."""
    marker = record.get(MARKER)
    if marker is None:
        return record
    if marker != STORAGE_SCHEMA:
        raise ValueError(
            f"key {record.get('tag')}: storage schema {marker!r} is not {STORAGE_SCHEMA!r}"
        )
    if shared is None:
        raise ValueError(
            f"key {record.get('tag')}: a factored record without the plan's shared table"
        )
    if shared.get("schema") != STORAGE_SCHEMA:
        raise ValueError(
            f"shared table schema {shared.get('schema')!r} is not {STORAGE_SCHEMA!r}"
        )
    tag = record.get("tag")
    out = {k: v for k, v in record.items() if k != MARKER}
    for s in SECTIONS:
        out[s] = _value(shared, s, record[s], f"key {tag}: {s}")
    out[KERNELS] = {
        symbol: _value(shared, KERNELS, ref, f"key {tag}: kernel {symbol}")
        for symbol, ref in record[KERNELS].items()
    }
    return out


def resolved_records(header, read_bytes):
    """(key index entry, its resolved record) for every key of a plan header, in index order; `read_bytes(relative)`
    reads a file of the plan directory as the bytes on disk (the caller's path confinement; the shared table's pin is
    checked over those bytes, never over a decoded text).  A header without a shared pin names plain records.  The
    table is read at the first factored record (a plain plan never reads it; a record path the caller refuses is
    refused before any table)."""
    shared, loaded, out = None, False, []
    for entry in header["keys"]:
        record = json.loads(read_bytes(entry["record"]))
        if record.get(MARKER) is not None and not loaded:
            shared = load_shared(header, read_bytes)
            loaded = True
        out.append((entry, resolve(record, shared)))
    return out


def shared_pin(shared_bytes):
    """The header's pin of the shared table: its file name and sha-256."""
    return {"file": SHARED_FILE, "sha256": hashlib.sha256(shared_bytes).hexdigest()}


def load_shared(header, read_bytes):
    """The shared table a header pins (None without a pin), its bytes verified against the pin; `read_bytes(file)` reads
    a file of the plan directory."""
    pin = header.get("shared")
    if pin is None:
        return None
    if pin.get("file") != SHARED_FILE:
        raise ValueError(
            f"the header pins the shared table as {pin.get('file')!r}, not {SHARED_FILE!r}"
        )
    data = read_bytes(pin["file"])
    if hashlib.sha256(data).hexdigest() != pin["sha256"]:
        raise ValueError(
            f"{pin['file']}: the shared table is not the one the header pins"
        )
    return json.loads(data)
