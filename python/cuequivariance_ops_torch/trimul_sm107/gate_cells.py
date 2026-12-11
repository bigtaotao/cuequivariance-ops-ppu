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


"""The gate-cell documents (the receipt ledger and qualification section, the gate matrix), one per width [C, D]: the cells each
route cell class must hold passing receipts on, per obligation.  Every production width's document holds the width's
coverage cells (one sequence length per residue class N mod 64 over its range, both directions, both sheet bias states:
every N mod 8 residue, pitch band and store mode), the requirement sheet's cells (the performance cells with the
locked-clock timing obligations), the route-boundary cells of its predicates and of the contraction's tile / ring
flips, and the derived cells (at least one cell per class-level and signature-level requirement, never hand-listed);
a generic width's document holds its gate-matrix cells.  Consumed by `admission.qualify` through the adapter, per
width.  DSL-free."""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

from .ledger import STAGES, instance_signatures
from .problem import ForwardKey, store_mode_of
from .schema.admission import (
    STAGE_INSTANCE_OBLIGATIONS,
    Backend,
    Cell,
    CellEvidence,
    ExecutionForm,
    Identity,
    Obligation,
    Scope,
)
from .schema.resources import SM107
from .schema import exprs as X
from .schema import widths
from .schema.widths import RoutePredicate
from .admission import MIN_N

GENERIC_WIDTHS = (
    32,
    64,
)  # C = D; the 24 generic keys of the identity-key manifest (gate matrix: N = 64 TMA_BOX, N = 68 DIRECT)
GENERIC_NS = (64, 68)
BIAS_STATES = {
    "none": (0, 0, 0),
    "off": (0, 1, 1),
    "on": (1, 1, 1),
}  # the three bias states of the gate-matrix cells
SM_COUNT = (
    SM107.SM_COUNT_OF_RECORD
)  # the device of record: the manifest routes its cells for it
DERIVED_DOMAIN = (
    "derived"  # cells the generator derives so that every requirement has one
)
GENERIC_GATE_GRID_N_MAX = (
    2048  # the gate grid of a width without a table entry: every legal N up to here
)
SHEET_BIAS = {
    "bias": (1, 1, 1),
    "nobias": (0, 1, 1),
}  # the requirement sheet's two bias states (the public operator's reachable ones)
DIRECTIONS = ("outgoing", "incoming")
PITCH_BANDS = (  # N mod 64: the aligned class, then the eight-residue bands (the contraction's pitch residue classes)
    ("aligned", 0, 0),
    ("1-8", 1, 8),
    ("9-16", 9, 16),
    ("17-24", 17, 24),
    ("25-32", 25, 32),
    ("33-40", 33, 40),
    ("41-48", 41, 48),
    ("49-56", 49, 56),
    ("57-63", 57, 63),
)
PREDICATE_BOUNDARY_BS = (
    1,
    2,
    4,
    8,
    16,
)  # the batch sizes a position predicate's crossing is witnessed at
TILE_FLIP_NS = (
    32,
    64,
    128,
    129,
    192,
    193,
    384,
    385,
    575,
    576,
)  # packed / PAIR_192 / PAIR_256 / DEEP flips, both sides
COVERAGE_CELL_SOURCE = (
    "coverage cell: one sequence length per residue class N mod 64 of the width's range"
)
REQUIREMENT_CELL_SOURCE = "requirement cell of the width's sheet ({kind})"
PREDICATE_BOUNDARY_SOURCE = "route-boundary cell: both sides of {predicate} at B = {B}"
TILE_BOUNDARY_SOURCE = "route-boundary cell: the contraction tile / ring flips"
DERIVED_VERIFY_SOURCE = (
    "derived: the smallest legal workload whose admission selects the class"
)
DERIVED_SIGNATURE_SOURCE = "derived: the representative cell of the first class compiling the signature at the stage"
DERIVED_STRESS_SOURCE = "derived: the class's largest enumerated workload (GPU-filling graph replays of the class itself)"
SUBSTITUTE_STRESS_SOURCE = "derived: the evidence policy's stress substitute -- the full protocol at the largest batch it fits, for the class's largest enumerated workload"
BOUND_STRESS_SOURCE = "derived: the class's largest enumerated workload, verified at its own batch -- its stress obligation is taken at the evidence policy's substitute"
SCHEMA = "trimul-sm107-gate-cells/4"  # /4: every cell states its key's store mode (`store_mode`); /3: one document per width (`width`), its coverage, requirement and boundary cells


@dataclass(frozen=True)
class GateCell:
    cell: Cell
    key_tag: str
    selected: tuple  # ((stage, instance), ...) -- the route cell class
    obligation: Obligation
    stage: str  # STAGE_INSTANCE obligations
    signature: (
        str  # STAGE_INSTANCE obligations: the instance the cell exercises at that stage
    )
    sources: tuple  # evidence descriptions: the generator's cell kinds
    domain: str  # "production" (the 50 keys) | "generic" (the 36 generic keys)
    mask: str = "all"  # the mask the cell's receipt must be taken on
    adversarial: str = (
        "none"  # the adversarial input the cell's receipt must be taken on
    )
    representative: bool = False  # STAGE_INSTANCE obligations: the one cell per (signature, obligation) a passing
    # sanitizer receipt must be on -- the signature's smallest production cell, else its first gate cell

    @property
    def evidence(self):
        return CellEvidence(self.cell, self.mask, self.adversarial)


DOCUMENTATION_FIELDS = (
    "sources",
    "domain",
)  # per cell: the human-readable provenance; `generated_from`'s prose fields likewise -- neither is evaluator input
GENERATED_FROM_PROSE = (
    "receipt_ledger",
    "tail_cases",
    "gate_matrix",
    "coverage",
)  # the first three: a legacy document's prose (no width writes them now), kept out of its identity as before


def manifest_identity(doc):
    """The manifest's identity: the sha256 of its canonical JSON without the documentation strings (the cells'
    `sources` and `domain`, the prose of `generated_from`), so that two renderings of the same cells, obligations and
    input hashes are one manifest: documentation-only changes do not affect the manifest identity."""
    cells = [
        {k: v for k, v in c.items() if k not in DOCUMENTATION_FIELDS}
        for c in doc["cells"]
    ]
    generated_from = {
        k: v for k, v in doc["generated_from"].items() if k not in GENERATED_FROM_PROSE
    }
    stripped = dict(doc, cells=cells, generated_from=generated_from)
    return hashlib.sha256(
        json.dumps(stripped, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


@dataclass(frozen=True)
class GateCells:
    cells: tuple
    manifest_id: str
    sm_count: object  # the SM count the cells were routed for (the document's device of record); None = no document
    width: object  # (C, D): the width the document covers; None = no document

    @classmethod
    def load(cls, path, width):
        """The width's document: a document of another width is refused by name (a swapped shard never loads)."""
        data = Path(path).read_bytes()
        doc = json.loads(data)
        if doc.get("schema") != SCHEMA:
            raise ValueError(
                f"gate-cell document schema {doc.get('schema')!r}, expected {SCHEMA!r}"
            )
        if tuple(doc["width"]) != tuple(int(v) for v in width):
            raise ValueError(
                f"gate-cell document of width {doc['width']} opened as width {list(width)}"
            )
        cells = tuple(
            GateCell(
                Cell(c["B"], c["N"], c["direction"], tuple(c["bias"])),
                c["key"],
                tuple((s, c["selected"][s]) for s in STAGES),
                Obligation(o["obligation"]),
                o.get("stage", ""),
                o.get("signature", ""),
                tuple(c["sources"]),
                c["domain"],
                c["mask"],
                c["adversarial"],
                bool(o.get("representative", False)),
            )
            for c in doc["cells"]
            for o in c["obligations"]
        )
        return cls(
            cells, manifest_identity(doc), int(doc["sm_count"]), tuple(doc["width"])
        )

    @classmethod
    def synthetic(cls, cells, label, sm_count, width):
        return cls(
            tuple(cells),
            hashlib.sha256(label.encode()).hexdigest(),
            sm_count,
            tuple(width) if width is not None else None,
        )

    @classmethod
    def empty(cls):
        return cls((), hashlib.sha256(b"").hexdigest(), None, None)

    def cells_for(self, key_tag, selected, obligation):
        sel = tuple((s, selected[s]) for s in STAGES)
        return tuple(
            sorted(
                {
                    g.evidence
                    for g in self.cells
                    if g.key_tag == key_tag
                    and g.selected == sel
                    and g.obligation is obligation
                },
                key=repr,
            )
        )

    def cells_for_signature(self, signature, obligation):
        """The signature's representative cell for the obligation: one passing receipt there meets the requirement
        (a failure on any cell of the signature still blocks: admission.qualify scans the signature's pool)."""
        return tuple(
            sorted(
                {
                    g.evidence
                    for g in self.cells
                    if g.signature == signature
                    and g.obligation is obligation
                    and g.representative
                },
                key=repr,
            )
        )


# ----------------------------------------------------------------------------- generation
# the manifest's `sources` vocabulary: the generator's cell kinds
ROUTE_BOUNDARY_CELL_SOURCE = "route-boundary cell"
GENERIC_CELL_SOURCE = "generic-width cell"


def _cell_key(B, N, C, D, direction, bias):
    hb, hvi, hvo = bias
    return ForwardKey.from_problem(
        C, D, direction == "outgoing", bool(hb), bool(hvi), bool(hvo), N
    )


ADVERSARIAL_NONE = "none"  # every gate cell is driven with plain inputs


def _obligation_records(key, selected, obligations):
    """The manifest's obligation entries of a cell: stage instances carry stage + signature, the rest bare (STRESS is
    the cell's own: the class's GPU-filling replays at this workload)."""
    out = []
    sigs = instance_signatures(key, selected)
    for o, st in obligations:
        if st:
            out.append({"obligation": o.value, "stage": st, "signature": sigs[st]})
        else:
            out.append({"obligation": o.value})
    return out


def _entry(B, N, C, D, direction, bias, mask, source, obligations, domain, admit):
    key = _cell_key(B, N, C, D, direction, bias)
    a = admit(key, B, N)
    return {
        "B": B,
        "N": N,
        "C": C,
        "D": D,
        "direction": direction,
        "bias": list(bias),
        "mask": mask,
        "adversarial": ADVERSARIAL_NONE,
        "key": key.tag,
        "store_mode": key.store_mode.value,
        "selected": dict(a.selected),
        "sources": [source],
        "domain": domain,
        "obligations": _obligation_records(key, dict(a.selected), obligations),
    }


def _legacy(tag):
    v = [int(x) for x in tag.split("_")]
    return (
        v[0],
        v[1],
        bool(v[2]),
        bool(v[3]),
        bool(v[4]),
        v[5],
        bool(v[6]),
        bool(v[7]),
        bool(v[8]),
    )


def cells_sorted(entries):
    """The manifest's cell order, by the cell's structure alone -- compile key, workload, bias state, mask, adversarial
    input -- never by its documentation strings: documentation-only changes do not affect the structural ordering."""
    return sorted(
        entries.values(),
        key=lambda e: (
            e["key"],
            e["B"],
            e["N"],
            e["direction"],
            e["bias"],
            e["mask"],
            e["adversarial"],
        ),
    )


def gate_grid_n_max(key):
    """The gate grid's largest N of the key's width: the table entry's, GENERIC_GATE_GRID_N_MAX without one."""
    row = widths.width_row(key.C, key.D)
    return row.gate_grid_n_max if row is not None else GENERIC_GATE_GRID_N_MAX


def legal_ns(key):
    """The N values whose derived key (contract tile, store mode) is `key` (S8), within the width's gate grid."""
    hb, hvi, hvo = key.bias_state
    return [
        N
        for N in range(MIN_N, gate_grid_n_max(key) + 1)
        if ForwardKey.from_problem(
            key.C, key.D, key.outgoing, bool(hb), bool(hvi), bool(hvo), N
        )
        == key
    ]


def _crossing(predicate, threshold, N):
    """The B at which a position predicate flips at N: B * N^2 >= T flips at ceil(T / N^2), B * N^2 <= T stops holding
    at T // N^2 + 1; None for another predicate."""
    if predicate is RoutePredicate.POSITIONS_AT_LEAST:
        return -(-threshold // (N * N))
    if predicate is RoutePredicate.POSITIONS_AT_MOST:
        return threshold // (N * N) + 1
    return None


def _position_crossings(composition, N):
    """The B at which each position predicate of the composition flips at N."""
    out = []
    for stage in (composition.projection, composition.output):
        for p in stage.predicated:
            b = _crossing(p.predicate, p.threshold, N)
            if b is not None:
                out.append(b)
    return out


def _refinement_crossings(key, N):
    """The B at which each contraction refinement the key compiles flips at N: a position term's crossing where the
    refinement's whole predicate (the refined row's own and its terms) changes there -- none where it never holds."""
    from .catalog import resolve

    refinements = {r.row: r for r in widths.width_row(key.C, key.D).contraction}
    out = []
    for c in resolve(key).contraction:
        r = refinements.get(c.row.name)
        for p, threshold in r.terms if r is not None else ():
            b = _crossing(p, threshold, N)
            if b is None:
                continue
            before, at = (
                X.evaluate(c.predicate, {"B": v, "N": N, "sm_count": 0}, X.PY_OPS)
                for v in (b - 1, b)
            )
            if before != at:
                out.append(b)
    return out


def route_crossing_b(key, N):
    """The smallest B beyond which no route predicate of the key's width changes at N: the largest crossing of its
    B-monotone position predicates -- the compositions' and the contraction refinements' the key compiles (the band
    predicate is dominated by the weight-stationary threshold at [256, 256]), 1 for a width without one -- the B sweep
    of `reachable_classes` ends there (or at its floor)."""
    row = widths.width_row(key.C, key.D)
    if row is None:
        return 1
    return max(
        [1]
        + _position_crossings(row.composition(key), N)
        + _refinement_crossings(key, N)
    )


def reachable_classes(key, sm_count, b_floor=1):
    """The route cell classes the key's legal workloads can select, with each class's representative cell (the
    smallest workload by B*N, then N) and its largest enumerated workload (by B*N^2: the GPU-filling regime) -- from
    the plan's route predicates (`admission.selected_rows`) over every legal N of the key and every B from 1 to the
    route's last crossing at that N (`route_crossing_b`) or `b_floor` (the requirement sheet's largest B), so that
    every threshold the catalog's predicates cross is witnessed."""
    from .catalog import resolve
    from .admission import selected_rows

    plan = resolve(key)
    first, largest = {}, {}
    for N in legal_ns(key):
        for B in range(1, max(route_crossing_b(key, N), b_floor) + 1):
            sel = selected_rows(plan, B, N, sm_count)
            if sel not in first or (B * N, N) < (
                first[sel][0] * first[sel][1],
                first[sel][1],
            ):
                first[sel] = (B, N)
            if sel not in largest or B * N * N > largest[sel][0] * largest[sel][1] ** 2:
                largest[sel] = (B, N)
    return {sel: (first[sel], largest[sel]) for sel in first}


# ----------------------------------------------------------------------------- the width's own cells
def pitch_band(N):
    r = N % 64
    for name, lo, hi in PITCH_BANDS:
        if lo <= r <= hi:
            return name
    raise AssertionError(N)


def coverage_ns(n_min, n_max):
    """One N per residue class mod 64, the samples spread over [n_min, n_max] (class r at the r-th 64th of the range,
    moved up to the next N of its class; wrapped to the class's first legal N when that leaves the range), plus both
    ends of the range and the length below its maximum."""
    span = n_max - n_min
    ns = {n_min, n_max, n_max - 1}
    for r in range(64):
        target = n_min + (span * r) // 64
        n = target + ((r - target) % 64)
        if n > n_max:
            n = n_min + ((r - n_min) % 64)
        if n_min <= n <= n_max:
            ns.add(n)
    return sorted(ns)


def _witness(n, step, in_class, n_max):
    """The first legal N of the composition's key class from n in direction step (None when the range ends)."""
    while MIN_N <= n <= n_max:
        if in_class(n):
            return n
        n += step
    return None


def predicate_boundary_witnesses(width, composition, n_max):
    """Per predicated candidate of the composition and per B of PREDICATE_BOUNDARY_BS: (B, N false, N true, stage name,
    source) -- a legal workload of the composition\'s own key class on each side of the predicate, the comparator\'s
    inclusivity respected (POSITIONS_AT_LEAST T: the largest N with B N^2 < T and the smallest with B N^2 >= T;
    POSITIONS_AT_MOST T: the largest with B N^2 <= T and the smallest with B N^2 > T; N_ODD: an odd / even pair);
    a side without a legal witness in [MIN_N, n_max] yields no pair."""

    def in_class(n):
        return composition.applies_to(
            ForwardKey.from_problem(width.C, width.D, True, True, True, True, n)
        )

    out = []
    for stage_name, stage in (
        ("proj", composition.projection),
        ("out", composition.output),
    ):
        for p in stage.predicated:
            label = f"{p.row} {p.predicate.value}"
            if p.predicate is RoutePredicate.POSITIONS_AT_LEAST:
                T = int(p.threshold)
                for B in PREDICATE_BOUNDARY_BS:
                    n_true = (
                        math.isqrt((T - 1) // B) + 1
                    )  # the smallest N with B N^2 >= T
                    pair = (
                        _witness(n_true - 1, -1, in_class, n_max),
                        _witness(n_true, 1, in_class, n_max),
                    )
                    if None not in pair:
                        out.append(
                            (
                                B,
                                *pair,
                                stage_name,
                                PREDICATE_BOUNDARY_SOURCE.format(
                                    predicate=f"{label} {T}", B=B
                                ),
                            )
                        )
            elif p.predicate is RoutePredicate.POSITIONS_AT_MOST:
                T = int(p.threshold)
                for B in PREDICATE_BOUNDARY_BS:
                    n_true = math.isqrt(T // B)  # the largest N with B N^2 <= T
                    pair = (
                        _witness(n_true + 1, 1, in_class, n_max),
                        _witness(n_true, -1, in_class, n_max),
                    )
                    if None not in pair:
                        out.append(
                            (
                                B,
                                *pair,
                                stage_name,
                                PREDICATE_BOUNDARY_SOURCE.format(
                                    predicate=f"{label} {T}", B=B
                                ),
                            )
                        )
            elif p.predicate is RoutePredicate.N_ODD:
                for odd in (129, 1285):
                    if odd + 1 <= n_max and in_class(odd) and in_class(odd + 1):
                        out.append(
                            (
                                1,
                                odd + 1,
                                odd,
                                stage_name,
                                PREDICATE_BOUNDARY_SOURCE.format(predicate=label, B=1),
                            )
                        )
    return out


def predicate_boundary_cells(width, composition, n_max):
    """(B, N, source) for both witnesses of every pair of `predicate_boundary_witnesses`."""
    return [
        (B, n, source)
        for B, n_false, n_true, _stage, source in predicate_boundary_witnesses(
            width, composition, n_max
        )
        for n in (n_false, n_true)
    ]


def tile_boundary_cells(n_max):
    return [(1, n, TILE_BOUNDARY_SOURCE) for n in TILE_FLIP_NS if n <= n_max]


def requirement_cells(sheet_path, width):
    """The width's cells of the requirement sheet (`"<C>x<D>": {perf_cells, correctness_cells}`, each cell B / S /
    bias) as (B, N, bias state, kind) records; a width the sheet does not list has none."""
    sheet = json.loads(Path(sheet_path).read_text())
    entry = sheet.get(f"{width[0]}x{width[1]}")
    if entry is None:
        raise ValueError(
            f"the requirement sheet has no entry for width {width[0]}x{width[1]}: a production width needs its cells"
        )
    out = []
    for kind in ("perf", "correctness"):
        for c in entry[f"{kind}_cells"]:
            out.append((int(c["B"]), int(c["S"]), SHEET_BIAS[c["bias"]], kind))
    return out


def coverage_matrix(cells):
    """{(residue mod 8, pitch band, store mode, direction, bias): cells} over a document's cells, every realizable class
    a key (zero where no cell lies in it): a band of eight consecutive residues holds one of each residue mod 8, the
    aligned class residue 0 alone; the store mode is the residue's (TMA_BOX at 0)."""
    classes = {}
    for name, lo, hi in PITCH_BANDS:
        for residue in {r % 8 for r in range(lo, hi + 1)}:
            store = store_mode_of(
                MIN_N + residue
            ).name  # the residue's store mode, from its owner
            for direction in DIRECTIONS:
                for bias in SHEET_BIAS.values():
                    classes[(residue, name, store, direction, bias)] = 0
    for c in cells:
        N = c["N"]
        key = (
            N % 8,
            pitch_band(N),
            store_mode_of(N).name,
            c["direction"],
            tuple(c["bias"]),
        )
        if key in classes:
            classes[key] += 1
    return classes


def format_matrix(classes):
    lines = ["residue  band    store    direction  bias  cells"]
    for (residue, band, store, direction, bias), n in sorted(
        classes.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][3], kv[0][4])
    ):
        flag = "  <-- EMPTY" if n == 0 else ""
        lines.append(
            f"{residue:>7}  {band:<7} {store:<8} {direction:<9}  {''.join(map(str, bias)):<4}  {n:>5}{flag}"
        )
    empty = sum(1 for n in classes.values() if n == 0)
    lines.append(f"{len(classes)} classes, {empty} empty")
    return "\n".join(lines)


def job_counts(doc):
    """The counted job manifest of a document: cells and obligations per obligation and backend-neutral form, the
    representative sanitizer cells, the timing lanes, the classes and signatures."""
    per = {}
    representatives = 0
    classes = set()
    signatures = set()
    for c in doc["cells"]:
        classes.add((c["key"], tuple(c["selected"][s] for s in STAGES)))
        for o in c["obligations"]:
            per[o["obligation"]] = per.get(o["obligation"], 0) + 1
            if o.get("representative"):
                representatives += 1
            if o.get("signature"):
                signatures.add(o["signature"])
    return {
        "cells": len(doc["cells"]),
        "obligations": dict(sorted(per.items())),
        "representative_sanitizer_cells": representatives,
        "timing_cells": sum(
            1
            for c in doc["cells"]
            if any(o["obligation"].startswith("ab_locked") for o in c["obligations"])
        ),
        "classes": len(classes),
        "signatures": len(signatures),
    }


@dataclass(frozen=True)
class GateInputs:
    """The generator's inputs by role (paths, or None where the width needs none): the requirement sheet (every
    production width)."""

    requirement_cells: object = None
    identity_keys: object = None  # the width's identity-key manifest: the derived cells' domain (every width)

    def need(self, *names):
        missing = [n for n in names if getattr(self, n) is None]
        if missing:
            raise ValueError(f"the gate-cell generator needs {missing} for this width")


TIMING_OBLIGATIONS = (Obligation.AB_LOCKED_FORWARD,)


def build_manifest(width, inputs, sm_count, policy_path):
    """The width's document: for a production width its requirement cells (VERIFY_HASH; the performance cells with the
    locked-clock timing obligations), its coverage cells, the route-boundary cells of its table entry, of its predicates
    and of the contraction's flips; for a generic width the gate-matrix cells; then the derived
    cells: every class without a VERIFY_HASH or STRESS cell and every (stage, signature) without a sanitizer / memcheck
    cell receives one from the admission over the reachable classes (a stress obligation the evidence policy binds to
    a substitute cell is placed there, its bound cell keeping a verify obligation).  Every cell is routed by
    `admission.admit` at `sm_count`."""
    from .ledger import EvidencePolicy, Ledger
    from .admission import admit as _admit

    width = tuple(int(v) for v in width)
    C, D = width
    row = widths.width_row(C, D)
    policy = EvidencePolicy.load(policy_path)
    ident, scopes = (
        Identity("", ""),
        frozenset({Scope(Backend.JIT, ExecutionForm.EAGER)}),
    )

    def admit(key, B, N):
        a = _admit(
            key, B, N, sm_count, ident, scopes, Ledger.empty(), GateCells.empty()
        )
        if a.rejections:
            raise ValueError(
                f"gate cell {key.tag} B{B} N{N} is not a legal workload: {a.rejections}"
            )
        return a

    entries = {}

    def add(e):
        k = (
            e["key"],
            e["B"],
            e["N"],
            e["direction"],
            tuple(e["bias"]),
            e["mask"],
            e["adversarial"],
            e["domain"],
        )
        if k in entries:
            cur = entries[k]
            cur["sources"] = sorted(set(cur["sources"]) | set(e["sources"]))
            seen = {(o["obligation"], o.get("stage", "")) for o in cur["obligations"]}
            cur["obligations"] += [
                o
                for o in e["obligations"]
                if (o["obligation"], o.get("stage", "")) not in seen
            ]
        else:
            entries[k] = e

    def width_entry(B, N, direction, bias, source, obligations, domain):
        return _entry(
            B, N, C, D, direction, bias, "all", source, obligations, domain, admit
        )

    generated_from = {"evidence_policy_sha256": policy.policy_id}
    inputs.need(
        "identity_keys"
    )  # the compiled domain is authoritative for every width's derived cells
    domain_tags = {
        "_".join(str(int(v)) for v in k)
        for k in json.loads(Path(inputs.identity_keys).read_text())["keys"]
        if tuple(int(v) for v in k[:2]) == width
    }
    if not domain_tags:
        raise ValueError(
            f"the identity-key manifest holds no key of width {list(width)}"
        )
    generated_from["identity_keys_sha256"] = hashlib.sha256(
        Path(inputs.identity_keys).read_bytes()
    ).hexdigest()
    domain = widths.domain_of(C, D)
    b_floor = 1
    if row is not None:  # a production width: the sheet, the coverage, the boundaries
        inputs.need("requirement_cells")
        sheet = requirement_cells(inputs.requirement_cells, width)
        generated_from["requirement_cells_sha256"] = hashlib.sha256(
            Path(inputs.requirement_cells).read_bytes()
        ).hexdigest()
        b_floor = max([1] + [B for B, _N, _bias, _kind in sheet])
        n_max = row.gate_grid_n_max
        for B, N, bias, kind in sheet:
            obligations = ((Obligation.VERIFY_HASH, ""),)
            if kind == "perf":
                obligations += tuple((o, "") for o in TIMING_OBLIGATIONS)
            for direction in DIRECTIONS:
                add(
                    width_entry(
                        B,
                        N,
                        direction,
                        bias,
                        REQUIREMENT_CELL_SOURCE.format(kind=kind),
                        obligations,
                        domain,
                    )
                )
        generated_from["coverage"] = (
            f"one sequence length per residue class N mod 64 over [{MIN_N}, {n_max}], both directions, both bias states"
        )
        for N in coverage_ns(MIN_N, n_max):
            for direction in DIRECTIONS:
                for bias in SHEET_BIAS.values():
                    add(
                        width_entry(
                            1,
                            N,
                            direction,
                            bias,
                            COVERAGE_CELL_SOURCE,
                            ((Obligation.VERIFY_HASH, ""),),
                            domain,
                        )
                    )
        boundary = [
            (B, N, ROUTE_BOUNDARY_CELL_SOURCE) for B, N in row.route_boundary_cells
        ]
        boundary += tile_boundary_cells(n_max)
        seen_keys = set()
        witnesses = [
            w
            for comp in row.compositions
            for w in predicate_boundary_witnesses(row, comp, n_max)
        ]  # the predicates of every key class of the width
        boundary += [
            (B, n, source)
            for B, n_false, n_true, _s, source in witnesses
            for n in (n_false, n_true)
        ]
        for (
            B,
            n_false,
            n_true,
            stage,
            source,
        ) in witnesses:  # the two witnesses select different candidates
            selected = [
                admit(
                    ForwardKey.from_problem(C, D, True, True, True, True, n), B, n
                ).selected[stage]
                for n in (n_false, n_true)
            ]
            if selected[0] == selected[1]:
                raise ValueError(
                    f"{source}: the witnesses N = {n_false} / {n_true} at B = {B} select the same {stage} candidate {selected[0]}"
                )
        for B, N, source in boundary:
            if (B, N, source) in seen_keys:
                continue
            seen_keys.add((B, N, source))
            for direction in DIRECTIONS:
                for bias in BIAS_STATES.values():
                    add(
                        width_entry(
                            B,
                            N,
                            direction,
                            bias,
                            source,
                            ((Obligation.VERIFY_HASH, ""),),
                            domain,
                        )
                    )
    else:  # a generic width: the gate matrix's cells
        for N in GENERIC_NS:
            for direction in DIRECTIONS:
                for bias in BIAS_STATES.values():
                    add(
                        width_entry(
                            1,
                            N,
                            direction,
                            bias,
                            GENERIC_CELL_SOURCE,
                            ((Obligation.VERIFY_HASH, ""),),
                            domain,
                        )
                    )

    # -- derived cells, one per requirement the listed cells leave without one
    def listed(ob, **where):
        return [
            (o, e)
            for e in entries.values()
            for o in e["obligations"]
            if o["obligation"] == ob.value
            and all(o.get(k, "") == v for k, v in where.items())
        ]

    keys = sorted(
        {e["key"] for e in entries.values()} | domain_tags
    )  # the listed cells never narrow the domain
    grid = {}
    for tag in keys:
        key = ForwardKey.from_legacy_tuple(_legacy(tag))
        for sel, (small, large) in reachable_classes(key, sm_count, b_floor).items():
            grid[(tag, sel)] = (key, small, large)
    classes = sorted(grid)
    derived = {"verify": 0, "signature": 0, "stress": 0}

    def representative(tag, sel):
        """The class's representative cell: its first listed or derived VERIFY_HASH cell in manifest order."""
        for e in cells_sorted(entries):
            if (
                e["key"] == tag
                and tuple(e["selected"][st] for st in STAGES) == sel
                and any(
                    o["obligation"] == Obligation.VERIFY_HASH.value
                    for o in e["obligations"]
                )
            ):
                return e
        return None

    def cell_entry(tag, sel, B, N, source, obligations):
        key = grid[(tag, sel)][0]
        hb, hvi, hvo = key.bias_state
        e = _entry(
            B,
            N,
            key.C,
            key.D,
            "outgoing" if key.outgoing else "incoming",
            (hb, hvi, hvo),
            "all",
            source,
            obligations,
            DERIVED_DOMAIN,
            admit,
        )
        if tuple(e["selected"][st] for st in STAGES) != sel:
            raise ValueError(
                f"derived cell {tag} B{B} N{N} selects {e['selected']}, not the class {sel}"
            )
        return e

    for (
        tag,
        sel,
    ) in classes:  # a class without a VERIFY_HASH cell: its smallest legal workload
        if representative(tag, sel) is None:
            (B, N) = grid[(tag, sel)][1]
            add(
                cell_entry(
                    tag,
                    sel,
                    B,
                    N,
                    DERIVED_VERIFY_SOURCE,
                    ((Obligation.VERIFY_HASH, ""),),
                )
            )
            derived["verify"] += 1
    sig_owner = {}  # (stage, signature) -> the first class compiling it
    for tag, sel in classes:
        sigs = instance_signatures(grid[(tag, sel)][0], dict(zip(STAGES, sel)))
        for st in STAGES:
            sig_owner.setdefault((st, sigs[st]), (tag, sel))
    for (st, sig), (tag, sel) in sorted(sig_owner.items()):
        for ob in (
            Obligation.RACECHECK,
            Obligation.SYNCCHECK,
            Obligation.MEMCHECK_BITWISE,
        ):
            if not listed(ob, stage=st, signature=sig):
                rep_cell = representative(tag, sel)
                add(
                    cell_entry(
                        tag,
                        sel,
                        rep_cell["B"],
                        rep_cell["N"],
                        DERIVED_SIGNATURE_SOURCE,
                        ((ob, st),),
                    )
                )
                derived["signature"] += 1

    def stress_listed(tag, sel):
        return any(
            e["key"] == tag
            and tuple(e["selected"][st] for st in STAGES) == sel
            and any(
                o["obligation"] == Obligation.STRESS.value for o in e["obligations"]
            )
            for e in entries.values()
        )

    bound = {
        (s.key_tag, s.cell): s
        for s in policy.stress_substitutes
        if tuple(int(v) for v in s.key_tag.split("_")[:2]) == width
    }  # the policy's stress obligations of this width taken at a substitute cell
    for (
        tag,
        sel,
    ) in classes:  # a class without a STRESS cell: its largest enumerated workload
        if not stress_listed(tag, sel):
            (B, N) = grid[(tag, sel)][2]
            key = grid[(tag, sel)][0]
            direction = "outgoing" if key.outgoing else "incoming"
            s = bound.pop((tag, Cell(B, N, direction, key.bias_state)), None)
            if s is None:
                add(
                    cell_entry(
                        tag,
                        sel,
                        B,
                        N,
                        DERIVED_STRESS_SOURCE,
                        ((Obligation.STRESS, ""),),
                    )
                )
            else:  # the stress receipt at the substitute (cell_entry refuses another class), the verify kept here
                add(
                    cell_entry(
                        tag,
                        sel,
                        B,
                        N,
                        BOUND_STRESS_SOURCE,
                        ((Obligation.VERIFY_HASH, ""),),
                    )
                )
                e = cell_entry(
                    tag,
                    sel,
                    s.substitute.B,
                    N,
                    SUBSTITUTE_STRESS_SOURCE,
                    ((Obligation.STRESS, ""),),
                )
                e["obligations"][0]["substitute_for"] = {"B": B}
                add(e)
            derived["stress"] += 1
    if bound:
        raise ValueError(
            f"the evidence policy binds stress obligations this document does not derive: {sorted(bound, key=repr)[:3]}"
        )
    cells = cells_sorted(entries)
    # one representative per (signature, sanitizer obligation): the signature's smallest production cell, else its
    # first cell in manifest order -- the one cell a passing sanitizer receipt must be on
    sanitizers = {ob.value for ob in STAGE_INSTANCE_OBLIGATIONS}
    chosen = {}
    for position, e in enumerate(cells):
        rank = (0, e["B"], e["N"]) if e["domain"] == "production" else (1, position, 0)
        for o in e["obligations"]:
            if o["obligation"] in sanitizers:
                k = (o["signature"], o["obligation"])
                if k not in chosen or rank < chosen[k][0]:
                    chosen[k] = (rank, o)
    for _rank, o in chosen.values():
        o["representative"] = True
    for e in cells:
        e["obligations"].sort(key=lambda o: (o["obligation"], o.get("stage", "")))
    generated_from["derived_cells"] = derived
    return {
        "schema": SCHEMA,
        "width": list(width),
        "generated_from": generated_from,  # the inputs by kind, never by path
        "sm_count": sm_count,
        "reference_source_sha256": None,  # no width carries a reference kernel's history (the key keeps the documents' bytes)
        "cells": cells,
    }
