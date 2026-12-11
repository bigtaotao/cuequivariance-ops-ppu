# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""Which admitted cells the per-cell release gate runs (test_trimul_kf_release_gate.py).

Pure Python, no torch and no package imports, so CI tooling can load it by path
(tools/kf_trimul/gate_changed_cells.py). Two gate modes:

* ``full`` (config_superplots): every admitted cell of the GPU's slots, plus the
  probes of every router region (``region_probes``). Nightly /
  scheduled pipelines (``KF_HERO_NIGHTLY``, ``NIGHTLY``, a schedule) and an explicit
  ``KF_GATE_ALL_CELLS=1``.
* ``mr`` (config_mrplots, MR and branch pipelines): a reduced, deterministic set,
  per mode (``mr_cells``):

  - every (C, D, bias, N) group's B = 1 cell (the group's smallest B if it has none);
  - per kernel (SLOT_CELLS key), two B > 1 sentinels: the smallest-N cell with B > 1
    and the largest-element cell with B > 1 (B * N^2 * (C + D): 64-bit indexing, big
    shapes, the row-chunked float64 reference). The largest-element cell overall is
    either one of these or a B = 1 group cell, so it is always covered;
  - every cell the commit adds or changes the owner of against its base
    (``changed_cells``, computed at image-build time from git; see
    tools/kf_trimul/gate_changed_cells.py).

  An ``mr`` gate escalates to ``full`` (``escalate``) when the change record says every
  cell counts as changed: shared KF code (routing, registry, shapes, the loader, a C++
  glue or build change, ...) changed against the base, no base resolved, the detector
  failed, or the record is missing / unreadable.

A case is a (cell, input kind, direction); the gate runs 6 input kinds x 2 directions
per cell in both modes.
"""

from __future__ import annotations

import ast
import re

MR, FULL, OFF = "mr", "full", "off"
CASES_PER_CELL = 12  # 6 input kinds (random + 5 targeted) x 2 directions


def gate_mode(environ) -> str:
    """The per-cell gate mode from the environment: an explicit ``KF_GATE_MODE=off``
    (a stage that runs without the gate, e.g. ci/run-gpu-tests.sh's cubin stage) is
    ``off`` even under ``KF_GATE_ALL_CELLS=1``; else ``KF_GATE_ALL_CELLS=1`` forces
    ``full``; else ``KF_GATE_MODE`` (mr / full); unset: ``off`` (a plain local pytest
    run; ci/run-gpu-tests.sh always sets it)."""
    mode = (environ.get("KF_GATE_MODE") or "").strip().lower()
    if mode and mode not in (MR, FULL, OFF):
        raise ValueError(f"KF_GATE_MODE={mode!r}: expected mr, full or off")
    if mode == OFF:
        return OFF
    if environ.get("KF_GATE_ALL_CELLS") == "1":
        return FULL
    return mode or OFF


def empty_gate_error(expected, mode, environ, kf_product) -> str | None:
    """Why a per-cell gate with no cases fails, or None when it may be empty.

    With the gate on (``mr`` / ``full``) an empty gate (``expected == 0``) proves
    nothing, so it fails: always on a KF product (``kf_product``: a validated
    product, ``shapes.SUPPORTED_PRODUCTS``, with a registered kernel), and elsewhere
    unless the lane opts out with ``KF_GATE_ALLOW_EMPTY=1`` (its GPUs have no KF
    cells: L40, A100, H100 PCIe, ...). A non-empty gate or the gate off: None.
    """
    if expected or mode not in (MR, FULL):
        return None
    if kf_product:
        return (
            f"KF per-cell gate ({mode}) has no cases on a KF product: its cell lists "
            "are empty here (allow list, product or build flag)"
        )
    if environ.get("KF_GATE_ALLOW_EMPTY") == "1":
        return None
    return (
        f"KF per-cell gate ({mode}) has no cases on this GPU; a lane whose GPUs have "
        "no KF cells sets KF_GATE_ALLOW_EMPTY=1"
    )


def escalate(mode, record_path) -> tuple[str, str]:
    """``(mode, reason)``: the gate mode after the change record
    (``KF_GATE_CHANGED_CELLS``, tools/kf_trimul/gate_changed_cells.py) and why.

    An ``mr`` gate becomes ``full`` when the record says every cell counts as changed
    (``"all": true``: shared KF code changed, no base, a detector error) or is missing
    or unreadable (fail safe). ``record_path`` unset (a plain local run) keeps ``mr``
    with the cells' sampled set. Other modes are returned as they are."""
    import json

    if mode != MR:
        return mode, f"KF_GATE_MODE={mode}"
    if not record_path:
        return MR, "sampled (KF_GATE_CHANGED_CELLS unset: no change record)"
    try:
        with open(record_path) as f:
            record = json.load(f)
        everything = bool(record.get("all"))
    except (OSError, ValueError, AttributeError) as error:
        return FULL, f"no readable change record at {record_path} ({error})"
    if everything:
        return FULL, str(record.get("reason") or record.get("how") or "all changed")
    return MR, (
        f"sampled: no shared KF code changed "
        f"({len(record.get('cells', []))} changed cells)"
    )


def _elements(cell):
    c, d, _, b, n = cell
    return b * n * n * (c + d)


def mr_cells(points, owner_of) -> list[tuple]:
    """The ``mr`` subset of one GPU's per-mode cell list.

    ``points``: the full per-cell list for one mode, (C, D, bias, B, N) tuples;
    ``owner_of(cell)``: the SLOT_CELLS key of the kernel that owns the cell.
    """
    points = sorted(set(points))
    chosen = set()
    groups: dict[tuple, list] = {}
    for cell in points:
        c, d, bias, b, n = cell
        groups.setdefault((c, d, bias, n), []).append(cell)
    for group in groups.values():
        chosen.add(min(group, key=lambda cell: (cell[3], cell)))  # B = 1 when present
    kernels: dict[tuple, list] = {}
    for cell in points:
        if cell[3] > 1:
            kernels.setdefault(owner_of(cell), []).append(cell)
    for cells in kernels.values():
        chosen.add(min(cells, key=lambda cell: (cell[4], cell[3], cell)))
        chosen.add(max(cells, key=lambda cell: (_elements(cell), cell)))
    return sorted(chosen)


def select(points, owner_of, mode, changed=()) -> list[tuple]:
    """The cells the gate runs in ``mode`` (``changed``: (C, D, bias, B, N) cells of
    this GPU and mode that the commit adds or re-owns), in the order of ``points``."""
    points = list(dict.fromkeys(points))
    if mode == FULL:
        return points
    if mode != MR:
        return []
    chosen = set(mr_cells(points, owner_of)) | set(changed)
    return [cell for cell in points if cell in chosen]


# ------------------------------------------------------------------ change detection


def slot_owners(slot_cells) -> dict[tuple, tuple]:
    """(capability, mode, C, D, bias, B, N) -> (SLOT_CELLS key, kernel_id)."""
    owners = {}
    for key, entry in slot_cells.items():
        for (c, d, bias), cell_points in entry.cells.items():
            for b, n in cell_points:
                owners[(tuple(key[0]), key[1], c, d, bool(bias), b, n)] = (
                    tuple(key),
                    entry.kernel_id,
                )
    return owners


_KERNEL = re.compile(r"KERNELS\[(\(.*?\))\]\s*=\s*Kernel\((.*?)\n\)", re.S)


def parse_kernels(registry_source: str) -> dict[tuple, dict[str, str]]:
    """``registry.KERNELS`` filled-slot statements from registry.py's source (no import:
    registry imports torch): SLOT_CELLS-style key -> its string fields."""
    kernels = {}
    for key, body in _KERNEL.findall(registry_source or ""):
        literal = re.sub(r"\b(INFERENCE|TRAINING)\b", lambda m: repr(m[1].lower()), key)
        slot = ast.literal_eval(literal)
        kernels[tuple(slot)] = dict(re.findall(r'(\w+)="([^"]*)"', body))
    return kernels


def changed_cells(
    base_slot_cells,
    head_slot_cells,
    base_kernels=None,
    head_kernels=None,
    changed_packages=(),
) -> list[tuple]:
    """Head cells (capability, mode, C, D, bias, B, N) that are new, or whose owner
    (SLOT_CELLS key and kernel_id) differs from the base, or whose owner's registry
    entry (``KERNELS``: package, entry, backend, ids) changed, or whose owner's
    package sources changed (``changed_packages``: kf_trimul sub-package names)."""
    base = slot_owners(base_slot_cells or {})
    head = slot_owners(head_slot_cells)
    base_kernels = base_kernels or {}
    head_kernels = head_kernels or {}
    changed_slots = {
        key
        for key in set(base_kernels) | set(head_kernels)
        if base_kernels.get(key) != head_kernels.get(key)
    }
    changed_slots |= {
        key
        for key, fields in head_kernels.items()
        if fields.get("package") in set(changed_packages)
    }
    return sorted(
        cell
        for cell, owner in head.items()
        if base.get(cell) != owner or owner[0] in changed_slots
    )


def load_changed(path):
    """The baked change record (tools/kf_trimul/gate_changed_cells.py): ``(all, cells)``
    with cells as (capability, mode, C, D, bias, B, N). A missing or unreadable record
    counts as everything changed (the ``mr`` gate never runs less than intended)."""
    import json

    try:
        with open(path) as f:
            record = json.load(f)
    except (OSError, ValueError):
        return True, set()
    cells = {
        (tuple(cap), mode, c, d, bool(bias), b, n)
        for cap, mode, c, d, bias, b, n in record.get("cells", [])
    }
    return bool(record.get("all")), cells


# ------------------------------------------------------------------ per GPU


def two_op_keys(kernels) -> set:
    """The SLOT_CELLS keys of two-op training kernels in ``parse_kernels`` output."""
    return {key for key, fields in kernels.items() if fields.get("abi") == "two_op"}


def full_cells(shapes, capability, mode, product=None, two_op_keys=()) -> list[tuple]:
    """Every per-cell gate cell of one GPU and mode (``shapes``: kf_trimul.shapes):
    the slot's admitted cells on ``product``, the listed cells a generalist serves
    (``shapes.superseded_cells``), one cell per generalist image key
    (``shapes.KEY_PROBES``) and the region probes (``region_probes``). A fused-route
    training cell must also be admitted for inference (the fused training route's
    forward is the inference kernel); a cell owned by a two-op training kernel
    (``two_op_keys``: its SLOT_CELLS keys) needs only the training list (the kernel
    owns the whole op)."""
    two_op_keys = set(two_op_keys)

    def routed(b, n, c, d, bias):
        if not shapes.admits_shape(capability, mode, b, n, c, d, bias):
            return False
        if mode == shapes.INFERENCE:
            return True
        if shapes.cell_slot(capability, mode, b, n, c, d, bias) in two_op_keys:
            return True
        return shapes.admits_shape(capability, shapes.INFERENCE, b, n, c, d, bias)

    listed = [
        (c, d, bias, b, n)
        for (c, d, bias), points in sorted(
            shapes.allowed_classes(capability, mode, product).items()
        )
        for b, n in points
        if routed(b, n, c, d, bias)
    ]
    seen = set(listed)

    def extra(cells):
        found = []
        for cell in cells:
            if (
                cell not in seen
                and routed(cell[3], cell[4], *cell[:3])
                and (
                    product is None
                    or shapes.product_allows(
                        capability, mode, *cell[3:], *cell[:3], product
                    )
                )
            ):
                seen.add(cell)
                found.append(cell)
        return found

    # the listed cells a generalist serves (shapes.SUPERSEDED): gated as cells, with
    # their real owner (!945 review, item 3)
    superseded = getattr(shapes, "superseded_cells", None)
    moved = extra(
        (c, d, bias, b, n)
        for (c, d, bias), points in sorted(
            (superseded(capability, mode) if superseded else {}).items()
        )
        for b, n in points
    )
    # one cell per prebuilt image key of each generalist (shapes.KEY_PROBES)
    keys = extra(getattr(shapes, "KEY_PROBES", {}).get((tuple(capability), mode), ()))
    probes = extra(region_probes(shapes, capability, mode))
    return listed + moved + keys + probes


def key_probe_cells(
    shapes, capability, mode, image_keys, max_batch=32, max_length=4096
):
    """``(cells, reachable)`` for ``shapes.KEY_PROBES``: one (C, D, has_bias, B, N) cell
    per (prebuilt image key, has_bias) of each region kernel in ``image_keys`` (SLOT_CELLS
    key -> its host's ``image_keys(B, N, C, D, has_bias, outgoing)``), chosen with the
    smallest B * N^2, so that the cells, in both directions, launch every key that an
    admitted point the kernel owns (B <= max_batch, N <= max_length) can launch, with
    each bias setting that point can have. The unit is the pair because some hosts
    (256/256, 384/384, 512/512) take has_bias at run time, so one image runs both bias
    paths (!945 re-review). ``reachable``: SLOT_CELLS key -> that set of (key, has_bias).
    Pure Python (the hosts are passed in): tools/kf_trimul/key_probes.py writes the
    table and test_trimul_kf_generalists_h100.py checks it."""
    capability = tuple(capability)
    cells, reachable = [], {}
    for slot, keys_of in sorted(image_keys.items()):
        classes = [
            cls
            for cls, rows in shapes.slot_regions(capability, mode).items()
            if any(row[5] == slot for row in rows)
        ]
        best = {}
        for c, d, bias in sorted(classes):
            for b in range(1, max_batch + 1):
                for n in range(1, max_length + 1):
                    if not shapes.admits_shape(capability, mode, b, n, c, d, bias):
                        continue
                    if shapes.cell_slot(capability, mode, b, n, c, d, bias) != slot:
                        continue
                    cost = (b * n * n, b, n, c, d, bias)
                    for outgoing in (True, False):
                        for key in keys_of(b, n, c, d, bias, outgoing):
                            unit = (key, bias)
                            if unit not in best or cost < best[unit][0]:
                                best[unit] = (cost, (c, d, bias, b, n))
        reachable[slot] = set(best)
        covered = set()
        for unit in sorted(best, key=lambda k: best[k][0]):
            if unit in covered:
                continue
            cell = best[unit][1]
            cells.append(cell)
            for outgoing in (True, False):
                covered |= {
                    (key, cell[2])
                    for key in keys_of(cell[3], cell[4], *cell[:3], outgoing)
                }
    return sorted(set(cells)), reachable


def region_probes(shapes, capability, mode) -> list[tuple]:
    """The gate's sample of every router region (``shapes.SLOT_REGIONS``), as
    (C, D, bias, B, N) cells: the region's corners, the first N past its lower edge, an
    N not divisible by 8 (where the region has one) and its middle. A region is
    admitted on these probes plus its evidence; the listed cells inside it are gated
    as cells."""
    found = []
    for (c, d, bias), rows in sorted(shapes.slot_regions(capability, mode).items()):
        for b0, b1, n0, n1, step, slot in rows:
            first = -(-n0 // step) * step
            last = n1 // step * step
            if first > last:
                continue
            middle = (first + last) // 2 // step * step
            lengths = {first, last, middle, min(first + step, last)}
            if step == 1:
                lengths.add(next((n for n in range(first, last + 1) if n % 8), first))
            batches = {b0, b1}
            points = [(b, n) for b in sorted(batches) for n in sorted(lengths)]
            points.append(((b0 + b1) // 2, middle))
            for b, n in points:
                # a row may pass its kernel's size limit (one row per class); such a
                # point takes cuEq 0.12, so the probe moves to the row's last N inside it
                while n >= first and shapes.slot_over_int32(slot, b, n, c, d):
                    n -= step
                if n >= first:
                    found.append((c, d, bias, b, n))
    return list(dict.fromkeys(found))


def gate_cells(
    shapes, capability, mode, gate, product=None, changed=(False, ()), two_op_keys=()
):
    """The cells the per-cell gate runs on one GPU and mode in gate mode ``gate``;
    ``changed``: ``load_changed``'s (all, cells); ``two_op_keys``: see full_cells."""
    capability = tuple(capability)
    points = full_cells(shapes, capability, mode, product, two_op_keys)
    everything, cells = changed
    if everything:
        here = set(points)
    else:
        here = {cell[2:] for cell in cells if cell[0] == capability and cell[1] == mode}

    def owner_of(cell):
        c, d, bias, b, n = cell
        return shapes.cell_slot(capability, mode, b, n, c, d, bias)

    return select(points, owner_of, gate, here)


def changed_base(path) -> str:
    """One-line description of the baked change record's base, for the gate's log."""
    import json

    try:
        with open(path) as f:
            record = json.load(f)
    except (OSError, ValueError):
        return f"no change record at {path} (every cell counts as changed)"
    base = record.get("base")
    if not base:
        return f"no base ({record.get('how', '?')}): every cell counts as changed"
    described = f"base={base[:10]} ({record.get('how', '?')})"
    if record.get("all"):
        return (
            f"{described}: every cell counts as changed ({record.get('reason', '?')})"
        )
    return f"{described} changed_cells={len(record.get('cells', []))}"


# ------------------------------------------------------------------ shards (experiment)
#
# KF_GATE_SHARD=i/n (the deploy:h100-sxm-8gpu-sharded-viking-cr experiment lane; unset everywhere
# else = 1/1 = every case): the gate process runs shard i of n of the per-cell cells.
# A cell (all its input kinds and directions) belongs to exactly one shard, so the shards
# are disjoint and together are every cell; ci/kf_gate_shard_coverage.py checks that
# from the shards' manifests.
#
# Shards are balanced by a cost estimate (greedy longest-first). Seconds per cell (its
# 12 cases) on H100 SXM: a fixed part plus a part per pair element B * N^2 * (C + D),
# least-squares fit of the PERCELL log timestamps of deploy:h100-sxm job 469918125
# (2026-10-05, 186 cells, ~33 min in total). It only balances the shards: which cells
# run never depends on it.
SHARD_COST = {"inference": (9.0, 7.2e-10), "training": (8.4, 1.4e-8)}


def parse_shard(spec) -> tuple[int, int]:
    """``KF_GATE_SHARD`` "i/n" (1 <= i <= n) -> (i, n); unset or empty -> (1, 1)."""
    spec = (spec or "").strip()
    if not spec:
        return 1, 1
    match = re.fullmatch(r"([1-9][0-9]*)/([1-9][0-9]*)", spec)
    if not match or not 1 <= int(match[1]) <= int(match[2]):
        raise ValueError(f"KF_GATE_SHARD={spec!r}: expected i/n with 1 <= i <= n")
    return int(match[1]), int(match[2])


def shard_cost(mode, cell) -> float:
    """Estimated seconds of one per-cell gate cell (SHARD_COST)."""
    fixed, per_element = SHARD_COST.get(mode, SHARD_COST["training"])
    return fixed + per_element * _elements(cell)


def shard_assignment(cells_by_mode, count) -> dict[tuple, int]:
    """``{(mode, cell): shard}`` (shards 1..count) for ``cells_by_mode`` ({mode: [(C, D,
    bias, B, N), ...]}): greedy longest-processing-time on ``shard_cost``, deterministic
    (ties by mode and cell), independent of the input order."""
    if count < 1:
        raise ValueError(f"shard count {count} < 1")
    items = sorted(
        {
            (mode, tuple(cell))
            for mode, cells in cells_by_mode.items()
            for cell in cells
        },
        key=lambda item: (-shard_cost(*item), item),
    )
    load = [0.0] * count
    shards = {}
    for item in items:
        shard = min(range(count), key=lambda k: (load[k], k))
        shards[item] = shard + 1
        load[shard] += shard_cost(*item)
    return shards
