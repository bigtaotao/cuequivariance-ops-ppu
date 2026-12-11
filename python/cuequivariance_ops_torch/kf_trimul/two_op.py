# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""The two-op KF TriMul training route: one KF training export owns the whole op.

cuEq 0.12's training methodology: the forward SAVES its activations and the backward
never recomputes them; both work under activation checkpointing
(``torch.utils.checkpoint``, non-reentrant), where the saved activations are dropped
after the forward and rebuilt by re-running it. A two-op export (``Kernel.abi ==
"two_op"``, KF template ``training/``) is two operations, as an autograd Function
sees them::

    forward(x, mask, <8 parameters>, <4 biases>, outgoing, has_bias, eps, output=None)
        -> (output, saved)          # saved: a tuple of CUDA tensors of the kernel's choice
    backward(grad_output, saved, outgoing, has_bias, eps, grads=None)
        -> the 13 gradients         # x, 8 parameters, 4 biases (zeros without biases)

On a cell the training sub-slot owns (``shapes.SLOT_CELLS``), a grad-enabled call
runs ``cuequivariance::kf_trimul_train_fwd`` (the export's forward; it never sees
``grad_output``) and autograd later runs ``cuequivariance::kf_trimul_train_bwd`` (the
export's backward on the real ``grad_output`` and the saved tensors). The inference
kernels are not involved: a two-op cell needs only the training list.

Saved layout (compile and CUDA-graph safety). ``saved`` must reach the backward
through autograd, with shapes known at trace time. Per admitted cell and direction,
``tools/kf_trimul/record_twoop_layout.py`` records offline (on the GPU) how the
export's forward builds ``saved``: every entry is a view of an input, of the output,
or of a buffer the forward allocated; the allocations that survive into ``saved``
are numbered in call order. The table is generated into ``<package>/saved_layout.py``
(``LAYOUTS``). At run time those allocations are carved, in order, from ONE flat
uint8 buffer of the recorded size (the arena), so the forward op returns
``(output, arena)`` with static shapes, autograd saves the arena (and only the
inputs ``saved`` references) with ``save_for_backward`` (so checkpointing drops and
rebuilds it), and the backward op rebuilds ``saved`` as views. The forward checks
every call that the export produced exactly the recorded layout (allocation count,
shapes, dtypes, and each saved entry's address), and raises otherwise.

Each carved buffer is its own storage starting at its first byte (``_window``: a
storage view of the arena's bytes that keeps the arena alive), exactly like the
fresh allocation the export made when it was recorded: exports may index a saved
buffer by ABSOLUTE storage offset (``as_strided(..., storage_offset)``), which a
plain slice of the arena would shift.

Allocation interception: the export module's global ``torch`` is replaced by
``_TorchProxy`` (every attribute forwards to torch); its allocating factories
(``empty``, ``zeros``, ...) consult a thread-local hook that is set only while this
module runs the export's forward. The export's code is otherwise unchanged.

The arena is consumed: the export's backward reuses saved buffers as scratch. A
second backward through the same forward (``retain_graph=True``, as cuEq 0.12
supports) therefore never reads it again: the backward op sees that the arena's
backward already ran (checked in the op, eager and compiled), re-runs the export's
forward on the saved inputs into a fresh arena (the same deterministic forward, so
the same saved tensors) and runs the backward on that. Autograd saves every input
(``x``, the mask, the parameters and biases; ``x`` and the mask are referenced by
every recorded layout, the rest are leaves alive anyway) so this recompute is always
possible; it costs one forward, only on the repeated backward. The address check is a
Python hint (a forward replayed from a CUDA graph runs no Python and does not clear
it), so the arena also carries a device-side consumed flag (``FLAG_BYTES``): outside
graph capture a hit is confirmed on the flag before recomputing, and a backward
captured in a CUDA graph never recomputes; it adds NaN to every gradient when it
replays on a consumed arena, so a replayed second backward through one forward fails
loudly instead of returning wrong gradients.
Double backward (``create_graph=True`` through the backward) raises a clear error:
the backward is not differentiable.

The forward output is saved for the backward when the export's saved tensors
reference it (``Layout.uses_output``), so an in-place edit of the output between the
forward and the backward raises autograd's "modified by an inplace operation" error
on those kernels (cuEq 0.12 does not save its output); edit a copy instead.
"""

from __future__ import annotations

import importlib
import threading
from dataclasses import dataclass

import torch

from . import aot_host, registry, shapes

ABI = "two_op"
ALIGN = 256  # arena slot alignment, bytes (cuBLAS / TMA friendly; >= any element size)
PARAMETER_NAMES = (
    "norm_in_weight",
    "norm_in_bias",
    "p_in_weight",
    "g_in_weight",
    "norm_out_weight",
    "norm_out_bias",
    "p_out_weight",
    "g_out_weight",
)
BIAS_NAMES = ("p_in_bias", "g_in_bias", "p_out_bias", "g_out_bias")
INPUT_NAMES = ("x", "mask") + PARAMETER_NAMES + BIAS_NAMES
ZERO = "zero"  # saved entries on the bias-free placeholder biases (kept in the arena)
FORWARD_OP = "cuequivariance::kf_trimul_train_fwd"
BACKWARD_OP = "cuequivariance::kf_trimul_train_bwd"


class _Bytes:
    """``__cuda_array_interface__`` of a byte range of the arena; holds the arena."""

    def __init__(self, arena: torch.Tensor, offset: int, nbytes: int):
        self.arena = arena
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (arena.data_ptr() + offset, False),
            "strides": None,
            "version": 2,
        }


def _window(arena: torch.Tensor, offset: int, nbytes: int, dtype) -> torch.Tensor:
    """Bytes [offset, offset + nbytes) of the arena as a 1-D ``dtype`` tensor whose
    storage starts at its first element (storage offset 0); it keeps the arena alive."""
    data = torch.as_tensor(_Bytes(arena, offset, nbytes), device=arena.device)
    return data.view(dtype)


def _round_up(n: int) -> int:
    return (n + ALIGN - 1) // ALIGN * ALIGN


@dataclass(frozen=True)
class Layout:
    """How one export's forward builds ``saved`` on one (C, D, bias, B, N, outgoing).

    ``slots``: (allocation index, arena byte offset, shape, dtype name, fill) per
    forward allocation that survives into ``saved`` (fill: None, 0 or 1, from
    empty/zeros/ones). ``saved``: per entry (kind, reference, element offset, shape,
    stride[, view dtype]) with kind ``"in"`` (reference: an INPUT_NAMES name),
    ``"zero"`` (a placeholder bias of a bias-free call: the arena's first
    ``zero_bytes``), ``"out"`` (the output) or ``"alloc"`` (reference: an allocation
    index); the element offset is from that base's first element. An ``"alloc"`` entry
    the export saved as a dtype view of its buffer (e.g. a float32 workspace saved as
    BF16) carries that dtype name as a sixth field, and its offset, shape and stride
    are in elements of that dtype.
    """

    nbytes: int
    zero_bytes: int
    allocations: int
    slots: tuple
    saved: tuple

    @property
    def inputs(self) -> tuple[str, ...]:
        """The input names ``saved`` references, in first-use order (what autograd saves)."""
        names = []
        for kind, ref, *_ in self.saved:
            if kind == "in" and ref not in names:
                names.append(ref)
        return tuple(names)

    @property
    def uses_output(self) -> bool:
        return any(entry[0] == "out" for entry in self.saved)

    def to_literal(self) -> tuple:
        return (self.nbytes, self.zero_bytes, self.allocations, self.slots, self.saved)


def layouts(kernel: registry.Kernel) -> dict:
    """The kernel's generated layout table: {(C, D, bias, B, N, outgoing): Layout}."""
    return _layouts(kernel.package)


def _layouts(package: str) -> dict:
    found = _LAYOUTS.get(package)
    if found is None:
        module = importlib.import_module(
            f"{registry.__package__}.{package}.saved_layout"
        )
        found = {key: Layout(*value) for key, value in module.LAYOUTS.items()}
        _LAYOUTS[package] = found
    return found


_LAYOUTS: dict = {}


def layout_for(kernel, c, d, has_bias, b, n, outgoing) -> Layout | None:
    return layouts(kernel).get((c, d, bool(has_bias), b, n, bool(outgoing)))


@torch.compiler.assume_constant_result
def _has_layouts(package: str, c: int, d: int, has_bias: bool, b: int, n: int) -> bool:
    """Both directions of the cell have a recorded layout.

    Evaluated at Dynamo trace time (constant arguments only), so the ``saved_layout``
    import behind it never runs inside a traced graph: a process whose first two-op
    call is a ``torch.compile(fullgraph=True)`` call (an untouched layout cache) would
    otherwise fail with ``Unsupported: Attempted to call function marked as skipped``
    on ``importlib.import_module``.
    """
    table = _layouts(package)
    return all(
        (c, d, bool(has_bias), b, n, outgoing) in table for outgoing in (True, False)
    )


# ------------------------------------------------------------------ allocation hook

_STATE = threading.local()
_FACTORIES = (
    "empty",
    "empty_like",
    "zeros",
    "zeros_like",
    "ones",
    "ones_like",
    "full",
    "full_like",
    "empty_strided",
)
_FILL = {"zeros": 0, "zeros_like": 0, "ones": 1, "ones_like": 1}


class _TorchProxy:
    """``torch`` for a two-op export module: allocating factories consult the hook."""

    def __init__(self, real):
        object.__setattr__(self, "_real", real)

    def __getattr__(self, name):
        attribute = getattr(self._real, name)
        if name not in _FACTORIES:
            return attribute

        def factory(*args, **kwargs):
            hook = getattr(_STATE, "hook", None)
            if hook is None:
                return attribute(*args, **kwargs)
            return hook(name, attribute, args, kwargs)

        return factory


def export(kernel: registry.Kernel):
    """The kernel's entry module (``registry.entry``), its allocations hooked."""
    module = registry.entry(kernel)
    if not isinstance(getattr(module, "torch", None), _TorchProxy):
        if getattr(module, "torch", None) is not torch:
            raise RuntimeError(
                f"two-op export {kernel.module} must `import torch` at module level"
            )
        module.torch = _TorchProxy(torch)
    if not (callable(getattr(module, "forward", None)) and callable(module.backward)):
        raise RuntimeError(
            f"two-op export {kernel.module} must define forward() and backward()"
        )
    return module


class _Recorder:
    def __init__(self):
        self.allocations = []

    def __call__(self, name, factory, args, kwargs):
        tensor = factory(*args, **kwargs)
        self.allocations.append((name, tensor))
        return tensor


def _numel(shape) -> int:
    count = 1
    for size in shape:
        count *= size
    return count


class _Carver:
    """Run-time hook: the recorded allocations come from the arena, in call order."""

    def __init__(self, layout: Layout, arena: torch.Tensor):
        self.slots = {slot[0]: slot[1:] for slot in layout.slots}
        self.arena = arena
        self.count = 0

    def __call__(self, name, factory, args, kwargs):
        index = self.count
        self.count += 1
        slot = self.slots.get(index)
        if slot is None:
            return factory(*args, **kwargs)
        offset, shape, dtype_name, fill = slot
        dtype = getattr(torch, dtype_name)
        # what the export asked for, on the meta device (no memory): must be the recording
        wanted = factory(*args, **dict(kwargs, device="meta"))
        if tuple(wanted.shape) != tuple(shape) or wanted.dtype != dtype:
            raise RuntimeError(
                f"KF two-op saved layout mismatch: forward allocation {index} is "
                f"{tuple(wanted.shape)} {wanted.dtype}, the layout recorded {shape} "
                f"{dtype_name}; regenerate saved_layout.py (record_twoop_layout.py)"
            )
        nbytes = _numel(shape) * wanted.element_size()
        tensor = _window(self.arena, offset, nbytes, dtype).view(shape)
        if _FILL.get(name) is not None:
            tensor.fill_(_FILL[name])
        return tensor


# ------------------------------------------------------------------ inputs


def _aligned(t):
    """Contiguous, 16-byte aligned (the DPS ABI) and at storage offset 0 (as when the
    layout was recorded: an export may index by absolute storage offset); a no-op for
    the usual fresh tensors."""
    t = t.contiguous()
    return t if t.data_ptr() % 16 == 0 and t.storage_offset() == 0 else t.clone()


def _zero_biases(buffer, c, d):
    """The four bias-free placeholders (never read by a bias-free export), as views
    of one zeroed BF16 buffer: [2D], [2D], [C], [C]."""
    return buffer[: 2 * d], buffer[: 2 * d], buffer[:c], buffer[:c]


def _zero_bytes(c, d) -> int:
    return _round_up(2 * max(2 * d, c))


def _named(x, mask, parameters, biases) -> dict:
    return dict(zip(INPUT_NAMES, (x, mask, *parameters, *biases)))


# ------------------------------------------------------------------ recording


def _classify(t, inputs, zero, output, allocations):
    """One saved tensor as (kind, reference, element offset, shape, stride)."""
    storage = t.untyped_storage().data_ptr()
    size = t.element_size()
    geometry = (tuple(t.shape), tuple(t.stride()))

    def offset(base):
        delta = t.data_ptr() - base.data_ptr()
        if t.dtype != base.dtype or delta % size:
            raise RuntimeError(
                f"saved entry {geometry} {t.dtype} reinterprets its base "
                f"({base.dtype}); not supported by the two-op route"
            )
        return delta // size

    def view_offset(base):
        """Element offset of a dtype view of a fresh allocation (rebuilt by viewing
        the arena window in ``t.dtype``)."""
        delta = t.data_ptr() - base.data_ptr()
        if delta % size or base.untyped_storage().nbytes() % size:
            raise RuntimeError(
                f"saved entry {geometry} {t.dtype} is a misaligned view of its "
                f"{base.dtype} buffer; not supported by the two-op route"
            )
        return delta // size

    for name, base in inputs.items():  # the input itself
        if (
            t.data_ptr() == base.data_ptr()
            and t.dtype == base.dtype
            and geometry == (tuple(base.shape), tuple(base.stride()))
        ):
            return ("in", name, 0, *geometry)
    for name, base in inputs.items():  # a view of an input
        if base.untyped_storage().data_ptr() == storage:
            return ("in", name, offset(base), *geometry)
    if zero is not None and zero.untyped_storage().data_ptr() == storage:
        return (ZERO, None, offset(zero), *geometry)
    if output.untyped_storage().data_ptr() == storage:
        return ("out", None, offset(output), *geometry)
    for index, (_, base) in enumerate(allocations):
        if base.untyped_storage().data_ptr() == storage:
            if t.dtype != base.dtype:
                dtype = str(t.dtype).replace("torch.", "")
                return ("alloc", index, view_offset(base), *geometry, dtype)
            return ("alloc", index, offset(base), *geometry)
    raise RuntimeError(
        f"saved entry {geometry} {t.dtype} is neither an input, the output, nor a "
        "buffer the export's forward allocated through its module's torch"
    )


def record(kernel, x, mask, parameters, biases, outgoing, eps=1e-5) -> Layout:
    """Run the export's forward once on real inputs and record its saved layout.

    ``biases``: the four bias tensors or four None (bias-free call). Used by
    ``tools/kf_trimul/record_twoop_layout.py`` (offline, on the GPU) and by the
    deploy-lane test that re-records every admitted cell against the shipped table.
    """
    module = export(kernel)
    c, d = x.shape[-1], parameters[6].shape[1]
    has_bias = biases[0] is not None
    zero = None
    if not has_bias:
        zero = torch.zeros(
            _zero_bytes(c, d) // 2, dtype=torch.bfloat16, device=x.device
        )
        biases = _zero_biases(zero, c, d)
    inputs = {
        k: v
        for k, v in _named(x, mask, parameters, biases).items()
        if not (zero is not None and k in BIAS_NAMES)
    }
    output = torch.empty_like(x)
    recorder = _Recorder()
    _STATE.hook = recorder
    try:
        # the export launches on the current device: make it x's (B19)
        with torch.cuda.device(x.device), torch.no_grad():
            returned, saved = module.forward(
                x,
                mask,
                *parameters,
                *biases,
                bool(outgoing),
                has_bias,
                float(eps),
                output=output,
            )
    finally:
        _STATE.hook = None
    if returned is not output:
        raise RuntimeError("two-op forward must write and return the given output")
    saved = (saved,) if torch.is_tensor(saved) else tuple(saved)
    entries = tuple(
        _classify(t, inputs, zero, output, recorder.allocations) for t in saved
    )
    used = sorted({e[1] for e in entries if e[0] == "alloc"})
    zero_bytes = 0 if has_bias else _zero_bytes(c, d)
    slots, offset = [], zero_bytes
    for index in used:
        name, tensor = recorder.allocations[index]
        if name in ("full", "full_like", "empty_strided") or not (
            tensor.is_contiguous() and tensor.storage_offset() == 0
        ):
            raise RuntimeError(
                f"saved allocation {index} ({name}) is not a fresh contiguous buffer"
            )
        slots.append(
            (
                index,
                offset,
                tuple(tensor.shape),
                str(tensor.dtype).replace("torch.", ""),
                _FILL.get(name),
            )
        )
        offset = _round_up(offset + tensor.untyped_storage().nbytes())
    return Layout(
        nbytes=max(offset, ALIGN),
        zero_bytes=zero_bytes,
        allocations=len(recorder.allocations),
        slots=tuple(slots),
        saved=entries,
    )


# ------------------------------------------------------------------ the op pair


def _owner(x, d, has_bias):
    # int(): under torch.compile the fake impl sees SymInts the router specialised
    # (unhashable for the cell lookup)
    b, n, _, c = (int(size) for size in x.shape)
    d = int(d)
    kernel = registry.kernel_for_cell(x.device, shapes.TRAINING, b, n, c, d, has_bias)
    if kernel is None or kernel.abi != ABI:
        raise RuntimeError(
            f"no two-op KF TriMul training kernel owns the cell (C, D, bias, B, N) = "
            f"{(c, d, has_bias, b, n)} on this GPU"
        )
    return kernel


def _layout(kernel, x, d, has_bias, outgoing) -> Layout:
    b, n, _, c = (int(size) for size in x.shape)
    d = int(d)
    layout = layout_for(kernel, c, d, has_bias, b, n, outgoing)
    if layout is None:
        raise RuntimeError(
            f"{kernel.variant}: no saved layout for (C, D, bias, B, N, outgoing) = "
            f"{(c, d, has_bias, b, n, outgoing)} (record_twoop_layout.py)"
        )
    return layout


def _zero_region(layout, arena):
    """The bias-free placeholders' zeroed BF16 buffer (the arena's first bytes)."""
    return _window(arena, 0, layout.zero_bytes, torch.bfloat16)


def _rebuild(layout, arena, output, named):
    zero = _zero_region(layout, arena) if layout.zero_bytes else None
    slots = {slot[0]: slot for slot in layout.slots}
    saved = []
    for entry in layout.saved:
        kind, ref, offset, shape, stride = entry[:5]
        if kind == "in":
            base = named[ref]
        elif kind == ZERO:
            base = zero
        elif kind == "out":
            base = output
        else:
            _, start, slot_shape, dtype_name, _ = slots[ref]
            dtype = getattr(torch, dtype_name)
            nbytes = _numel(slot_shape) * dtype.itemsize
            base = _window(arena, start, nbytes, dtype)
            if len(entry) > 5:  # saved as a dtype view of the allocation
                base = base.view(getattr(torch, entry[5]))
        saved.append(base.as_strided(shape, stride, base.storage_offset() + offset))
    return tuple(saved)


# Arenas whose backward already ran (by address): their buffers were the export's
# backward scratch, so a second backward through the same forward recomputes the
# forward into a fresh arena instead of reading them. A forward that allocates an
# arena at a recycled address clears it. This Python state is only a hint: a forward
# REPLAYED from a CUDA graph runs no Python and does not clear it, so a hit is
# confirmed on the device flag (below) before recomputing.
_CONSUMED: set[int] = set()
_RECOMPUTES = 0  # backward-time forward recomputes (diagnostics and tests)

# The arena's last FLAG_BYTES (after ``Layout.nbytes``) hold an int32 "consumed" flag
# on the device: every forward zeroes it (the whole FLAG_BYTES window, so the arena
# holds no uninitialised bytes), every backward sets it before the export's backward
# may write into the arena (stream-ordered, so a backward that raises part-way still
# leaves it set and a retry recomputes). It is the source of truth:
# - outside graph capture, a backward whose arena the Python hint marks consumed reads
#   the flag (one device sync, only on that path) and recomputes only if it is set;
# - a backward being CAPTURED in a CUDA graph never recomputes (whether a replay will
#   find the arena consumed is unknowable at capture time, and a captured recompute
#   would run on every replay); instead it adds NaN to the first element of every
#   gradient when the flag is already set at replay, so a replayed second backward
#   through one forward gives NaN gradients, never silently wrong ones.
FLAG_BYTES = ALIGN


def arena_bytes(layout: Layout) -> int:
    """The arena's size: the recorded layout plus the consumed flag."""
    return layout.nbytes + FLAG_BYTES


def _flag(layout, arena):
    """The consumed flag as a 1-element int32 view of the arena's bytes, through
    ``.data`` so that writing it does not bump the saved arena's autograd version
    counter (a retained second backward unpacks the arena again)."""
    return arena.data[layout.nbytes : layout.nbytes + 4].view(torch.int32)


def _flag_window(layout, arena):
    """The arena's whole FLAG_BYTES tail (the flag and its padding), through ``.data``."""
    return arena.data[layout.nbytes : layout.nbytes + FLAG_BYTES]


def _forward_into(
    kernel, layout, arena, x, mask, parameters, biases, has_bias, outgoing, eps
):
    """Run the owning export's forward with its saved buffers carved from ``arena``
    (``layout.nbytes`` bytes) and check the recorded layout; returns the output.

    ``biases``: the four projection biases, or empty without biases (the zeroed
    placeholders then live in the arena's first bytes). Called under no_grad on
    ``x``'s device, by ``train_fwd`` and by ``train_bwd``'s recompute.
    """
    module = export(kernel)
    c, d = x.shape[-1], parameters[6].shape[1]
    _CONSUMED.discard(arena.data_ptr())
    _flag_window(layout, arena).zero_()  # the flag and its padding, one fill
    if has_bias:
        biases = tuple(_aligned(t) for t in biases)
    else:
        biases = _zero_biases(_zero_region(layout, arena).zero_(), c, d)
    x, mask = _aligned(x), _aligned(mask)
    parameters = tuple(_aligned(t) for t in parameters)
    output = torch.empty_like(x)
    carver = _Carver(layout, arena)
    _STATE.hook = carver
    try:
        returned, saved = module.forward(
            x, mask, *parameters, *biases, outgoing, has_bias, eps, output=output
        )
    finally:
        _STATE.hook = None
    saved = (saved,) if torch.is_tensor(saved) else tuple(saved)
    expected = _rebuild(layout, arena, output, _named(x, mask, parameters, biases))
    if (
        returned is not output
        or carver.count != layout.allocations
        or len(saved) != len(expected)
        or any(
            a.data_ptr() != b.data_ptr()
            or a.shape != b.shape
            or a.stride() != b.stride()
            or a.dtype != b.dtype
            for a, b in zip(saved, expected)
        )
    ):
        raise RuntimeError(
            f"{kernel.variant}: the forward's saved tensors differ from the recorded "
            f"layout of (C, D, bias, B, N, outgoing) = "
            f"{(c, d, has_bias, x.shape[0], x.shape[1], outgoing)}; regenerate "
            "saved_layout.py (tools/kf_trimul/record_twoop_layout.py)"
        )
    return output


@torch.library.custom_op(FORWARD_OP, mutates_args=(), device_types="cuda")
def train_fwd(
    x: torch.Tensor,
    mask: torch.Tensor,
    parameters: list[torch.Tensor],
    biases: list[torch.Tensor],
    has_bias: bool,
    outgoing: bool,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The owning two-op export's forward on an admitted cell: (output, arena).

    ``biases``: the four projection biases, or empty without biases. The arena is
    the export's ``saved`` buffers (``Layout``); it is only meant for
    ``train_bwd``.
    """
    d = parameters[6].shape[1]
    kernel = _owner(x, d, has_bias)
    layout = _layout(kernel, x, d, has_bias, outgoing)
    with torch.cuda.device(x.device), torch.no_grad():
        arena = torch.empty((arena_bytes(layout),), dtype=torch.uint8, device=x.device)
        output = _forward_into(
            kernel, layout, arena, x, mask, parameters, biases, has_bias, outgoing, eps
        )
        return output, arena


@train_fwd.register_fake
def _train_fwd_fake(x, mask, parameters, biases, has_bias, outgoing, eps):
    d = parameters[6].shape[1]
    layout = _layout(_owner(x, d, has_bias), x, d, has_bias, outgoing)
    return torch.empty_like(x), x.new_empty((arena_bytes(layout),), dtype=torch.uint8)


def _gradient_shapes(c, d, has_bias):
    shapes_ = [(c,), (c,), (2 * d, c), (2 * d, c), (d,), (d,), (c, d), (c, c)]
    return shapes_ + ([(2 * d,), (2 * d,), (c,), (c,)] if has_bias else [])


# Declared mutates_args=() although the op writes into ``arena`` (the consumed flag and
# the export's backward reusing the saved buffers as scratch): declaring ``arena``
# mutable would bump its autograd version counter, and the retained second backward
# (``retain_graph=True``), which unpacks the saved arena again, would then fail
# autograd's saved-tensor version check. The deviation is deliberate (Bruno B3), so
# ``torch.library.opcheck``'s ``test_schema`` is expected to fail on this op.
@torch.library.custom_op(BACKWARD_OP, mutates_args=(), device_types="cuda")
def train_bwd(
    grad_output: torch.Tensor,
    arena: torch.Tensor,
    x: torch.Tensor,
    mask: torch.Tensor,
    parameters: list[torch.Tensor],
    biases: list[torch.Tensor],
    output: torch.Tensor | None,
    has_bias: bool,
    outgoing: bool,
    eps: float,
) -> list[torch.Tensor]:
    """The owning two-op export's backward: [grad_x, 8 parameter grads (, 4 bias grads)].

    ``x``, ``mask``, ``parameters``, ``biases``: the forward's inputs (``biases``
    empty without biases); ``output``: the forward output when ``saved`` references
    it. The export reuses the saved buffers as scratch, so the arena is consumed: a
    later call on the same arena (a second backward through one forward,
    ``retain_graph=True``) recomputes the forward into a fresh arena from the inputs
    and runs the backward on that, never on the consumed buffers (outside graph
    capture; the device flag confirms it). A backward captured in a CUDA graph never
    recomputes: on a replay over a consumed arena its gradients are NaN
    (``FLAG_BYTES``). So a CUDA-graph replay of a retained second backward through
    one forward gives NaN gradients, by design and loud (cuEq 0.12 returns correct
    gradients there); the first backward of every replay is exact. The eager
    retained second backward transiently needs about 1.9x the first backward's
    memory (the fresh arena and output while autograd still holds the consumed
    ones).
    """
    d = parameters[6].shape[1]
    kernel = _owner(grad_output, d, has_bias)
    layout = _layout(kernel, grad_output, d, has_bias, outgoing)
    module = export(kernel)
    global _RECOMPUTES
    with torch.cuda.device(grad_output.device), torch.no_grad():
        capturing = torch.cuda.is_current_stream_capturing()
        if (
            not capturing
            and arena.data_ptr() in _CONSUMED
            and bool(_flag(layout, arena).item())  # the hint can be stale: confirm
        ):
            _RECOMPUTES += 1
            arena = torch.empty_like(arena)
            recomputed = _forward_into(
                kernel,
                layout,
                arena,
                x,
                mask,
                parameters,
                biases,
                has_bias,
                outgoing,
                eps,
            )
            output = recomputed if layout.uses_output else None
        named = {
            name: _aligned(t)
            for name, t in _named(x, mask, parameters, biases).items()
            if name in layout.inputs
        }
        saved = _rebuild(layout, arena, output, named)
        flag = _flag(layout, arena)
        # captured in a CUDA graph: NaN on a replay whose arena a backward consumed
        poison = torch.where(flag[:1] != 0, float("nan"), 0.0) if capturing else None
        # consumed from the moment the export may write into it (even if it raises):
        # the Python hint and, stream-ordered before the export's first write, the
        # device flag a retried backward confirms before recomputing
        _CONSUMED.add(arena.data_ptr())
        flag.fill_(1)
        grads = module.backward(_aligned(grad_output), saved, outgoing, has_bias, eps)
        grads = list(grads)
        if len(grads) != 13:
            raise RuntimeError(
                f"{kernel.variant}: backward returned {len(grads)} grads"
            )
        grads = grads if has_bias else grads[:9]
        if poison is not None:
            # one element of each gradient (NaN spreads), one foreach launch per dtype
            # instead of one add per gradient: these kernels run on every replay. The
            # list form keeps the poison on the device (a tensor scalar would sync).
            firsts = {}
            for grad in grads:
                firsts.setdefault(grad.dtype, []).append(grad.as_strided((1,), (1,)))
            for dtype, views in firsts.items():
                other = poison.to(dtype)
                torch._foreach_add_(views, [other] * len(views))
        return grads


@train_bwd.register_fake
def _train_bwd_fake(
    grad_output, arena, x, mask, parameters, biases, output, has_bias, outgoing, eps
):
    c, d = grad_output.shape[-1], parameters[6].shape[1]
    return [torch.empty_like(grad_output)] + [
        grad_output.new_empty(s) for s in _gradient_shapes(c, d, has_bias)
    ]


def _setup_context(ctx, inputs, output):
    x, mask, parameters, biases, has_bias, outgoing, eps = inputs
    out, arena = output
    d = parameters[6].shape[1]
    layout = _layout(_owner(x, d, has_bias), x, d, has_bias, outgoing)
    ctx.mark_non_differentiable(arena)
    # the arena gets no gradient: never materialize a zeros tensor of its size
    ctx.set_materialize_grads(False)
    # every input (a repeated backward recomputes the forward from them; x and the
    # mask are in every recorded layout, the parameters and biases are leaves)
    ctx.save_for_backward(
        x, mask, *parameters, *biases, out if layout.uses_output else None, arena
    )
    ctx.meta = (has_bias, outgoing, eps, len(parameters), len(biases))


def _backward(ctx, grad_output, _grad_arena):
    x, mask, *rest = ctx.saved_tensors
    has_bias, outgoing, eps, parameter_count, bias_count = ctx.meta
    parameters = list(rest[:parameter_count])
    biases = list(rest[parameter_count : parameter_count + bias_count])
    out, arena = rest[parameter_count + bias_count :]
    if (
        grad_output is None
    ):  # the output did not reach the loss (grads not materialized)
        return (
            None,
            None,
            [None] * parameter_count,
            [None] * bias_count,
            None,
            None,
            None,
        )
    grads = train_bwd(
        grad_output, arena, x, mask, parameters, biases, out, has_bias, outgoing, eps
    )
    return (
        grads[0],
        None,
        list(grads[1 : 1 + parameter_count]),
        list(grads[1 + parameter_count :]) if bias_count else [],
        None,
        None,
        None,
    )


train_fwd.register_autograd(_backward, setup_context=_setup_context)


def _no_double_backward(ctx, *grads):
    raise RuntimeError(
        "The KF TriMul training route does not support double backward "
        "(create_graph=True through its backward); set CUEQ_TRIMUL_KF_CAMPAIGN=0 "
        "before importing cuequivariance_ops_torch to use the existing cuEq route."
    )


def _no_context(ctx, inputs, output):
    pass


train_bwd.register_autograd(_no_double_backward, setup_context=_no_context)


# ------------------------------------------------------------------ route


def admits(kernel, x, mask, parameters, biases) -> bool:
    """Two-op admission past the cell list: a recorded layout for both directions
    and the tensor contract (BF16, contiguous, the module's widths)."""
    from .inference_op import tensor_contract

    b, n, _, c = x.shape
    d = parameters[6].shape[1]
    has_bias = biases[0] is not None
    return _has_layouts(
        kernel.package, int(c), int(d), has_bias, int(b), int(n)
    ) and tensor_contract(x, mask, parameters, biases)


def run(x, mask, parameters, biases, outgoing, eps):
    """The two-op route's output (autograd-enabled) for an admitted call, or None when
    the kernel's image did not load (``aot_host.ImageLoadError``): the slot is declined
    from then on and the caller keeps cuEq 0.12 for this call (the training route is
    auto mode only, never forced).

    Admission already loaded every image of the family on the device
    (``aot_host.Family.loads_all`` through ``registry.available``), so the backward,
    which cannot fall back, launches only images known to load. This catch is the
    eager backstop for the forward; inside a compiled graph the error propagates."""
    has_bias = biases[0] is not None
    if mask is None:
        mask = torch.ones(x.shape[:-1], dtype=x.dtype, device=x.device)
    elif mask.dtype != torch.bfloat16:
        mask = mask.to(torch.bfloat16)
    try:
        output, _ = train_fwd(
            x,
            mask.contiguous(),
            list(parameters),
            list(biases) if has_bias else [],
            has_bias,
            bool(outgoing),
            float(eps),
        )
    except aot_host.ImageLoadError as error:
        registry.mark_unavailable(x.device, shapes.TRAINING, str(error))
        return None
    return output
