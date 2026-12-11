# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""Python side of a prebuilt-cubin KF TriMul kernel (``backend="cubin"``).

A cubin kernel's entry module (``kf_trimul/<package>/host.py``) is the export's
``run()`` with each CuTe callable replaced by ``Family.launch``. This helper owns
the image lookup in the extension (``trimul_cutedsl.<family>``, rendered by
``cpp/trimul_cutedsl/kf_aot``), the registry's ``available(device)`` probe and the
launch call; no CuTeDSL or TVM-FFI.
"""

from __future__ import annotations

import ctypes
import threading
from collections import OrderedDict

import torch

# The remediation every KF launch error names (registry.RUNTIME_ERROR's wording).
KF_OFF_HINT = (
    "To use the existing implementation (cuEq 0.12), set CUEQ_TRIMUL_KF_CAMPAIGN=0 "
    "before importing cuequivariance_ops_torch."
)
_CUDART: list = []


def _cudart():
    """The process's CUDA runtime (already loaded by torch), or None."""
    if not _CUDART:
        found = None
        for name in ("libcudart.so.13", "libcudart.so.12", "libcudart.so", None):
            try:
                library = ctypes.CDLL(name)
                for symbol in ("cudaGetErrorName", "cudaGetErrorString"):
                    function = getattr(library, symbol)
                    function.restype, function.argtypes = (
                        ctypes.c_char_p,
                        [ctypes.c_int],
                    )
            except (OSError, AttributeError):
                continue
            found = library
            break
        _CUDART.append(found)
    return _CUDART[0]


def cuda_error_text(code: int) -> str:
    """``"cudaErrorIllegalAddress (700): an illegal memory access was encountered"``
    for a CUDA runtime error code (``"CUDA error 700"`` without a CUDA runtime)."""
    library = _cudart()
    if library is not None:
        try:
            name = library.cudaGetErrorName(int(code))
            text = library.cudaGetErrorString(int(code))
        except Exception:  # noqa: BLE001 - diagnostics only, never raise from here
            name = text = None
        if name:
            return f"{name.decode()} ({int(code)}): {(text or b'').decode()}"
    return f"CUDA error {int(code)}"


class ImageLoadError(RuntimeError):
    """A prebuilt image did not load on the device (nothing was launched).

    ``Family.available`` is False for that device from then on; the auto route keeps
    cuEq 0.12 (``inference_op.run`` falls back for the call that raised)."""


# cudaErrorCooperativeLaunchTooLarge: the runtime refused a cooperative launch before any
# work ran (the grid cannot be co-resident on this GPU, e.g. fewer SMs under MPS)
COOPERATIVE_LAUNCH_TOO_LARGE = 720


class LaunchRefusedError(RuntimeError):
    """The runtime refused the launch before any work ran (``launch`` status
    cudaErrorCooperativeLaunchTooLarge). Not sticky: the GPU and the slot stay usable,
    and the auto route runs this call on cuEq 0.12 (``inference_op.run``)."""


def clear_last_error() -> None:
    """Reset this thread's last CUDA runtime error, so that a refused launch does not
    show up in the next runtime call that checks it (no-op without a CUDA runtime)."""
    library = _cudart()
    if library is not None:
        try:
            library.cudaGetLastError()
        except Exception:  # noqa: BLE001 - best effort
            pass


def _key_part(x) -> str:
    if isinstance(x, bool):
        return str(int(x))
    if x is None:
        return "n"
    if isinstance(x, (tuple, list)):
        return "x".join(_key_part(y) for y in x)
    return str(x).replace("-", "m")


def image_name(family: str, key, arch: str) -> str:
    """Same rule as cpp/trimul_cutedsl/kf_aot/generate.py."""
    return (
        f"{family}_" + "_".join(_key_part(x) for x in key) + "_" + arch.replace("_", "")
    )


def device_sms(device) -> int:
    """The SM count of ``device`` (a torch.device, an index or None for the current
    device), read once per device index (host overhead: no property query per launch)."""
    index = _device_index(device)
    sms = _DEVICE_SMS.get(index)
    if sms is None:
        sms = _DEVICE_SMS[index] = torch.cuda.get_device_properties(
            index
        ).multi_processor_count
    return sms


def _device_index(device) -> int:
    if device is None:
        return torch.cuda.current_device()
    if isinstance(device, int):
        return device
    device = torch.device(device)
    return device.index if device.index is not None else torch.cuda.current_device()


_DEVICE_SMS: dict[int, int] = {}


class BoundedCache:
    """A thread-safe least-recently-used dict for per-shape host caches (plans, view layouts):
    ``get`` / ``[key] = value`` under one lock, at most ``maxsize`` entries (!956 review, Lotfi
    item 4: an unlocked ``OrderedDict`` LRU raised ``KeyError`` under threads, and several
    per-shape caches had no bound)."""

    def __init__(self, maxsize: int):
        self.maxsize = maxsize
        self._data: "OrderedDict" = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key, default=None):
        with self._lock:
            value = self._data.get(key, _MISSING)
            if value is _MISSING:
                return default
            self._data.move_to_end(key)
            return value

    def __setitem__(self, key, value) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self.maxsize:
                self._data.popitem(last=False)

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()


_MISSING = object()


def param_kinds(params: dict, family: "Family", key, arch: str) -> str:
    """The parameter kinds of image ``key`` of ``family`` (t tensor, f f32, i i32, b bool,
    l i64), from the host's ``_PARAMS`` table, resolved once per (family, key) (host
    overhead: no image-name formatting per launch; !956 review, Lotfi 10)."""
    cache_key = (id(params), family.family, tuple(key), arch)
    kinds = _PARAM_KINDS.get(cache_key)
    if kinds is None:
        kinds = _PARAM_KINDS[cache_key] = params[image_name(family.family, key, arch)]
    return kinds


def check_arity(key, args, kinds) -> None:
    """A launch passes one argument per image parameter (raises, not an assert: -O keeps it)."""
    if len(args) != len(kinds):
        raise RuntimeError(
            f"KF TriMul image {tuple(key)}: {len(args)} arguments for {len(kinds)} "
            f"parameters ({kinds})"
        )


_PARAM_KINDS: dict[tuple, str] = {}


class Families:
    """One kernel's image sets for the products of one architecture, one set per SM count
    (B300 148 SMs, GB300 152 SMs; !956 review item 7): the device's SM count picks the
    set, and every check (available, loads_all, the reason a device is declined) asks that
    set, never another product's. ``families``: the Family objects, distinct ``sms``."""

    def __init__(self, *families: "Family"):
        self.families = tuple(families)
        self.by_sms = {family.sms: family for family in families}
        assert len(self.by_sms) == len(self.families), "one image set per SM count"

    def for_device(self, device) -> "Family | None":
        """The image set built for ``device``'s SM count (None: no set for it)."""
        return self.by_sms.get(device_sms(device))

    def available(self, device=None) -> bool:
        if device is None:
            return any(family.available() for family in self.families)
        family = self.for_device(device)
        return family is not None and family.available(device)

    def loads_all(self, device) -> bool:
        family = self.for_device(device)
        return family is not None and family.loads_all(device)

    def unavailable_reason(self, device) -> str | None:
        family = self.for_device(device)
        if family is None:
            built = ", ".join(str(sms) for sms in sorted(self.by_sms))
            return (
                f"{self.families[0].family} images are built for {built} SMs, this GPU "
                f"has {device_sms(device)}"
            )
        return family.unavailable_reason(device)


class Family:
    """The prebuilt images of one kernel:
    ``Family("kf_trimul_sm100_inference", {(10, 0): "sm_100a"}, sms=148)``.

    ``sms``: the SM count the images were generated for (the one validated product per
    architecture, shapes.SUPPORTED_PRODUCTS). A device with another SM count (a MIG
    slice) is declined: ``available`` is False and the call keeps cuEq 0.12."""

    def __init__(
        self, family: str, capabilities: dict[tuple[int, int], str], sms: int | None
    ):
        self.family = family
        self.capabilities = dict(capabilities)
        self.sms = sms
        self._names: frozenset | None = None
        self._devices: dict[int, tuple[str, int]] = {}
        self._loaded: dict[int, bool] = {}  # device index -> an image loads there
        self._all_loaded: dict[int, bool] = {}  # device index -> every image loads
        self._errors: dict[int, str] = {}  # device index -> why it is unavailable

    def library(self):
        from cuequivariance_ops_torch._ext import cuequivariance_ops_torch_ext as ops

        return getattr(ops.trimul_cutedsl, self.family)

    def names(self) -> frozenset:
        if self._names is None:
            try:
                self._names = frozenset(self.library().names())
            except (AttributeError, ImportError, OSError, RuntimeError):
                return frozenset()  # not cached: a later call may find the extension
        return self._names

    def available(self, device=None) -> bool:
        """The extension carries this family's images for ``device``'s exact SM, and one
        of them really loads there (a test load, once per device, cached)."""
        names = self.names()
        if not names:
            if device is not None:
                self._errors[self._index(torch.device(device))] = (
                    f"the extension carries no {self.family} images"
                )
            return False
        if device is None:
            return True
        images = self._images(device)
        if not images:
            props = torch.cuda.get_device_properties(device)
            self._errors[self._index(torch.device(device))] = (
                f"{self.family} images are built for {self.sms} SMs, this GPU has "
                f"{props.multi_processor_count}"
                if self.sms is not None and props.multi_processor_count != self.sms
                else f"no {self.family} image for sm_{props.major}{props.minor}"
            )
            return False
        return self._loads(torch.device(device), images[0])

    def unavailable_reason(self, device) -> str | None:
        """Why ``available`` / ``loads_all`` declined ``device`` (None: not known)."""
        return self._errors.get(self._index(torch.device(device)))

    def _load_status_text(self, library, status: int) -> str:
        load_error = getattr(library, "load_error", None)
        if load_error is not None and status >= load_error():
            status -= load_error()
        return cuda_error_text(status)

    def _images(self, device) -> list[str]:
        """This family's images for ``device``'s exact SM (none for another SM count)."""
        names = self.names()
        props = torch.cuda.get_device_properties(device)
        if self.sms is not None and props.multi_processor_count != self.sms:
            return []
        arch = self.capabilities.get((props.major, props.minor))
        suffix = "_" + arch.replace("_", "") if arch else None
        return sorted(name for name in names if suffix and name.endswith(suffix))

    def loads_all(self, device) -> bool:
        """``available(device)``, and EVERY image of the device's arch loads there (each
        set up on the device once; the answer is cached per device).

        For a route that cannot fall back once it has launched: the two-op training
        backward runs after its forward returned, so a backward image that fails to load
        could only raise. Training admission (``registry`` probe of a two-op kernel) asks
        this, so every image the forward or the backward can launch is known to load
        before the first KF training call on a device."""
        if not self.available(device):
            return False
        index = self._index(torch.device(device))
        if index not in self._all_loaded:
            load = getattr(self.library(), "load", None)
            if load is None:  # an extension without the checked loader
                self._all_loaded[index] = True
            else:
                with torch.cuda.device(index):
                    self._all_loaded[index] = True
                    for name in self._images(device):
                        status = load(name)
                        if status != 0:
                            self._all_loaded[index] = False
                            self._errors[index] = (
                                f"{self.family} image {name} did not load: "
                                f"{self._load_status_text(self.library(), status)}"
                            )
                            break
        return self._all_loaded[index]

    def _index(self, device: torch.device) -> int:
        return device.index if device.index is not None else torch.cuda.current_device()

    def _loads(self, device: torch.device, name: str) -> bool:
        """Load ``name`` on ``device`` (the extension loads onto that device only)."""
        index = self._index(device)
        if index not in self._loaded:
            library = self.library()
            load = getattr(library, "load", None)
            if load is None:  # an extension without the checked loader
                self._loaded[index] = True
            else:
                with torch.cuda.device(index):
                    status = load(name)
                self._loaded[index] = status == 0
                if status != 0:
                    self._errors[index] = (
                        f"{self.family} test image {name} did not load: "
                        f"{self._load_status_text(library, status)}"
                    )
        return self._loaded[index]

    def device(self, tensor: torch.Tensor) -> tuple[str, int]:
        """(arch, SM count) of the tensor's device."""
        index = (
            tensor.device.index
            if tensor.device.index is not None
            else torch.cuda.current_device()
        )
        if index not in self._devices:
            props = torch.cuda.get_device_properties(index)
            self._devices[index] = (
                self.capabilities[(props.major, props.minor)],
                props.multi_processor_count,
            )
        return self._devices[index]

    def launch(self, key, arch: str, tensors, f32=(), i32=(), i64=()) -> None:
        """Launch image ``key`` on the CURRENT device's current stream (the loader loads
        it there). Every tensor must live on that device: the callers enter
        ``torch.cuda.device(<tensor device>)`` first (B19); a wrong current device
        raises here instead of launching device-0 code on another device's pointers.

        The hot path checks the first tensor only (one ``get_device`` and one int
        compare): the B19 failure mode is a wrong current device, which the first
        tensor shows. Mixed-device inputs are the caller's responsibility: the op
        boundary's ``inference_op.tensor_contract`` (also the training route's
        contract) declines KF unless x, the mask, every parameter and every bias are
        on x's device, so no public call reaches a launch with mixed devices."""
        name = image_name(self.family, key, arch)
        current = torch.cuda.current_device()
        if tensors and tensors[0].get_device() != current:
            elsewhere = sorted(
                {str(t.device) for t in tensors if t.get_device() != current}
            )
            raise RuntimeError(
                f"KF TriMul kernel {self.family}: image {name} would launch on cuda:"
                f"{current} with tensors on {', '.join(elsewhere)}; KF launches run "
                "under torch.cuda.device(<the tensors' device>). " + KF_OFF_HINT
            )
        library = self.library()
        status = library.launch(
            name,
            [t.data_ptr() for t in tensors],
            [list(t.shape) for t in tensors],
            [list(t.stride()) for t in tensors],
            [float(v) for v in f32],
            [int(v) for v in i32],
            [int(v) for v in i64],
            torch.cuda.current_stream().cuda_stream,
        )
        if status == 0:
            return
        load_error = getattr(library, "load_error", None)
        if load_error is not None and status >= load_error():
            index = torch.cuda.current_device()
            self._loaded[index] = False
            self._all_loaded[index] = False
            self._errors[index] = (
                f"{self.family} image {name} did not load: "
                f"{cuda_error_text(status - load_error())}"
            )
            raise ImageLoadError(
                f"{self.family}: image {name} did not load on this GPU "
                f"({cuda_error_text(status - load_error())})"
            )
        if status == COOPERATIVE_LAUNCH_TOO_LARGE:
            clear_last_error()
            raise LaunchRefusedError(
                f"KF TriMul kernel {self.family}: image {name} was refused before it "
                f"ran ({cuda_error_text(status)}). {KF_OFF_HINT}"
            )
        raise RuntimeError(
            f"KF TriMul kernel {self.family} failed on this GPU: image {name} "
            f"returned {cuda_error_text(status)}. {KF_OFF_HINT}"
        )
