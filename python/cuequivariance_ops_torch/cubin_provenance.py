# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Provenance of the embedded CUBIN images, readable from the installed wheel.

In-tree generated families have a checked-in generator that writes
``cpp/trimul_cutedsl/<family>/cubins/manifest.json`` (toolchain
version, kernel symbols, launch ABI, parameter list, shared memory, CUBIN and source
hashes) and, for a family that ships one image per exact SM, ``manifest_<arch>.json`` for
every further arch (the same source and ABI, e.g. ``sm103`` next to the sm100 images).
The build installs a copy of every manifest under
``cuequivariance_ops_torch/cubin_manifests/<family>.json`` (``<family>.<arch>.json`` for
the further archs), so the record travels with
the release artifact instead of living only in the source tree; the extension reports
the same toolchain string, launch ABI and kernel-source hash for those families
(``<family>.toolchain()`` / ``launch_abi()`` / ``kernel_source_sha256()``).

The original SM90 ``dual_gemm_x_x`` and ``dual_gemm_x0_x1`` families instead
carry external-source identity manifests. Their ``generator_sha256`` identifies
the in-tree manifest tool, and ``source_sha256`` hashes the declared generation
inputs, not the upstream kernel source (see ``source.sha256_of``). These two
families do not expose the compiled-registry accessors above.
"""

from __future__ import annotations

import importlib.resources
import json
import pathlib
from typing import Any, Optional

_PACKAGED_DIR = "cubin_manifests"


def _packaged_name(family: str, arch: Optional[str]) -> str:
    return f"{family}.json" if arch is None else f"{family}.{arch}.json"


def _source_name(arch: Optional[str]) -> str:
    return "manifest.json" if arch is None else f"manifest_{arch}.json"


def families() -> tuple[str, ...]:
    """Names of the embedded families whose manifest ships in this installation.

    Base names only: a family's further per-arch manifests (``<family>.<arch>.json``)
    are reached through ``archs(family)`` / ``packaged_manifest(family, arch)``.
    """
    root = importlib.resources.files("cuequivariance_ops_torch").joinpath(_PACKAGED_DIR)
    try:
        return tuple(
            sorted(
                entry.name[: -len(".json")]
                for entry in root.iterdir()
                if entry.name.endswith(".json")
                and "." not in entry.name[: -len(".json")]
            )
        )
    except (FileNotFoundError, NotADirectoryError, OSError):
        return ()


def archs(family: str) -> tuple[str, ...]:
    """The further per-arch manifests of ``family`` that ship in this installation."""
    root = importlib.resources.files("cuequivariance_ops_torch").joinpath(_PACKAGED_DIR)
    prefix = f"{family}."
    try:
        return tuple(
            sorted(
                entry.name[len(prefix) : -len(".json")]
                for entry in root.iterdir()
                if entry.name.startswith(prefix)
                and entry.name.endswith(".json")
                and entry.name != f"{family}.json"
            )
        )
    except (FileNotFoundError, NotADirectoryError, OSError):
        return ()


def packaged_manifest(
    family: str, arch: Optional[str] = None
) -> Optional[dict[str, Any]]:
    """The manifest installed with the wheel for ``family`` (and ``arch``), or ``None``."""
    resource = (
        importlib.resources.files("cuequivariance_ops_torch")
        .joinpath(_PACKAGED_DIR)
        .joinpath(_packaged_name(family, arch))
    )
    try:
        return json.loads(resource.read_text())
    except (FileNotFoundError, NotADirectoryError, OSError):
        return None


def source_manifest(
    family: str, arch: Optional[str] = None
) -> Optional[dict[str, Any]]:
    """The generator's manifest in a source checkout (``cpp/trimul_cutedsl/...``), if present."""
    path = (
        pathlib.Path(__file__).resolve().parents[1]
        / "cpp"
        / "trimul_cutedsl"
        / family
        / "cubins"
        / _source_name(arch)
    )
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def store_provenance(family: str) -> Optional[dict[str, Any]]:
    """The kernel store's provenance installed for ``family`` (``cubin_manifests/store_provenance/<family>.json``:
    codec, compress mode, tool releases, recipe pins, blob and per-unit chunk hashes), or ``None``."""
    resource = (
        importlib.resources.files("cuequivariance_ops_torch")
        .joinpath(_PACKAGED_DIR)
        .joinpath("store_provenance")
        .joinpath(f"{family}.json")
    )
    try:
        return json.loads(resource.read_text())
    except (FileNotFoundError, NotADirectoryError, OSError):
        return None


def image_hashes(manifest: dict[str, Any]) -> dict[str, str]:
    """``{kernel name: CUBIN sha256}`` for any manifest format."""
    if (
        "units" in manifest
    ):  # a launch-plan manifest (/2): the shipped stage units by id, raw sha-256
        return {u["id"]: u["raw_sha256"] for u in manifest["units"]}
    if (
        "keys" in manifest
    ):  # a launch-plan manifest (/1): one forward image identity per key
        return {k["tag"]: k["forward_image"]["sha256"] for k in manifest["keys"]}
    if "kernels" in manifest:
        return {k["name"]: k["cubin_sha256"] for k in manifest["kernels"]}
    if "images" in manifest:
        return {image["name"]: image["cubin_sha256"] for image in manifest["images"]}
    kernel = manifest["kernel"]
    return {kernel.get("family", "kernel"): kernel["cubin_sha256"]}


def target_archs(manifest: dict[str, Any]) -> tuple[str, ...]:
    """The ``--gpu-arch`` target(s) recorded in any manifest format (e.g. ``sm_100a``)."""
    if "keys" in manifest:
        return (manifest["toolchain"]["gpu_arch"],)
    if "kernels" in manifest:
        return tuple(sorted({k["target_arch"] for k in manifest["kernels"]}))
    block = manifest["kernel"] if "kernel" in manifest else manifest["family"]
    return (block["gpu_arch"],)


def toolchain_version(manifest: dict[str, Any]) -> str:
    """The ``nvidia-cutlass-dsl`` version that produced the images."""
    if "keys" in manifest:
        return manifest["toolchain"]["dsl"]
    if "kernels" in manifest:
        versions = {k["cutlass_version"] for k in manifest["kernels"]}
        assert len(versions) == 1, versions
        return versions.pop()
    block = manifest["kernel"] if "kernel" in manifest else manifest["family"]
    return block["cutlass_version"]


def kernel_source_sha256(manifest: dict[str, Any]) -> str:
    """SHA-256 of the kernel source the images were compiled from."""
    if "keys" in manifest:  # the package sources the launch plan was generated from
        return manifest["library"]["source_sha"]
    if "source" in manifest:
        return manifest["source"]["sha256"]
    block = manifest["kernel"] if "kernel" in manifest else manifest["family"]
    return block["source_sha256"]


def launch_abi(manifest: dict[str, Any]) -> str:
    if "keys" in manifest:  # the launch plan's schema names its ABI
        return manifest["schema"]
    if "kernels" in manifest:
        abis = {k["launch_abi"] for k in manifest["kernels"]}
        assert len(abis) == 1, abis
        return abis.pop()
    block = manifest["kernel"] if "kernel" in manifest else manifest["family"]
    return block["launch_abi"]
