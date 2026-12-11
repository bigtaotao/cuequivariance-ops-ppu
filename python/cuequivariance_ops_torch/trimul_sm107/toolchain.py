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


"""Toolchain pins of the sm107 triMul library: one DSL version (enforced against the installed distribution), one
compile target, one compile recipe per host ABI, the package source identity."""

import hashlib
import importlib.metadata
import os
import re
import shutil
import subprocess
from pathlib import Path

DSL_VERSION = "4.8.0"
DSL_DISTRIBUTION = (
    "nvidia-cutlass-dsl"  # the installed distribution the pin is checked against
)
GPU_ARCH = "sm_107a"  # the --gpu-arch target; the DSL capability key is the separate value "sm_107"
OPTIONS_EXPLICIT_STREAM = f"--gpu-arch {GPU_ARCH} --generate-line-info"  # the CuTe-ABI compile recipe: an explicit CUstream argument
OPTIONS_ENV_STREAM = f"--enable-tvm-ffi {OPTIONS_EXPLICIT_STREAM}"  # the tvm-ffi recipe: the environment stream (the legacy run() path)
OPTIONS_SHIPPED = f"--gpu-arch {GPU_ARCH}"  # the shipped-unit recipe: the CuTe ABI without line info (a stage program's kernels)
LINEINFO_OPTION = "--generate-line-info"  # the recipe token the DSL ORs with LINEINFO_ENV, which it reads once per process
LINEINFO_ENV = "CUTE_DSL_LINEINFO"
DEBUG_ENV = "CUTE_DSL_DEBUG"  # defaults LINEINFO_ENV on (and more) when set
COMPILER_OPT_ENV = (
    "CUTE_DSL_COMPILER_OPT"  # an option string the DSL appends to every compile
)
DSL_ENV_PREFIX = (
    "CUTE_DSL_"  # every DSL input the shipped child scrubs, except SHIPPED_CHILD_ENV
)
SHIPPED_CHILD_ENV = (
    "CUTE_DSL_KEEP",
    "CUTE_DSL_DUMP_DIR",
    "CUTE_DSL_ARCH",
)  # the inputs a shipped-recipe child keeps (the dump that yields `__cubin__`, its directory, the target)
DSL_TRUE_VALUES = (
    "1",
    "true",
    "yes",
    "on",
)  # the DSL's truthy spellings of a boolean variable (case and whitespace ignored)
OPTION_VECTOR_COMMON = {
    "OptLevel": 3,
    "EnablePYIR": False,
    "FrontendNext": False,
    "DisableCuteExtCompile": False,
    "ExtraCompilerOpts": "",
    "PtxasOptions": "",
    "RDC": False,
    "EnableAssertions": False,
    "KeepCUBIN": True,
    "NvdisasmOptions": "-g -c",
    "GPUArch": GPU_ARCH,
    "FlattenLocsOutputJsonPath": "",
    "LinkLibraries": "",
    "EnableTVMFFI": False,
    "DeviceTarget": False,
    "DumpDir": "",
    "HostTarget": "",
    "RemarkFilter": "",
    "WarningsFilter": "",
    "RemarkOutput": "",
    "CollectCompilerDiagnostics": False,
    "debug_selectors": [],
    "ptxas_diagnostics": False,
}  # every compile option the pinned DSL registers (by class name), at the value both recipes resolve to
OPTION_VECTORS = {
    OPTIONS_EXPLICIT_STREAM: dict(OPTION_VECTOR_COMMON, GenerateLineInfo=True),
    OPTIONS_SHIPPED: dict(OPTION_VECTOR_COMMON, GenerateLineInfo=False),
}  # the complete expected option vector per recipe (C5); a recipe outside this table is refused
DUMP_OPTIONS = (
    "KeepPTX",
    "KeepSASS",
)  # the dump switches a caller adds through CUTE_DSL_KEEP; outside the pinned vector (the cubin dump is required)
KEEP_REQUIRED = "cubin"  # CUTE_DSL_KEEP must list it before the DSL import: the compiled object then carries `__cubin__`
TENSOR_MAP_ENCODER = "DRIVER_API"  # the one product encoder: cuTensorMapEncodeTiled from the recorded form semantics
DSL_DESCRIPTOR_WORD1_BIT1 = 0x2  # OR-ed into word 1 of every encoded descriptor by both encoder twins: the pinned DSL's inline packer sets it, no driver option does
WORD_TEMPLATE_FORMS = ()  # form ids whose recorded word template enters the manifest (the per-form fallback for a certificate differing beyond that bit)


def require_dsl_version():
    """The installed CuTe DSL distribution is the pinned version; anything else is a mismatch error before any compile."""
    try:
        installed = importlib.metadata.version(DSL_DISTRIBUTION)
    except importlib.metadata.PackageNotFoundError as e:
        raise RuntimeError(
            f"{DSL_DISTRIBUTION} is not installed (pinned {DSL_VERSION})"
        ) from e
    if installed != DSL_VERSION:
        raise RuntimeError(
            f"{DSL_DISTRIBUTION} {installed} is installed, the library pins {DSL_VERSION}"
        )
    return installed


def require_cubin_dump():
    """The JIT backend's precondition: CUTE_DSL_KEEP names the cubin and CUTE_DSL_DUMP_DIR exists (the DSL writes the
    dump there and `__cubin__` reads it back; an absent directory yields no cubin)."""
    keep = os.environ.get("CUTE_DSL_KEEP", "")
    if KEEP_REQUIRED not in keep.split(","):
        raise RuntimeError(
            f"CUTE_DSL_KEEP={keep!r} must include {KEEP_REQUIRED!r} before the DSL import"
        )
    dump = os.environ.get("CUTE_DSL_DUMP_DIR")
    if not dump:
        raise RuntimeError("CUTE_DSL_DUMP_DIR must name the dump directory")
    os.makedirs(dump, exist_ok=True)
    return dump


def require_line_info_env(options):
    """The environment must not alter the stated recipe: COMPILER_OPT_ENV appends options to every compile and is
    refused whenever set; a recipe without LINEINFO_OPTION compiles without line info only while neither LINEINFO_ENV
    nor DEBUG_ENV (which defaults it on) adds it -- the DSL ORs them into the options and reads them once per process,
    so the mismatch is refused before the compile."""
    extra = os.environ.get(COMPILER_OPT_ENV, "")
    if extra.strip():
        raise RuntimeError(
            f"{COMPILER_OPT_ENV}={extra!r} would append options to the recipe {options!r}"
        )
    if LINEINFO_OPTION in options.split():
        return
    for variable in (LINEINFO_ENV, DEBUG_ENV):
        value = os.environ.get(variable, "")
        if value.strip().lower() in DSL_TRUE_VALUES:
            raise RuntimeError(
                f"{variable}={value!r} adds line info to a compile whose recipe {options!r} has none"
            )


def check_option_vector(options, captured, recomputed):
    """The option vector a compile ran with (`captured`: every registered option's value, retained at trace
    finalisation) is the vector the recipe and the environment resolve to in this process (`recomputed`) and, the dump
    switches aside, the recipe's pinned vector; a mismatch is refused by option name, a recipe outside the table too."""
    expected = OPTION_VECTORS.get(options)
    if expected is None:
        raise RuntimeError(
            f"{options!r} is not a pinned recipe: {sorted(OPTION_VECTORS)}"
        )
    if captured != recomputed:
        differing = sorted(
            k
            for k in set(captured) | set(recomputed)
            if captured.get(k) != recomputed.get(k)
        )
        raise RuntimeError(
            f"the compile ran with {differing} resolved differently from the recipe {options!r} and this environment"
        )
    codegen = {k: v for k, v in captured.items() if k not in DUMP_OPTIONS}
    differing = sorted(
        k for k in set(codegen) | set(expected) if codegen.get(k) != expected.get(k)
    )
    if differing:
        raise RuntimeError(
            f"the compile ran with {{{', '.join(f'{k}: {codegen.get(k)!r}' for k in differing)}}}, the recipe {options!r} pins {{{', '.join(f'{k}: {expected.get(k)!r}' for k in differing)}}}"
        )


def package_source_sha():
    """sha256 over every .py of this package (sorted relative path + bytes): the `source_sha` of a JIT artifact identity."""
    root = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for p in sorted(root.rglob("*.py")):
        h.update(str(p.relative_to(root)).encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def cuobjdump():
    """The cuobjdump the SASS record runs: PATH, else CUDA_HOME / CUDA_PATH; None when neither has one."""
    found = shutil.which("cuobjdump")
    if found:
        return found
    for var in ("CUDA_HOME", "CUDA_PATH"):
        home = os.environ.get(var)
        if home and (Path(home) / "bin" / "cuobjdump").exists():
            return str(Path(home) / "bin" / "cuobjdump")
    return None


def disassembler(cuobjdump):
    """The disassembler's identity from `--version`: {"version": its release line, "build": its full build string}.
    The SASS text it prints -- what `sass_records` hashes -- is this build's view of the bytes: builds differ in the
    scheduling annotations they print inside the instruction text."""
    r = subprocess.run([str(cuobjdump), "--version"], capture_output=True, text=True)
    lines = [line.strip() for line in r.stdout.splitlines() if line.strip()]
    version = next((line for line in lines if "release" in line), None)
    build = next((line for line in lines if line.startswith("Build ")), None)
    if r.returncode or version is None or build is None:
        raise RuntimeError(
            f"{Path(cuobjdump).name} --version states no release and build (exit {r.returncode})"
        )
    return {"version": version, "build": build}


def check_disassembler(recorded, cuobjdump, what):
    """SASS-text facts compare under one disassembler build only: `recorded` ({"version", "build"}, or None) is the
    build `what` were computed under; another build here, or none recorded, is refused by name.  -> this host's
    identity."""
    mine = disassembler(cuobjdump)
    theirs = (recorded or {}).get("build")
    if theirs != mine["build"]:
        raise ValueError(
            f"{what} are the SASS text of {theirs or 'an unrecorded disassembler build'}, this host's cuobjdump is "
            f"{mine['build']}: SASS-text facts compare under one disassembler build only (compare the bytes)"
        )
    return mine


def sass_records(cuobjdump, cubin, symbols):
    """Per kernel of a cubin file: REG / STACK / SHARED / LOCAL from -res-usage and the name-stripped SASS hash + count
    (the identity certificate's hashing: the instruction text between the address and the `;`, whitespace collapsed)."""
    res = subprocess.run(
        [cuobjdump, "-res-usage", str(cubin)], capture_output=True, text=True
    )
    if res.returncode:
        raise RuntimeError(f"cuobjdump -res-usage failed: {res.stderr[-300:]}")
    usage = {}
    for m in re.finditer(
        r"Function (\S+):\n\s+(REG:\d+ STACK:\d+ SHARED:\d+ LOCAL:\d+[^\n]*)",
        res.stdout,
    ):
        usage[m.group(1)] = {
            k: int(v)
            for k, v in re.findall(r"(REG|STACK|SHARED|LOCAL):(\d+)", m.group(2))
        }
    sass = subprocess.run(
        [cuobjdump, "-sass", str(cubin)], capture_output=True, text=True
    )
    if sass.returncode:
        raise RuntimeError(f"cuobjdump -sass failed: {sass.stderr[-300:]}")
    per_fn, current = {}, None
    for line in sass.stdout.splitlines():
        m = re.match(r"\s*Function : (\S+)", line)
        if m:
            current = m.group(1)
            per_fn[current] = []
            continue
        m = re.match(r"\s+/\*[0-9a-f]+\*/\s*(.*?);", line)
        if m and current:
            per_fn[current].append(re.sub(r"\s+", " ", m.group(1).strip()))
    out = {}
    for sym in symbols:
        if sym not in usage or sym not in per_fn:
            raise RuntimeError(f"{sym}: not found in the cubin's resource usage / SASS")
        text = "\n".join(per_fn[sym])
        out[sym] = {
            "instructions": len(per_fn[sym]),
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "reg": usage[sym]["REG"],
            "stack": usage[sym]["STACK"],
            "local": usage[sym]["LOCAL"],
            "shared": usage[sym]["SHARED"],
        }
    return out
