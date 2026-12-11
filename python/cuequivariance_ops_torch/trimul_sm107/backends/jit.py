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


"""The JIT backend on the CuTe-ABI compile recipe (explicit stream; the launch backends, the binding and launch contract and the PDL specification): `compile(plan,
ledger, executables) -> Program`, the
program's readiness (`prepare`), the allocation-free binding (`bind`) and the capture-ready launch (`launch`).

Kernel symbols keep the DSL's own names (`kernel_cutlass_kernel_<module><Class>_object_at__<types>_<n>`): a per-instance
clone with `set_name_prefix` changes the compiled kernels (the contraction's TMA parameter structs grow 8 -> 12 B,
every non-fold kernel's SASS moves), so the symbol -> candidate map is the trace order -- the entry launches fold, proj,
the contraction candidates and the output candidates in plan order -- asserted against the compiled host IR's own
launch sequence (`host_ir.launches`: symbol, block, dynamic smem, cluster per `_cudaLaunchKernelEx` in program order)
and each candidate model's geometry, and cross-checked against each symbol's class token.

States: compiled (every exposed host function traced, kernels in the key's cubin) -> prepared per device (library
loaded, every kernel asserted LOADED) -> bound per argument set (identity verified, routes and grids copied from the
Admission) -> launched (eager or inside a capture, the execution form checked against the admission's scopes)."""

import hashlib
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cutlass.cute as cute
from cuda.bindings import driver as cu

from . import binding, host_ir
from ..dsl import emission
from ..dsl import pdl_ops as pdl
from ..schema import pdl_spec
from ..forward import ForwardArgs, Pipeline, STAGE_NAMES
from ..schema.admission import Backend, ExecutionForm, Identity, Scope
from ..toolchain import (
    DSL_DISTRIBUTION,
    check_option_vector,
    package_source_sha,
    require_cubin_dump,
    require_dsl_version,
    require_line_info_env,
    sass_records,
)

EXECUTABLES = (
    "forward",
) + STAGE_NAMES  # the forward entry and the four standalone stage entries


def _check(result):
    err, *values = result if isinstance(result, tuple) else (result,)
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver call failed: {err}")
    return values[0] if len(values) == 1 else values


def _current_context(device):
    """The primary context of `device`, made current when the current context is not it (retained once per program)."""
    dev = _check(cu.cuDeviceGet(device))
    primary = _check(cu.cuDevicePrimaryCtxRetain(dev))
    if _check(cu.cuCtxGetCurrent()) != primary:
        _check(cu.cuCtxSetCurrent(primary))
    return primary


@dataclass(frozen=True)
class Executable:
    name: str
    stages: frozenset
    entry: object  # the Pipeline instance the host function was traced from
    compiled: object  # CudaDialectJitCompiledFunction (the explicit-stream recipe)
    cubin_sha: str
    symbols: tuple  # kernel symbols in trace order
    candidates: dict  # symbol -> (stage, candidate index, row name), in trace order
    launches: tuple  # host_ir.Launch per launch site in program order (== trace order)
    geometry_unique: bool  # (class token, dynamic smem, block, cluster) distinct across the executable's candidates
    emission: tuple  # dsl.emission.snapshot() of the kernels traced for this executable (the PDL specification)
    options: dict  # the option vector the compile ran with (retained at trace finalisation; the recipe's pinned vector)


class Program:
    """One key's compiled executable set and its identities; `prepare` is the one readiness owner."""

    def __init__(self, plan, evidence_id, executables):
        self.plan, self.key, self.plan_id, self.evidence_id = (
            plan,
            plan.key,
            plan.plan_id,
            evidence_id,
        )
        self.executables = dict(executables)
        self.artifact_id = Identity(
            package_source_sha(),
            self.executables["forward"].cubin_sha
            if "forward" in self.executables
            else next(iter(self.executables.values())).cubin_sha,
        )
        self._loaded = {}  # (device, executable) -> frozenset of LOADED symbols
        self._sm_count = {}  # device -> multiprocessor count, read at prepare (never inside a capture)
        self._context = {}  # device -> the primary context handle readiness was recorded under

    @property
    def backend(self):
        return Backend.JIT

    def kernel_facts(self, cuobjdump):
        """The program's kernels as cubin.kernel_facts reads a key record: per (stage, row) the name-stripped SASS record
        of the program's own cubin, the candidate index and the launch footprint -- of the forward executable, or of
        the stage executables (the shipped units' form), never both (each kernel is read once); {} without either."""
        stages = [s for s in STAGE_NAMES if s in self.executables]
        if stages and "forward" in self.executables:
            raise ValueError(
                "a program holding the forward and its stage executables would read each kernel twice"
            )
        facts = {}
        for name in stages or [n for n in ("forward",) if n in self.executables]:
            facts.update(self._executable_facts(cuobjdump, name))
        return facts

    def _executable_facts(self, cuobjdump, name):
        exe = self.executables[name]
        cubin = exe.compiled.__cubin__
        if hashlib.sha256(cubin).hexdigest() != exe.cubin_sha:
            raise RuntimeError("the compiled object's cubin is not the program's")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"{name}.cubin"
            path.write_bytes(cubin)
            sass = sass_records(cuobjdump, path, exe.symbols)
        return {
            (stage, row): {
                "sass": {f: v for f, v in sass[sym].items() if f != "shared"},
                "index": index,
                "launch": {
                    "block": list(launch.block),
                    "smem": launch.smem,
                    "cluster": list(launch.cluster),
                    "pdl": launch.pdl,
                },
            }
            for sym, launch in zip(exe.symbols, exe.launches)
            for stage, index, row in [exe.candidates[sym]]
        }

    def chain_spec(self):
        """The declared PDL chain and the emission records per executable (the PDL specification), data."""
        return {
            "policy": pdl.PDL_ENABLED,
            "declaration": {
                k: [
                    (
                        d.role,
                        d.kind,
                        d.operand,
                        sorted(o.value for o in d.orderings),
                        d.edge,
                    )
                    for d in v
                ]
                for k, v in pdl_spec.DECLARATION.items()
            },
            "emission": {
                name: list(exe.emission) for name, exe in self.executables.items()
            },
        }

    def check_chain(self, census=None):
        """R1-R7 over every executable's emission records (the PTX census of `census[name]` when given)."""
        violations = []
        for name, exe in self.executables.items():
            sources = {
                f: open(f).read()
                for f in {r["file"] for t in exe.emission for r in t["records"]}
            }
            violations += pdl_spec.check(
                list(exe.emission),
                pdl.PDL_ENABLED,
                sources,
                census.get(name) if census else None,
            ).violations
        return pdl_spec.Verdict(tuple(violations))

    def prepare(self, device):
        """Library load (the DSL's `compiled.library`, attributes applied, no launch) and the per-kernel load assertion:
        `cuKernelGetFunction` then `cuFuncIsLoaded == LOADED`, `cuFuncLoad` as the fallback -- no launches.
        The device's primary context is made current first; readiness is recorded under it.  Transactional: the state is
        built locally and published only once every executable's symbols are loaded; a failure leaves the device
        unprepared (no partial state), so a later call prepares again from the start."""
        self._forget(device)
        context = _current_context(device)
        sm_count = _check(
            cu.cuDeviceGetAttribute(
                cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                _check(cu.cuDeviceGet(device)),
            )
        )
        loaded_by_executable = {}
        for name, exe in self.executables.items():
            library = cu.CUlibrary(int(exe.compiled.library))
            loaded = set()
            for symbol in exe.symbols:
                kernel = _check(cu.cuLibraryGetKernel(library, symbol.encode()))
                function = _check(cu.cuKernelGetFunction(kernel))
                state = _check(cu.cuFuncIsLoaded(function))
                if state != cu.CUfunctionLoadingState.CU_FUNCTION_LOADING_STATE_LOADED:
                    _check(
                        cu.cuFuncLoad(function)
                    )  # the fallback; every kernel is LOADED right after cuKernelGetFunction on CC 10.7
                    state = _check(cu.cuFuncIsLoaded(function))
                if state != cu.CUfunctionLoadingState.CU_FUNCTION_LOADING_STATE_LOADED:
                    raise RuntimeError(
                        f"{symbol}: not loaded after cuFuncLoad ({state})"
                    )
                loaded.add(symbol)
            loaded_by_executable[name] = frozenset(loaded)
        for (
            name,
            loaded,
        ) in (
            loaded_by_executable.items()
        ):  # publication: every executable loaded, nothing before
            self._loaded[(device, name)] = loaded
        self._context[device] = context
        self._sm_count[device] = sm_count

    def _forget(self, device):
        """Drop every readiness record of `device` (a failed or repeated preparation starts from nothing)."""
        self._context.pop(device, None)
        self._sm_count.pop(device, None)
        for key in [k for k in self._loaded if k[0] == device]:
            del self._loaded[key]

    def sm_count(self, device):
        return self._sm_count[device]

    def is_prepared(self, device):
        """The complete readiness state: the context and multiprocessor count recorded and every executable's symbols
        loaded on `device`."""
        return (
            device in self._sm_count
            and device in self._context
            and all((device, name) in self._loaded for name in self.executables)
        )

    def ready(self, device, executable, symbols):
        """Every one of `symbols` LOADED for `executable` on `device`: one symbol per stage of the executable, all
        of them loaded -- an empty or partial set is never ready."""
        exe = self.executables[executable]
        symbols = frozenset(symbols)
        return len(symbols) == len(exe.stages) and symbols <= self._loaded.get(
            (device, executable), frozenset()
        )

    def admitted_symbols(self, executable, admission):
        """The kernel symbol of the admitted candidate of every stage of `executable`; the admission's routes must name
        existing candidates whose rows are the admission's `selected` ones."""
        exe = self.executables[executable]
        out = []
        for stage in sorted(exe.stages, key=STAGE_NAMES.index):
            candidates = _stage_candidates(self.plan, stage)
            index = admission.routes.get(stage)
            if not isinstance(index, int) or not 0 <= index < len(candidates):
                raise ValueError(
                    f"admission route {stage}[{index!r}] names no candidate"
                )
            if candidates[index].row.name != admission.selected.get(stage):
                raise ValueError(
                    f"admission route {stage}[{index}] is {candidates[index].row.name}, selected {admission.selected.get(stage)!r}"
                )
            out += [
                sym
                for sym, (s, i, _row) in exe.candidates.items()
                if (s, i) == (stage, index)
            ]
        return tuple(out)

    def bind(self, args, workspace, admission):
        """Allocation-free: verifies the Admission's identity fields against this program and the arguments, the
        workspace model against the program's geometry and the workload, the layout contract, the addresses (alignment,
        disjoint writable buffers), then copies routes and grids -- nothing re-evaluated."""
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
        for name in ("forward", *STAGE_NAMES):
            if name in self.executables:
                self.admitted_symbols(
                    name, admission
                )  # the routes name existing candidates of the selected rows
        fakes = dict(
            zip(
                ForwardArgs.NAMES,
                ForwardArgs.fake(self.key, cute.runtime.make_fake_stream()),
            )
        )
        named = list(zip(ForwardArgs.TENSOR_NAMES, args.tensors())) + [
            ("wsb", workspace.wsb),
            ("wsf", workspace.wsf),
        ]
        tensors = []
        for (
            n,
            t,
        ) in (
            named
        ):  # the ABI twin of the compiled declaration (ForwardArgs.runtime / check_abi)
            rt = ForwardArgs.runtime(n, t)
            ForwardArgs.check_abi(n, rt, fakes[n])
            tensors.append(rt)
        scalars = [
            float(args.eps),
            admission.grids["proj"][0],
            admission.grids["con"][0],
            admission.grids["out"][0],
            admission.routes["proj"],
            admission.routes["con"],
            admission.routes["out"],
        ]
        return Bound(self, admission, device, tuple(tensors + scalars))


@dataclass(frozen=True)
class Bound:
    program: Program
    admission: object
    device: int
    arguments: (
        tuple  # cute tensors + scalars in ForwardArgs.NAMES order, the stream excluded
    )

    def launch(self, stream):
        """The four PDL-chained launches of the admitted candidates on `stream` (an int CUstream handle)."""
        self._launch("forward", stream)

    def stage(self, name):
        if name not in STAGE_NAMES:
            raise ValueError(f"unknown stage {name!r}")
        return StageLaunch(self, name)

    def _launch(self, executable, stream):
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
        if (
            Scope(Backend.JIT, form) not in self.admission.required_scopes
        ):  # the form was not admitted
            raise RuntimeError(
                f"execution form {form.value} is not in the admission's required scopes"
            )
        symbols = self.program.admitted_symbols(executable, self.admission)
        if not self.program.ready(
            self.device, executable, symbols
        ):  # never discovered by CUDA inside a capture
            raise RuntimeError(
                f"{executable} is not ready on device {self.device}: {sorted(symbols)}"
            )
        self.program.executables[executable].compiled(*self.arguments, handle)


@dataclass(frozen=True)
class StageLaunch:
    bound: Bound
    name: str

    def launch(self, stream):
        self.bound._launch(self.name, stream)


# ----------------------------------------------------------------------------- binding checks (pure; tested without a GPU)
def _dlpack_layout(t):
    ct = cute.runtime.from_dlpack(t)
    return ct.shape, ct.stride, ct.element_type


def tensor_facts(args, workspace):
    """The binding facts (`binding.tensor_facts`) read through DLPack."""
    return binding.tensor_facts(
        args, workspace, lambda t: t.__dlpack_device__(), _dlpack_layout
    )


# ----------------------------------------------------------------------------- compile
def option_vector(compile_options):
    """A DSL CompileOptions object as data: every registered option's value by class name (a dump switch by its flag,
    never its path), the debug selectors and the ptxas-diagnostics switch."""
    vector = {cls.__name__: opt.value for cls, opt in compile_options.options.items()}
    vector["debug_selectors"] = sorted(compile_options._debug_selectors)
    vector["ptxas_diagnostics"] = bool(compile_options._ptxas_diagnostics_enabled)
    return vector


def resolved_options(options):
    """The option vector the DSL resolves for a compile under `options` in this process: its own parse of the recipe
    string (the parser `cute.compile` applies to `options=`) followed by its environment application
    (`apply_envar_settings` of the live DSL's settings)."""
    from cutlass.base_dsl import compiler as _compiler
    from cutlass.cutlass_dsl import CuTeDSL

    co = _compiler._parse_compile_options_from_str(options)
    co.apply_envar_settings(CuTeDSL._get_dsl().envar, "recipe")
    return option_vector(co)


def dsl_provenance():
    """The compiler bits behind the pinned version (C5): the toolkit flavor of the DSL's compiler module, that module's
    sha-256 as installed beside the DSL's own build fingerprint of it (its compile-cache key; the two differ on an
    installed wheel), the runtime libraries it discovers (path relative to the distribution, sha-256) and the
    distribution build (the dist-info RECORD's sha-256)."""
    import importlib
    import importlib.metadata
    import os
    import re

    import cutlass
    from cutlass._mlir import _mlir_libs
    from cutlass.base_dsl import env_manager

    module = Path(_mlir_libs._cutlass_ir.__file__)
    flavor = re.search(r"\.(cu\d+)\.", module.name).group(1)
    fingerprint = importlib.import_module(
        f"cutlass._mlir._mlir_libs._cutlass_ir_version_{flavor}"
    ).DSO_SHA256[module.name]
    module_sha = hashlib.sha256(module.read_bytes()).hexdigest()
    distribution = importlib.metadata.distribution(DSL_DISTRIBUTION)
    root = Path(str(distribution.locate_file(""))).resolve()
    libraries = []
    for entry in (env_manager.get_prefix_dsl_libs("CUTE_DSL") or "").split(os.pathsep):
        if not entry:
            continue
        p = Path(entry).resolve()
        files = sorted(p.rglob("*")) if p.is_dir() else [p]
        for f in files:
            if f.is_file():
                shown = str(f.relative_to(root)) if f.is_relative_to(root) else str(f)
                libraries.append(
                    {
                        "path": shown,
                        "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                    }
                )
    if not libraries:
        raise RuntimeError("the DSL discovers no runtime library")
    return {
        "dsl": cutlass.__version__,
        "compiler_flavor": flavor,
        "compiler_module": module.name,
        "compiler_sha256": module_sha,
        "compiler_fingerprint": fingerprint,
        "runtime_libraries": libraries,
        "distribution_record_sha256": hashlib.sha256(
            distribution.read_text("RECORD").encode()
        ).hexdigest(),
    }


def compile(plan, ledger, executables, options):
    """The CuTe-ABI recipe the caller states (`toolchain.OPTIONS_EXPLICIT_STREAM` with line info: the JIT backend and
    the generator's forward image; `toolchain.OPTIONS_SHIPPED` without it: the stage units): `cute.compile(entry,
    ForwardArgs.fake(key, fake stream), options=options)` per exposed executable; the kernel symbols map to the plan's
    candidates by their ordered correspondence (candidate order = emission order = launch order), cross-checked by the
    class token in the symbol and the launch geometry; the program pins `ledger.evidence_id`.  The installed DSL must be
    the pinned version, the process environment must not add line info to a recipe without it, and the option vector
    each compile ran with (retained by a trace-finalize hook: the DSL resets it afterwards) must be the recipe's pinned
    vector."""
    require_dsl_version()
    require_cubin_dump()
    require_line_info_env(options)
    recomputed = resolved_options(options)
    check_option_vector(options, recomputed, recomputed)
    built = {}
    for name in executables:
        if name not in EXECUTABLES:
            raise ValueError(f"unknown executable {name!r}")
        stages = frozenset(STAGE_NAMES) if name == "forward" else frozenset({name})
        entry = Pipeline.from_plan(plan, stages)
        emission.reset()
        captured = []

        def retain_options(owner, _module, _function_name):
            captured.append(option_vector(owner.compile_options))

        compiled = cute.compile(
            entry,
            *ForwardArgs.fake(plan.key, cute.runtime.make_fake_stream()),
            options=options,
            trace_finalize_hooks=retain_options,
        )
        if len(captured) != 1:
            raise RuntimeError(
                f"{name}: {len(captured)} trace finalisations for one compile"
            )
        check_option_vector(options, captured[0], recomputed)
        traced = tuple(emission.snapshot())
        cubin = getattr(compiled, "__cubin__", None)
        if not isinstance(cubin, (bytes, bytearray)):
            raise RuntimeError("the compiled object carries no cubin")
        symbols = tuple(compiled.kernel_info.keys())
        order = [
            (stage, i, cand, inst)
            for stage in STAGE_NAMES
            if stage in stages
            for i, (cand, inst) in enumerate(
                zip(_stage_candidates(plan, stage), _stage_instances(entry, stage))
            )
        ]
        if len(symbols) != len(order):
            raise RuntimeError(
                f"{name}: {len(symbols)} kernel symbols for {len(order)} plan candidates"
            )
        candidates = {}
        launches = host_ir.launches(str(compiled.ir_module))
        if len(launches) != len(order):
            raise RuntimeError(
                f"{name}: {len(launches)} launch sites in the host IR for {len(order)} plan candidates"
            )
        if [(t["kernel"], t["instance"]) for t in traced] != [
            (type(inst).__name__, cand.row.name) for _s, _i, cand, inst in order
        ]:
            raise RuntimeError(
                f"{name}: the emission traces {[(t['kernel'], t['instance']) for t in traced]} are not the plan's candidates in order"
            )
        geometry = []
        for sym, launch, (stage, i, cand, inst) in zip(symbols, launches, order):
            cls = type(inst).__name__
            if f"{cls}_object_at__" not in sym:
                raise RuntimeError(
                    f"{name}: kernel symbol {sym!r} is not a {cls} (candidate {stage}[{i}] = {cand.row.name})"
                )
            if launch.symbol != sym:
                raise RuntimeError(
                    f"{name}: launch {len(geometry)} runs {launch.symbol!r}, the trace order says {sym!r}"
                )
            m = cand.model
            expected = (
                (m.block, 1, 1),
                m.footprint.smem_bytes,
                tuple(m.cluster),
                pdl.PDL_ENABLED,
            )
            if (launch.block, launch.smem, launch.cluster, launch.pdl) != expected:
                raise RuntimeError(
                    f"{name}: launch of {cand.row.name} is {(launch.block, launch.smem, launch.cluster, launch.pdl)}, the model says {expected}"
                )
            geometry.append((cls, launch.smem, launch.block, launch.cluster))
            candidates[sym] = (stage, i, cand.row.name)
        built[name] = Executable(
            name,
            stages,
            entry,
            compiled,
            hashlib.sha256(bytes(cubin)).hexdigest(),
            symbols,
            candidates,
            launches,
            len(set(geometry)) == len(geometry),
            traced,
            captured[0],
        )
    return Program(plan, ledger.evidence_id, built)


def _stage_candidates(plan, stage):
    return {
        "fold": (plan.fold,),
        "proj": plan.projection,
        "con": plan.contraction,
        "out": plan.output,
    }[stage]


def _stage_instances(entry, stage):
    return {
        "fold": (entry.fold,),
        "proj": entry.proj,
        "con": entry.con,
        "out": entry.out,
    }[stage]
