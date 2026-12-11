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


import functools

import cutlass.cute as cute

from .toolchain import OPTIONS_ENV_STREAM as _OPTS
from .toolchain import require_dsl_version
from .forward import ForwardArgs, Pipeline
from .gate_cells import GateCells
from .ledger import Ledger
from .problem import ForwardKey
from .geometry import PlaneGeometry
from .schema.admission import Backend, ExecutionForm, Identity, Scope
from .admission import admit_plan
from .workspace import WorkspaceModel

# the JIT compatibility path has no artifact of record and consumes no ledger: `admit_plan` gives it routes and grids,
# its qualification is not consulted (the gate harness qualifies the cells it runs)
IDENTITY = Identity("", "")
LEDGER = Ledger.empty()
GATE_CELLS = GateCells.empty()
SCOPES = frozenset({Scope(Backend.JIT, ExecutionForm.EAGER)})


_sm_counts = {}  # device index -> multiprocessor count


def _stream():
    return cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)


def _num_sms(device):
    import torch

    index = torch.device(device).index
    if index is None:
        index = torch.cuda.current_device()
    if index not in _sm_counts:
        _sm_counts[index] = torch.cuda.get_device_properties(
            index
        ).multi_processor_count
    return _sm_counts[index]


_pipes = {}


def _pipeline(C, D, hb, outgoing, con_two_cta, con_nt, tma_store, hv_in, hv_out):
    key = (C, D, hb, outgoing, con_two_cta, con_nt, tma_store, hv_in, hv_out)
    f = _pipes.get(key)
    if f is None:
        require_dsl_version()
        g = Pipeline(C, D, hb, outgoing, con_two_cta, con_nt, tma_store, hv_in, hv_out)
        f = cute.compile(g, *ForwardArgs.fake(g.key, _stream()), options=_OPTS)
        _pipes[key] = (f, g)
        f = _pipes[key]
    return f


_zero_biases = {}


def _zero_bias(device, n):
    import torch

    key = (device, n)
    if key not in _zero_biases:
        _zero_biases[key] = torch.zeros(n, device=device, dtype=torch.bfloat16)
    return _zero_biases[key]


def _no_grad(f):
    # torch.no_grad() bound at call time: importing this module does not import torch
    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        import torch

        with torch.no_grad():
            return f(*args, **kwargs)

    return wrapper


@_no_grad
def run(
    x,
    mask,
    norm_in_weight,
    norm_in_bias,
    p_in_weight,
    g_in_weight,
    norm_out_weight,
    norm_out_bias,
    p_out_weight,
    g_out_weight,
    p_in_bias,
    g_in_bias,
    p_out_bias,
    g_out_bias,
    outgoing,
    has_bias,
    eps,
    output,
):
    import torch

    B, N, _, C = x.shape
    D = p_in_weight.shape[0] // 2
    assert not has_bias or None not in (p_in_bias, g_in_bias, p_out_bias, g_out_bias), (
        "has_bias needs all four biases"
    )
    has_v_in = not (norm_in_bias is None and p_in_bias is None and g_in_bias is None)
    has_v_out = not (
        norm_in_bias is None
        and g_out_bias is None
        and norm_out_bias is None
        and p_out_bias is None
    )
    zb = _zero_bias(
        x.device, max(2 * D, C)
    )  # stands in for absent bias inputs; never read where they are absent
    norm_in_bias = zb[:C] if norm_in_bias is None else norm_in_bias
    norm_out_bias = zb[:D] if norm_out_bias is None else norm_out_bias
    p_in_bias = zb[: 2 * D] if p_in_bias is None else p_in_bias
    g_in_bias = zb[: 2 * D] if g_in_bias is None else g_in_bias
    p_out_bias = zb[:C] if p_out_bias is None else p_out_bias
    g_out_bias = zb[:C] if g_out_bias is None else g_out_bias
    dev = x.device
    sms = _num_sms(dev)
    key = ForwardKey.from_problem(
        C, D, bool(outgoing), bool(has_bias), has_v_in, has_v_out, N
    )
    f, g = _pipeline(*key.legacy_tuple())
    ws = WorkspaceModel(g.plan.geometry, PlaneGeometry(B, N, D), g.plan.g_location)
    wsb = torch.empty((ws.bf16_elements,), device=dev, dtype=torch.bfloat16)
    wsf = torch.empty((ws.fp32_elements,), device=dev, dtype=torch.float32)
    a = admit_plan(
        g.plan, B, N, sms, IDENTITY, SCOPES, LEDGER, GATE_CELLS
    )  # this device's grids and routes; the compiled set is the same for every sm_count
    assert not a.rejections, a.rejections
    with torch.cuda.device(dev):  # execution on the input's device
        f(
            x,
            mask,
            norm_in_weight,
            norm_in_bias,
            p_in_weight,
            g_in_weight,
            norm_out_weight,
            norm_out_bias,
            p_out_weight,
            g_out_weight,
            p_in_bias,
            g_in_bias,
            p_out_bias,
            g_out_bias,
            output,
            wsb.data_ptr(),  # the entry takes the workspaces as pointers: their addresses under tvm-ffi
            wsf.data_ptr(),
            float(eps),
            a.grids["proj"][0],
            a.grids["con"][0],
            a.grids["out"][0],
            a.routes["proj"],
            a.routes["con"],
            a.routes["out"],
        )
