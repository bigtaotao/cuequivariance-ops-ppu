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


from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32
from cuda.bindings.driver import CUstream

from .catalog import plan_of
from .geometry import PlaneGeometry
from .instances import build
from .problem import ForwardKey
from .schema import abi
from .schema.enums import StoreMode
from .schema.resources import SM107


def _fake(dtype, shape, leading_dim=-1, div=8):
    """Fake tensor with 64-bit dynamic strides (except the unit-stride mode)."""
    if leading_dim < 0:
        leading_dim += len(shape)
    stride = tuple(
        1 if i == leading_dim else cute.sym_int64(divisibility=div)
        for i in range(len(shape))
    )
    return cute.runtime.make_fake_tensor(
        dtype, shape, stride=stride, assumed_align=div * dtype.width // 8
    )


@dataclass(frozen=True)
class ForwardArgs:
    """The forward entry's arguments: the caller's 15 tensors and eps (`bind` adds the workspace, the admitted grids and
    routes, `launch` the stream); `fake(key, stream)` is the one owner of the dynamic-leaf declaration and
    `runtime(name, tensor)` its twin for the caller's tensors: the CuTe ABI passes a tensor as its pointer plus the
    values of the dimensions the compiled entry declared dynamic, so a runtime tensor must be marked dynamic in exactly
    those positions (`check_abi`); an unmarked one passes the pointer alone and the entry reads its strides from
    nothing."""

    x: object
    mask: object
    norm_in_weight: object
    norm_in_bias: object
    p_in_weight: object
    g_in_weight: object
    norm_out_weight: object
    norm_out_bias: object
    p_out_weight: object
    g_out_weight: object
    p_in_bias: object
    g_in_bias: object
    p_out_bias: object
    g_out_bias: object
    out: object
    eps: float

    NAMES = (
        abi.TENSOR_NAMES
        + (  # the entry's arguments in declaration order: the ABI's tensors, then the scalars
            "eps",
            "g_proj",
            "g_con",
            "g_out",
            "route_proj",
            "route_con",
            "route_out",
            "stream",
        )
    )
    TENSOR_NAMES = abi.RUNTIME_TENSOR_NAMES
    ALIGN = abi.ALIGN  # assumed alignment (bytes) of the runtime tensors; every other tensor DEFAULT_ALIGN
    DEFAULT_ALIGN = abi.DEFAULT_ALIGN
    GRID_PLACEHOLDER = (
        1  # the grids are dynamic Int32 leaves: any value declares them at compile time
    )
    ROUTE_PLACEHOLDER = (
        0  # the admitted candidate indices, dynamic Int32 leaves as well
    )

    MATRIX_NAMES = abi.WEIGHT_MATRICES
    WORKSPACE_NAMES = abi.WORKSPACE_NAMES

    def tensors(self):
        return [getattr(self, n) for n in self.TENSOR_NAMES]

    @classmethod
    def runtime(cls, name, tensor):
        """The caller's tensor as the CuTe-ABI argument the entry compiled for: marked dynamic in the positions of
        `fake` (x / out: the three leading extents and the two outer strides, the channel extent and the unit stride
        static; mask: all extents, two strides; a weight matrix: both extents and the row stride; a vector: static),
        or, for a workspace, its pointer alone (the
        entry addresses the flat buffer through its views; an ABI extent is 32-bit and would bound the buffer)."""
        t = cute.runtime.from_dlpack(
            tensor, assumed_align=cls.ALIGN.get(name, cls.DEFAULT_ALIGN)
        )
        if name in ("x", "out"):
            for mode in range(3):
                t = t.mark_compact_shape_dynamic(mode, stride_order=(0, 1, 2, 3))
        elif name == "mask":
            t = t.mark_layout_dynamic(leading_dim=2)
        elif name in cls.MATRIX_NAMES:
            t = t.mark_layout_dynamic(leading_dim=1)
        elif name in cls.WORKSPACE_NAMES:
            return cute.runtime.make_ptr(
                t.element_type,
                t.data_ptr,
                cute.AddressSpace.gmem,
                assumed_align=cls.ALIGN.get(name, cls.DEFAULT_ALIGN),
            )
        return t

    @staticmethod
    def abi_pattern(tensor):
        """(shape, stride) of a declaration as the ABI sees it: a static value, or "?" for a dynamic one (its
        divisibility and width annotations dropped) -- from the fake's symbolic layout, from a runtime tensor's type;
        None for a pointer declaration (no layout)."""
        if isinstance(tensor, cute.Pointer):
            return None
        if hasattr(
            tensor, "load_dltensor"
        ):  # a runtime tensor: its DLPack wrapper's type, "... o (shape):(stride)"
            tensor.load_dltensor()
            layout = tensor._dltensor_wrapper.str.rsplit(" o ", 1)[1]
            shape, stride = layout.split("):(")
            token = lambda e: "?" if e.strip().startswith("?") else e.strip()
            return (
                tuple(token(e) for e in shape.lstrip("(").split(",")),
                tuple(token(e) for e in stride.rstrip(")").split(",")),
            )
        token = lambda e: str(e) if isinstance(e, int) else "?"
        return tuple(token(e) for e in tensor.shape), tuple(
            token(e) for e in tensor.stride
        )

    @classmethod
    def check_abi(cls, name, runtime_tensor, fake):
        """`runtime_tensor` is passed as `fake` was compiled: the same ABI pattern and the same element type; for a
        pointer declaration, a pointer of the same element type and address space."""
        if isinstance(fake, cute.Pointer):
            if not isinstance(runtime_tensor, cute.Pointer):
                raise ValueError(f"{name}: expected a pointer argument, got a tensor")
            if (
                runtime_tensor.dtype is not fake.dtype
                or runtime_tensor.memspace != fake.memspace
            ):
                raise ValueError(
                    f"{name}: pointer {runtime_tensor.dtype} {runtime_tensor.memspace} differs from the compiled "
                    f"{fake.dtype} {fake.memspace}"
                )
            return
        got, want = cls.abi_pattern(runtime_tensor), cls.abi_pattern(fake)
        if got != want:
            raise ValueError(
                f"{name}: ABI pattern (shape, stride) {got} differs from the compiled {want}"
            )
        if runtime_tensor.element_type is not fake.element_type:
            raise ValueError(
                f"{name}: element type {runtime_tensor.element_type} differs from the compiled {fake.element_type}"
            )

    @staticmethod
    def fake(key, stream):
        C, D = key.C, key.D
        b, n = cute.sym_int(), cute.sym_int()
        s64 = lambda: cute.sym_int64(divisibility=8)
        matrix = (
            lambda: cute.runtime.make_fake_tensor(  # dynamic extents, an 8-aligned dynamic row stride
                BFloat16,
                (cute.sym_int(), cute.sym_int()),
                stride=(s64(), 1),
                assumed_align=16,
            )
        )
        fx = cute.runtime.make_fake_tensor(
            BFloat16, (b, n, n, C), stride=(s64(), s64(), C, 1), assumed_align=16
        )
        fo = cute.runtime.make_fake_tensor(
            BFloat16, (b, n, n, C), stride=(s64(), s64(), C, 1), assumed_align=16
        )
        fm = cute.runtime.make_fake_tensor(
            BFloat16,
            (b, n, n),
            stride=(cute.sym_int64(), cute.sym_int64(), 1),
            assumed_align=2,
        )
        v = lambda k: _fake(BFloat16, (k,))
        fws = cute.runtime.make_ptr(  # the workspaces: pointers, no extent (an ABI extent is 32-bit)
            BFloat16, 0, cute.AddressSpace.gmem, assumed_align=16
        )
        fwf = cute.runtime.make_ptr(
            Float32, 0, cute.AddressSpace.gmem, assumed_align=16
        )
        g = Int32(ForwardArgs.GRID_PLACEHOLDER)
        r = Int32(ForwardArgs.ROUTE_PLACEHOLDER)
        return [
            fx,
            fm,
            v(C),
            v(C),
            matrix(),
            matrix(),
            v(D),
            v(D),
            matrix(),
            matrix(),
            v(2 * D),
            v(2 * D),
            v(C),
            v(C),
            fo,
            fws,
            fwf,
            Float32(1e-5),
            g,
            g,
            g,
            r,
            r,
            r,
            stream,
        ]


# ---------------------------------------------------------------------------
# Whole layer as ONE compiled host function: four PDL-chained launches, all scratch
# views carved from two flat buffers (bf16, fp32) -> one Python call per layer.
#   wsb (bf16) = [ Wcat (R x C) | Wgo' (C x C) | Wpo' (C x D) | a/b planes T | prod ]
#     T[h, b, d] : N x Np rows (Np = N rounded up to the key's pitch alignment: 8 for TMA_BOX keys, 64 = 128 B rows
#                  for DIRECT keys -- PlaneGeometry.pitch_align, the workspace model's twin)
#     prod[b, d] : flat N*N plane, plane stride NNp (NN rounded up to 8)
#   wsf (fp32) = [ uv | rstd(x) per position ]
# ---------------------------------------------------------------------------
STAGE_NAMES = abi.STAGE_NAMES


class Pipeline:
    def __init__(
        self,
        C,
        D,
        has_bias,
        outgoing,
        con_two_cta,
        con_nt,
        tma_store,
        has_v_in,
        has_v_out,
    ):
        # the legacy 9-tuple constructor; the plan is resolved for the device of record (the compile set does not
        # depend on sm_count, the run-time grids come from the device)
        self._init(
            plan_of(
                ForwardKey.from_legacy_tuple(
                    (
                        C,
                        D,
                        has_bias,
                        outgoing,
                        con_two_cta,
                        con_nt,
                        tma_store,
                        has_v_in,
                        has_v_out,
                    )
                ),
            ),
            frozenset(STAGE_NAMES),
        )

    @classmethod
    def from_plan(cls, plan, stages):
        """The entry over a resolved plan launching `stages` only (the forward = all four; a standalone stage entry = one)."""
        self = cls.__new__(cls)
        self._init(plan, frozenset(stages))
        return self

    def _init(self, plan, stages):
        assert stages and stages <= frozenset(STAGE_NAMES), stages
        self.key, self.plan, self.stages = plan.key, plan, stages
        instances = build(self.plan)
        self.fold, self.proj, self.con, self.out = (
            instances.fold,
            instances.proj,
            instances.con,
            instances.out,
        )

    @property
    def C(self):
        return self.key.C

    @property
    def D(self):
        return self.key.D

    @property
    def R(self):
        return self.plan.geometry.R

    @property
    def W(self):
        return self.plan.geometry.W

    @property
    def uvl(self):
        return self.plan.geometry.uvl

    @property
    def NTo(self):
        return self.plan.geometry.NTo

    @property
    def outgoing(self):
        return self.key.outgoing

    @property
    def tma_store(self):
        return self.key.store_mode is StoreMode.TMA_BOX

    @staticmethod
    def _weight(w, rows, cols):
        # the fold kernel's view of a weight argument: the static (rows, cols) shape over the caller's 8-aligned row stride
        return cute.make_tensor(
            w.iterator,
            cute.make_layout(
                (rows, cols), stride=(cute.assume(w.stride[0], divby=8), 1)
            ),
        )

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        mask: cute.Tensor,
        niw: cute.Tensor,
        nib: cute.Tensor,
        piw: cute.Tensor,
        giw: cute.Tensor,
        now: cute.Tensor,
        nob: cute.Tensor,
        pow_: cute.Tensor,
        gow: cute.Tensor,
        pib: cute.Tensor,
        gib: cute.Tensor,
        pob: cute.Tensor,
        gob: cute.Tensor,
        out: cute.Tensor,
        wsb: cute.Pointer,
        wsf: cute.Pointer,
        eps: Float32,
        g_proj: Int32,
        g_con: Int32,
        g_out: Int32,
        route_proj: Int32,
        route_con: Int32,
        route_out: Int32,
        stream: CUstream,
    ):
        C, D, R = self.C, self.D, self.R
        Bn = x.shape[0]
        N = x.shape[1]
        NN = N * N
        PA = PlaneGeometry.pitch_align(
            self.tma_store
        )  # the T-plane row pitch rule (the workspace model's twin)
        Np = (N + PA - 1) // PA * PA
        NNp = (NN + 7) // 8 * 8
        L = Bn * D
        N64 = cutlass.Int64(N)
        Np64 = cutlass.Int64(Np)
        NNp64 = cutlass.Int64(NNp)
        plane = N64 * Np64  # elements of one a/b plane
        x3 = cute.make_tensor(
            x.iterator,
            cute.make_layout((NN, C, Bn), stride=(C, 1, cutlass.Int64(NN) * C)),
        )
        o3 = cute.make_tensor(
            out.iterator,
            cute.make_layout((NN, C, Bn), stride=(C, 1, cutlass.Int64(NN) * C)),
        )
        m2 = cute.make_tensor(mask.iterator, cute.make_layout((NN, Bn), stride=(1, NN)))
        wb = wsb
        wcat = cute.make_tensor(wb, cute.make_layout((R, C), stride=(C, 1)))
        wgo = cute.make_tensor(wb + R * C, cute.make_layout((C, C), stride=(C, 1)))
        wpo = cute.make_tensor(
            wb + (R * C + C * C), cute.make_layout((C, D), stride=(D, 1))
        )
        tb = wb + self.W
        t_off = cute.assume(cutlass.Int64(L) * plane, divby=8)
        p_off = cute.assume(cutlass.Int64(2 * L) * plane, divby=8)
        uv = cute.make_tensor(wsf, cute.make_layout((self.uvl,)))
        rs = cute.make_tensor(wsf + self.uvl, cute.make_layout((Bn * NN,)))
        # a/b planes as the projection's store target: flat (d, r, h*B + b) for TMA when the
        # rows are unpadded (N % 8 == 0), else (d, j, i, h*B + b) for direct stores over the 128 B-aligned pitch Np
        T3 = cute.make_tensor(
            tb,
            cute.make_layout(
                (D, NN, 2 * Bn), stride=(plane, 1, cutlass.Int64(D) * plane)
            ),
        )
        T4 = cute.make_tensor(
            tb,
            cute.make_layout(
                (D, N, N, 2 * Bn), stride=(plane, 1, Np64, cutlass.Int64(D) * plane)
            ),
        )
        if cutlass.const_expr(self.outgoing):
            lay = cute.make_layout(
                (N, N, L), stride=(Np64, 1, plane)
            )  # (i|j, k, l), K-major
        else:
            lay = cute.make_layout(
                (N, N, L), stride=(1, Np64, plane)
            )  # (i|j, k, l), MN-major
        mA = cute.make_tensor(tb, lay)
        mB = cute.make_tensor(tb + t_off, lay)
        pb = tb + p_off
        if cutlass.const_expr(self.tma_store):
            mP = cute.make_tensor(
                pb, cute.make_layout((N, N, L), stride=(N64, 1, NNp64))
            )
        else:
            mP = cute.make_tensor(pb, cute.make_layout((cutlass.Int64(L) * NNp64,)))
        prodA = cute.make_tensor(
            pb,
            cute.make_layout((NN, D, Bn), stride=(1, NNp64, cutlass.Int64(D) * NNp64)),
        )

        if cutlass.const_expr("fold" in self.stages):
            self.fold(
                self._weight(piw, 2 * D, C),
                self._weight(giw, 2 * D, C),
                self._weight(gow, C, C),
                self._weight(pow_, C, D),
                niw,
                nib,
                now,
                nob,
                pib,
                gib,
                gob,
                pob,
                wcat,
                wgo,
                wpo,
                uv,
                stream,
            )
        # the admitted candidate per stage (`admission.admit_plan`: routes and grids evaluated once on the host; the grids
        # already carry the packed rows' cap); written for MAX_CANDIDATES = 3
        if cutlass.const_expr("proj" in self.stages):
            # a row writing the gate plane into the output tensor takes the output view (its row's fact)
            if cutlass.const_expr(len(self.proj) == 1):
                if cutlass.const_expr(self.proj[0].row.writes_output):
                    self.proj[0](x3, wcat, uv, rs, m2, T3, T4, o3, eps, g_proj, stream)
                else:
                    self.proj[0](x3, wcat, uv, rs, m2, T3, T4, eps, g_proj, stream)
            else:
                if route_proj == 0:
                    if cutlass.const_expr(self.proj[0].row.writes_output):
                        self.proj[0](
                            x3, wcat, uv, rs, m2, T3, T4, o3, eps, g_proj, stream
                        )
                    else:
                        self.proj[0](x3, wcat, uv, rs, m2, T3, T4, eps, g_proj, stream)
                if route_proj == 1:
                    if cutlass.const_expr(self.proj[1].row.writes_output):
                        self.proj[1](
                            x3, wcat, uv, rs, m2, T3, T4, o3, eps, g_proj, stream
                        )
                    else:
                        self.proj[1](x3, wcat, uv, rs, m2, T3, T4, eps, g_proj, stream)
                if cutlass.const_expr(len(self.proj) > 2):
                    if route_proj == 2:
                        if cutlass.const_expr(self.proj[2].row.writes_output):
                            self.proj[2](
                                x3, wcat, uv, rs, m2, T3, T4, o3, eps, g_proj, stream
                            )
                        else:
                            self.proj[2](
                                x3, wcat, uv, rs, m2, T3, T4, eps, g_proj, stream
                            )
        if cutlass.const_expr("con" in self.stages):
            if cutlass.const_expr(len(self.con) == 1):
                self.con[0](mA, mB, mP, N, NNp, g_con, stream)
            else:
                if route_con == 0:
                    self.con[0](mA, mB, mP, N, NNp, g_con, stream)
                if route_con == 1:
                    self.con[1](mA, mB, mP, N, NNp, g_con, stream)
                if cutlass.const_expr(len(self.con) > 2):
                    if route_con == 2:
                        self.con[2](mA, mB, mP, N, NNp, g_con, stream)
        if cutlass.const_expr("out" in self.stages):
            if cutlass.const_expr(len(self.out) == 1):
                self.out[0](prodA, wpo, x3, wgo, uv, rs, o3, eps, NN, g_out, stream)
            else:
                if route_out == 0:
                    self.out[0](prodA, wpo, x3, wgo, uv, rs, o3, eps, NN, g_out, stream)
                if route_out == 1:
                    self.out[1](prodA, wpo, x3, wgo, uv, rs, o3, eps, NN, g_out, stream)
                if cutlass.const_expr(len(self.out) > 2):
                    if route_out == 2:
                        self.out[2](
                            prodA, wpo, x3, wgo, uv, rs, o3, eps, NN, g_out, stream
                        )
