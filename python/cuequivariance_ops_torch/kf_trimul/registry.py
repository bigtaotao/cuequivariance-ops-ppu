# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""Which frozen Kernel Factory TriMul export runs on which GPU and mode.

One slot per (compute capability, mode), holding one ``Kernel`` or None, plus
optional named sub-slots ``(capability, mode, name)`` for further kernels of the
same slot (each with its own cells in ``shapes.SLOT_CELLS``, disjoint from the
others'; the router runs the kernel that owns the exact cell). The SM90 inference
slot holds nine kernels (main, ``baker``, ``v21_cd``, ``zhifan_c128`` and the five
``gen_*`` generalists, which serve regions); the
training slots hold only two-op sub-slots and no main kernel. GPUs of one
capability share their slot: H100 and H200 are the same SM90 die and run the same
export. Per-GPU differences are the memory bound in ``shapes`` (keyed on device
memory) and the product lists ``shapes.SUPPORTED_PRODUCTS`` /
``shapes.PRODUCT_DENYLIST`` (keyed on the exact device name). A slot all of whose
entries (main and sub-slots) are empty means that GPU and mode keep the existing
cuEq route, whatever ``CUEQ_TRIMUL_KF_CAMPAIGN`` says; emptying only the main entry
leaves the sub-slots' cells on KF. With every slot empty the public op behaves
exactly as it does without this package.

Adding a kernel: put its ``entry`` module in ``kf_trimul/<package>/`` (with an
``__init__.py`` carrying the license header), then fill one slot below with a
``Kernel`` naming its KF provenance: full campaign id, full kernel (solution)
id and round, the same three ids the MR title/description must carry. See
``ci/performance/KF_TRIMUL_EXPERIMENT.md``.

Backends (``Kernel.backend``) say what the entry needs at run time:

* ``"cubin"``: prepackaged images embedded in the cuEq extension (the shipped
  form; no Python JIT dependency). The entry must define ``available() -> bool``
  (image present for this SM and extension loaded); False declines in auto mode.
* ``"cute_dsl"``: the frozen KF export run through its CuTe DSL JIT (development
  and CI campaign branches). Needs ``RUNTIME_PINS`` (not a dependency of the
  published package: shipped kernels are cubins); ``available()`` is optional.
* ``"prebuilt"``: hand-written CUDA compiled into the cuEq extension at wheel build
  (no JIT, no toolkit at run time); ``available()`` required.
* ``"nvcc"``: CUDA C++ sources built with nvcc on first use (development only).

Entry ABI (destination passing, as KF emits it), whatever the backend:

* inference: ``run(x, mask, <8 parameters>, <4 biases>, outgoing, has_bias, eps, output)``
* training, ``abi="fused"``: ``run(x, mask, <8 parameters>, <4 biases>, outgoing,
  has_bias, eps, grad_output, output, grad_x, <12 parameter and bias grads>)`` (the
  forward of the training route is the slot's inference kernel; the backward
  recomputes it);
* training, ``abi="two_op"`` (``kf_trimul.two_op``): ``forward(x, mask, <8
  parameters>, <4 biases>, outgoing, has_bias, eps, output=None) -> (output, saved)``
  and ``backward(grad_output, saved, outgoing, has_bias, eps, grads=None) -> 13
  grads`` (plus the same DPS ``run`` as fused, = forward then backward), and a
  generated ``saved_layout.py`` next to the entry. The kernel owns the whole op of
  its training cells; no inference kernel is involved.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import re
import sys
import time
from dataclasses import dataclass
from functools import lru_cache

import torch

from cuequivariance_ops_torch.utils import get_cuda_device_capability

from . import aot_host
from .shapes import INFERENCE, MODES, TRAINING, cell_slot, serves_points

_LOGGER = logging.getLogger(__name__)

ARCHITECTURES = {(9, 0): "sm90", (10, 0): "sm100", (10, 3): "sm103", (12, 0): "sm120"}
RUNTIME_MODULES = ("cutlass", "tvm_ffi")
# The CuTe DSL JIT runtime of a "cute_dsl" kernel (dev / CI campaign branches): the version
# KF evaluated the exports with (ci/run-gpu-tests.sh installs the same pins). Not the
# cubin generator's pin: the shipped "cubin" kernels are built with kf_aot/generate.py's
# TOOLCHAIN (nvidia-cutlass-dsl[cu13]==4.7.1) and need no DSL at run time.
RUNTIME_PINS = ("nvidia-cutlass-dsl[cu13]==4.7.0", "apache-tvm-ffi==0.1.14.post0")


# "nvcc": CUDA C++ sources built with nvcc on first use (development only, needs a CUDA
# toolkit at run time; no registered kernel uses it). "prebuilt": hand-written CUDA
# compiled into the cuEq extension at wheel build (the AVO kernel on the SM90 inference
# sub-slot zhifan_c128: cpp/trimul_cutedsl/zhifan_sm90/), no JIT, no toolkit at run time.
# Both need an entry ``available()``.
BACKENDS = ("cubin", "cute_dsl", "nvcc", "prebuilt")
# Training ABIs: "fused" (one fused forward + backward export run as the backward of
# the training route, whose forward is the inference kernel) and "two_op" (the
# export's own forward saves activations, its backward consumes them).
ABIS = ("fused", "two_op")
_CAMPAIGN_ID = re.compile(r"^[0-9a-z]{26}$")  # KF campaign ids are 26 characters
_KERNEL_ID = re.compile(r"^[0-9a-f]{64}$")  # KF candidate ids are SHA-256 hex


@dataclass(frozen=True)
class Kernel:
    # Subpackage of kf_trimul holding the entry module, e.g. "sm90_inference".
    package: str
    # Module with the DPS ``run`` (and, for cubins, ``available``).
    entry: str
    backend: str  # one of BACKENDS
    # Provenance, all required and full-length (never the 8/10-character prefixes):
    campaign_id: str  # KF campaign, e.g. "y4vmnq3g9d0c9cypgz5q5cd51g"
    kernel_id: str  # KF candidate / solution SHA-256
    round: int  # KF round that produced the kernel
    variant: str  # human-readable label used in errors and CI logs
    # Training only: False when the kernel accumulates gradients in a
    # nondeterministic order (run-to-run spread). Recorded provenance: the public
    # route does not consult it per kernel; under
    # torch.use_deterministic_algorithms(True) EVERY KF training call declines and the
    # existing route runs (training_route.admits). Forward outputs must always be
    # deterministic.
    deterministic_grads: bool = True
    # Training kernels: "fused" or "two_op" (ABIS; see the module docstring).
    # Inference kernels keep the default.
    abi: str = "fused"

    def __post_init__(self):
        if self.backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, got {self.backend!r}")
        if self.abi not in ABIS:
            raise ValueError(f"abi must be one of {ABIS}, got {self.abi!r}")
        if not _CAMPAIGN_ID.match(self.campaign_id):
            raise ValueError(
                f"campaign_id must be the full KF id: {self.campaign_id!r}"
            )
        if not _KERNEL_ID.match(self.kernel_id):
            raise ValueError(f"kernel_id must be the full SHA-256: {self.kernel_id!r}")
        if not (isinstance(self.round, int) and self.round >= 1):
            raise ValueError(f"round must be a positive int: {self.round!r}")

    @property
    def module(self) -> str:
        return f"{__package__}.{self.package}.{self.entry}"

    def provenance(self) -> dict:
        return dict(
            campaign_id=self.campaign_id,
            kernel_id=self.kernel_id,
            round=self.round,
            variant=self.variant,
            backend=self.backend,
            abi=self.abi,
            deterministic_grads=self.deterministic_grads,
            module=self.module,
        )


# The slots: every slot starts empty (the existing cuEq route); one statement per
# filled slot or sub-slot below. Deleting a statement (with its kf_trimul/<slot>/
# package and its shapes.SLOT_CELLS entry) removes that kernel's cells; the slot is
# empty only once its main entry and every sub-slot entry are gone.
KERNELS: dict[tuple, Kernel | None] = {
    (a, m): None for a in ARCHITECTURES for m in MODES
}
# Prebuilt cubins (cpp/trimul_cutedsl/kf_trimul_sm90_inference/, generated from
# generation_inputs/kf_trimul_sm90_inference/, the frozen multi-module export).
KERNELS[((9, 0), INFERENCE)] = Kernel(
    package="sm90_inference",
    entry="host",
    backend="cubin",
    campaign_id="6tf8jzpesd6sk70y9fv610p2fg",
    kernel_id="b79da2fe4ef4ebcd4aec1374e9d16ca770438e0b4bcaf8918c38381b6b76e96c",
    round=1,
    variant="sm90 inference C=D (gate-v2 pilot, campaign 6tf8jzpe)",
)
# Prebuilt cubins (cpp/trimul_cutedsl/kf_trimul_sm100_inference/, generated from
# generation_inputs/kf_trimul_sm100_inference/kernel.py, the frozen export).
KERNELS[((10, 0), INFERENCE)] = Kernel(
    package="sm100_inference",
    entry="host",
    backend="cubin",
    campaign_id="2xg88kdqa53yv4b6serdv2j8bw",
    kernel_id="496b7923d8fcedd09940e4adb186253e448a32b44816b6d50d17a4b14dc8485e",
    round=2,
    variant="sm100 inference (campaign 2xg88kdq)",
)
# Prebuilt cubins (cpp/trimul_cutedsl/kf_trimul_sm120_inference/, generated from
# generation_inputs/kf_trimul_sm120_inference/, the frozen multi-module export).
# Its FusedSmall images synchronise 2 x 188 CTAs with software grid barriers and assume
# exclusive use of the GPU: under MPS sharing without SM partitions they can hang.
KERNELS[((12, 0), INFERENCE)] = Kernel(
    package="sm120_inference",
    entry="host",
    backend="cubin",
    campaign_id="zkfardrpr51hqap1d0ww14b5dm",
    kernel_id="01e5b5714d4c274b56639bb2f4309999a009fa1346d461596e8a265b255e2920",
    round=8,
    variant="sm120 inference (campaign zkfardrp)",
)
# Prebuilt cubins (cpp/trimul_cutedsl/kf_trimul_sm90_inference_baker/, generated from
# generation_inputs/kf_trimul_sm90_inference_baker/, the frozen multi-module export).
KERNELS[((9, 0), INFERENCE, "baker")] = Kernel(
    package="sm90_inference_baker",
    entry="host",
    backend="cubin",
    campaign_id="x42rxyvxj56nx8sp8tx0sjm5hm",
    kernel_id="614ef06096311fecd2726f53f43ddaee0695b6fad50028eae62a4159552c3637",
    round=1,
    variant="sm90 inference Baker 384/256 (gate-v2 pilot, campaign x42rxyvx)",
)
# The AVO TriMul kernel (NOT a Kernel Factory export): the SM90 std KF kernel's
# C = D = 128 path races (shapes.SLOT_CELLS evidence), so this kernel owns the C = D =
# 128 inference cells. Provenance placeholder: campaign_id is a sentinel (no KF
# campaign exists); kernel_id = sha256 of the upstream entry.py + kernels.cu +
# contraction.cu at commit 834bf1d6d9f96daa665edd46c586c8466f9b21de (kernels/ours,
# "integrated v11"); round 1. Built ahead of time (entry "aot", backend "prebuilt"):
# the kernel code compiled into the extension for sm_90a.
KERNELS[((9, 0), INFERENCE, "zhifan_c128")] = Kernel(
    package="sm90_inference_zhifan",
    entry="aot",
    backend="prebuilt",
    campaign_id="zhifanavo834bf1d6nonkf0000",
    kernel_id="2614eef633cb6a82934e20e950d980a51f33386f252b5cfe73088484d65e2cc4",
    round=1,
    variant="sm90 inference C=D=128: AVO TriMul (upstream 834bf1d6, not a KF export), prebuilt sm_90a",
)
# Prebuilt cubins (cpp/trimul_cutedsl/kf_trimul_sm100_inference_v21_cd/, generated from
# generation_inputs/kf_trimul_sm100_inference_v21_cd/kernel.py, the frozen export).
KERNELS[((10, 0), INFERENCE, "v21_cd")] = Kernel(
    package="sm100_inference_v21_cd",
    entry="host",
    backend="cubin",
    campaign_id="h15dv1s9yd0d1dky3xszbb769r",
    kernel_id="4d957a5013b85355214db666dba4d716238c8d4907eb64af6bcfe9f015f93664",
    round=3,
    variant="sm100 inference (campaign h15dv1s9)",
)
# Prebuilt cubins (cpp/trimul_cutedsl/kf_trimul_sm100_inference_v21_baker/, generated from
# generation_inputs/kf_trimul_sm100_inference_v21_baker/kernel.py, the frozen export).
KERNELS[((10, 0), INFERENCE, "v21_baker")] = Kernel(
    package="sm100_inference_v21_baker",
    entry="host",
    backend="cubin",
    campaign_id="5ekayg0ned5xdaa6n0qb56est8",
    kernel_id="4266bf02f4aab9208057a2526a0c1539ab501fe5cb0f78f22eb2b811b4d18c3f",
    round=3,
    variant="sm100 inference (campaign 5ekayg0n)",
)
# Prebuilt cubins (cpp/trimul_cutedsl/kf_trimul_sm90_inference_v21_cd/, generated from
# generation_inputs/kf_trimul_sm90_inference_v21_cd/, the frozen multi-module export).
KERNELS[((9, 0), INFERENCE, "v21_cd")] = Kernel(
    package="sm90_inference_v21_cd",
    entry="host",
    backend="cubin",
    campaign_id="8evrerztr94m38czkmg51ywbxc",
    kernel_id="ea5c0e08b0b4abd8976d9c7ae547a749c47e146c2af9830c2773fa2e8b801364",
    round=1,
    variant="sm90 inference (campaign 8evrerzt)",
)
# H100 v2 generalists (BIO-1364, decisions AD / AF): per-class KF inference kernels for any
# B and N >= 128 below 2^31 elements (B*N^2*max(C, 2D)), both directions, +-bias. They own no
# exact cells; they serve shapes.SLOT_REGIONS and, by an owner-approved swap (2026-11-03,
# shapes.SUPERSEDED), the 0.13 specialists' listed cells of their classes inside those regions
# (the 0.13 kernels and their cubins stay registered for their other cells). Each passed
# the BIO-1364 acceptance check (every compile key + a (B, N) hang grid on H100, 0 hang / error /
# fail). Prebuilt cubins (cpp/trimul_cutedsl/kf_trimul_sm90_inference_gen_*/, generated from
# generation_inputs/kf_trimul_sm90_inference_gen_*/, the frozen exports).
KERNELS[((9, 0), INFERENCE, "gen_c128d128")] = Kernel(
    package="sm90_inference_gen_c128d128",
    entry="host",
    backend="cubin",
    campaign_id="1j3tg68n2d48k9s9m82w0xjj1m",
    kernel_id="29e086dddecda591b60416e6091341a757ea8f702f53a7f165bf92324f90c22d",
    round=6,
    variant="sm90 inference generalist C=D=128 (H100 bias-race repair, campaign 1j3tg68n)",
)
KERNELS[((9, 0), INFERENCE, "gen_c256d256")] = Kernel(
    package="sm90_inference_gen_c256d256",
    entry="host",
    backend="cubin",
    campaign_id="bzq4npa40x0p9efp9s7bq28yvr",
    kernel_id="3d706702bae84d75dfa8c09fe0922ea668d33f0589a9b21347c23221944cd242",
    round=3,
    variant="sm90 inference generalist C=D=256 (H100 v2 repair, campaign bzq4npa4)",
)
KERNELS[((9, 0), INFERENCE, "gen_c384d256")] = Kernel(
    package="sm90_inference_gen_c384d256",
    entry="host",
    backend="cubin",
    campaign_id="363en9knps65x7w7va24zv32nc",
    kernel_id="51dc63921b2f14df28c50f02e5f0f54bd2cce1f6c5b8954529f3c9a7c8d5a6d7",
    round=3,
    variant="sm90 inference generalist Baker 384/256 (H100 v2 repair, campaign 363en9kn)",
)
KERNELS[((9, 0), INFERENCE, "gen_c384d384")] = Kernel(
    package="sm90_inference_gen_c384d384",
    entry="host",
    backend="cubin",
    campaign_id="hnj2zhrfgd2217vt9mcdnm8628",
    kernel_id="79fe0df63b5dc5065f02f921e6ed99badf1d5a611b01fe0f30319f17463a2590",
    round=2,
    variant="sm90 inference generalist C=D=384 (H100 v2, campaign hnj2zhrf)",
)
KERNELS[((9, 0), INFERENCE, "gen_c512d512")] = Kernel(
    package="sm90_inference_gen_c512d512",
    entry="host",
    backend="cubin",
    campaign_id="y644z8kj9x5674m8771jans8mc",
    kernel_id="4b88c1c10568913f5c55110e7f9c25fdb86d62614ef9102c0d84e1a5747dd0bd",
    round=3,
    variant="sm90 inference generalist C=D=512 (H100 v2, campaign y644z8kj)",
)
# B200 v2 generalists (BIO-1364, Blackwell v2 campaigns 2026-11-05..08): KF inference kernels for
# any B and N >= 128 below 2^31 elements (B*N^2*max(C, 2D)), both directions, +-bias; one per
# class. They own no exact cells; they serve shapes.SLOT_REGIONS (the points of their class no
# 0.13 kernel served; listed cells keep their owner). Prebuilt cubins
# (cpp/trimul_cutedsl/kf_trimul_sm100_inference_gen_*/, generated from
# generation_inputs/kf_trimul_sm100_inference_gen_*/, the frozen exports).
KERNELS[((10, 0), INFERENCE, "gen_c128d128")] = Kernel(
    package="sm100_inference_gen_c128d128",
    entry="host",
    backend="cubin",
    campaign_id="4anfxfwv2s7mz1bt1rdwmj21vc",
    kernel_id="75dd828c8e2a2d72b6600de062ecc0a9a0ffcc2c35f4c9d0afdd8d02529d56d1",
    round=8,
    variant="sm100 inference generalist C=D=128 (B200 v2, campaign 4anfxfwv)",
)
KERNELS[((10, 0), INFERENCE, "gen_c256d256")] = Kernel(
    package="sm100_inference_gen_c256d256",
    entry="host",
    backend="cubin",
    campaign_id="8megjq9q7n0jx9ryb2wfzypxr0",
    kernel_id="441a81f0e21a411162449fa264efb077ff38e23664b0f6b2f5385c1c14d36b1a",
    round=4,
    variant="sm100 inference generalist C=D=256 (B200 v2, campaign 8megjq9q)",
)
KERNELS[((10, 0), INFERENCE, "gen_c384d256")] = Kernel(
    package="sm100_inference_gen_c384d256",
    entry="host",
    backend="cubin",
    campaign_id="kk0206qe850771mz10ky5e05d8",
    kernel_id="d9382cc6ff2aaa08addca29f53940c92f8f858b017e2be1e63a53854c495c956",
    round=2,
    variant="sm100 inference generalist 384/256 (B200 v2, campaign kk0206qe)",
)
KERNELS[((10, 0), INFERENCE, "gen_c384d384")] = Kernel(
    package="sm100_inference_gen_c384d384",
    entry="host",
    backend="cubin",
    campaign_id="zm8w3xfm2x7qn19g2aq17fhqdr",
    kernel_id="c160362db53b1c54a1d7839e52957ecc8cc3bc12e94bf0e50a05c2fffc2d2f9b",
    round=1,
    variant="sm100 inference generalist C=D=384 (B200 v2, campaign zm8w3xfm)",
)
KERNELS[((10, 0), INFERENCE, "gen_c512d512")] = Kernel(
    package="sm100_inference_gen_c512d512",
    entry="host",
    backend="cubin",
    campaign_id="vyx2e1natn1hq6ejh93h2b7jnr",
    kernel_id="94f94a3eac197f0d1b18d8591db2e61fd27708bb0e0ea1e8f62e9522ce8ba924",
    round=4,
    variant="sm100 inference generalist C=D=512 (B200 v2, campaign vyx2e1na)",
)
# RTX PRO 6000 v2 generalists (BIO-1364): as the B200 ones above, on SM 12.0. Prebuilt cubins
# (cpp/trimul_cutedsl/kf_trimul_sm120_inference_gen_*/, generated from
# generation_inputs/kf_trimul_sm120_inference_gen_*/, the frozen exports).
KERNELS[((12, 0), INFERENCE, "gen_c128d128")] = Kernel(
    package="sm120_inference_gen_c128d128",
    entry="host",
    backend="cubin",
    campaign_id="y0j808cr9d7p124r7sp5gxgjfc",
    kernel_id="059a43b474bb591b836e38421bbd4058da2c1824e65a346a1b9eee3b1a9a2b5b",
    round=8,
    variant="sm120 inference generalist C=D=128 (RTX PRO 6000 v2, campaign y0j808cr)",
)
KERNELS[((12, 0), INFERENCE, "gen_c256d256")] = Kernel(
    package="sm120_inference_gen_c256d256",
    entry="host",
    backend="cubin",
    campaign_id="gk7faxz1ax211ar98kse34qsc8",
    kernel_id="a8bc7bc58afde919ab68ff1d7d5657aeeb07dc748fa89e932a814a0dfcfb75cd",
    round=8,
    variant="sm120 inference generalist C=D=256 (RTX PRO 6000 v2, campaign gk7faxz1)",
)
KERNELS[((12, 0), INFERENCE, "gen_c384d256")] = Kernel(
    package="sm120_inference_gen_c384d256",
    entry="host",
    backend="cubin",
    campaign_id="zmvtpws97x1hs3j45a0d5fdb7r",
    kernel_id="1a0798c93bbef85095ede8a35a25c3703145c7e5eafb4cb4036442ffbe26f0a2",
    round=7,
    variant="sm120 inference generalist 384/256 (RTX PRO 6000 v2, campaign zmvtpws9)",
)
KERNELS[((12, 0), INFERENCE, "gen_c384d384")] = Kernel(
    package="sm120_inference_gen_c384d384",
    entry="host",
    backend="cubin",
    campaign_id="e8kxksy9q93qh9045qz1rp05gc",
    kernel_id="fdd77484a74e9b67000605007254fa7a9d357cde615ec75dd0c5112731e4a408",
    round=8,
    variant="sm120 inference generalist C=D=384 (RTX PRO 6000 v2, campaign e8kxksy9)",
)
KERNELS[((12, 0), INFERENCE, "gen_c512d512")] = Kernel(
    package="sm120_inference_gen_c512d512",
    entry="host",
    backend="cubin",
    campaign_id="fmy7ds434h06s7bh2vpwxek1yr",
    kernel_id="18bcf533d1fb12e5238cba1c4903384c2aeb3b936c24363db9a1dc95e3c12e53",
    round=8,
    variant="sm120 inference generalist C=D=512 (RTX PRO 6000 v2, campaign fmy7ds43)",
)
# B300 v2 generalists (BIO-1364): as the B200 ones above, on SM 10.3 (B300 SXM6 AC, 148 SMs; the
# first KF kernels on this architecture). Prebuilt cubins
# (cpp/trimul_cutedsl/kf_trimul_sm103_inference_gen_*/, generated from
# generation_inputs/kf_trimul_sm103_inference_gen_*/, the frozen exports).
KERNELS[((10, 3), INFERENCE, "gen_c128d128")] = Kernel(
    package="sm103_inference_gen_c128d128",
    entry="host",
    backend="cubin",
    campaign_id="13fxaa63v92wn0gsjd4esy5wvr",
    kernel_id="91eacd823c7a99d1e441f6b3852bae02ff75eef329e04d3e8f95a811c1d451b1",
    round=8,
    variant="sm103 inference generalist C=D=128 (B300 v2, campaign 13fxaa63)",
)
KERNELS[((10, 3), INFERENCE, "gen_c256d256")] = Kernel(
    package="sm103_inference_gen_c256d256",
    entry="host",
    backend="cubin",
    campaign_id="v1nek0a7cd5vz10tt9jcc837dc",
    kernel_id="23b68aa51f4b30588f97c35c5cf5751b561afff73e966540e992fd4fa01931cc",
    round=8,
    variant="sm103 inference generalist C=D=256 (B300 v2, campaign v1nek0a7)",
)
KERNELS[((10, 3), INFERENCE, "gen_c384d256")] = Kernel(
    package="sm103_inference_gen_c384d256",
    entry="host",
    backend="cubin",
    campaign_id="1ck66tkggh4kb3fez3e9mj6tyw",
    kernel_id="03f6dca8cadeff2fc484f30711862e6741594da1901c750b95e8360211543ed5",
    round=8,
    variant="sm103 inference generalist 384/256 (B300 v2, campaign 1ck66tkg)",
)
KERNELS[((10, 3), INFERENCE, "gen_c384d384")] = Kernel(
    package="sm103_inference_gen_c384d384",
    entry="host",
    backend="cubin",
    campaign_id="hgypn6hc7n3mnb2pmvgy1q157c",
    kernel_id="75d9e3e4c50f8d3a630e93ac4d798cc7a8b9eb2eeb61c4dd0657b26c20f92652",
    round=8,
    variant="sm103 inference generalist C=D=384 (B300 v2, campaign hgypn6hc)",
)
KERNELS[((10, 3), INFERENCE, "gen_c512d512")] = Kernel(
    package="sm103_inference_gen_c512d512",
    entry="host",
    backend="cubin",
    campaign_id="t4fx7c6z0n3qh12cn5y5hmyxar",
    kernel_id="b4b4b07a1d6f40cf28a565776d7f04d718041bd73c6f651ec911b1ca82d25fd8",
    round=7,
    variant="sm103 inference generalist C=D=512 (B300 v2, campaign t4fx7c6z)",
)
# Two-op training kernel (kf_trimul.two_op): owns the WHOLE op (forward and backward)
# of its training cells, saving activations like cuEq 0.12; admitted only on SM90
# training cells no other kernel covers (ADD rule). The fused kernel above keeps its
# cells. Memory bar: peak at or below compiled PyTorch's (2026-10-04).
# Prebuilt cubins (cpp/trimul_cutedsl/kf_trimul_sm90_training_twoop_cd/, generated from
# generation_inputs/kf_trimul_sm90_training_twoop_cd/, the frozen multi-module export).
KERNELS[((9, 0), TRAINING, "twoop_cd")] = Kernel(
    package="sm90_training_twoop_cd",
    entry="host",
    backend="cubin",
    campaign_id="ycrtxje9kh2wv2b13bb2wd1yn0",
    kernel_id="ef9fa80f37d31165407f0cd1358a7e8225653afb6355040b40c773e7ac0eb63c",
    round=3,
    variant="sm90 training C=D two-op (campaign ycrtxje9)",
    # deterministic_grads stays True (recorded provenance; the route does not read it:
    # deterministic mode declines all KF training): the LayerNorm / bias gradients
    # accumulate in fp64 (cross-CTA atomics) before the bf16 Finalize; every gradient was
    # run-to-run bitwise in every repeat on H100 (JIT and cubin, 36 cells x 2 directions
    # x 2 inputs)
    abi="two_op",
)
# Prebuilt cubins (cpp/trimul_cutedsl/kf_trimul_sm90_training_twoop_baker/, generated
# from generation_inputs/kf_trimul_sm90_training_twoop_baker/, the frozen export).
# Its backward's tribf tiles spin on counters across 132 persistent CTAs and assume
# exclusive use of the GPU: under MPS sharing without SM partitions they can hang.
KERNELS[((9, 0), TRAINING, "twoop_baker")] = Kernel(
    package="sm90_training_twoop_baker",
    entry="host",
    backend="cubin",
    campaign_id="4154sddwn132bda4ykjwez4z4m",
    kernel_id="4638fde1576c8f5c7528de132ad712170a64c0a67b2796978e34cf8ded0c6901",
    round=6,
    variant="sm90 training Baker 384/256 two-op (campaign 4154sddw)",
    deterministic_grads=False,  # fp32 atomics accumulate the LayerNorm grads
    abi="two_op",
)
# Prebuilt cubins (cpp/trimul_cutedsl/kf_trimul_sm120_inference_v21_cd/, generated from
# generation_inputs/kf_trimul_sm120_inference_v21_cd/, the frozen multi-module export).
KERNELS[((12, 0), INFERENCE, "v21_cd")] = Kernel(
    package="sm120_inference_v21_cd",
    entry="host",
    backend="cubin",
    campaign_id="3te3weym8n1nv81dpt9t68bnjr",
    kernel_id="c97e01df350c0c5963b8b0b7b5635c2029eb6736dc48695b33365de3d1720416",
    round=10,
    variant="sm120 inference C=D (KF v2.1 campaign 3te3weym, REVIEW)",
)
# Prebuilt cubins (cpp/trimul_cutedsl/kf_trimul_sm100_training_twoop_cd/, generated from
# generation_inputs/kf_trimul_sm100_training_twoop_cd/, the frozen export).
KERNELS[((10, 0), TRAINING, "twoop_cd")] = Kernel(
    package="sm100_training_twoop_cd",
    entry="host",
    backend="cubin",
    campaign_id="khgb3b22v17fxfwcw9nh42w0c8",
    kernel_id="0b680845fda6d07e03f69abe96d79609a769dc538d81987566e32cb331bdd960",
    round=8,
    variant="sm100 training C=D two-op (campaign khgb3b22)",
    deterministic_grads=False,  # fp32 atomics accumulate column-sum gradients
    abi="two_op",
)
# Prebuilt cubins (cpp/trimul_cutedsl/kf_trimul_sm100_training_twoop_baker/, generated from
# generation_inputs/kf_trimul_sm100_training_twoop_baker/, the frozen export).
KERNELS[((10, 0), TRAINING, "twoop_baker")] = Kernel(
    package="sm100_training_twoop_baker",
    entry="host",
    backend="cubin",
    campaign_id="awkvmrq7jn71kceextzdd4qddc",
    kernel_id="fcaef8c1a32d84da0d06bfb41de4558d566a3eb26a9bf79de5b610e89db06a7f",
    round=8,
    variant="sm100 training Baker 384/256 two-op (campaign awkvmrq7)",
    deterministic_grads=False,  # fp32 atomics accumulate column-sum gradients
    abi="two_op",
)
# --- end of slots (tools/kf_trimul/add_kernel.py inserts above this line)
# Every (capability, mode) slot exists; extra keys (capability, mode, name) are named
# sub-slots: a second kernel of that slot, owning its own (disjoint) cells.
assert {(a, m) for a in ARCHITECTURES for m in MODES} <= set(KERNELS)
assert all(
    len(k) == 2 or (len(k) == 3 and k[:2] in KERNELS and isinstance(k[2], str))
    for k in KERNELS
), sorted(KERNELS, key=str)
# Two-op kernels are training kernels.
assert all(
    kernel is None or kernel.abi == "fused" or key[1] == TRAINING
    for key, kernel in KERNELS.items()
), "abi='two_op' is a training ABI"


def _importable(name: str) -> bool:
    # a meta-path finder that blocks the module (CI's no-DSL cubin stage) raises
    # ImportError from find_spec itself: that is "absent", not an import failure
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


# The CuTe DSL JIT runtime (backend "cute_dsl" only). Metadata admission is
# independent of provisioning: auto mode declines when the runtime is missing,
# forced mode raises RUNTIME_ERROR instead.
CUTE_DSL_RUNTIME = all(_importable(name) for name in RUNTIME_MODULES)
RUNTIME_ERROR = (
    "KF TriMul is enabled for this input but its kernel is unavailable on this "
    "install (cubin image missing, or for a CuTe DSL kernel its runtime: "
    + " ".join(f"'{pin}'" for pin in RUNTIME_PINS)
    + "). To use the existing "
    "implementation, unset CUEQ_TRIMUL_KF_CAMPAIGN or set it to 0 before import."
)


def registered() -> bool:
    """Whether any slot holds a kernel. False: KF can never be selected."""
    return any(kernel is not None for kernel in KERNELS.values())


# Hot-path lookups: plain dict caches under torch.compiler.assume_constant_result.
# Dynamo evaluates them once at trace time and folds the result (a
# functools.lru_cache wrapper would be traced through, with a warning); eager
# calls hit the dict. Tests that edit KERNELS call ``clear_caches()``.
_HAS_KERNEL: dict = {}
_CAPABILITY: dict = {}
_MEMORY: dict = {}
_PRODUCT: dict = {}
_AVAILABLE: dict = {}
# An unavailable kernel (e.g. a cubin image missing on this install) is re-probed
# at most this often instead of being cached as False forever.
AVAILABLE_RETRY_S = 60.0


# (device, mode) slots whose unavailability was logged (once each, B14)
_WARNED: set = set()


def clear_caches() -> None:
    for cache in (
        _HAS_KERNEL,
        _CAPABILITY,
        _MEMORY,
        _PRODUCT,
        _AVAILABLE,
        _WARNED,
        _HAS_IMAGES,
    ):
        cache.clear()


def _warn_unavailable(device: torch.device, mode: str, what: str, cause: str) -> None:
    """Log ONE warning per (device, mode) when the slot is declined: which kernel, why,
    and that the cuEq 0.12 route runs instead. Through ``logging`` (``warnings.warn``
    breaks Dynamo fullgraph); called from the availability probe, which Dynamo runs
    once at trace time as a folded constant, and from the custom ops' eager bodies."""
    key = (device, mode)
    if key in _WARNED:
        return
    _WARNED.add(key)
    try:
        where = f"{device} ({torch.cuda.get_device_name(device)})"
    except Exception:  # noqa: BLE001 - diagnostics only
        where = str(device)
    _LOGGER.warning(
        "cuEquivariance KF TriMul: %s is unavailable on %s: %s. KF TriMul is disabled "
        "for %s calls on this GPU; the cuEq 0.12 route is used.",
        what,
        where,
        cause,
        mode,
    )


@torch.compiler.assume_constant_result
def has_kernel(device: torch.device, mode: str) -> bool:
    """A kernel is registered for this device's compute capability and mode."""
    key = (device, mode)
    found = _HAS_KERNEL.get(key)
    if found is None:
        found = False
        if registered() and device.type == "cuda":
            cap = capability(device)
            found = cap is not None and any(
                kernel is not None
                for key, kernel in KERNELS.items()
                if key[:2] == (cap, mode)
            )
        _HAS_KERNEL[key] = found
    return found


@torch.compiler.assume_constant_result
def capability(device: torch.device) -> tuple[int, int] | None:
    """The device's compute capability, cached (the admission hot path)."""
    if device not in _CAPABILITY:
        _CAPABILITY[device] = get_cuda_device_capability(device)
    return _CAPABILITY[device]


@torch.compiler.assume_constant_result
def device_memory(device: torch.device) -> int:
    """Total device memory in bytes (the input to the shapes memory limit)."""
    if device not in _MEMORY:
        _MEMORY[device] = torch.cuda.get_device_properties(device).total_memory
    return _MEMORY[device]


@torch.compiler.assume_constant_result
def device_product(device: torch.device) -> str:
    """``torch.cuda.get_device_name()`` of the device (the input to
    shapes.PRODUCT_ALLOWLIST), cached per device index."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _PRODUCT:
        _PRODUCT[index] = torch.cuda.get_device_name(index)
    return _PRODUCT[index]


def kernels_for(device: torch.device, mode: str) -> list[Kernel]:
    """Every kernel of this device's slot (main kernel first, then sub-slots)."""
    if not has_kernel(device, mode):
        return []
    cap = capability(device)
    keys = sorted(
        (k for k in KERNELS if k[:2] == (cap, mode)), key=lambda k: (len(k), k)
    )
    return [KERNELS[k] for k in keys if KERNELS[k] is not None]


def kernel_for(device: torch.device, mode: str) -> Kernel | None:
    """The slot's main kernel (or its first sub-slot kernel if the main one is empty)."""
    kernels = kernels_for(device, mode)
    return kernels[0] if kernels else None


def kernel_for_cell(device, mode, b, n, c, d, has_bias) -> Kernel | None:
    """The kernel owning this exact cell (``shapes.cell_slot``); the slot's main
    kernel for a cell no kernel lists (forced mode validates and raises there)."""
    if not has_kernel(device, mode):
        return None
    key = cell_slot(capability(device), mode, b, n, c, d, has_bias)
    if key is None:
        return kernel_for(device, mode)
    return KERNELS.get(key)


@torch.compiler.assume_constant_result
def available(device: torch.device, mode: str) -> bool:
    """The registered kernel can run here; never raises (auto mode declines).

    True is cached; False is re-probed after AVAILABLE_RETRY_S.
    """
    key = (device, mode)
    cached = _AVAILABLE.get(key)
    if cached is True or (
        cached is not None and time.monotonic() - cached < AVAILABLE_RETRY_S
    ):
        return cached is True
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        # the probe loads every image of the slot: never inside a CUDA-graph capture
        # (module loads are not capture-safe). This call keeps cuEq 0.12; the first call
        # outside a capture probes (not cached).
        return False
    result = _probe_available(device, mode)
    _AVAILABLE[key] = True if result else time.monotonic()
    return result


def mark_unavailable(device: torch.device, mode: str, cause: str | None = None) -> None:
    """A kernel of this slot failed to load at launch: ``available`` is False until the
    next re-probe (AVAILABLE_RETRY_S), whose entry probe then reports the failure.
    ``cause`` (the ImageLoadError text) is logged once per (device, mode)."""
    _AVAILABLE[(device, mode)] = time.monotonic()
    if cause:
        _warn_unavailable(device, mode, "a KF TriMul kernel image", cause)


def has_images(
    kernel: Kernel | None, capability, b, n, c, d, has_bias, outgoing
) -> bool:
    """Every prebuilt image ``kernel`` launches for this call on a GPU of
    ``capability`` is in the extension.

    The cubin hosts plan their images from the call's shape (``host.image_keys``); a
    kernel without per-shape images (prebuilt or CuTe DSL entries) is True. The router
    regions cover only points whose images ship (``test_trimul_kf_regions.py``); this is
    the run-time check behind that, read inside the op on concrete sizes."""
    if kernel is None or kernel.backend != "cubin":
        return kernel is not None
    capability = tuple(capability)
    call = (kernel.package, capability, b, n, c, d, bool(has_bias), bool(outgoing))
    found = _HAS_IMAGES.get(call)
    if found is None:
        module = _import(kernel)
        family = getattr(module, "FAMILY", None)
        keys = getattr(module, "image_keys", None)
        if family is None or keys is None:
            return True
        # every image set of the kernel (B300 and GB300: one per SM count) must carry the
        # call's images (!956 review item 7)
        sets = getattr(getattr(module, "FAMILIES", None), "families", (family,))
        found = True
        for family in sets:
            names = family.names()
            if not names:
                return False  # not cached: a later call may find the extension
            # the call's capability picks the image arch (a family may list several)
            arch = family.capabilities.get(capability)
            if arch is None:
                found = False
                break
            found = found and all(
                aot_host.image_name(family.family, key, arch) in names
                for key in keys(b, n, c, d, has_bias, outgoing)
            )
        _HAS_IMAGES[call] = found
    return found


# (package, capability, B, N, C, D, bias, outgoing) -> answer
_HAS_IMAGES: dict[tuple, bool] = {}


def runtime_ready(kernel: Kernel | None) -> bool:
    """The kernel's runtime is present (a process constant, no device probe): False only
    for a ``cute_dsl`` kernel without the pinned JIT runtime. While a slot mixes cubin and
    CuTe DSL kernels (one kernel converted at a time), an install without the DSL runs the
    cubin kernels' cells and declines (auto) or raises (forced) on the others."""
    return kernel is not None and (kernel.backend != "cute_dsl" or CUTE_DSL_RUNTIME)


def _probe_available(device: torch.device, mode: str) -> bool:
    """Every runtime-ready kernel of the slot is available on ``device``; the first
    that is not declines the slot, logged once per (device, mode) with its cause.

    All or nothing, by intent for 0.14 (!945 review, item 10; Jonathan 2026-11-10): one
    unavailable kernel (e.g. a missing image family) declines the whole slot, so every
    call of that GPU and mode keeps cuEq 0.12: correct results, only slower. The SM90
    inference slot has nine kernels. Per-kernel availability (decline only the cells
    the missing kernel owns) is a 0.15 follow-up. A kernel that serves no point
    (``shapes.serves_points``: H100 ``zhifan_c128``, whose classes the generalists
    serve) is not probed: its failure would decline a slot it owns nothing in (!945
    re-review, item 10)."""
    kernels = [
        kernel
        for kernel in kernels_for(device, mode)
        if runtime_ready(kernel) and _serves_points(kernel)
    ]
    if not kernels:
        return False
    for kernel in kernels:
        cause = _kernel_unavailable(kernel, device)
        if cause is not None:
            _warn_unavailable(
                device, mode, f"kernel {kernel.variant} ({kernel.module})", cause
            )
            return False
    return True


def _serves_points(kernel: Kernel) -> bool:
    """``shapes.serves_points`` of the registered slot that holds ``kernel`` (a kernel
    not in ``KERNELS``, e.g. a test's stand-in, is probed)."""
    for key, registered in KERNELS.items():
        if registered is kernel:
            return serves_points(key)
    return True


def _probe_kernel(kernel: Kernel, device: torch.device) -> bool:
    return _kernel_unavailable(kernel, device) is None


def _reason(module, device) -> str | None:
    """The entry's (or its FAMILY's) ``unavailable_reason(device)``, if it has one."""
    for source in (module, getattr(module, "FAMILY", None)):
        reason = getattr(source, "unavailable_reason", None)
        if callable(reason):
            try:
                text = reason(device)
            except Exception as error:  # noqa: BLE001 - diagnostics only
                text = f"{type(error).__name__}: {error}"
            if text:
                return text
    return None


def _kernel_unavailable(kernel: Kernel, device: torch.device) -> str | None:
    """None when ``kernel`` can run on ``device``, else why not."""
    if kernel.backend == "cute_dsl":
        # Do not import (JIT) the export here; the pinned runtime is the check.
        return None if CUTE_DSL_RUNTIME else "the CuTe DSL runtime is not installed"
    try:
        module = _import(kernel)
    except RuntimeError as error:
        _import.cache_clear()  # let a later probe retry the import
        return f"its entry did not import: {error.__cause__ or error}"
    probe = getattr(module, "available", None)
    if probe is None:
        return "its entry has no available() probe"
    if not probe(device):
        return _reason(module, device) or "its available() probe declined this GPU"
    # Two-op training: every image of the device's image set loads before the route admits a
    # call here (the backward cannot fall back once its forward ran). The module's loads_all
    # (the B300 / GB300 hosts pick the set by SM count), else its FAMILY's. Inference keeps the
    # one test image per family: loading every image at admission (!956 review, Lotfi 10) made
    # one 0.13 RTX image fail to load inside the CI test process (cudaErrorInvalidKernelImage;
    # the same image loads in a fresh process) and, the slot being all or nothing, turned KF off
    # on the GPU (pipeline 82697765); a 0.15 follow-up. ``available`` never probes inside a
    # CUDA-graph capture.
    if kernel.abi == "two_op":
        loads_all = getattr(module, "loads_all", None)
        if loads_all is None:
            loads_all = getattr(getattr(module, "FAMILY", None), "loads_all", None)
        if loads_all is not None and not loads_all(device):
            return _reason(module, device) or "not every image of its family loads"
    return None


def require_runtime(kernel: Kernel):
    """Import the entry (and its runtime) outside Dynamo; raise an actionable error."""
    _import(kernel)


@lru_cache(maxsize=None)
def _import(kernel: Kernel):
    try:
        if kernel.backend == "cute_dsl":
            for name in RUNTIME_MODULES:
                importlib.import_module(name)
        return importlib.import_module(kernel.module)
    except Exception as error:
        raise RuntimeError(f"{RUNTIME_ERROR} [{kernel.module}: {error!r}]") from error


def entry(kernel: Kernel):
    return _import(kernel)


def release_workspace():
    """Drop the exports' compiled-callable caches (between CI variants).

    Exports cache CuTe callables keyed by shape in module-level ``_cache`` /
    ``_compiled`` dicts and allocate scratch per call. Only loaded modules are
    touched; nothing is imported. Callables are re-created lazily.
    """
    # an entry may own caches: let it release them
    for kernel in KERNELS.values():
        module = sys.modules.get(kernel.module) if kernel is not None else None
        release = getattr(module, "release_workspace", None)
        if callable(release):
            release()
    prefix = __package__ + "."
    for name, module in list(sys.modules.items()):
        if not name.startswith(prefix) or module is None:
            continue
        for attribute in ("_cache", "_compiled"):
            cache = getattr(module, attribute, None)
            if isinstance(cache, dict):
                cache.clear()
