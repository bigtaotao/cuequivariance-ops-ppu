# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Release gate for KF TriMul kernels, shared by the deploy-lane tests and the KF screen.

The baselines are PyTorch only, the yardstick that qualified cuEquivariance
0.12: the BF16 native formula, compiled (``NATIVE_COMPILED``: for training, the
forward and backward of ``torch.compile`` of the formula) and eager
(``NATIVE_EAGER``, training only). Every tensor is compared with the float64
formula on the same inputs.

Forward outputs (inference, and the training step's output):

(a) rel-L2. Inference (the v0.12.0 full-layer rule): at most
    ``INFERENCE_FACTOR`` x the compiled baseline's rel-L2 and below
    ``INFERENCE_CEILING``. Training (the v0.12.0 training rule): at most
    ``TRAINING_FACTOR`` x max(eager rel-L2, ``TRAINING_FLOOR``). An exactly-zero
    float64 output has no rel-L2 and is decided by (b) (a constant contraction).
(b) worst element: max|candidate - fp64| <= ``OUTPUT_FACTOR`` x
    max|compiled - fp64| + ``ELEMENT_FLOOR``.

Gradients (every gradient tensor of a training step):

(G1) average error: rel-L2 <= ``TRAINING_FACTOR`` x max(eager rel-L2,
     ``TRAINING_FLOOR``) (the v0.12.0 training rule). The cosine similarity to
     float64 is reported, not gated.
(G2) robust per-element bound: the ``PERCENTILE`` quantile of |candidate - fp64|
     <= ``GRADIENT_FACTOR`` x the same quantile of |compiled - fp64| +
     ``ELEMENT_FLOOR`` (quantile = the k-th largest, k = ceil((1 - PERCENTILE) n)).
(G3) sign agreement: over the elements with |fp64| > ``SIGN_SUPPORT`` x
     max|fp64|, the fraction whose sign differs from fp64 <= max(``SIGN_FACTOR``
     x the compiled baseline's fraction, ``SIGN_FLOOR``). Gating only when
     ``SIGN_GATING`` is True; otherwise computed and reported (``rule_sign``,
     note "G3 report-only") but not part of the verdict.

A gradient whose float64 value is exactly zero must be exactly zero. A gradient
whose float64 norm is at most ``DEGENERATE_FRACTION`` x the largest gradient
norm of the step (e.g. norm_in_bias under a constant contraction) is decided by
G1 alone; on a targeted input (``targeted``) it is report-only: it must be finite,
G1 / G2 / G3 are recorded, not gated. A constant contraction
(``gradient_waiver``: the LayerNorm backward is degenerate there, 1/sqrt(eps))
judges every non-degenerate gradient by the G1 ratio alone (G2 / G3 waived); its
forward output is still judged by (a) / (b), i.e. must be exact. A near-constant
contraction (``ill_conditioned_ok``, BF16-ill-conditioned for every arm) is
report-only: every tensor must be finite, everything else is recorded.

The baselines must be sane, else the tensor fails loudly: finite; an inference
baseline below ``INFERENCE_CEILING`` unless the caller declares the input
ill-conditioned in BF16 (``ill_conditioned_ok``, e.g. a near-constant
contraction, BF16-ill-conditioned for every arm: only the ratio of (a) / G1
then applies, (b) / G2 / G3 are waived); and for training, the
compiled baseline must itself pass the v0.12.0 training rule (G1 / (a) against
eager), otherwise it is no trustworthy yardstick for (b) / G2 / G3 and the cell
stays off the allow list. The v0.12.0 training rule has no absolute ceiling.

``targeted_inputs`` builds the inputs that broke earlier kernels: a constant
contraction with non-uniform LayerNorm affines (weight-folded LayerNorms), a
near-constant one, saturated gates, padded / fully-masked rows and a
large-magnitude pair; they are judged against the same baselines.
``OUTPUT_FACTOR`` and ``GRADIENT_FACTOR`` are calibrated (kf-tolerance-calibration,
2026-10-02: per-cell gate-v2 runs on every slot's kernel and GPU; largest factor
needed on well-conditioned inputs 1.87 / 2.70). ``ELEMENT_FLOOR`` stays 1e-3. G3
is report-only (``SIGN_GATING``) until its form is decided.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

INFERENCE_FACTOR = 1.1
INFERENCE_CEILING = 1.5e-2
TRAINING_FACTOR = 2.0
TRAINING_FLOOR = 1e-4
OUTPUT_FACTOR = 2.0  # calibrated 2026-10-02 (well-conditioned inputs: max needed 1.87)
GRADIENT_FACTOR = (
    3.0  # calibrated 2026-10-02 (well-conditioned inputs: max needed 2.70)
)
ELEMENT_FLOOR = 1e-3  # provisional
PERCENTILE = 0.999
SIGN_SUPPORT = 1e-3
SIGN_FACTOR = 1.5  # provisional
SIGN_FLOOR = 1e-4  # provisional
# G3 is report-only until its form is decided: at 1.5x / 1e-4 it rejects known-good
# kernels on small weight / bias gradients (one flipped element of 32).
SIGN_GATING = False
DEGENERATE_FRACTION = 1e-6

# Baseline arm names (PyTorch only): the compiled native formula (rule (b), G2,
# G3, and rule (a) for inference) and the eager one (rule (a) / G1 for training).
NATIVE_COMPILED = "native_compiled"
NATIVE_EAGER = "native_eager"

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
TARGETED_KINDS = (
    "constant_contraction",
    "near_constant",
    "saturated_gate",
    "masked_rows",
    "large_pair",
)


CHUNK = (
    1 << 25
)  # elements per float64 chunk: the statistics never hold a full float64 copy


def _chunks(candidate: torch.Tensor, exact: torch.Tensor):
    """Matching flat float64 chunks of candidate and exact (exact moved to candidate's device)."""
    a, b = candidate.reshape(-1), exact.reshape(-1)
    for start in range(0, a.numel(), CHUNK):
        yield (
            a[start : start + CHUNK].double(),
            b[start : start + CHUNK].to(a.device, torch.float64),
        )


def rel_l2(candidate: torch.Tensor, exact: torch.Tensor) -> float:
    error = norm = 0.0
    for a, b in _chunks(candidate, exact):
        error += float(((a - b) ** 2).sum())
        norm += float((b**2).sum())
    return math.sqrt(error) / math.sqrt(norm)


def max_abs(candidate: torch.Tensor, exact: torch.Tensor) -> float:
    return max(float((a - b).abs().max()) for a, b in _chunks(candidate, exact))


def abs_quantile(
    candidate: torch.Tensor, exact: torch.Tensor, q: float = PERCENTILE
) -> float:
    """The k-th largest |candidate - exact|, k = ceil((1 - q) n) (>= 1)."""
    k = max(1, math.ceil((1.0 - q) * candidate.numel()))
    tops = [
        torch.topk((a - b).abs(), min(k, a.numel()), sorted=False).values
        for a, b in _chunks(candidate, exact)
    ]
    return float(torch.topk(torch.cat(tops), k, sorted=False).values.min())


def sign_mismatch(candidate: torch.Tensor, exact: torch.Tensor) -> float:
    """Fraction of the support (|exact| > SIGN_SUPPORT x max|exact|) with another sign."""
    threshold = SIGN_SUPPORT * max(
        float(b.abs().max()) for _, b in _chunks(exact, exact)
    )
    count = differ = 0
    for a, b in _chunks(candidate, exact):
        support = b.abs() > threshold
        count += int(support.sum())
        differ += int((torch.sign(a[support]) != torch.sign(b[support])).sum())
    return differ / count if count else 0.0


def cosine(candidate: torch.Tensor, exact: torch.Tensor) -> float:
    dot = na = nb = 0.0
    for a, b in _chunks(candidate, exact):
        dot += float(a @ b)
        na += float(a @ a)
        nb += float(b @ b)
    denominator = math.sqrt(na) * math.sqrt(nb)
    return dot / denominator if denominator > 0 else float("nan")


@dataclass
class TensorVerdict:
    name: str
    passed: bool
    rule_a: bool | None  # (a) / G1; None: not applicable (exact-zero output)
    rule_b: bool | None  # (b) / G2; None: skipped (degenerate gradient)
    rel_l2: float | None
    rel_l2_bound: float | None
    max_abs: float
    max_abs_bound: float | None  # outputs: (b) bound
    note: str = ""
    rule_sign: bool | None = None  # G3 (gradients)
    quantile: float | None = None  # G2 statistic (gradients)
    quantile_bound: float | None = None
    sign_fraction: float | None = None
    sign_bound: float | None = None
    cosine: float | None = None

    def __str__(self):
        def flag(rule, missing):
            return missing if rule is None else ("ok" if rule else "FAIL")

        rel = (
            "-"
            if self.rel_l2 is None
            else f"{self.rel_l2:.3e}<={self.rel_l2_bound:.3e}"
        )
        if self.quantile is None and self.sign_fraction is None:
            mab = (
                f"{self.max_abs:.3e}"
                if self.max_abs_bound is None
                else f"{self.max_abs:.3e}<={self.max_abs_bound:.3e}"
            )
            return (
                f"{self.name}: (a) {flag(self.rule_a, 'n/a')} rel {rel} | "
                f"(b) {flag(self.rule_b, 'skip')} max-abs {mab} {self.note}"
            )
        q = (
            "-"
            if self.quantile_bound is None
            else f"{self.quantile:.3e}<={self.quantile_bound:.3e}"
        )
        s = (
            "-"
            if self.sign_bound is None
            else f"{self.sign_fraction:.2e}<={self.sign_bound:.2e}"
        )
        return (
            f"{self.name}: G1 {flag(self.rule_a, 'n/a')} rel {rel} | "
            f"G2 {flag(self.rule_b, 'skip')} p{100 * PERCENTILE:g} {q} | "
            f"G3 {flag(self.rule_sign, 'skip')} sign {s} | "
            f"cos {self.cosine:.6f} max-abs {self.max_abs:.3e} {self.note}"
        )


def _finite(tensor: torch.Tensor) -> bool:
    return bool(torch.isfinite(tensor.float()).all())


def release_gate(
    candidate: dict[str, torch.Tensor],
    exact: dict[str, torch.Tensor],
    baselines: dict[str, dict[str, torch.Tensor]],
    *,
    training: bool,
    output_factor: float = OUTPUT_FACTOR,
    gradient_factor: float = GRADIENT_FACTOR,
    element_floor: float = ELEMENT_FLOOR,
    ill_conditioned_ok: bool = False,
    gradient_waiver: bool = False,
    targeted: bool = False,
) -> list[TensorVerdict]:
    """Per-tensor verdicts for one call (``candidate`` / ``exact`` keyed by tensor name;
    ``"output"`` is the forward output, every other name a gradient).

    ``baselines`` maps ``NATIVE_COMPILED`` (required) and, for training,
    ``NATIVE_EAGER`` (required) to the PyTorch formula's tensors on the same
    inputs; other arms are ignored.
    """
    needed = (NATIVE_COMPILED, NATIVE_EAGER) if training else (NATIVE_COMPILED,)
    missing = [arm for arm in needed if arm not in baselines]
    if missing:
        raise ValueError(f"release gate needs the PyTorch baseline(s) {missing}")
    compiled = baselines[NATIVE_COMPILED]
    eager = baselines[NATIVE_EAGER] if training else compiled
    largest_gradient = max(
        (
            math.sqrt(sum(float((b**2).sum()) for _, b in _chunks(exact[n], exact[n])))
            for n in exact
            if n != "output"
        ),
        default=0.0,
    )
    verdicts = []
    for name, value in candidate.items():
        reference = exact[name]
        gradient = name != "output"
        finite = _finite(value)
        worst = max_abs(value, reference) if finite else float("inf")
        reference_norm = math.sqrt(
            sum(float((b**2).sum()) for _, b in _chunks(reference, reference))
        )
        notes = []
        if not (_finite(compiled[name]) and _finite(eager[name])):
            notes.append("BASELINE NOT FINITE")
            verdicts.append(
                TensorVerdict(
                    name, False, None, None, None, None, worst, None, notes[0]
                )
            )
            continue
        degenerate = (
            gradient
            and largest_gradient > 0.0
            and reference_norm <= DEGENERATE_FRACTION * largest_gradient
        )
        verdict = TensorVerdict(name, False, None, None, None, None, worst, None)
        # (a) / G1: rel-L2
        if reference_norm == 0.0:
            if training and gradient:
                verdict.rule_a = finite and not bool(value.float().any())
        else:
            rel = rel_l2(value, reference) if finite else float("inf")
            base_rel = rel_l2(eager[name], reference)
            verdict.rel_l2 = rel
            if training:
                verdict.rel_l2_bound = TRAINING_FACTOR * max(base_rel, TRAINING_FLOOR)
                verdict.rule_a = rel <= verdict.rel_l2_bound
                compiled_rel = rel_l2(compiled[name], reference)
                if compiled_rel > verdict.rel_l2_bound and not degenerate:
                    notes.append(
                        f"BASELINE compiled rel-L2 {compiled_rel:.3e} fails the "
                        "v0.12.0 training rule (untrustworthy yardstick)"
                    )
            else:
                over_ceiling = base_rel >= INFERENCE_CEILING
                if over_ceiling and not ill_conditioned_ok:
                    notes.append(
                        f"BASELINE rel-L2 {base_rel:.3e} >= ceiling (unexpected)"
                    )
                if over_ceiling and ill_conditioned_ok:
                    verdict.rel_l2_bound = INFERENCE_FACTOR * base_rel
                    verdict.rule_a = rel <= verdict.rel_l2_bound
                    notes.append(
                        "ill-conditioned in BF16 (baseline misses the ceiling): ratio only"
                    )
                else:
                    verdict.rel_l2_bound = min(
                        INFERENCE_FACTOR * base_rel, INFERENCE_CEILING
                    )
                    verdict.rule_a = (
                        rel <= INFERENCE_FACTOR * base_rel and rel < INFERENCE_CEILING
                    )
        # report-only tensors: only finiteness gates, every statistic is recorded
        degenerate_report = degenerate and (targeted or ill_conditioned_ok)
        if ill_conditioned_ok and not degenerate_report:
            notes.append("near-constant input: report-only (finite values gate)")
        elif degenerate_report:
            notes.append(
                "degenerate gradient on a targeted input: report-only "
                "(finite values gate)"
            )
        elif gradient and gradient_waiver:
            notes.append("degenerate-backward input: G2 / G3 waived (G1 ratio only)")
        if not gradient:
            # (b): worst element against compiled PyTorch
            verdict.max_abs_bound = (
                output_factor * max_abs(compiled[name], reference) + element_floor
            )
            verdict.rule_b = worst <= verdict.max_abs_bound
        elif gradient and gradient_waiver and not degenerate_report:
            pass  # G1 ratio only
        elif degenerate and not degenerate_report:
            notes.append("degenerate gradient: decided by G1")
        elif gradient and reference_norm > 0.0:
            verdict.cosine = cosine(value, reference) if finite else float("nan")
            # G2: robust per-element bound
            verdict.quantile = (
                abs_quantile(value, reference) if finite else float("inf")
            )
            verdict.quantile_bound = (
                gradient_factor * abs_quantile(compiled[name], reference)
                + element_floor
            )
            verdict.rule_b = verdict.quantile <= verdict.quantile_bound
            # G3: sign agreement
            verdict.sign_fraction = sign_mismatch(value, reference) if finite else 1.0
            verdict.sign_bound = max(
                SIGN_FACTOR * sign_mismatch(compiled[name], reference), SIGN_FLOOR
            )
            verdict.rule_sign = verdict.sign_fraction <= verdict.sign_bound
            if not verdict.rule_sign and not SIGN_GATING:
                notes.append("G3 report-only")
        baseline_sane = not any(n.startswith("BASELINE") for n in notes)
        if ill_conditioned_ok or degenerate_report:
            verdict.passed = finite and (baseline_sane or degenerate_report)
        else:
            verdict.passed = (
                finite
                and verdict.rule_a is not False
                and verdict.rule_b is not False
                and (verdict.rule_sign is not False or not SIGN_GATING)
                and baseline_sane
            )
            if verdict.rule_a is None and verdict.rule_b is None:
                verdict.passed = False  # nothing decided it: never pass silently
                notes.append("undecidable")
        verdict.note = "; ".join(notes)
        verdicts.append(verdict)
    return verdicts


def assert_release_gate(verdicts: list[TensorVerdict], label: str = "") -> None:
    failed = [v for v in verdicts if not v.passed]
    assert not failed, f"{label}\n" + "\n".join(str(v) for v in failed)


# ------------------------------------------------------------------ inputs


def _randn(generator, *shape, std, device):
    values = torch.randn(
        *shape, device=device, dtype=torch.float32, generator=generator
    )
    return (values * std).to(torch.bfloat16)


def v012_parameters(generator, pair, hidden, bias, device="cuda"):
    """v0.12.0 ``_parameters`` (non-identity LayerNorm affines); biases None without bias."""

    def randn(*shape, std=0.05):
        return _randn(generator, *shape, std=std, device=device)

    ones = lambda n: torch.ones(n, device=device, dtype=torch.bfloat16)  # noqa: E731
    parameters = {
        "norm_in_weight": ones(pair) + randn(pair),
        "norm_in_bias": randn(pair, std=0.1),
        "p_in_weight": randn(2 * hidden, pair),
        "p_in_bias": randn(2 * hidden, std=0.1),
        "g_in_weight": randn(2 * hidden, pair),
        "g_in_bias": randn(2 * hidden, std=0.1),
        "norm_out_weight": ones(hidden) + randn(hidden),
        "norm_out_bias": randn(hidden, std=0.1),
        "p_out_weight": randn(pair, hidden),
        "p_out_bias": randn(pair, std=0.1),
        "g_out_weight": randn(pair, pair),
        "g_out_bias": randn(pair, std=0.1),
    }
    if not bias:
        for name in BIAS_NAMES:
            parameters[name] = None
    return parameters


def targeted_inputs(
    kind, batch, sequence, pair, hidden, bias, *, seed=7, device="cuda"
):
    """(x, mask, parameters) for one targeted input ``kind`` (see ``TARGETED_KINDS``)."""
    generator = torch.Generator(device=device).manual_seed(seed)
    parameters = v012_parameters(generator, pair, hidden, bias, device)
    shape = (batch, sequence, sequence)
    bf16 = dict(device=device, dtype=torch.bfloat16)
    x = _randn(generator, *shape, pair, std=1.0, device=device)
    mask = torch.ones(shape, **bf16)
    if kind in ("constant_contraction", "near_constant"):
        # x = 0 and equal p_in rows: the contraction is constant across hidden
        # channels, the output LayerNorm sees zero variance and returns
        # norm_out_bias = 0 exactly. LayerNorm affines and p_out stay non-uniform.
        x = torch.zeros_like(x)
        parameters["norm_in_bias"] = (
            0.5 + parameters["norm_in_bias"].float()
        ).bfloat16()
        rows = torch.full((2 * hidden, pair), 1.0 / pair, device=device)
        if kind == "near_constant":
            noise = torch.randn(rows.shape, device=device, generator=generator)
            rows = rows * (1.0 + 1e-3 * noise)
        parameters["p_in_weight"] = rows.bfloat16()
        parameters["g_in_weight"] = torch.zeros((2 * hidden, pair), **bf16)
        parameters["g_out_weight"] = torch.zeros((pair, pair), **bf16)
        parameters["norm_out_bias"] = torch.zeros(hidden, **bf16)
        if bias:
            for name in BIAS_NAMES:
                parameters[name] = torch.zeros_like(parameters[name])
            parameters["p_in_bias"] = torch.full((2 * hidden,), 2.0, **bf16)
    elif kind == "saturated_gate":
        # gate logits of order +-20..60: sigmoid saturates at 0 / 1
        for name in ("g_in_weight", "g_out_weight"):
            parameters[name] = (parameters[name].float() * 40.0).bfloat16()
    elif kind == "masked_rows":
        # trailing padding (rows and columns) plus fully-masked interior rows
        keep = sequence - max(1, sequence // 4)
        mask = torch.zeros(shape, **bf16)
        mask[:, :keep, :keep] = 1.0
        for row in range(1, keep, 7):
            mask[:, row, :] = 0.0
    elif kind == "large_pair":
        x = (x.float() * 100.0).bfloat16()
    else:
        raise ValueError(f"unknown targeted input kind {kind!r}")
    return x, mask, parameters
