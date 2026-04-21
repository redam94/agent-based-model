"""Variant registry and selection.

Per PRD § 9.4-9.5, the default kernel uses the simplified ``(A, C, P)`` state
space. Opt-in research variants are selected via a ``variant:`` key in
config and wired here. Each variant is called through the same
``run_kernel``-shaped interface so downstream tasks (calibration, SBI, HM,
studies) treat them identically.

P1 ships only the registry + stubs. Variant bodies (R1 5-state, R2 HMM,
R3 goodwill, R4 latent-class, R5 neural state-space) land in P4's model-
comparison study (T4.15) via the cross-cutting task track TR.1-TR.5.
"""

from __future__ import annotations

from typing import Protocol

from jaxtyping import PRNGKeyArray

from abm.kernel.kernel import run_kernel
from abm.kernel.types import KernelConfig, KernelInputs, KernelOutput, Params


class VariantKernel(Protocol):
    """Same signature as :func:`abm.kernel.kernel.run_kernel`."""

    def __call__(
        self,
        cfg: KernelConfig,
        inputs: KernelInputs,
        params: Params,
        key: PRNGKeyArray,
    ) -> KernelOutput: ...


class VariantNotImplementedError(NotImplementedError):
    """Raised when a registered variant is selected before its body ships."""


def _not_implemented(name: str) -> VariantKernel:
    def stub(
        cfg: KernelConfig,
        inputs: KernelInputs,
        params: Params,
        key: PRNGKeyArray,
    ) -> KernelOutput:
        raise VariantNotImplementedError(
            f"variant '{name}' is registered but its implementation lands in "
            "P4 (cross-cutting task track TR.1-TR.5)."
        )

    return stub


_REGISTRY: dict[str, VariantKernel] = {
    "default": run_kernel,
    # R1 — legacy 5-state (A, C, P, F, L) for research comparison.
    "r1_5state": _not_implemented("r1_5state"),
    # R2 — discrete HMM funnel (Unaware -> Aware -> Considering -> Intending).
    "r2_hmm": _not_implemented("r2_hmm"),
    # R3 — Nerlove-Arrow single-state goodwill null.
    "r3_goodwill": _not_implemented("r3_goodwill"),
    # R4 — latent-class MNL over default state-space.
    "r4_latent_class": _not_implemented("r4_latent_class"),
    # R5 — neural state-space (RNN) upper-bound predictive check.
    "r5_rnn": _not_implemented("r5_rnn"),
}


def list_variants() -> tuple[str, ...]:
    """Names of every registered variant, including ``default``."""
    return tuple(_REGISTRY.keys())


def get_variant(name: str) -> VariantKernel:
    """Look up a variant by name. ``'default'`` always available."""
    if name not in _REGISTRY:
        raise KeyError(
            f"unknown variant '{name}'; available: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[name]


__all__ = [
    "VariantKernel",
    "VariantNotImplementedError",
    "get_variant",
    "list_variants",
]
