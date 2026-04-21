"""Identifiability readouts: SVD of J, FIM, sloppy directions.

One Jacobian produces three reports, all tied to the same unconstrained
parameter ordering from :class:`ParamSpace`:

* **Rank / condition** (T3.15) -- SVD of ``J``: effective rank, condition
  number kappa(J) = sigma_max / sigma_min, right-singular vectors at the
  small end (which parameter combinations map to near-zero moment response).
* **FIM** (T3.19) -- ``F = J^T W J``, its eigendecomposition, and its
  condition number. FIM is the metric the SMM loss is curving in at the
  minimum; a nearly-singular FIM is the mathematical signature of
  unidentified parameter combinations.
* **Sloppy directions** (T3.20) -- render the smallest-eigenvector of ``F``
  as a human-readable weighted sum. A sloppy direction is a linear combo of
  parameters that the data cannot distinguish from zero; presenting it as a
  named sum is the difference between "the FIM is rank-deficient" (useless)
  and "adstock_tv + hill_half_sat_tv is identified but the difference is
  not" (actionable).

Parameter names
---------------
Names come from :func:`parameter_names`, which walks :class:`ParamSpace`
to produce one label per flat-vector entry in the same order the Jacobian
/ FIM use. Shapes come from the ``ParamSpace`` template.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from abm.calibration.smm.param_space import _LEAF_SPEC, ParamSpace

__all__ = [
    "FIMReport",
    "RankReport",
    "SloppyDirection",
    "SloppyDirectionsReport",
    "fim_report",
    "fisher_information",
    "parameter_names",
    "rank_report",
    "sloppy_directions_report",
]


# ---------------------------------------------------------------------------
# Parameter naming
# ---------------------------------------------------------------------------


def parameter_names(space: ParamSpace) -> tuple[str, ...]:
    """Return one label per entry of the flat unconstrained vector.

    Scalars render as ``"state.awareness_decay"``. Multi-dim leaves get
    indexed labels: ``"media_response.adstock_decay[0,1]"`` for a
    ``[B=2, K=2]`` tensor entry at brand 0, channel 1.
    """
    names: list[str] = []
    for (path, _), shape in zip(_LEAF_SPEC, space._shapes, strict=True):
        if not shape:
            names.append(path)
            continue
        # Enumerate multi-dim index in C-order to match .reshape(-1)
        idx = np.zeros(len(shape), dtype=int)
        total = int(np.prod(shape))
        for _ in range(total):
            idx_str = ",".join(str(i) for i in idx)
            names.append(f"{path}[{idx_str}]")
            # increment in C-order (last dim fastest)
            for d in range(len(shape) - 1, -1, -1):
                idx[d] += 1
                if idx[d] < shape[d]:
                    break
                idx[d] = 0
    return tuple(names)


# ---------------------------------------------------------------------------
# Rank / condition report
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RankReport:
    singular_values: Float[Array, "min_M_D"]
    rank: int
    """Effective rank at ``s_i > rank_threshold * s_max``."""
    condition: float
    """``sigma_max / sigma_min``; inf when sigma_min == 0."""
    right_singular_vectors: Float[Array, "D D"]
    """Rows are right-singular vectors v_d (parameter-space directions)."""


def rank_report(
    J: Float[Array, "M D"],
    *,
    rank_threshold: float = 1e-6,
) -> RankReport:
    """SVD-based rank and condition summary of ``J``."""
    # full_matrices=False: compact SVD; Vt is (min(M,D), D)
    _, s, Vt = jnp.linalg.svd(J, full_matrices=False)
    smax = float(s[0])
    smin = float(s[-1])
    rank = int(jnp.sum(s > smax * rank_threshold))
    cond = float("inf") if smin <= 0 else smax / smin
    return RankReport(
        singular_values=s,
        rank=rank,
        condition=cond,
        right_singular_vectors=Vt,
    )


# ---------------------------------------------------------------------------
# FIM + eigenspectrum
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FIMReport:
    fim: Float[Array, "D D"]
    eigenvalues: Float[Array, "D"]
    """Ascending order -- smallest (sloppiest) first."""
    eigenvectors: Float[Array, "D D"]
    """Columns are eigenvectors; ``eigenvectors[:, k]`` pairs with ``eigenvalues[k]``."""
    condition: float


def fisher_information(
    J: Float[Array, "M D"],
    weight: Float[Array, "M"] | Float[Array, "M M"],
) -> Float[Array, "D D"]:
    """``F = J^T W J`` for diagonal or full W."""
    if weight.ndim == 1:
        return jnp.asarray((J * weight[:, None]).T @ J)
    if weight.ndim == 2:
        return jnp.asarray(J.T @ (weight @ J))
    raise ValueError(f"weight must have ndim 1 or 2, got {weight.ndim}")


def fim_report(
    J: Float[Array, "M D"],
    weight: Float[Array, "M"] | Float[Array, "M M"],
) -> FIMReport:
    """Eigendecomposition of ``J^T W J``.

    Eigenvalues returned in **ascending order** so ``eigenvalues[0]`` is the
    smallest -- the "sloppiest" direction. Symmetrisation guards against
    float round-off before ``eigh``.
    """
    F = fisher_information(J, weight)
    F_sym = (F + F.T) / 2
    eigvals, eigvecs = jnp.linalg.eigh(F_sym)
    emax = float(eigvals[-1])
    emin = float(eigvals[0])
    cond = float("inf") if emin <= 0 else emax / emin
    return FIMReport(
        fim=F,
        eigenvalues=eigvals,
        eigenvectors=eigvecs,
        condition=cond,
    )


# ---------------------------------------------------------------------------
# Sloppy-direction report
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SloppyDirection:
    """One entry in the sloppy-direction report."""

    rank: int
    """0 = sloppiest (smallest eigenvalue), 1 = next, etc."""
    eigenvalue: float
    weights: Float[Array, "D"]
    """Full eigenvector in flat unconstrained space."""
    expression: str
    """Top-weighted parameter sum rendered as a string, e.g.
    ``"0.71 * adstock_tv - 0.70 * hill_half_sat_tv"``."""


@dataclass(frozen=True)
class SloppyDirectionsReport:
    directions: tuple[SloppyDirection, ...]


def sloppy_directions_report(
    fim_rep: FIMReport,
    space: ParamSpace,
    *,
    n_directions: int = 3,
    top_k_terms: int = 5,
    weight_floor: float = 0.05,
) -> SloppyDirectionsReport:
    """Render the ``n_directions`` smallest-eigenvalue directions as named sums.

    For each direction, keep up to ``top_k_terms`` entries whose absolute
    weight exceeds ``weight_floor`` (as a fraction of the max weight). A
    purely tiny-weight direction is still reported with its single
    largest-weight term, so the downstream UI can always render something.
    """
    names = parameter_names(space)
    n_directions = min(n_directions, fim_rep.eigenvalues.shape[0])
    out: list[SloppyDirection] = []
    for k in range(n_directions):
        v = fim_rep.eigenvectors[:, k]
        v_np = np.asarray(v)
        abs_v = np.abs(v_np)
        cutoff = float(abs_v.max()) * weight_floor
        ranked = sorted(range(len(v_np)), key=lambda i: -abs_v[i])
        kept: list[tuple[int, float]] = []
        for i in ranked:
            if len(kept) >= top_k_terms:
                break
            if abs_v[i] < cutoff and kept:
                break
            kept.append((i, float(v_np[i])))
        parts = [
            f"{w:+.3f} * {names[i]}" for i, w in kept
        ]
        expr = " ".join(parts) if parts else f"+0.000 * {names[0]}"
        out.append(
            SloppyDirection(
                rank=k,
                eigenvalue=float(fim_rep.eigenvalues[k]),
                weights=v,
                expression=expr,
            )
        )
    return SloppyDirectionsReport(directions=tuple(out))
