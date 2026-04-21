"""Sobol variance-based and Morris elementary-effects sensitivity (T5.2).

Two complementary screens for "which inputs matter most":

* **Sobol indices** (Saltelli 2010) decompose the variance of the output
  into contributions from each input and their interactions. Reports
  first-order ``S_i`` (main effect) and total-order ``S_Ti`` (main +
  all interactions involving ``i``). ``n_base`` base samples -> ``n_base
  * (d + 2)`` simulator calls.
* **Morris elementary effects** are cheaper: one-at-a-time ratchets
  through ``(r * (d + 1))`` calls and reports ``mu_star`` (mean abs
  elementary effect -- factor importance) and ``sigma`` (spread, a
  proxy for non-linearity / interactions).

Both take a ``sim_fn: np.ndarray -> float`` that the caller closes over
(typically Params -> kernel -> KPI). Scipy's ``qmc.Sobol`` generates the
Saltelli base design; Morris is hand-rolled since scipy doesn't ship one.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.stats import qmc

__all__ = [
    "MorrisResult",
    "SobolResult",
    "morris_elementary_effects",
    "sobol_indices",
]


# ---------------------------------------------------------------------------
# Sobol indices (Saltelli estimator)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SobolResult:
    parameter_names: tuple[str, ...]
    first_order: np.ndarray
    """Shape ``(d,)``. ``S_i``."""
    total_order: np.ndarray
    """Shape ``(d,)``. ``S_Ti``."""
    n_base: int
    n_calls: int


def _saltelli_matrices(
    n_base: int, d: int, *, seed: int | None
) -> tuple[np.ndarray, np.ndarray]:
    """A, B base matrices from a scrambled Sobol sequence."""
    sampler = qmc.Sobol(d=2 * d, seed=seed, scramble=True)
    base = sampler.random(n=n_base)
    return base[:, :d], base[:, d:]


def sobol_indices(
    sim_fn: Callable[[np.ndarray], float],
    low: np.ndarray,
    high: np.ndarray,
    *,
    parameter_names: tuple[str, ...] | None = None,
    n_base: int = 256,
    seed: int | None = 0,
) -> SobolResult:
    """Saltelli estimator for first-order + total-order Sobol indices.

    ``sim_fn(x)`` takes a ``(d,)`` vector in the original parameter space
    and returns a scalar KPI. Total calls: ``n_base * (d + 2)``. For the
    modest ``n_base=256`` default and ``d=10``, that's ~3k simulator
    calls -- light enough for CPU on the toy ABM, heavy for production.
    """
    low = np.asarray(low, dtype=np.float64)
    high = np.asarray(high, dtype=np.float64)
    d = low.shape[0]
    if high.shape != (d,):
        raise ValueError(f"low/high dim mismatch: {low.shape}, {high.shape}")
    if parameter_names is None:
        parameter_names = tuple(f"x{i}" for i in range(d))
    if len(parameter_names) != d:
        raise ValueError(
            f"parameter_names length {len(parameter_names)} != d {d}"
        )

    A_u, B_u = _saltelli_matrices(n_base, d, seed=seed)
    A = qmc.scale(A_u, low, high)
    B = qmc.scale(B_u, low, high)

    # A_B[i]: A with column i replaced by B's column i.
    yA = np.array([sim_fn(x) for x in A])
    yB = np.array([sim_fn(x) for x in B])
    S_i = np.empty(d)
    S_Ti = np.empty(d)
    for i in range(d):
        A_Bi = A.copy()
        A_Bi[:, i] = B[:, i]
        y_AB = np.array([sim_fn(x) for x in A_Bi])
        var_y = float(np.var(np.concatenate([yA, yB]), ddof=1))
        if var_y <= 0:
            S_i[i] = 0.0
            S_Ti[i] = 0.0
            continue
        # Saltelli 2010 formulas
        S_i[i] = float(np.mean(yB * (y_AB - yA)) / var_y)
        S_Ti[i] = float(0.5 * np.mean((yA - y_AB) ** 2) / var_y)

    return SobolResult(
        parameter_names=tuple(parameter_names),
        first_order=S_i,
        total_order=S_Ti,
        n_base=n_base,
        n_calls=n_base * (d + 2),
    )


# ---------------------------------------------------------------------------
# Morris elementary effects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MorrisResult:
    parameter_names: tuple[str, ...]
    mu_star: np.ndarray
    """Mean |elementary effect| per parameter -- factor importance."""
    sigma: np.ndarray
    """Std of elementary effects -- proxy for non-linearity / interactions."""
    n_trajectories: int
    n_calls: int


def morris_elementary_effects(
    sim_fn: Callable[[np.ndarray], float],
    low: np.ndarray,
    high: np.ndarray,
    *,
    parameter_names: tuple[str, ...] | None = None,
    n_trajectories: int = 20,
    grid_levels: int = 4,
    seed: int | None = 0,
) -> MorrisResult:
    """Morris one-at-a-time elementary effects.

    Each trajectory is a path through ``d + 1`` points where exactly one
    coordinate changes between consecutive points. Cost: ``n_trajectories
    * (d + 1)`` simulator calls.

    ``grid_levels`` is the number of discrete levels per dimension
    (classical Morris uses 4). ``delta = grid_levels / (2 * (grid_levels
    - 1))`` in normalised space; we scale by ``(high - low)`` for the
    user-facing jump size.
    """
    low = np.asarray(low, dtype=np.float64)
    high = np.asarray(high, dtype=np.float64)
    d = low.shape[0]
    if parameter_names is None:
        parameter_names = tuple(f"x{i}" for i in range(d))
    rng = np.random.default_rng(seed)
    delta_u = grid_levels / (2.0 * (grid_levels - 1))
    delta_scaled = delta_u * (high - low)

    ees: list[np.ndarray] = []
    total_calls = 0
    for _ in range(n_trajectories):
        # Start at a random grid point
        start_u = rng.choice(grid_levels, size=d) / (grid_levels - 1)
        start = low + start_u * (high - low)
        order = rng.permutation(d)
        signs = rng.choice(np.array([-1.0, 1.0]), size=d)
        x = start.copy()
        y_prev = sim_fn(x)
        total_calls += 1
        traj_ees = np.zeros(d)
        for i in order:
            step = signs[i] * delta_scaled[i]
            x_new = x.copy()
            x_new[i] = np.clip(x_new[i] + step, low[i], high[i])
            y_new = sim_fn(x_new)
            total_calls += 1
            actual_step = x_new[i] - x[i]
            if abs(actual_step) > 1e-12:
                traj_ees[i] = (y_new - y_prev) / actual_step
            x, y_prev = x_new, y_new
        ees.append(traj_ees)

    E = np.stack(ees, axis=0)  # (n_trajectories, d)
    mu_star = np.mean(np.abs(E), axis=0)
    sigma = np.std(E, axis=0, ddof=1) if n_trajectories >= 2 else np.zeros(d)
    return MorrisResult(
        parameter_names=tuple(parameter_names),
        mu_star=mu_star,
        sigma=sigma,
        n_trajectories=n_trajectories,
        n_calls=total_calls,
    )
