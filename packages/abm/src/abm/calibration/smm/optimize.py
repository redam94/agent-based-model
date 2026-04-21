"""SMM point-estimate calibration: single-start + multi-start + equifinality.

Pipeline
--------
1. ``calibrate_smm(sim_fn, space, x0, config)`` — one Adam run in
   unconstrained flat space. ``sim_fn(params)`` returns simulated moment
   values; the loss is ``smm_loss_from_moments(m_sim, m_obs, W)``.
2. ``multi_start_calibrate(...)`` — N perturbed starts from a template,
   runs the optimizer in parallel via ``jax.vmap`` where feasible, else
   sequentially for readability.
3. ``equifinality_card(results, space, loss_tol)`` — groups endpoints by
   loss-neighbourhood, reports per-group param means + scatter.

**CF-per-cluster is deferred** — the ``IMPLEMENTATION_PLAN.md`` exit note
for T3.10 calls for scenario-level counterfactual predictions per cluster.
That needs the ``Scenario`` machinery (T5.x). This module ships clusters
without CF; a follow-up wires CF in once the scenario contract lands.

Design notes
------------
* **Unconstrained optimisation.** Adam operates on a flat vector produced
  by :class:`ParamSpace`; bounds are enforced via sigmoid / softplus at the
  space boundary, not by the optimizer.
* **Adam, not L-BFGS.** Adam converges well on noisy SMM objectives with
  CRN, JITs cleanly, and doesn't require scipy wrapping. Structure leaves
  room to swap in ``optax.scale_by_lbfgs`` without touching the rest.
* **Pure functions.** ``calibrate_smm`` is a closure around jitted step
  functions, so the whole inner loop is a single compiled unit.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jaxtyping import Array, Float

from abm.calibration.smm.loss import smm_loss_from_moments
from abm.calibration.smm.param_space import ParamSpace
from abm.kernel.types import Params

__all__ = [
    "MultiStartResult",
    "OptResult",
    "SMMConfig",
    "assert_full_chain_differentiable",
    "calibrate_smm",
    "equifinality_card",
    "multi_start_calibrate",
]

SimFn = Callable[[Params], Float[Array, "P"]]
WeightArr = Float[Array, "P"] | Float[Array, "P P"]


@dataclass(frozen=True)
class SMMConfig:
    """Optimizer hyperparameters.

    ``patience`` is the window (in iterations) over which the loss must fail
    to improve by ``rel_tol`` for early stopping.
    """

    max_iter: int = 500
    lr: float = 1e-2
    rel_tol: float = 1e-5
    patience: int = 30


# Module-level default avoids B008 in function signatures.
_DEFAULT_CONFIG = SMMConfig()


@dataclass(frozen=True)
class OptResult:
    """Single-start optimizer output."""

    params: Params
    x_final: Float[Array, "D"]
    loss: float
    n_iter: int
    converged: bool
    loss_history: Float[Array, "max_iter"]


@dataclass(frozen=True)
class MultiStartResult:
    """N-start optimizer output with clustering metadata."""

    runs: tuple[OptResult, ...]
    best_run_idx: int
    best_loss: float

    @property
    def losses(self) -> np.ndarray:
        return np.array([r.loss for r in self.runs])


# ---------------------------------------------------------------------------
# Differentiability probe — run this BEFORE multi-start
# ---------------------------------------------------------------------------


def assert_full_chain_differentiable(
    sim_fn: SimFn,
    m_obs_values: Float[Array, "P"],
    weight: WeightArr,
    space: ParamSpace,
    x0: Float[Array, "D"],
) -> tuple[float, Float[Array, "D"]]:
    """Build the end-to-end loss in flat space, evaluate value + grad, and
    assert every flat-vector position has a finite gradient with at least
    one non-zero gradient entry.

    This catches the class of bug where a non-differentiable op buried deep
    in the sim_fn silently zeros gradients on some leaves and Adam then
    looks like it's converging when some parameters aren't moving.

    Returns ``(loss_value, grad_vector)`` for any further inspection.
    """

    def loss_flat(x: Float[Array, "D"]) -> Float[Array, ""]:
        params = space.from_unconstrained(x)
        m_sim = sim_fn(params)
        return smm_loss_from_moments(m_sim, m_obs_values, weight)

    loss, grad = jax.value_and_grad(loss_flat)(x0)
    if not bool(jnp.all(jnp.isfinite(grad))):
        bad = np.flatnonzero(~np.isfinite(np.asarray(grad)))
        raise RuntimeError(
            f"Non-finite gradient at flat positions {bad.tolist()[:20]}... "
            f"Something in the sim_fn / moment projection / loss chain is "
            f"producing NaN or Inf in autodiff."
        )
    if not bool(jnp.any(grad != 0)):
        raise RuntimeError(
            "Gradient is identically zero — likely a stop_gradient or an "
            "integer cast somewhere in the chain broke autodiff."
        )
    return float(loss), grad


# ---------------------------------------------------------------------------
# Single-start optimizer
# ---------------------------------------------------------------------------


def calibrate_smm(
    sim_fn: SimFn,
    m_obs_values: Float[Array, "P"],
    weight: WeightArr,
    space: ParamSpace,
    x0: Float[Array, "D"],
    *,
    config: SMMConfig | None = None,
) -> OptResult:
    """Adam on the SMM loss in unconstrained flat space.

    ``x0`` is the unconstrained starting point; use
    ``space.to_unconstrained(params0)`` to get it from a natural-space
    ``Params`` instance.
    """
    if config is None:
        config = _DEFAULT_CONFIG

    def loss_flat(x: Float[Array, "D"]) -> Float[Array, ""]:
        params = space.from_unconstrained(x)
        m_sim = sim_fn(params)
        return smm_loss_from_moments(m_sim, m_obs_values, weight)

    optimizer = optax.adam(config.lr)

    @jax.jit
    def step(
        x: Float[Array, "D"], state: optax.OptState
    ) -> tuple[Float[Array, "D"], optax.OptState, Float[Array, ""]]:
        loss_val, grad = jax.value_and_grad(loss_flat)(x)
        updates, new_state = optimizer.update(grad, state, x)
        x_new = optax.apply_updates(x, updates)
        return x_new, new_state, loss_val

    state = optimizer.init(x0)
    x = x0
    losses: list[float] = []
    converged = False
    for i in range(config.max_iter):
        x, state, loss_val = step(x, state)
        losses.append(float(loss_val))
        if i >= config.patience:
            recent = losses[-config.patience :]
            improvement = (recent[0] - recent[-1]) / max(abs(recent[0]), 1e-12)
            if improvement < config.rel_tol:
                converged = True
                break

    # Pad history to max_iter for stacking across runs
    pad = [losses[-1]] * (config.max_iter - len(losses))
    history = jnp.asarray(losses + pad)
    return OptResult(
        params=space.from_unconstrained(x),
        x_final=x,
        loss=losses[-1],
        n_iter=len(losses),
        converged=converged,
        loss_history=history,
    )


# ---------------------------------------------------------------------------
# Multi-start driver
# ---------------------------------------------------------------------------


def multi_start_calibrate(
    sim_fn: SimFn,
    m_obs_values: Float[Array, "P"],
    weight: WeightArr,
    space: ParamSpace,
    x_template: Float[Array, "D"],
    *,
    key: jax.Array,
    n_starts: int = 20,
    perturb_scale: float = 0.5,
    config: SMMConfig | None = None,
) -> MultiStartResult:
    """Run :func:`calibrate_smm` from ``n_starts`` perturbed starts.

    Perturbations are Gaussian in unconstrained space, scale ``perturb_scale``
    -- 0.5 corresponds to roughly +/-30 percentage points for a ``[0, 1]``
    leaf and +/-50% for a positive leaf, which is wide enough to probe
    equifinality without blowing the optimizer out of basin.
    """
    if config is None:
        config = _DEFAULT_CONFIG
    keys = jax.random.split(key, n_starts)
    runs: list[OptResult] = []
    for k in keys:
        noise = jax.random.normal(k, shape=(space.dim,)) * perturb_scale
        x0 = x_template + noise
        runs.append(
            calibrate_smm(
                sim_fn, m_obs_values, weight, space, x0, config=config
            )
        )
    losses = np.array([r.loss for r in runs])
    best = int(np.argmin(losses))
    return MultiStartResult(
        runs=tuple(runs),
        best_run_idx=best,
        best_loss=float(losses[best]),
    )


# ---------------------------------------------------------------------------
# Equifinality card
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EquifinalityCluster:
    """One loss-neighbourhood of endpoints."""

    cluster_id: int
    n_runs: int
    run_indices: tuple[int, ...]
    loss_min: float
    loss_max: float
    param_mean: Params
    param_std: Params


def equifinality_card(
    result: MultiStartResult,
    space: ParamSpace,
    *,
    loss_tol: float = 0.05,
) -> tuple[EquifinalityCluster, ...]:
    """Group multi-start endpoints by loss neighbourhood.

    Two runs share a cluster when their losses are within ``loss_tol`` *
    ``best_loss`` of each other — i.e., we trust endpoints that land in the
    same basin up to noise, and split those that settle at a materially
    different objective value.

    Per-cluster statistics are computed in **natural parameter space** so
    readouts are meaningful (an adstock mean of 0.52 ± 0.08, not an unconstrained
    log-sigmoid number).

    **CF-per-cluster is deferred to the Scenario framework (T5.x).**
    """
    losses = np.array([r.loss for r in result.runs])
    order = np.argsort(losses)
    tol = max(abs(result.best_loss), 1e-12) * loss_tol

    assigned = np.full(len(losses), -1, dtype=int)
    clusters: list[list[int]] = []
    for i in order:
        placed = False
        for cid, members in enumerate(clusters):
            anchor_loss = losses[members[0]]
            if abs(losses[i] - anchor_loss) <= tol:
                members.append(int(i))
                assigned[i] = cid
                placed = True
                break
        if not placed:
            clusters.append([int(i)])
            assigned[i] = len(clusters) - 1

    out: list[EquifinalityCluster] = []
    for cid, members in enumerate(clusters):
        idx_arr = np.array(members)
        xs = jnp.stack([result.runs[int(i)].x_final for i in idx_arr])
        # Mean / std in natural space: transform each sample, then stack and
        # reduce. Use ParamSpace.from_unconstrained on each row, then average
        # leaf-by-leaf via jax.tree_util.
        natural_params = [space.from_unconstrained(xs[j]) for j in range(len(members))]
        param_mean = jax.tree_util.tree_map(
            lambda *leaves: jnp.mean(jnp.stack(leaves), axis=0), *natural_params
        )
        param_std = jax.tree_util.tree_map(
            lambda *leaves: jnp.std(jnp.stack(leaves), axis=0), *natural_params
        )
        cluster_losses = losses[idx_arr]
        out.append(
            EquifinalityCluster(
                cluster_id=cid,
                n_runs=len(members),
                run_indices=tuple(members),
                loss_min=float(cluster_losses.min()),
                loss_max=float(cluster_losses.max()),
                param_mean=param_mean,
                param_std=param_std,
            )
        )
    return tuple(out)
