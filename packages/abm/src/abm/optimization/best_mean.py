"""Best-mean counterfactual optimisation (T5.9a).

Maximise ``E_posterior[KPI(x, theta)]`` over a budget-constrained
allocation ``x``. Expected KPI is estimated by Monte Carlo over posterior
theta samples -- vmap across the posterior so every optimiser step
evaluates ``n_posterior`` sims in parallel.

Parameterisation
----------------
Allocations are non-negative and sum to ``total_budget``. Rather than
enforce the simplex via projection or a barrier, we optimise
unconstrained logits and map them through ``softmax * total_budget``.
Adam on logits works cleanly; the allocation is always feasible by
construction.

Scope
-----
This module ships the *best-mean* mode only. The *robust minimax* mode
(``argmax_x min_{theta in NROY} KPI(x, theta)``) is genuinely different
in solver structure (non-smooth at the inner minimum, CMA-ES territory)
and lands in a follow-up as T5.9b.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jaxtyping import Array, Float

from abm.calibration.smm.param_space import ParamSpace
from abm.kernel.types import Params

__all__ = ["BestMeanConfig", "BestMeanResult", "optimise_best_mean"]


# Per-posterior-sample KPI at a given allocation:
#   (allocation: Float[D_alloc], theta: Params) -> Float[scalar]
KPIFromAllocation = Callable[[Float[Array, "D"], Params], Float[Array, ""]]


@dataclass(frozen=True)
class BestMeanConfig:
    max_iter: int = 300
    lr: float = 5e-2
    rel_tol: float = 1e-5
    patience: int = 30
    n_posterior_samples: int = 64
    """MC size for the expectation; trades noise against per-step cost."""
    seed: int = 0


@dataclass(frozen=True)
class BestMeanResult:
    allocation: np.ndarray
    """Final allocation vector (``D_alloc``) in the simplex scaled to budget."""
    logits: np.ndarray
    """Final unconstrained logits -- useful for warm starts."""
    expected_kpi: float
    """``E_posterior[KPI]`` at the final allocation."""
    n_iter: int
    converged: bool
    loss_history: np.ndarray


def _softmax_allocation(
    logits: Float[Array, "D"], total_budget: float
) -> Float[Array, "D"]:
    return total_budget * jax.nn.softmax(logits)


def optimise_best_mean(
    kpi_fn: KPIFromAllocation,
    posterior_samples_flat: np.ndarray,
    space: ParamSpace,
    *,
    n_alloc: int,
    total_budget: float,
    initial_logits: np.ndarray | None = None,
    config: BestMeanConfig | None = None,
) -> BestMeanResult:
    """Maximise ``E_posterior[kpi_fn(alloc, theta)]`` over allocations.

    Parameters
    ----------
    kpi_fn
        ``(allocation, params) -> scalar KPI``. Must be differentiable
        in ``allocation``; no gradient is taken through ``params``.
    posterior_samples_flat
        ``(S, D_params)`` posterior samples in unconstrained flat space.
        A random subset of size ``n_posterior_samples`` is drawn each
        run (different subset for each ``config.seed``).
    space
        :class:`ParamSpace` used to unflatten theta samples.
    n_alloc
        Number of allocation cells (channels, periods, etc.).
    total_budget
        Sum constraint on the allocation; enforced via softmax.
    initial_logits
        Warm start; default is all zeros (uniform allocation).
    """
    if config is None:
        config = BestMeanConfig()
    if posterior_samples_flat.ndim != 2:
        raise ValueError(
            f"posterior_samples_flat must be (S, D_params), got "
            f"{posterior_samples_flat.shape}"
        )

    rng = np.random.default_rng(config.seed)
    n_avail = posterior_samples_flat.shape[0]
    n_mc = min(config.n_posterior_samples, n_avail)
    idx = rng.choice(n_avail, size=n_mc, replace=False)
    theta_sub_flat = jnp.asarray(posterior_samples_flat[idx])

    # Unflatten every subsample once and stack into a batched Params.
    theta_batch = jax.vmap(space.from_unconstrained)(theta_sub_flat)

    # For autodiff over the allocation we need the mean KPI as a scalar
    # function of logits only; Params is traced as a leaf constant.
    def neg_expected_kpi(logits: Float[Array, "D_alloc"]) -> Float[Array, ""]:
        alloc = _softmax_allocation(logits, total_budget)
        # vmap kpi_fn across the theta axis; allocation is shared.
        per_sample = jax.vmap(lambda p: kpi_fn(alloc, p))(theta_batch)
        return jnp.asarray(-per_sample.mean())

    grad_fn = jax.value_and_grad(neg_expected_kpi)
    optimizer = optax.adam(config.lr)

    if initial_logits is None:
        logits = jnp.zeros((n_alloc,))
    else:
        logits = jnp.asarray(initial_logits)
        if logits.shape != (n_alloc,):
            raise ValueError(
                f"initial_logits shape {logits.shape} != ({n_alloc},)"
            )
    state = optimizer.init(logits)

    @jax.jit
    def step(
        logits: Float[Array, "D_alloc"], state: optax.OptState
    ) -> tuple[Float[Array, "D_alloc"], optax.OptState, Float[Array, ""]]:
        loss_val, grad = grad_fn(logits)
        updates, new_state = optimizer.update(grad, state, logits)
        logits_new = optax.apply_updates(logits, updates)
        return logits_new, new_state, loss_val

    losses: list[float] = []
    converged = False
    for i in range(config.max_iter):
        logits, state, loss_val = step(logits, state)
        losses.append(float(loss_val))
        if i >= config.patience:
            recent = losses[-config.patience:]
            rel_improv = (recent[0] - recent[-1]) / max(abs(recent[0]), 1e-12)
            if rel_improv < config.rel_tol:
                converged = True
                break

    final_alloc = np.asarray(_softmax_allocation(logits, total_budget))
    expected_kpi_final = -losses[-1]
    return BestMeanResult(
        allocation=final_alloc,
        logits=np.asarray(logits),
        expected_kpi=expected_kpi_final,
        n_iter=len(losses),
        converged=converged,
        loss_history=np.asarray(losses),
    )
