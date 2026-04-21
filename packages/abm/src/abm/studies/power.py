"""Power analysis: sample-size curves (T5.6).

Given a simulator and a hypothesis-testing decision rule, estimate the
statistical power (``P(reject | H1)``) as a function of sample size.
Useful for planning A/B-style experiments on top of the ABM: "how many
weeks / regions do we need to observe a 3% lift?".

Generic shape
-------------
* ``sim_under_h0(n, seed)``, ``sim_under_h1(n, seed)`` -- the caller
  supplies simulators for the null and alternative conditions.
* ``test_fn(sample_null, sample_alt) -> bool`` -- returns True when the
  test rejects H0 (i.e., detects the alternative).
* ``power_curve`` runs ``n_replicates`` at each sample size ``n`` and
  reports the fraction of replicates where the test rejected.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

__all__ = ["PowerCurve", "power_curve", "z_test_of_means"]


@dataclass(frozen=True)
class PowerCurve:
    sample_sizes: np.ndarray
    power: np.ndarray
    """Estimated ``P(reject H0 | H1)`` at each sample size."""
    type_i_error: np.ndarray
    """Estimated ``P(reject H0 | H0)`` -- should track the nominal alpha
    across sample sizes if the test is correctly sized."""
    n_replicates: int
    effect_size: float


def power_curve(
    sim_under_h0: Callable[[int, int], np.ndarray],
    sim_under_h1: Callable[[int, int], np.ndarray],
    test_fn: Callable[[np.ndarray], bool],
    sample_sizes: Sequence[int],
    *,
    n_replicates: int = 200,
    effect_size: float = 0.0,
    seed: int | None = 0,
) -> PowerCurve:
    """Estimate power + type-I error at each sample size via MC replication.

    ``sim_under_h0(n, seed)`` / ``sim_under_h1(n, seed)`` each return a
    sample of size ``n`` (any shape -- passed through to ``test_fn``).
    ``test_fn(sample) -> bool`` returns True when the test rejects H0.
    """
    rng = np.random.default_rng(seed)
    ns = np.asarray(sample_sizes, dtype=int)
    power = np.zeros_like(ns, dtype=np.float64)
    type_i = np.zeros_like(ns, dtype=np.float64)
    for i, n in enumerate(ns):
        rejects_h1 = 0
        rejects_h0 = 0
        for _ in range(n_replicates):
            s1 = sim_under_h1(int(n), int(rng.integers(0, 2**31 - 1)))
            if test_fn(s1):
                rejects_h1 += 1
            s0 = sim_under_h0(int(n), int(rng.integers(0, 2**31 - 1)))
            if test_fn(s0):
                rejects_h0 += 1
        power[i] = rejects_h1 / n_replicates
        type_i[i] = rejects_h0 / n_replicates
    return PowerCurve(
        sample_sizes=ns,
        power=power,
        type_i_error=type_i,
        n_replicates=n_replicates,
        effect_size=effect_size,
    )


# ---------------------------------------------------------------------------
# A canned test: two-sample z-test on means. Handy for common power setups.
# ---------------------------------------------------------------------------


def z_test_of_means(
    alpha: float = 0.05, *, sigma: float = 1.0
) -> Callable[[tuple[np.ndarray, np.ndarray]], bool]:
    """Return a two-sample z-test decision function.

    The caller simulates pairs ``(sample_a, sample_b)`` and wraps them
    into a tuple; the returned test rejects ``H0: mu_a == mu_b`` at level
    ``alpha`` assuming known std ``sigma`` in both groups.
    """
    from math import sqrt
    from scipy.stats import norm

    z_crit = float(norm.ppf(1 - alpha / 2))

    def test(sample: tuple[np.ndarray, np.ndarray]) -> bool:
        a, b = sample
        n_a = a.shape[0]
        n_b = b.shape[0]
        se = sigma * sqrt(1 / n_a + 1 / n_b)
        z = (a.mean() - b.mean()) / se
        return bool(abs(z) > z_crit)

    return test
