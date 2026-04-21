"""Gaussian-process emulator between HM waves (T3.24).

Minimal JAX-native RBF GP: fit on the current NROY (theta, moment) pairs,
predict mean + predictive variance at a test grid. The emulator lets wave
k+1 propose candidates biased toward high-likelihood regions *without*
running the expensive simulator on every proposal.

Why no scikit-learn: the whole stack is pure-JAX and we'd rather not pull
a large C-backed dep for a 50-line RBF. Accuracy target is modest (RMSE
< 5% on held-out NROY points within the NROY region); a raw RBF with a
small Cholesky is enough.

Limitations
-----------
* **Per-moment GP.** We fit one GP per moment dimension. For ``M`` in the
  hundreds this is fine because ``N`` (NROY size) is typically 200-2000
  and the Cholesky is O(N^3) independent of M. For huge M, reduce via
  the moment-sensitivity screen first.
* **Isotropic RBF.** Fine for preliminary proposals. A full ARD kernel
  per-parameter length scale is a follow-up.
* **No hyperparameter learning.** Length scale is heuristic
  (median pairwise distance in theta-space); variance defaults match the
  residual variance. Good enough for narrowing proposals; not for
  publishing a posterior.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import jax.scipy.linalg as jsl
from jaxtyping import Array, Float

__all__ = ["RBFGP", "fit_rbf_gp"]


@dataclass(frozen=True)
class RBFGP:
    """Fitted single-output RBF GP with precomputed Cholesky."""

    X_train: Float[Array, "N D"]
    y_train: Float[Array, "N"]
    length_scale: float
    signal_var: float
    noise_var: float
    L: Float[Array, "N N"]
    """Cholesky of ``K + noise * I``."""
    alpha: Float[Array, "N"]
    """``L^-T L^-1 y`` — precomputed for O(N) prediction."""

    def predict(
        self, X_test: Float[Array, "T D"]
    ) -> tuple[Float[Array, "T"], Float[Array, "T"]]:
        """Return posterior mean + variance at ``X_test``."""
        K_star = _rbf_kernel(X_test, self.X_train, self.length_scale, self.signal_var)
        mean = K_star @ self.alpha
        # v = L^-1 K_star^T; var_star = k(x,x) - sum v^2
        v = jsl.solve_triangular(self.L, K_star.T, lower=True)
        diag_self = jnp.full((X_test.shape[0],), self.signal_var)
        var = diag_self - jnp.sum(v * v, axis=0)
        var = jnp.clip(var, 1e-12)
        return jnp.asarray(mean), jnp.asarray(var)


def _rbf_kernel(
    X: Float[Array, "N D"],
    Y: Float[Array, "M D"],
    length_scale: float,
    signal_var: float,
) -> Float[Array, "N M"]:
    """Isotropic RBF kernel matrix ``K[i,j] = signal_var * exp(-||x_i - y_j||^2 / (2 l^2))``."""
    # Broadcast squared distances
    X2 = jnp.sum(X * X, axis=1, keepdims=True)
    Y2 = jnp.sum(Y * Y, axis=1, keepdims=True)
    cross = X @ Y.T
    sq = X2 - 2 * cross + Y2.T
    sq = jnp.clip(sq, 0.0)
    return jnp.asarray(signal_var * jnp.exp(-sq / (2.0 * length_scale * length_scale)))


def fit_rbf_gp(
    X_train: Float[Array, "N D"],
    y_train: Float[Array, "N"],
    *,
    length_scale: float | None = None,
    signal_var: float | None = None,
    noise_var: float = 1e-4,
) -> RBFGP:
    """Fit an RBF GP with heuristic hyperparameters.

    * ``length_scale`` defaults to the median Euclidean distance between
      training inputs (classic heuristic).
    * ``signal_var`` defaults to the variance of ``y_train``.
    * ``noise_var`` is a small jitter (not a learned nugget) to keep
      Cholesky numerically stable.
    """
    N = X_train.shape[0]
    if N < 2:
        raise ValueError(f"need at least 2 training points, got {N}")
    if length_scale is None:
        # Median of upper-triangle pairwise distances (no numpy random)
        diffs = X_train[:, None, :] - X_train[None, :, :]
        dists = jnp.sqrt(jnp.sum(diffs * diffs, axis=-1))
        # Exclude diagonal; use off-diagonal median
        iu = jnp.triu_indices(N, k=1)
        off = dists[iu]
        length_scale = float(jnp.median(off))
        if length_scale <= 0:
            length_scale = 1.0
    if signal_var is None:
        sv = float(jnp.var(y_train))
        signal_var = sv if sv > 0 else 1.0

    K = _rbf_kernel(X_train, X_train, length_scale, signal_var)
    K = K + noise_var * jnp.eye(N)
    L = jnp.linalg.cholesky(K)
    # alpha = K^-1 y
    z = jsl.solve_triangular(L, y_train, lower=True)
    alpha = jsl.solve_triangular(L.T, z, lower=False)
    return RBFGP(
        X_train=X_train,
        y_train=y_train,
        length_scale=length_scale,
        signal_var=signal_var,
        noise_var=noise_var,
        L=L,
        alpha=alpha,
    )
