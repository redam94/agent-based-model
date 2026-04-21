"""JAX-native observation families used by the SMM loss and SBI likelihood.

Each family is an :class:`equinox.Module` (pytree) so its parameters traverse
under ``jax.grad`` / ``jax.vmap`` / ``jax.jit`` transparently, and exposes
``log_prob``, ``sample``, ``mean``, ``variance`` with consistent shape semantics.

Conventions
-----------
* Parameters are stored in **unconstrained** form (logit_p, log_sigma, logits)
  so downstream optimisation / flow training doesn't need a transform on top.
* ``log_prob(y)`` is fully differentiable in the parameters.
* ``sample(key)`` returns one draw with the broadcast shape of the parameters.
* ``mean`` / ``variance`` are closed form except for :class:`LogitNormal`,
  which uses Gauss-Hermite quadrature (deterministic, differentiable).

We intentionally avoid a full distribution-object framework (distrax / numpyro)
at this point — NumPyro is broken on JAX 0.10 and these four families cover
the observation layer for SMM, SBI, and HMC paths.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy.special as jss
import numpy as np
from jaxtyping import Array, Float, PRNGKeyArray

__all__ = ["Binomial", "LogNormal", "LogitNormal", "Multinomial"]


# ---------------------------------------------------------------------------
# Gauss-Hermite quadrature constants for LogitNormal moments
# ---------------------------------------------------------------------------
# 21 nodes is enough for <1e-6 abs error on E[sigmoid(Z)] across sigma ∈ [0.05,
# 2.0] — the regime that covers every plausible survey-share observation.

_GH_N = 21
_nodes_np, _weights_np = np.polynomial.hermite.hermgauss(_GH_N)
_GH_NODES = jnp.asarray(_nodes_np)
_GH_WEIGHTS = jnp.asarray(_weights_np) / jnp.sqrt(jnp.pi)
_SQRT2 = jnp.sqrt(2.0)


class Binomial(eqx.Module):
    """Survey-style count observation: ``y ~ Binomial(n, p)`` with logit p.

    Both ``n`` and ``logit_p`` are arrays with matching broadcast shape; the
    plate structure (brand x region x period, say) lives in that shape. ``n``
    is float so the same instance broadcasts cleanly across cells with
    different panel sizes.
    """

    n: Float[Array, "..."]
    logit_p: Float[Array, "..."]

    @property
    def p(self) -> Float[Array, "..."]:
        return jax.nn.sigmoid(self.logit_p)

    def mean(self) -> Float[Array, "..."]:
        return self.n * self.p

    def variance(self) -> Float[Array, "..."]:
        p = self.p
        return self.n * p * (1.0 - p)

    def log_prob(self, y: Float[Array, "..."]) -> Float[Array, "..."]:
        log_p = -jax.nn.softplus(-self.logit_p)
        log_1mp = -jax.nn.softplus(self.logit_p)
        log_binom = (
            jss.gammaln(self.n + 1.0)
            - jss.gammaln(y + 1.0)
            - jss.gammaln(self.n - y + 1.0)
        )
        return log_binom + y * log_p + (self.n - y) * log_1mp

    def sample(self, key: PRNGKeyArray) -> Float[Array, "..."]:
        return jax.random.binomial(key, self.n, self.p)


class LogNormal(eqx.Module):
    """Sales / revenue observation on log scale: ``log y ~ Normal(mu, sigma)``.

    Useful for strictly positive kernel outputs whose residuals are closer to
    log-normal than normal. ``log_sigma`` is stored so sigma stays positive
    under unconstrained optimisation.
    """

    mu: Float[Array, "..."]
    log_sigma: Float[Array, "..."]

    @property
    def sigma(self) -> Float[Array, "..."]:
        return jnp.exp(self.log_sigma)

    def mean(self) -> Float[Array, "..."]:
        s = self.sigma
        return jnp.exp(self.mu + 0.5 * s * s)

    def variance(self) -> Float[Array, "..."]:
        s2 = self.sigma * self.sigma
        return (jnp.exp(s2) - 1.0) * jnp.exp(2.0 * self.mu + s2)

    def log_prob(self, y: Float[Array, "..."]) -> Float[Array, "..."]:
        log_y = jnp.log(y)
        z = (log_y - self.mu) / self.sigma
        return -0.5 * z * z - log_y - self.log_sigma - 0.5 * jnp.log(2.0 * jnp.pi)

    def sample(self, key: PRNGKeyArray) -> Float[Array, "..."]:
        shape = jnp.broadcast_shapes(self.mu.shape, self.log_sigma.shape)
        eps = jax.random.normal(key, shape=shape)
        return jnp.exp(self.mu + self.sigma * eps)


class LogitNormal(eqx.Module):
    """Share observation: ``y = sigmoid(z), z ~ Normal(mu, sigma)``.

    Used for bounded shares in (0, 1) where Binomial isn't appropriate (no
    panel size available, or continuous survey percentages). Mean/variance
    have no closed form; :meth:`mean` / :meth:`variance` use Gauss-Hermite
    quadrature with 21 nodes.
    """

    mu: Float[Array, "..."]
    log_sigma: Float[Array, "..."]

    @property
    def sigma(self) -> Float[Array, "..."]:
        return jnp.exp(self.log_sigma)

    def _gh_sigmoid(self) -> Float[Array, "..."]:
        # Returns sigmoid(mu + sigma * sqrt(2) * node_j) with GH axis prepended.
        shape = jnp.broadcast_shapes(self.mu.shape, self.log_sigma.shape)
        mu = jnp.broadcast_to(self.mu, shape)
        sigma = jnp.broadcast_to(self.sigma, shape)
        nodes = _GH_NODES.reshape((_GH_N,) + (1,) * len(shape))
        z = mu[None, ...] + sigma[None, ...] * _SQRT2 * nodes
        return jax.nn.sigmoid(z)

    def mean(self) -> Float[Array, "..."]:
        p = self._gh_sigmoid()
        w = _GH_WEIGHTS.reshape((_GH_N,) + (1,) * (p.ndim - 1))
        return jnp.sum(w * p, axis=0)

    def variance(self) -> Float[Array, "..."]:
        p = self._gh_sigmoid()
        w = _GH_WEIGHTS.reshape((_GH_N,) + (1,) * (p.ndim - 1))
        m = jnp.sum(w * p, axis=0)
        m2 = jnp.sum(w * p * p, axis=0)
        return m2 - m * m

    def log_prob(self, y: Float[Array, "..."]) -> Float[Array, "..."]:
        logit_y = jnp.log(y) - jnp.log1p(-y)
        z = (logit_y - self.mu) / self.sigma
        # log p(y) = log Normal(logit y; mu, sigma) - log(y) - log(1 - y)
        normal_lp = -0.5 * z * z - self.log_sigma - 0.5 * jnp.log(2.0 * jnp.pi)
        return normal_lp - jnp.log(y) - jnp.log1p(-y)

    def sample(self, key: PRNGKeyArray) -> Float[Array, "..."]:
        shape = jnp.broadcast_shapes(self.mu.shape, self.log_sigma.shape)
        eps = jax.random.normal(key, shape=shape)
        return jax.nn.sigmoid(self.mu + self.sigma * eps)


class Multinomial(eqx.Module):
    """Categorical counts over the last axis of ``logits``.

    ``y[..., c]`` are non-negative counts summing to ``n`` along the last axis.
    ``p`` is ``softmax(logits, axis=-1)``. Plate shape lives in the leading
    dims of ``logits``.
    """

    n: Float[Array, "..."]
    logits: Float[Array, "... C"]

    @property
    def p(self) -> Float[Array, "... C"]:
        return jax.nn.softmax(self.logits, axis=-1)

    def mean(self) -> Float[Array, "... C"]:
        return self.n[..., None] * self.p

    def variance(self) -> Float[Array, "... C"]:
        p = self.p
        return self.n[..., None] * p * (1.0 - p)

    def covariance(self) -> Float[Array, "... C C"]:
        """Full covariance matrix ``n * (diag(p) - p p^T)``."""
        p = self.p
        c = p.shape[-1]
        diag = p[..., :, None] * jnp.eye(c)
        outer = p[..., :, None] * p[..., None, :]
        return self.n[..., None, None] * (diag - outer)

    def log_prob(self, y: Float[Array, "... C"]) -> Float[Array, "..."]:
        log_p = jax.nn.log_softmax(self.logits, axis=-1)
        log_factorial = jss.gammaln(self.n + 1.0) - jnp.sum(
            jss.gammaln(y + 1.0), axis=-1
        )
        return log_factorial + jnp.sum(y * log_p, axis=-1)

    def sample(self, key: PRNGKeyArray) -> Float[Array, "... C"]:
        return jnp.asarray(jax.random.multinomial(key, self.n, self.p))
