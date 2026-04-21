"""Common random numbers (CRN) — PRNG key discipline for the kernel.

JAX PRNG state is explicit: every random operation takes a key. For SMM /
HM / SBI we need **CRN-paired** simulations — two runs that differ only in
``params`` must use the *same* randomness so the difference reflects the
parameter change, not the sample. This module defines the conventions.

Key conventions
---------------

* A single **root key** (``jax.random.PRNGKey(seed)``) uniquely identifies
  a CRN realisation. Pass the same root key to two runs -> identical
  randomness everywhere.
* The kernel splits the root into a :class:`CRNKeys` pytree with one key
  per **draw kind**. Each draw kind is further split per period inside
  the scan. Draw kinds currently used (all scalar fields of
  :class:`CRNKeys`):

  - ``choice`` — Gumbel noise for MNL sampling if a stochastic-choice
    variant is enabled in the future.
  - ``exposure`` — reserved; per-agent reach/frequency jitter.
  - ``state`` — reserved; per-agent state noise (for variants that
    sample agent-level shocks).
* Per-period keys are produced by ``jax.random.split(k, horizon)``; per
  agent keys within a period are obtained by
  ``jax.random.split(period_key, n_agents)``. This ordering guarantees
  that vmapping over the root key axis yields independent CRN streams
  without any re-split across agents being spuriously correlated.
* **Vmap over the root key axis** is the blessed way to produce
  independent seeds for K-seed averaging (T3.27) — the kernel already
  supports it because ``key: PRNGKeyArray`` is a leaf of its signature.

Reproducibility checks are in ``tests/unit/test_kernel.py::test_kernel_is_deterministic_given_key``
and ``test_vmap_over_keys_returns_batched_output``.
"""

from __future__ import annotations

import equinox as eqx
import jax
from jaxtyping import PRNGKeyArray

_DRAW_KINDS: tuple[str, ...] = ("choice", "exposure", "state")


class CRNKeys(eqx.Module):
    """PRNG key bundle, one scalar key per draw kind.

    Kernel modules receive this and further split as needed (e.g., per
    period, per agent). Keeping the bundle flat (not nested per period)
    makes vmap over the root key transparent.
    """

    choice: PRNGKeyArray
    exposure: PRNGKeyArray
    state: PRNGKeyArray


def split_root_key(key: PRNGKeyArray) -> CRNKeys:
    """Canonical split of a root key into one key per draw kind.

    Deterministic: the same root key always produces the same :class:`CRNKeys`,
    so two runs with equal roots share bitwise-identical randomness everywhere.
    """
    parts = jax.random.split(key, len(_DRAW_KINDS))
    return CRNKeys(choice=parts[0], exposure=parts[1], state=parts[2])


def per_period_keys(key: PRNGKeyArray, horizon: int) -> PRNGKeyArray:
    """Split ``key`` into ``horizon`` independent per-period keys.

    Shape: ``[horizon, 2]`` (JAX PRNG key shape in the default
    threefry implementation is ``(2,)`` per key). Use inside a
    :func:`jax.lax.scan` by xs-ing this array.
    """
    return jax.random.split(key, horizon)


def per_agent_keys(period_key: PRNGKeyArray, n_agents: int) -> PRNGKeyArray:
    """Split a per-period key into per-agent keys. Shape ``[n_agents, 2]``."""
    return jax.random.split(period_key, n_agents)


__all__ = [
    "CRNKeys",
    "per_agent_keys",
    "per_period_keys",
    "split_root_key",
]
