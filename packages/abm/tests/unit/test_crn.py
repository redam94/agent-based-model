"""Tests for CRN key discipline."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from abm.kernel.crn import (
    CRNKeys,
    per_agent_keys,
    per_period_keys,
    split_root_key,
)


def test_split_root_deterministic() -> None:
    """Same root key -> same CRNKeys bundle."""
    a = split_root_key(jax.random.PRNGKey(42))
    b = split_root_key(jax.random.PRNGKey(42))
    assert jnp.array_equal(a.choice, b.choice)
    assert jnp.array_equal(a.exposure, b.exposure)
    assert jnp.array_equal(a.state, b.state)


def test_split_root_distinct_between_kinds() -> None:
    """Different draw kinds must get different keys."""
    ck = split_root_key(jax.random.PRNGKey(0))
    assert not jnp.array_equal(ck.choice, ck.exposure)
    assert not jnp.array_equal(ck.choice, ck.state)
    assert not jnp.array_equal(ck.exposure, ck.state)


def test_split_root_distinct_across_seeds() -> None:
    """Different root keys propagate to different per-kind keys."""
    a = split_root_key(jax.random.PRNGKey(1))
    b = split_root_key(jax.random.PRNGKey(2))
    assert not jnp.array_equal(a.choice, b.choice)


def test_per_period_key_shape_and_reproducibility() -> None:
    key = jax.random.PRNGKey(0)
    keys1 = per_period_keys(key, horizon=10)
    keys2 = per_period_keys(key, horizon=10)
    assert keys1.shape == (10, 2)
    assert jnp.array_equal(keys1, keys2)
    # Different periods must produce different keys.
    assert not jnp.array_equal(keys1[0], keys1[1])


def test_per_agent_keys_shape() -> None:
    key = jax.random.PRNGKey(0)
    out = per_agent_keys(key, n_agents=5)
    assert out.shape == (5, 2)


def test_vmap_over_root_key_axis() -> None:
    """vmap over seeds gives independent CRN bundles per replicate."""
    roots = jax.random.split(jax.random.PRNGKey(0), 4)
    bundles = jax.vmap(split_root_key)(roots)
    # Batched pytree: each field has a leading replicate axis.
    assert bundles.choice.shape == (4, 2)
    # Replicates are pairwise distinct.
    for i in range(4):
        for j in range(i + 1, 4):
            assert not jnp.array_equal(bundles.choice[i], bundles.choice[j])


def test_crn_keys_is_pytree() -> None:
    """CRNKeys is a pytree so jax.vmap / jax.jit transparently flatten it."""
    ck = split_root_key(jax.random.PRNGKey(0))
    leaves = jax.tree_util.tree_leaves(ck)
    assert len(leaves) == 3
    for leaf in leaves:
        assert isinstance(leaf, jax.Array)


def test_crnkeys_type_roundtrip() -> None:
    """Constructing CRNKeys directly round-trips through pytree flatten / unflatten."""
    c, e, s = jax.random.split(jax.random.PRNGKey(0), 3)
    ck = CRNKeys(choice=c, exposure=e, state=s)
    leaves, treedef = jax.tree_util.tree_flatten(ck)
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
    assert jnp.array_equal(rebuilt.choice, c)
    assert jnp.array_equal(rebuilt.exposure, e)
    assert jnp.array_equal(rebuilt.state, s)
