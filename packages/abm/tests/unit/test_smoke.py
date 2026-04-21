"""Smoke test: package imports and JAX works at CPU (when the inference extra is installed)."""

from __future__ import annotations

import pytest


def test_package_imports() -> None:
    import abm

    assert abm.__version__ == "0.0.1"


def test_jax_cpu_available() -> None:
    jax = pytest.importorskip("jax", reason="requires abm[inference] extra")
    import jax.numpy as jnp

    y = jax.jit(lambda x: jnp.sum(x**2))(jnp.arange(4, dtype=jnp.float32))
    assert float(y) == 14.0
