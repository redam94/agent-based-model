"""Named KPI scalars on ``KernelOutput`` (P5 foundation).

Every study / optimisation in P5 needs a scalar KPI -- a single number
per kernel run that summarises "how good is this outcome?". This module
defines the common KPI catalog so each study doesn't reinvent how to
get a scalar from the kernel.

A KPI is a pure JAX function ``KernelOutput -> Float[Array, ""]``. They
compose with ``jax.vmap`` / ``jax.jit`` / ``jax.grad`` freely, so the
robust-optimisation module can differentiate end-to-end through them.

Built-in KPIs
-------------
* ``total_sales``                -- sum over all (t, b, r).
* ``brand_sales`` (brand, region) -- sum over time for one cell.
* ``final_period_share`` (brand, region) -- share at ``t = T-1``.
* ``average_awareness`` (brand, region) -- mean over time.
* ``roi_proxy`` (brand, spend_tensor) -- total sales / total spend.

Each constructor returns a *bound* KPI function with the indices / args
already closed over, so studies just pass ``kpi_fn: Callable[[KernelOutput], Array[""]]``.
"""

from __future__ import annotations

from collections.abc import Callable

import jax.numpy as jnp
from jaxtyping import Array, Float

from abm.kernel.types import KernelOutput

__all__ = [
    "KPIFn",
    "average_awareness",
    "brand_sales",
    "final_period_share",
    "roi_proxy",
    "total_sales",
]

KPIFn = Callable[[KernelOutput], Float[Array, ""]]


def total_sales() -> KPIFn:
    """Total unit sales summed over (t, b, r)."""

    def kpi(out: KernelOutput) -> Float[Array, ""]:
        return jnp.asarray(out.brand_sales.sum())

    return kpi


def brand_sales(brand: int, region: int = 0) -> KPIFn:
    """Total unit sales for one (brand, region) over time."""

    def kpi(out: KernelOutput) -> Float[Array, ""]:
        return jnp.asarray(out.brand_sales[:, brand, region].sum())

    return kpi


def final_period_share(brand: int, region: int = 0) -> KPIFn:
    """Market share of ``brand`` in ``region`` at the last period."""

    def kpi(out: KernelOutput) -> Float[Array, ""]:
        return jnp.asarray(out.share[-1, brand, region])

    return kpi


def average_awareness(brand: int, region: int = 0) -> KPIFn:
    """Mean awareness for (brand, region) over time."""

    def kpi(out: KernelOutput) -> Float[Array, ""]:
        return jnp.asarray(out.awareness_segment[:, brand, region].mean())

    return kpi


def roi_proxy(
    brand: int, spend_tensor: Float[Array, "T B R K"], region: int = 0
) -> KPIFn:
    """Sales per unit spend for (brand, region). Caller supplies the spend
    tensor used in the kernel run so the ratio uses the same denominator."""
    total_spend = jnp.asarray(spend_tensor[:, brand, region, :].sum())

    def kpi(out: KernelOutput) -> Float[Array, ""]:
        sales = out.brand_sales[:, brand, region].sum()
        return jnp.asarray(sales / jnp.maximum(total_spend, 1e-9))

    return kpi
