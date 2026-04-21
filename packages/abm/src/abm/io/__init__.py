"""Parquet schemas (pandera) and dataset / config fingerprinting.

**Import hygiene.** The top-level package deliberately only re-exports the
JAX-free surface (fingerprints). Anything that pulls JAX — specifically
``adapter.build_kernel_inputs`` — must be imported from its submodule,
e.g. ``from abm.io.adapter import build_kernel_inputs``. This keeps the
FastAPI backend's image small: the api only needs fingerprints + pandera
schemas, not JAX.
"""

from .fingerprint import compute_run_id, fingerprint_config, fingerprint_dataset

__all__ = [
    "compute_run_id",
    "fingerprint_config",
    "fingerprint_dataset",
]
