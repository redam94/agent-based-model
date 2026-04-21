"""Opt-in research variants (R1-R5). Default model lives in kernel/."""

from .registry import (
    VariantKernel,
    VariantNotImplementedError,
    get_variant,
    list_variants,
)

__all__ = [
    "VariantKernel",
    "VariantNotImplementedError",
    "get_variant",
    "list_variants",
]
