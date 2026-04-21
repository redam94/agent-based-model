"""YAML loader for ConfigBundle.

Expected directory layout::

    configs/{dataset_id}/
        brands.yaml
        regions.yaml
        products.yaml           (optional)
        channels.yaml
        frequency_caps.yaml
        priors.yaml             (optional; defaults used if absent)
        bounds.yaml             (optional)
        creative_priors.yaml    (optional)

Validation errors collect across files and are raised as a single
:class:`ConfigLoadError` with file + field paths, so analysts get one report
to fix instead of file-by-file whack-a-mole.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ValidationError

from .bundle import ConfigBundle
from .models import (
    BrandUniverse,
    CalibrationBounds,
    ChannelUniverse,
    CreativeEffectivenessPriors,
    FrequencyCapConfig,
    ParameterPriors,
    ProductUniverse,
    RegionUniverse,
)


@dataclass(frozen=True)
class ConfigFieldError:
    """One pydantic validation error, annotated with the file it came from."""

    file: str
    loc: tuple[str | int, ...]
    msg: str
    kind: str


@dataclass
class ConfigLoadError(Exception):
    """Aggregated validation errors across the YAML bundle."""

    errors: list[ConfigFieldError] = field(default_factory=list)

    def __str__(self) -> str:
        if not self.errors:
            return "ConfigLoadError (no errors captured)"
        lines = [f"config bundle failed validation ({len(self.errors)} error(s)):"]
        for e in self.errors:
            loc_str = ".".join(str(p) for p in e.loc) or "<root>"
            lines.append(f"  [{e.file}] {loc_str}: {e.msg} ({e.kind})")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# File -> model mapping
# ---------------------------------------------------------------------------


_REQUIRED_FILES: dict[str, type[BaseModel]] = {
    "brands.yaml": BrandUniverse,
    "regions.yaml": RegionUniverse,
    "channels.yaml": ChannelUniverse,
    "frequency_caps.yaml": FrequencyCapConfig,
}

_OPTIONAL_FILES: dict[str, type[BaseModel]] = {
    "products.yaml": ProductUniverse,
    "priors.yaml": ParameterPriors,
    "bounds.yaml": CalibrationBounds,
    "creative_priors.yaml": CreativeEffectivenessPriors,
}


def _read_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file; return {} on empty."""
    with path.open() as fh:
        data = yaml.safe_load(fh)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigLoadError(
            errors=[
                ConfigFieldError(
                    file=path.name,
                    loc=(),
                    msg=f"top-level must be a mapping, got {type(data).__name__}",
                    kind="yaml_shape",
                )
            ]
        )
    return data


def _validate_one(
    path: Path, model: type[BaseModel], errors: list[ConfigFieldError]
) -> BaseModel | None:
    try:
        raw = _read_yaml(path)
    except ConfigLoadError as exc:
        errors.extend(exc.errors)
        return None

    try:
        return model.model_validate(raw)
    except ValidationError as exc:
        for err in exc.errors():
            errors.append(
                ConfigFieldError(
                    file=path.name,
                    loc=tuple(err["loc"]),
                    msg=str(err["msg"]),
                    kind=str(err["type"]),
                )
            )
        return None


def load_configs(config_dir: Path) -> ConfigBundle:
    """Hydrate a ``ConfigBundle`` from a directory of YAML files.

    Raises :class:`ConfigLoadError` if any file is malformed, listing every
    error across every file so analysts can fix the whole set in one pass.
    """
    if not config_dir.is_dir():
        raise ConfigLoadError(
            errors=[
                ConfigFieldError(
                    file=str(config_dir),
                    loc=(),
                    msg="config directory does not exist or is not a directory",
                    kind="io",
                )
            ]
        )

    errors: list[ConfigFieldError] = []
    parts: dict[str, BaseModel] = {}

    # Required files
    for filename, model in _REQUIRED_FILES.items():
        path = config_dir / filename
        if not path.is_file():
            errors.append(
                ConfigFieldError(
                    file=filename,
                    loc=(),
                    msg=f"required config file not found under {config_dir}",
                    kind="io",
                )
            )
            continue
        validated = _validate_one(path, model, errors)
        if validated is not None:
            parts[filename] = validated

    # Optional files
    for filename, model in _OPTIONAL_FILES.items():
        path = config_dir / filename
        if path.is_file():
            validated = _validate_one(path, model, errors)
            if validated is not None:
                parts[filename] = validated

    if errors:
        raise ConfigLoadError(errors=errors)

    # Fill defaults for absent optional files.
    products = parts.get("products.yaml") or ProductUniverse()
    priors = parts.get("priors.yaml") or ParameterPriors()
    bounds = parts.get("bounds.yaml") or CalibrationBounds()
    creative = parts.get("creative_priors.yaml")

    return ConfigBundle(
        brands=parts["brands.yaml"],
        regions=parts["regions.yaml"],
        products=products,
        channels=parts["channels.yaml"],
        frequency_caps=parts["frequency_caps.yaml"],
        priors=priors,
        bounds=bounds,
        creative_priors=creative,
    )


__all__ = ["ConfigFieldError", "ConfigLoadError", "load_configs"]
