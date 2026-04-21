"""Placeholder routers for resources whose full implementation lands in later phases.

Registering these now means OpenAPI emits their URLs and the frontend
client compiles, even though the handlers just return a structured
"not implemented in this phase" response.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

router = APIRouter()


def _deferred(resource: str, phase: str) -> None:
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail={"resource": resource, "deferred_to_phase": phase},
    )


# --- /scenarios --------------------------------------------------------------


scenarios = APIRouter(prefix="/scenarios", tags=["scenarios"])


@scenarios.post("")
def create_scenario() -> None:
    _deferred("scenarios", "P3")


@scenarios.get("")
def list_scenarios() -> list[dict[str, str]]:
    return []


# --- /optimizations ----------------------------------------------------------


optimizations = APIRouter(prefix="/optimizations", tags=["optimizations"])


@optimizations.post("")
def create_optimization() -> None:
    _deferred("optimizations", "P5")


@optimizations.get("")
def list_optimizations() -> list[dict[str, str]]:
    return []


# --- /studies ----------------------------------------------------------------


studies = APIRouter(prefix="/studies", tags=["studies"])


@studies.post("")
def create_study() -> None:
    _deferred("studies", "P5")


@studies.get("")
def list_studies() -> list[dict[str, str]]:
    return []


# --- /calibrations -----------------------------------------------------------


calibrations = APIRouter(prefix="/calibrations", tags=["calibrations"])


@calibrations.post("")
def create_calibration() -> None:
    _deferred("calibrations", "P3")


@calibrations.get("")
def list_calibrations() -> list[dict[str, str]]:
    return []


router.include_router(scenarios)
router.include_router(optimizations)
router.include_router(studies)
router.include_router(calibrations)
