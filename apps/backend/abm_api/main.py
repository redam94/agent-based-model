"""FastAPI application entrypoint.

Thin HTTP layer over ``packages/abm`` and the shared ``abm_contracts``.
Routers are registered here; they own the schema/validation contract and
delegate orchestration to the object store + metadata DB.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .deps.stores import get_settings
from .routers import (
    calibrations,
    configs,
    datasets,
    events,
    optimizations,
    runs,
    scenarios,
    studies,
    validation,
)


def _configure_logging() -> None:
    """JSON-ish structured logs. Reconfigurable via ``LOG_LEVEL`` env var later."""
    logging.basicConfig(
        level=logging.INFO,
        format='{"time":"%(asctime)s","lvl":"%(levelname)s","logger":"%(name)s","msg":"%(message)s"}',
    )


def create_app() -> FastAPI:
    _configure_logging()
    settings = get_settings()

    app = FastAPI(
        title="abm-api",
        version="0.0.1",
        description="Counterfactual agent-based model backend.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_allow_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    app.include_router(datasets.router)
    app.include_router(configs.router)
    app.include_router(runs.router)
    app.include_router(events.router)
    app.include_router(calibrations.router)
    app.include_router(validation.router)
    app.include_router(optimizations.router)
    app.include_router(scenarios.router)
    app.include_router(studies.router)

    return app


app = create_app()
