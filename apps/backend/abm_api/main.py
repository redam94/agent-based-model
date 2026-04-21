"""FastAPI entrypoint. Stubbed in P0; fleshed out in P2 (T2.1)."""

from __future__ import annotations

from fastapi import FastAPI

app = FastAPI(title="abm-api", version="0.0.1")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
