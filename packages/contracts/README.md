# `abm_contracts` — API ↔ worker shared pydantic models

Thin package of pydantic v2 models consumed by both `apps/backend` and `apps/worker` so the two cannot drift.

Kept separate from `packages/abm` because workers import both, but the library must stay web-free.
