# `apps/backend` — FastAPI service

Thin HTTP ↔ dataclass translator. Business logic lives in `packages/abm`.

Routers (target, per PRD §7): `/datasets`, `/configs`, `/runs`, `/calibrations`, `/scenarios`, `/optimizations`, `/studies`, plus SSE at `/runs/{run_id}/events`.
