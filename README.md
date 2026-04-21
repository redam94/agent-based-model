# ABM Platform

Counterfactual agent-based model for media planning. JAX-based simulation kernel; History Matching → SBI → HMC posterior pipeline; first-class robust counterfactual optimisation.

See [`docs/PRD.md`](docs/PRD.md) for requirements and [`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md) for the task breakdown.

## Layout

```
apps/
  frontend/   React + Vite SPA
  backend/    FastAPI
  worker/     arq workers
packages/
  abm/        Pip-installable Python library (JAX + equinox + numpyro + sbijax + blackjax)
  contracts/  Shared pydantic models for API + worker
infra/
  docker/     Dockerfile.{api,worker,frontend}
  compose/    docker-compose.dev.yml
  k8s/        (optional)
```

## Quickstart

```
uv sync
make dev       # docker compose up (api, worker, redis, minio)
make test
```

## Stack

- Kernel: **JAX + equinox** (autodiff gives analytic FIM / Jacobian; `vmap` for CRN)
- Observation layer: **NumPyro** (hierarchical priors)
- Posterior: **HM → SBI (SNPE via `sbijax`) → BlackJAX HMC** on obs layer
- API: **FastAPI** + pydantic v2
- Queue: **arq** on Redis
- Frontend: **React + Vite + TypeScript**
- Env: **uv** workspace
