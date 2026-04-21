# ABM Platform — Implementation Plan

**Status:** source-of-truth task breakdown. Consumed by sprint planning.
**Companion:** `docs/PRD.md` (requirements / contracts / success metrics).
**Build context:** greenfield. No legacy parity constraints. No Streamlit interim.

## How to read this

- Each task is sized as **S** (≤0.5 day), **M** (1–2 days), **L** (3–5 days), **XL** (> 1 week, decompose further).
- **Dependencies** list task IDs that must be complete before this one can start.
- **Exit criteria** is what merges the ticket.
- Tasks within a phase are mostly sequential by ID; tasks across phases may run in parallel per the dependency graph.
- Tasks tagged **[gate]** block the phase from exiting.

## Tech stack (committed)

| Layer | Choice | Why |
|-------|--------|-----|
| Env | `uv` workspace | Fast, deterministic |
| Kernel | **JAX + equinox** | Autodiff → analytic FIM / Jacobian; `vmap` for CRN; `pmap` for geo |
| Obs layer | **NumPyro** | Hierarchical priors; plays with JAX |
| Point-estimate | **optax** (L-BFGS / CMA-ES) | JAX-native |
| Posterior (primary) | **SBI / SNPE via `sbi` (PyTorch)** | Amortised, off-the-shelf, handles high-dim. JAX-native `sbijax` is incompatible with JAX 0.10; `sbi` (mackelab) is the mature alternative and runs in its own process. |
| Posterior (obs-layer) | **BlackJAX HMC** | Exact where observation is differentiable |
| NROY / search-space | **History matching** with GP emulator between waves | Narrows prior for SBI; honest counterfactual bound |
| Validation | Hypothesis + SBC + TARP | Property tests + posterior calibration |
| API | FastAPI + pydantic v2 | Standard; OpenAPI → TS client |
| Queue | **arq** on Redis | Confirmed priority |
| Frontend | React + Vite + TypeScript | Day-one SPA, no Streamlit |
| Storage | Parquet + S3 / MinIO | DuckDB-queryable locally |

## Cross-cutting principle: configuration vs. data

Analyst-set knobs and priors are **configuration**, not data. They live in YAML (hydrated into typed pydantic / dataclass models under `packages/abm/abm/config/`). Only tabular observational data with a meaningful row-per-period or row-per-agent dimension lives in Parquet (pandera-validated under `packages/abm/abm/io/schemas.py`).

| Layer | Lives in | Examples |
|-------|----------|----------|
| **Config** (YAML → pydantic) | `configs/{dataset_id}/*.yaml` | frequency caps, channel CPM/lift priors, segment modifiers, creative effectiveness priors, calibration bounds, parameter priors, scenario definitions |
| **Data** (Parquet, pandera) | `datasets/{dataset_id}/*.parquet` | media spend, pricing & promotions, macro timeseries, population agents, per-agent priors/access/preferences, creative flighting, calibration targets |
| **Hybrid** (split) | universe in YAML, values in Parquet | `brand_catalog` (list → YAML; time-varying attributes → Parquet), `region_attributes` (list + cost indices → YAML; demographics → Parquet) |

Consequences:

- `KernelInputs` fields for config are pydantic models, not pandera frames.
- `run_id` fingerprint hashes dataset SHA and config SHA **separately**.
- Every new input proposal answers "does this have a time/entity index with meaningful row counts?" — no → YAML; yes → Parquet.

---

## P0 — Foundations

Goal: monorepo boots, CI green, Docker compose stack healthy. No legacy parity machinery.

| ID | Size | Title | Deps | Exit criteria |
|----|------|-------|------|---------------|
| T0.1 | S | Create monorepo skeleton (`apps/{frontend,backend,worker}`, `packages/{abm,contracts}`, `infra/{docker,compose,k8s}`, `scripts/`, `docs/`) | — | Directories exist with stub `__init__.py`/README; `tree -L 3` in PR description |
| T0.2 | S | Workspace `pyproject.toml` with `uv` workspace + `ruff` + `mypy --strict` + `pytest` config; add JAX, equinox, numpyro, blackjax, optax, jaxtyping as `packages/abm[inference]` deps; `sbi`+`torch` gated behind `packages/abm[sbi]` | T0.1 | `uv sync` succeeds; `uv run ruff check` passes on stub |
| T0.3 | S | Pre-commit config (ruff, mypy, trailing-whitespace, check-added-large-files, check-yaml) | T0.2 | `pre-commit run --all-files` green |
| T0.4 | M | GitHub Actions CI: lint + typecheck + unit test matrix for `packages/abm` on py3.11/3.12; JAX CPU backend in CI | T0.2 | CI green on a trivial test |
| T0.5 | M | Dockerfile.api (FastAPI+uv), Dockerfile.worker (arq+uv+JAX+PyTorch); multi-stage builds. Heavy ML stack gated behind extras: `abm[inference]` (JAX/numpyro/blackjax/scipy) + `abm[sbi]` (sbi+torch) — only the worker pulls either | T0.1 | Each image builds locally; api < 800 MB; worker ≤ 6 GB acceptable (torch + scipy stack) |
| T0.6 | M | `infra/compose/docker-compose.dev.yml` with api, worker, redis, minio | T0.5 | `docker compose up` brings all services healthy; `curl localhost:8000/health` returns 200 |
| T0.7 | S | Makefile: `make dev` (compose up), `make lint`, `make test`, `make typecheck`, `make clean` | T0.6 | Each target runs |

---

## P1 — Kernel + config (JAX-native, hierarchical from day one)

Goal: JAX kernel runs end-to-end on a synthetic dataset; hierarchical priors default; YAML configs hydrate via pydantic; synthetic-DGP smoke test passes. Simplified state space (`A, C, P`) as the default; `MediaResponseParams` first-class.

| ID | Size | Title | Deps | Exit criteria |
|----|------|-------|------|---------------|
| T1.1 | M | Define `KernelConfig`, `KernelInputs`, `Params` (with `MediaResponseParams`, `StateParams`, `ChoiceParams`, `HierarchicalParams`), `KernelOutput` as `equinox.Module`s in `packages/abm/abm/kernel/types.py`; types match PRD §8 | T0.2 | Types import cleanly; mypy strict passes; `jaxtyping` shape annotations on all arrays |
| T1.2 | L | Pandera schemas `packages/abm/abm/io/schemas.py` for tabular data: `AgentFrame`, `SpendFrame`, `PriceFrame`, `MacroFrame` (with `cadence`), `CreativeFlightingFrame`, per-agent frames, target frames (with `n_panel`) | T1.1 | Validators reject malformed fixtures; accept synthetic fixtures; round-trip Parquet |
| T1.3 | M | Pydantic v2 config models in `packages/abm/abm/config/`: `ChannelConfig`, `FrequencyCapConfig`, `SegmentModifiers`, `CreativeEffectivenessPriors`, `SegmentMessageAffinity`, `ParameterPriors` (includes `MediaResponsePriors` with literature-derived adstock / Hill defaults), `CalibrationBounds`, `Scenario`, `BrandUniverse`, `RegionUniverse` | T1.1 | Models import cleanly; mypy strict passes; roundtrip dict ↔ model tested |
| T1.4 | M | YAML loader `packages/abm/abm/config/loader.py` — `load_configs(config_dir: Path) -> ConfigBundle`; pydantic validation errors map to structured error report with file + field path | T1.3 | Malformed YAML raises with path; valid bundle returns typed `ConfigBundle` |
| T1.5 | S | `ConfigBundle` → `KernelInputs` adapter (config fields are pydantic, data fields are JAX arrays); fingerprint utilities hash dataset vs config separately | T1.3, T1.4 | Separate SHA fingerprints produced; unit test for determinism |
| T1.6 | L | JAX exposure module `kernel/exposure.py` — reach-frequency jitter, adstock application (per-channel geometric decay), Hill transform (shape + half-sat), all `jax.jit`-compatible | T1.1 | `vmap` over seeds gives bitwise-identical results given same keys; property test: adstock of zero input = zero; Hill monotone |
| T1.7 | L | JAX state module `kernel/state.py` — simplified `(A, C, P)` recurrences with soft fatigue saturation; all operations differentiable | T1.1 | `jax.grad` returns finite gradients at reasonable θ; property test: doubling effective exposure monotonically increases A |
| T1.8 | M | JAX choice module `kernel/choice.py` — MNL with outside option; shape (T, B, R) → (T, B, R) market share | T1.1, T1.7 | Softmax sums to 1 along brand axis; `jax.jacfwd(choice)` returns finite |
| T1.9 | M | Aggregation module `kernel/aggregation.py` — axis-aware reducer (brand × region × product); hierarchical rollup | T1.1 | Property test: sum-of-parts = whole across arbitrary axis subsets |
| T1.10 | M | Kernel entry point `kernel/kernel.py`: `Kernel.__call__(cfg, inp, p, key) -> KernelOutput`; JIT-compiled hot loop via `jax.lax.scan` over periods | T1.6–T1.9 | End-to-end sample run green on synthetic dataset; timing benchmark recorded |
| T1.11 | M | CRN structure: `PRNGKeyArray` trees split per (period, agent, draw-kind); `vmap`-parallel across seeds | T1.10 | Re-run with same key → bitwise-identical outputs; `vmap` over 100 keys → 100 independent runs |
| T1.12 | M | Hierarchical priors module `calibration/priors/hierarchical.py` — NumPyro plate over brand × region with partial-pooling structure; default, not opt-in | T1.1, T1.3 | NumPyro model samples without divergences on a toy 3-brand × 4-region problem |
| T1.13 | M | Progress hook protocol — worker-side callable invoked at period boundaries (outside JIT); kernel stays pure | T1.10 | Unit test captures expected number of calls |
| T1.14 | S | Cooperative cancellation — worker polls Redis between period batches (not inside JIT); clean shutdown | T1.10 | Unit test triggers cancel mid-run |
| T1.15 | M | **[gate]** Synthetic-DGP smoke test: generate synthetic data from known θ*, run forward kernel, assert outputs match closed-form expectations where available (e.g., steady-state share under constant spend) | T1.10, T1.12 | `pytest tests/synthetic/` green; blocks P1 exit |
| T1.16 | M | Benchmark: JAX-jitted kernel timings across 1k / 10k / 50k agents × 52 weeks; `vmap` over 100 seeds scales sub-linearly (GPU if available) | T1.10, T1.11 | Timing table in `docs/benchmarks.md` |
| T1.17 | S | Opt-in research variants `kernel/variants/` — stubs for R1 (5-state), R2 (HMM), R3 (goodwill); selected via `variant:` key in config | T1.10 | Each variant importable; default remains simplified `(A, C, P)` |

---

## P2 — Backend + workers

Goal: FastAPI + arq + Redis + object store serve the JAX kernel end-to-end; SSE progress; cancellation; content-addressed `run_id`.

| ID | Size | Title | Deps | Exit criteria |
|----|------|-------|------|---------------|
| T2.1 | M | FastAPI skeleton `apps/backend/abm_api/main.py` — settings, CORS, `/health`, structured JSON logging | T0.6 | `curl /health` returns 200; logs JSON |
| T2.2 | M | Pydantic v2 request/response schemas in `packages/contracts/` (shared with worker) | T1.1 | API and worker import from `packages.contracts`; no schema drift |
| T2.3 | M | Router `/datasets`: upload CSV/Parquet, validate via pandera, fingerprint, convert to Parquet, presigned-URL download | T2.1, T2.2, T1.2 | Upload → fingerprint works; invalid file → 422 with field errors |
| T2.4 | M | Router `/configs`: upload YAML bundle (zip or multipart), validate via pydantic, fingerprint, store, download | T2.1, T2.2, T1.3, T1.4 | YAML bundle round-trip; pydantic validation errors surface per file+field |
| T2.5 | S | Content-addressed `run_id = sha256(dataset_fingerprint, config_fingerprint, code_version, seed)`. `code_version` scoped to `packages/abm` subtree sha — frontend/infra edits don't invalidate cached runs | T2.2, T1.5 | Unit test: duplicate inputs → same id; frontend-only edit → unchanged run_id |
| T2.6 | M | Router `/runs` POST + GET: body = `{dataset_id, config_id, seed, scenario_id?}`; enqueues via arq | T2.3, T2.4, T2.5 | Submit returns `202 {run_id, status: queued}`; missing id → 404 |
| T2.7 | M | arq worker skeleton `apps/worker/worker.py` — WorkerSettings, Redis connection, graceful shutdown, JAX import at startup | T0.6 | `arq worker.WorkerSettings` starts; picks up a noop job |
| T2.8 | L | Task `run_simulation` — loads dataset + config bundle from object store, runs JAX kernel, writes Parquet outputs + `manifest.json` with both fingerprints | T2.7, T1.10, T1.5 | Sample run end-to-end produces parquet + manifest |
| T2.9 | M | Progress protocol: worker publishes `{run_id, phase, iter, loss, eta_s}` to Redis channel `progress:{run_id}` | T2.8 | Subscriber test consumes frames |
| T2.10 | M | SSE endpoint `/runs/{run_id}/events` fans Redis pubsub out to HTTP clients | T2.9 | Browser tab receives progress frames for a live job |
| T2.11 | M | Cancellation: `POST /runs/{run_id}/cancel` sets `cancel:{run_id}=1`; worker polls between period batches (see T1.14) | T2.6, T1.14 | Cancel mid-job leaves consistent output; worker does not crash |
| T2.12 | M | Object-store adapter (S3/MinIO) with presigned URLs; storage layout per PRD §10 | T2.7 | Smoke test against MinIO in compose |
| T2.13 | S | Idempotency: if `run_id` exists in store, `/runs` POST short-circuits to existing result | T2.5, T2.12 | Same payload twice → second call is O(1) |
| T2.14 | M | Routers `/calibrations`, `/scenarios`, `/optimizations`, `/studies` POST/GET (scenarios = config diff; optimizations = first-class; studies = stubs in P2) | T2.6, T2.4 | Swagger docs render; scenario diff returns structured field-level delta |
| T2.15 | S | OpenAPI schema export → `docs/openapi.json` committed on release | T2.14 | CI job produces and diffs the schema |

---

## P3 — Calibration: HM → SBI pipeline

Goal: honest posterior + NROY + diagnostic card on every calibration. Two-stage pipeline: **history matching narrows the search space**, then **SBI (SNPE via `sbi` / PyTorch) trains the posterior within NROY**. SBI runs in its own process — PyTorch, not JAX — invoked by the worker via an arq task that shells out; the rest of the calibration stack stays JAX-native.

### 3a. Observation model + SMM screening path

| ID | Size | Title | Deps | Exit criteria |
|----|------|-------|------|---------------|
| T3.1 | M | `packages/abm/abm/observation/` — NumPyro-compatible families `Binomial`, `LogitNormal`, `LogNormal`, `Multinomial`; each exposes `log_prob`, `sample`, `mean`, `variance` | T1.1 | Unit tests for closed-form mean/variance; log_prob differentiable via `jax.grad` |
| T3.2 | M | `observation/midas.py` — MIDAS Beta/Almon weights for weekly → monthly macro aggregation (JAX-native) | T3.1 | Weights normalise; Ghysels example reproduced |
| T3.3 | S | `observation/chow_lin.py` — Chow–Lin disaggregation (opt-in baseline) | T3.1 | Reproduces textbook worked example |
| T3.4 | M | Schema additions: `n_panel` on survey targets; `cadence` on macro; loader default + diagnostic flag when assumed | T1.2 | Existing datasets load; missing `n_panel` triggers warning |
| T3.5 | M | Observation-layer / kernel decoupling: kernel produces weekly latents; observation model applied inside the SMM loss and the SBI likelihood | T1.10, T3.1, T3.2 | Kernel still produces weekly latents; loss uses observation-projected values |
| T3.6 | M | SMM loss module `calibration/smm/loss.py` — JAX-native; supports diagonal or efficient `W = (Ω̂ + λI)⁻¹`; block bootstrap for non-survey blocks | T3.1 | First-stage → second-stage refit shows ≥ 20% SE reduction on synthetic data |
| T3.7 | S | Analytic inverse-variance weight for survey block `w_t = n_t / [p̂_t(1 − p̂_t)]` | T3.1, T3.4 | Weighting matches closed form |
| T3.8 | M | MIDAS nuisance weights jointly estimated with structural θ | T3.2, T3.6 | Sample calibration produces weights in `[0,1]` summing to 1 |
| T3.9 | S | Panel post-stratification via `panel_weights.csv` | T3.4 | Passing panel weights shifts survey moment in expected direction |
| T3.10 | M | Point-estimate calibration task `run_calibration_smm` — `optax` Adam on sigmoid/softplus-transformed flat space, multi-start from ≥ 20 seeds, equifinality card clusters endpoints by loss neighbourhood. **Per-cluster CF predictions defer to T5.5 / T5.7** (requires `Scenario` machinery) | T2.7, T1.10, T3.6 | Produces `equifinality_card.json` with end-point clusters; CF predictions land in a follow-up when Scenario ships |
| T3.11 | S | Huber / trimmed MSE options on loss; feature flag | T3.6 | Config flag; regression on MSE baseline |
| T3.12 | M | K-seed CRN averaging via `vmap`; optimizer stops when σ(loss) < δ | T1.11, T3.10 | Variance reported alongside loss |

### 3b. Identifiability diagnostics (autodiff-native)

| ID | Size | Title | Deps | Exit criteria |
|----|------|-------|------|---------------|
| T3.13 | M | Analytic moment Jacobian via `jax.jacfwd(moments_fn)(θ)` at reference θ₀ | T3.5, T1.11 | Jacobian matches finite-difference check within `rtol=1e-5` |
| T3.14 | M | Sensitivity screen: drop moments with `max_j |J_kj| / σ_k < τ`; report dropped + rationale | T3.13 | Report artifact produced |
| T3.15 | M | Rank / condition-number report: `σ_min(J)`, `κ(J)`, right-singular vectors at small end | T3.13 | `diagnostics/jacobian.parquet` + plot per run |
| T3.16 | M | Redundancy prune via cosine similarity on noise-normalised Jacobian rows (threshold 0.95) | T3.13 | Correlated moments collapse to higher-SNR one |
| T3.17 | S | Hansen J-test when `dim(m) > dim(θ)`. **Report, do not gate** — structural ABMs at realistic n nearly always reject | T3.6 | `diagnostics/j_test.json` with written policy note |
| T3.18 | L | Profile SMM objective engine: fix `θ_i` on grid, re-optimise rest (autodiff inner loop); covers every `MediaResponseParams` entry | T3.10, T1.10 | Per-param profile plot; flat-profile flag when curvature below threshold |
| T3.19 | M | Fisher Information Matrix via `jax.hessian(loss)` or `J.T @ W @ J`; eigenspectrum | T3.13 | `diagnostics/fim.parquet` with eigenvalues + eigenvectors |
| T3.20 | M | Sloppy-direction report: human-readable weighted sums (e.g., "only `0.71·adstock_TV − 0.70·hill_half_sat_TV` is identified") | T3.19 | Smallest-eigenvalue eigenvectors rendered as readable combinations |
| T3.21 | M | Prior module `calibration/priors/defaults.py` — literature-derived defaults for adstock (Beta), Hill shape (LogNormal), Hill half-sat (scaled to median spend) | T1.3 | Priors editable in config; defaults documented |
| T3.22 | M | Prior-predictive check task `run_prior_predictive` | T2.8, T3.21 | Fails fast if observed never inside envelope |

### 3c. Posterior inference: HM → SBI → HMC

| ID | Size | Title | Deps | Exit criteria |
|----|------|-------|------|---------------|
| T3.23 | L | History matching core `calibration/hm/` — implausibility `I(θ) = max_k |m_obs − E[m_sim\|θ]| / √(Var_obs + Var_sim + Var_disc)`; wave runner; NROY retention at `I < 3` | T3.6, T1.11 | Wave produces `nroy_samples.parquet`; ratio of NROY / prior shrinks across waves on synthetic data |
| T3.24 | L | GP emulator between HM waves `emulators/gp.py` — fitted on current NROY, proposes next wave | T3.23 | Emulator RMSE < 5% on held-out points within NROY; next-wave retention rate > previous wave |
| T3.25 | M | HM wave task `run_hm_wave` — loops until budget or NROY stable | T2.7, T3.23, T3.24 | Full HM run end-to-end on synthetic data; 3–5 waves typical |
| T3.26 | L | SBI integration via `sbi` (PyTorch) — subprocess task: load (θ, x) pairs from NROY wave, train SNPE normalising-flow posterior `q_φ(θ \| x)`, embedding net over summary statistics, pickle out. JAX kernel simulates (θ, x); PyTorch trains the flow. No shared state, no JAX-version coupling | T3.25 | Posterior flow trained; samples produced; `sbi_posterior.pkl` + `sbi_samples.parquet` artifacts |
| T3.27 | M | Hierarchical SBI — multilevel posterior flow respecting brand × region plate structure | T3.26, T1.12 | Per-cell posteriors produced; pool-level hyperpriors learned |
| T3.28 | M | Obs-layer BlackJAX HMC — conditional on a structural draw from SBI, sample obs-layer params (sales noise σ, MIDAS weights) exactly; nested inside SBI loop | T3.26, T3.1 | HMC runs without divergences on toy obs-layer; chain ESS > 400 |
| T3.29 | M | Posterior artifact writer — `posterior.parquet`, credible intervals, ESS / R̂ diagnostics | T3.26, T3.28 | Artifacts present; diagnostics computed |
| T3.30 | L | **[gate]** Synthetic-DGP recovery harness — simulate from ≥ 50 known θ*, run full HM→SBI pipeline, assert (a) point estimate within X% of θ* on identified directions, (b) NROY / posterior credible set covers θ* at nominal rate. Blocks P3 exit | T3.25, T3.26 | `pytest tests/synthetic_recovery/` green; coverage table in artifact |
| T3.31 | M | Simulation-based calibration (SBC) + TARP coverage on the SBI posterior | T3.26 | `sbc_diagnostics.json` with uniform rank histograms per param; TARP coverage within ±5 pp |
| T3.32 | L | Prior-sensitivity study — refit under ≥ 2 alternative prior specs per sloppy direction; report `prior_driven_share` per scenario | T3.20, T3.21, T3.26 | `diagnostics/prior_sensitivity.json`; rendered in UI |

---

## P4 — Validation

Goal: every calibration gated by coverage + counterfactual + invariance checks before it can be published.

| ID | Size | Title | Deps | Exit criteria |
|----|------|-------|------|---------------|
| T4.1 | M | Internal validation: conservation (`Σ brand = market`, `Σ region = national`) enforced at write-time | T1.10, T2.8 | Hypothesis property test; invalid output raises during write |
| T4.2 | M | Monotonicity property test: doubling single-channel spend monotonically increases that channel's effective exposure | T1.10 | Hypothesis test green |
| T4.3 | S | Edge-case property tests: zero spend, single agent, single period, degenerate prices | T1.10 | Hypothesis suite green |
| T4.4 | S | Byte-stable output test for fixed key + tiny dataset | T1.10 | Bit-identical on two machines |
| T4.5 | M | Holdout splitter (time, geo, brand) `validation/holdout.py` | T1.10 | Unit tests per split type |
| T4.6 | L | Posterior-predictive check generator: funnel shapes, sales/share trajectories, switching row-norms, weekly Δshare distribution; runs on SBI + NROY samples | T3.26 | `diagnostics/ppc/` with PNG + JSON summaries |
| T4.7 | M | Coverage reporter: 50%/90% PPI coverage on holdout periods; flag when > 5 pp off nominal | T3.26, T4.5 | Coverage table per run |
| T4.8 | M | Placebo intervention: apply scenario on a period known not to be affected; expect no change | T2.8 | Artifact + binary pass/fail |
| T4.9 | L | **Structural invariance (Lucas) check** — regime-split refit across pre/post known regime changes; flag any θ that moves > 2σ. Distinct from holdout (which tests forecast accuracy); this tests parameter stability | T3.10, T4.5 | `diagnostics/invariance_report.json` with per-θ drift score; UI shows `structural` vs `predictive` badge |
| T4.10 | M | Dose-response monotonicity test: −20% / 0% / +20% spend; flag non-monotone | T2.8 | Artifact + flag |
| T4.11 | M | **Support-distance metric** — Mahalanobis (or convex-hull) distance of each scenario against the training design matrix; classify `inside / boundary / outside`. Computed at scenario construction time and refuses serialization `outside` without explicit `acknowledged_extrapolation: true` | T2.8 | Unit test on synthetic design; `Scenario` pydantic model rejects unflagged extrapolation |
| T4.12 | M | Natural-experiment backtest: pull a known intervention out of training, predict the change | T4.5 | Report with point prediction + PPI |
| T4.13 | M | Backend endpoint `/calibrations/{id}/validation` returning the full validation report | T2.14, T4.6–T4.12 | Swagger-documented |
| T4.14 | M | **[gate]** PPC + synthetic-recovery + invariance acceptance screen — `/calibrations/{id}/publish` blocks unless all three pass. **Enforced from day one** (no legacy users to protect) | T4.13, T3.30, T3.31 | Feature flag removed after first release; gate is hard |
| T4.15 | L | Model-comparison study — default simplified `(A, C, P)` vs research variants R1–R5. **Primary: holdout log-score**; secondary: 50%/90% PPI coverage, NROY-CF stability, synthetic-recovery rate. **BIC tiebreaker only** | T4.5–T4.7, T3.26, T1.17 | `model_comparison.json` with winning variant; report artifact |

---

## P5 — Studies & robust optimisation

Goal: long-running studies are first-class; emulators scale them; robust counterfactual optimisation is a top-level product.

| ID | Size | Title | Deps | Exit criteria |
|----|------|-------|------|---------------|
| T5.1 | M | Study launcher `packages/abm/abm/studies/` — config schema, seed sequence, arq fan-out parallelization | T2.7 | 100-call study completes; aggregated manifest written |
| T5.2 | L | Sobol (total + first-order) + Morris elementary effects | T5.1 | Indices produced; ranked parameter list |
| T5.3 | M | Latin hypercube sampler | T5.1 | LHS coverage metric |
| T5.4 | M | UQ task `run_uq` — Monte Carlo over SBI posterior + NROY → fan chart per KPI | T5.1, T3.29 | Fan chart artifact; 5/50/95 percentiles; NROY span overlaid |
| T5.5 | M | Scenario sweep task: factorial for ≤ 4 factors, LHS otherwise; Pareto front + KPI-vs-lever heatmap | T5.1, T5.3 | Artifact + UI-ready JSON |
| T5.6 | M | Power analysis task: repeated sim + hypothesis test → sample-size curves | T5.1 | Curves for configurable effect sizes |
| T5.7 | L | Counterfactual robustness task: evaluate scenario at every NROY sample; flag if ΔKPI span > tolerance | T5.1, T3.25 | Distribution + tolerance flag artifact |
| T5.8 | M | Small-MLP emulator for > 8-param regime — same API as GP emulator; reuses SBI embedding net where possible | T5.1, T3.26 | RMSE metric; emulator uncertainty propagated to KPI fan chart |
| T5.9 | XL | **Robust counterfactual optimisation** `optimization/robust.py` — two modes: (a) best-mean `argmax_x E_posterior[KPI(x)]`, (b) robust `argmax_x min_{θ ∈ NROY} KPI(x, θ)` with worst-case bound. Solver: `optax` gradient-based for differentiable objectives, CMA-ES fallback. JAX-vectorised over NROY samples | T5.4, T5.7 | Both modes produce allocation + worst-case bound on synthetic data; support-distance badge on allocation |
| T5.10 | M | Task `run_optimization` — arq worker wraps T5.9; writes `allocation.parquet` + `worst_case_bound.json` | T2.7, T5.9 | End-to-end optimization run via API |
| T5.11 | M | `manifest.json` for every study: code sha, dataset/config hashes, prior version, seed sequence, worker image digest, per-call params + output paths | T5.1 | Re-run from manifest is one command |

---

## P6 — Frontend (React / Vite SPA, day-one)

Goal: production SPA from the first release. Counterfactual UX is load-bearing — two-level uncertainty rendering and support-distance badges are not optional.

| ID | Size | Title | Deps | Exit criteria |
|----|------|-------|------|---------------|
| T6.1 | M | Vite + React + TypeScript scaffolding in `apps/frontend/`; ESLint + Prettier + Vitest | T0.5 | `pnpm dev` serves; lint + typecheck green |
| T6.2 | S | OpenAPI → TS client generation (`openapi-typescript` or `orval`) | T2.15, T6.1 | Generated client compiles; updates on API change |
| T6.3 | M | Shared layout + routing + SSE hook + query client (TanStack Query) | T6.1, T6.2 | Nav renders; SSE hook receives events in dev |
| T6.4 | M | Datasets page: upload tabular, pandera-validate, fingerprint, preview per frame | T6.3, T2.3 | Round-trip upload against backend |
| T6.5 | M | Configs page: upload/edit YAML bundle, pydantic-validate, fingerprint, per-file editor with schema-driven form fallback | T6.3, T2.4 | Field-level validation errors surface; fingerprint recomputes on save |
| T6.6 | L | Runs page: select `{dataset_id, config_id, seed, scenario?}`; submit baseline/scenario, live progress, cancellation, output preview. **KPI cards render NROY span + SBI CI side-by-side, point estimate third; support-distance badge per scenario; prior-driven share shown; scientific-non-goals caveats stamped** | T6.3, T2.6, T2.10, T3.32, T4.11 | Live job shows progress ≤ 2 s; no naked outside-envelope point estimate can render |
| T6.7 | L | Calibrations page: submit HM → SBI pipeline; view NROY shrinkage across waves, SBI posterior flows, profile SMM, FIM eigenspectrum, sloppy directions, equifinality card, PPCs, SBC histograms, TARP coverage, invariance report, prior-sensitivity | T6.3, T3.18, T3.19, T3.26, T3.31, T3.32, T4.6, T4.9 | All artifacts rendered; SBI ↔ NROY disagreement flagged visually |
| T6.8 | M | Scenarios page: YAML editor + schema-driven form over `Scenario` pydantic model; baseline diff; **support-distance badge computed at edit time** from stored design matrix | T6.3, T2.14, T1.3, T4.11 | Editable YAML + form stay in sync; badge updates as edits change the spend vector |
| T6.9 | L | **Optimizations page** — first-class, not a sub-feature. Submit KPI + constraints + calibration_id; select mode (best-mean vs robust); render allocation, worst-case NROY bound, diff vs baseline, support-distance badge | T6.3, T2.14, T5.10 | End-to-end optimization flow; worst-case bound prominent |
| T6.10 | L | Studies page: launch Sobol / sweeps / HM waves / UQ; fan charts + ranked params; NROY span always overlaid on posterior-based uncertainty | T6.3, T5.1–T5.7 | All study types launchable and viewable |
| T6.11 | M | Results explorer: timeseries / funnel / geo Plotly components; export (CSV + PNG) | T6.3, T2.8 | Export produces parseable artifacts |

---

## Cross-cutting / research-variant track

Opt-in alternative model structures, each selected via `variant:` config key. Not feature flags on the default — the default is the simplified `(A, C, P)` model. These are research comparisons fed into T4.15.

| ID | Size | Title | Deps | Exit criteria |
|----|------|-------|------|---------------|
| TR.1 | L | Variant R1 — 5-state `(A, C, P, F, L)` with standalone fatigue and loyalty | T1.7 | Fits + evaluates on synthetic data; entered into T4.15 |
| TR.2 | XL | Variant R2 — HMM funnel (Unaware → Aware → Considering → Intending) | T1.7 | Fits + evaluates; entered into T4.15 |
| TR.3 | L | Variant R3 — Nerlove–Arrow single-state goodwill null | T1.7 | Ships as predictive-ceiling null; entered into T4.15 |
| TR.4 | L | Variant R4 — latent-class MNL over default state-space; C-class sweep with holdout selection | T1.7, T1.8 | Fits + evaluates; entered into T4.15 |
| TR.5 | XL | Variant R5 — neural state-space (RNN) upper-bound check | T1.7 | Fits + evaluates; entered into T4.15 as predictive ceiling |

---

## Dependency graph (high-level)

```
P0 ─► P1 (JAX kernel + hierarchical priors + synthetic-DGP smoke test [gate])
        │
        ├─► P2 (FastAPI + arq + object store)
        │
        └─► P3a (observation model + SMM screening)
              │
              ├─► P3b (identifiability: autodiff Jacobian, FIM, profile SMM, sloppy directions)
              │
              └─► P3c (posterior pipeline)
                    │
                    ├─► T3.23–T3.25  History matching → NROY
                    │                        │
                    │                        └─► T3.26 SBI (SNPE) trained on NROY
                    │                                  │
                    │                                  ├─► T3.27 hierarchical SBI
                    │                                  ├─► T3.28 BlackJAX HMC on obs layer
                    │                                  ├─► T3.29 posterior artifacts
                    │                                  ├─► T3.30 synthetic-DGP recovery [gate]
                    │                                  └─► T3.31 SBC + TARP
                    │
                    └─► P4 (validation: PPC + coverage + invariance + support-distance + publish gate)
                              │
                              ├─► TR.1–TR.5 research variants ─► T4.15 model comparison
                              │
                              └─► P5 (studies + robust optimisation `/optimizations`)
                                    │
                                    └─► P6 (React SPA — two-level uncertainty UI)

P6 can start in parallel after T2.15 (OpenAPI export).
```

## Definition of Done (ticket-level)

Every ticket ships with:

1. Code + tests in the same PR.
2. Passing CI (lint, mypy strict, unit, property tests, JAX tests with `jax.disable_jit()` where relevant).
3. Updated `docs/PRD.md` if a contract changes; updated this file if a task is split / renumbered.
4. A line in `CHANGELOG.md` under the next release heading.
5. No widening of a public API surface without a reviewer sign-off.

## Release cadence

Ship at phase boundaries. Each phase increments the minor version; hotfixes on a phase branch bump the patch version.
