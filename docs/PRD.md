# ABM Platform — Product & Design Requirements

**Status:** source-of-truth for project structure going forward. Greenfield build; no legacy parity constraints.
**Companion:** `docs/IMPLEMENTATION_PLAN.md` (discrete task breakdown)

---

## 1. Vision

Build a counterfactual agent-based model for media planning that answers questions like "what if we cut TV spend 20% and shifted to CTV?" with **honest, quantified uncertainty** — an NROY span and an SBI credible interval, never a naked point estimate.

Two tracks:

- **Engineering track:** monorepo with React/Vite frontend, FastAPI backend, `arq` workers backed by Redis, and a single installable Python library (`packages/abm`). Kernel implemented in **JAX** for autodiff-driven diagnostics (FIM, Jacobian, Hessian), `vmap` over seeds for CRN parallelism, and `pmap` over geo.
- **Scientific track:** identifiability-first workflow from day one. **History matching (HM)** waves set the plausible search space; **simulation-based inference (SBI / SNPE via `sbijax`)** trains a posterior within NROY; **BlackJAX HMC** fits the differentiable observation layer. Hierarchical priors across brand × region are the default. Every counterfactual reports both an SBI credible interval and an NROY span.

## 2. Problem statement

Media planners need counterfactual answers they can defend. A typical MMM / ABM output (single point estimate, no identifiability diagnostics, no structural-invariance check, no support-distance flag) gives decision-makers false precision and no way to tell when the model is extrapolating.

Key failure modes this project rejects:

1. **Point estimates on sloppy directions.** `MediaResponseParams` (adstock + Hill) are almost always weakly identified from time-series alone; we need posterior uncertainty, not a maximum.
2. **Extrapolation without warning.** Scenarios outside the observed spend envelope must be flagged; predictions there rest entirely on functional-form assumptions.
3. **Mixed-frequency / survey noise ignored.** Funnel moments from small weekly panels cannot be weighted equally with weekly POS; monthly macro cannot be forward-filled without aliasing.
4. **Structural non-invariance.** Parameters that drift across regime boundaries are predictive, not structural, and invalidate any counterfactual that crosses the boundary.

## 3. Goals

| # | Goal | How we measure it |
|---|------|-------------------|
| G1 | One JAX-based simulation kernel parameterised by dimensionality (brands × regions × products) | Synthetic-DGP recovery test green; autodiff of loss produces analytic Jacobian/FIM; `vmap` over seeds gives CRN in parallel |
| G2 | Async execution | Long jobs run on `arq` workers; UI never blocks; SSE progress streams; cooperative cancel works |
| G3 | Counterfactual fidelity | Every calibration ships profile SMM objective, FIM eigenspectrum, equifinality card, NROY span, SBI posterior, holdout coverage, placebo + dose-response + regime-invariance + support-distance checks |
| G4 | Reproducibility | `run_id = sha256(dataset_fingerprint, config, code_version, seed)` with `code_version` scoped to `packages/abm`; duplicate submissions short-circuit; every output has a `manifest.json` |
| G5 | Installable library | `pip install abm` (via `uv`); usable from notebooks, CI, and a future CLI with zero web deps |
| G6 | Robust counterfactual optimisation | First-class `/optimizations` endpoint returning allocations robust across the NROY set with worst-case ΔKPI bounds |

## 4. Non-goals (v1)

**Infrastructure non-goals:**

- Multi-tenant auth / RBAC (single-org deployment assumed).
- GPU / Ray / Spark distribution — vertical scaling via worker pool handles 10k–50k agents.
- Replacing Plotly with a custom chart stack.
- Replacing CMA-ES as default — we *add* SMC-ABC / HM / emulator paths; CMA-ES stays for fast UI runs.

**Scientific non-goals (stamped on every counterfactual output as caveats):**

- **Competitive response.** All counterfactuals assume competitor spend is held constant; own-brand effects will be overstated when a plausible competitor would react.
- **Cross-channel shock correlation.** A single `κ` absorbs weather, macro, and category-wide demand shocks; channel-specific correlated shocks are not modelled.
- **Measurement error in reported media spend.** Platform-reported delivery is treated as actual exposure; attribution discrepancies and bot/fraud corrections are out-of-scope.
- **Creative heterogeneity within an asset.** Creative effectiveness priors exist at the asset level, but two flights of the same asset are interchangeable — there is no within-asset wear-in / wear-out.

## 5. Users & use cases

| User | Primary needs |
|------|---------------|
| Marketing analyst | Run baseline + scenario sims, see KPIs with credible intervals, export results |
| Data scientist | Submit calibrations, inspect posteriors / profile likelihoods / FIM, compare variants, launch Sobol / UQ studies |
| Engineering | Pip-install the library in notebooks and CI; add new moments / observables without touching the UI |
| Decision-maker | See "revenue change ∈ [−7%, +2%]" not a spurious point estimate; PPC acceptance gate before publishing |

## 6. Target repo layout

```
abm/
├── apps/
│   ├── frontend/                 React + Vite + TypeScript
│   ├── backend/                  FastAPI (abm_api/ routers, schemas, deps, main)
│   └── worker/                   arq workers (tasks/, worker.py)
├── packages/
│   ├── abm/                      Pip-installable Python library (JAX-based)
│   │   └── abm/
│   │       ├── kernel/           exposure, state, choice, aggregation (JAX + equinox)
│   │       ├── config/           pydantic v2 models for analyst knobs (YAML-hydrated)
│   │       ├── calibration/
│   │       │   ├── smm/          moments, weight matrix, Jacobian (via jax.jacfwd)
│   │       │   ├── identifiability/  FIM, profile SMM objective, sloppy directions
│   │       │   ├── hm/           history matching waves, implausibility, NROY
│   │       │   ├── sbi/          SNPE (via sbijax), flow training, SBC diagnostics
│   │       │   ├── hmc/          BlackJAX HMC for differentiable obs layer
│   │       │   └── priors/       hierarchical priors (brand × region partial pooling)
│   │       ├── optimization/     robust-counterfactual optimiser over NROY set
│   │       ├── validation/       internal, external, counterfactual, invariance, support-distance
│   │       ├── observation/      Binomial, LogitNormal, LogNormal, Multinomial, MIDAS, ChowLin (NumPyro)
│   │       ├── studies/          Sobol, Morris, LHS, sweeps
│   │       ├── emulators/        GP (for HM between-wave proposal), MLP (for high-dim SBI)
│   │       └── io/               Parquet schemas (Pydantic + pandera)
│   └── contracts/                Shared pydantic models for API + worker
├── infra/
│   ├── docker/                   Dockerfile.api, Dockerfile.worker, Dockerfile.frontend
│   ├── compose/                  docker-compose.dev.yml (api, worker, redis, minio)
│   └── k8s/                      optional
├── docs/
├── scripts/
├── pyproject.toml                uv workspace root
└── Makefile
```

**Rules:**
- `packages/abm` has zero web / queue dependencies. The backend is a thin HTTP ↔ dataclass translator; workers are thin task wrappers.
- Kernel and calibration are JAX-native. `numpyro` for the observation layer, `sbijax` for SNPE, `blackjax` for HMC, `optax` for optimisation, `equinox` for stateful kernel modules.
- No legacy variant adapters, no parameter-name mapper, no Streamlit shim — greenfield build.

## 7. Runtime architecture

- **FastAPI** exposes `/datasets`, `/runs`, `/calibrations`, `/scenarios`, `/studies` + SSE progress.
- **`arq` workers** consume jobs from Redis. CPU-bound hot loops run in `ProcessPoolExecutor` owned by the worker.
- **Redis** = queue, pub/sub for progress, cancellation flags, result TTLs.
- **Object store** (S3 / MinIO) = datasets, run outputs (parquet), manifests. Presigned URLs for downloads.
- **Cancellation** is cooperative: API sets `cancel:{run_id}=1`; kernel checks at period / optimizer-iteration boundaries, raises `Cancelled`.

### Task taxonomy

| Task | Worker fn | Typical duration |
|------|-----------|------------------|
| Baseline / scenario sim | `run_simulation` | 2–120 s |
| Point-estimate calibration (SMM via optax + CRN) | `run_calibration_smm` | 2–10 min |
| History matching wave | `run_hm_wave` | 20–120 min per wave; 3–5 waves typical |
| SBI training on NROY (SNPE) | `run_sbi_train` | 30–180 min (training); subsequent inference amortised |
| Obs-layer HMC (BlackJAX) | `run_hmc_obs` | 10–60 min |
| Sobol / Morris sensitivity | `run_sensitivity` | 20–180 min |
| Posterior predictive checks | `run_ppc` | 1–10 min |
| Robust optimisation over NROY | `run_optimization` | 5–60 min |
| Counterfactual evaluation (scenario × posterior) | `run_scenario` | 5–120 s per posterior draw |

## 8. Kernel contract

Kernel is a JAX + `equinox` module. Parameters are JAX pytrees (so `jax.grad`, `jax.jacfwd`, `jax.hessian` apply directly to the loss). CRN lives in a `jax.random.PRNGKey` tree, `vmap`-parallel across seeds.

```python
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

class KernelConfig(eqx.Module):
    horizon: int = eqx.field(static=True)
    time_step: Literal["week", "month"] = eqx.field(static=True)
    brands: tuple[str, ...] | None = eqx.field(static=True)
    regions: tuple[str, ...] | None = eqx.field(static=True)
    products: tuple[str, ...] | None = eqx.field(static=True)
    # static fields do not participate in autodiff / JIT recompilation boundaries

class KernelInputs(eqx.Module):
    agents: AgentArrays                 # JAX arrays, pandera-validated at load
    media_spend: Float[Array, "T B R K"]
    pricing: Float[Array, "T B R"]
    external_factors: MacroArrays | None
    frequency_caps: FreqCapConfig       # from YAML (pydantic), static
    creatives: CreativeArrays | None

class MediaResponseParams(eqx.Module):
    # Adstock + Hill — first-class because these are the dominant sloppy
    # direction in spend-shift counterfactuals and cannot be hidden inside
    # exposure/choice if we want profile-SMM curves over them.
    adstock_decay: Float[Array, "K"]        # per-channel geometric decay, priors in [0, 1)
    hill_shape: Float[Array, "K"]           # Hill κ per channel, priors ~ LogNormal(0, 0.5)
    hill_half_sat: Float[Array, "K"]        # scaled to median channel spend

class StateParams(eqx.Module):
    # Default simplified state space (A, C, P only).
    # Drop F as its own dimension (it modulates exposure); drop L (twin of P).
    # The complex 5-state form is an opt-in research variant, not the default.
    awareness_decay: Float[Array, ""]
    consideration_gain: Float[Array, ""]
    purchase_gain: Float[Array, ""]

class ChoiceParams(eqx.Module):
    mnl_scale: Float[Array, ""]
    outside_option_intercept: Float[Array, ""]

class HierarchicalParams(eqx.Module):
    # Partial pooling across brand × region. Default, not opt-in.
    brand_pool_sd: Float[Array, ""]
    region_pool_sd: Float[Array, ""]
    brand_offsets: Float[Array, "B"]
    region_offsets: Float[Array, "R"]

class Params(eqx.Module):
    state: StateParams
    choice: ChoiceParams
    media_response: MediaResponseParams
    hierarchical: HierarchicalParams
    macro_kappa: Float[Array, "M"]          # one lag; more only if sub-monthly data

class Kernel(eqx.Module):
    def __call__(self, cfg: KernelConfig, inp: KernelInputs,
                 p: Params, key: PRNGKeyArray) -> KernelOutput: ...

# Usage:
#   loss = lambda θ: smm_loss(kernel(cfg, inp, θ, key), targets, W)
#   grad_fn = jax.grad(loss)                # analytic
#   jac_fn  = jax.jacfwd(moments_fn)        # analytic moment Jacobian → FIM
#   vmap(kernel, in_axes=(None, None, None, 0))(cfg, inp, θ, keys)  # CRN parallel
```

**No variant adapters.** One kernel, dimension-agnostic. Brand-only datasets pass `regions=None`; national datasets pass `regions=("NATIONAL",)`.

**Cancellation.** Workers poll Redis outside the JIT-compiled region between periods / optimisation iterations. Kernel stays pure.

## 9. Scientific requirements

### 9.1 Point-estimate calibration: SMM (cheap screening path)

SMM with JAX + `optax` is the fast path — used for screening, equifinality detection, and initialising downstream HM/SBI:

- **Weight matrix.** `W = (Ω̂ + λI)⁻¹`; `Ω̂` from block bootstrap for non-survey blocks, analytic for survey (Binomial) and macro blocks.
- **Moment selection.** Sensitivity screen on analytic Jacobian `J = jax.jacfwd(moments_fn)(θ)`; drop moments below SNR threshold; prune by cosine similarity; add orthogonal moments per taxonomy (levels, differences, AC, cross-moments with price/spend, variance, cohort, switching, intervention response).
- **Rank / condition tests.** Report `σ_min(J)`, `κ(J)`, right-singular vectors naming sloppy directions.
- **J-test.** Hansen's over-identification test when `dim(m) > dim(θ)`. **Report, do not gate** — structural ABMs at realistic `n` nearly always reject.
- **Two-step reweighting.** First-stage diagonal → estimate `Ω̂` → refit with efficient W.
- **Multi-start + equifinality.** `optax` L-BFGS or CMA-ES from ≥ 20 seeds; cluster end points by loss + param distance into an `equifinality_card.json`.

### 9.2 Identifiability-first workflow (autodiff-native)

Every calibration emits:

- **Profile SMM objective** curves for every estimated parameter — fix `θ_i` on a grid, re-optimise the rest; autodiff gives the inner optimisation free gradients. Flat profiles flagged.
- **Fisher Information Matrix** via `jax.hessian(loss)` or `J.T @ W @ J`; eigenspectrum and condition number.
- **Sloppy-direction report** — eigenvectors of the smallest FIM eigenvalues, rendered as human-readable weighted sums (e.g., "only `0.71·adstock_TV − 0.70·hill_half_sat_TV` is identified"). `MediaResponseParams` are expected to dominate here; the report makes this explicit rather than hidden.
- **Equifinality card** — multi-start end-point clusters + per-cluster counterfactual predictions.
- **Prior-sensitivity artifact** — posterior / NROY refit under ≥ 2 alternative prior specifications per sloppy direction; reports what fraction of each counterfactual ΔKPI span is prior-driven vs data-driven.
- **Synthetic-DGP recovery** — before trusting posterior / NROY on real data, a harness simulates from known θ*, runs the full pipeline, and checks coverage at nominal rate across ≥ 50 synthetic DGPs. Gates P3 exit.

### 9.2a Posterior inference pipeline: History Matching → SBI

Posterior inference is a **two-stage pipeline**, not a menu of alternatives:

**Stage 1 — History matching (HM).** Broad priors over all params. Cheap simulator runs (`vmap` over N ~ 10k–50k samples per wave). Compute implausibility per sample:

```
I(θ) = max_k  |m_obs_k − E[m_sim_k | θ]|  /  √(Var_obs_k + Var_sim_k + Var_disc_k)
```

Retain NROY = `{θ : I(θ) < 3}`. Between waves, fit a GP emulator over the current NROY to propose the next wave. Iterate 3–5 waves until NROY stabilises or simulation budget exhausts. Output: NROY samples + fitted density + the GP emulator.

**Stage 2 — SBI (SNPE via `sbijax`) trained on NROY.** Draw training simulations from the NROY region (not the full prior). Train a normalising-flow posterior estimator `q_φ(θ | x)` on (θ, x) pairs within NROY. Amortised: posterior for new observations is a forward pass. Diagnostics: simulation-based calibration (SBC), TARP coverage. Hierarchical structure (brand × region partial pooling) encoded in the prior and in the embedding network.

**Stage 3 — Observation-layer HMC (BlackJAX).** Where the observation layer is differentiable and conditionally Gaussian (sales likelihood, macro MIDAS weights), BlackJAX HMC on the obs-layer block gives an exact posterior conditional on the structural draw. Runs nested inside the SBI loop.

**Two-level counterfactual uncertainty reporting.** Every counterfactual output reports:
- **SBI credible interval** — tight; conditional on model structure + implausibility threshold.
- **NROY span** — wider; only assumes `I < 3`. This is the honest bound.

Large disagreement is a diagnostic signal (summary statistics too coarse, flow misspecified, or structural mis-specification).

**Dropped from the plan:** hand-rolled SMC-ABC (use `sbijax`), "neural posterior estimation" as a separate task (that *is* SNPE, now first-class).

### 9.3 Observation model

Split calibration target into state-space (kernel) and observation layer (`packages/abm/observation/`):

| Target | Cadence | Observation equation | Variance |
|--------|---------|----------------------|----------|
| `total_sales`, `brand_sales` | weekly | `y = Nπu`, `log u ~ N(0, σ²)` | small, estimated |
| `brand_share` | weekly | `logit(s) = logit(s_sim) + ε` | logit-normal |
| `avg_awareness/consideration/intent` | weekly | `y_srv ~ Binomial(n_panel, p_sim) / n_panel` | `p(1-p)/n_panel` — **time-varying** |
| `switching_matrix` row | weekly | Multinomial(`n_j,t`, π) | row covariance |
| `macro_factor` | monthly | `f_obs = Σ_w ω_w · f_w_sim + ε` | small |

- Survey targets gain a required `n_panel` column (loader fills default + flags in diagnostics).
- Macro targets gain a `cadence` column.
- Default macro aggregation: **MIDAS with Beta weights** (1–2 shape params per macro var); forward-fill stays as opt-in baseline.
- Survey moments enter the loss with **analytic inverse-variance weight** `w = n / [p(1-p)]` — no bootstrap needed for survey block.
- Optional **panel post-stratification** via `panel_weights.csv`; selection model only if post-strat leaves residual bias.

### 9.4 Default model (baked in, not feature-flagged)

Greenfield build → the identified simplified form is the **default**. The complex form becomes an opt-in research variant:

| # | Default choice | Rationale |
|---|----------------|-----------|
| D1 | State space = `{A, C, P}` (no standalone `F`, no `L`) | F modulates exposure multiplicatively, not state; L was a twin of P |
| D2 | Channel-pooled lift: `α_jk = α_k · m_j` | J·K → J+K; avoids per-cell over-parameterisation |
| D3 | `MediaResponseParams` (adstock + Hill) first-class, per-channel | These are the load-bearing params for spend-shift counterfactuals — cannot be hidden |
| D4 | One macro lag (lag-0) by default | Multi-lag `κ` is unidentified without sub-monthly data |
| D5 | Soft fatigue saturation (logistic, not hard-kinked) | Gradient-friendly for autodiff / HMC |
| D6 | Hierarchical priors across brand × region | Partial pooling is the default, not an add-on |
| D7 | `macro_kappa` at lag-0 only unless sub-monthly data | Identifiability |
| D8 | MNL softmax handles low-intent suppression | No `A_gate`/`C_gate` thresholds |

Opt-in research variants (behind a `variant:` config key, not feature flags on the default):

- **R1** — 5-state `(A, C, P, F, L)` with standalone fatigue and loyalty.
- **R2** — HMM funnel (discrete states: Unaware → Aware → Considering → Intending).
- **R3** — Single-state goodwill (Nerlove–Arrow) — predictive-ceiling null model.
- **R4** — Latent-class MNL over the default state-space.
- **R5** — Neural state-space (RNN) — upper-bound predictive accuracy only.

### 9.5 Model comparison (P4 study)

Compare default + R1–R5 on:

- **Primary: holdout log-score** (proper scoring rule, robust to misspecification).
- **Secondary:** 50%/90% PPI coverage on holdout; NROY / CF stability across regime splits; synthetic-DGP recovery rate.
- **Tiebreaker only:** BIC (assumes correct model class; here only useful for tie-breaking).

Decision rule: ship the simplest variant not dominated on primary. R3 (goodwill) as the null tells us whether the extra states earn their parameters.

### 9.6 Validation ladder

- **Internal:** conservation (`Σ brand sales = market`), monotonicity (doubling spend monotonically increases reach), Hypothesis property tests, golden outputs for fixed seed.
- **External:** time holdout, geographic holdout (if multi-region), brand holdout (if multi-brand), backtest over known interventions.
- **Counterfactual:** placebo interventions (should predict no change), dose-response monotonicity (−20%, 0%, +20%), natural-experiment backtest.
- **Structural invariance (Lucas).** Refit on pre/post a known regime change (price reset, channel launch, category shock); flag any θ whose estimate moves > 2σ across the split. Parameters that drift across regimes are predictive, not structural, and invalidate any counterfactual that crosses the boundary.
- **Synthetic-DGP recovery.** Before trusting posterior / NROY on real data, simulate from known θ, run the full pipeline, and check the NROY interval contains the true θ at nominal coverage. This tests pipeline inversion; the forward checks above cannot.
- **Extrapolation / support distance.** Every counterfactual scenario carries a Mahalanobis (or convex-hull) distance against the training design matrix and is badged `inside / boundary / outside historical envelope`. No naked outside-envelope point estimates.
- **Posterior predictive checks:** funnel shapes, trajectory coverage (50%/90% PPI), switching matrix row-norms, weekly share change distribution — required acceptance screen in UI.

### 9.7 Simulation studies (first-class)

| Study | Method | Output |
|-------|--------|--------|
| Global sensitivity | Sobol / Morris | Ranked parameter list |
| Uncertainty propagation | Monte Carlo over SBI posterior and NROY | Fan charts, 5/50/95 percentiles, NROY span |
| Scenario sweep | Factorial / LHS | Pareto front, KPI-vs-lever heatmap |
| Power analysis | Repeated sim + hypothesis test | Sample-size curves |
| Counterfactual robustness | Evaluate scenario at every NROY point | ΔKPI distribution + tolerance flag |

Emulators (`packages/abm/emulators/`):
- **GP between HM waves** (≤ 8 active dims post-screening) — proposes the next wave's sampling density.
- **MLP for high-dim studies** when SBI posterior already exists — reuses the SBI embedding network where possible.
- Emulator uncertainty is always propagated; a naked emulator prediction without a confidence band cannot render in the UI.

### 9.8 Robust counterfactual optimisation (first-class product)

`/optimizations` is a top-level API resource, not a study. Inputs: a KPI objective (e.g., maximise brand sales), constraints (budget, per-channel floors/ceilings, reach targets), and a calibration id. Output: an allocation that is **robust across the NROY set** with a worst-case ΔKPI bound.

Two modes:
- **Best-mean:** maximise `E_posterior[KPI]`.
- **Robust (default):** `max_x min_{θ ∈ NROY} KPI(x, θ)` — the allocation whose worst-case NROY outcome is best. This is the honest decision-support output.

Both modes report the support-distance badge on the proposed allocation.

## 10. Data contracts & storage

- **Parquet-native ingestion.** CSV accepted at upload but immediately converted to Parquet + validated with `pandera`. Schemas live in `packages/abm/abm/io/schemas.py`. No legacy param-name mapper — one canonical schema from day one.
- **Config-vs-data split.** Analyst knobs (frequency caps, priors, scenarios, calibration bounds, segment modifiers) live in YAML → pydantic. Tabular data (spend, pricing, macro, agents, targets) lives in Parquet. `run_id` fingerprints dataset and config **separately** so drift is attributable.
- **Content-addressed runs.** `run_id = sha256(dataset_fingerprint, config_fingerprint, code_version, seed)`. `code_version` is the `packages/abm` subtree sha — not the monorepo sha, so frontend-only PRs do not invalidate cached runs. Immutable outputs; rerun → new `run_id`.
- **Layout:**
  ```
  s3://abm/
  ├── datasets/{dataset_id}/*.parquet
  ├── configs/{config_id}/*.yaml
  ├── runs/{run_id}/{manifest.json, timeseries.parquet, brand_timeseries.parquet,
  │                  funnel.parquet, geo_timeseries.parquet, diagnostics/...}
  ├── calibrations/{calib_id}/{
  │     nroy_samples.parquet,          # Stage 1: HM output
  │     nroy_emulator.pkl,             # Stage 1: fitted GP over NROY
  │     sbi_posterior.pkl,             # Stage 2: trained normalising flow
  │     sbi_samples.parquet,           # Stage 2: posterior draws
  │     equifinality_card.json,
  │     fim.parquet, profile_smm/*.parquet,
  │     prior_sensitivity.json,
  │     sbc_diagnostics.json,          # SBI calibration check
  │     invariance_report.json         # regime-split refit
  │   }
  ├── optimizations/{opt_id}/{manifest.json, allocation.parquet, worst_case_bound.json}
  └── studies/{study_id}/{manifest.json, runs/{run_id}/...}
  ```

## 11. Frontend requirements

React/Vite SPA from day one (no Streamlit interim). TypeScript client auto-generated from the FastAPI OpenAPI schema.

Pages: **Datasets, Configs, Runs, Calibrations, Scenarios, Optimizations, Studies, Results.**

**Counterfactual-UX requirements** (load-bearing for the product bet — surface these prominently, not as sub-features):

- Every scenario KPI is shown as a range with its NROY / posterior span, never a naked point estimate.
- Every scenario carries a **support-distance badge** (`inside / boundary / outside historical envelope`) with tooltip explaining the Mahalanobis distance against the training design.
- Every counterfactual output stamps the scientific non-goals from §4 (competitive-response assumption, spend-measurement-error assumption, etc.).
- Prior-sensitivity share (what fraction of the ΔKPI span is prior-driven) is visible on the same card as the KPI.
- **Two-level uncertainty rendering:** the **SBI credible interval** and the **NROY span** are both shown, side by side, with a visual indicator when they disagree materially (signals summary-stat weakness or flow misspecification).
- **Optimizations page** (tied to `/optimizations` endpoint) renders the robust allocation, its worst-case NROY bound, and a diff against any baseline allocation.

API-first: notebooks, CI, and BI tools hit the same endpoints.

## 12. Success metrics

| Metric | Target |
|--------|--------|
| Synthetic-DGP recovery | NROY covers true θ at nominal rate (±5 pp) across ≥ 50 synthetic DGPs |
| SBI calibration (SBC) | Uniform rank histograms per param; TARP coverage within ±5 pp of nominal |
| UI responsiveness during a 30-min calibration | Stays interactive; progress updates ≤ 2 s cadence |
| Duplicate job submission | Short-circuits to existing result (no re-compute) |
| Fraction of calibrations with full diagnostic card | 100% after P3 |
| Holdout PPI coverage | 50% PPI ~50% hits; 90% PPI ~90% hits (within ±5 pp) |
| Counterfactual uncertainty reported | Always — NROY span + SBI credible interval, never a naked point estimate |
| Scenarios outside historical envelope | Flagged on every output; refused without explicit acknowledgement |
| Robust optimisation available | `/optimizations` endpoint ships; worst-case NROY bound on every allocation |

## 13. Risks

| Risk | Mitigation |
|------|------------|
| JAX learning curve / debug difficulty | Start with `eqx.filter_jit`; keep `jax.disable_jit()` test mode; numba fallback is an escape hatch only if profiling demands |
| SBI flow misspecification gives overconfident posterior | SBC + TARP coverage as acceptance gates; divergence between SBI CI and NROY span flags this at UI level |
| HM simulation budget explodes | GP emulator between waves; adaptive wave sizing; hard budget cap configurable |
| Equifinality reveals prior decisions were ambiguous | Frame as rigor; NROY summaries bracket rather than contradict |
| Redis SPOF | AOF-persisted single node is fine for current scale; documented managed-Redis upgrade path |
| Robust optimisation too conservative | Offer best-mean mode alongside robust; both reported by default |

## 14. Open questions

1. Is individual-level data (panel / CRM) available to anchor agent-level states?
2. Which counterfactuals do decisions actually rest on? Validation suite targets *those*.
3. Deployment target: single machine, VM fleet, or Kubernetes?
4. How "live" is data? Weekly arrivals → nightly recal + drift monitor.
5. GPU availability for SBI flow training? (Training is the one place GPU substantially helps; JAX supports transparently.)
6. Cadence of regime changes in the target market — how many natural regime splits exist for invariance testing?

## 15. Phase exit criteria (summary)

See `IMPLEMENTATION_PLAN.md` for task breakdown.

| Phase | Exit criteria |
|-------|---------------|
| **P0** Foundations | Monorepo boots (uv workspace), CI green, Docker compose stack healthy |
| **P1** Kernel + config | JAX kernel runs end-to-end on a synthetic dataset; hierarchical priors default; YAML configs hydrate via pydantic; synthetic-DGP smoke test passes |
| **P2** Backend + workers | FastAPI + arq + Redis + object store; SSE progress; cancellation; content-addressed `run_id`; no Streamlit |
| **P3** Calibration | HM → SBI pipeline produces posterior + NROY; BlackJAX HMC on obs layer; FIM / profile SMM / equifinality / prior-sensitivity diagnostics; synthetic-DGP recovery gate passed |
| **P4** Validation | Coverage report, placebo, dose-response, regime-invariance, support-distance run automatically; SBC + TARP on SBI; PPC acceptance gate enforced from day one |
| **P5** Studies & optimisation | Sobol, UQ, sweep, HM, CF-robustness all launchable; robust `/optimizations` endpoint live with worst-case NROY bounds |
| **P6** Frontend | React SPA covers all pages with two-level uncertainty rendering and support-distance badges |
