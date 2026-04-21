# `abm` — simulation kernel + calibration + validation

Pip-installable Python library. Zero web / queue dependencies.

## Modules

- `kernel/` — JAX + equinox simulation kernel (pure; CRN via `PRNGKeyArray`)
- `config/` — pydantic v2 config models hydrated from YAML
- `io/` — Parquet schemas (pandera), dataset / config fingerprinting
- `observation/` — observation families (Binomial, LogitNormal, LogNormal, Multinomial, MIDAS)
- `calibration/`
  - `smm/` — SMM loss, moment selection, weight matrices
  - `identifiability/` — FIM, profile SMM objective, sloppy-direction diagnostics
  - `hm/` — history matching, implausibility, NROY
  - `sbi/` — SBI (SNPE via sbijax) trained on NROY
  - `hmc/` — BlackJAX HMC on the differentiable obs layer
  - `priors/` — literature-derived + hierarchical priors
- `optimization/` — robust counterfactual optimiser (best-mean & min-max over NROY)
- `validation/` — PPC, coverage, invariance, support-distance
- `studies/` — Sobol, Morris, LHS, UQ, CF-robustness
- `emulators/` — GP (between HM waves), MLP (high-dim)
- `variants/` — opt-in research variants (R1–R5)
