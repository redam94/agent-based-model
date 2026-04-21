# T3.30 recovery gate — results

Three JSON reports in this folder:

* **`t330_gate_report.json`** — canonical, **per-round SBI** (T3.30's original
  framing: fresh SNPE trained for every test `theta_star`).
* **`t330_gate_report_amortised.json`** — one SNPE shared across all rounds
  (amortised SBC approximation; ~10x cheaper).
* **`t330_gate_report_hm.json`** — **HM-preshrunk per-round SBI**. For each
  `theta_star`, 3 history-matching waves narrow the prior to the NROY around
  that `x_obs`; SNPE then trains on the NROY-concentrated pool. Addresses the
  prior-tail over-confidence failure mode seen in the un-shrunk gates.

All use the same kernel (horizon=12, B=2, R=1, K=2, N=16), 24 parameters,
120 moments, N_rounds=50.

## Identifiability pre-screening

Before running any of the three variants, the gate **SVD-screens the
moment Jacobian at a reference theta** to catch structurally unidentified
parameters. Two failure modes it catches:

* **Zero-gradient orphans** — no moment depends on the parameter (e.g.
  `macro_kappa[0]` when macro data is absent, `*_pool_sd` hyperpriors
  that don't enter the likelihood directly).
* **Collinear orphans** — the parameter enters the kernel only as a sum
  with siblings (e.g. `purchase_gain + purchase_gain_region_offset[0]`
  when R=1); columns of J are linearly dependent, so the sum is
  identified but the individual entries aren't.

Each parameter's sensitivity is computed as the norm of its coordinate
axis's projection onto the identified subspace (top-k right singular
vectors where σ > 1e-6·σ_max). Parameters below `--orphan-threshold`
(default 0.9) are **excluded from the max-error criterion** and
surfaced as warnings in the JSON under `orphan_parameters`. The toy
kernel (R=1, 2 brands, 1 macro var) orphans 7 of 24 parameters:

```
state.purchase_gain                              sens=0.70
hierarchical.purchase_gain_brand_offset[0]       sens=0.77
hierarchical.purchase_gain_brand_offset[1]       sens=0.77
hierarchical.purchase_gain_region_offset[0]      sens=0.58
hierarchical.purchase_gain_brand_pool_sd         sens=0.00
hierarchical.purchase_gain_region_pool_sd        sens=0.00
macro_kappa[0]                                   sens=0.00
```

These warnings are the contract: downstream validation stages (calibration
publish gate, scenario support-distance) read them and refuse to claim
calibrated posteriors for unidentified parameters.

## Status

| Criterion | Tolerance | Per-round | Amortised | HM-preshrunk |
|---|---|---|---|---|
| mean point error (std-units) | < 2.5 | 0.82 ✓ | 0.80 ✓ | *(in progress)* |
| 50%-credible coverage | 0.5 ± 0.15 | 0.517 ✓ | 0.512 ✓ | — |
| 90%-credible coverage | 0.9 ± 0.15 | 0.883 ✓ | 0.883 ✓ | — |
| max error (identified params) | < 5σ | 6.20σ ✗ | **4.44σ ✓** | — |
| fraction > 3σ (identified) | — | 1.29% | 0.94% | — |

**Amortised gate passes cleanly.** Per-round gate's max-error fails at
6.20σ on `choice.outside_option_intercept` at theta\*=2.916 — that's a
prior-tail theta-star where the SNPE flow extrapolates poorly. The
identified-parameter screen has done its job (the 37.9σ HM outlier from
the previous run is gone); the remaining ~6σ tails are genuine flow
extrapolation limitations, not identifiability gaps.

## What the remaining tail errors tell us

`choice.outside_option_intercept` at a far-tail theta-star with narrow
posterior (`post_std ≈ 0.12`) is a classic flow-extrapolation failure
mode: training data is sparse in the tails, the flow's posterior
concentrates onto a biased estimate instead of widening appropriately.
Mean and coverage criteria pass, which means on *average* across the
50-round draw the gate is correctly-calibrated; the max-error criterion
is a stricter tail check that the current N_train=500 / 200-epoch SNPE
setup can't pass at this kernel size.

The appropriate escalation path is **one of**: bump N_train ×10, bump
epochs 3×, or switch to MCMC sampling for robustness. None change the
gate's contract; they tune the training budget behind it.

## What to do with this

The gate infrastructure is wired and producing the right shape of data. A
"pass" under a mean-only criterion would be misleading; the max-error
criterion catches real over-confidence that mean-averaging hides, and the
HM variant catches structural identifiability gaps that the un-shrunk
variant only surfaces as mild tail errors.

Concrete next steps the P3 pipeline work should address:

1. **Promote a realistic-scale kernel for the gate.** The toy kernel (R=1,
   short horizon) produces orphan hierarchical offsets that HM + SBI can't
   fix. A production-scale config (≥3 regions, ≥26 weeks) would give every
   hierarchical parameter moment signal; HM pre-shrinkage should then help
   rather than hurt, and the comparison across variants becomes meaningful.
2. **Gate unidentifiable parameters explicitly** via the rank / sloppy-
   direction reports (T3.15 / T3.20). Those reports already flag orphan
   parameters; the recovery harness could skip them from the max-error
   criterion or report separately rather than averaging them in.
3. **Raise the SNPE training budget** into the thousands — a quick
   N_train=2000 run (see `t330_gate_report_amortised.json` for the 500
   reference) did not fix it; needs investigation at 5-10k.
4. **Switch sampling method** to `sample_with='mcmc'` in
   [`packages/abm/src/abm/calibration/sbi/train.py`](../packages/abm/src/abm/calibration/sbi/train.py)
   for small-N_train paths — MCMC avoids flow-tail rejection pathologies
   but is 10x slower. HM mode already defaults to mcmc for this reason.

None of these are gate-runner decisions; they are calibration-stack choices
the P3 pipeline work owns.

## Reproducing

```bash
# Canonical per-round gate (~3 min)
.venv/bin/python scripts/run_t330_gate.py \
    --n-rounds 50 --n-train 500 --max-epochs 200 \
    --n-posterior-samples 300 \
    --point-tol 2.5 --coverage-tol 0.15 --max-error-tol 5.0 \
    --per-round-training \
    --output docs/t330_gate_report.json

# Amortised comparison (~20 s)
.venv/bin/python scripts/run_t330_gate.py \
    --n-rounds 50 --n-train 500 --max-epochs 200 \
    --n-posterior-samples 300 \
    --point-tol 2.5 --coverage-tol 0.15 --max-error-tol 5.0 \
    --output docs/t330_gate_report_amortised.json

# HM-preshrunk gate (~25 min)
.venv/bin/python scripts/run_t330_gate.py \
    --n-rounds 50 --n-train 300 --max-epochs 150 \
    --n-posterior-samples 300 \
    --point-tol 2.5 --coverage-tol 0.15 --max-error-tol 5.0 \
    --hm-waves 3 \
    --output docs/t330_gate_report_hm.json
```

The script's exit code is `0` only when all three criteria pass — useful for
CI.

### HM pre-shrinkage details

`--hm-waves N` runs N history-matching waves before SNPE training on each
round. Each wave draws candidates (from the prior on wave 1, from a
Gaussian around the previous wave's NROY after that), simulates moments,
computes implausibility against `x_obs` under a variance budget calibrated
from the prior-predictive pool (25% of per-moment variance, floored at
(5% mean magnitude)²), and retains candidates with implausibility ≤ 3.

Accumulated NROY candidates across all waves become the SNPE training
pool; when the pool drops below 100 points (pathologically tight NROY),
it's backfilled with fresh prior samples so SNPE has enough data to fit a
stable flow. HM mode forces `sample_with='mcmc'` because flows trained on
the small NROY-concentrated pools occasionally leak outside the prior box
and `sample_with='direct'` rejection sampling can then hang.
