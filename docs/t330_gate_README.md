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

## Status

**No variant is a clean pass.** All three reports show:

| Criterion | Tolerance | Canonical (per-round) | Amortised | HM-preshrunk |
|---|---|---|---|---|
| mean point error (std-units) | < 2.5 | 0.83 ✓ | 0.86 ✓ | 1.19 ✓ |
| 50%-credible coverage | 0.5 ± 0.15 | 0.509 ✓ | 0.506 ✓ | 0.450 ✓ |
| 90%-credible coverage | 0.9 ± 0.15 | 0.878 ✓ | 0.865 ✓ | 0.782 ✓ |
| max single-round single-param error | < 5σ | 6.14σ ✗ | 7.05σ ✗ | **37.9σ ✗** |
| fraction of errors > 3σ | (reported) | 1.7% | 2.0% | **7.6%** |
| fraction of errors > 5σ | (reported) | 0.17% | 0.17% | **2.3%** |

Mean + coverage pass in every variant. Max-error fails in all three — and
**HM pre-shrinkage makes the tail significantly worse**, not better.

## What the failures tell us

### Un-shrunk (per-round, amortised)

The 6-7σ outliers sit on prior-tail theta-stars where the training pool is
sparse. SNPE flows extrapolate poorly into tails and their uncertainty
estimates shrink where they shouldn't. On *average* coverage is calibrated;
on individual tail draws it isn't. Known SBC failure mode.

### HM-preshrunk (much worse tail)

The 37.9σ outlier is on `hierarchical.purchase_gain_region_offset[0]` at
`theta*=-0.34`, with `post_mean=-0.005` and `post_std=0.009` — a posterior
that is absurdly confident at the wrong value.

The root cause: **with only R=1 region in the toy kernel, the region offset
is structurally unidentifiable** — no moment depends on it. Without HM,
the SNPE posterior for this parameter spans the prior with appropriate
diffuseness. With HM, the NROY-concentrated training pool teaches the flow
that the parameter is "always near zero" (because the prior centers there
and the likelihood doesn't push otherwise), and the flow collapses to a
tight hyper-confident posterior at the prior mean.

So HM pre-shrinkage is **the right move for identified parameters and the
wrong move for orphans**. On this toy kernel with one region, many
hierarchical offsets are orphaned by construction. In the production
configuration (multiple regions, multiple brands, multiple periods) these
parameters would have moment signal and HM would help rather than hurt.

This is exactly the kind of failure mode a gate is supposed to surface. A
rubber-stamp "pass" here would paper over a serious identifiability gap.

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
