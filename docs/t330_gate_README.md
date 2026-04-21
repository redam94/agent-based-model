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

**Not a clean pass.** Both reports show:

| Criterion | Tolerance | Canonical (per-round) | Amortised |
|---|---|---|---|
| mean point error (std-units) | < 2.5 | **0.83** ✓ | 0.86 ✓ |
| 50%-credible coverage | 0.5 ± 0.15 | **0.509** ✓ | 0.506 ✓ |
| 90%-credible coverage | 0.9 ± 0.15 | **0.878** ✓ | 0.865 ✓ |
| max single-round single-param error | < 5σ | **6.14σ** ✗ | 7.05σ ✗ |
| fraction of errors > 3σ | (reported) | 1.7% | 2.0% |
| fraction of errors > 5σ | (reported) | 0.17% | 0.17% |

Mean and coverage criteria pass clearly. The max-error criterion fails at 5σ
in both modes.

## What the failure tells us

The 6σ outlier is on `choice.outside_option_intercept`, at `theta_star=2.916`
(a tail-of-prior sample), with `posterior_std=0.137` — i.e. the posterior is
narrow but biased. 11 of 24 parameters see at least one round with error > 3σ.
The pattern is consistent between amortised and per-round, which means it is
not an amortisation artifact: SNPE-learned flows (with either budget) show
persistent over-confidence at prior-tail theta-stars where training is sparse.

This is a known SBC failure mode: the flow extrapolates poorly into the
prior's tails, and its uncertainty estimate shrinks where it shouldn't. On
*average* it's calibrated (coverage = nominal). On individual tail draws it
is not.

## What to do with this

The gate infrastructure is wired and producing the right shape of data. The
"pass" under a mean-only criterion would be misleading; the max-error
criterion catches the real overconfidence. Production use of this
calibration stack should either:

1. **Tighten prior bounds** so tail regions are adequately sampled during
   training (a pre-HM flat prior shrunk by NROY after one or more HM waves
   would naturally accomplish this), or
2. **Raise the training budget** into the thousands — a quick N_train=2000
   run (see `t330_gate_report_amortised.json` for the N_train=500 reference)
   did not fix it; needs investigation at 5-10k.
3. **Switch sampling method** to `sample_with='mcmc'` in
   [`packages/abm/src/abm/calibration/sbi/train.py`](../packages/abm/src/abm/calibration/sbi/train.py)
   — MCMC avoids flow-tail pathologies but is 10x slower.

None of these are addressable in the gate-runner session; they are
calibration-stack choices the P3 pipeline owns.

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
