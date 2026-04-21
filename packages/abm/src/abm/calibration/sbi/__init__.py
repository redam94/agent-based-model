"""SBI (SNPE via the PyTorch-based ``sbi`` package) trained on NROY samples.

Runs in its own process space — PyTorch, not JAX — because ``sbi`` does not
target JAX. The worker shells out to a subprocess task that produces
``sbi_posterior.pkl`` + ``sbi_samples.parquet``; the rest of the pipeline
(HM, HMC, analysis) stays in JAX.
"""

from abm.calibration.sbi.artifacts import (
    ParameterSummary,
    PosteriorManifest,
    effective_sample_size,
    gelman_rubin_rhat,
    summarise_posterior,
    write_posterior_artifacts,
)
from abm.calibration.sbi.diagnostics import (
    SBCReport,
    TARPReport,
    fake_well_calibrated_posterior,
    sbc_ranks,
    sbc_uniformity,
    tarp_coverage,
)
from abm.calibration.sbi.hierarchical_view import (
    HierarchicalPosteriorView,
    slice_posterior_to_pytree,
)
from abm.calibration.sbi.prior_sensitivity import (
    PriorSensitivityReport,
    run_prior_sensitivity,
)
from abm.calibration.sbi.recovery_harness import (
    RecoveryReport,
    run_recovery_harness,
)
from abm.calibration.sbi.train import (
    SNPEConfig,
    SNPEPosterior,
    load_posterior_pkl,
    sample_posterior,
    save_posterior_pkl,
    save_samples_parquet,
    train_snpe,
)

__all__ = [
    "HierarchicalPosteriorView",
    "ParameterSummary",
    "PosteriorManifest",
    "PriorSensitivityReport",
    "RecoveryReport",
    "SBCReport",
    "SNPEConfig",
    "SNPEPosterior",
    "TARPReport",
    "effective_sample_size",
    "fake_well_calibrated_posterior",
    "gelman_rubin_rhat",
    "load_posterior_pkl",
    "run_prior_sensitivity",
    "run_recovery_harness",
    "sample_posterior",
    "save_posterior_pkl",
    "save_samples_parquet",
    "sbc_ranks",
    "sbc_uniformity",
    "slice_posterior_to_pytree",
    "summarise_posterior",
    "tarp_coverage",
    "train_snpe",
    "write_posterior_artifacts",
]
