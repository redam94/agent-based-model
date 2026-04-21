"""Simulated Method of Moments loss, weight matrices, moment selection."""

from abm.calibration.smm.crn_average import (
    k_seed_averaged_sim,
    k_seed_mean_and_std,
)
from abm.calibration.smm.loss import (
    huber_rho,
    present_index,
    residual_on_presence,
    smm_loss_from_moments,
    smm_loss_huber,
)
from abm.calibration.smm.optimize import (
    EquifinalityCluster,
    MultiStartResult,
    OptResult,
    SMMConfig,
    assert_full_chain_differentiable,
    calibrate_smm,
    equifinality_card,
    multi_start_calibrate,
)
from abm.calibration.smm.param_space import ParamSpace, params_leaves_flat
from abm.calibration.smm.weights import (
    analytic_survey_weights,
    block_bootstrap_residuals,
    block_bootstrap_tbr,
    efficient_weight_matrix,
    first_stage_diagonal_weights,
)

__all__ = [
    "EquifinalityCluster",
    "MultiStartResult",
    "OptResult",
    "ParamSpace",
    "SMMConfig",
    "analytic_survey_weights",
    "assert_full_chain_differentiable",
    "block_bootstrap_residuals",
    "block_bootstrap_tbr",
    "calibrate_smm",
    "efficient_weight_matrix",
    "equifinality_card",
    "first_stage_diagonal_weights",
    "huber_rho",
    "k_seed_averaged_sim",
    "k_seed_mean_and_std",
    "multi_start_calibrate",
    "params_leaves_flat",
    "present_index",
    "residual_on_presence",
    "smm_loss_from_moments",
    "smm_loss_huber",
]
