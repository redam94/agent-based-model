"""Robust counterfactual optimisation: best-mean and min-max over NROY."""

from abm.optimization.best_mean import (
    BestMeanConfig,
    BestMeanResult,
    optimise_best_mean,
)

__all__ = [
    "BestMeanConfig",
    "BestMeanResult",
    "optimise_best_mean",
]
