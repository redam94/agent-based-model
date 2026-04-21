"""Literature-derived priors; hierarchical brand x region partial pooling."""

from .hierarchical import hierarchical_prior_model, sample_params

__all__ = ["hierarchical_prior_model", "sample_params"]
