"""Validation ladder: property checks, PPC/coverage/placebo/invariance,
support-distance, publish gate."""

from abm.validation.coverage import posterior_coverage_report
from abm.validation.dose_response import DoseResponsePoint, dose_response_check
from abm.validation.gate import GateResult, publish_gate, write_gate_result
from abm.validation.holdout import (
    HoldoutSplit,
    brand_holdout,
    geo_holdout,
    time_holdout,
)
from abm.validation.invariance import invariance_check
from abm.validation.model_comparison import (
    ModelComparisonReport,
    VariantResult,
    rank_variants,
)
from abm.validation.natural_experiment import (
    NaturalExperimentResult,
    natural_experiment_report,
)
from abm.validation.placebo import placebo_check
from abm.validation.ppc import posterior_predictive_check
from abm.validation.report import ValidationReport, write_report_json
from abm.validation.support_distance import (
    EnvelopeClass,
    SupportDistanceResult,
    classify_support_distance,
    support_distance_report,
)

__all__ = [
    "DoseResponsePoint",
    "EnvelopeClass",
    "GateResult",
    "HoldoutSplit",
    "ModelComparisonReport",
    "NaturalExperimentResult",
    "SupportDistanceResult",
    "ValidationReport",
    "VariantResult",
    "brand_holdout",
    "classify_support_distance",
    "dose_response_check",
    "geo_holdout",
    "invariance_check",
    "natural_experiment_report",
    "placebo_check",
    "posterior_coverage_report",
    "posterior_predictive_check",
    "publish_gate",
    "rank_variants",
    "support_distance_report",
    "time_holdout",
    "write_gate_result",
    "write_report_json",
]
