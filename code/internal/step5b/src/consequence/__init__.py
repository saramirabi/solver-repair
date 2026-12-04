"""Step 5B mathematical consequence evaluator (Protocol v1.2).

Dialogue-free: takes a validated gold model M*, a corrupted model M~, a solver configuration
and tolerances, and returns three separate outputs per item (consequence class, certainty /
evaluability status, oracle recommendations) plus the full quantities behind them.
"""

from .model import LinearModel, Problem, OneSided
from .backends import NumericBackend, ExactBackend, ExactUnsupported, Outcome
from .evaluator import (
    EvalConfig,
    Tolerances,
    evaluate,
    certify_relation,
    classify,
    check_class_restrictions,
    observed_outcome,
    aggregate_regret,
    weakly_loss_optimal,
)

__all__ = [
    "LinearModel", "Problem", "OneSided", "NumericBackend", "ExactBackend", "ExactUnsupported",
    "Outcome", "EvalConfig", "Tolerances", "evaluate", "certify_relation", "classify",
    "check_class_restrictions", "observed_outcome", "aggregate_regret", "weakly_loss_optimal",
]
