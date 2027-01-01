"""Standard design problems for thin-film coatings, differentiable and with reference solutions."""

from .api import init_params, loss, metrics, random_losses, regret, to_params, to_thickness, validate_problem
from .problems import PROBLEMS, ar_coating_glass, bragg_mirror, notch_filter, pv_ar_coating
from .types import BenchmarkProblem, ReferenceSolution

__version__ = "0.1.0"
__all__ = [
    "PROBLEMS",
    "BenchmarkProblem",
    "ReferenceSolution",
    "ar_coating_glass",
    "bragg_mirror",
    "init_params",
    "loss",
    "metrics",
    "notch_filter",
    "pv_ar_coating",
    "random_losses",
    "regret",
    "to_params",
    "to_thickness",
    "validate_problem",
]
