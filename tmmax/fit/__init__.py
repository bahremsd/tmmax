"""Layer 4: fit thickness, dispersion parameters and n, k to measured spectra."""

from .batch import fit_batch, fit_sequence
from .data import to_fit_data
from .fisher import (
    UncertaintyPrediction,
    fisher_information,
    jacobian,
    predicted_uncertainty,
    select_measurements,
    sensitivity_map,
)
from .freeform import Knots, prior, smoothness
from .initial_guess import SwanepoelResult, cauchy_start, substrate_index_from_transmission, swanepoel
from .least_squares import least_squares
from .metrics import InfoCriteria, chi2, information_criteria, information_criteria_of, reduced_chi2, rmse
from .model import (
    QUANTITIES,
    FitModel,
    FitProblem,
    Regularizer,
    bind,
    fitted_stack,
    list_parameters,
    make_model,
    predict,
    residual,
)
from .pointwise import PointwiseResult, find_branch_jumps, pointwise_nk, smooth_refine, to_material
from .problems import (
    Dataset,
    JointModel,
    JointProblem,
    dataset_chi2,
    global_fit,
    joint_model,
    joint_residual,
    joint_residual_parts,
)
from .reflectometry import FFTThickness, calibrated_reflectance, fft_thickness, fringe_thickness, refine_thickness
from .reverse import (
    Measured,
    RevEngResult,
    ShiftedIndex,
    high_correlation,
    identifiability_report,
    produced_stack,
    reverse_engineer,
)
from .spectro import film_on_substrate
from .types import FitData, FitResult
from .uncertainty import FitIssue, ParamRow, diagnose, format_report, parameter_table, top_correlations
from .weights import sigma_absolute, sigma_relative

__all__ = [
    "QUANTITIES",
    "Dataset",
    "FFTThickness",
    "FitData",
    "FitIssue",
    "FitModel",
    "FitProblem",
    "FitResult",
    "InfoCriteria",
    "JointModel",
    "JointProblem",
    "Knots",
    "Measured",
    "RevEngResult",
    "ShiftedIndex",
    "ParamRow",
    "PointwiseResult",
    "Regularizer",
    "SwanepoelResult",
    "UncertaintyPrediction",
    "bind",
    "calibrated_reflectance",
    "cauchy_start",
    "chi2",
    "dataset_chi2",
    "diagnose",
    "fft_thickness",
    "film_on_substrate",
    "find_branch_jumps",
    "fisher_information",
    "fit_batch",
    "fit_sequence",
    "fitted_stack",
    "format_report",
    "fringe_thickness",
    "global_fit",
    "information_criteria",
    "information_criteria_of",
    "jacobian",
    "joint_model",
    "joint_residual",
    "joint_residual_parts",
    "least_squares",
    "list_parameters",
    "make_model",
    "parameter_table",
    "pointwise_nk",
    "predict",
    "predicted_uncertainty",
    "prior",
    "reduced_chi2",
    "refine_thickness",
    "residual",
    "rmse",
    "select_measurements",
    "sensitivity_map",
    "sigma_absolute",
    "sigma_relative",
    "smooth_refine",
    "high_correlation",
    "identifiability_report",
    "produced_stack",
    "reverse_engineer",
    "smoothness",
    "substrate_index_from_transmission",
    "swanepoel",
    "to_fit_data",
    "to_material",
    "top_correlations",
]
