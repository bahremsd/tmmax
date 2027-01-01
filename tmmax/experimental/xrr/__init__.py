"""Specular X-ray and neutron reflectivity. Lengths are angstrom here, as in reflectometry programs. Experimental."""

from .instrument import apply_footprint, correct_footprint, footprint_factor, smear_gaussian
from .io import XrrData, read_reflectivity, sld_from_formula
from .kernel import (
    angle_from_q,
    check_xrr_stack,
    critical_q,
    delta_beta_from_sld,
    q_from_angle,
    reflectivity,
    reflectivity_amplitude,
    sld_from_delta_beta,
)
from .model import XrrModel, fit_xrr, neutron_sld, number_density, simulate, xray_sld

__all__ = [
    "XrrData",
    "XrrModel",
    "angle_from_q",
    "apply_footprint",
    "check_xrr_stack",
    "correct_footprint",
    "critical_q",
    "delta_beta_from_sld",
    "fit_xrr",
    "footprint_factor",
    "neutron_sld",
    "number_density",
    "q_from_angle",
    "read_reflectivity",
    "reflectivity",
    "reflectivity_amplitude",
    "simulate",
    "sld_from_delta_beta",
    "sld_from_formula",
    "smear_gaussian",
    "xray_sld",
]
