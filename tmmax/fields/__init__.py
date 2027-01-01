"""Layer 4: electric field, power flow and absorption inside a stack."""

from .absorption import LayerAbsorption, layer_absorption, superstrate_absorption
from .analytic import (
    AbsorptionCoefficients,
    absorption_coefficients,
    evaluate_absorption,
    integrate_absorption,
    integrate_absorption_weighted,
)
from .lidt import (
    InterfaceFields,
    LayerPeaks,
    absolute_field,
    high_index_peak_fraction,
    interface_field_intensity,
    layer_peak_intensity,
    lidt_term,
    smooth_max,
)
from .profile import FieldProfile, field_profile, resample_profile, suggest_points_per_layer

__all__ = [
    "AbsorptionCoefficients",
    "FieldProfile",
    "InterfaceFields",
    "LayerAbsorption",
    "LayerPeaks",
    "absolute_field",
    "absorption_coefficients",
    "evaluate_absorption",
    "field_profile",
    "high_index_peak_fraction",
    "integrate_absorption",
    "integrate_absorption_weighted",
    "interface_field_intensity",
    "layer_absorption",
    "layer_peak_intensity",
    "lidt_term",
    "resample_profile",
    "smooth_max",
    "suggest_points_per_layer",
    "superstrate_absorption",
]
