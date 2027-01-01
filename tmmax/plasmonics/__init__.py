"""Layer 4: surface plasmon resonance in prism coupling."""

from .prism import facet_transmittance, prism_external_angle, prism_internal_angle
from .spr import (
    Resonance,
    SPRSensor,
    figure_of_merit,
    find_resonance,
    intensity_sensitivity,
    make_sensor,
    phase_sensitivity,
    reflectance,
    resonance_metrics,
    resonance_sensitivity,
    spp_index,
    spr_matching_angle,
)

__all__ = [
    "Resonance",
    "SPRSensor",
    "facet_transmittance",
    "figure_of_merit",
    "find_resonance",
    "intensity_sensitivity",
    "make_sensor",
    "phase_sensitivity",
    "prism_external_angle",
    "prism_internal_angle",
    "reflectance",
    "resonance_metrics",
    "resonance_sensitivity",
    "spp_index",
    "spr_matching_angle",
]
