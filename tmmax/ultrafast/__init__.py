"""Layer 4: phase, group delay and dispersion of coatings. Frequencies in rad/fs, delays in fs."""

from .advice import precision_advice
from .analytic import gti_gdd, gti_group_delay, qw_center_delay, sellmeier_gvd
from .angular import AngularPhase, angular_phase, lateral_shift, phase_slope
from .bulk import BulkDispersion, material_dispersion, plate_phase
from .dispersion import Dispersion, check_dispersion, dispersion, dispersion_at
from .merit import (
    band_weights,
    dispersive_mirror_merit,
    dispersive_mirror_term,
    gd_error,
    gd_term,
    gdd_error,
    gdd_ripple,
    gdd_term,
    phase_error,
    reflectance_error,
    reflectance_floor,
)
from .phase import PhaseDerivatives, derivative_tower, phase_derivatives, unwrap_phase
from .system import angle_average, bounces, check_same_grid, coated_plate_transmission, combine
from .tolerance import (
    DispersionObservable,
    DispersionTolerance,
    band_variance,
    dispersion_observable,
    gdd_sigma_penalty,
    gdd_tolerance,
    systematic_shift,
)
from .units import C_M_PER_FS, omega_to_wavelength, wavelength_to_omega

__all__ = [
    "C_M_PER_FS",
    "AngularPhase",
    "BulkDispersion",
    "Dispersion",
    "DispersionObservable",
    "DispersionTolerance",
    "PhaseDerivatives",
    "angle_average",
    "angular_phase",
    "band_variance",
    "band_weights",
    "bounces",
    "check_dispersion",
    "check_same_grid",
    "coated_plate_transmission",
    "combine",
    "derivative_tower",
    "dispersion",
    "dispersion_at",
    "dispersion_observable",
    "dispersive_mirror_merit",
    "dispersive_mirror_term",
    "gd_error",
    "gd_term",
    "gdd_error",
    "gdd_ripple",
    "gdd_sigma_penalty",
    "gdd_term",
    "gdd_tolerance",
    "gti_gdd",
    "gti_group_delay",
    "lateral_shift",
    "material_dispersion",
    "omega_to_wavelength",
    "phase_derivatives",
    "phase_error",
    "phase_slope",
    "plate_phase",
    "precision_advice",
    "qw_center_delay",
    "reflectance_error",
    "reflectance_floor",
    "sellmeier_gvd",
    "systematic_shift",
    "unwrap_phase",
    "wavelength_to_omega",
]
