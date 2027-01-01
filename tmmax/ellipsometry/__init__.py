"""Layer 4: ellipsometry. ``rho = r_p / r_s = tan(Psi) exp(-i Delta)``, angles in radians."""

from .api import EllipsometryResult, evaluate, from_names
from .conventions import circular_diff, delta_from_byrnes, delta_to_byrnes, to_degrees, wrap_delta
from .effects import (
    measured_ncs,
    stack_intensities,
    with_angle_spread,
    with_bandwidth,
    with_thickness_nonuniformity,
)
from .incoherent import IncoherentResult, evaluate_incoherent, incoherent_intensities
from .instrument import fold_delta_0_pi, ncs_from_rae, rae_fourier, reported_psi_delta
from .metrics import chi2_psi_delta, ncs_sigma, woollam_mse
from .mueller import (
    depolarization_index,
    jones_to_mueller,
    mueller,
    mueller_from_intensities,
    mueller_from_ncs,
    normalize_mueller,
)
from .pseudo import pseudo_dielectric, pseudo_nk, substrate_rho
from .quantities import (
    NCS,
    PolarizedIntensities,
    PsiDelta,
    degree_of_polarization,
    intensities,
    ncs,
    ncs_from_intensities,
    psi_delta,
    psi_delta_from_ncs,
    psi_delta_from_rho,
    rho,
    rho_from_psi_delta,
)

__all__ = [
    "NCS",
    "EllipsometryResult",
    "IncoherentResult",
    "PolarizedIntensities",
    "PsiDelta",
    "chi2_psi_delta",
    "circular_diff",
    "degree_of_polarization",
    "delta_from_byrnes",
    "delta_to_byrnes",
    "depolarization_index",
    "evaluate",
    "evaluate_incoherent",
    "fold_delta_0_pi",
    "from_names",
    "incoherent_intensities",
    "intensities",
    "jones_to_mueller",
    "measured_ncs",
    "mueller",
    "mueller_from_intensities",
    "mueller_from_ncs",
    "ncs",
    "ncs_from_intensities",
    "ncs_from_rae",
    "ncs_sigma",
    "normalize_mueller",
    "pseudo_dielectric",
    "pseudo_nk",
    "psi_delta",
    "psi_delta_from_ncs",
    "psi_delta_from_rho",
    "rae_fourier",
    "reported_psi_delta",
    "rho",
    "rho_from_psi_delta",
    "stack_intensities",
    "substrate_rho",
    "to_degrees",
    "with_angle_spread",
    "with_bandwidth",
    "with_thickness_nonuniformity",
    "woollam_mse",
    "wrap_delta",
]
