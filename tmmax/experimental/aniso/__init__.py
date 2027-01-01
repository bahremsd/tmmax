"""Anisotropic, magneto-optic, liquid-crystal and chiral layers with 4x4 matrices."""

from .berreman import delta_matrix, delta_matrix_bianisotropic, propagator
from .chiral import MagnetoElectric, check_bianisotropic, circular_indices, pasteur_tensors
from .diagonal import check_principal_stack, rt_diagonal
from .halfspace import AnisotropicHalfSpace, HalfSpaceModes, IsotropicHalfSpace, halfspace_modes, uniaxial_halfspace
from .incoherent import MuellerRT, aniso_rt_incoherent, thickness_window
from .lc import cholesteric_band, cholesteric_slices, director_slices, director_to_eps, director_vector, plan_cholesteric, twisted_nematic_slices
from .magneto import KerrResult, faraday_angles, kerr_angles, magnetization_vector, magneto_optic_eps, transverse_kerr
from .materials import Biaxial, Uniaxial, from_rii_uniaxial, is_diagonal, nk_principal, nk_tensor, resolve_principal, resolve_tensors, validate_aniso
from .outputs import (
    GEResult,
    circular_asymmetry,
    circular_basis_matrix,
    circular_rt,
    generalized_ellipsometry,
    isotropic_jones,
    mueller_from_jones,
    mueller_rt,
    offdiagonal_block_norm,
    swap_basis,
    to_circular_basis,
)
from .smatrix import check_smatrix_stack, star_product
from .solver import JonesRT, aniso_rt, aniso_rt_point, check_berreman_stack
from .tensors import biaxial_eps, diagonal_eps, isotropic_eps, rotate_eps, rotation_matrix, uniaxial_eps

__all__ = [
    "AnisotropicHalfSpace",
    "Biaxial",
    "GEResult",
    "HalfSpaceModes",
    "IsotropicHalfSpace",
    "JonesRT",
    "KerrResult",
    "MagnetoElectric",
    "MuellerRT",
    "Uniaxial",
    "aniso_rt",
    "aniso_rt_incoherent",
    "aniso_rt_point",
    "biaxial_eps",
    "check_berreman_stack",
    "check_bianisotropic",
    "check_principal_stack",
    "check_smatrix_stack",
    "cholesteric_band",
    "cholesteric_slices",
    "circular_asymmetry",
    "circular_basis_matrix",
    "circular_indices",
    "circular_rt",
    "delta_matrix",
    "delta_matrix_bianisotropic",
    "diagonal_eps",
    "director_slices",
    "director_to_eps",
    "director_vector",
    "faraday_angles",
    "from_rii_uniaxial",
    "generalized_ellipsometry",
    "halfspace_modes",
    "is_diagonal",
    "isotropic_eps",
    "isotropic_jones",
    "kerr_angles",
    "magnetization_vector",
    "magneto_optic_eps",
    "mueller_from_jones",
    "mueller_rt",
    "nk_principal",
    "nk_tensor",
    "offdiagonal_block_norm",
    "pasteur_tensors",
    "plan_cholesteric",
    "propagator",
    "resolve_principal",
    "resolve_tensors",
    "rotate_eps",
    "rotation_matrix",
    "rt_diagonal",
    "star_product",
    "swap_basis",
    "thickness_window",
    "to_circular_basis",
    "transverse_kerr",
    "twisted_nematic_slices",
    "uniaxial_eps",
    "uniaxial_halfspace",
    "validate_aniso",
]
