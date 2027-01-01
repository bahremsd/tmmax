"""Magneto-optics: tensors of magnetized layers, Kerr and Faraday rotation.

``eps = eps_d [[1, -iQ m_z, iQ m_y], [iQ m_z, 1, -iQ m_x], [-iQ m_y, iQ m_x, 1]]`` with the Voigt constant ``Q`` and the unit magnetization ``m``. With
``exp(-i w t)`` the wave ``E ~ (1, +i)`` along ``+z`` sees ``eps_d (1 + Q m_z)``. Rotations are positive when the polarization turns clockwise for an
observer who looks at the source, ellipticities when the light is right-handed (optics convention).
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from .tensors import _stack3, unit_vector

__all__ = ["KerrResult", "ellipse_angles", "faraday_angles", "kerr_angles", "magnetization_vector", "magneto_optic_eps", "transverse_kerr"]


def magnetization_vector(theta, phi) -> Array:
    """Unit vector ``(..., 3)``: polar geometry ``theta = 0``, longitudinal ``(pi/2, 0)``, transverse ``(pi/2, pi/2)``."""
    return unit_vector(theta, phi)


def magneto_optic_eps(eps_d, Q, m) -> Array:
    """Tensor of a magnetized medium (see the module) from ``eps_d``, the Voigt constant ``Q`` and the unit vector ``m (..., 3)``."""
    eps_d, m = jnp.asarray(eps_d) + 0j, jnp.asarray(m)
    x, y, z = (1j * eps_d * Q * m[..., i] for i in range(3))
    return _stack3([[eps_d, -z, y], [z, eps_d, -x], [-y, x, eps_d]])


class KerrResult(NamedTuple):
    """Rotation and ellipticity in radians."""

    rotation: Array  # radians
    ellipticity: Array


def ellipse_angles(chi) -> KerrResult:
    """Rotation and ellipticity of the polarization ellipse of the field ``(1, chi)``."""
    chi = jnp.asarray(chi)
    size = jnp.real(chi) ** 2 + jnp.imag(chi) ** 2
    return KerrResult(jnp.arctan2(2 * jnp.real(chi), 1 - size) / 2, jnp.arcsin(jnp.clip(2 * jnp.imag(chi) / (1 + size), -1, 1)) / 2)


def _angles(J, incident, exact) -> KerrResult:
    if incident == "s":
        cross, main = J[..., 1, 0], J[..., 0, 0]
    elif incident == "p":
        cross, main = -J[..., 0, 1], J[..., 1, 1]  # from p towards s is the opposite sense
    else:
        raise ValueError(f"incident must be 's' or 'p', got {incident!r}")
    zero = main == 0
    chi = jnp.where(zero, 0, cross / jnp.where(zero, 1, main))
    return ellipse_angles(chi) if exact else KerrResult(jnp.real(chi), jnp.imag(chi))


def kerr_angles(r, *, incident: str = "s", exact: bool = True) -> KerrResult:
    """Kerr rotation and ellipticity from ``JonesRT.r``. ``exact=False`` returns the small-angle form."""
    return _angles(jnp.asarray(r), incident, exact)


def faraday_angles(t, *, incident: str = "s", exact: bool = True) -> KerrResult:
    """The same for the transmitted light (``JonesRT.t``, isotropic exit medium)."""
    return _angles(jnp.asarray(t), incident, exact)


def transverse_kerr(R_plus, R_minus) -> Array:
    """``2 (R+ - R-) / (R+ + R-)`` of p light for ``m = +y`` and ``-y``."""
    return 2 * (jnp.asarray(R_plus) - R_minus) / (jnp.asarray(R_plus) + R_minus)
