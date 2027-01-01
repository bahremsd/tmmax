"""Angles in a coupling prism. Radians everywhere.

``theta_ext`` is measured from the normal of the entrance facet and grows when the beam turns towards the base normal's far side, so that
``theta_int = base_angle + asin(sin(theta_ext) / n_prism)``. A half cylinder needs no conversion.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import Array

__all__ = ["facet_transmittance", "prism_external_angle", "prism_internal_angle"]


def prism_internal_angle(theta_ext, n_prism, *, base_angle=np.pi / 4) -> Array:
    """Angle of incidence on the coated base inside the prism."""
    return base_angle + jnp.arcsin(jnp.sin(theta_ext) / n_prism)


def prism_external_angle(theta_int, n_prism, *, base_angle=np.pi / 4) -> Array:
    """Angle to set on the goniometer; NaN when no outside beam reaches ``theta_int``."""
    return jnp.arcsin(n_prism * jnp.sin(jnp.asarray(theta_int) - base_angle))


def facet_transmittance(theta_ext, n_prism, *, polarization: str = "p") -> Array:
    """Transmitted fraction at one uncoated facet. The beam passes two facets."""
    c0, c1 = jnp.cos(theta_ext), jnp.sqrt(1 - (jnp.sin(theta_ext) / n_prism) ** 2)
    a, b = (c0, n_prism * c1) if polarization == "s" else (n_prism * c0, c1)
    return 1 - ((a - b) / (a + b)) ** 2
