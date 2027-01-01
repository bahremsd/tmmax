"""Angular frequency in rad/fs, delays in fs."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import Array

__all__ = ["C_M_PER_FS", "omega_to_wavelength", "wavelength_to_omega"]

C_M_PER_FS = 2.99792458e-7  # exact


def wavelength_to_omega(wavelength_m) -> Array:
    """Vacuum wavelength in metres to angular frequency in rad/fs."""
    return 2 * np.pi * C_M_PER_FS / jnp.asarray(wavelength_m)


def omega_to_wavelength(omega) -> Array:
    """Angular frequency in rad/fs to vacuum wavelength in metres."""
    return 2 * np.pi * C_M_PER_FS / jnp.asarray(omega)
