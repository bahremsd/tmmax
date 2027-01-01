"""The sky as a thermal radiator (pure)."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

__all__ = ["AtmosphereTable", "atmospheric_emissivity", "box_atmosphere", "transmittance_at"]


class AtmosphereTable(NamedTuple):
    """Transmittance of the atmosphere towards the zenith."""

    wavelength: Array  # (M,) metres, ascending
    transmittance: Array  # (M,) 0 to 1


def transmittance_at(table: AtmosphereTable, wavelength) -> Array:
    """Linear interpolation; the end values continue outside the table."""
    return jnp.interp(jnp.asarray(wavelength), jnp.asarray(table.wavelength), jnp.asarray(table.transmittance))


def atmospheric_emissivity(t_zenith, cos_theta) -> Array:
    """``1 - t^(1/cos)`` for a layered sky, ``(n_angles, n_wl)``."""
    t, c = jnp.asarray(t_zenith), jnp.asarray(cos_theta)[:, None]
    lit = t > 0
    return 1 - jnp.where(lit, jnp.where(lit, t, 1) ** (1 / c), 0)


def box_atmosphere(wavelength, band=(8e-6, 13e-6), *, t_in=1.0, t_out=0.0) -> Array:
    """A sky that is transparent only inside ``band``: a model for tests and teaching."""
    wl = jnp.asarray(wavelength)
    return jnp.where((wl >= band[0]) & (wl <= band[1]), t_in, t_out).astype(jnp.result_type(float))
