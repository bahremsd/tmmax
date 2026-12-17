"""Regression test for coherent multilayer matrix multiplication (issue #53)."""

import jax.numpy as jnp
import numpy as np
import pytest
from tmm import coh_tmm

from tmmax.data import interpolate_nk
from tmmax.tmm import tmm


@pytest.mark.parametrize("polarization", ["s", "p"])
def test_multilayer_at_normal_incidence(polarization):
    """Compare power reflectance and transmittance with Byrnes' tmm."""
    materials = ["Air", "TiO2", "SiO2", "TiO2", "SiO2"]
    thicknesses = jnp.array([100e-9, 200e-9, 100e-9])
    wavelengths = jnp.array([600e-9, 800e-9])
    reflectance, transmittance = tmm(
        materials, thicknesses, wavelengths, jnp.array([0.0]), polarization=polarization
    )

    # Use TMMax optical constants and semi-infinite incident and exit media.
    indices = [interpolate_nk(material) for material in materials]
    widths = [np.inf, *map(float, thicknesses), np.inf]
    for i, wavelength in enumerate(wavelengths):
        reference = coh_tmm(
            polarization,
            [complex(index(wavelength)) for index in indices],
            widths,
            0.0,
            float(wavelength),
        )
        # Allow for single-precision rounding in the JAX calculation.
        np.testing.assert_allclose(
            [reflectance[0, i], transmittance[0, i]],
            [reference["R"], reference["T"]],
            rtol=0,
            atol=2e-6,
            equal_nan=False,
            err_msg=f"R, T at {float(wavelength) * 1e9:.0f} nm",
        )
