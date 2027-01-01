"""Guard for the numbers stated in the example ``quarter_wave_mirror`` (seven layers)."""

import jax.numpy as jnp
import pytest

from tmmax.tmm import tmm


@pytest.mark.smoke
def test_example4_is_a_mirror():
    """The example stack reflects about 95 % and absorbs little, s and p alike."""
    material_list = ["Air", "TiO2", "SiO2", "TiO2", "SiO2", "TiO2", "SiO2", "TiO2", "SiO2"]
    thickness_list = jnp.array([58.5e-9, 94.8e-9, 58.5e-9, 94.8e-9, 58.5e-9, 94.8e-9, 58.5e-9])
    wavelength_arr = jnp.linspace(525e-9, 575e-9, 11)
    angle_of_incidences = jnp.array([0.0, 10 * jnp.pi / 180])

    for polarization in ("s", "p"):
        R, T = tmm(
            material_list=material_list,
            thickness_list=thickness_list,
            wavelength_arr=wavelength_arr,
            angle_of_incidences=angle_of_incidences,
            polarization=polarization,
        )
        assert 0.93 < float(R.min()) and float(R.max()) < 0.97
        assert float(jnp.abs(1 - R - T).max()) < 0.01
