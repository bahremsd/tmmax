"""P8: an absorbing incoherent layer transmits less as it gets thicker.

A fixed ladder of four Ge thicknesses in an ``Air | SiO2 | Ge | SiO2 | Air`` stack
whose Ge layer is the only incoherent one.  With no absorption the transmittance
would be periodic in thickness; with absorption the incoherent single-pass factor
``exp(-2 Im(phi))`` makes ``T`` fall strictly.

The wavelength grid lies inside the Ge table range read from
``tmmax/nk_data/numpy/Ge.npy`` (0.4 um to 15.0 um = 4.0e-7 m to 1.5e-5 m).  The
ladder reaches ``T ~ 0.058`` at the last step, far above the FIX-04 clamp floor
``exp(-35) ~ 6e-16`` (and the ``1e-20`` guard), so this tests the physical decay,
not the overflow clamp.

Bug history: this guard was a strict xfail for FIX-03 (the incoherent pass factor
used the wrong, off-by-one layer at ``tmm.py:287``).  FIX-03 removed the mark, so
it is a normal passing test.  Its teeth are shown by mutation M4 in REPORT.md,
which re-introduces the off-by-one in a scratch worktree.
"""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from tmmax.tmm import tmm

pytestmark = [pytest.mark.property, pytest.mark.slow]

GE_TABLE_RANGE_M = (4.0e-7, 1.5e-5)
WAVELENGTHS_M = jnp.asarray([0.8e-6, 1.0e-6, 1.2e-6])
ANGLES_RAD = jnp.asarray([0.0, 0.2, 0.4])
THICKNESS_LADDER_M = (5e-9, 20e-9, 50e-9, 100e-9)
OUTER_SIO2_M = 100e-9
T_FLOOR = 1e-20


def _transmittance(ge_thickness):
    _, T = tmm(
        ["Air", "SiO2", "Ge", "SiO2", "Air"],
        jnp.asarray([OUTER_SIO2_M, ge_thickness, OUTER_SIO2_M]),
        WAVELENGTHS_M,
        ANGLES_RAD,
        coherency_list=jnp.asarray([0, 1, 0]),
    )
    return T


def test_p8_absorber_thicker_lowers_transmittance():
    # Guard the wavelength grid against the database range (metres).
    lo, hi = GE_TABLE_RANGE_M
    wl = [float(w) for w in WAVELENGTHS_M]
    assert all(lo <= w <= hi for w in wl), wl

    values = [_transmittance(d) for d in THICKNESS_LADDER_M]
    for T in values:
        assert float(jnp.min(T)) >= T_FLOOR
        assert bool(jnp.all(jnp.isfinite(T)))

    for thinner, thicker in zip(values, values[1:]):
        assert bool(jnp.all(thicker < thinner)), f"T did not fall: min {float(jnp.min(thicker))} >= {float(jnp.min(thinner))}"
