import jax.numpy as jnp
import numpy as np
import pytest

from tmmax import units


def test_round_trips_and_constants():
    x = np.array([200e-9, 1e-6, 12e-6])
    np.testing.assert_allclose(units.eV_to_m(units.m_to_eV(x)), x, rtol=1e-14)
    np.testing.assert_allclose(units.wavenumber_cm1_to_m(units.m_to_wavenumber_cm1(x)), x, rtol=1e-14)
    assert 630 * units.nm == pytest.approx(6.3e-7) and units.HC_EV_M == pytest.approx(1.239841984e-6, rel=1e-9)
    assert units.eV_to_m(1.0) == pytest.approx(1239.841984 * units.nm, rel=1e-9)


def test_constants_do_not_change_the_dtype(f32):
    assert (jnp.ones(2, jnp.float32) * units.nm).dtype == jnp.float32
