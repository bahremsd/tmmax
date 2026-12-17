"""Regression tests for opt-in JAX double precision (issue #48)."""

import jax.numpy as jnp
import numpy as np
import pytest

try:
    from jax import enable_x64
except ImportError:  # Older supported JAX versions
    from jax.experimental import enable_x64

from tmmax.data import create_nk_list
from tmmax.tmm import tmm


def test_refractive_index_preserves_double_precision():
    """Detect silent rounding even when the final power arrays are float64."""
    with enable_x64():
        n = 1.5 + 2**-30
        data = jnp.array([[[500e-9, 700e-9], [n, n], [0.0, 0.0]]])
        indices = create_nk_list(jnp.array([0]), data, jnp.array(600e-9))
        assert indices.dtype == jnp.complex128
        assert complex(indices[0]) == n


@pytest.mark.parametrize("mixed", [False, True], ids=["coherent", "mixed"])
def test_double_precision_scan(sample_material_list, mixed):
    """Exercise both scan paths without changing the global JAX configuration."""
    with enable_x64():
        reflectance, transmittance = tmm(
            sample_material_list,
            jnp.array([2000e-9, 100e-9] * 3),
            jnp.array([600e-9, 650e-9]),
            jnp.array([0.0]),
            coherency_list=jnp.array([1, 0] * 3) if mixed else None,
            polarization="s",
        )
        for power in (reflectance, transmittance):
            assert power.dtype == jnp.float64
            assert np.isfinite(power).all()
