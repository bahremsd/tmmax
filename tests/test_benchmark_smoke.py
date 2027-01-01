"""A ~10 s timing smoke test for the coherent vectorized TMM path.

The 30-minute benchmarks live in ``benchmarks/`` and are not collected by
``testpaths = ["tests"]``.  This file builds its own 8-layer stack so it does not
import ``benchmarks/benchmark_utils`` or the Byrnes ``tmm`` reference.

Under x86 and x64 the legacy scan body carries a complex64/complex128 mismatch
(bug #48, fixed by FIX-01); the ``known_bug`` decorator makes the test a strict
xfail only under x64 and a no-op in float32.  Once FIX-01 lands it becomes a
normal pass.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np
from known_bugs import known_bug, x64_crash_condition

from tmmax.data import create_data, material_distribution_to_set
from tmmax.tmm import vectorized_coh_tmm

MATERIAL_LIST = ["Air", "Y2O3", "TiO2", "Y2O3", "TiO2", "Y2O3", "TiO2", "SiO2"]
THICKNESS_LIST = jnp.array([630e-9, 200e-9, 630e-9, 200e-9, 630e-9, 200e-9])
WAVELENGTHS = jnp.linspace(500e-9, 700e-9, 100)
ANGLES = jnp.linspace(0.0, 70 * jnp.pi / 180, 10)
POLARIZATION = jnp.array([False])


def _stack_args():
    material_set, distribution = material_distribution_to_set(MATERIAL_LIST)
    return create_data(material_set), distribution


@known_bug("x64_crash", condition=x64_crash_condition())
def test_vectorized_coh_tmm_smoke():
    data, distribution = _stack_args()

    # Warm-up call so compilation is not timed. JAX dispatch is asynchronous,
    # so block until the warm-up result is actually ready before starting the clock.
    warm_R, warm_T = vectorized_coh_tmm(data, distribution, THICKNESS_LIST, WAVELENGTHS, ANGLES, POLARIZATION)
    jax.block_until_ready((warm_R, warm_T))

    start = time.perf_counter()
    R, T = vectorized_coh_tmm(data, distribution, THICKNESS_LIST, WAVELENGTHS, ANGLES, POLARIZATION)
    jax.block_until_ready((R, T))
    dt = time.perf_counter() - start

    assert R.shape == (10, 100)
    assert T.shape == (10, 100)
    assert np.all(np.isfinite(np.asarray(R)))
    assert np.all(np.isfinite(np.asarray(T)))
    assert 0 < dt < 60, f"smoke call took {dt:.2f} s"
