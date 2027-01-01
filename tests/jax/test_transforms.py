"""jit, vmap, x64 and no-recompile behaviour of the public kernels.

``tests/jax`` deliberately has no ``__init__.py``: an ``__init__.py`` would make
``tests/jax`` look like the real ``jax`` package. The database is read once in the
module fixture ``db_stack``.
"""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tmmax.data import create_data, material_distribution_to_set
from tmmax.tmm import tmm, vectorized_coh_tmm

pytestmark = pytest.mark.jax_transforms


def dtype():
    """The working dtype follows the process-wide x64 flag."""
    return jnp.float64 if jax.config.jax_enable_x64 else jnp.float32


MATERIAL_LIST = ["Air", "TiO2", "SiO2", "TiO2", "Air"]
THICKNESS_NM = jnp.array([120.0, 340.0, 180.0])
WAVELENGTHS = jnp.array([500e-9, 550e-9, 600e-9, 650e-9])
ANGLES = jnp.array([0.2, 0.4, 0.6])
POLARIZATION_S = jnp.array([False])
POLARIZATION_P = jnp.array([True])


@pytest.fixture(scope="module")
def db_stack():
    """A small database stack; ``create_data`` runs exactly once (module scope)."""
    dt = dtype()
    material_set, distribution = material_distribution_to_set(MATERIAL_LIST)
    data = jnp.asarray(create_data(material_set), dtype=dt)
    return SimpleNamespace(
        data=data,
        distribution=distribution,
        thickness_nm=jnp.asarray(THICKNESS_NM, dtype=dt),
        wavelengths=jnp.asarray(WAVELENGTHS, dtype=dt),
        angles=jnp.asarray(ANGLES, dtype=dt),
        polarization=POLARIZATION_S,
    )


def _eager_kernel(data, distribution, thickness_nm, wavelengths, angles, polarization):
    return vectorized_coh_tmm(data, distribution, thickness_nm * 1e-9, wavelengths, angles, polarization)


def _probe_kernel(data, distribution, thickness_m, wavelengths, angles, polarization):
    """A separate function object, so its jit cache is independent.

    JAX keys the compilation cache by function identity. Wrapping the already
    jit-compiled ``vectorized_coh_tmm`` (or its ``__wrapped__`` function object)
    would share that cache with every other test in the process. This wrapper is a
    distinct function object, so its cache starts at zero deterministically.
    """
    return vectorized_coh_tmm.__wrapped__(data, distribution, thickness_m, wavelengths, angles, polarization)


def test_jit_matches_eager(db_stack):
    """An outer ``jax.jit`` with traced arguments equals a non-compiled call.

    ``vectorized_coh_tmm`` is already jit-wrapped, so comparing it with the plain
    call would prove nothing. This compiles an outer wrapper whose ``data``,
    ``distribution``, thickness, wavelength and angle arguments are traced, and
    compares it to the same kernel evaluated under ``jax.disable_jit``.
    """
    stack = db_stack
    jitted = jax.jit(
        lambda data, distribution, d, wavelengths, angles, polarization: vectorized_coh_tmm(
            data, distribution, d * 1e-9, wavelengths, angles, polarization
        )
    )
    r_jit, t_jit = jitted(
        stack.data,
        stack.distribution,
        stack.thickness_nm,
        stack.wavelengths,
        stack.angles,
        stack.polarization,
    )
    with jax.disable_jit():
        r_eager, t_eager = _eager_kernel(
            stack.data,
            stack.distribution,
            stack.thickness_nm,
            stack.wavelengths,
            stack.angles,
            stack.polarization,
        )
    atol = 1e-10 if jax.config.jax_enable_x64 else 1e-5
    np.testing.assert_allclose(np.asarray(r_jit), np.asarray(r_eager), rtol=0.0, atol=atol)
    np.testing.assert_allclose(np.asarray(t_jit), np.asarray(t_eager), rtol=0.0, atol=atol)


@pytest.mark.xfail(
    strict=True,
    raises=jax.errors.JAXTypeError,
    reason=("documented limit: the value check on thickness_list inside tmm() needs concrete arrays, so jax.jit(tmm) cannot trace it"),
)
def test_tmm_is_not_jittable():
    """``jax.jit(tmm)`` is the documented legacy limit.

    Only ``thickness_list`` is traced; ``material_list`` (a Python list of strings),
    the wavelengths, the angles and ``coherency_list`` are closed-over constants, so
    the failure cannot be the "str passed to jit" error. The value check on
    ``thickness_list`` inside ``tmm()`` needs concrete values and raises
    ``jax.errors.TracerBoolConversionError`` (a ``JAXTypeError`` subclass).
    """
    jitted = jax.jit(lambda thickness: tmm(MATERIAL_LIST, thickness, WAVELENGTHS, ANGLES))
    jitted(THICKNESS_NM * 1e-9)


def test_spectrum_jit_vmap_grad():
    """The same contract for ``tmmax.spectrum``: no new compilation for new numbers, ``vmap`` equals a loop, gradients equal differences."""
    import tmmax

    stack = tmmax.make_stack([1.0, 2.3, 1.46, 2.0 + 0.1j, 1.52], [60e-9, 95e-9, 40e-9])
    wl, angles = jnp.linspace(500e-9, 700e-9, 5), jnp.asarray([0.0, 0.7])
    traces = []

    @jax.jit
    def solve(s, wl):
        traces.append(1)
        out = tmmax.spectrum(s, wl, angles, polarization="p")
        return out.R + 2 * out.T

    first = solve(stack, wl)
    for factor in (0.9, 1.1):
        solve(stack.with_thickness(stack.thickness * factor), wl * factor)
    assert len(traces) == 1 and first.shape == (2, 5) and first.dtype == stack.thickness.dtype

    batch = jnp.stack([stack.thickness * f for f in (0.8, 1.0, 1.2)])
    mapped = jax.vmap(lambda d: solve(stack.with_thickness(d), wl))(batch)
    loop = jnp.stack([solve(stack.with_thickness(d), wl) for d in batch])
    np.testing.assert_allclose(mapped, loop, atol=1e-6)

    f = lambda d_nm: solve(stack.with_thickness(d_nm * 1e-9), wl).sum()
    d = stack.thickness * 1e9
    step = 1e-2 if d.dtype == jnp.float64 else 2.0
    for k in range(3):
        v = jnp.zeros(3, d.dtype).at[k].set(step)
        difference = (f(d + v) - f(d - v)) / (2 * step)
        assert float(jax.grad(f)(d)[k]) == pytest.approx(float(difference), rel=2e-2 if d.dtype == jnp.float32 else 1e-5, abs=1e-5)


def test_vmap_matches_loop(db_stack):
    """``vmap`` over a batch of thickness vectors equals a Python loop."""
    stack = db_stack
    dt = dtype()
    batch = jnp.stack(
        [
            stack.thickness_nm,
            stack.thickness_nm + jnp.asarray([1.0, 2.0, 3.0], dtype=dt),
            stack.thickness_nm - jnp.asarray([2.0, 1.0, 3.0], dtype=dt),
        ]
    )
    batched = jax.vmap(vectorized_coh_tmm, in_axes=(None, None, 0, None, None, None))(
        stack.data,
        stack.distribution,
        batch * 1e-9,
        stack.wavelengths,
        stack.angles,
        stack.polarization,
    )
    loop = [
        vectorized_coh_tmm(
            stack.data,
            stack.distribution,
            thickness * 1e-9,
            stack.wavelengths,
            stack.angles,
            stack.polarization,
        )
        for thickness in batch
    ]
    expected_shape = (batch.shape[0], stack.angles.size, stack.wavelengths.size)
    assert batched[0].shape == expected_shape
    assert batched[1].shape == expected_shape
    for batch_index in range(batch.shape[0]):
        for output_index in range(2):
            np.testing.assert_allclose(
                np.asarray(batched[output_index][batch_index]),
                np.asarray(loop[batch_index][output_index]),
                rtol=1e-5,
                atol=1e-6,
            )


def test_no_recompile_on_value_changes_and_one_more_layer(db_stack):
    """Same-shape value changes reuse compiled code; one more layer recompiles once.

    The unchanged part watches the process-wide ``vectorized_coh_tmm._cache_size()``:
    new thickness, ``data``, wavelength and angle *values* (same shapes and dtypes)
    and a flipped polarization must not change it. The positive control cannot use
    that process-wide counter, because another test in the same process may already
    have compiled the extra-layer shape. It therefore jits a
    separate wrapper function (``_probe_kernel``) around the same kernel; JAX keys the
    cache by function identity, so that wrapper's cache starts at zero and is not
    shared, and requires it to grow by exactly one when the stack gains a
    layer. If ``_cache_size`` is missing (it is a private JAX API), the test skips;
    ``jax.log_compiles`` would be the fallback, but the counter is present here.
    """
    if not hasattr(vectorized_coh_tmm, "_cache_size"):
        pytest.skip("vectorized_coh_tmm._cache_size is missing in this JAX version")
    stack = db_stack
    dt = dtype()
    thickness = stack.thickness_nm
    data = stack.data
    wavelengths = stack.wavelengths
    angles = stack.angles
    polarization = stack.polarization

    vectorized_coh_tmm(data, stack.distribution, thickness * 1e-9, wavelengths, angles, polarization)
    n0 = vectorized_coh_tmm._cache_size()
    assert vectorized_coh_tmm._cache_size() == n0

    vectorized_coh_tmm(
        data,
        stack.distribution,
        (thickness + jnp.asarray([1.0, 2.0, 3.0], dtype=dt)) * 1e-9,
        wavelengths,
        angles,
        polarization,
    )
    assert vectorized_coh_tmm._cache_size() == n0, "new thickness values recompiled"
    vectorized_coh_tmm(
        data.at[:, 1, :].add(0.01),
        stack.distribution,
        thickness * 1e-9,
        wavelengths,
        angles,
        polarization,
    )
    assert vectorized_coh_tmm._cache_size() == n0, "new data values recompiled"
    vectorized_coh_tmm(
        data,
        stack.distribution,
        thickness * 1e-9,
        wavelengths * 1.001,
        angles,
        polarization,
    )
    assert vectorized_coh_tmm._cache_size() == n0, "new wavelength values recompiled"
    vectorized_coh_tmm(
        data,
        stack.distribution,
        thickness * 1e-9,
        wavelengths,
        angles + jnp.asarray([0.01, 0.01, 0.01], dtype=dt),
        polarization,
    )
    assert vectorized_coh_tmm._cache_size() == n0, "new angle values recompiled"
    vectorized_coh_tmm(
        data,
        stack.distribution,
        thickness * 1e-9,
        wavelengths,
        angles,
        POLARIZATION_P,
    )
    assert vectorized_coh_tmm._cache_size() == n0, "flipped polarization recompiled"

    if not hasattr(vectorized_coh_tmm, "__wrapped__"):
        pytest.skip("vectorized_coh_tmm.__wrapped__ is missing; cannot build a private counter")
    probe = jax.jit(_probe_kernel)
    probe(data, stack.distribution, thickness * 1e-9, wavelengths, angles, polarization)
    assert probe._cache_size() == 1
    probe(data, stack.distribution, (thickness + 1.0) * 1e-9, wavelengths, angles, polarization)
    assert probe._cache_size() == 1, "the fresh counter should still hold one entry"
    extra_distribution = jnp.array([0, 1, 2, 1, 2, 0])
    extra_thickness = jnp.concatenate([thickness, jnp.asarray([90.0], dtype=dt)])
    probe(data, extra_distribution, extra_thickness * 1e-9, wavelengths, angles, polarization)
    assert probe._cache_size() == 2, "one more layer must grow the counter by exactly one"


def test_output_dtype_float32(db_stack):
    """In a float32 process the output dtype equals the float32 input dtype."""
    if jax.config.jax_enable_x64:
        pytest.skip("measured: under JAX_ENABLE_X64 the kernel promotes float32 inputs to float64, so float32 inputs do not give float32 outputs")
    stack = db_stack
    assert stack.data.dtype == jnp.float32
    reflectance, transmittance = vectorized_coh_tmm(
        stack.data,
        stack.distribution,
        stack.thickness_nm * 1e-9,
        stack.wavelengths,
        stack.angles,
        stack.polarization,
    )
    assert reflectance.dtype == jnp.float32
    assert transmittance.dtype == jnp.float32


@pytest.mark.x64
def test_output_dtype_x64(db_stack):
    """With x64 enabled a float64 input gives float64 outputs."""
    if not jax.config.jax_enable_x64:
        pytest.skip("needs JAX_ENABLE_X64=1")
    stack = db_stack
    assert stack.data.dtype == jnp.float64
    reflectance, transmittance = vectorized_coh_tmm(
        stack.data,
        stack.distribution,
        stack.thickness_nm * 1e-9,
        stack.wavelengths,
        stack.angles,
        stack.polarization,
    )
    assert reflectance.dtype == jnp.float64
    assert transmittance.dtype == jnp.float64
