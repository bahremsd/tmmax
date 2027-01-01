"""Gradients of the public kernels against central finite differences.

The fixed problem is three finite layers, four wavelengths and three angles on a
constant-index synthetic ``data`` table (no interpolation kinks). A separate
absorbing database stack covers the incoherent layer. All Fourier/incoherent
conventions follow the legacy API: ``polarization=[False]`` is s and
``polarization=[True]`` is p (``tmmax/tmm.py`` maps ``'s'`` to ``False`` and
``'p'`` to ``True``).
"""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest
from gradients.fd import assert_grad_close, central_fd

from tmmax.tmm import tmm, vectorized_coh_tmm

pytestmark = pytest.mark.jax_transforms


def rtol():
    """D1 gradient tolerance: 1e-3 in float32, 1e-6 in x64."""
    return 1e-6 if jax.config.jax_enable_x64 else 1e-3


def dtype():
    """The working dtype follows the process-wide x64 flag."""
    return jnp.float64 if jax.config.jax_enable_x64 else jnp.float32


DATA_WAVELENGTHS = jnp.array([400e-9, 500e-9, 700e-9, 800e-9])
MATERIAL_DISTRIBUTION = jnp.array([0, 1, 2, 1, 0])
THICKNESS_NM = jnp.array([120.0, 340.0, 180.0])
WAVELENGTHS = jnp.array([450e-9, 550e-9, 650e-9, 750e-9])
ANGLES = jnp.array([0.2, 0.4, 0.6])
POLARIZATIONS = {"s": jnp.array([False]), "p": jnp.array([True])}


def constant_data(dt):
    """Constant-index ``data`` with n,k stated in the report.

    Air (n=1.0, k=0), A (n=2.1, k=0), B (n=1.45, k=0.002). B is a finite-thickness
    layer, so the loss is absorbing.
    """
    data = jnp.zeros((3, 3, 4), dtype=dt)
    data = data.at[0, 0, :].set(jnp.asarray(DATA_WAVELENGTHS, dtype=dt))
    data = data.at[0, 1, :].set(1.0)
    data = data.at[0, 2, :].set(0.0)
    data = data.at[1, 0, :].set(jnp.asarray(DATA_WAVELENGTHS, dtype=dt))
    data = data.at[1, 1, :].set(2.1)
    data = data.at[1, 2, :].set(0.0)
    data = data.at[2, 0, :].set(jnp.asarray(DATA_WAVELENGTHS, dtype=dt))
    data = data.at[2, 1, :].set(1.45)
    data = data.at[2, 2, :].set(0.002)
    return data


def loss_thickness_coherent(data, d_nm, wavelengths, angles, polarization):
    reflectance, transmittance = vectorized_coh_tmm(data, MATERIAL_DISTRIBUTION, d_nm * 1e-9, wavelengths, angles, polarization)
    return reflectance.sum() + 0.5 * transmittance.sum()


def loss_data(data, nk, d_nm, wavelengths, angles, polarization):
    replaced = data.at[:, 1:, :].set(nk)
    reflectance, transmittance = vectorized_coh_tmm(replaced, MATERIAL_DISTRIBUTION, d_nm * 1e-9, wavelengths, angles, polarization)
    return reflectance.sum() + 0.5 * transmittance.sum()


def loss_theta(data, d_nm, wavelengths, angles, polarization):
    reflectance, transmittance = vectorized_coh_tmm(data, MATERIAL_DISTRIBUTION, d_nm * 1e-9, wavelengths, angles, polarization)
    return reflectance.sum() + 0.5 * transmittance.sum()


def loss_wavelength(data, d_nm, wavelengths, angles, polarization):
    reflectance, transmittance = vectorized_coh_tmm(data, MATERIAL_DISTRIBUTION, d_nm * 1e-9, wavelengths, angles, polarization)
    return reflectance.sum() + 0.5 * transmittance.sum()


# Absorbing database stack for the incoherent layer. ITO has k > 0 and ZnS has
# k > 0 at 450/550/650/750 nm; the middle (ZnS) layer is incoherent.
INCOHERENT_MATERIALS = ["Air", "ITO", "ZnS", "ITO", "Air"]
INCOHERENT_COHERENCY = jnp.array([0, 1, 0])
INCOHERENT_THICKNESS_NM = jnp.array([100.0, 250.0, 150.0])


def loss_thickness_incoherent(d_nm, wavelengths, angles):
    reflectance, transmittance = tmm(
        INCOHERENT_MATERIALS,
        d_nm * 1e-9,
        wavelengths,
        angles,
        coherency_list=INCOHERENT_COHERENCY,
    )
    return reflectance.sum() + 0.5 * transmittance.sum()


def _step(variable):
    """Central-difference step per variable (nm for thickness), by dtype."""
    x64 = jax.config.jax_enable_x64
    steps = {
        "thickness": 1e-3 if x64 else 0.5,
        "data": 1e-6 if x64 else 1e-3,
        "theta": 1e-6 if x64 else 3e-3,
        "wavelength": 1e-13 if x64 else 3e-10,
    }
    return steps[variable]


def _stack(dt):
    return SimpleNamespace(
        data=constant_data(dt),
        thickness_nm=jnp.asarray(THICKNESS_NM, dtype=dt),
        wavelengths=jnp.asarray(WAVELENGTHS, dtype=dt),
        angles=jnp.asarray(ANGLES, dtype=dt),
    )


@pytest.mark.parametrize("polarization", ["s", "p"])
def test_thickness_coherent_matches_fd(polarization):
    """Coherent thickness gradient of ``vectorized_coh_tmm`` vs central FD."""
    dt = dtype()
    stack = _stack(dt)
    pol = POLARIZATIONS[polarization]
    loss = lambda d_nm: loss_thickness_coherent(stack.data, d_nm, stack.wavelengths, stack.angles, pol)
    gradient = jax.grad(loss)(stack.thickness_nm)
    finite_difference = central_fd(loss, stack.thickness_nm, _step("thickness"))
    assert_grad_close(gradient, finite_difference, rtol())


def test_thickness_incoherent_matches_fd():
    """Incoherent thickness gradient of ``tmm`` vs central FD (absorbing layer)."""
    dt = dtype()
    thickness_nm = jnp.asarray(INCOHERENT_THICKNESS_NM, dtype=dt)
    wavelengths = jnp.asarray(WAVELENGTHS, dtype=dt)
    angles = jnp.asarray(ANGLES, dtype=dt)
    loss = lambda d_nm: loss_thickness_incoherent(d_nm, wavelengths, angles)
    gradient = jax.grad(loss)(thickness_nm)
    finite_difference = central_fd(loss, thickness_nm, _step("thickness"))
    assert_grad_close(gradient, finite_difference, rtol())


def test_data_nk_matches_fd():
    """The ``data`` n/k route (#50) vs central FD."""
    dt = dtype()
    stack = _stack(dt)
    nk = stack.data[:, 1:, :]
    loss = lambda table: loss_data(
        stack.data,
        table,
        stack.thickness_nm,
        stack.wavelengths,
        stack.angles,
        POLARIZATIONS["s"],
    )
    gradient = jax.grad(loss)(nk)
    finite_difference = central_fd(loss, nk, _step("data"))
    assert_grad_close(gradient, finite_difference, rtol())


def test_theta_matches_fd():
    """All three incidence-angle derivatives vs central FD."""
    dt = dtype()
    stack = _stack(dt)
    loss = lambda angles: loss_theta(stack.data, stack.thickness_nm, stack.wavelengths, angles, POLARIZATIONS["s"])
    gradient = jax.grad(loss)(stack.angles)
    finite_difference = central_fd(loss, stack.angles, _step("theta"))
    assert_grad_close(gradient, finite_difference, rtol())


def test_wavelength_matches_fd():
    """Wavelength derivatives on constant-index data vs central FD."""
    dt = dtype()
    stack = _stack(dt)
    loss = lambda wavelengths: loss_wavelength(stack.data, stack.thickness_nm, wavelengths, stack.angles, POLARIZATIONS["s"])
    gradient = jax.grad(loss)(stack.wavelengths)
    finite_difference = central_fd(loss, stack.wavelengths, _step("wavelength"))
    assert_grad_close(gradient, finite_difference, rtol())


def _assert_finite(gradient, label):
    assert bool(jnp.isfinite(gradient).all()), (
        f"{label} gradient is not finite: {gradient!r}. A NaN here is a legacy "
        "where-NaN trap (known ids: angle_grad_branch_cut, scalar_pol_nan); record "
        "it as a strict xfail, never delete the case."
    )


@pytest.mark.parametrize("polarization", ["s", "p"])
@pytest.mark.parametrize("theta", [0.0, 0.3, 1.0])
def test_gradient_is_finite(polarization, theta):
    """Every gradient component is finite for s and p at theta in {0, 0.3, 1.0}.

    One assertion per polarisation and per variable; no sum across polarisations
    (a NaN in one would hide in a sum).
    """
    dt = dtype()
    stack = _stack(dt)
    pol = POLARIZATIONS[polarization]
    angles = jnp.asarray([theta], dtype=dt)

    thickness_gradient = jax.grad(lambda d_nm: loss_thickness_coherent(stack.data, d_nm, stack.wavelengths, angles, pol))(stack.thickness_nm)
    _assert_finite(thickness_gradient, f"{polarization}/{theta}/thickness")

    nk = stack.data[:, 1:, :]
    data_gradient = jax.grad(lambda table: loss_data(stack.data, table, stack.thickness_nm, stack.wavelengths, angles, pol))(nk)
    _assert_finite(data_gradient, f"{polarization}/{theta}/data")

    theta_gradient = jax.grad(lambda a: loss_theta(stack.data, stack.thickness_nm, stack.wavelengths, a, pol))(angles)
    _assert_finite(theta_gradient, f"{polarization}/{theta}/theta")

    wavelength_gradient = jax.grad(lambda w: loss_wavelength(stack.data, stack.thickness_nm, w, angles, pol))(stack.wavelengths)
    _assert_finite(wavelength_gradient, f"{polarization}/{theta}/wavelength")
