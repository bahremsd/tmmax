"""Smooth interpolation and the kink check (MAT-11)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.interpolate import CubicSpline, PchipInterpolator

from tmmax import units
from tmmax.io import load_builtin
from tmmax.materials import check_smooth_for_derivatives, find_dispersion_kinks, make_tabulated, nk, smooth_material
from tmmax.materials.interp import cubic_coeffs, cubic_eval, pchip, pchip_slopes
from tmmax.materials.presets import fused_silica_malitson1965

RNG = np.random.default_rng(0)
XP = np.linspace(0.3, 2.0, 15) + RNG.uniform(-0.03, 0.03, 15)
FP = np.cumsum(RNG.uniform(0, 1, 15))
X = np.linspace(XP[0], XP[-1], 400)


def test_against_scipy(x64):
    np.testing.assert_allclose(pchip(X, jnp.asarray(XP), jnp.asarray(FP)), PchipInterpolator(XP, FP)(X), rtol=1e-12)
    noisy = jnp.asarray(FP + RNG.normal(size=15))
    np.testing.assert_allclose(pchip(X, jnp.asarray(XP), noisy), PchipInterpolator(XP, noisy)(X), rtol=1e-10, atol=1e-12)
    spline = cubic_eval(jnp.asarray(XP), jnp.asarray(FP), cubic_coeffs(jnp.asarray(XP), jnp.asarray(FP)), X)
    np.testing.assert_allclose(spline, CubicSpline(XP, FP, bc_type="natural")(X), rtol=1e-11)


def test_shape_and_smoothness(x64):
    values = pchip(X, jnp.asarray(XP), jnp.asarray(FP))
    assert (np.diff(values) >= -1e-12).all()
    xp, fp = jnp.asarray(XP), jnp.asarray(FP)
    d1 = jax.vmap(jax.grad(lambda x: pchip(x, xp, fp)))
    d2 = jax.vmap(jax.grad(jax.grad(lambda x: cubic_eval(xp, fp, cubic_coeffs(xp, fp), x))))
    knots = xp[1:-1]
    np.testing.assert_allclose(d1(knots - 1e-10), d1(knots + 1e-10), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(d2(knots - 1e-10), d2(knots + 1e-10), rtol=1e-5, atol=1e-5)
    assert pchip_slopes(jnp.array([0.0, 1.0]), jnp.array([0.0, 2.0])).tolist() == [2, 2]


@pytest.mark.parametrize("interp", ["linear", "pchip", "cubic"])
@pytest.mark.parametrize("space", ["wavelength", "energy"])
@pytest.mark.parametrize("log_k", [False, True])
def test_tables_hit_their_knots_and_clamp(precision, interp, space, log_k):
    wl = np.array([400, 450, 520, 600, 700]) * 1e-9
    n, k = np.array([2.2, 2.15, 2.1, 2.08, 2.05]), np.array([1e-1, 1e-2, 1e-4, 1e-6, 1e-8])
    m = make_tabulated(wl, n, k, interp=interp, space=space, log_k=log_k)
    np.testing.assert_allclose(nk(m, m.wavelength_m), n + 1j * k, rtol=precision.tol(2e-5, 1e-10))
    ends = nk(m, jnp.asarray([300e-9, 900e-9]))
    np.testing.assert_allclose(ends, (n + 1j * k)[[0, -1]], rtol=precision.tol(2e-5, 1e-10))
    line = nk(make_tabulated(wl, n, k, interp=interp, space=space, extrapolation="linear"), jnp.asarray([399e-9, 701e-9]))
    assert line[0].real > 2.2 and line[1].real < 2.05
    assert np.isnan(nk(make_tabulated(wl, n, k, interp=interp, space=space, extrapolation="nan"), jnp.asarray(3e-7)))


def test_group_velocity_dispersion_of_the_three_methods(x64):
    glass = fused_silica_malitson1965()
    wl = np.linspace(500e-9, 1200e-9, 36)
    values = np.asarray(nk(glass, wl))
    gvd = lambda m: jax.grad(jax.grad(lambda w: nk(m, w * 1e-6).real))(0.806)  # noqa: E731
    exact = gvd(glass)
    assert gvd(make_tabulated(wl, values.real, values.imag, interp="linear")) == 0
    assert gvd(make_tabulated(wl, values.real, values.imag, interp="cubic", space="energy")) == pytest.approx(exact, rel=1e-3)
    assert gvd(make_tabulated(wl, values.real, values.imag, interp="linear", space="energy")) != 0


def test_fit_through_the_factory(x64):
    wl = jnp.linspace(4e-7, 8e-7, 6)
    target = nk(make_tabulated(wl, 2 - wl * 1e5, 0 * wl), jnp.linspace(4e-7, 8e-7, 40)).real

    def loss(n):
        return jnp.sum((nk(make_tabulated(wl, n, 0 * wl), jnp.linspace(4e-7, 8e-7, 40)).real - target) ** 2)

    g = jax.grad(loss)(2 - wl * 1e5 + 0.01)
    assert np.isfinite(g).all() and (g > 0).all()


def test_kinks_and_report(x64):
    wl = np.linspace(500e-9, 1100e-9, 121)
    n = 2.3 + 0.02 / (wl * 1e6) ** 2
    assert find_dispersion_kinks(wl, n).size == 0
    joined = np.where(wl > 826.9e-9, n + (wl - 826.9e-9) * 5e4, n)
    kinks = find_dispersion_kinks(wl, joined)
    assert kinks.size and np.abs(kinks - 826.9e-9).min() < 6e-9
    linear = make_tabulated(wl, joined, 0 * wl, interp="linear")
    report = check_smooth_for_derivatives(linear, 750e-9, 900e-9, order=2)
    assert not report.ok and report.is_linear and "wrong GDD" in report.message and "kink" in report.message
    good = make_tabulated(wl, n, 0 * wl, interp="cubic")
    assert check_smooth_for_derivatives(good, 750e-9, 900e-9, order=2).ok
    assert not check_smooth_for_derivatives(good, 750e-9, 900e-9, order=3).ok
    assert "ends at" in check_smooth_for_derivatives(good, 400e-9, 900e-9, order=2).message
    assert check_smooth_for_derivatives(fused_silica_malitson1965(), 4e-7, 9e-7, order=4).ok


def test_smooth_copy_of_a_builtin_table(x64):
    table = load_builtin("SiO2")
    smooth = smooth_material(table, wl_min_m=500e-9, wl_max_m=1200e-9, max_knots=15)
    wl = jnp.linspace(550e-9, 1100e-9, 50)
    np.testing.assert_allclose(nk(smooth, wl).real, nk(table, wl).real, atol=2e-4)
    curvature = jax.vmap(jax.grad(jax.grad(lambda w: nk(smooth, w * 1e-6).real)))(wl * 1e6)
    assert np.isfinite(curvature).all() and units.m_to_eV(1e-6) > 1
