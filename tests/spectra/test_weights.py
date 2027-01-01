"""Exact spectral weights and the fringe check (SPEC-02)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tmmax
from tmmax.spectra import (
    SpectralGridWarning,
    check_grid,
    integrate,
    make_spectral_weights,
    recommended_step,
    steps_per_fringe,
    uniform_grid,
    weights_coverage,
)
from tmmax.validate import check_stack_grid

NM = 1e-9


def _exact(x, f, tx, g):
    """Integral of two piecewise-linear functions by Gauss-Legendre on the union of their knots."""
    knots = np.unique(np.concatenate([x, tx[(tx > x[0]) & (tx < x[-1])]]))
    node, weight = np.polynomial.legendre.leggauss(3)
    a, b = knots[:-1, None], knots[1:, None]
    t = (a + b) / 2 + (b - a) / 2 * node
    return np.sum((b - a) / 2 * weight * np.interp(t, x, f) * np.interp(t, tx, g, left=0, right=0))


@pytest.mark.parametrize("seed", range(5))
def test_exact_for_piecewise_linear_functions(x64, seed):
    rng = np.random.default_rng(seed)
    x, tx = (np.sort(rng.uniform(lo, hi, n)) * NM for lo, hi, n in ((400, 700, 17), (450, 800, 60)))
    f, g = rng.normal(size=17), rng.uniform(0, 1, 60)
    w = make_spectral_weights(x, (tx, g))
    assert float(integrate(f, w)) == pytest.approx(_exact(x, f, tx, g), rel=1e-11)


def test_limits_and_channels(x64):
    x = np.array([400.0, 410, 440, 500]) * NM
    ones = make_spectral_weights(x, (np.array([300.0, 600]) * NM, np.ones(2)))
    np.testing.assert_allclose(ones, np.array([5, 20, 45, 30]) * NM, rtol=1e-12)
    table = np.linspace(380, 520, 30) * NM, np.random.default_rng(0).uniform(size=(30, 3))
    w = make_spectral_weights(x, table)
    assert w.shape == (4, 3)
    np.testing.assert_allclose(w[:, 1], make_spectral_weights(x, (table[0], table[1][:, 1])), rtol=1e-12)
    grids = [np.linspace(380, 520, n) * NM for n in (2, 5, 31)]
    values = [float(integrate(g / NM, make_spectral_weights(g, (table[0], table[1][:, 0])))) for g in grids]
    np.testing.assert_allclose(values, values[0], rtol=1e-12)
    np.testing.assert_allclose(weights_coverage(make_spectral_weights(grids[2], table), table), 1, rtol=1e-12)


def test_outside_rules(x64):
    x = np.linspace(400, 500, 11) * NM
    table = np.array([420.0, 440, 460]) * NM, np.array([1.0, 2.0, 1.0])
    one = np.ones(11)
    total = lambda rule: float(integrate(one, make_spectral_weights(x, table, outside=rule))) / NM  # noqa: E731
    assert total("zero") == pytest.approx(60)
    assert total("hold") == pytest.approx(60 + 20 + 40)
    assert total("linear") == pytest.approx(60 + 10 + 10)  # both end lines reach 0 after 20 nm
    with pytest.raises(ValueError, match="outside"):
        make_spectral_weights(x, table, outside="wrap")
    with pytest.raises(ValueError, match="metres"):
        make_spectral_weights(x / NM, table)
    with pytest.raises(ValueError, match="increasing"):
        make_spectral_weights(x[::-1], table)


def test_float32_and_transforms(f32):
    x = np.linspace(400, 500, 50) * NM
    w = make_spectral_weights(x, (x, np.ones(50)))
    assert w.dtype == jnp.float32 and float(w.sum()) == pytest.approx(100 * NM, rel=1e-6)
    g = jax.jit(jax.grad(lambda v: integrate(v, w)))(jnp.ones(50))
    np.testing.assert_allclose(g, w)
    assert jax.vmap(lambda v: integrate(v, w))(jnp.ones((3, 50))).shape == (3,)


def test_steps_per_fringe_formula(x64):
    wl = uniform_grid(500e-9, 510e-9, 0.5e-9)
    nk = np.tile([1.0, 2.0, 1.5], (wl.size, 1))
    d, xi = np.array([20e-6]), 0.6
    q = np.sqrt(4 - xi**2)
    mid = (np.asarray(wl)[1:] + np.asarray(wl)[:-1]) / 2
    np.testing.assert_allclose(steps_per_fringe(nk, d, wl, xi)[:, 0], mid**2 / (2 * q * d[0]) / 0.5e-9, rtol=1e-3)


def test_check_grid_and_advice(x64):
    wl = np.linspace(400e-9, 800e-9, 401)
    glass = np.tile([1.0, 1.5, 1.0], (401, 1))
    with pytest.warns(SpectralGridWarning, match="aliased: layer 0"):
        report = check_grid(glass, [1e-3], wl)
    assert not report.ok and report.steps_per_fringe < 0.2
    assert check_grid(glass, [1e-3], wl, incoherent=(True,)).ok
    assert check_grid(glass, [1e-6], wl).ok
    # n d = 2.6 um at 400 nm: 31 nm fringe period
    advice = recommended_step([1.0, 2.6, 1.0], [1e-6], (400e-9, 401e-9))
    assert advice.fringe_period == pytest.approx(31e-9, rel=0.02)
    assert advice.step == pytest.approx(advice.fringe_period / 6) and not advice.limited_by_floor
    assert recommended_step([1.0, 1.5, 1.0], [1e-3], (400e-9, 700e-9)).limited_by_floor
    stack = tmmax.make_stack(["Air", "SiO2", "Air"], [500e-6])
    with pytest.warns(SpectralGridWarning):
        assert not check_stack_grid(stack, wl).ok
    assert uniform_grid(400e-9, 500e-9, 10e-9).shape == (11,)
