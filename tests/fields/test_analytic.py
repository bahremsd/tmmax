"""Closed-form absorption coefficients and integrals (FLD-05)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tmm
from core._stacks import WL, byrnes, random_stack

import tmmax
from tmmax.fields import (
    absorption_coefficients,
    evaluate_absorption,
    field_profile,
    integrate_absorption,
    integrate_absorption_weighted,
)
from tmmax.fields.analytic import safe_g


def _stack(nk, d):
    return tmmax.make_stack([complex(n) for n in nk], d)


@pytest.mark.parametrize("pol", ["s", "p"])
def test_pointwise_and_integral_vs_byrnes(precision, pol):
    nk, d = random_stack(np.random.default_rng(1), 4)
    s = _stack(nk, d)
    c = absorption_coefficients(s, [WL], [0.6], polarization=pol)
    ref = byrnes(nk, d, nk[0].real * np.sin(0.6), WL, pol)
    whole = integrate_absorption(c)[0, 0]
    np.testing.assert_allclose(whole, tmm.absorp_in_each_layer(ref)[1:-1], atol=precision.tol(1e-5, 1e-12))
    for j in range(4):
        z = np.linspace(0, d[j], 5)
        fn = tmm.absorp_analytic_fn().fill_in(ref, j + 1)
        ours = evaluate_absorption(c, jnp.full(5, j), z)[0, 0]
        np.testing.assert_allclose(ours, [fn.run(x).real for x in z], rtol=precision.tol(1e-3, 1e-10))
        profile = field_profile(s, [WL], [0.6], polarization=pol, points_per_layer=5).absorption[0, 0, 5 * j : 5 * j + 5]
        np.testing.assert_allclose(ours, profile, rtol=precision.tol(1e-3, 1e-10))


def test_sub_intervals_and_dense_trapezoid(x64):
    nk, d = random_stack(np.random.default_rng(2), 3)
    c = absorption_coefficients(_stack(nk, d), [WL], [0.4], polarization="p")
    a, b = 0.2 * d[1], 0.7 * d[1]
    parts = [float(integrate_absorption(c, 1, x, y)[0, 0]) for x, y in ((0, a), (a, b), (b, d[1]))]
    assert sum(parts) == pytest.approx(float(integrate_absorption(c, 1)[0, 0]), rel=1e-13)
    assert float(integrate_absorption(c, 1, a, a)[0, 0]) == 0
    z = np.linspace(a, b, 8001)
    dense = np.trapezoid(evaluate_absorption(c, jnp.full(z.size, 1), z)[0, 0], z)
    assert parts[1] == pytest.approx(dense, rel=1e-7)
    one = integrate_absorption_weighted(c, 1, jnp.ones_like)
    np.testing.assert_allclose(one, integrate_absorption(c, 1), rtol=1e-12)
    linear = integrate_absorption_weighted(c, 1, lambda u: u / d[1])
    z = np.linspace(0, d[1], 8001)
    assert float(linear[0, 0]) == pytest.approx(np.trapezoid(evaluate_absorption(c, jnp.full(z.size, 1), z)[0, 0] * z / d[1], z), rel=1e-6)


def test_degenerate_layers(precision):
    lossless = absorption_coefficients(_stack([1, 2, 1.5], [1e-7]), [WL])
    assert float(integrate_absorption(lossless)[0, 0, 0]) == 0
    gap = _stack([1.8, 1.0 + 1e-6j, 1.8], [3e-7])
    f = lambda d: integrate_absorption(  # noqa: E731
        absorption_coefficients(gap.with_thickness(d), [WL], [1.0], polarization="p")
    ).sum()
    value, grad = jax.value_and_grad(f)(gap.thickness)
    assert value > 0 and np.isfinite(grad).all()
    thick = absorption_coefficients(_stack([1, 2 + 0.5j, 1.5], [35e-6]), [WL])
    assert all(np.isfinite(x).all() for x in thick)
    x = jnp.asarray([0.0, 1e-5, 1.0], precision.real)
    np.testing.assert_allclose(safe_g(x), [1, 1 - 5e-6, 1 - np.exp(-1)], rtol=1e-6)
    np.testing.assert_allclose(jax.vmap(jax.grad(safe_g))(x)[:2], [-0.5, -0.5], rtol=1e-4)


def test_polarization_values(precision):
    s = _stack([1, 2 + 0.1j, 1.5], [1e-7])
    pair = absorption_coefficients(s, [WL], [0.3], polarization="both")
    assert pair.s.c_forward.shape == (1, 1, 1)
    with pytest.raises(ValueError, match="'u'"):
        absorption_coefficients(s, [WL], polarization="u")
