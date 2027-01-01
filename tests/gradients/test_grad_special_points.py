"""Gradients of the new core at its special points: finite, and equal to one-sided or central differences where those exist."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tmmax
from tmmax.core import coherent_point

pytestmark = pytest.mark.jax_transforms

WL = 600e-9
NK = np.array([1.0, 2.3, 1.46, 2.0 + 0.1j, 1.52])
D = np.array([60.0, 95.0, 40.0])  # nanometres


def reflectance(nk, d_nm, theta=0.3, pol="p"):
    return coherent_point(jnp.asarray(nk, complex), jnp.asarray(d_nm) * 1e-9, WL, jnp.real(nk[0]) * jnp.sin(theta), polarization=pol).R


def one_sided(f, x, h):
    """Second-order difference that uses only points on the side of the sign of ``h``."""
    return (-3 * f(x) + 4 * f(x + h) - f(x + 2 * h)) / (2 * h)


@pytest.mark.parametrize("pol", ["s", "p"])
def test_zero_thickness(x64, pol):
    """A needle slot: the slope at d = 0 is the one-sided difference, and the slot itself changes nothing."""
    f = lambda d: reflectance(NK, jnp.asarray(D).at[1].set(d), pol=pol)
    slope = float(jax.grad(f)(0.0))
    assert slope == pytest.approx(float(one_sided(f, 0.0, 1e-3)), rel=1e-6) and abs(slope) > 1e-6
    without = reflectance(np.delete(NK, 2), np.delete(D, 1), pol=pol)
    assert float(f(0.0)) == pytest.approx(float(without), abs=1e-14)


def test_normal_incidence(x64):
    """R is even in the angle, so its slope at 0 is 0; r_p = -r_s there."""
    for pol in "sp":
        assert abs(float(jax.grad(lambda t: reflectance(NK, D, t, pol))(0.0))) < 1e-14
        second = jax.grad(jax.grad(lambda t: reflectance(NK, D, t, pol)))(0.0)
        fd = 2 * (reflectance(NK, D, 1e-3, pol) - reflectance(NK, D, 0.0, pol)) / 1e-6
        assert float(second) == pytest.approx(float(fd), rel=1e-4)
    r = [coherent_point(NK + 0j, D * 1e-9, WL, 0.0, polarization=pol).r for pol in "sp"]
    assert abs(r[0] + r[1]) < 1e-14


@pytest.mark.parametrize("pol", ["s", "p"])
def test_lossless_layer(x64, pol):
    """k = 0 is an ordinary point: the slope agrees with central differences."""
    f = lambda k: reflectance(jnp.asarray(NK).at[1].add(1j * k), D, pol=pol)
    assert float(jax.grad(f)(0.0)) == pytest.approx(float((f(1e-5) - f(-1e-5)) / 2e-5), rel=1e-7)


def test_layer_at_a_bound(x64):
    """At both limits of a parameter the slope is the one-sided difference from the inside, and the mapped gradient stays finite."""
    low, high = 20.0, 150.0
    f = lambda d: reflectance(NK, jnp.asarray(D).at[0].set(d))
    for x, h in ((low, 1e-3), (high, -1e-3)):
        assert float(jax.grad(f)(x)) == pytest.approx(float(one_sided(f, x, h)), rel=1e-6)
    from tmmax import optim

    space = optim.make_space(jnp.asarray(high), optim.Param(lower=low, upper=high))
    for u in (-40.0, 0.0, 40.0):
        assert np.isfinite(jax.grad(lambda v: f(optim.from_internal(space, v)))(jnp.full(1, u))).all()


@pytest.mark.parametrize("pol", ["s", "p"])
def test_grazing_inside_a_layer(x64, pol):
    """q = 0 in one layer (its critical angle): the value is the limit from both sides, the gradients are finite."""
    nk = jnp.array([2.0, 1.5, 1.8, 2.0], complex)
    f = lambda xi, d: coherent_point(nk, jnp.asarray([d, 80.0]) * 1e-9, WL, xi, polarization=pol).R
    value, slopes = f(1.5, 300.0), jax.grad(f, argnums=(0, 1))(1.5, 300.0)
    assert np.isfinite([float(value), *map(float, slopes)]).all()
    for side in (-1e-7, 1e-7):
        assert float(f(1.5 + side, 300.0)) == pytest.approx(float(value), abs=1e-5)
    assert float(slopes[1]) == pytest.approx(float((f(1.5, 300.1) - f(1.5, 299.9)) / 0.2), rel=1e-4)


def test_public_function(x64):
    """The same points through ``tmmax.spectrum``."""
    stack = tmmax.make_stack([1.0, 2.3, 1.46, 1.52], [0.0, 95e-9])
    g = jax.grad(lambda d, th: tmmax.spectrum(stack.with_thickness(d), [WL], th[None], polarization="p").R.sum(), argnums=(0, 1))(
        stack.thickness, jnp.asarray(0.0)
    )
    assert np.isfinite(g[0]).all() and abs(float(g[1])) < 1e-14
