"""Dipole emission (EMIT-01) and OLED outcoupling (EMIT-02)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tmmax
from tmmax.experimental import emission as em

WL = 520e-9


def image_theory(x):
    """Dipole in front of a perfect mirror, ``x = 2 k h`` (R. R. Chance, A. Prock, R. Silbey, Adv. Chem. Phys. 37, 1 (1978))."""
    perp = 1 + 3 * (np.sin(x) / x**3 - np.cos(x) / x**2)
    par = 1 - 1.5 * (np.sin(x) / x + np.cos(x) / x**2 - np.sin(x) / x**3)
    return perp, par


def test_homogeneous_medium(precision):
    s = tmmax.make_stack([1.7, 1.7, 1.7], [100e-9])
    F = em.purcell_factors(s, WL, emitter_layer=0, z=30e-9)
    np.testing.assert_allclose(jnp.stack(F), 1, atol=precision.tol(1e-4, 1e-10))
    c = em.emission_channels(tmmax.make_stack([1.5, 1.5, 1.5], [100e-9]), WL, emitter_layer=0, z=30e-9, n_outside=1.5)
    assert float(c.air) == pytest.approx(0.5, abs=precision.tol(1e-3, 1e-9))
    assert float(c.waveguide + c.evanescent + c.substrate) == pytest.approx(0, abs=precision.tol(1e-3, 1e-9))


@pytest.mark.parametrize("h", [20e-9, 100e-9, 300e-9])
def test_perfect_mirror(x64, h):
    s = tmmax.make_stack([1.0, 1.0, 1e6 + 1e6j], [500e-9])
    F = em.purcell_factors(s, WL, emitter_layer=0, z=h)
    perp, par = image_theory(4 * np.pi * h / WL)
    assert float(F.perp) == pytest.approx(perp, abs=2e-4) and float(F.par) == pytest.approx(par, abs=2e-4)
    assert float(F.iso) == pytest.approx((perp + 2 * par) / 3, abs=2e-4)


def device():
    return tmmax.make_stack([0.65 + 5.3j, 1.75, 1.72, 1.8 + 0.01j, 1.52], [60e-9, 50e-9, 120e-9])


def test_symmetry_transforms_and_gradient(x64):
    s = device()
    turned = tmmax.make_stack([1.52, 1.8 + 0.01j, 1.72, 1.75, 0.65 + 5.3j], [120e-9, 50e-9, 60e-9])
    a = em.purcell_factors(s, WL, emitter_layer=1, z=15e-9)
    b = em.purcell_factors(turned, WL, emitter_layer=1, z=35e-9)
    np.testing.assert_allclose(jnp.stack(a), jnp.stack(b), rtol=1e-9)
    f = lambda z: em.purcell_factors(s, WL, emitter_layer=1, z=z).iso
    zs = jnp.array([5e-9, 25e-9, 45e-9])
    np.testing.assert_allclose(jax.vmap(f)(zs), [f(z) for z in zs], rtol=1e-12)
    h = 1e-12
    assert float(jax.grad(f)(25e-9)) == pytest.approx(float(f(25e-9 + h) - f(25e-9 - h)) / (2 * h), rel=1e-4)
    fine = em.emission_quadrature(n_panels=4000, breaks=(1.52 / 1.75,))
    np.testing.assert_allclose(
        jnp.stack(em.purcell_factors(s, WL, emitter_layer=1, z=25e-9, quadrature=fine)),
        jnp.stack(em.purcell_factors(s, WL, emitter_layer=1, z=25e-9)),
        rtol=1e-5,
    )
    near = [
        float(
            em.purcell_factors(
                tmmax.make_stack([1.7, 1.7, 0.2 + 3.4j], [1e-6]),
                WL,
                emitter_layer=0,
                z=z,
                quadrature=em.emission_quadrature(u_max=1500.0, n_panels=800),
            ).iso
        )
        for z in (1e-9, 2e-9)
    ]
    assert np.log2(near[0] / near[1]) == pytest.approx(3, abs=0.25)  # energy transfer to a metal grows as 1 / z^3


def test_narrow_guided_modes(x64):
    """A thin cell with weak absorption has modes much narrower than any practical step; a very fine rule on the real axis is the reference."""
    s = tmmax.make_stack([0.65 + 5.3j, 1.75, 1.72, 1.8 + 0.01j, 1.52], [66.8e-9, 50e-9, 30.6e-9])
    kw = {"emitter_layer": 1, "z": 12e-9}
    fine = em.purcell_factors(s, WL, quadrature=em.emission_quadrature(breaks=[n / 1.72 for n in (1.0, 1.52, 1.8)], n_panels=4000), **kw)
    np.testing.assert_allclose(jnp.stack(em.purcell_factors(s, WL, **kw)), jnp.stack(fine), rtol=1e-9)
    assert float(sum(em.emission_channels(s, WL, **kw))) == pytest.approx(float(fine.iso), rel=1e-9)


def test_channels_and_far_field(x64):
    s = device()
    kw = {"emitter_layer": 1, "z": 20e-9, "orientation": 0.8}
    c = em.emission_channels(s, WL, **kw)
    F = em.purcell_factors(s, WL, emitter_layer=1, z=20e-9)
    assert float(sum(c)) == pytest.approx(float(0.8 * F.par + 0.2 * F.perp), rel=1e-6)
    assert all(float(x) > 0 for x in c) and float(sum(em.channel_fractions(c))) == pytest.approx(1)
    assert 0.1 < float(em.channel_fractions(c).air) < 0.35
    x, w = np.polynomial.legendre.leggauss(400)
    theta, w = (x + 1) * np.pi / 4, w * np.pi / 4
    I_s, I_p = em.far_field_pattern(s, WL, theta, **kw)
    assert float(jnp.sum((I_s + I_p) * 2 * np.pi * np.sin(theta) * w)) == pytest.approx(float(c.air), rel=1e-5)
    I_s, I_p = em.far_field_pattern(s, WL, [1e-4], emitter_layer=1, z=20e-9, orientation=1.0)
    assert float(I_s[0]) == pytest.approx(float(I_p[0]), rel=1e-5)


def test_energy_balance_without_loss(x64):
    """No absorption and no guide: everything that is emitted leaves through one of the two outer media."""
    s = tmmax.make_stack([1.9, 1.5, 1.4, 1.5, 1.9], [90e-9, 60e-9, 90e-9])
    down = em.emission_channels(s, WL, emitter_layer=1, z=20e-9, n_outside=1.9)
    up = em.emission_channels(tmmax.make_stack([1.9, 1.5, 1.4, 1.5, 1.9], [90e-9, 60e-9, 90e-9]), WL, emitter_layer=1, z=40e-9, n_outside=1.9)
    F = em.purcell_factors(s, WL, emitter_layer=1, z=20e-9)
    prop = em.emission_quadrature(breaks=(1.0,))
    k = em.dissipation_spectrum(s, WL, prop.u, emitter_layer=1, z=20e-9)
    travelling = float(jnp.sum(jnp.where(prop.prop, prop.weight * (2 / 3 * (k.par_s + k.par_p) + k.perp / 3), 0)))
    assert float(down.air + up.air) == pytest.approx(travelling, rel=1e-6) and travelling < float(F.iso)


def test_efficiency():
    s = device()
    wl = np.linspace(500e-9, 560e-9, 4)
    kw = {"emitter_layer": 1, "z": 20e-9}
    full = em.outcoupling_efficiency(s, wl, np.ones(4), **kw)
    weak = em.outcoupling_efficiency(s, wl, np.ones(4), quantum_yield=0.5, **kw)
    one = em.channel_fractions(em.emission_channels(s, 520e-9, **kw)).air
    assert 0.05 < float(weak) < float(full) < 0.4 and float(full) == pytest.approx(float(one), rel=0.2)
    with pytest.raises(ValueError, match="channel"):
        em.outcoupling_efficiency(s, wl, np.ones(4), channel="space", **kw)
