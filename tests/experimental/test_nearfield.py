"""Near-field heat transfer (THM-04)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tmmax
from tmmax.experimental import thermal as nf

SIGMA = 5.670374419e-8


def black():
    return tmmax.make_stack([1.0, 1.0], [])


def sic():
    return tmmax.make_stack([1.0, nf.polar_dielectric(6.7, 1.494e14, 1.827e14, 8.966e11)], [])


def grid(n=1500):
    peak = 1.786e14
    return np.unique(np.concatenate([np.geomspace(1e12, 1e15, n // 2), peak + 4e12 * np.sinh(np.linspace(-5, 5, n // 2)) / np.sinh(5)]))


def test_black_bodies(x64):
    w = np.linspace(1e11, 2.5e15, 6000)
    out = nf.nearfield_heat_flux(black(), black(), 1e-5, 400.0, 300.0, w)
    assert float(out.q) == pytest.approx(SIGMA * (400**4 - 300**4), rel=1e-5) and float(out.evanescent) == pytest.approx(0, abs=1e-9)
    assert float(nf.heat_transfer_coefficient(black(), black(), 1e-5, 300.0, w)) == pytest.approx(4 * SIGMA * 300**3, rel=1e-5)


def test_dielectric_function(x64):
    m = nf.polar_dielectric(6.7, 1.494e14, 1.827e14, 8.966e11)
    w = np.array([1.0e14, 1.6e14, 1.786e14, 3e14])
    eps = 6.7 * (1.827e14**2 - w**2 - 1j * 8.966e11 * w) / (1.494e14**2 - w**2 - 1j * 8.966e11 * w)
    np.testing.assert_allclose(np.asarray(tmmax.materials.nk(m, 2 * np.pi * 299792458.0 / w)) ** 2, eps, rtol=1e-9)


def sic_oracle(gap, w):
    """Two SiC half-spaces at 300 K with NumPy only: Fresnel formulas and a logarithmic grid in the decay constant."""
    c, hb, kb = 299792458.0, 1.054571817e-34, 1.380649e-23
    y, k0 = hb * w / kb / 300.0, w[:, None] / c
    slope = hb * w * y / 300.0 * np.exp(-y) / np.expm1(-y) ** 2
    eps = (6.7 * (1.827e14**2 - w * w - 1j * 8.966e11 * w) / (1.494e14**2 - w * w - 1j * 8.966e11 * w))[:, None]
    x, g = np.polynomial.legendre.leggauss(200)
    a = (x + 1) * np.pi / 4
    q0, q = np.cos(a), np.sqrt(eps - np.sin(a) ** 2)
    far = sum(
        (1 - abs(r) ** 2) ** 2 / abs(1 - r * r * np.exp(2j * k0 * q0 * gap)) ** 2 for r in ((q0 - q) / (q0 + q), (eps * q0 - q) / (eps * q0 + q))
    )
    x, g2 = np.polynomial.legendre.leggauss(800)
    span = np.log(30 / 1e-8)
    t = 1e-8 * np.exp((x + 1) / 2 * span)
    q0 = 1j * t / gap / k0
    q = np.sqrt(eps - 1 + q0**2)
    near = sum(4 * r.imag**2 * np.exp(-2 * t) / abs(1 - r * r * np.exp(-2 * t)) ** 2 for r in ((q0 - q) / (q0 + q), (eps * q0 - q) / (eps * q0 + q)))
    kernel = (far * np.sin(a) * np.cos(a) * g * np.pi / 4).sum(1) * k0[:, 0] ** 2 + (near * t * t * g2 * span / 2).sum(1) / gap**2
    return np.trapezoid(slope * kernel, w) / (4 * np.pi**2)


@pytest.mark.parametrize(("gap", "h"), [(10e-9, 9.35e3), (100e-9, 137), (1e-6, 15.6)])
def test_silicon_carbide(x64, gap, h):
    value = float(nf.heat_transfer_coefficient(sic(), sic(), gap, 300.0, grid(600)))
    assert value == pytest.approx(sic_oracle(gap, grid(600)), rel=1e-4) and value == pytest.approx(h, rel=0.01)


def test_symmetry_and_balance(x64):
    a, b, w = sic(), tmmax.make_stack([1.0, 1.5 + 0.1j, 3.4 + 0.05j], [1e-6]), grid(400)
    forth, back = nf.nearfield_heat_flux(a, b, 1e-7, 350.0, 300.0, w), nf.nearfield_heat_flux(b, a, 1e-7, 300.0, 350.0, w)
    assert float(forth.q) == pytest.approx(-float(back.q), rel=1e-10) and float(forth.q) > 0
    assert float(forth.propagating + forth.evanescent) == pytest.approx(float(forth.q))
    assert float(jnp.trapezoid(forth.spectral, w)) == pytest.approx(float(forth.q), rel=1e-12)
    assert float(nf.nearfield_heat_flux(a, b, 1e-7, 300.0, 300.0, w).q) == 0


def test_gradient_with_respect_to_the_gap(x64):
    s, h = sic(), 1e-13
    f = lambda g: nf.heat_transfer_coefficient(s, s, g, 300.0, jnp.asarray(grid(200)))
    assert float(jax.grad(f)(1e-7)) == pytest.approx(float(f(1e-7 + h) - f(1e-7 - h)) / (2 * h), rel=1e-5)


def test_transmission_function():
    one = nf.transmission_function(jnp.zeros(2), jnp.zeros(2), jnp.array([1.0, 1.0]), jnp.array([True, False]))
    np.testing.assert_allclose(one, [1, 0], atol=1e-7)
