"""Black-body radiation, emissivity and radiative cooling (THM-01, THM-02)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tmm
from scipy import constants, integrate

import tmmax
from tmmax import io, spectra, thermal
from tmmax.measurement import diffuse_quadrature
from tmmax.spectra.planck import SIGMA_SB

WL = np.geomspace(1e-6, 200e-6, 4000)


def test_constants_and_planck(precision):
    assert SIGMA_SB == pytest.approx(constants.sigma, rel=1e-9)
    assert float(thermal.emitted_power(jnp.ones(WL.size), WL, 300.0)) == pytest.approx(constants.sigma * 300**4, rel=1e-3)
    wl = np.linspace(5e-6, 20e-6, 7)
    x = constants.h * constants.c / (wl * constants.k * 300)
    ref = 2 * constants.h * constants.c**2 / wl**5 / np.expm1(x)
    np.testing.assert_allclose(spectra.planck_radiance_wl(wl, 300.0), ref, rtol=precision.tol(1e-5, 1e-9))
    omega = 2 * np.pi * constants.c / wl
    per_freq = spectra.planck_radiance_freq(omega, 300.0)
    np.testing.assert_allclose(per_freq * omega**2 / (2 * np.pi * constants.c), ref, rtol=precision.tol(1e-5, 1e-9))
    grid = np.linspace(8e-6, 12e-6, 4001)
    peak = grid[int(np.argmax(np.asarray(spectra.planck_radiance_wl(grid, 300.0))))]
    assert peak * 300 == pytest.approx(2.897771955e-3, rel=1e-3)
    assert np.isfinite(jax.grad(lambda t: spectra.planck_radiance_wl(300e-9, t))(100.0))


def test_band_fraction(precision):
    ref = (
        integrate.quad(
            lambda w: float(2e24 * constants.h * constants.c**2 / w**5 / np.expm1(constants.h * constants.c * 1e6 / (w * constants.k * 300))), 8, 13
        )[0]
        * np.pi
        / (constants.sigma * 300**4)
    )
    part = float(spectra.planck_band_fraction(8e-6, 13e-6, 300.0))
    assert part == pytest.approx(147.95 / (constants.sigma * 300**4), rel=1e-3)
    assert part == pytest.approx(ref, rel=1e-4)
    assert float(spectra.planck_band_fraction(1e-7, 1.0, 300.0)) == pytest.approx(1, abs=1e-6)
    with pytest.raises(ValueError, match="radiation at 300 K"):
        thermal.check_planck_coverage([1e-6, 14.3e-6], 300)
    thermal.check_planck_coverage(WL, 300)


def test_half_space_emissivity(precision):
    n = 4 + 30j

    def absorbed(mu):
        s2 = 1 - mu**2
        q = np.sqrt(n**2 - s2)
        rs, rp = (mu - q) / (mu + q), (n**2 * mu - q) / (n**2 * mu + q)
        return (2 - abs(rs) ** 2 - abs(rp) ** 2) * mu

    ref = integrate.quad(absorbed, 0, 1, epsabs=1e-12)[0]
    # A = 1 - R - T counts the light that enters the metal as transmitted, so put a thick metal film on vacuum
    film = tmmax.make_stack([1.0, n, 1.0], [50e-6])
    eps = thermal.hemispherical_emissivity(film, [10e-6], n_quad=300)
    assert float(eps[0]) == pytest.approx(ref, rel=precision.tol(1e-3, 1e-5))
    normal = float(thermal.directional_emissivity(film, [10e-6])[0, 0])
    assert 1.1 < float(eps[0]) / normal < 1.4


def test_film_on_metal_against_byrnes(x64):
    nk, d, wl = [1, 1.4 + 0.3j, 12 + 60j, 1], [1e-6, 5e-6], 9e-6
    quad = diffuse_quadrature(12)
    total = 0
    for x, ws, wp in zip(quad.xi, quad.w_s, quad.w_p):
        for pol, w in (("s", ws), ("p", wp)):
            r = tmm.coh_tmm(pol, nk, [np.inf, *d, np.inf], float(np.arcsin(x)), wl)
            total += float(w) * (1 - r["R"] - r["T"])
    s = tmmax.make_stack([complex(v) for v in nk], d)
    assert float(thermal.hemispherical_emissivity(s, [wl], n_quad=12)[0]) == pytest.approx(total, rel=1e-9)
    g = jax.grad(lambda t: thermal.band_emissivity(thermal.hemispherical_emissivity(s.with_thickness(t), WL[::200]), WL[::200], 300.0))(s.thickness)
    assert np.isfinite(g).all()


def test_cooling_limits(precision):
    ones = jnp.ones((16, WL.size))
    sky, space = (thermal.cooling_setup(WL, t_atm=t, solar=None) for t in (0.0, 1.0))
    p = thermal.cooling_power(ones, ones[0], sky, 310.0, 300.0)
    assert float(p.P_net) == pytest.approx(constants.sigma * (310**4 - 300**4), rel=1e-3)
    assert float(thermal.equilibrium_temperature(ones, ones[0], sky, 300.0)) == pytest.approx(300, abs=0.02)
    assert float(thermal.cooling_power(ones, ones[0], space, 300.0, 300.0).P_net) == pytest.approx(constants.sigma * 300**4, rel=1e-3)
    wl = np.linspace(8e-6, 13e-6, 501)
    box = thermal.cooling_setup(wl, t_atm=spectra.box_atmosphere(wl, (7.9e-6, 13.1e-6)), solar=None)
    p = thermal.cooling_power(jnp.ones((16, 501)), jnp.ones(501), box, 300.0, 300.0)
    assert float(p.P_rad) == pytest.approx(147.95, rel=1e-3) and float(p.P_atm) == 0
    assert float(thermal.window_emissivity(jnp.full(WL.size, 0.3), WL)) == pytest.approx(0.3, rel=1e-5)
    assert float(thermal.window_emissivity(jnp.full(WL.size, 0.3), WL, weighting="flat")) == pytest.approx(0.3, rel=1e-5)


def test_cooling_with_sun_and_gradient(x64):
    wl = np.concatenate([np.arange(300, 4000, 10) * 1e-9, np.geomspace(4.01e-6, 60e-6, 600)])
    setup = thermal.cooling_setup(
        wl, t_atm=spectra.AtmosphereTable(np.array([1e-6, 7.9e-6, 8e-6, 13e-6, 13.1e-6, 60e-6]), np.array([0, 0, 0.9, 0.9, 0, 0.0]))
    )
    low = thermal.cooling_setup(wl, t_atm=0.0, solar_cos=0.5)
    ones = jnp.ones((16, wl.size))
    full = thermal.cooling_power(ones, ones[0], setup, 300.0, 300.0)
    assert float(full.P_sun) == pytest.approx(1000.4, rel=5e-3)
    assert float(thermal.cooling_power(ones, ones[0], low, 300.0, 300.0).P_sun) == pytest.approx(float(full.P_sun) / 2, rel=1e-9)
    s = tmmax.make_stack([1.0, 1.4 + 0.1j, 1 + 40j, 1.0], [2e-6, 1e-6])
    out = thermal.cooling_power_of_stack(s, setup, 300.0, 300.0, h_c=6.0)
    assert np.isfinite(out.P_net)
    f = lambda e: thermal.equilibrium_temperature(e * ones, 0.02 * ones[0], setup, 300.0, h_c=5.0)  # noqa: E731
    h = 1e-4
    assert float(jax.grad(f)(0.8)) == pytest.approx(float(f(0.8 + h) - f(0.8 - h)) / (2 * h), rel=1e-5)
    assert float(f(0.8)) < 300


def test_atmosphere_file(tmp_path):
    (tmp_path / "sky.txt").write_text("wavelength_um transmittance\n13 0.5\n8 0.9\n")
    t = io.load_atmosphere(tmp_path / "sky.txt")
    np.testing.assert_allclose(spectra.transmittance_at(t, [8e-6, 10.5e-6, 20e-6]), [0.9, 0.7, 0.5], rtol=1e-6)
    np.testing.assert_allclose(spectra.atmospheric_emissivity([0.9, 0.0], [1.0, 0.5]), [[0.1, 1], [0.19, 1]], atol=1e-6)
    (tmp_path / "bad.txt").write_text("8 90\n9 80\n")
    with pytest.raises(ValueError, match="percent"):
        io.load_atmosphere(tmp_path / "bad.txt")
