"""Pulses, gratings and prisms (UF-10)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tmmax
from tmmax.experimental import pulse as pl
from tmmax.ultrafast import PhaseDerivatives, dispersion_at, wavelength_to_omega

WL0, C = 800e-9, 299.792458  # nm/fs


def phase(omega, gd=0.0, gdd=0.0):
    x = omega - wavelength_to_omega(jnp.asarray(WL0))
    return PhaseDerivatives(gd * x + gdd / 2 * x**2, gd + gdd * x, gdd * jnp.ones_like(x), None, None, jnp.ones_like(x))


def gaussian(tau=20.0, **kw):
    return pl.gaussian_pulse(pl.omega_grid(WL0, **kw), center_wavelength=WL0, fwhm_fs=tau)


def test_delay_and_parseval(x64):
    p = pl.apply_dispersion(gaussian(), phase(gaussian().omega, gd=130.0))
    t, E = pl.time_domain(p, centre=False)
    assert float(t[jnp.argmax(jnp.abs(E))]) == pytest.approx(130, abs=0.5)
    step, dt = float(p.omega[1] - p.omega[0]), float(t[1] - t[0])
    assert float(jnp.sum(jnp.abs(E) ** 2)) * dt == pytest.approx(float(jnp.sum(jnp.abs(p.field) ** 2)) * step / (2 * np.pi), rel=1e-10)
    t, E = pl.time_domain(p)
    assert float(t[jnp.argmax(jnp.abs(E))]) == pytest.approx(0, abs=0.5)


def test_widths(x64):
    p = gaussian(20.0)
    t, E = pl.fourier_limit(p)
    assert float(pl.fwhm(t, jnp.abs(E) ** 2)) == pytest.approx(20, rel=1e-3)
    for gdd in (100.0, -400.0):
        t, E = pl.time_domain(pl.apply_dispersion(p, phase(p.omega, gdd=gdd)))
        wide = 20 * np.sqrt(1 + (4 * np.log(2) * gdd / 400) ** 2)
        assert float(pl.fwhm(t, jnp.abs(E) ** 2)) == pytest.approx(wide, rel=1e-3)
        assert float(pl.rms_width(t, jnp.abs(E) ** 2)) == pytest.approx(wide / 2.354820045, rel=1e-6)
    dw = lambda q: float(pl.fwhm(q.omega, jnp.abs(q.field) ** 2)) / (2 * np.pi)
    assert dw(p) * 20 == pytest.approx(0.4413, abs=1e-3)
    s = pl.sech2_pulse(p.omega, center_wavelength=WL0, fwhm_fs=20.0)
    t, E = pl.fourier_limit(s)
    assert float(pl.fwhm(t, jnp.abs(E) ** 2)) == pytest.approx(20, rel=2e-3) and dw(s) * 20 == pytest.approx(0.3148, abs=1e-3)


def test_quality_numbers(x64):
    p = gaussian(20.0)
    assert float(pl.peak_ratio(p)) == pytest.approx(1) and float(pl.satellite_fraction(p)) < 1e-5
    q = pl.apply_dispersion(p, phase(p.omega, gdd=300.0))
    assert (
        float(pl.peak_ratio(q)) == pytest.approx(1 / np.sqrt(1 + (4 * np.log(2) * 300 / 400) ** 2), rel=1e-3)
        and float(pl.satellite_fraction(q)) > 0.01
    )
    wl = np.linspace(700e-9, 920e-9, 400)
    s = pl.pulse_from_spectrum(wl, np.exp(-(((wl - 800e-9) / 20e-9) ** 2)), p.omega)
    peak = 2 * np.pi * C / float(s.omega[jnp.argmax(jnp.abs(s.field))])
    assert peak == pytest.approx(801, abs=1.0)  # the Jacobian moves the maximum
    assert pl.check_window(p, phase(p.omega, gdd=1e5)) and not pl.check_window(p, phase(p.omega, gdd=100.0))


def test_mirror_and_gradient(x64):
    p = gaussian(15.0, n_points=512, time_window=800.0)
    mirror = tmmax.make_stack([1.0, *[2.3, 1.45] * 6, 1.5], np.linspace(0.9, 1.1, 12) * np.array([87e-9, 138e-9] * 6))

    def ratio(x):
        d = dispersion_at(mirror.with_thickness(mirror.thickness * (1 + x)), p.omega, orders=(1,))
        return pl.peak_ratio(pl.apply_dispersion(p, d))

    assert 0 < float(ratio(0.0)) < 1
    assert float(jax.grad(ratio)(0.0)) == pytest.approx(float(ratio(1e-6) - ratio(-1e-6)) / 2e-6, rel=1e-3)


def test_grating_pair(x64):
    w, G, L, th = wavelength_to_omega(jnp.asarray([WL0])), 1.2e6, 5e-3, np.deg2rad(30)
    out = pl.grating_pair(w, groove_density=G, separation=L, angle=th)
    c, lam, d = 299792458.0, WL0, 1 / G
    root = 1 - (lam / d - np.sin(th)) ** 2
    gdd = -(lam**3) * L / (2 * np.pi * c**2 * d**2) * root**-1.5 * 1e30
    assert float(out.gdd[0]) == pytest.approx(gdd, rel=1e-9) and gdd < 0
    tod = -gdd * 3 * lam / (2 * np.pi * c) * (1 + lam / d * np.sin(th) - np.sin(th) ** 2) / root * 1e15
    assert float(out.tod[0]) == pytest.approx(tod, rel=1e-6)  # third derivative of a phase of 1e5 rad


def test_prism_pair(x64):
    from tmmax.materials.presets import fused_silica_malitson1965

    silica = fused_silica_malitson1965()
    n = lambda wl: tmmax.materials.nk(silica, wl).real
    w = wavelength_to_omega(jnp.asarray([WL0]))
    out = pl.prism_pair(w, n, apex_separation=0.6, reference_wavelength=WL0)
    slope = float(jax.grad(n)(WL0))
    # Fork, Martinez, Gordon at minimum deviation: d2P/dl2 = -4 l (dn/dl)^2, GDD = l^3 / (2 pi c^2) d2P/dl2
    gdd = WL0**3 / (2 * np.pi * 299792458.0**2) * (-4 * 0.6 * slope**2) * 1e30
    assert float(out.gdd[0]) == pytest.approx(gdd, rel=1e-6) and gdd < 0
    glass = pl.prism_pair(w, n, apex_separation=0.6, insertion=5e-3, reference_wavelength=WL0)
    assert float(glass.gdd[0] - out.gdd[0]) == pytest.approx(5 * 36.16, rel=0.01)  # fused silica: 36.2 fs^2 / mm at 800 nm
