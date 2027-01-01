"""Figures of merit of absorbers, thermophotovoltaic emitters and low-e glass (THM-03)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tmmax import spectra, thermal

WL = np.concatenate([np.linspace(0.3e-6, 4e-6, 3000), np.geomspace(4.002e-6, 100e-6, 3000)])


def test_step_absorber(precision):
    cut = 2.0e-6
    A = (WL < cut).astype(float)
    table = spectra.am15g()
    w = spectra.make_spectral_weights(WL, table)
    wl_t, e_t = np.asarray(table[0]), np.asarray(table[1])
    fine = np.linspace(wl_t[0], wl_t[-1], 200001)
    e = np.interp(fine, wl_t, e_t)
    expected = np.trapezoid(e * (fine < cut), fine) / np.trapezoid(e * (fine >= WL[0]), fine)
    assert float(thermal.solar_absorptance(A, w)) == pytest.approx(expected, abs=5e-3)
    eps = float(thermal.thermal_emittance(A, WL, 700.0))
    exact = float(spectra.planck_band_fraction(0.0 + 1e-8, cut, 700.0))
    assert eps == pytest.approx(exact, rel=2e-2)
    for x in (1.0, 0.0):
        assert float(thermal.thermal_emittance(np.full(WL.size, x), WL, 500.0)) == pytest.approx(x, abs=1e-6)
    assert float(thermal.solar_absorptance(np.ones(WL.size), w)) == pytest.approx(1, abs=precision.tol(1e-5, 1e-12))


def test_photothermal_efficiency():
    f = lambda T, C: float(thermal.photothermal_efficiency(0.95, 0.1, T, concentration=C))
    assert f(300.0, 1.0) > f(600.0, 1.0) and f(600.0, 10.0) > f(600.0, 1.0)
    assert f(600.0, 1.0) == pytest.approx(0.95 - 0.1 * 5.670374419e-8 * 600**4 / 1000)


def test_tpv(x64):
    T, edge = 1500.0, 1.7e-6
    black = thermal.tpv_metrics(np.ones(WL.size), WL, T, edge)
    assert float(black.in_band_fraction) == pytest.approx(float(spectra.planck_band_fraction(WL[0], edge, T)), rel=5e-3)
    # ideal cell: energy of the gap per photon, integrated by hand
    B = np.asarray(spectra.planck_radiance_wl(WL, T))
    inside = WL <= edge
    hand = np.trapezoid(B * inside * WL / edge, WL) / np.trapezoid(B, WL)
    assert float(black.spectral_efficiency) == pytest.approx(hand, rel=1e-9)
    selective = thermal.tpv_metrics(np.where(inside, 0.9, 0.05), WL, T, edge)
    assert float(black.spectral_efficiency) < float(selective.spectral_efficiency) < 1
    assert float(selective.out_of_band_ratio) == pytest.approx(1 / float(selective.in_band_fraction) - 1, rel=1e-9)
    f = lambda e: thermal.tpv_spectral_efficiency(np.where(inside, 0.9, 0.05), WL, T, e, edge_width=5e-8)
    h = 1e-12
    assert float(jax.grad(f)(edge)) == pytest.approx(float(f(edge + h) - f(edge - h)) / (2 * h), rel=1e-5)
    many = jax.vmap(lambda t: thermal.tpv_spectral_efficiency(jnp.ones(WL.size), WL, t, edge))(jnp.array([1000.0, 1500.0]))
    assert many[0] < many[1]


def test_low_e():
    assert float(thermal.lowe_normal_emissivity(np.full(WL.size, 0.96), WL)) == pytest.approx(0.04, abs=1e-6)
    assert float(thermal.lowe_normal_emissivity(np.full(WL.size, 0.9), WL, T_normal=np.full(WL.size, 0.02))) == pytest.approx(0.08, abs=1e-6)
