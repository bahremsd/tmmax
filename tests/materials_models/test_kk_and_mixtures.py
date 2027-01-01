"""Kramers-Kronig, Cody-Lorentz, mixtures, temperature and composition (MAT-12, 13, 14, ADV-04 materials)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import brentq

import tmmax
from tmmax import units
from tmmax.materials import (
    Cauchy,
    Constant,
    Sellmeier,
    Tabulated,
    TaucLorentz,
    at_composition,
    at_temperature,
    check_passivity,
    cody_lorentz,
    composition_nk,
    composition_series,
    ema,
    eps1_from_eps2,
    has_thermal_data,
    kk_check,
    make_kk_operator,
    mixture,
    nk,
    phase_fraction,
    porous,
    temperature_series,
    thermo,
)
from tmmax.materials.cody import eps2_cody_lorentz

WL = np.linspace(300e-9, 900e-9, 13)


def lorentz(E, e0=3.0, g=0.6, a=20.0):
    return a / (e0**2 - E**2 - 1j * g * E)


# ---- Kramers-Kronig --------------------------------------------------------------------------------------------------


def test_lorentz_oscillator(precision):
    grid = np.concatenate([np.linspace(0, 12, 12001), np.geomspace(12.01, 300, 800)])
    E = np.array([0.5, 2.0, 3.0, 3.1234, 6.0])
    op = make_kk_operator(grid, targets_eV=E)
    eps1 = eps1_from_eps2(op, lorentz(grid).imag, 1.0)
    np.testing.assert_allclose(eps1, 1 + lorentz(E).real, atol=precision.tol(1e-3, 5e-5))
    both = eps1_from_eps2(op, np.stack([lorentz(grid).imag, 0 * grid]), 1.0)
    assert both.shape == (2, 5)
    np.testing.assert_allclose(both[1], 1.0)


def test_anchor_helps_a_short_grid(x64):
    E = np.array([2.0, 4.0])
    exact = 1 + lorentz(E).real
    error = []
    for anchor in (None, 3.5):
        grid = np.linspace(0, 9, 4001)
        op = make_kk_operator(grid, targets_eV=E, anchor_eV=anchor)
        ref = 1.0 if anchor is None else 1 + lorentz(anchor).real
        error.append(np.abs(eps1_from_eps2(op, lorentz(grid).imag, ref) - exact).max())
    assert error[1] < error[0] / 3
    with pytest.raises(ValueError, match="ascending"):
        make_kk_operator([1.0, 0.5, 2.0])


def test_tauc_lorentz_closed_form(x64):
    grid = np.concatenate([np.linspace(0, 20, 2500), np.geomspace(20.05, 2000, 900)])
    E = np.array([1.0, 2.5, 3.6, 5.0])
    m = TaucLorentz(eps_inf=1.5, eg_eV=1.6, a_eV=[100.0], e0_eV=[3.6], c_eV=[2.0])
    eps = lambda e: np.asarray(nk(m, units.HC_EV_M / jnp.asarray(e))) ** 2  # noqa: E731
    eps2 = np.concatenate([[0], eps(grid[1:]).imag])
    eps1 = eps1_from_eps2(make_kk_operator(grid, targets_eV=E), eps2, 1.5)
    np.testing.assert_allclose(eps1, eps(E).real, atol=2e-3)


def test_kk_check(x64):
    m = TaucLorentz(eps_inf=1.5, eg_eV=1.6, a_eV=[100.0], e0_eV=[3.6], c_eV=[2.0])
    good = kk_check(m, wl_min_m=60e-9, wl_max_m=2e-6)
    wl = np.linspace(60e-9, 2e-6, 4000)
    z = np.asarray(nk(m, wl))
    bad = kk_check(Tabulated(jnp.asarray(wl), jnp.asarray(z.real + 0.3 * (wl > 300e-9)), jnp.asarray(z.imag)), wl_min_m=60e-9, wl_max_m=2e-6)
    assert good.max_abs_dev < 0.05 < 0.15 < bad.max_abs_dev and good.excluded_fraction == 0.2
    assert check_passivity(Constant(1.5, 0.0), wavelengths=WL) == ()
    assert "gain" in check_passivity(Constant(1.5, -1e-6), wavelengths=WL)[0]
    assert "ascending" in check_passivity(Tabulated(jnp.asarray([2.0, 1.0]), jnp.ones(2), jnp.zeros(2)))[0]


CL = {"a_eV": 70.0, "e0_eV": 3.8, "gamma_eV": 2.3, "eg_eV": 1.65, "ep_eV": 1.0, "et_eV": 1.8, "eu_eV": 0.05}


def test_cody_lorentz(x64):
    m = cody_lorentz(**CL)
    et = CL["et_eV"]
    below, above = eps2_cody_lorentz(jnp.asarray([et * (1 - 1e-9), et * (1 + 1e-9)]), **CL)
    assert float(below) == pytest.approx(float(above), rel=1e-6)
    tail = eps2_cody_lorentz(jnp.asarray([1.2, 1.3]), **CL)
    assert float(tail[1] * 1.3 / (tail[0] * 1.2)) == pytest.approx(np.exp(0.1 / 0.05), rel=1e-9)
    assert float(eps2_cody_lorentz(0.0, **CL)) == 0
    z = np.asarray(nk(m, WL))
    assert (z.imag >= 0).all() and 3 < z.real[-1] < 4.5
    # consistent with a direct principal-value integral
    fine = np.linspace(0, 400, 800001) + 1e-4
    g = fine * np.asarray(eps2_cody_lorentz(fine, **CL))
    E = 2.0
    gE = E * float(eps2_cody_lorentz(E, **CL))
    ref = 1 + 2 / np.pi * (np.trapezoid((g - gE) / (fine**2 - E**2), fine) + gE / (2 * E) * np.log((400 - E) / (400 + E)))
    assert float((nk(m, units.HC_EV_M / E) ** 2).real) == pytest.approx(ref, abs=5e-3)
    f = lambda a: jnp.sum(jnp.abs(nk(cody_lorentz_with(m, a), jnp.asarray(WL))) ** 2)  # noqa: E731
    h = 1e-4
    assert float(jax.grad(f)(70.0)) == pytest.approx(float(f(70.0 + h) - f(70.0 - h)) / (2 * h), rel=1e-6)


def cody_lorentz_with(m, a):
    import dataclasses

    return dataclasses.replace(m, a_eV=a)


# ---- mixtures --------------------------------------------------------------------------------------------------------

METAL, GLASS, LOSSY = -10 + 0.8j, 2.13 + 0j, 6 + 3j


def test_two_phase_limits_and_symmetry(precision):
    for a, b in ((METAL, GLASS), (LOSSY, GLASS), (4.0 + 0j, 1.0 + 0j)):
        np.testing.assert_allclose(ema.eps_bruggeman2(a, b, 1.0), a, rtol=precision.tol(1e-5, 1e-12))
        np.testing.assert_allclose(ema.eps_bruggeman2(a, b, 0.0), b, rtol=precision.tol(1e-5, 1e-12))
        np.testing.assert_allclose(ema.eps_bruggeman2(a, b, 0.3), ema.eps_bruggeman2(b, a, 0.7), rtol=precision.tol(1e-5, 1e-12))
    assert complex(ema.eps_bruggeman2(1.46**2, 1.0, 0.5)).real == pytest.approx(1.4955, abs=1e-4)


def test_bruggeman_continuous_and_physical(x64):
    f = np.linspace(0, 1, 2001)
    for a, b in ((METAL, GLASS), (LOSSY, GLASS), (-10 + 0j, GLASS)):
        e = np.asarray(ema.eps_bruggeman2(a, b, f))
        assert (e.imag >= -1e-12).all() and np.abs(np.diff(e)).max() < 0.35
        residual = f * (a - e) / (a + 2 * e) + (1 - f) * (b - e) / (b + 2 * e)
        np.testing.assert_allclose(np.abs(residual), 0, atol=1e-10)


def test_bounds_and_small_fractions(x64):
    f = np.linspace(0.02, 0.98, 25)
    a, b = 6.0, 1.0
    e = np.asarray(ema.eps_bruggeman2(a, b, f)).real
    assert (e <= f * a + (1 - f) * b).all() and (e >= 1 / (f / a + (1 - f) / b)).all()
    mg = np.asarray(ema.eps_maxwell_garnett(b, a, f)), np.asarray(ema.eps_maxwell_garnett(a, b, 1 - f))
    assert (e >= mg[0] - 1e-12).all() and (e <= mg[1] + 1e-12).all()
    small = np.array([1e-2, 5e-3, 2.5e-3])
    gap = np.abs(np.asarray(ema.eps_bruggeman2(a, b, small)) - np.asarray(ema.eps_maxwell_garnett(b, a, small)))
    np.testing.assert_allclose(gap[:-1] / gap[1:], 4, rtol=0.05)


def test_many_phases(x64):
    rng = np.random.default_rng(0)
    for _ in range(20):
        eps, f = rng.uniform(1, 9, 3) + 1j * rng.uniform(0, 3, 3), rng.dirichlet(np.ones(3))
        out = complex(ema.eps_bruggeman(jnp.asarray(eps), jnp.asarray(f)))
        assert abs(np.sum(f * (eps - out) / (eps + 2 * out))) < 1e-12 and out.imag >= 0
    pair = ema.eps_bruggeman(jnp.asarray([METAL, GLASS]), jnp.asarray([0.6, 0.4]))
    assert complex(pair) == pytest.approx(complex(ema.eps_bruggeman2(METAL, GLASS, 0.6)), rel=1e-10)
    g = lambda x: jnp.real(ema.eps_bruggeman(jnp.asarray([LOSSY, GLASS, 1.0 + 0j]), jnp.stack([x, 0.3, 0.7 - x])))  # noqa: E731
    h = 1e-6
    assert float(jax.grad(g)(0.4)) == pytest.approx(float(g(0.4 + h) - g(0.4 - h)) / (2 * h), rel=1e-7)
    assert float(jax.grad(jax.grad(g))(0.4)) == pytest.approx(float(jax.grad(g)(0.4 + h) - jax.grad(g)(0.4 - h)) / (2 * h), rel=1e-6)
    for rule in (ema.eps_looyenga, ema.eps_lorentz_lorentz, ema.eps_linear):
        np.testing.assert_allclose(rule(jnp.asarray([LOSSY, GLASS]), jnp.asarray([1.0, 0.0])), LOSSY, rtol=1e-12)


def test_mixture_material(x64):
    silica = Constant(jnp.asarray(1.46), jnp.asarray(0.0))
    foam = porous(silica, 0.5)
    assert complex(nk(foam, 550e-9)).real == pytest.approx(1.2229, abs=1e-4)
    d = 550e-9 / 4 / 1.2229
    s = tmmax.make_stack([1.0, foam, 1.52], [d])
    flat = tmmax.make_stack([1.0, complex(nk(foam, 550e-9)), 1.52], [d])
    np.testing.assert_allclose(tmmax.spectrum(s, WL).R, tmmax.spectrum(flat, WL).R, atol=1e-12)
    assert float(tmmax.spectrum(s, [550e-9]).R[0, 0]) == pytest.approx(7e-5, abs=3e-5)
    nested = mixture([foam, 2.0 + 0.1j], [0.5, 0.5], model="linear_eps")
    assert np.isfinite(nk(nested, WL)).all() and np.asarray(nk(mixture([1.5, 2.0], [2.0, 2.0], model="looyenga"), WL)).shape == WL.shape
    grad = jax.grad(lambda p: tmmax.spectrum(s.with_materials((s.materials[0], porous(silica, p), s.materials[2])), WL).R.sum())(0.4)
    assert np.isfinite(grad)
    for bad in ({"model": "x"}, {"model": "maxwell_garnett"}):
        with pytest.raises(ValueError):
            mixture([1.5, 2.0, 3.0], [0.2, 0.3, 0.5], **bad)
    with pytest.raises(ValueError, match="fractions"):
        mixture([1.5, 2.0], [1.0])


# ---- temperature and composition -------------------------------------------------------------------------------------


def test_thermo_optic(x64):
    base = Cauchy(a=1.45, b_um2=0.0035)
    m = thermo.ThermoOptic(base=base, dn_dT=1e-5, dk_dT=1e-7)
    np.testing.assert_array_equal(nk(m, WL), nk(base, jnp.asarray(WL)))
    np.testing.assert_allclose(nk(at_temperature(m, 393.15), WL) - nk(m, WL), 1e-3 + 1e-5j, rtol=1e-9)
    glass = thermo.SchottThermal(base=base, D0=1.86e-6, D1=1.31e-8, D2=-1.37e-11, E0=4.34e-7, E1=6.27e-10, lam_tk_um=0.170)
    t, um, n = 40.0, WL * 1e6, np.asarray(nk(base, jnp.asarray(WL))).real
    ref = (n**2 - 1) / (2 * n) * (1.86e-6 * t + 1.31e-8 * t**2 - 1.37e-11 * t**3 + (4.34e-7 * t + 6.27e-10 * t**2) / (um**2 - 0.170**2))
    np.testing.assert_allclose(np.asarray(nk(at_temperature(glass, 333.15), WL)).real - n, ref, rtol=1e-9)
    assert has_thermal_data(m) and not has_thermal_data(base)


def test_mirror_shift_with_temperature(x64):
    """d lambda / lambda = (dn/dT) / n * dT when both materials change alike."""
    hi, lo = (thermo.ThermoOptic(base=Constant(jnp.asarray(n), jnp.asarray(0.0)), dn_dT=n * 1e-5) for n in (2.3, 1.45))
    s = tmmax.make_stack([1.0, *[hi, lo] * 12, 1.52], [550e-9 / 9.2, 550e-9 / 5.8] * 12)

    def edge(T):
        f = lambda wl: float(tmmax.spectrum(at_temperature(s, T), [wl]).R[0, 0]) - 0.5  # noqa: E731
        return brentq(f, 640e-9, 660e-9, xtol=1e-16)

    assert edge(393.15) / edge(293.15) - 1 == pytest.approx(1e-3, rel=0.05)
    many = jax.vmap(lambda T: tmmax.spectrum(at_temperature(s, T), jnp.asarray(WL)).R)(jnp.asarray([293.15, 350.0]))
    assert many.shape == (2, 1, 13)
    slope = jax.grad(lambda T: tmmax.spectrum(at_temperature(s, T), [640e-9]).R.sum())(300.0)
    assert np.isfinite(slope) and float(slope) != 0


def test_temperature_dependent_sellmeier_and_series(x64):
    S, L = np.array([[10.5, 1e-4], [0.8, 0.0]]), np.array([[0.30, 1e-5], [25.0, 0.0]])
    m = thermo.TempSellmeier(S=S, L=L, temperature_K=250.0)
    um2 = (WL * 1e6 + 1) ** 2
    ref = np.sqrt(1 + sum((s[0] + s[1] * 250) * um2 / (um2 - (x[0] + x[1] * 250) ** 2) for s, x in zip(S, L)))
    np.testing.assert_allclose(nk(m, WL + 1e-6), ref, rtol=1e-12)
    tables = [Tabulated(jnp.asarray([4e-7, 6e-7, 9e-7]), jnp.asarray([n, n - 0.1, n - 0.2]), jnp.zeros(3)) for n in (3.6, 3.5)]
    series = temperature_series(tables, [400.0, 300.0])
    np.testing.assert_allclose(nk(at_temperature(series, 300.0), 6e-7), 3.4, rtol=1e-12)
    np.testing.assert_allclose(nk(at_temperature(series, 350.0), 6e-7), 3.45, rtol=1e-12)
    np.testing.assert_allclose(nk(at_temperature(series, 1000.0), 6e-7), 3.5, rtol=1e-12)
    with pytest.raises(ValueError, match="temperatures"):
        temperature_series(tables, [300.0, 300.0])


def test_phase_change(x64):
    m = thermo.PhaseChange(Constant(2.9, 0.4), Constant(2.0, 2.5), T_c_K=341.0, width_K=2.0)
    assert float(phase_fraction(341.0, 341.0, 2.0)) == 0.5
    np.testing.assert_allclose(nk(at_temperature(m, 250.0), WL), 2.9 + 0.4j, rtol=1e-9)
    np.testing.assert_allclose(nk(at_temperature(m, 450.0), WL), 2.0 + 2.5j, rtol=1e-9)
    g = jax.grad(lambda T: nk(at_temperature(m, T), 1e-6).imag)(341.0)
    assert float(g) > 0


def test_composition(x64):
    members = [Sellmeier(b=[b], c_um2=[0.02]) for b in (7.0, 9.0, 12.0)]
    s = composition_series([members[2], members[0], members[1]], [1.0, 0.0, 0.4])
    for x, m in ((0.0, members[0]), (0.4, members[1]), (1.0, members[2])):
        np.testing.assert_allclose(nk(at_composition(s, x), WL), nk(m, jnp.asarray(WL)), rtol=1e-12)
    middle = np.asarray(nk(at_composition(s, 0.2), WL)) ** 2
    np.testing.assert_allclose(
        middle, (np.asarray(nk(members[0], jnp.asarray(WL))) ** 2 + np.asarray(nk(members[1], jnp.asarray(WL))) ** 2) / 2, rtol=1e-12
    )
    assert composition_nk(s, jnp.linspace(0, 1, 5), WL).shape == (13, 5)
    assert np.isfinite(jax.grad(lambda x: nk(at_composition(s, x), 6e-7).real)(0.3))
    with pytest.raises(ValueError, match="compositions"):
        composition_series(members[:2], [0.0, 0.0])
