"""Surface plasmon resonance (MODE-01) and the root helpers."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tmm as byrnes

import tmmax
from tmmax import plasmonics as spr
from tmmax import roots
from tmmax.materials import Constant

GOLD, WATER, GLASS, WL = 0.18344 + 3.4332j, 1.333, 1.515, 633e-9


def sensor(d=50e-9, **kw):
    s = tmmax.make_stack([GLASS, GOLD, WATER], [d])
    return spr.make_sensor(s, **(kw or {"wavelength": WL}))


def test_roots(x64):
    f = lambda x, p: x**3 - p
    assert float(roots.newton_scan(f, 1.0, 8.0)) == pytest.approx(2)
    assert float(roots.bisect_scan(f, 0.0, 5.0, 8.0)) == pytest.approx(2, abs=1e-12)
    assert np.isnan(roots.bisect_scan(f, 3.0, 5.0, 8.0))
    z = roots.newton_scan(lambda z, p: z**2 + p, jnp.asarray(0.3 + 0.9j), 4.0)
    assert complex(z) == pytest.approx(2j)
    solve = lambda p: roots.root_implicit(f, roots.newton_scan, 1.5, p)
    assert float(solve(8.0)) == pytest.approx(2) and float(jax.grad(solve)(8.0)) == pytest.approx(1 / 12)
    assert float(jax.vmap(solve)(jnp.array([1.0, 27.0]))[1]) == pytest.approx(3)


def test_reflectance_against_byrnes(precision):
    x = np.deg2rad([40.0, 65.0, 72.0, 80.0])
    ref = [byrnes.coh_tmm("p", [GLASS, GOLD, WATER], [np.inf, 50e-9, np.inf], t, WL)["R"] for t in x]
    np.testing.assert_allclose(spr.reflectance(x, sensor()), ref, atol=precision.tol(2e-5, 1e-11))


def test_dip_of_a_gold_film(x64):
    x = spr.find_resonance(np.deg2rad(72.0), sensor())
    grid = np.deg2rad(np.linspace(70, 75, 50001))
    ref = np.array([byrnes.coh_tmm("p", [GLASS, GOLD, WATER], [np.inf, 50e-9, np.inf], t, WL)["R"] for t in grid[::50]])
    assert float(x) == pytest.approx(grid[::50][ref.argmin()], abs=1e-4)
    assert np.rad2deg(float(x)) == pytest.approx(72.259, abs=2e-3)
    S = spr.resonance_sensitivity(x, sensor())
    assert np.rad2deg(float(S)) == pytest.approx(147.35, abs=0.05)
    by_grad = jax.grad(lambda n: spr.find_resonance(np.deg2rad(72.0), sensor(), n))(0.0)
    h = 1e-5
    fd = float(spr.find_resonance(x, sensor(), h) - spr.find_resonance(x, sensor(), -h)) / (2 * h)
    assert float(S) == pytest.approx(float(by_grad), rel=1e-9) and float(S) == pytest.approx(fd, rel=1e-6)
    m = spr.resonance_metrics(x, sensor(), bracket=np.deg2rad([60.0, 89.5]))
    assert float(m.R_min) == pytest.approx(0.0102, abs=2e-4) and np.rad2deg(float(m.fwhm)) == pytest.approx(5.8, abs=0.6)
    fine = np.deg2rad(np.linspace(60, 89.5, 20001))
    R = np.asarray(spr.reflectance(fine, sensor()))
    below = fine[R < (float(m.R_min) + float(m.R_ref)) / 2]
    assert float(m.fwhm) == pytest.approx(below.max() - below.min(), abs=2e-4)
    assert float(spr.figure_of_merit(S, m.fwhm)) == pytest.approx(float(S / m.fwhm))
    assert float(spr.resonance_metrics(x, sensor(), bracket=np.deg2rad([60.0, 89.5]), R_ref="one").R_ref) == 1


def test_gradient_with_respect_to_the_film(x64):
    s = sensor()

    def dip(p):
        d, n, k = p
        stack = s.stack.with_thickness(d[None] * 1e-9).with_materials([s.stack.materials[0], Constant(n, k), s.stack.materials[2]])
        return spr.find_resonance(np.deg2rad(72.0), spr.make_sensor(stack, wavelength=WL))

    p = jnp.array([50.0, GOLD.real, GOLD.imag])
    g = jax.grad(dip)(p)
    for i in range(3):
        assert float(g[i]) == pytest.approx(float(dip(p.at[i].add(1e-5)) - dip(p.at[i].add(-1e-5))) / 2e-5, rel=1e-5)


def test_wavelength_scan_and_slopes(x64):
    s = tmmax.make_stack(["NBK7_Schott", "Au_Olmon2012_evap", 1.33], [45e-9])
    sens = spr.make_sensor(s, angle=np.deg2rad(70.0))
    wl = np.linspace(550e-9, 900e-9, 701)
    R = np.asarray(spr.reflectance(wl, sens))
    x = spr.find_resonance(wl[R.argmin()], sens)
    assert abs(float(x) - wl[R.argmin()]) < 2e-9
    assert float(spr.resonance_sensitivity(x, sens)) > 1e-6  # more than 1000 nm / RIU
    a = sensor()
    h = 1e-6
    for x in (1.2, 1.3):
        fd = float(spr.reflectance(x, a, h) - spr.reflectance(x, a, -h)) / (2 * h)
        assert float(spr.intensity_sensitivity(x, a)) == pytest.approx(fd, rel=1e-6)
        assert np.isfinite(spr.phase_sensitivity(x, a))
    with pytest.raises(ValueError, match="either"):
        spr.make_sensor(s)


def test_thick_film_and_plasmon_index(x64):
    n = spr.spp_index(GOLD, WATER)
    assert complex(n) == pytest.approx(np.sqrt(GOLD**2 * WATER**2 / (GOLD**2 + WATER**2)))
    angle = float(spr.spr_matching_angle(GOLD, WATER, GLASS))
    assert np.rad2deg(angle) == pytest.approx(72.54, abs=0.05)
    dips = [float(spr.find_resonance(angle, sensor(d))) for d in (50e-9, 65e-9, 80e-9)]
    assert abs(dips[2] - angle) < abs(dips[0] - angle)


def test_prism(precision):
    ext = np.deg2rad(np.linspace(-30, 30, 7))
    inside = spr.prism_internal_angle(ext, GLASS)
    np.testing.assert_allclose(spr.prism_external_angle(inside, GLASS), ext, atol=precision.tol(1e-6, 1e-14))
    assert float(spr.prism_internal_angle(0.0, GLASS)) == pytest.approx(np.pi / 4)
    assert np.isnan(spr.prism_external_angle(1.55, GLASS))
    for pol in "sp":
        R = byrnes.coh_tmm(pol, [1, GLASS], [np.inf, np.inf], 0.3, WL)["R"]
        assert float(spr.facet_transmittance(0.3, GLASS, polarization=pol)) == pytest.approx(1 - R, abs=1e-6)
