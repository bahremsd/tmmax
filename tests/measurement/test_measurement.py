"""Cone, slit, polarization, combined measurement and partial coherence (MEAS-01 to 04, INC-04)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tmmax
from tmmax import measurement as ms
from tmmax.measurement.quadrature import unit_nodes

WL = np.linspace(540e-9, 560e-9, 5)
STACK = [1.0, 2.3, 1.46, 2.3, 1.46, 1.46, 2.3, 1.46, 2.3, 1.52]
D = [60e-9, 94e-9, 60e-9, 94e-9, 94e-9, 60e-9, 94e-9, 60e-9]


def _filter():
    return tmmax.make_stack(STACK, D)


def _brute_cone(stack, wl, half, tilt, weighting, linear=None, n=400):
    """Midpoint rule over the full cone with explicit vectors."""
    th = (np.arange(n) + 0.5) / n * half
    ph = (np.arange(64) + 0.5) / 64 * 2 * np.pi
    t, p = (x.ravel() for x in np.meshgrid(th, ph, indexing="ij"))
    w = np.sin(t) * (np.cos(t) if weighting == "projected" else 1)
    axis, u, v = np.array([np.sin(tilt), 0, np.cos(tilt)]), np.array([np.cos(tilt), 0, -np.sin(tilt)]), np.array([0, 1.0, 0])
    k = np.cos(t)[:, None] * axis + np.sin(t)[:, None] * (np.cos(p)[:, None] * u + np.sin(p)[:, None] * v)
    ws = np.full(t.size, 0.5)
    if linear is not None:
        s = np.cross(k, [0, 0, 1.0])
        s /= np.linalg.norm(s, axis=1, keepdims=True)
        e0 = np.sin(linear) * u + np.cos(linear) * v
        e = e0 - (k @ e0)[:, None] * k
        ws = (e * s).sum(1) ** 2 / (e * e).sum(1)
    pair = tmmax.spectrum(stack, [wl], xi=np.hypot(k[:, 0], k[:, 1]), polarization="both")
    T = ws * pair.s.T[:, 0] + (1 - ws) * pair.p.T[:, 0]
    return float((w * T).sum() / w.sum())


@pytest.mark.parametrize("weighting", ["projected", "solid_angle"])
@pytest.mark.parametrize("tilt, linear", [(0.0, None), (0.4, None), (0.4, 0.0), (0.4, 0.6), (0.0, 0.3)])
def test_cone_vs_brute_force(x64, weighting, tilt, linear):
    pol = {} if linear is None else {"polarization": "linear", "pol_azimuth": linear}
    quad = ms.cone_quadrature(0.25, tilt=tilt, weighting=weighting, n_theta=20, n_phi=20, **pol)
    assert float(quad.w_s.sum() + quad.w_p.sum()) == pytest.approx(1, abs=1e-12)
    s = _filter()
    assert float(ms.cone_average(s, [550e-9], quad)[0]) == pytest.approx(_brute_cone(s, 550e-9, 0.25, tilt, weighting, linear), abs=2e-5)


def test_cone_limits_and_conventions(x64):
    s = _filter()
    tiny = ms.cone_average(s, WL, ms.cone_quadrature(1e-4))
    np.testing.assert_allclose(tiny, tmmax.spectrum(s, WL).T[0], atol=1e-7)
    centre = lambda half: float(ms.cone_average(s, [550e-9], ms.cone_quadrature(half))[0])  # noqa: E731
    assert centre(0.05) > centre(0.2) > centre(0.4)
    part = ms.cone_quadrature(0.3, collection_half_angle=0.15)
    assert float(part.w_s.sum() + part.w_p.sum()) == pytest.approx((np.sin(0.15) / np.sin(0.3)) ** 2)
    glass = ms.cone_quadrature(0.3, medium_index=1.5)
    air = ms.cone_quadrature(0.3, medium_index=1.5, cone_in="air")
    np.testing.assert_allclose(glass.xi, 1.5 * air.xi)
    assert ms.half_angle_from_fnumber(2.0) == pytest.approx(np.arctan(0.25))
    assert ms.half_angle_from_fnumber(2.0, convention="na") == pytest.approx(np.arcsin(0.25))
    np.testing.assert_allclose(ms.quad_angles(ms.cone_quadrature(0.3)).max() < 0.3, True)
    with pytest.raises(ValueError, match="below the sample"):
        ms.cone_quadrature(0.8, tilt=1.0)
    A = ms.cone_average(tmmax.make_stack([1, 2 + 0.1j, 1.5], [1e-7]), WL, part, quantity="A")
    assert (A > 0).all() and (A < 0.5).all()


def test_diffuse_light_on_a_bare_dielectric(x64):
    """Hemispherical reflectance of n = 1.5 from Duntley's closed form (0.0918)."""
    out = ms.cone_average(tmmax.make_stack([1.0, 1.5], []), [5e-7], ms.diffuse_quadrature(64), quantity="R")
    n = 1.5
    ref = (
        0.5
        + (n - 1) * (3 * n + 1) / (6 * (n + 1) ** 2)
        + n**2 * (n**2 - 1) ** 2 / (n**2 + 1) ** 3 * np.log((n - 1) / (n + 1))
        - 2 * n**3 * (n**2 + 2 * n - 1) / ((n**2 + 1) * (n**4 - 1))
        + 8 * n**4 * (n**4 + 1) / ((n**2 + 1) * (n**4 - 1) ** 2) * np.log(n)
    )
    assert float(out[0]) == pytest.approx(ref, abs=2e-5)


def test_gaussian_beam(x64):
    quad = ms.gaussian_beam_quadrature(5e-6, 550e-9)
    spread = 550e-9 / (np.pi * 5e-6)
    w = np.asarray(quad.w_s + quad.w_p)
    assert np.sqrt((w * np.asarray(quad.xi) ** 2).sum()) == pytest.approx(spread / np.sqrt(2), rel=2e-3)
    wide = ms.cone_average(_filter(), [550e-9], ms.gaussian_beam_quadrature(1e-3, 550e-9))
    np.testing.assert_allclose(wide, tmmax.spectrum(_filter(), [550e-9]).T[0], atol=1e-7)


@pytest.mark.parametrize("shape, m2", [("triangle", 1 / 6), ("rectangle", 1 / 12), ("gaussian", 1 / (8 * np.log(2)))])
def test_slit_moments_and_average(x64, shape, m2):
    q = ms.slit_quadrature(2e-9, shape=shape)
    x, w = np.asarray(q.offsets) / 2e-9, np.asarray(q.weights)
    assert w.sum() == pytest.approx(1) and (w * x).sum() == pytest.approx(0, abs=1e-12)
    assert (w * x**2).sum() == pytest.approx(m2, rel=1e-9)
    wl = np.array([500e-9, 510e-9])
    linear = ms.bandwidth_average(lambda x: jnp.stack([x, 2 * x]), wl, q)
    np.testing.assert_allclose(linear, [wl, 2 * wl], rtol=1e-12)


def test_wavenumber_slit(x64):
    q = ms.slit_quadrature(1e4, space="wavenumber", shape="rectangle", n=3)
    wl = np.array([10e-6])
    np.testing.assert_allclose(1 / ms.expand_wavelengths(wl, q), 1e5 + np.asarray(q.offsets), rtol=1e-12)


def test_wide_slit_on_thick_glass_is_incoherent(x64):
    layers, d = [1.0, 1.5, 1.0], [100e-6]
    quad = ms.slit_quadrature(20e-9, shape="triangle", n=400)
    coherent = ms.bandwidth_average(lambda x: tmmax.spectrum(tmmax.make_stack(layers, d), x).T[0], [600e-9], quad)
    inc = tmmax.spectrum(tmmax.make_stack(layers, d, incoherent=[1]), [600e-9]).T[0]
    np.testing.assert_allclose(coherent, inc, atol=2e-4)


def test_polarization_mixing(precision):
    s, p = jnp.asarray([0.2]), jnp.asarray([0.6])
    f = lambda **kw: float(ms.partially_polarized(s, p, **kw)[0])  # noqa: E731
    assert f(degree=1.0, azimuth=0.0) == pytest.approx(0.2) and f(degree=1.0, azimuth=np.pi / 2) == pytest.approx(0.6)
    assert f(degree=1.0, azimuth=np.pi / 4) == pytest.approx(0.4) == f(degree=0.0, azimuth=0.3)
    assert f(degree=0.0, azimuth=0.0, sensitivity=(3.0, 1.0)) == pytest.approx((3 * 0.2 + 0.6) / 4)
    np.testing.assert_allclose(ms.polarization_weights(stokes=[2.0, 1.0, 0.3, 0.1]), [0.75, 0.25])
    assert float(ms.degree_from_ratio(3.0, 1.0)) == 0.5
    pair = tmmax.spectrum(_filter(), WL, [0.5], polarization="both")
    mixed = ms.mix_polpair(pair, ms.polarization_weights(degree=0.5))
    np.testing.assert_allclose(mixed.R, 0.75 * pair.s.R + 0.25 * pair.p.R, atol=1e-6)
    assert mixed.r is None
    np.testing.assert_allclose(ms.unpolarized(s, p), 0.4)


def test_measure_combines_the_effects(x64):
    s = _filter()
    cone, slit = ms.cone_quadrature(0.2, n_theta=8), ms.slit_quadrature(3e-9, n=5)
    both = ms.measure(ms.stack_forward, s, WL, ms.Measurement(cone=cone, bandwidth=slit))
    step = ms.bandwidth_average(lambda x: ms.cone_average(s, x, cone), WL, slit)
    np.testing.assert_allclose(both, step, rtol=1e-12)
    np.testing.assert_allclose(ms.measure(ms.stack_forward, s, WL, ms.collimated()), tmmax.spectrum(s, WL).T[0], rtol=1e-12)
    tilted = ms.collimated(0.5, polarization=ms.PolarizationState(1.0, np.pi / 2))
    np.testing.assert_allclose(
        ms.measure(ms.stack_forward, s, WL, tilted, quantity="R"), tmmax.spectrum(s, WL, [0.5], polarization="p").R[0], rtol=1e-9
    )
    assert ms.measurement_cost(ms.Measurement(cone=cone, bandwidth=slit), 5) == 2 * 8 * 10 * 5
    with pytest.raises(ValueError, match="own polarization"):
        ms.check_measurement(ms.Measurement(cone=cone, polarization=ms.PolarizationState()))
    ms.check_measurement(ms.spectrophotometer(sbw=2e-9, half_angle=0.05))


def test_presets_and_thick_substrate(x64):
    s = tmmax.make_stack([1, 2.1, 1.5, 1], [90e-9, 1e-3], incoherent=[0, 1])
    one = ms.measure(ms.stack_forward, s, WL, ms.Measurement(substrate_orders=1), quantity="R")
    np.testing.assert_allclose(one, tmmax.thick_substrate(s, WL, n_orders=1).R[0], rtol=1e-12)
    assert (ms.measure(ms.stack_forward, s, WL, ms.sphere_d8(specular="excluded"), quantity="R") == 0).all()
    d8 = ms.measure(ms.stack_forward, s, WL, ms.sphere_d8(), quantity="R")
    np.testing.assert_allclose(d8, tmmax.spectrum(s, WL, [np.deg2rad(8)], polarization="u").R[0], rtol=1e-12)
    for m in (ms.microscope(0.5), ms.camera_cone(0.2, 4.0), ms.hemispherical(), ms.spectrophotometer(sbw=1e-9)):
        ms.check_measurement(m)
        assert np.isfinite(ms.measure(ms.stack_forward, s, WL, m)).all()


def test_gradient_through_the_measurement(x64):
    s = _filter()
    m = ms.Measurement(cone=ms.cone_quadrature(0.2, n_theta=6), bandwidth=ms.slit_quadrature(3e-9, n=4))
    f = lambda d: ms.measure(ms.stack_forward, s.with_thickness(d), WL, m).sum()  # noqa: E731
    g = jax.grad(f)(s.thickness)
    h = 1e-13
    assert g[2] == pytest.approx((f(s.thickness.at[2].add(h)) - f(s.thickness.at[2].add(-h))) / (2 * h), rel=1e-4)


def test_phase_average_limits(x64):
    layers, d = [1, 2.1, 1.5, 2.4, 1.0], [80e-9, 50e-6, 60e-9]
    s = tmmax.make_stack(layers, d)
    wl, th = [600e-9, 610e-9], [0.0, 0.6]
    full = ms.phase_averaged_spectrum(s, wl, th, polarization="both", partial=(ms.PartialSpec(1, 32, "periodic"),), spread=0.0)
    inc = tmmax.spectrum(tmmax.make_stack(layers, d, incoherent=[0, 1, 0]), wl, th, polarization="both")
    np.testing.assert_allclose(full.p.R, inc.p.R, atol=1e-12)
    np.testing.assert_allclose(full.s.T, inc.s.T, atol=1e-12)
    none = ms.phase_averaged_spectrum(s, wl, th, partial=(ms.PartialSpec(1),), spread=0.0)
    np.testing.assert_allclose(none.R, tmmax.spectrum(s, wl, th).R, atol=1e-13)
    assert none.r is None
    n = ms.suggest_n_nodes(0.05)
    assert 4 <= n <= 8 and ms.suggest_n_nodes(0.9) > 100


def test_gaussian_phase_spread_reduces_the_contrast(x64):
    s = tmmax.make_stack([1, 1.5, 1], [20e-6])
    sigma = float(ms.spread_from_bandwidth(600e-9, 0.5e-9, 1.5, 20e-6))
    wl = np.linspace(598e-9, 602e-9, 81)
    f = lambda sp: ms.phase_averaged_spectrum(s, wl, partial=(ms.PartialSpec(0, 24, "gaussian"),), spread=sp).T[0]  # noqa: E731
    contrast = np.ptp(f(sigma)) / np.ptp(f(0.0))
    assert contrast == pytest.approx(np.exp(-(sigma**2) / 2), rel=0.03)
    line = ms.bandwidth_average(lambda x: tmmax.spectrum(s, x).T[0], wl, ms.slit_quadrature(0.5e-9, shape="gaussian", n=24))
    np.testing.assert_allclose(f(sigma), line, atol=1e-3)
    assert float(ms.spread_from_roughness(600e-9, 1.5, 10e-9)) == pytest.approx(4 * np.pi * 1.5 / 60)
    assert np.isfinite(jax.grad(lambda x: f(x).sum())(0.3))


def test_unit_nodes(x64):
    for shape in ("gaussian", "uniform"):
        x, w = unit_nodes(7, shape)
        assert w.sum() == pytest.approx(1) and (w * x * x).sum() == pytest.approx(1)
