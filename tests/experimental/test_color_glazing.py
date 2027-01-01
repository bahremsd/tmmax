"""Descriptors, rendering, CAM16 and glazing (COL-13 to COL-15)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tmmax
from tmmax import color as c
from tmmax.experimental import color as xc
from tmmax.experimental import glazing as gz
from tmmax.io import color_tables as ct

WHITE = np.array([95.047, 100, 108.883])


@pytest.fixture(scope="module")
def colour():
    return pytest.importorskip("colour")


def test_dominant_wavelength(x64, colour):
    locus, white = xc.spectral_locus(), np.array([0.31271, 0.32902])
    xy = np.array([[0.45, 0.45], [0.2, 0.25], [0.25, 0.5], [0.4, 0.25]])
    out = xc.dominant_wavelength(xy, white, locus)
    assert out.complementary.tolist() == [False, False, False, True] and out.valid.all()
    for i in range(3):
        ref = float(colour.dominant_wavelength(xy[i], white)[0])
        assert float(out.wavelength[i]) * 1e9 == pytest.approx(ref, abs=1.0)
        assert float(out.purity_excitation[i]) == pytest.approx(float(colour.excitation_purity(xy[i], white)), abs=5e-3)
    assert float(out.wavelength[3]) * 1e9 == pytest.approx(float(colour.complementary_wavelength(xy[3], white)[0]), abs=1.0)
    pure = xc.dominant_wavelength(locus.xy[150], white, locus)
    assert float(pure.purity_excitation) == pytest.approx(1, abs=1e-6) and float(pure.wavelength) == pytest.approx(530e-9, abs=1e-11)
    assert not bool(xc.dominant_wavelength(white, white, locus).valid)


def test_cct(x64, colour):
    locus = xc.planckian_locus()
    for t in (2700.0, 4000.0, 6500.0):
        i = int(np.argmin(np.abs(np.asarray(locus.temperature) - t)))
        cct, duv = xc.cct_duv(locus.uv[i], locus)
        assert float(cct) == pytest.approx(float(locus.temperature[i]), rel=1e-6) and abs(float(duv)) < 1e-9
    uv = np.array([0.1978, 0.3122])
    cct, duv = xc.cct_duv(uv, locus)
    ref = colour.uv_to_CCT(uv, method="Ohno 2013")
    assert float(cct) == pytest.approx(ref[0], rel=2e-3) and float(duv) == pytest.approx(ref[1], abs=2e-5)


def test_whiteness_yellowness_metamerism(x64, colour):
    XYZ = np.array([92.0, 97.0, 107.0])
    W, T = xc.whiteness_cie(XYZ, WHITE)
    ref = colour.colorimetry.whiteness_CIE2004(colour.XYZ_to_xy(XYZ), XYZ[1], colour.XYZ_to_xy(WHITE))
    np.testing.assert_allclose([W, T], ref, rtol=1e-9)
    assert float(xc.whiteness_cie(WHITE, WHITE)[0]) == pytest.approx(100)
    assert float(xc.yellowness_astm_e313(XYZ)) == pytest.approx(float(colour.colorimetry.yellowness_ASTME313(XYZ)), abs=0.02)
    wl = np.arange(380, 781, 5) * 1e-9
    w = c.make_colorimetric_weights(wl, extrapolation="hold")
    base = 0.4 + 0.2 * np.sin(wl * 2e7)
    bump = np.exp(-(((wl - 540e-9) / 40e-9) ** 2)) - 0.7 * np.exp(-(((wl - 460e-9) / 30e-9) ** 2))
    null = bump - np.asarray(w.W) @ np.linalg.lstsq(np.asarray(w.W).T @ np.asarray(w.W), np.asarray(w.W).T @ bump, rcond=None)[0]
    same, other = xc.metamerism_index(base, base + 0.3 * null / np.abs(null).max(), wl)
    assert float(same) < 1e-6 < 0.5 < float(other)
    seen = xc.observer_metamerism(base, base + 0.3 * null / np.abs(null).max(), wl)
    assert float(seen[0]) < 1e-6 and float(seen[1]) > 0.1


def test_colour_rendering(x64, colour):
    wl = np.arange(360, 831, 5) * 1e-9
    d65 = xc.rendering_setup(wl)
    neutral = xc.colour_rendering_index(jnp.full(wl.size, 0.5), d65)
    assert float(neutral.Ra) == pytest.approx(100, abs=1e-9) and neutral.Ri.shape == (14,)
    for name in ("FL2", "FL7", "FL11"):
        t = xc.rendering_setup(np.arange(380, 781, 5) * 1e-9, illuminant=name)
        ours = float(xc.colour_rendering_index(jnp.ones(81), t, reference="cct").Ra)
        assert ours == pytest.approx(float(colour.colour_rendering_index(colour.SDS_ILLUMINANTS[name])), abs=0.6)
    tint = 0.3 + 0.6 * np.exp(-(((wl - 560e-9) / 80e-9) ** 2))
    f = lambda a: xc.colour_rendering_index(1 - a * (1 - tint), d65).Ra  # noqa: E731
    assert float(f(1.0)) < 95
    assert float(jax.grad(f)(0.5)) == pytest.approx(float(f(0.5 + 1e-5) - f(0.5 - 1e-5)) / 2e-5, rel=1e-6)
    with pytest.raises(ValueError, match="380"):
        xc.rendering_setup(wl[10:])


def test_cam16(precision, colour):
    XYZ = np.random.default_rng(0).uniform(5, 90, (30, 3))
    out = xc.XYZ_to_CAM16(XYZ, WHITE, L_A=64.0, Y_b=20.0)
    ref = colour.XYZ_to_CAM16(XYZ, WHITE, 64.0, 20.0, colour.VIEWING_CONDITIONS_CAM16["Average"])
    tol = precision.tol(1e-3, 1e-8)
    for name in ("J", "C", "M", "Q", "s"):
        np.testing.assert_allclose(getattr(out, name), getattr(ref, name), rtol=tol, atol=tol, err_msg=name)
    np.testing.assert_allclose(c._safe.wrap_deg(out.h - ref.h) if hasattr(c, "_safe") else (out.h - ref.h + 180) % 360 - 180, 0, atol=10 * tol)
    np.testing.assert_allclose(xc.XYZ_to_CAM16(WHITE, WHITE).J, 100, rtol=1e-5)
    assert float(xc.delta_E_CAM16UCS(XYZ[0], XYZ[0], WHITE)) == 0
    np.testing.assert_allclose(xc.delta_E_CAM16UCS(XYZ[0], XYZ[1], WHITE), xc.delta_E_CAM16UCS(3 * XYZ[0], 3 * XYZ[1], 3 * WHITE), rtol=1e-4)
    assert np.isfinite(jax.grad(lambda x: xc.delta_E_CAM16UCS(x, jnp.zeros(3), WHITE))(jnp.zeros(3))).all()


def _window(panes, k=2e-7):
    glass = 1.52 + 1j * k
    media, d, flags = [1.0, 0.1 + 4j], [8e-9], [False]
    glasses = []
    for i in range(panes):
        if i:
            media.append(1.0)
            d.append(16e-3)
            flags.append(True)
        glasses.append(len(d))
        media.append(glass)
        d.append(4e-3)
        flags.append(True)
    return tmmax.make_stack([*media, 1.0], d, incoherent=flags), tuple(glasses)


@pytest.mark.parametrize("panes", [1, 2, 3])
def test_glazing(precision, panes):
    s, glasses = _window(panes)
    setup = gz.glazing_setup(step=20e-9)
    out = gz.glazing_report(s, setup, pane_layers=glasses, angles=(0.0, 1.0), h_gap=None if panes == 1 else jnp.full(panes - 1, 1.5))
    np.testing.assert_allclose(out.tau_e + out.rho_e_front + out.alpha_e, 1, atol=precision.tol(2e-5, 1e-10))
    assert out.alpha_pane.shape == (2, panes) and out.Lab_T.shape == (2, 3)
    if panes == 1:
        np.testing.assert_allclose(out.g_value, out.tau_e + out.alpha_e * 8.0 / 31.0, rtol=1e-6)
    f = gz.inward_fractions(setup, 8.0, jnp.full(panes - 1, 1.5), panes)
    assert ((f > 0) & (f < 1)).all() and (jnp.diff(f) > 0).all()
    np.testing.assert_allclose(gz.inward_fractions(setup, 8.0, jnp.full(panes - 1, 1e9), panes), 8 / 31, rtol=1e-5)


def test_glazing_rules(x64):
    s, glasses = _window(2)
    setup = gz.glazing_setup(step=20e-9)
    with pytest.raises(ValueError, match="h_gap"):
        gz.glazing_report(s, setup, pane_layers=glasses)
    with pytest.raises(ValueError, match="panes need"):
        gz.glazing_report(s, setup, pane_layers=glasses[:1])
    with pytest.raises(ValueError, match="thick"):
        gz.glazing_report(s, setup, pane_layers=(0,))
    twin = tmmax.make_stack([1.0, 1.52, 1.0, 1.52, 1.0], [4e-3, 16e-3, 4e-3], incoherent=[True] * 3)
    out = gz.glazing_report(twin, setup, pane_layers=(0, 2), h_gap=2.0)
    np.testing.assert_allclose(out.Lab_front, out.Lab_back, atol=1e-9)
    named = tmmax.make_stack(["Air", "SiO2", "Air"], [4e-3], incoherent=[True])
    assert any("no data" in m for m in gz.check_glazing_range(named, setup)) or gz.check_glazing_range(named, setup) == []
    assert ct.load_test_colours().values.shape[1] == 14
