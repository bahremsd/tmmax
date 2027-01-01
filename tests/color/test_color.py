"""Colour against published values, colour-science and Byrnes (COL-01 to COL-10, COL-12)."""

import hashlib
import importlib.resources
import json
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tmm

import tmmax
from tmmax import color as c
from tmmax import manufacturing as mf
from tmmax.io import color_tables as ct
from tmmax.optim import objective, required_outputs

SHARMA = json.loads((Path(__file__).parent / "sharma2005.json").read_text())
WL = np.arange(380, 781, 5) * 1e-9


@pytest.fixture(scope="module")
def colour():
    return pytest.importorskip("colour")


def smooth(n=1, seed=0, wl=WL):
    """Smooth random spectra between 0 and 1."""
    rng = np.random.default_rng(seed)
    x = (wl - 380e-9) / 400e-9
    y = sum(rng.normal(size=(n, 1)) / (k + 1) * np.cos(np.pi * k * x + rng.uniform(0, 6, (n, 1))) for k in range(6))
    return 1 / (1 + np.exp(-y))


# ---- tables ----------------------------------------------------------------------------------------------------------


def test_provenance():
    folder = importlib.resources.files("tmmax").joinpath("color", "data")
    entries = ct.table_provenance()
    assert {p.name for p in folder.iterdir() if p.name.endswith(".csv")} == {f"{n}.csv" for n in entries}
    for name, e in entries.items():
        raw = folder.joinpath(f"{name}.csv").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == e["sha256"]
        table = np.loadtxt(raw.decode().splitlines(), delimiter=",", skiprows=1)
        assert raw.decode().splitlines()[0].split(",") == e["columns"]
        assert [table[0, 0], table[-1, 0]] == e["range_nm"] and (np.diff(table[:, 0]) == e["step_nm"]).all()
        assert np.isfinite(table).all()


def test_loaders(colour):
    assert ct.load_observer() is ct.load_observer()
    with pytest.raises(ValueError):
        ct.load_observer().values[0] = 1
    with pytest.raises(KeyError, match="CIE1964_10"):
        ct.load_observer("CIE")
    np.testing.assert_array_equal(ct.load_illuminant("FL11").values, colour.SDS_ILLUMINANTS["FL11"].values)
    assert ct.available_tables()["illuminant"][0] == "A" and ct.load_illuminant("E").values.min() == 100
    assert ct.load_luminous_efficiency("scotopic").wavelength[0] == pytest.approx(380e-9)
    code = "import numpy as np; np.loadtxt = None; import tmmax.color, tmmax.io.color_tables"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_illuminant_formulas(x64, colour):
    a = ct.load_illuminant("A")
    np.testing.assert_allclose(c.planck_illuminant(a.wavelength, 2848.0, c2=1.435e-2), a.values, rtol=2e-5)
    d = c.daylight_illuminant(6504, ct.load_illuminant("D65").wavelength)
    np.testing.assert_allclose(d.values, ct.load_illuminant("D65").values, atol=0.15)
    b = ct.load_daylight_basis()
    np.testing.assert_allclose(c.daylight_spd(6504.0, d.wavelength, (b.wavelength, b.values)), d.values, rtol=1e-10)
    xy = c.daylight_chromaticity(jnp.asarray([5003.0, 6504.0]))
    np.testing.assert_allclose(xy, [[0.3457, 0.3585], [0.3127, 0.3290]], atol=2e-4)
    assert np.isfinite(jax.grad(lambda t: c.planck_illuminant(450e-9, t))(5000.0))
    with pytest.raises(ValueError, match="4000 K"):
        c.daylight_illuminant(3000)
    with pytest.raises(ValueError, match="ascending"):
        c.illuminant_from_arrays([500, 400], [1, 1])


# ---- XYZ --------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("light", "white"),
    [
        ("D65", (95.047, 100, 108.883)),
        ("D50", (96.424, 100, 82.513)),
        ("A", (109.849, 100, 35.591)),
    ],
)
def test_white_points(precision, light, white):
    w = c.make_colorimetric_weights(WL, extrapolation="hold", illuminant=light)
    np.testing.assert_allclose(w.white_XYZ, white, atol=3e-3)
    np.testing.assert_allclose(c.spectrum_to_XYZ(jnp.ones(WL.size), w), w.white_XYZ, rtol=precision.tol(1e-6, 1e-12))


def test_xyz_against_colour_science(precision, colour):
    """Same 1 nm sums: our weights on a 1 nm grid reproduce sd_to_XYZ_integration."""
    wl = np.arange(360, 831) * 1e-9
    R = smooth(5, wl=wl)
    w = c.make_colorimetric_weights(wl, extrapolation="hold")
    shape = colour.SpectralShape(360, 830, 1)
    cmfs = colour.MSDS_CMFS["CIE 1931 2 Degree Standard Observer"].copy().align(shape)
    lamp = colour.SDS_ILLUMINANTS["D65"].copy().align(shape, interpolator=colour.LinearInterpolator)
    for row in R:
        ref = colour.sd_to_XYZ(colour.SpectralDistribution(row, np.arange(360.0, 831.0)), cmfs, lamp, method="Integration")
        np.testing.assert_allclose(c.spectrum_to_XYZ(row, w), ref, atol=2e-3)


def test_weights_are_exact_for_straight_lines(x64):
    grid = np.sort(np.random.default_rng(1).uniform(400e-9, 700e-9, 30))
    line = lambda wl: 0.2 + (wl - 400e-9) * 1e6  # noqa: E731
    w = c.make_colorimetric_weights(grid, extrapolation="linear")
    fine = np.linspace(360e-9, 830e-9, 470 * 40 + 1)
    obs, light = ct.load_observer(), ct.load_illuminant()
    g = np.interp(fine, obs.wavelength, np.interp(obs.wavelength, light.wavelength, light.values) * obs.values[:, 1])
    ref = 100 * np.trapezoid(g * line(fine), fine) / np.trapezoid(g, fine)
    assert float(c.spectrum_to_XYZ(line(grid), w)[1]) == pytest.approx(ref, rel=1e-6)
    zero, hold = (c.make_colorimetric_weights(grid, extrapolation=e) for e in ("zero", "hold"))
    assert float(zero.W[:, 1].sum()) < 100 < float(hold.W[:, 1].sum()) + 1e-9
    with pytest.raises(ValueError, match="extrapolation"):
        c.make_colorimetric_weights(grid, extrapolation="cubic")


def test_emission(x64):
    lamp = ct.load_illuminant("D65")
    XYZ = c.emission_to_XYZ(lamp.values, lamp.wavelength)
    np.testing.assert_allclose(c.XYZ_to_xyY(XYZ)[:2], (0.31273, 0.32902), atol=1e-4)
    line = np.zeros(401)
    line[175] = 1e9  # 1 W/m^2 in a 1 nm triangle at 555 nm
    lm = c.emission_to_XYZ(line, np.arange(380, 781) * 1e-9, absolute=True)[1]
    assert float(lm) == pytest.approx(683, rel=2e-3)


# ---- Lab, differences, RGB -------------------------------------------------------------------------------------------


def test_spaces_round_trip_and_oracle(precision, colour):
    rng = np.random.default_rng(0)
    XYZ, white = rng.uniform(0, 100, (200, 3)), np.array([95.047, 100, 108.883])
    XYZ[:20] *= 1e-3
    tol = precision.tol(2e-3, 1e-9)
    Lab = c.XYZ_to_Lab(XYZ, white)
    xy = white[:2] / white.sum()
    np.testing.assert_allclose(Lab, colour.XYZ_to_Lab(XYZ / 100, xy), atol=tol)
    np.testing.assert_allclose(c.XYZ_to_Luv(XYZ, white), colour.XYZ_to_Luv(XYZ / 100, xy), atol=5 * tol)
    np.testing.assert_allclose(c.Lab_to_XYZ(Lab, white), XYZ, atol=tol)
    np.testing.assert_allclose(c.LCh_to_Lab(c.Lab_to_LCh(Lab)), Lab, atol=tol)
    np.testing.assert_allclose(c.xyY_to_XYZ(c.XYZ_to_xyY(XYZ)), XYZ, atol=tol)
    hue = c.Lab_to_LCh(jnp.asarray([[50.0, 10.0, -1e-12], [50.0, 0.0, 0.0], [50.0, -5.0, 0.0]]))[:, 2]
    assert (hue >= 0).all() and (hue < 360).all() and float(hue[2]) == pytest.approx(180)
    black = c.XYZ_to_xyY(jnp.zeros(3))
    assert np.isfinite(black).all() and np.isfinite(jax.jacfwd(c.XYZ_to_xyY)(jnp.zeros(3))).all()


def test_ciede2000_published_pairs(precision):
    a, b, ref = (np.array(SHARMA[k]) for k in ("Lab1", "Lab2", "dE00"))
    np.testing.assert_allclose(c.delta_E2000(a, b), ref, atol=precision.tol(1e-3, 1e-4))
    np.testing.assert_allclose(c.delta_E2000(b, a), ref, atol=precision.tol(1e-3, 1e-4))


def test_differences_against_colour_science(precision, colour):
    rng = np.random.default_rng(3)
    a, b = (rng.uniform([0, -90, -90], [100, 90, 90], (2000, 3)) for _ in range(2))
    for ours, method, kw in (
        (c.delta_E76, "CIE 1976", {}),
        (c.delta_E94, "CIE 1994", {}),
        (c.delta_E2000, "CIE 2000", {}),
        (c.delta_E_CMC, "CMC", {}),
    ):
        ref = colour.delta_E(a, b, method=method, **kw)
        np.testing.assert_allclose(ours(a, b), ref, rtol=precision.tol(2e-4, 1e-9), atol=1e-9, err_msg=method)
    textiles = colour.delta_E(a, b, method="CIE 1994", textiles=True)
    np.testing.assert_allclose(c.delta_E94(a, b, application="textiles"), textiles, rtol=precision.tol(2e-4, 1e-9))


def test_difference_gradients(x64):
    for x in ([50.0, 20.0, -30.0], [50.0, 0.0, 0.0], [0.0, 0.0, 0.0]):
        x = jnp.asarray(x)
        for f in (c.delta_E2000, c.delta_E94, c.delta_E_CMC, c.delta_E76):
            assert np.isfinite(jax.grad(f)(x, x)).all()
        assert not np.asarray(jax.grad(c.delta_E2000_squared)(x, x)).any()
    a, b = jnp.asarray([50.0, 20.0, 30.0]), jnp.asarray([55.0, 15.0, 40.0])
    g = jax.grad(c.delta_E2000)(a, b)
    for i in range(3):
        e = jnp.zeros(3).at[i].set(1e-5)
        assert float(g[i]) == pytest.approx(float(c.delta_E2000(a + e, b) - c.delta_E2000(a - e, b)) / 2e-5, rel=1e-6)


def test_rgb(precision, colour):
    white = np.array([0.3127 / 0.3290, 1.0, (1 - 0.3127 - 0.3290) / 0.3290]) * 100
    out = c.XYZ_to_RGB(white, adaptation=None)
    np.testing.assert_allclose(out.rgb, 1, atol=precision.tol(1e-6, 1e-12))
    rng = np.random.default_rng(0)
    rgb = rng.uniform(0.02, 0.98, (100, 3))
    for space in ("sRGB", "Display P3", "Adobe RGB", "Rec. 2020"):
        XYZ = c.RGB_to_XYZ(rgb, space=space)
        back = c.XYZ_to_RGB(XYZ, space=space, adaptation=None)
        assert back.in_gamut.all()
        np.testing.assert_allclose(back.rgb, rgb, atol=precision.tol(1e-5, 1e-12))
    ref = colour.XYZ_to_sRGB(c.RGB_to_XYZ(rgb) / 100, illuminant=np.array([0.3127, 0.3290]), chromatic_adaptation_transform=None)
    np.testing.assert_allclose(rgb, ref, atol=2e-3)  # colour uses the rounded IEC matrix
    M = c.adaptation_matrix([109.85, 100, 35.58], [95.04, 100, 108.88])
    np.testing.assert_allclose(M @ np.array([109.85, 100, 35.58]), [95.04, 100, 108.88], rtol=precision.tol(1e-5, 1e-12))
    ours = c.chromatic_adaptation(rgb * 100, [109.85, 100, 35.58], [95.04, 100, 108.88])
    theirs = colour.adaptation.chromatic_adaptation_VonKries(rgb * 100, [109.85, 100, 35.58], [95.04, 100, 108.88], transform="Bradford")
    np.testing.assert_allclose(ours, theirs, rtol=precision.tol(1e-4, 1e-9))
    with pytest.raises(TypeError, match="source_white"):
        c.XYZ_to_RGB(white)


def test_gamut(x64):
    cyan = c.xyY_to_XYZ(jnp.asarray([0.08, 0.35, 40.0]))
    results = {g: c.XYZ_to_RGB(cyan, adaptation=None, gamut=g) for g in ("desaturate", "clip", "scale", "none")}
    assert not any(bool(r.in_gamut) for r in results.values())
    for g in ("desaturate", "clip", "scale"):
        assert float(results[g].rgb.min()) >= 0 and float(results[g].rgb.max()) <= 1
    assert float(c.RGB_to_XYZ(results["desaturate"].rgb)[1]) == pytest.approx(40, rel=1e-9)
    assert float(c.display_error(cyan, results["clip"])) > 5
    assert c.rgb_to_hex([[1, 0, 0.5], [2, -1, 0]]) == ["#ff0080", "#ff0000"]
    XYZ = jnp.asarray([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0], [0.0, 0.0, 0.0]])
    assert float(c.normalise_brightness(XYZ, "max")[1, 1]) == 1 and np.isfinite(c.normalise_brightness(XYZ, "Y")).all()


# ---- stacks ----------------------------------------------------------------------------------------------------------


def film(d=100e-9, n=2.0, sub=1.5):
    return tmmax.make_stack([1.0, n, sub], [d])


def test_color_of_film_analytic(precision):
    w = c.color_setup()
    r01, r12 = -1 / 3, 0.5 / 3.5
    e = np.exp(4j * np.pi * 2.0 * 100e-9 / WL)
    R = np.abs((r01 + r12 * e) / (1 + r01 * r12 * e)) ** 2
    ref = c.XYZ_to_Lab(c.spectrum_to_XYZ(R, w), w.white_XYZ)
    np.testing.assert_allclose(c.color_of(film(), w).Lab, ref, atol=precision.tol(5e-3, 1e-9))


@pytest.mark.parametrize("th", [0.0, np.pi / 4])
def test_color_against_byrnes(precision, th):
    nk, d = [1, 2.1 + 0.02j, 1.46, 3.9 + 0.02j], [60e-9, 90e-9]
    s = tmmax.make_stack([complex(x) for x in nk], d)
    w = c.color_setup()
    R = [np.mean([tmm.coh_tmm(p, nk, [np.inf, *d, np.inf], th, x)["R"] for p in "sp"]) for x in WL]
    ref = c.XYZ_to_Lab(c.spectrum_to_XYZ(np.array(R), w), w.white_XYZ)
    ours = c.color_of(s, w, angle=th).Lab
    assert float(c.delta_E2000(ref, ours)) < precision.tol(0.02, 1e-7)


def test_color_consistency(precision):
    w, s = c.color_setup(), tmmax.make_stack([1.0, 2.3, 1.46, 1.5], [70e-9, 110e-9])
    pair = c.color_of(s, w, polarization="both", angle=jnp.asarray([0.0, 0.8]))
    tol = precision.tol(1e-3, 1e-9)
    np.testing.assert_allclose(pair.s.Lab[0], pair.p.Lab[0], atol=tol)
    np.testing.assert_allclose(c.color_of(s, w, angle=0.8).XYZ, (pair.s.XYZ[1] + pair.p.XYZ[1]) / 2, atol=tol)
    flipped = tmmax.make_stack([1.5, 1.46, 2.3, 1.0], [110e-9, 70e-9])
    np.testing.assert_allclose(c.color_of(s, w, side="back", angle=0.3).Lab, c.color_of(flipped, w, angle=0.3).Lab, atol=tol)
    total = c.color_of(s, w).luminous + c.color_of(s, w, mode="T").luminous
    assert float(total) == pytest.approx(1, abs=1e-5)
    mirror = c.spectrum_to_color(jnp.ones(WL.size), w, rgb_space="sRGB")
    np.testing.assert_allclose(mirror.Lab, [100, 0, 0], atol=1e-3)
    dark = c.spectrum_to_color(jnp.zeros(WL.size), w, rgb_space="sRGB")
    assert all(np.isfinite(x).all() for x in dark)
    for bad in ({"side": "top"}, {"mode": "A"}):
        with pytest.raises(ValueError):
            c.color_of(s, w, **bad)


def test_color_gradient_and_range_warning(x64):
    w, s = c.color_setup(), film()
    target = jnp.asarray([30.0, 5.0, -20.0])
    f = lambda d: c.delta_E2000(c.color_of(s.with_thickness(d[None] * 1e-9), w).Lab, target)  # noqa: E731
    g, h = jax.grad(f)(jnp.asarray(100.0)), 1e-3
    assert float(g) == pytest.approx(float(f(jnp.asarray(100 + h)) - f(jnp.asarray(100 - h))) / (2 * h), rel=1e-6)
    infrared = tmmax.make_stack([1.0, tmmax.Tabulated(jnp.asarray([2e-6, 3e-6]), jnp.asarray([3.4, 3.4]), jnp.zeros(2))], [])
    with pytest.warns(c.ColorRangeWarning, match="no data"):
        c.color_report(infrared)


def test_charts(precision):
    w = c.color_setup()
    s = tmmax.make_stack([1.0, 1.46, 3.9 + 0.02j], [100e-9])
    d = np.linspace(0, 600e-9, 121)
    chart = c.color_vs_thickness(s, w, 0, d, chunk_size=50, rgb_space="sRGB")
    assert chart.color.Lab.shape == (121, 3) and chart.color.rgb.shape == (121, 3)
    np.testing.assert_allclose(chart.color.Lab[37], c.color_of(s.with_thickness(jnp.asarray([d[37]])), w).Lab, atol=precision.tol(1e-3, 1e-9))
    chroma = np.asarray(chart.color.LCh[:, 1])
    assert chroma[0] < chroma[12:80].max() / 3  # bare silicon is grey, the oxide colours are strong
    # the colours repeat with the fringe period lambda / (2 n), about 190 nm
    b = np.asarray(chart.color.Lab[:, 2]) - np.asarray(chart.color.Lab[:, 2]).mean()
    corr = [np.mean(b[k:] * b[: b.size - k]) for k in range(1, 60)]
    period = (np.argmax(corr[20:55]) + 21) * 5e-9
    assert period == pytest.approx(555e-9 / 2 / 1.46, rel=0.15)
    both = c.color_vs_thickness_and_angle(s, w, 0, d[:7], [0.0, 0.5])
    assert both.color.xyY.shape == (7, 2, 3) and c.chart_trajectory(both).shape == (7, 2, 2) and c.chart_trajectory(both, "xy").shape == (7, 2, 2)
    two = tmmax.make_stack([1.0, 2.3, 1.46, 1.5], [70e-9, 110e-9])
    grid = c.color_map_two_layers(two, w, (0, 1), d[:4], d[:5])
    np.testing.assert_allclose(grid.color.Lab[2, 3], c.color_of(two.with_thickness(jnp.asarray([d[2], d[3]])), w).Lab, atol=precision.tol(1e-3, 1e-9))
    field = np.broadcast_to(np.array([70e-9, 110e-9]), (3, 4, 2))
    assert c.color_map_from_thickness_field(two, w, field).color.Lab.shape == (3, 4, 3)
    with pytest.raises(ValueError, match="layer 5"):
        c.color_vs_thickness(two, w, 5, d)


def test_angle_report(x64):
    lam0, nf = 550e-9, 1.38
    s = tmmax.make_stack([1.0, nf, 1.52], [lam0 / 4 / nf])
    wl = np.arange(380, 640, 0.5) * 1e-9
    for th in (0.0, np.deg2rad(40), np.deg2rad(60)):
        R = np.asarray(tmmax.spectrum(s, wl, [th]).R[0])
        i = int(np.argmin(R))
        a, _, _ = np.polyfit(wl[i - 3 : i + 4] * 1e9 - wl[i] * 1e9, R[i - 3 : i + 4], 2)
        slope = np.polyfit(wl[i - 3 : i + 4] * 1e9 - wl[i] * 1e9, R[i - 3 : i + 4], 2)[1]
        assert wl[i] * 1e9 - slope / (2 * a) == pytest.approx(550 * np.sqrt(1 - (np.sin(th) / nf) ** 2), rel=3e-3)
    w, angles = c.color_setup(), jnp.linspace(0, 1.2, 9)
    out = c.angle_color_stability(s, w, angles)
    assert float(out.dE_vs_reference[0]) == 0 and float(out.max_dE) == float(out.dE_vs_reference.max())
    assert float(out.travel) >= float(jnp.linalg.norm(out.Lab[-1] - out.Lab[0]))
    smooth_top = c.angle_color_stability(s, w, angles, smooth_max_beta=200.0).max_dE
    assert float(smooth_top) == pytest.approx(float(out.max_dE), abs=0.02)
    D, h = c.lab_angle_derivative(s, w, angles), 1e-6
    np.testing.assert_allclose(
        D[4], (c.color_of(s, w, angle=float(angles[4]) + h).Lab - c.color_of(s, w, angle=float(angles[4]) - h).Lab) / (2 * h), rtol=1e-6
    )
    g = jax.grad(lambda d: c.angle_color_stability(s.with_thickness(d), w, angles).travel)(s.thickness)
    assert np.isfinite(g).all()


# ---- sensitivity and merit -------------------------------------------------------------------------------------------


def test_sensitivity(x64):
    s = tmmax.make_stack([1.0, 2.3, 1.46, 2.3, 1.5, 1.5], [55e-9, 90e-9, 60e-9, 80e-9])  # the last layer equals the substrate
    obs = c.ColorObservable(s, c.color_setup())
    J = c.color_jacobian(obs)
    assert float(jnp.abs(J[:, 3]).max()) < 1e-6 * float(jnp.abs(J).max())
    np.testing.assert_allclose(c.color_jacobian(obs, mode="rev"), J, rtol=1e-8, atol=1e-6 * float(jnp.abs(J).max()))
    sigma = 1e-3 * s.thickness
    lin = c.color_sensitivity_linear(obs, sigma=sigma)
    assert float(jnp.sum(lin.layer_contribution**2)) == pytest.approx(float(jnp.trace(lin.cov_Lab)), rel=1e-9)
    mc = c.color_monte_carlo(obs, mf.RelativeNormal(1e-3), jax.random.key(0), n_samples=20000, metric="dE76", tolerance=1.0)
    rms = float(jnp.sqrt(jnp.mean(mc.dE**2)))
    assert rms == pytest.approx(float(lin.rms_dE76), rel=0.03)
    e2000 = c.color_monte_carlo(obs, mf.RelativeNormal(1e-3), jax.random.key(0), n_samples=5000)
    assert float(jnp.sqrt(jnp.mean(e2000.dE**2))) == pytest.approx(float(lin.rms_dE2000), rel=0.05)
    zero = c.color_monte_carlo(obs, mf.RelativeNormal(0.0), jax.random.key(0), n_samples=10, tolerance=1e-6)
    assert float(zero.yield_) == 1 and e2000.yield_ is None
    ellipse = c.color_ellipsoid(lin.cov_Lab)
    assert ellipse.semi_axes[0] >= ellipse.semi_axes[1] >= 0 and 0 <= ellipse.angle_deg < 180
    assert c.color_ellipsoid(lin.cov_Lab, plane="Lab").semi_axes.shape == (3,)
    with pytest.raises(ValueError):
        c.color_sensitivity_linear(obs)


def test_worst_case(x64):
    s = tmmax.make_stack([1.0, 2.3, 1.46, 2.3, 1.5], [55e-9, 90e-9, 60e-9])
    obs = c.ColorObservable(s, c.color_setup())
    box = jnp.asarray([1e-9, 2e-9, 1e-9])
    linear = c.color_worst_case(obs, box, metric="dE76")
    pgd = c.color_worst_case(obs, box, metric="dE76", method="pgd", key=jax.random.key(0), steps=30)
    rng = np.random.default_rng(0)
    trial = jax.vmap(lambda e: c.delta_E76(obs(s.thickness), obs(s.thickness + e)))(jnp.asarray(rng.uniform(-1, 1, (2000, 3))) * box)
    assert float(pgd.dE_max) >= float(linear.dE_max) - 1e-9 >= float(trial.max()) - 1e-6
    assert float(linear.bound) >= 0.95 * float(linear.dE_max) and (jnp.abs(pgd.delta_d) <= box * (1 + 1e-9)).all()


def test_merit_terms(x64):
    w = c.color_setup()
    s = tmmax.make_stack([1.0, 1.46, 2.3, 1.5], [80e-9, 60e-9])
    goal = c.color_of(s, w).Lab
    start = jnp.asarray([90.0, 52.0])
    terms = (c.color_target_term(w, goal), c.luminous_term(w, target=0.9, kind="max"), c.hue_chroma_term(w, min_chroma=0.0))
    assert required_outputs(terms) == {"rt"}

    def loss(d, terms=terms[:1]):
        return objective(terms, tmmax.spectrum(s.with_thickness(d * 1e-9), w.wavelengths, polarization="u"))

    direct = c.color_target_loss(c.color_of(s.with_thickness(start * 1e-9), w).Lab, goal)
    assert float(loss(start)) == pytest.approx(float(direct), rel=1e-9)
    from tmmax.optim import Param, make_space, optax_lbfgs

    space = make_space({"d": start}, {"d": Param(lower=10.0, upper=200.0)})
    best = optax_lbfgs(lambda p, _: loss(p["d"]), {"d": start}, space=space, steps=60)
    assert float(c.delta_E2000(c.color_of(s.with_thickness(best.params["d"] * 1e-9), w).Lab, goal)) < 0.05
    g, h = jax.grad(lambda d: loss(d, terms))(start), 1e-4
    e = jnp.asarray([h, 0.0])
    assert float(g[0]) == pytest.approx(float(loss(start + e, terms) - loss(start - e, terms)) / (2 * h), rel=1e-6)


def test_pure_losses(x64):
    green = jnp.asarray([50.0, -30.0, 0.5])
    assert float(c.hue_chroma_loss(green, hue_deg=180.0, beta=20.0)) < 1e-4
    wrong = float(c.hue_chroma_loss(jnp.asarray([50.0, 30.0, 0.0]), hue_deg=180.0, beta=20.0))
    assert wrong > 0 and float(c.hue_chroma_loss(jnp.asarray([50.0, 2.0, 0.0]), min_chroma=10.0, beta=20.0)) == pytest.approx(64, rel=0.01)
    for x in ([50.0, 0.0, 0.0], [50.0, 10.0, 0.0], [50.0, 10.0, -1e-9]):
        assert np.isfinite(jax.grad(lambda v: c.hue_chroma_loss(v, hue_deg=0.0, min_chroma=5.0, max_chroma=8.0))(jnp.asarray(x))).all()
    assert float(c.color_target_loss(green, green + jnp.asarray([0.1, 0.0, 0.0]), tolerance=1.0)) < 1e-3
    assert float(c.luminous_target_loss(0.02, target=0.01, mode="max", beta=1e5)) == pytest.approx(1e-4, rel=1e-3)
    assert float(c.pattern_invisibility_loss(green, green)) == 0


# ---- photometry ------------------------------------------------------------------------------------------------------


def test_photometry(x64):
    wl = np.arange(300, 2501, 5) * 1e-9
    v, e, uv, dmg = c.photometric_weights(wl), c.solar_weights(wl), c.uv_weights(wl), c.damage_weights(wl)
    for w in (v, e, uv, dmg):
        assert float(w.sum()) == pytest.approx(1) and (w >= -1e-18).all()
        assert float(c.weighted_average(jnp.full((2, wl.size), 0.4), w)[1]) == pytest.approx(0.4)
    assert float(c.solar_direct_absorptance(jnp.full(wl.size, 0.5), jnp.full(wl.size, 0.3), e)) == pytest.approx(0.2)
    # luminous reflectance is Y / 100 when the same light and observer are used
    R = smooth(1, wl=wl)[0]
    Y = c.spectrum_to_XYZ(R, c.make_colorimetric_weights(wl, extrapolation="hold"))[1] / 100
    assert float(c.luminous_reflectance(R, v)) == pytest.approx(float(Y), abs=2e-4)
    assert float((wl * dmg).sum()) < float((wl * e).sum())
    with pytest.raises(ValueError, match="cover"):
        c.solar_weights(np.arange(400, 1000, 5) * 1e-9)
