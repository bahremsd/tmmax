"""Measured data: CSV with units, containers and vendor exports (FIT-03, FIT-07)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tmmax import io, units

WL = np.linspace(400e-9, 800e-9, 5)
TH = np.deg2rad([0.0, 45.0])


def _grid(quantity="T"):
    y = np.random.default_rng(0).uniform(0.1, 0.9, (2, 5))
    y = np.stack([y, 3 * y]) if quantity == "psi_delta" else y
    return io.make_measurement(WL, TH, y, 0.01 * y, quantity=quantity, layout="grid")


@pytest.mark.parametrize("quantity", ["T", "psi_delta"])
def test_round_trip(x64, tmp_path, quantity):
    m = _grid(quantity)
    io.write_csv(tmp_path / "a.csv", m, wavelength_unit="m", angle_unit="rad")
    back = io.as_grid(io.read_csv(tmp_path / "a.csv"))
    for a, b in zip(jax.tree_util.tree_leaves(m), jax.tree_util.tree_leaves(back)):
        np.testing.assert_array_equal(a, b)
    paired = io.read_csv(tmp_path / "a.csv")
    assert paired.layout == "paired" and paired.quantity == quantity and dict(paired.meta)["source"] == "a.csv"


@pytest.mark.parametrize("unit", ["m", "mm", "um", "nm", "eV", "cm-1"])
def test_units(x64, tmp_path, unit):
    m = _grid()
    io.write_csv(tmp_path / "a.csv", m, wavelength_unit=unit, value_unit="%")
    back = io.as_grid(io.read_csv(tmp_path / "a.csv"))
    np.testing.assert_allclose(back.wavelength, WL, rtol=1e-12)
    np.testing.assert_allclose(back.y, m.y, rtol=1e-12)
    np.testing.assert_allclose(back.angle, TH, rtol=1e-12)


def test_energy_and_text_formats(x64, tmp_path):
    (tmp_path / "a.csv").write_bytes("\ufeff# sample: S1\r\nwavelength[eV];angle[deg];R[%]\r\n2.0;0;10\r\n3.0;0;20\r\n".encode())
    m = io.read_csv(tmp_path / "a.csv", sigma_rel=0.1, sigma_floor=1e-3)
    np.testing.assert_allclose(m.wavelength, [units.HC_EV_M / 3, units.HC_EV_M / 2], rtol=1e-12)
    np.testing.assert_allclose(m.y, [0.2, 0.1])
    np.testing.assert_allclose(m.sigma, np.hypot([0.02, 0.01], 1e-3))
    assert ("sample", "S1") in m.meta
    (tmp_path / "b.csv").write_text("wavelength[nm]\tT[1]\n500\t0.5\n")
    assert float(io.read_csv(tmp_path / "b.csv", sigma=0.01, angle=0.3).angle[0]) == 0.3


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("wavelength,angle[deg],T[%]\n500,0,5\n", "no unit"),
        ("wavelength[furlong],angle[deg],T[%]\n500,0,5\n", "unknown unit"),
        ("wavelength[nm],angle[deg],T[%]\n500,0,5\n", "sigma"),
        ("wavelength[nm],T[%]\n500,5\n", "angle"),
        ("wavelength[nm];angle[deg];T[%];sigma_T[%]\n500;0;5,1;1\n", "line 2.*decimal point"),
        ("wavelength[nm],angle[deg],T[%],sigma_T[%]\n500,0,nan,1\n", "line 2"),
        ("wavelength[nm],angle[deg],T[%],sigma_T[%]\n500,0,5,1\n500,0,5,1\n", "same wavelength"),
        ("wavelength[nm],angle[deg],T[%],sigma_T[%]\n", "empty"),
        ("", "no rows"),
    ],
)
def test_errors(tmp_path, text, match):
    (tmp_path / "a.csv").write_text(text)
    with pytest.raises(ValueError, match=match):
        io.read_csv(tmp_path / "a.csv")


def test_select_and_pytree():
    m = _grid()
    part = io.select(m, wavelength_range=(450e-9, 650e-9), angle=float(m.angle[1]))
    assert part.y.shape == (1, 2) and part.layout == "grid"
    with pytest.raises(ValueError):
        io.select(m, wavelength_range=(1, 2))
    count = []
    f = jax.jit(lambda m: count.append(1) or m.y.sum())
    f(m)
    f(_grid())
    assert len(count) == 1
    ragged = io.make_measurement([5e-7, 6e-7, 5e-7], [0, 0, 1], [1, 2, 3], 0.1)
    with pytest.raises(ValueError, match="fill"):
        io.as_grid(ragged)


ROWS = [(500.0, 65.0, 20.5, 350.25, 0.01, 0.1), (400.0, 65.0, 21.5, 10.0, 0.01, 0.1), (400.0, 70.0, 11.0, 170.0, 0.02, 0.2)]


def test_woollam(x64, tmp_path):
    plain = "sample 7\nnm\n" + "\n".join("\t".join(map(str, r)) for r in ROWS) + "\n"
    ease = "header\r\nnm\r\n" + "\r\n".join("E  " + "  ".join(map(str, r)) + "  " for r in ROWS)
    for text in (plain, ease):
        m = io.parse_woollam(text)
        np.testing.assert_allclose(m.wavelength, [400e-9, 500e-9, 400e-9], rtol=1e-14)
        np.testing.assert_allclose(jnp.rad2deg(m.y), [[21.5, 20.5, 11.0], [10.0, 350.25, 170.0]], rtol=1e-12)
        np.testing.assert_allclose(jnp.rad2deg(m.sigma[1]), [0.1, 0.1, 0.2], rtol=1e-12)
    (tmp_path / "a.dat").write_text(ease)
    assert dict(io.read_ellipsometer(tmp_path / "a.dat").meta)["vendor"] == "woollam"
    byrnes = io.parse_woollam(plain, delta_convention="byrnes")
    np.testing.assert_allclose(jnp.rad2deg(byrnes.y[1]), [170.0, 189.75, 10.0], rtol=1e-12)
    energy = io.parse_woollam(plain.replace("nm\n", "eV\n").replace("500.0", "2.5").replace("400.0", "3.1"))
    np.testing.assert_allclose(energy.wavelength[1], units.HC_EV_M / 2.5, rtol=1e-12)
    with pytest.raises(ValueError, match="error columns"):
        io.parse_woollam("nm\n500 65 20 30\n")


def test_horiba(x64, tmp_path):
    text = "# INCIDENCE ANGLE\n70.0\n# DATA\nnm Psi Delta\n400 20.0 30.0\n\n500 21.0 40.0\n"
    (tmp_path / "a.spe").write_text(text)
    m = io.read_ellipsometer(tmp_path / "a.spe", sigma=(1e-4, 1e-3))
    np.testing.assert_allclose(jnp.rad2deg(m.angle), 70)
    np.testing.assert_allclose(jnp.rad2deg(m.y), [[20, 21], [30, 40]])
    io.write_csv(tmp_path / "b.csv", m, wavelength_unit="m", angle_unit="rad")
    np.testing.assert_array_equal(io.read_csv(tmp_path / "b.csv").y, m.y)
    (tmp_path / "c.txt").write_text("hello world")
    with pytest.raises(ValueError, match="hello"):
        io.read_ellipsometer(tmp_path / "c.txt")
