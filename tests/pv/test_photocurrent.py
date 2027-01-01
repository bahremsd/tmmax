"""Jsc, losses, tandem currents, limits and lookup tables (PV-01, 02, 06, 08, 09, 10)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tmmax
from tmmax import pv, units
from tmmax.fields import LayerAbsorption, layer_absorption
from tmmax.io import generation as files
from tmmax.spectra import am15g, photon_flux_table

WL = np.linspace(300e-9, 900e-9, 121)
CELL = [1.0, 1.5 + 1e-7j, 1.9 + 0.01j, 2.2, 2.6 + 0.35j, 1.7, 0.15 + 3.5j, 1.0]
D = [1e-3, 110e-9, 30e-9, 300e-9, 60e-9, 100e-9]


def _cell(d=D):
    return tmmax.make_stack(CELL, d, incoherent=[True] + [False] * 5)


def _box(wl, edges):
    """Perfect absorbers: layer j absorbs everything between edges j and j+1."""
    A = np.stack([(wl >= lo) & (wl < hi) for lo, hi in zip(edges[:-1], edges[1:])], -1).astype(float)[None]
    return LayerAbsorption(np.zeros((1, wl.size)), 1 - A.sum(-1), A, np.ones((1, wl.size)))


def _fine_current(lo, hi):
    wl, flux = photon_flux_table(am15g())
    x = np.linspace(lo, hi, 400001)
    return units.Q_ELECTRON * np.trapezoid(np.interp(x, wl, flux), x)


def test_box_absorber_and_reference_limit(x64):
    fine = np.linspace(300e-9, 900e-9, 6001)
    box = _box(fine, [300e-9, 800.05e-9])
    j = pv.short_circuit_current(box, fine, active_layers=(0,))
    assert float(j[0]) == pytest.approx(_fine_current(300e-9, 800e-9), rel=3e-4)
    assert float(pv.max_photocurrent(cutoff_wavelength=800e-9)) == pytest.approx(_fine_current(280e-9, 800e-9), rel=1e-6)
    for gap, mA in ((1.12, 43.81), (1.55, 27.20), (1.60, 25.40), (1.68, 23.06)):
        # The published numbers stop at the last 1 nm table row below the gap; ours integrate up to the gap.
        assert float(pv.to_mA_per_cm2(pv.max_photocurrent(bandgap_ev=gap))) == pytest.approx(mA, abs=0.07)
    assert float(pv.max_photocurrent(bandgap_ev=5.0)) == 0


def test_linear_additive_and_edge_errors(precision):
    out = layer_absorption(_cell(), WL, [0.0, 0.5], polarization="u")
    j = lambda **kw: np.asarray(pv.short_circuit_current(out, WL, **kw))  # noqa: E731
    np.testing.assert_allclose(j(active_layers=(3,), iqe=0.5), j(active_layers=(3,)) / 2, rtol=1e-5)
    np.testing.assert_allclose(j(active_layers=(1, 3)), j(active_layers=1) + j(active_layers=3), rtol=1e-5)
    np.testing.assert_allclose(j(active_layers=3, iqe=np.ones(WL.size)), j(active_layers=3), rtol=1e-5)
    assert 15 < 0.1 * j(active_layers=3)[0] < 33.4  # below the photon limit of 300 to 900 nm
    with pytest.raises(TypeError, match="polarization='u'"):
        pv.short_circuit_current(layer_absorption(_cell(), WL, polarization="both"), WL, active_layers=3)
    with pytest.raises(ValueError, match="0..5"):
        j(active_layers=6)
    with pytest.raises(ValueError, match="iqe"):
        j(active_layers=3, iqe=np.ones(3))
    with pytest.raises(ValueError, match="overlap"):
        pv.short_circuit_current(_box(WL * 100, [0, 1]), WL * 100, active_layers=0)


def test_loss_breakdown_closes(precision):
    out = layer_absorption(_cell(), WL, np.linspace(0, 1.2, 5), polarization="u")
    losses = pv.current_loss_breakdown(out, WL, active_layers=(3,), iqe=0.9)
    assert (pv.closure_error(losses) < precision.tol(5e-6, 1e-12)).all()
    assert (losses.parasitic[:, 3] == 0).all() and (losses.active[:, [0, 1, 2, 4, 5]] == 0).all()
    np.testing.assert_allclose(losses.uncollected[:, 3], losses.active[:, 3] / 9, rtol=1e-4)
    assert float(losses.available[0]) == pytest.approx(_fine_current(WL[0], WL[-1]), rel=1e-3)
    rows = dict(pv.loss_rows(losses, ["glass", "TCO", "ETL", "PVK", "HTL", "Ag"]))
    assert "PVK (collected)" in rows and "ETL (parasitic)" not in rows
    assert sum(rows.values()) == pytest.approx(0.1 * float(losses.available[0]), rel=1e-4)
    hand = LayerAbsorption(*(np.full((1, WL.size), x) for x in (0.1, 0.2)), np.full((1, WL.size, 2), [0.3, 0.4]), None)
    x = pv.current_loss_breakdown(hand, WL, active_layers=(1,))
    assert float(x.reflection[0] / x.available[0]) == pytest.approx(0.1, rel=1e-5)


def test_gradient_of_jsc(x64):
    w = pv.photon_weights(WL)
    mask = pv.active_mask(3, 6)
    s = tmmax.tabulate(_cell(), WL)
    f = lambda d: pv.jsc(layer_absorption(s.with_thickness(d), WL, polarization="u").A, w, mask)[0]  # noqa: E731
    d = s.thickness
    g = jax.grad(f)(d)
    for i in (1, 3):
        fd = (f(d.at[i].add(1e-12)) - f(d.at[i].add(-1e-12))) / 2e-12
        assert g[i] == pytest.approx(fd, rel=1e-5)


def test_tandem(x64):
    fine = np.linspace(300e-9, 1200e-9, 9001)
    box = _box(fine, [300e-9, 700.05e-9, 1100.05e-9])
    j = pv.subcell_currents(box, fine, subcells=((0,), (1,)))
    np.testing.assert_allclose(j[0], [_fine_current(300e-9, 700e-9), _fine_current(700e-9, 1100e-9)], rtol=1e-3)
    assert float(pv.two_terminal_current(j)[0]) == float(j.min())
    assert float(pv.current_mismatch(jnp.array([[1.0, 3.0]]))[0]) == 1.0
    exit_as_cell = LayerAbsorption(box.R, box.A[..., 1], box.A[..., :1], None)
    np.testing.assert_allclose(pv.subcell_currents(exit_as_cell, fine, subcells=(0, 1), include_exit=True), j, rtol=1e-12)
    equal = jnp.array([20.0, 20.0])
    np.testing.assert_allclose(jax.grad(lambda x: pv.two_terminal_current(x, smoothness=1.0))(equal), 0.5)
    soft = float(pv.two_terminal_current(j, smoothness=2.0)[0])
    assert float(j.min()) - 2 * np.log(2) <= soft <= float(j.min())
    for bad in (((0,), (0,)), ((0,), ()), ((0,), (5,))):
        with pytest.raises(ValueError):
            pv.subcell_masks(bad, 2)


def test_terms_optimise_without_recompiling(x64):
    s = _cell()
    term = pv.jsc_term(s, WL, active_layers=3, free_layers=(1, 3))
    d0 = jnp.array([110e-9, 300e-9])
    ref = pv.short_circuit_current(layer_absorption(s, WL, polarization="u"), WL, active_layers=3)[0]
    assert float(term.fn(d0, term.data)) == pytest.approx(float(ref), rel=1e-10)
    f = jax.jit(jax.value_and_grad(term.fn))
    value, g = f(d0, term.data)
    better, _ = f(d0 + 2e-9 * g / jnp.linalg.norm(g), term.data)
    assert better > value
    dimmer = jax.tree_util.tree_map(lambda x: x, term.data)
    object.__setattr__(dimmer, "weights", term.data.weights * 0.5)
    assert float(f(d0, dimmer)[0]) == pytest.approx(0.5 * float(value)) and f._cache_size() == 1
    pair = pv.tandem_term(s, WL, subcells=((1,), (3,)), free_layers=(3,), tau=0.1)
    A = layer_absorption(s, WL, polarization="u")
    low = pv.two_terminal_current(pv.subcell_currents(A, WL, subcells=((1,), (3,))), smoothness=0.1)
    assert float(pair.fn(d0[1:], pair.data)) == pytest.approx(float(low[0]), rel=1e-10)
    assert pair.needs == {"amplitudes"}


def test_detector_figures(x64):
    assert float(pv.responsivity(1.0, 1239.841984e-9)) == pytest.approx(1.0, rel=1e-9)
    wl = np.linspace(400e-9, 800e-9, 2001)
    gauss = 0.8 * np.exp(-0.5 * ((wl - 600e-9) / 20e-9) ** 2)
    peak, value, width = pv.spectral_peak(np.stack([gauss, 0.5 * gauss]), wl)
    np.testing.assert_allclose(peak, 600e-9, rtol=1e-9)
    np.testing.assert_allclose(value, [0.8, 0.4])
    np.testing.assert_allclose(width, 2 * np.sqrt(2 * np.log(2)) * 20e-9, rtol=1e-4)
    step = np.where(wl < 600e-9, 1.0, 0.1)
    assert float(pv.selectivity(step, wl, band=(450e-9, 550e-9), reject_band=(650e-9, 750e-9))) == pytest.approx(10, rel=1e-6)
    x = 4 * 3.5**2 * 1e2 * 1e-4
    assert float(pv.lambertian_absorptance(1e2, 1e-4, 3.5)) == pytest.approx(x / (1 + x))
    assert float(pv.lambertian_absorptance(1e2, 1e-4, 3.5, model="single_pass")) == pytest.approx(1 - np.exp(-1e-2))
    with pytest.raises(ValueError):
        pv.max_photocurrent()


def test_lookup_table_and_files(precision, tmp_path):
    s = tmmax.make_stack([1.0, 2.0 + 0.1j, 1.7, 1.5], [1e-7, 5e-8])
    lut = pv.lookup_table(s, WL[:5], [0.0, 0.4])
    assert lut.A.shape == (2, 2, 2, 5, 2)
    np.testing.assert_allclose(lut.R + lut.T + lut.A.sum(-1), 1, atol=precision.tol(1e-5, 1e-12))
    np.testing.assert_allclose(lut.T[0, :, 0], lut.T[1, :, 0], atol=precision.tol(1e-5, 1e-12))  # reciprocity
    assert (lut.A[1, ..., 1] == 0).all() and (lut.A[1, ..., 0] > 0).all()
    files.write_lookup_table(tmp_path / "lut.npz", lut)
    back = files.read_lookup_table(tmp_path / "lut.npz")
    np.testing.assert_array_equal(back["A"], lut.A)
    out = layer_absorption(s, WL[:5], polarization="u")
    files.save_layer_absorption(tmp_path / "a.csv", out, WL[:5], layer_names=["film", "spacer"])
    head, first, *_ = (tmp_path / "a.csv").read_text().splitlines()
    assert head == "wavelength_nm,R,T,A_film,A_spacer" and float(first.split(",")[0]) == pytest.approx(300)
    with pytest.raises(FileExistsError):
        files.write_lookup_table(tmp_path / "lut.npz", lut)
