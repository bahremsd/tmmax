"""Reverse engineering of produced coatings (FIT-11)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tmmax
from tmmax import design, fit
from tmmax.ultrafast import dispersion_at, wavelength_to_omega

WL = np.linspace(420e-9, 900e-9, 97)
LAYERS = [2.35, 1.46] * 6
QW = [550e-9 / 4 / n for n in LAYERS]


def nominal():
    d = np.array(QW) * np.linspace(0.8, 1.3, 12)
    return tmmax.make_stack([1.0, *LAYERS, 1.52], d)


def truth(seed=0, sigma=0.01, scale=0.02):
    rng = np.random.default_rng(seed)
    errors = {"layer": rng.normal(0, sigma, 12), "scale": rng.normal(0, scale, 2)}
    s = nominal()
    ids = np.asarray(s.layout[1:-1]) - 1
    return s.with_thickness(jnp.asarray(np.asarray(s.thickness) * (1 + errors["layer"]) * (1 + errors["scale"][ids])))


def curves(stack, seed, noise=1e-3, angles=(0.0, 0.7), quantities=("R", "T")):
    rng = np.random.default_rng(seed + 100)
    out = []
    for q in quantities:
        for a in angles:
            y = np.asarray(getattr(tmmax.spectrum(stack, WL, [a], polarization="u"), q))[0]
            out.append(fit.Measured(WL, y + rng.normal(0, noise, WL.size), noise, q, "u", a))
    return out


def test_recovers_the_produced_thicknesses(x64):
    real = truth()
    result = fit.reverse_engineer(nominal(), curves(real, 0))
    before = np.abs(np.asarray(nominal().thickness / real.thickness) - 1).max()
    error = np.asarray(result.thickness / real.thickness) - 1
    assert np.abs(error).max() < 5e-3 < before / 5
    assert np.sqrt(np.mean(error**2)) < 2.5e-3
    assert float(result.chi2) == pytest.approx(result.n_data, rel=0.3)
    np.testing.assert_allclose(tmmax.spectrum(result.stack, WL).R, tmmax.spectrum(real, WL).R, atol=2e-3)
    assert result.names[0] == "layer 0" and len(result.names) == 14 and result.correlation.shape == (14, 14)


def test_error_bars_cover_the_truth(x64):
    inside = []
    for seed in range(8):
        real = truth(seed)
        r = fit.reverse_engineer(nominal(), curves(real, seed), scale_sigma=0.0, layer_sigma=0.03)
        z = (np.asarray(real.thickness / nominal().thickness) - 1 - np.asarray(r.params["layer"])) / np.asarray(r.standard_error)
        inside.append(np.abs(z) < 2)
    assert 0.88 <= np.mean(inside) <= 1.0


def test_prior_and_data(x64):
    real = truth(3)
    noisy = [fit.Measured(m.wavelengths, m.values, 1e4, m.quantity, "u", m.angle) for m in curves(real, 3)]
    blind = fit.reverse_engineer(nominal(), noisy)
    assert np.abs(blind.values).max() < 1e-6 and float(blind.prior_share.min()) > 0.99
    assert any("the prior decided" in line for line in fit.identifiability_report(blind))
    sharp = fit.reverse_engineer(nominal(), curves(real, 3), layer_sigma=0.5, scale_sigma=0.0)
    assert float(sharp.prior_share.max()) < 0.05


def test_mirror_images_cannot_be_told_apart(x64):
    s = tmmax.make_stack([1.52, 2.35, 1.46, 2.35, 1.52], [80e-9, 120e-9, 80e-9])
    y = tmmax.spectrum(s, WL).R[0]
    r = fit.reverse_engineer(s, [fit.Measured(WL, y, 1e-3, "R", "s")], scale_sigma=0.0)
    report = fit.identifiability_report(r)
    assert any("layer 0 and layer 2" in line for line in report)
    assert bool(fit.high_correlation(np.array([[1.0, 0.99], [0.99, 1.0]]))[0, 1]) and not fit.high_correlation(np.eye(2)).any()


def test_index_offset_and_measurement_model(x64):
    s = tmmax.make_stack([1.0, 2.35, 1.46, 1.52], [150e-9, 220e-9])
    real = tmmax.make_stack([1.0, 2.37, 1.46, 1.52], [150e-9, 220e-9])
    r = fit.reverse_engineer(s, curves(real, 1), index_sigma=0.02, fixed_materials=[2])
    i = r.names.index("dn 1")
    assert float(r.values[i]) == pytest.approx(0.02, abs=3 * float(r.standard_error[i]) + 1e-3) and "dn 2" not in r.names

    def blurred(stack, wl, angles, *, polarization):
        parts = [tmmax.spectrum(stack, wl, angles + a, polarization=polarization) for a in (0.0, 0.12)]
        return jax.tree_util.tree_map(lambda *x: sum(x) / 2, *parts)

    y = [fit.Measured(WL, getattr(blurred(s, WL, jnp.array([0.3]), polarization="u"), q)[0], 1e-4, q, "u", 0.3) for q in "RT"]
    good = fit.reverse_engineer(s, y, measurement=blurred, scale_sigma=0.0)
    wrong = fit.reverse_engineer(s, y, scale_sigma=0.0)
    assert np.abs(good.params["layer"]).max() < 1e-5 < 1e-3 < np.abs(wrong.params["layer"]).max()


def test_group_delay_with_an_unknown_offset(x64):
    wl = np.linspace(700e-9, 900e-9, 60)
    d = np.linspace(0.85, 1.25, 16) * np.array([800e-9 / 4 / n for n in [2.3, 1.46] * 8])
    chirped = tmmax.make_stack([1.0, *[2.3, 1.46] * 8, 1.52], d)
    rng = np.random.default_rng(0)
    real = chirped.with_thickness(jnp.asarray(d * (1 + rng.normal(0, 0.01, 16))))
    gd = np.asarray(dispersion_at(real, wavelength_to_omega(jnp.asarray(wl)), orders=(1,)).gd)[0] + rng.normal(0, 0.05, 60)
    rows = [fit.Measured(wl, gd + 17.0, 0.05, "GD", "s", free_offset=True)]
    out = fit.reverse_engineer(chirped, rows, scale_sigma=0.0)
    same = fit.reverse_engineer(chirped, [fit.Measured(wl, gd, 0.05, "GD", "s", free_offset=True)], scale_sigma=0.0)
    np.testing.assert_allclose(out.values, same.values, atol=1e-8)
    z = (np.asarray(real.thickness / d) - 1 - np.asarray(out.values)) / np.asarray(out.standard_error)
    assert np.abs(z).max() < 4 and float(out.chi2) < 100


def test_input_errors():
    with pytest.raises(ValueError, match="quantity"):
        fit.reverse_engineer(nominal(), [fit.Measured(WL, WL, 1.0, "psi")])
    with pytest.raises(ValueError, match="no measurement"):
        fit.reverse_engineer(nominal(), [])


def test_reoptimize_the_rest(x64):
    targets = design.compile_targets([design.spectral_target("R", WL[20:60], 0.0)])
    start = tmmax.make_stack([1.0, *[1.38, 2.1, 1.7] * 2, 1.52], [95e-9, 60e-9, 70e-9] * 2)
    best = design.apply_result(start, design.refine(start, targets))
    made = best.with_thickness(best.thickness.at[3:].multiply(1.05))
    repaired = design.reoptimize_remaining(made, 3, targets)
    np.testing.assert_allclose(repaired.params[3:], made.thickness[3:], rtol=1e-12)
    assert float(repaired.value) < float(design.merit(made, targets))
    with pytest.raises(ValueError, match="n_deposited"):
        design.reoptimize_remaining(made, 6, targets)
