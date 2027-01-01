"""Notation, targets, merit, refinement, multistart and the design library (DES-01 to DES-06)."""

import importlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tmm

import tmmax
from tmmax import design as ds
from tmmax import ultrafast as uf

NOTCH = "[(5H 5L)^2 (3H 3L)^9 (5H 5L)^2] 2H 1L"  # issue #45


def byrnes(stack, wl, th=0.0, pol="s"):
    from tmmax.materials import nk

    n = [complex(nk(stack.materials[i], jnp.asarray(wl))) for i in np.asarray(stack.layout)]
    return tmm.coh_tmm(pol, n, [np.inf, *np.asarray(stack.thickness, float), np.inf], th, wl)


# ---- notation --------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "symbols", "coefficients"),
    [
        ("HLHLH", "HLHLH", [1] * 5),
        ("(HL)^3 H", "HLHLHLH", [1] * 7),
        ("[H 2L]**2", "HLHL", [1, 2, 1, 2]),
        ("(HL)×2", "HLHL", [1] * 4),
        ("0.5H L/4 .5H", "HLH", [0.5, 0.25, 0.5]),
        ("2H^3", "HHH", [2, 2, 2]),
        ("((HL)^2 H)^2", "HLHLHHLHLH", [1] * 10),
        ("H|L,H", "HLH", [1] * 3),
    ],
)
def test_grammar(text, symbols, coefficients):
    out = ds.parse_formula(text)
    assert "".join(out.symbols) == symbols
    np.testing.assert_allclose(out.coefficients, coefficients)


def test_grammar_with_names():
    out = ds.parse_formula("TiO2:58.5nm (2SiO2 TiO2)^2", symbols=["TiO2", "SiO2"])
    assert out.symbols == ("TiO2", "SiO2", "TiO2", "SiO2", "TiO2") and out.physical.tolist() == [True] + [False] * 4
    assert out.coefficients[0] == pytest.approx(58.5e-9)


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("(HL", "missing '\\)'"),
        ("HL)", "unexpected '\\)' at column 3"),
        ("()", "empty group"),
        ("(HL)^x", "whole number"),
        ("3(HL)", "behind the group"),
        ("", "empty"),
        ("H:5", "unit"),
        ("2H:5nm", "factor"),
        ("H/0", "number behind"),
        ("(HL)^0", "at least 1"),
        ("H ? L", "column 3"),
    ],
)
def test_grammar_errors(text, match):
    with pytest.raises(ValueError, match=match):
        ds.parse_formula(text)


def test_unknown_symbol_gets_a_hint():
    with pytest.raises(ValueError, match="TiO2"):
        ds.parse_formula("TiO3 SiO2", symbols=["TiO2", "SiO2"])


def test_issue_45_notch(precision):
    kw = {"symbols": {"H": 1.77, "L": 1.46}, "wavelength0": 532e-9, "incident": 1.0, "substrate": 1.52}
    s = ds.formula_to_stack(NOTCH, written_from="substrate", **kw)
    expected = ([5] * 4 + [3] * 18 + [5] * 4 + [2, 1])[::-1]
    np.testing.assert_allclose(ds.quarter_waves(s, 532e-9), expected, rtol=1e-6)
    assert s.n_layers == 28 and float(s.materials[int(s.layout[1])].n) == pytest.approx(1.46)  # the last written layer meets the air
    for wl in (532e-9, 480e-9, 610e-9):
        assert float(tmmax.spectrum(s, [wl]).T[0, 0]) == pytest.approx(byrnes(s, wl)["T"], abs=precision.tol(1e-4, 1e-10))
    pairs = (1.77 / 1.46) ** 26  # odd quarter waves: 13 pairs, then a half wave, then one L
    Y = 1.46**2 * pairs / 1.52
    assert float(tmmax.spectrum(s, [532e-9]).T[0, 0]) == pytest.approx(4 * Y / (1 + Y) ** 2, rel=precision.tol(2e-3, 1e-8))
    other = ds.formula_to_stack(NOTCH, written_from="incident", **kw)
    np.testing.assert_allclose(other.thickness, s.thickness[::-1], rtol=1e-6)
    with pytest.raises(ValueError, match="written_from"):
        ds.formula_to_stack(NOTCH, written_from="air", **kw)


def test_angle_tuned_quarter_waves(x64):
    kw = {"symbols": {"H": 2.35, "L": 1.46}, "wavelength0": 550e-9, "incident": 1.0, "substrate": 1.52, "written_from": "incident"}
    wl, th = np.arange(450, 650, 0.5) * 1e-9, np.pi / 4
    tuned, plain = (ds.formula_to_stack("(HL)^7 H", angle=a, **kw) for a in (th, 0.0))
    for pol in "sp":
        R = np.asarray(tmmax.spectrum(tuned, wl, [th], polarization=pol).R[0])
        assert wl[np.argmax(R)] == pytest.approx(550e-9, abs=1e-9)
        assert wl[np.argmax(np.asarray(tmmax.spectrum(plain, wl, [th], polarization=pol).R[0]))] < 535e-9


def test_round_trip_and_merge(x64):
    kw = {"symbols": {"H": 2.35, "L": 1.46}, "wavelength0": 550e-9, "incident": 1.0, "substrate": 1.52}
    for text in ("(HL)^7 H", "(0.5H L 0.5H)^4", NOTCH, "H", "0.123H 1.7L 2H"):
        s = ds.formula_to_stack(text, written_from="incident", **kw)
        letters = {int(i): "H" if float(s.materials[int(i)].n) == 2.35 else "L" for i in s.layout[1:-1]}
        again = ds.stack_to_formula(s, symbols=letters, wavelength0=550e-9, digits=6)
        np.testing.assert_allclose(ds.formula_to_stack(again, written_from="incident", **kw).thickness, s.thickness, rtol=1e-6)
    assert ds.stack_to_formula(ds.formula_to_stack("(HL)^7 H", written_from="incident", **kw), wavelength0=550e-9) == "(A B)^7 A"
    split, joined = (ds.formula_to_stack("(HL)^3 (LH)^3", written_from="incident", merge_adjacent=m, **kw) for m in (False, True))
    assert (split.n_layers, joined.n_layers) == (12, 11)
    wl = np.linspace(450e-9, 650e-9, 21)
    np.testing.assert_allclose(tmmax.spectrum(split, wl).R, tmmax.spectrum(joined, wl).R, atol=1e-12)


def test_layers_for_the_old_interface():
    layers, d = ds.formula_to_layers(
        "(HL)^2 H", symbols={"H": "TiO2", "L": "SiO2"}, wavelength0=550e-9, incident="Air", substrate="SiO2", written_from="incident"
    )
    assert layers == ["Air", "TiO2", "SiO2", "TiO2", "SiO2", "TiO2", "SiO2"] and d.shape == (5,)
    from tmmax.tmm import tmm as old_tmm

    R, T = old_tmm(
        material_list=layers, thickness_list=d, wavelength_arr=jnp.asarray([550e-9]), angle_of_incidences=jnp.asarray([0.0]), polarization="s"
    )
    assert float(R[0, 0]) > 0.6
    with pytest.raises(TypeError, match="names"):
        ds.formula_to_layers("H", symbols={"H": 2.3}, wavelength0=1e-6, incident="Air", substrate="SiO2", written_from="incident")


# ---- targets and merit -----------------------------------------------------------------------------------------------


def mirror():
    return ds.quarter_wave_mirror(7, 550e-9, high=2.35, low=1.46, incident=1.0, substrate=1.52).stack


def test_residuals_by_hand(x64):
    s, wl = mirror(), np.array([550e-9, 700e-9])
    out = tmmax.spectrum(s, wl, [0.0], polarization="u")
    R = np.asarray(out.R)
    specs = [
        ds.spectral_target("R", wl, 0.9, tol=0.02, kind="eq"),
        ds.spectral_target("R", wl, 0.5, tol=0.02, kind="le"),
        ds.spectral_target("R", wl, 0.5, tol=0.02, kind="ge"),
        ds.spectral_target("R", wl, (0.2, 0.5), tol=0.02, kind="band"),
        ds.spectral_target("OD", wl, 0.0),
        ds.spectral_target("T", wl, 0.0, reduce="mean"),
        ds.spectral_target("A", wl, 0.0),
    ]
    t = ds.compile_targets(specs)
    r = [np.asarray(x) for x, _ in ds.target_residuals(s, t)]
    np.testing.assert_allclose(r[0], (R - 0.9) / 0.02, rtol=1e-9)
    np.testing.assert_allclose(r[1], np.maximum(R - 0.5, 0) / 0.02, rtol=1e-9)
    np.testing.assert_allclose(r[2], np.maximum(0.5 - R, 0) / 0.02, rtol=1e-9)
    np.testing.assert_allclose(r[3], (np.maximum(0.2 - R, 0) + np.maximum(R - 0.5, 0)) / 0.02, rtol=1e-9)
    np.testing.assert_allclose(r[4], -np.log10(np.asarray(out.T)) / 0.01, rtol=1e-9)
    np.testing.assert_allclose(r[5], np.asarray(out.T).mean(-1) / 0.01, rtol=1e-9)
    total = np.concatenate([x.ravel() for x in r])
    assert float(ds.merit(s, t)) == pytest.approx(np.sqrt(np.mean(total**2)), rel=1e-12)
    assert float(jnp.sum(ds.residual_vector(s, t) ** 2)) == pytest.approx(float(ds.merit(s, t)) ** 2, rel=1e-12)
    assert float(ds.merit(s, t, form="power", p=1.0)) == pytest.approx(np.mean(np.abs(total)), rel=1e-12)
    top = float(ds.merit(s, t, form="minimax", beta=50.0))
    assert np.abs(total).max() - np.log(total.size) / 50 - 1e-9 <= top <= np.abs(total).max()
    assert float(ds.merit_per_target(s, t)[0]) == pytest.approx(np.sqrt(np.mean(r[0] ** 2)), rel=1e-12)


def test_polarization_side_and_shared_grid(x64, monkeypatch):
    s = mirror()
    module, calls = importlib.import_module("tmmax.design.targets"), []
    real = module.spectrum
    monkeypatch.setattr(module, "spectrum", lambda *a, **k: calls.append(k) or real(*a, **k))
    t = ds.compile_targets(
        [
            ds.spectral_target("R", [500e-9, 550e-9], 1, polarization="u", angle=0.7),
            ds.spectral_target("R", [550e-9, 600e-9], 1, polarization="s", angle=[0.0, 0.7]),
            ds.spectral_target("R", [550e-9], 1, polarization="p", angle=0.7),
            ds.spectral_target("R", [550e-9], 1, side="back"),
        ]
    )
    assert t.wavelengths.shape == (3,) and t.angles.shape == (2,)
    v = ds.evaluate_targets(s, t)
    assert len(calls) == 2  # one per side
    pair = real(s, [550e-9], [0.7], polarization="both")
    assert float(v[0][0, 1]) == pytest.approx(float(pair.s.R[0, 0] + pair.p.R[0, 0]) / 2, abs=1e-13)
    assert float(v[1][1, 0]) == pytest.approx(float(pair.s.R[0, 0]), abs=1e-13) and float(v[2][0, 0]) == pytest.approx(
        float(pair.p.R[0, 0]), abs=1e-13
    )
    assert float(v[3][0, 0]) == pytest.approx(float(real(mirror(), [550e-9]).R[0, 0]), abs=1e-12)  # lossless: same from both sides


def test_dispersion_target(x64):
    s = mirror()
    t = ds.compile_targets(
        [ds.spectral_target("gd_r", 550e-9, 0.0, tol=1.0, polarization="s"), ds.spectral_target("gdd_r", 550e-9, 0.0, tol=1.0, polarization="s")]
    )
    gd, gdd = ds.evaluate_targets(s, t)
    d = uf.dispersion(s, [550e-9], orders=(1, 2), smoothness="off")
    assert float(gd[0, 0]) == pytest.approx(float(d.gd[0, 0]), rel=1e-12) and abs(float(gdd[0, 0])) < 1e-6


def _colour_like(out, wl):
    return jnp.stack([jnp.mean(out.R), jnp.sum(out.R * wl) / jnp.sum(out.R) * 1e6])


def test_custom_target_points_and_errors(x64):
    t = ds.compile_targets([ds.custom_target(_colour_like, [0.5, 0.55], wavelength=np.linspace(5e-7, 6e-7, 5), tol=[0.1, 0.01])])
    assert ds.evaluate_targets(mirror(), t)[0].shape == (2,)
    ramp = ds.target_from_points("T", [(400e-9, 0.0, 0.01), (600e-9, 1.0, 0.03)], n=5)
    np.testing.assert_allclose(ramp.value, [0, 0.25, 0.5, 0.75, 1])
    for bad in ({"quantity": "Q"}, {"wavelength": 550}, {"angle": 45}, {"kind": "about"}, {"tol": 0}, {"polarization": "x"}, {"quantity": "gdd_r"}):
        kw = {"quantity": "R", "wavelength": 550e-9, "value": 1.0, **bad}
        with pytest.raises(ValueError):
            ds.spectral_target(**kw)
    with pytest.raises(ValueError, match="low, high"):
        ds.spectral_target("R", 550e-9, 0.5, kind="band")


def test_merit_gradient(x64):
    s = mirror()
    t = ds.compile_targets(
        [ds.spectral_target("R", np.linspace(500e-9, 600e-9, 5), 0.3), ds.spectral_target("T", 450e-9, 0.2, kind="ge", angle=0.5, polarization="p")]
    )
    for kw in (
        {},
        {"form": "power", "p": 4.0},
        {"form": "minimax"},
        {"penalties": (ds.Penalty("total_thickness", 1.0, 5e-7), ds.Penalty("min_layer", 0.1, 80e-9))},
    ):
        f = lambda d, kw=kw: ds.merit(s.with_thickness(d * 1e-9), t, **kw)  # noqa: E731
        d, h = s.thickness * 1e9, 1e-4
        g = jax.grad(f)(d)
        e = jnp.zeros(15).at[4].set(h)
        assert float(g[4]) == pytest.approx(float(f(d + e) - f(d - e)) / (2 * h), rel=1e-6)
    perfect = ds.compile_targets([ds.spectral_target("R", 550e-9, 0.0, kind="ge")])
    assert float(ds.merit(s, perfect)) == 0 and np.isfinite(jax.grad(lambda d: ds.merit(s.with_thickness(d), perfect))(s.thickness)).all()
    zero = s.with_thickness(s.thickness.at[3].set(0.0))
    assert np.isfinite(jax.grad(lambda d: ds.merit(zero.with_thickness(d), t))(zero.thickness)).all()


# ---- refinement ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["lbfgsb", "lbfgs", "adam", "lm"])
def test_refine_single_layer(x64, method):
    n1 = 1.52**0.5
    s = tmmax.make_stack([1.0, n1, 1.52], [0.6 * 550e-9 / 4 / n1])
    t = ds.compile_targets([ds.spectral_target("R", 550e-9, 0.0, tol=0.01)])
    out = ds.refine(s, t, method=method, bounds=(0.0, 300e-9), max_steps=800 if method == "adam" else 200)
    assert float(out.params[0]) == pytest.approx(550e-9 / 4 / n1, rel=1e-3) and float(out.value) < 1e-3
    assert ds.apply_result(s, out).thickness is out.params


def test_refine_rules(x64):
    s, t = mirror(), ds.compile_targets([ds.spectral_target("R", np.linspace(450e-9, 700e-9, 26), 0.0)])
    free = jnp.arange(15) % 2 == 0
    before = float(ds.merit(s, t))
    out = ds.refine(s, t, free=free, bounds=(10e-9, 200e-9))
    np.testing.assert_array_equal(out.params[1::2], s.thickness[1::2])
    assert float(out.value) < before and float(out.params.min()) >= 10e-9 - 1e-20 and float(out.params.max()) <= 200e-9 + 1e-20
    with pytest.raises(ValueError, match="least squares"):
        ds.refine(s, t, method="lm", merit_kw={"form": "minimax"})
    with pytest.raises(ValueError, match="method"):
        ds.refine(s, t, method="newton")


def test_float32_warning(f32):
    s, t = tmmax.make_stack([1.0, 1.38, 1.52], [80e-9]), ds.compile_targets([ds.spectral_target("R", 550e-9, 0.0)])
    with pytest.warns(UserWarning, match="x64"):
        ds.refine(s, t)
    with pytest.raises(ValueError, match="x64"):
        ds.refine(s, t, x64="error")


def _problem(name):
    p = ds.PROBLEMS[name]
    quantity, kind, value, tol = p.target
    t = ds.compile_targets([ds.spectral_target(quantity, p.wavelength, value, tol=tol, kind=kind, angle=p.angle)])
    return p, tmmax.make_stack(p.layers, [np.mean(p.bounds)] * (len(p.layers) - 2)), t


def test_problem_data():
    for name in ds.PROBLEMS:
        p, s, t = _problem(name)
        assert p.name == name and np.isfinite(ds.merit(s, t)) and p.bounds[0] < p.bounds[1] < 1e-6


def test_multistart(x64):
    p, s, t = _problem("minibragg")
    key = jax.random.key(0)
    out = ds.multistart(key, s, t, n_starts=24, top_k=3, bounds=p.bounds, chunk_size=8)
    again = ds.multistart(key, s, t, n_starts=24, top_k=3, bounds=p.bounds, chunk_size=5)
    np.testing.assert_allclose(out.merits, again.merits, rtol=1e-4)
    assert out.best.params.shape == (3, 10) and (jnp.diff(out.best.value) >= 0).all() and float(out.merits.min()) == float(out.best.value[0])
    # quarter waves (1.8 | 1.4 seen from the best side) are optimal for one wavelength
    quarter = s.with_thickness(jnp.asarray([600e-9 / 4 / (1.4 if i % 2 == 0 else 1.8) for i in range(10)]))
    first = quarter.with_thickness(quarter.thickness.at[0].set(0.0))
    assert float(out.best.value[0]) <= min(float(ds.merit(quarter, t)), float(ds.merit(first, t))) * (1 + 1e-4)
    curve = np.asarray(ds.consistency_curve(out.merits))
    assert (np.diff(curve) >= 0).all() and np.sum(curve < curve[0] * 1.02) >= 2
    with pytest.raises(ValueError, match="top_k"):
        ds.multistart(key, s, t, n_starts=2, top_k=3, bounds=p.bounds)


def test_random_starts(x64):
    s, key = mirror(), jax.random.key(1)
    for scheme in ("uniform", "qode"):
        d = ds.random_starts(key, s, 11, bounds=(1e-8, 2e-7), scheme=scheme).thickness
        assert d.shape == (11, 15) and float(d.min()) >= 1e-8 and float(d.max()) <= 2e-7
    np.testing.assert_array_equal(ds.random_starts(key, s, 2, bounds=(0.0, None), scheme="jitter", jitter=0.0).thickness[1], s.thickness)
    keep = ds.random_starts(key, s, 3, bounds=(1e-8, 2e-7), free=jnp.zeros(15, bool)).thickness
    np.testing.assert_array_equal(keep[2], s.thickness)
    with pytest.raises(ValueError, match="upper bound"):
        ds.random_starts(key, s, 3, bounds=(0.0, None))


# ---- library ---------------------------------------------------------------------------------------------------------


def R_at(spec, wl, th=0.0, pol="s"):
    return float(tmmax.spectrum(spec.stack, [wl], [th], polarization=pol).R[0, 0])


def test_library_antireflection(x64):
    kw = {"incident": 1.0, "substrate": 1.52}
    assert R_at(ds.single_layer_ar(550e-9, material=1.52**0.5, **kw), 550e-9) < 1e-15
    real = ds.single_layer_ar(550e-9, material=1.38, **kw)
    assert R_at(real, 550e-9) == pytest.approx(((1.38**2 - 1.52) / (1.38**2 + 1.52)) ** 2, rel=1e-9)
    v = ds.v_coat(550e-9, high=2.0, low=1.38, **kw)
    assert R_at(v, 550e-9) < 1e-12 and R_at(v, 550e-9) == pytest.approx(byrnes(v.stack, 550e-9)["R"], abs=1e-12)
    with pytest.raises(ValueError, match="V-coat"):
        ds.v_coat(550e-9, high=1.6, low=1.46, incident=1.0, substrate=3.5)
    q = ds.quarter_half_quarter(550e-9, outer=1.38, middle=2.1, inner=1.7, **kw)
    assert np.mean(np.asarray(tmmax.spectrum(q.stack, np.linspace(430e-9, 680e-9, 51)).R)) < 0.01


def test_library_mirrors_and_filters(x64):
    kw = {"incident": 1.0, "substrate": 1.52, "high": 2.3, "low": 1.45}
    m = ds.quarter_wave_mirror(12, 550e-9, **kw)
    Y = (2.3 / 1.45) ** 24 * 2.3**2 / 1.52
    assert R_at(m, 550e-9) == pytest.approx(((1 - Y) / (1 + Y)) ** 2, rel=1e-9)
    g = np.linspace(0.7, 1.3, 1201)
    R = np.asarray(tmmax.spectrum(ds.quarter_wave_mirror(60, 550e-9, **kw).stack, 550e-9 / g[::-1]).R[0])[::-1]
    band = g[R > 0.995]
    half = 2 / np.pi * np.arcsin(0.85 / 3.75)
    assert band.min() == pytest.approx(1 - half, abs=3e-3) and band.max() == pytest.approx(1 + half, abs=3e-3)
    long, short = (ds.edge_filter(k, 12, 550e-9, **kw) for k in ("longpass", "shortpass"))
    above, below = np.linspace(700e-9, 1000e-9, 100), np.linspace(420e-9, 465e-9, 100)
    mean = lambda spec, wl: float(np.mean(np.asarray(tmmax.spectrum(spec.stack, wl).T)))  # noqa: E731
    assert mean(long, above) > 0.9 and mean(short, below) > max(0.8, mean(long, below)) and R_at(long, 550e-9) > 0.99 and R_at(short, 550e-9) > 0.99
    assert mean(long, above) > mean(short, above)
    f = ds.fabry_perot(550e-9, mirror_pairs=5, high=2.3, low=1.45, incident=1.52, substrate=1.52)
    wl = np.linspace(540e-9, 560e-9, 401)
    T = np.asarray(tmmax.spectrum(f.stack, wl).T[0])
    assert T.max() == pytest.approx(1, abs=1e-4) and wl[np.argmax(T)] == pytest.approx(550e-9, abs=5e-11)
    assert ds.fabry_perot(550e-9, mirror_pairs=2, cavities=3, **kw).stack.n_layers == 3 * 11 + 2


def test_library_polarizer_and_ultrafast(x64):
    cube = ds.macneille_polarizer(550e-9, high=2.35, low=1.38, glass=1.7, pairs=9)
    th = np.arcsin(2.35 * 1.38 / np.hypot(2.35, 1.38) / 1.7)
    s, p = (tmmax.spectrum(cube.stack, [550e-9], [th], polarization=x) for x in "sp")
    assert float(s.T[0, 0]) < 5e-3 and float(p.T[0, 0]) > 0.95
    with pytest.raises(ValueError, match="glass index"):
        ds.macneille_polarizer(550e-9, high=2.35, low=1.38, glass=1.1, pairs=3)
    split = ds.beam_splitter_start(550e-9, high=2.0, low=1.46, glass=1.52)
    assert 0.05 < R_at(split, 550e-9, np.pi / 4, "s") < 0.8
    wl = np.linspace(740e-9, 860e-9, 121)
    kw = {"incident": 1.0, "substrate": 1.52}
    chirp = ds.chirped_mirror(2.3, 1.45, 680e-9, 950e-9, 28, **kw)
    double = ds.double_chirped_mirror(2.3, 1.45, 680e-9, 950e-9, 28, **kw)
    gdd = [np.asarray(uf.dispersion(x.stack, wl, orders=(2,), smoothness="off").gdd[0]) for x in (chirp, double)]
    assert gdd[0].mean() < 0 and gdd[1].mean() < 0 and gdd[1].std() < gdd[0].std()
    g = ds.gti(2.3, 1.45, 800e-9, front_pairs=1, spacer_halfwaves=6, back_pairs=20, **kw)
    d = uf.dispersion(g.stack, wl, orders=(2,), smoothness="off")
    assert float(d.power.min()) > 0.99 and float(jnp.abs(d.gdd).max()) > 100
