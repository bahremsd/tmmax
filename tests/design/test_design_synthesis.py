"""Topology, needles, robust design, families, reports and files (DES-07 to DES-11, DES-14)."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import tmmax
from tmmax import design as ds
from tmmax import manufacturing as mf
from tmmax.stack import Stack

WL = np.linspace(400e-9, 800e-9, 21)
MATERIALS = tuple(tmmax.Constant(n, k) for n, k in ((1.0, 0.0), (2.3, 0.0), (1.45, 0.0), (1.7, 0.05), (1.52, 0.0)))


def make(ids, d, n_max=None):
    s = Stack(MATERIALS, jnp.asarray([0, *ids, 4], jnp.int32), jnp.asarray(d, float), ())
    return ds.design_from_stack(s, n_max=n_max)


def R(design):
    return np.asarray(tmmax.spectrum(design.stack, WL, [0.0, 0.7], polarization="p").R)


# ---- topology --------------------------------------------------------------------------------------------------------


def test_issue_44_split_layers(precision):
    lists = [["Air", "Air", "Air", "Air", "SiO2", "Air"], ["Air", "SiO2", "Air"]]
    a = ds.design_from_lists(lists[0], [1e-7, 2e-7, 5e-8, 3e-7])
    b = ds.design_from_lists(lists[1], [3e-7])
    merged = ds.merge_adjacent(a)
    assert int(ds.n_layers(merged)) == 2  # the air on top is still a layer of the incidence medium
    np.testing.assert_allclose(R(merged), R(b), atol=precision.tol(1e-5, 1e-12))
    names, d = ds.to_lists(b)
    assert names == lists[1] and d.shape == (1,)


@settings(max_examples=25, deadline=None)
@given(data=st.data())
def test_topology_keeps_the_optics(data):
    n = data.draw(st.integers(1, 5))
    ids = data.draw(st.lists(st.integers(1, 3), min_size=n, max_size=n))
    d = [x * 1e-9 for x in data.draw(st.lists(st.integers(1, 200), min_size=n, max_size=n))]
    a = make(ids, d, 12)
    ds.check_design(a)
    np.testing.assert_allclose(R(a), R(make(ids, d)), atol=1e-7)
    merged = ds.merge_adjacent(a)
    ds.check_design(merged)
    np.testing.assert_allclose(R(merged), R(a), atol=2e-5)
    assert float(ds.total_thickness(merged)) == pytest.approx(float(ds.total_thickness(a)), rel=1e-5)
    runs = 1 + sum(x != y for x, y in zip(ids, ids[1:]))
    assert int(ds.n_layers(merged)) == runs
    j, frac = data.draw(st.integers(0, n - 1)), data.draw(st.floats(0.05, 0.95))
    grown = ds.insert_layer(a, j, frac, 2, 0.0)
    ds.check_design(grown)
    assert int(ds.n_layers(grown)) == n + 2
    np.testing.assert_allclose(R(grown), R(a), atol=2e-5)
    back = ds.reverse(ds.reverse(a))
    np.testing.assert_array_equal(back.stack.thickness, a.stack.thickness)
    np.testing.assert_array_equal(ds.remove_thin(merged, 0.0).stack.layout, merged.stack.layout)


def test_insert_on_top_and_remove(x64):
    a = make([1, 2, 1], [5e-8, 6e-8, 7e-8], 8)
    insert = jax.jit(ds.insert_layer)
    b = insert(a, jnp.asarray(-1), 0.0, 2, 1e-9)
    assert b.stack.layout[1:5].tolist() == [2, 1, 2, 1] and float(b.stack.thickness[0]) == 1e-9
    c = ds.remove_thin(b, 2e-9)
    for x, y in zip(jax.tree_util.tree_leaves(c), jax.tree_util.tree_leaves(a)):
        np.testing.assert_array_equal(x, y)
    empty = ds.bare_substrate(1.0, 1.52, n_max=4)
    assert int(ds.n_layers(empty)) == 0 and bool(ds.can_insert(empty, 2)) and not bool(ds.can_insert(empty, 3))
    one = ds.insert_layer(empty, -1, 0.0, 1, 5e-8)
    assert int(ds.n_layers(one)) == 1 and ds.grow(one).active.shape == (8,)
    assert insert._cache_size() == 1
    insert(a, jnp.asarray(1), 0.3, 1, 1e-9)
    assert insert._cache_size() <= 2


def test_padding_has_no_gradient(x64):
    a = make([1, 2], [5e-8, 6e-8], 6)
    f = lambda d: tmmax.spectrum(a.stack.with_thickness(d), WL).R.sum()  # noqa: E731
    g = jax.grad(f)(a.stack.thickness)
    np.testing.assert_allclose(g[2:], 0, atol=1e-9 * float(jnp.abs(g).max()))
    assert float(ds.total_optical_thickness(a, 550e-9)) == pytest.approx(2.3 * 5e-8 + 1.45 * 6e-8)
    with pytest.raises(ValueError, match="compact"):
        ds.check_design(a._replace(active=a.active[::-1]))
    with pytest.raises(ValueError, match="coherent"):
        ds.design_from_stack(tmmax.make_stack([1.0, 1.5, 1.0], [1e-3], incoherent=[True]))


# ---- needles ---------------------------------------------------------------------------------------------------------


def targets(pol="u", angle=0.0):
    return ds.compile_targets([ds.spectral_target("R", np.linspace(450e-9, 700e-9, 11), 0.0, tol=0.01, polarization=pol, angle=angle)])


def test_needle_count_and_mask(x64):
    a = make([1, 2], [5e-8, 6e-8])
    m = ds.needle_map(a, targets(), candidates=[1, 2], slots_per_layer=2)
    assert m.derivative.shape == (2 + 2 * 2 * 2,) and int(m.valid.sum()) == 4
    top = [(int(k), bool(v)) for k, v in zip(m.material[:2], m.valid[:2])]
    assert top == [(1, False), (2, True)]
    padded = ds.needle_map(ds.pad(a, 5), targets(), candidates=[1, 2], slots_per_layer=2)
    assert int(padded.valid.sum()) == 4
    np.testing.assert_allclose(padded.derivative[:10][np.asarray(m.valid)], m.derivative[np.asarray(m.valid)], rtol=1e-9)


@pytest.mark.parametrize(("pol", "angle"), [("s", 0.0), ("p", np.pi / 4)])
def test_needle_function_against_real_needles(x64, pol, angle):
    a, t = make([1, 2, 3], [5e-8, 6e-8, 9e-8], 8), targets(pol, angle)  # the last host absorbs
    m = ds.needle_map(a, t, candidates=[1, 2], slots_per_layer=4)
    base = float(ds.merit(a.stack, t))
    slots = np.flatnonzero(np.asarray(m.valid))
    for i in slots[:: max(1, len(slots) // 8)]:

        def slope(delta, i=i):
            b = ds.insert_layer(a, m.layer[i], m.frac[i], m.material[i], delta)
            return (float(ds.merit(b.stack, t)) - base) / delta

        numeric = 2 * slope(5e-13) - slope(1e-12)
        assert float(m.derivative[i]) == pytest.approx(numeric, rel=2e-4, abs=1e-4 * float(jnp.abs(m.derivative).max()))
    layer, frac, material, best = ds.best_needle(m, a, t)
    assert float(best) <= float(jnp.min(jnp.where(m.valid, m.derivative, jnp.inf)))
    assert 0 <= float(frac) <= 1 and int(material) in (1, 2) and int(layer) < 3


def test_needle_synthesis(x64):
    start, ids = ds.add_candidates(make([2], [600e-9], 8), [2.3, 1.45])
    assert ids.tolist() == [1, 2] and len(start.stack.materials) == 5
    _, new = ds.add_candidates(start, [1.9])
    assert new.tolist() == [5]
    t = targets()
    out = ds.needle_optimize(start, t, candidates=ids, wavelength0=550e-9, max_insertions=2, d_remove=2e-9, refine_kw={"max_steps": 60})
    merits = [float(s.merit) for s in out.steps]
    assert len(merits) >= 2 and merits[-1] < 0.5 * merits[0] and (np.diff(merits) < 0).all()
    assert int(ds.n_layers(out.best)) >= 3
    ds.check_design(out.best)
    assert float(ds.merit(out.best.stack, t)) == pytest.approx(min(merits), rel=1e-12)


# ---- families --------------------------------------------------------------------------------------------------------


def _family(merit, layers, optical):
    k = len(merit)
    return ds.DesignFamily(None, jnp.asarray(merit, float), jnp.asarray(layers), jnp.asarray(optical, float), jnp.ones(k), jnp.zeros(k, jnp.int32))


def test_pareto_by_hand():
    f = _family([5, 3, 3.5, 1, 1.2, 6], [1, 2, 3, 5, 4, 2], [1, 2, 3, 6, 7, 1.5])
    assert ds.pareto_front(f).tolist() == [True, True, False, True, True, False]
    assert ds.pareto_front(f, keys=("merit",)).tolist() == [False, False, False, True, False, False]
    assert int(ds.select_design(f, n_layers_max=4)) == 4 and int(ds.select_design(f, merit_max=0.5)) == -1
    assert jax.jit(ds.pareto_front)(f).tolist() == ds.pareto_front(f).tolist()


@settings(max_examples=30, deadline=None)
@given(st.lists(st.tuples(st.integers(0, 5), st.integers(0, 5)), min_size=2, max_size=12))
def test_pareto_properties(points):
    x = np.array(points)
    front = np.asarray(ds.pareto_front(_family(x[:, 0], x[:, 1], np.zeros(len(x)))))
    dominates = lambda a, b: (a <= b).all() and (a < b).any()  # noqa: E731
    for i in range(len(x)):
        beaten = any(dominates(x[j], x[i]) for j in range(len(x)))
        assert front[i] == (not beaten)


def test_gradual_evolution(x64):
    t = targets()
    start, ids = ds.add_candidates(ds.bare_substrate(1.0, 1.52, n_max=6), [2.3, 1.45])
    family = ds.gradual_evolution(
        start, t, candidates=ids, wavelength0=550e-9, max_steps=2, eliminate=False, d_remove=2e-9, refine_kw={"max_steps": 100}
    )
    grown = np.asarray(family.merit)
    assert (np.diff(grown) < 0).all() and grown[-1] < 0.6 * grown[1] and int(family.n_layers[-1]) >= 3 and family.kind.tolist()[0] == 0
    assert set(ds.family_summary(family)) >= {"merit", "n_layers"}
    six = make([1, 2, 1, 2, 1, 2], [20e-9, 40e-9, 60e-9, 5e-9, 70e-9, 90e-9])
    smaller, _ = ds.eliminate_one(six, t, refine_kw={"max_steps": 0})
    brute = [float(ds.merit(ds.merge_adjacent(six._replace(active=six.active & (jnp.arange(6) != j))).stack, t)) for j in range(6)]
    assert float(ds.merit(smaller.stack, t)) <= min(brute) * (1 + 1e-9) and int(ds.n_layers(smaller)) <= 5


# ---- robust ----------------------------------------------------------------------------------------------------------


def test_robust_merit(x64):
    s, t, key = make([2, 1], [90e-9, 20e-9]).stack, targets(), jax.random.key(0)
    model = mf.RelativeNormal(1e-3)
    big = ds.expected_merit(s, t, model, key, n_samples=20000)
    second = float(ds.robust_merit(s, t, model, risk="second_order"))
    assert second - float(big.nominal) == pytest.approx(float(big.mean - big.nominal), abs=4 * float(big.sem))
    for risk in ("mean", "mean_std", "cvar", "second_order"):
        f = lambda d, risk=risk: ds.robust_merit(s.with_thickness(d * 1e-9), t, mf.RelativeNormal(0.02), key, risk=risk, n_samples=16)  # noqa: E731
        assert float(f(s.thickness * 1e9)) == float(f(s.thickness * 1e9))
        d, h = s.thickness * 1e9, 1e-3
        e = jnp.asarray([h, 0.0])
        assert float(jax.grad(f)(d)[0]) == pytest.approx(float(f(d + e) - f(d - e)) / (2 * h), rel=1e-5)
    order = [float(ds.robust_merit(s, t, mf.RelativeNormal(0.02), key, risk=r, n_samples=64)) for r in ("mean", "mean_std", "cvar")]
    assert order[0] < order[1] and order[0] < order[2]
    with pytest.raises(ValueError, match="risk"):
        ds.robust_merit(s, t, model, key, risk="median")


def test_robust_refine(x64):
    """Near its zero R grows like (d - d0)^2, and E[(d (1 + s e) - d0)^2] is smallest at d0 / (1 + s^2)."""
    n1, wl0, sigma = 1.52**0.5, 550e-9, 0.1
    d0 = wl0 / 4 / n1
    s = tmmax.make_stack([1.0, n1, 1.52], [d0])
    t = ds.compile_targets([ds.spectral_target("R", wl0, 0.0)])
    model = mf.RelativeNormal(sigma)
    out = ds.robust_refine(s, t, model, jax.random.key(1), risk="mean", n_samples=8192, n_rounds=1, steps_per_round=50, bounds=(0.0, 200e-9))
    assert float(out.stack.thickness[0]) / d0 == pytest.approx(1 / (1 + sigma**2), abs=3 * sigma / 8192**0.5)
    before = ds.expected_merit(s, t, model, jax.random.key(9), n_samples=8192)
    after = ds.expected_merit(out.stack, t, model, jax.random.key(9), n_samples=8192)
    assert float(after.mean) < float(before.mean) and float(out.nominal) > 0 and int(out.validation.n_samples) == 4096


# ---- reports and files -----------------------------------------------------------------------------------------------


def test_report(x64, tmp_path):
    spec = ds.quarter_wave_mirror(3, 550e-9, high=2.3, low=1.45, incident=1.0, substrate=1.52)
    t = targets()
    r = ds.design_report(spec.stack, wavelength0=550e-9, tset=t, sigma=1e-9)
    np.testing.assert_allclose(r.table.qwot, 1, rtol=1e-12)
    assert r.table.names[0] == "n=2.3" and r.n_layers == 7 and r.merit_total == pytest.approx(float(ds.merit(spec.stack, t)))
    assert sorted(r.ranking.tolist()) == list(range(7))
    up, down = (ds.layer_table(spec.stack, 550e-9, order=o) for o in ("deposition", "stack"))
    np.testing.assert_array_equal(up.thickness, down.thickness[::-1])
    text = ds.format_report(r)
    assert "7 layers" in text and "deposited first" in text and "QWOT @ 550 nm" in text and "most critical" in text
    ds.write_report(tmp_path / "r.md", r)
    assert "| no | material |" in (tmp_path / "r.md").read_text()


@pytest.mark.parametrize("suffix", ["json", "csv", "txt"])
def test_design_files(x64, tmp_path, suffix):
    s = tmmax.make_stack(["Air", "TiO2", 1.46, "TiO2", 1.52 + 0.001j], [58.123456789e-9, 94e-9, 60e-9])
    path = tmp_path / f"a.{suffix}"
    ds.save_design(path, s, wavelength0=550e-9)
    back, info = ds.load_design(path)
    np.testing.assert_allclose(back.thickness, s.thickness, rtol=1e-9)
    np.testing.assert_allclose(tmmax.spectrum(back, WL).R, tmmax.spectrum(s, WL).R, atol=1e-9)
    if suffix != "csv":
        assert info["wavelength0"] == 550e-9


def test_design_file_errors(tmp_path):
    with pytest.raises(ValueError, match="no such"):
        ds.load_design(tmp_path / "x.json")
    s = tmmax.make_stack([1.0, 1.46, 1.52], [1e-7])
    with pytest.raises(ValueError, match="format"):
        ds.save_design(tmp_path / "x.docx", s)
    with pytest.raises(ValueError, match="wavelength0"):
        ds.save_design(tmp_path / "x.txt", s)
    (tmp_path / "bad.csv").write_text("material,thickness_nm,incoherent\n1.0,,\n1.46,abc,0\n1.52,,\n")
    with pytest.raises(ValueError, match="line 3"):
        ds.load_design(tmp_path / "bad.csv")
    thick = tmmax.make_stack([1.0, 1.46, 1.5, 1.0], [1e-7, 1e-3], incoherent=[False, True])
    ds.save_design(tmp_path / "t.json", thick, meta={"run": 17})
    back, info = ds.load_design(tmp_path / "t.json")
    assert back.incoherent == (False, True) and info["run"] == 17 and json.loads((tmp_path / "t.json").read_text())["format"]
