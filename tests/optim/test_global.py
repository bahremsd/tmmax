"""Multistart, grid scans, differential evolution, terms and adapters (OPT-03 to OPT-06)."""

import builtins

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from optim import _models as m

from tmmax import optim
from tmmax.optim import Param, Term, make_space

SPECS = {"d": Param(lower=20e-9, upper=2000e-9), "a": Param(fixed=True), "b": Param(fixed=True), "k": Param(fixed=True)}


def test_random_starts(precision):
    space = make_space({"d": 1e-7, "n": 1.5}, specs := {"d": Param(lower=1e-8, upper=1e-6), "n": Param(lower=1.0, upper=3.0)})
    for scheme in ("uniform", "quasi-opposite"):
        u = optim.random_starts(jax.random.key(0), specs, 33, space=space, scheme=scheme)
        x = jax.vmap(lambda u: optim.from_internal(space, u))(u)
        assert u.shape == (33, 2) and (x["d"] >= 1e-8).all() and (x["d"] <= 1e-6).all() and x["n"].std() > 0.3
        np.testing.assert_array_equal(u, optim.random_starts(jax.random.key(0), specs, 33, space=space, scheme=scheme))
    logs = optim.random_starts(jax.random.key(0), specs, 500, space=space, log=True)
    d = jax.vmap(lambda u: optim.from_internal(space, u)["d"])(logs)
    assert float(jnp.median(d)) == pytest.approx(1e-7, rel=0.3)
    with pytest.raises(ValueError, match="finite"):
        optim.random_starts(jax.random.key(0), {"d": Param(), "n": None}, 3, space=space)


def test_grid_then_lm_finds_every_thickness(x64):
    space = make_space({**m.TRUE_FILM}, SPECS)
    grid = jnp.arange(20e-9, 2000e-9, 20e-9)

    @jax.jit
    def solve(data):
        scan = optim.grid_scan(m.film_residual, m.TRUE_FILM, {"d": grid}, data, space=space, top_k=4)
        return optim.multistart(optim.levenberg_marquardt, m.film_residual, scan.u, data, space=space, chunk_size=4)

    truth = np.random.default_rng(0).uniform(20e-9, 2000e-9, 50)
    for i, d in enumerate(truth):
        out = solve(m.film_data(noise=2e-3 * (i % 2), seed=i, true={"d": d}))
        assert abs(float(out.best.params["d"]) - d) < 1e-9


def test_multistart_bookkeeping(precision):
    space = make_space({"x": 1.0})
    fn = lambda p, _: jnp.stack([jnp.where(p["x"] > 3, jnp.nan, p["x"] ** 2 - 1), 0.1 * (p["x"] - 1)])  # noqa: E731
    out = optim.multistart(optim.levenberg_marquardt, fn, jnp.array([[-1.2], [4.0], [0.8]]), space=space)
    assert out.order.tolist()[0] == 2 and out.order.tolist()[-1] == 1
    assert float(out.best.params["x"]) == pytest.approx(1, abs=1e-3)
    assert float(optim.hit_rate(out, atol=1e-6)) == pytest.approx(1 / 3)
    vmapped = optim.multistart(optim.levenberg_marquardt, fn, jnp.array([[-1.2], [0.8]]), space=space, chunk_size="all")
    np.testing.assert_allclose(vmapped.all.params["x"][1], out.all.params["x"][2], rtol=1e-4)


def test_grid_scan_monotone_and_two_axes(precision):
    space = make_space({"x": 0.0, "y": 0.0})
    fn = lambda p, _: jnp.stack([p["x"], p["y"] - 1])  # noqa: E731
    scan = optim.grid_scan(fn, {"x": 0.0, "y": 0.0}, {"x": jnp.arange(1.0, 5), "y": jnp.arange(0.0, 3)}, space=space, top_k=2)
    assert scan.grid_cost.shape == (4, 3) and scan.u[0].tolist() == [1, 1] and scan.cost[0] == 1


def rastrigin(p, _):
    x = p["x"]
    return jnp.sum(x**2 - 10 * jnp.cos(2 * jnp.pi * x) + 10)


def test_differential_evolution_and_memetic(x64):
    specs = {"x": Param(lower=-5.12, upper=5.12)}
    p0 = {"x": np.full(4, 3.3)}
    space = optim.global_space(p0, specs)
    out = jax.jit(lambda k: optim.differential_evolution(k, rastrigin, p0, space=space, generations=300))(jax.random.key(1))
    assert out.opt.value < 1e-2 and (jnp.diff(out.opt.history) <= 0).all() and out.population.shape == (64, 4)
    np.testing.assert_allclose(rastrigin(out.opt.params, None), out.opt.value, rtol=1e-12)
    polished = optim.memetic(jax.random.key(1), rastrigin, p0, space=space, polish="lbfgs", generations=100)
    assert polished.opt.value < 1e-10
    residual = lambda p, _: jnp.stack([10 * (p["x"][1] - p["x"][0] ** 2), 1 - p["x"][0]])  # noqa: E731
    rosen = optim.memetic(
        jax.random.key(0), residual, {"x": np.zeros(2)}, space=optim.global_space({"x": np.zeros(2)}, specs), generations=40, pop_size=16
    )
    np.testing.assert_allclose(rosen.opt.params["x"], 1, atol=1e-8)
    with pytest.raises(ValueError, match="bound"):
        optim.global_space(p0, {"x": Param(lower=0.0)})


def test_reductions(x64):
    x = jnp.array([0.2, 0.9, 1.0])
    for beta in (10.0, 1e4):
        assert 1.0 <= optim.smooth_max(x, beta) <= 1.0 + np.log(3) / beta + 1e-12
        assert 0.2 - np.log(3) / beta - 1e-12 <= optim.smooth_min(x, beta) <= 0.2
    assert float(jax.grad(optim.softplus_hinge)(0.0, 50.0)) == 0.5
    assert float(optim.power_mean(x, 2)) == pytest.approx(np.sqrt(np.mean(np.square(x))))
    assert float(optim.power_mean(x, 600)) == pytest.approx(1.0, abs=1e-2)
    assert float(optim.power_mean(x, 1, weights=jnp.array([0.0, 0, 2]))) == pytest.approx(1.0)
    assert np.isfinite(jax.grad(lambda x: optim.power_mean(x, 2))(jnp.zeros(3))).all()


def _mean(obs, data):
    return jnp.mean(obs["R"]) * data


def _dev(obs, data):
    return obs["R"] - data


def test_terms_and_union_grid(x64):
    grid = optim.union_grid([[5e-7, 4e-7], [4.5e-7, 5e-7]], [[0.0], [0.0, 0.5]])
    np.testing.assert_allclose(grid.wavelengths, [4e-7, 4.5e-7, 5e-7])
    f = lambda th, wl: {"R": jnp.asarray(th)[:, None] + jnp.asarray(wl)[None] * 1e6}  # noqa: E731
    obs = f(grid.angles, grid.wavelengths)
    terms = (
        Term(_mean, jnp.asarray(2.0), weight=3.0, index=(grid.angle_index[0], grid.wl_index[0])),
        Term(_dev, jnp.asarray(0.1), weight=0.5, kind="residual", index=(grid.angle_index[1], grid.wl_index[1]), needs=frozenset({"amplitudes"})),
    )
    own = f([0.0, 0.5], [4.5e-7, 5e-7])["R"] - 0.1
    expected = 3 * 2 * f([0.0], [5e-7, 4e-7])["R"].mean() + 0.5 * jnp.sum(own**2)
    assert float(optim.objective(terms, obs)) == pytest.approx(float(expected), rel=1e-12)
    np.testing.assert_allclose(optim.residuals(terms[1:], obs), np.sqrt(0.5) * own.ravel(), rtol=1e-12)
    assert optim.required_outputs(terms) == {"rt", "amplitudes"}
    with pytest.raises(ValueError, match="_mean"):
        optim.residuals(terms, obs)


def _film_loss(p, data):
    return jnp.sum(m.film_residual(p, data) ** 2)


FREE = {"d": Param(), "a": Param(), "b": Param(fixed=True), "k": Param(fixed=True)}
START = {"d": 305e-9, "a": 1.97, "b": 0.03, "k": 0.005}


def test_adapters_agree_with_lm(x64):
    data = m.film_data(noise=1e-3)
    space = make_space(START, FREE)
    best = float(optim.levenberg_marquardt(m.film_residual, START, data, space=space).value)
    pytest.importorskip("optax")
    adam = optim.optax_minimize(_film_loss, START, data, space=space, steps=1500, learning_rate=3e-3)
    assert float(adam.value) == pytest.approx(best, rel=1e-3)
    for out in (
        optim.optax_lbfgs(_film_loss, START, data, space=space),
        optim.scipy_minimize(_film_loss, START, data, space=space),
        optim.scipy_least_squares(m.film_residual, START, data, space=space),
    ):
        assert float(out.value) == pytest.approx(best, rel=1e-6)
    if pytest.importorskip("optimistix"):
        assert float(optim.optimistix_least_squares(m.film_residual, START, data, space=space).value) == pytest.approx(best, rel=1e-6)


def test_evosax_adapter(x64):
    pytest.importorskip("evosax")
    space = make_space({"x": np.full(3, 2.0)})
    out = optim.evosax_minimize(jax.random.key(0), lambda p, _: jnp.sum((p["x"] - 0.3) ** 2), {"x": np.full(3, 2.0)}, space=space)
    np.testing.assert_allclose(out.params["x"], 0.3, atol=1e-3)


def test_adapter_bounds_status_and_no_retrace(x64):
    pytest.importorskip("optax")
    space = make_space({"a": 0.2}, Param(lower=0.0, upper=0.5, transform="box"))
    loss = lambda p, x: jnp.sum((p["a"] * x - x) ** 2)  # noqa: E731
    x = jnp.linspace(0, 1, 5)
    for fit in (optim.optax_minimize, optim.scipy_minimize):
        assert float(fit(loss, {"a": 0.2}, x, space=space).params["a"]) == pytest.approx(0.5)
    assert optim.optax_minimize(loss, {"a": 0.2}, x * jnp.nan, space=space).status == optim.NON_FINITE
    assert (
        optim.scipy_minimize(_film_loss, START, m.film_data(noise=1e-3), space=make_space(START, FREE), options={"maxiter": 1}).status
        == optim.MAX_STEPS
    )
    traces = []

    def counted(p, x):
        traces.append(1)
        return loss(p, x)

    run = jax.jit(lambda x: optim.optax_minimize(counted, {"a": 0.2}, x, space=space, steps=50).value)
    run(x)
    n = len(traces)
    run(2 * x)
    assert len(traces) == n


def test_missing_optional_module(monkeypatch):
    real = builtins.__import__
    import importlib

    monkeypatch.setattr(importlib, "import_module", lambda name, *a: (_ for _ in ()).throw(ImportError(name)))
    with pytest.raises(ImportError, match="pip install optax"):
        optim.optax_minimize(lambda p, d: 0.0, {"a": 0.2}, space=make_space({"a": 0.2}))
    assert builtins.__import__ is real
