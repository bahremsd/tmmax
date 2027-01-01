"""Levenberg-Marquardt and covariance (OPT-02)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.optimize
from optim import _models as m

from tmmax.optim import (
    CONVERGED,
    MAX_STEPS,
    NON_FINITE,
    Param,
    confidence_interval,
    covariance,
    levenberg_marquardt,
    lm_fit,
    make_space,
)

FILM0 = {"d": 310e-9, "a": 1.9, "b": 0.02, "k": 0.01}


def test_linear_model(x64):
    rng = np.random.default_rng(0)
    X, b = rng.normal(size=(30, 3)), np.array([1.0, -2.0, 0.5])
    y = X @ b + 0.1 * rng.normal(size=30)
    fn = lambda p, data: data[0] @ p - data[1]  # noqa: E731
    out, cov = lm_fit(fn, np.ones(3), (jnp.asarray(X), jnp.asarray(y)))
    best = np.linalg.lstsq(X, y, rcond=None)[0]
    np.testing.assert_allclose(out.params, best, rtol=1e-9)
    s2 = np.sum((X @ best - y) ** 2) / 27
    np.testing.assert_allclose(cov.cov_x, s2 * np.linalg.inv(X.T @ X), rtol=1e-8)
    assert out.converged and int(cov.rank) == 3 and int(cov.dof) == 27


@pytest.mark.parametrize("model, data", [(m.misra1a, m.MISRA1A), (m.thurber, m.THURBER)], ids=["Misra1a", "Thurber"])
@pytest.mark.parametrize("start", [0, 1])
def test_nist_certified_values(x64, model, data, start):
    xy = {"x": jnp.asarray(data["x"]), "y": jnp.asarray(data["y"])}
    out = lm_fit(model, np.array(data["starts"][start]), xy, max_steps=200, ftol=1e-14, xtol=1e-13)[0]
    np.testing.assert_allclose(out.params, data["certified"], rtol=1e-6)
    assert float(out.value) == pytest.approx(data["rss"], rel=1e-9) and out.converged


def test_film_fit_equals_scipy(x64):
    data = m.film_data(noise=1e-3)
    out, cov = lm_fit(m.film_residual, FILM0, data)
    keys = list(FILM0)

    def model(wl, *p):
        return np.asarray(m.film_T(dict(zip(keys, (p[0] * 1e-7, *p[1:]))), wl))

    popt, pcov = scipy.optimize.curve_fit(model, np.asarray(data["wl"]), np.asarray(data["T"]), p0=[3.1, 1.9, 0.02, 0.01], xtol=1e-12, ftol=1e-12)
    best = np.array([out.params[k] for k in keys]) * [1e7, 1, 1, 1]
    np.testing.assert_allclose(best, popt, rtol=1e-5)
    order = np.argsort(np.argsort(sorted(keys)))
    se = np.asarray(cov.se_x)[[sorted(keys).index(k) for k in keys]] * [1e7, 1, 1, 1]
    np.testing.assert_allclose(se, np.sqrt(np.diag(pcov)), rtol=1e-3)
    assert order.size == 4


def test_units_do_not_change_the_answer(x64):
    data = m.film_data(noise=1e-3)
    a = lm_fit(m.film_residual, FILM0, data)[0].params["d"]
    nm = lambda p, data: m.film_residual({**p, "d": p["d"] * 1e-9}, data)  # noqa: E731
    b = lm_fit(nm, {**FILM0, "d": 310.0}, data)[0].params["d"]
    assert float(a) * 1e9 == pytest.approx(float(b), rel=1e-6)


def test_active_bounds(precision):
    x = jnp.linspace(0, 1, 11)
    fn = lambda p, x: p["a"] * x - x + p["c"]  # noqa: E731
    out = lm_fit(fn, {"a": 0.2, "c": 0.1}, x, {"a": Param(lower=0.0, upper=0.5, transform="box"), "c": Param()})[0]
    assert out.params["a"] == 0.5 and out.converged
    assert float(out.params["c"]) == pytest.approx(0.25, abs=1e-4)
    smooth = lm_fit(fn, {"a": 0.2, "c": 0.1}, x, {"a": Param(lower=0.0, upper=0.5), "c": Param()})[0]
    assert float(smooth.params["a"]) == pytest.approx(0.5, abs=1e-2)


def test_status_codes(x64):
    data = m.film_data()
    assert lm_fit(m.film_residual, FILM0, data, max_steps=2)[0].status == MAX_STEPS
    bad = {**data, "T": data["T"].at[3].set(jnp.nan)}
    assert lm_fit(m.film_residual, FILM0, bad)[0].status == NON_FINITE
    flat = lm_fit(lambda p, _: jnp.ones(5) + 0 * p["x"], {"x": 1.0})[0]
    assert flat.status == CONVERGED and flat.params["x"] == 1.0
    traced = lm_fit(m.film_residual, FILM0, data, record_history=True)[0]
    used = traced.history[: int(traced.n_steps)]
    assert (jnp.diff(used) <= 0).all() and np.isnan(traced.history[-1])


def test_rank_deficient_problem(x64):
    x = jnp.linspace(0, 1, 9)
    out, cov = lm_fit(lambda p, x: (p["a"] + p["b"]) * x - 2 * x, {"a": 0.3, "b": 0.4}, x)
    assert int(cov.rank) == 1 and np.isfinite(cov.cov_x).all() and out.value < 1e-15


def test_batching_and_float32(f32):
    data = m.film_data(noise=1e-3)
    space = make_space(FILM0)
    fit = lambda d: levenberg_marquardt(m.film_residual, {**FILM0, "d": d}, data, space=space)  # noqa: E731
    starts = jnp.array([290e-9, 300e-9, 312e-9])
    a, b = jax.vmap(fit)(starts), jax.lax.map(fit, starts)
    np.testing.assert_allclose(a.params["d"], b.params["d"], rtol=1e-4)
    np.testing.assert_allclose(a.params["d"], 300e-9, rtol=5e-3)
    cov = covariance(m.film_residual, jax.tree_util.tree_map(lambda x: x[0], a.params), data, space=space)
    assert np.isfinite(cov.se_x).all()


@pytest.mark.slow
def test_interval_coverage(x64):
    space = make_space(FILM0)
    clean = m.film_data()
    sigma = 2e-3

    def one(key):
        data = {**clean, "T": clean["T"] + sigma * jax.random.normal(key, clean["T"].shape), "sigma": sigma}
        out = levenberg_marquardt(m.film_residual, m.TRUE_FILM, data, space=space)
        cov = covariance(m.film_residual, out.params, data, space=space)
        return jnp.stack([out.params[k] for k in sorted(FILM0)]), cov.se_x

    x, se = jax.lax.map(one, jax.random.split(jax.random.key(0), 400))
    from scipy.stats import t

    truth = np.array([m.TRUE_FILM[k] for k in sorted(FILM0)])
    inside = (np.abs(x - truth) <= t.ppf(0.95, 117) * se).mean(0)
    assert ((inside > 0.86) & (inside < 0.94)).all()


def test_confidence_interval(x64):
    out, cov = lm_fit(m.film_residual, FILM0, m.film_data(noise=1e-3))
    x = jnp.stack([out.params[k] for k in sorted(FILM0)])
    lo, hi = confidence_interval(x, cov, 0.95)
    np.testing.assert_allclose((hi - lo) / 2 / cov.se_x, 1.9804, rtol=1e-3)
