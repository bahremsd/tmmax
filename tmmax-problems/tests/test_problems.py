import json
from importlib import resources

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import tmm
import tmmax_problems as tp
from tmmax_problems.api import references
from tmmax_problems.invrs import challenge

NAMES = sorted(tp.PROBLEMS)


@pytest.mark.parametrize("name", NAMES)
def test_loss(name):
    problem = tp.PROBLEMS[name]()
    tp.validate_problem(problem)
    x = tp.init_params(problem, jax.random.key(0))
    assert x.shape == (problem.n_params,)
    np.testing.assert_array_equal(x, tp.init_params(problem, jax.random.key(0)))
    value, g = jax.jit(jax.value_and_grad(tp.loss))(x, problem)
    assert np.isfinite(value) and np.isfinite(g).all() and np.abs(g).max() > 0
    h = 1e-6
    i = int(np.argmax(np.abs(g)))
    assert float(g[i]) == pytest.approx(float(tp.loss(x.at[i].add(h), problem) - tp.loss(x.at[i].add(-h), problem)) / (2 * h), rel=1e-5)
    many = jax.vmap(tp.loss, (0, None))(jnp.stack([x, 1 - x]), problem)
    np.testing.assert_allclose(many, [value, tp.loss(1 - x, problem)], rtol=1e-9)
    assert float(tp.metrics(x, problem)["loss"]) == pytest.approx(float(value))
    np.testing.assert_allclose(tp.to_params(problem, tp.to_thickness(problem, x)), x, atol=1e-12)


@pytest.mark.parametrize("name", NAMES)
def test_references(name):
    problem = tp.PROBLEMS[name]()
    stored = json.loads((resources.files("tmmax_problems") / "reference" / f"{name}.json").read_text())
    random = float(jnp.median(tp.random_losses(problem, jax.random.key(0), 1000)))
    assert random == pytest.approx(stored["median_random_loss"], rel=1e-6)
    for r in references(name):
        assert float(tp.loss(tp.to_params(problem, r.thickness), problem)) == pytest.approx(r.loss, rel=1e-6)
        assert r.loss < 0.5 * random
    best = min(r.loss for r in references(name))
    assert float(tp.regret(best, problem, median_random=random)) == 0 and float(tp.regret(random, problem, median_random=random)) == pytest.approx(1)


def test_mirror_against_formula_and_byrnes():
    problem = tp.bragg_mirror(n_layers=21)
    d = 550e-9 / 4 / np.array([2.35, 1.45] * 10 + [2.35])
    stack = problem.template.with_thickness(jnp.asarray(d))
    from tmmax import spectrum

    Y = 2.35**2 / 1.52 * (2.35 / 1.45) ** 20
    assert float(spectrum(stack, [550e-9]).R[0, 0]) == pytest.approx(((1 - Y) / (1 + Y)) ** 2, abs=1e-12)
    wl = np.asarray(problem.data.wavelengths)[::10]
    byrnes = [tmm.coh_tmm("s", [1.0, *[2.35, 1.45] * 10, 2.35, 1.52], [np.inf, *d, np.inf], 0, w)["R"] for w in wl]
    np.testing.assert_allclose(spectrum(stack, wl).R[0], byrnes, atol=1e-12)


def test_adapter_and_checks():
    problem = tp.ar_coating_glass(n_layers=3)
    c = challenge(problem)
    params = c.component.init(jax.random.key(1))
    response = c.component.response(params)
    assert float(c.loss(response)) == float(tp.loss(params["density"], problem)) and "mean_R" in c.metrics(response, params, {})
    import dataclasses

    with pytest.raises(ValueError, match="limits"):
        tp.validate_problem(dataclasses.replace(problem, upper=problem.lower))
