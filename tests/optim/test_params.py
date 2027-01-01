"""Parameter spaces and result type (OPT-01)."""

import ast
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tmmax.optim
from tmmax.optim import (
    CONVERGED,
    STALLED,
    Param,
    from_internal,
    internal_bounds,
    link_groups,
    make_result,
    make_space,
    physical_jacobian,
    project,
    status_name,
    to_internal,
)

P0 = {"d": np.array([80e-9, 120e-9]), "n": 1.5, "k": 0.01}


@pytest.mark.parametrize(
    "spec",
    [
        Param(),
        Param(scale=2e-9),
        Param(lower=0.0),
        Param(upper=2.0),
        Param(lower=0.0, upper=2.0),
        Param(lower=0.0, upper=2.0, transform="box"),
    ],
)
def test_round_trip(precision, spec):
    space = make_space(P0, spec)
    back = from_internal(space, to_internal(space, P0))
    for a, b in zip(jax.tree_util.tree_leaves(back), jax.tree_util.tree_leaves(P0)):
        atol = 1e-3 if spec.transform != "box" and (spec.lower is not None or spec.upper is not None) and not precision.x64 else 0
        np.testing.assert_allclose(a, b, rtol=precision.tol(2e-3, 1e-7), atol=atol)
        assert a.dtype == precision.real


def test_bounds_hold_for_any_internal_value(precision):
    u = 5 * jax.random.normal(jax.random.key(0), (1000, 1))
    both = make_space({"x": 1.5}, Param(lower=1.0, upper=2.0))
    x = jax.vmap(lambda u: from_internal(both, u)["x"])(u)
    assert (x >= 1).all() and (x <= 2).all()
    low = make_space({"x": 1.5}, Param(lower=1.0))
    assert (jax.vmap(lambda u: from_internal(low, u)["x"])(u) >= 1).all()
    box = make_space({"x": 1.5}, Param(lower=1.0, upper=2.0, transform="box"))
    x = jax.vmap(lambda u: from_internal(box, project(box, u))["x"])(u)
    assert x.min() == 1 and x.max() == 2
    lo, hi = internal_bounds(both)
    assert np.isinf(lo).all() and np.isinf(hi).all()


def test_start_on_a_bound_is_finite(precision):
    space = make_space({"x": 1.0}, Param(lower=1.0, upper=2.0))
    assert np.isfinite(to_internal(space, {"x": 1.0})).all()


def test_links_and_fixed_values(precision):
    d0 = np.array([60e-9, 100e-9] * 7 + [60e-9])
    space = make_space({"d": d0, "n": 2.0}, {"d": Param(lower=0, upper=1e-6, link=["H", "L"] * 7 + ["H"]), "n": Param(fixed=True)})
    assert space.n_free == 2 and link_groups("HLH") == (0, 1, 0)

    def loss(u):
        p = from_internal(space, u)
        return jnp.sum((p["d"] * 1e7 - jnp.arange(15) / 10) ** 2) * p["n"]

    u = to_internal(space, {"d": d0, "n": 2.0})
    for _ in range(50):
        u = u - 0.1 * jax.grad(loss)(u)
    out = from_internal(space, u)
    assert (out["d"][::2] == out["d"][0]).all() and (out["d"][1::2] == out["d"][1]).all()
    assert out["n"] == precision.real(2.0) and out["d"][0] != d0[0]


def test_auto_scale_improves_conditioning(x64):
    p0 = {"d": 1e-7, "n": 1.5, "k": 1e-2}
    A = np.random.default_rng(0).normal(size=(20, 3)) @ np.diag([1e7, 1.0, 1e2])
    f = lambda p: A @ jnp.stack([p["d"], p["n"], p["k"]])  # noqa: E731
    cond = []
    for scale in (1.0, "auto"):
        space = make_space(p0, Param(scale=scale))
        J = jax.jacfwd(lambda u: f(from_internal(space, u)))(to_internal(space, p0))
        cond.append(np.linalg.cond(J.T @ J))
    assert cond[0] > 1e10 and cond[1] < 1e4


def test_transforms(x64):
    traces = []

    @jax.jit
    def f(space, u):
        traces.append(1)
        return from_internal(space, u)["n"]

    for upper in (2.0, 3.0):
        space = make_space(P0, Param(lower=0.0, upper=upper))
        f(space, jnp.zeros(4))
    assert len(traces) == 1
    u = jax.random.normal(jax.random.key(1), (8, 4))
    assert jax.vmap(lambda u: from_internal(space, u)["d"])(u).shape == (8, 2)
    J = physical_jacobian(space, u[0])
    h = 1e-6
    x = lambda u: jnp.concatenate([jnp.ravel(v) for v in jax.tree_util.tree_leaves(from_internal(space, u))])  # noqa: E731
    fd = jnp.stack([(x(u[0] + h * e) - x(u[0] - h * e)) / (2 * h) for e in jnp.eye(4)], axis=1)
    np.testing.assert_allclose(J, fd, atol=1e-8)


def test_errors():
    for spec, text in (
        (Param(lower=2.0, upper=3.0), "outside"),
        (Param(lower=1.0, upper=1.0), "bounds|below"),
        (Param(transform="magic"), "transform"),
        (Param(transform="sigmoid"), "both bounds"),
    ):
        with pytest.raises(ValueError, match=text):
            make_space({"x": 1.5}, spec)
    with pytest.raises(TypeError, match="real floating point"):
        make_space({"x": np.array([1, 2])})
    with pytest.raises(ValueError, match="labels"):
        make_space({"x": np.ones(3)}, Param(link=["a"]))


def test_result(precision):
    r = make_result({"x": jnp.ones(2)}, 0.5, 3, CONVERGED)
    assert r.converged and r.n_steps.dtype == jnp.int32 and r.history.shape == (0,) and status_name(STALLED) == "stalled"
    batch = jax.vmap(lambda v: make_result(v, v, 1, STALLED))(jnp.arange(3.0))
    assert batch.converged.tolist() == [False] * 3


def test_optim_imports_no_physics():
    allowed = {"jax", "numpy", "__future__", "typing", "dataclasses", "functools", "math", "importlib", "scipy"}
    for path in Path(tmmax.optim.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                assert {a.name.split(".")[0] for a in node.names} <= allowed, path
            elif isinstance(node, ast.ImportFrom):
                assert node.level == 1 or node.module.split(".")[0] in allowed, path
