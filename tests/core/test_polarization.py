"""Static polarization values share one pass (CORE-06)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tmm

from core._stacks import WL, random_stack
from tmmax.core import STATIC_ARGNAMES, PolPair, coherent, coherent_point

solve = jax.jit(coherent, static_argnames=STATIC_ARGNAMES)


def _grid(p, seed=0, layers=5):
    nk, d = random_stack(np.random.default_rng(seed), layers)
    wl = np.linspace(0.9, 1.1, 4) * WL
    th = np.array([0.0, 0.4, 1.1])
    xi = nk[0].real * np.sin(th)[:, None] * np.ones((1, 4))
    cast = np.tile(nk, (4, 1)).astype(p.complex), d.astype(p.real), wl.astype(p.real), xi.astype(p.real)
    return cast, (nk, d, wl, th)


def test_both_equals_two_calls(precision):
    args, _ = _grid(precision)
    pair = solve(*args, polarization="both", outputs=frozenset({"rt", "back"}))
    assert isinstance(pair, PolPair)
    ulp = 8 * np.finfo(precision.real).eps
    for pol in "sp":
        one = solve(*args, polarization=pol, outputs=frozenset({"rt", "back"}))
        for a, b in zip(jax.tree_util.tree_leaves(getattr(pair, pol)), jax.tree_util.tree_leaves(one)):
            np.testing.assert_allclose(a, b, rtol=0, atol=ulp)


def test_unpolarized_vs_byrnes(precision):
    args, (nk, d, wl, th) = _grid(precision, seed=2)
    u = solve(*args, polarization="u")
    assert u.r is None and u.t is None
    for i, t0 in enumerate(th):
        for j, w in enumerate(wl):
            ref = tmm.unpolarized_RT(list(nk), [np.inf, *d, np.inf], t0, w)
            assert abs(u.R[i, j] - ref["R"]) < precision.tol(1e-5, 1e-12)
            assert abs(u.T[i, j] - ref["T"]) < precision.tol(1e-5, 1e-12)
    np.testing.assert_array_equal(u.R, solve(*args, polarization="unpolarized").R)


def test_scan_and_sqrt_counts():
    nk, d = random_stack(np.random.default_rng(0), 4)

    def count(pol, name, outputs=frozenset({"rt"})):
        jaxpr = jax.make_jaxpr(lambda nk: coherent_point(nk, d, WL, 0.2, polarization=pol, outputs=outputs))(nk)
        return sum(eqn.primitive.name == name for eqn in jaxpr.jaxpr.eqns)

    assert count("s", "scan") == 1 and count("both", "scan") == 2
    assert count("both", "sqrt") == count("s", "sqrt")
    assert count("s", "scan", frozenset({"rt", "amplitudes"})) == 2
    assert count("s", "scan", frozenset({"rt", "amplitudes", "amplitudes_back"})) == 4


def test_gradient_of_unpolarized_reflectance(x64):
    nk, d = random_stack(np.random.default_rng(3), 4)
    f = lambda d: coherent_point(nk, d, WL, 0.5, polarization="u").R
    g, h = jax.grad(f)(jnp.asarray(d)), 1e-13
    for j in range(4):
        fd = (f(jnp.asarray(d).at[j].add(h)) - f(jnp.asarray(d).at[j].add(-h))) / (2 * h)
        assert g[j] == pytest.approx(fd, rel=1e-5)
