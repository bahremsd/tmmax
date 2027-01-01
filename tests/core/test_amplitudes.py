"""Layer amplitudes, Gamma and back-side outputs (CORE-07)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from core._stacks import WL, byrnes, random_stack
from tmmax.compat.convert import to_byrnes_kz_th, to_byrnes_vw
from tmmax.core import coherent, coherent_point, reverse_stack

ALL = frozenset({"rt", "back", "gamma", "amplitudes", "amplitudes_back"})
point = jax.jit(coherent_point, static_argnames=("polarization", "outputs"))


def _run(p, nk, d, xi, pol, outputs=ALL):
    return point(np.asarray(nk, p.complex), np.asarray(d, p.real), p.real(WL), p.real(xi), polarization=pol, outputs=outputs)


@pytest.mark.parametrize("pol", ["s", "p"])
@pytest.mark.parametrize("layers", [1, 5, 21])
def test_vw_list_vs_byrnes(precision, pol, layers):
    nk, d = random_stack(np.random.default_rng(layers), layers)
    for th in (0.0, 0.6):
        xi = nk[0].real * np.sin(th)
        out, ref = _run(precision, nk, d, xi, pol), byrnes(nk, d, xi, WL, pol)
        vw = to_byrnes_vw(out, d, precision.real(WL))
        np.testing.assert_allclose(vw[1:], ref["vw_list"][1:], atol=precision.tol(2e-5, 1e-12))
        assert abs(vw[0, 1] - ref["r"]) < precision.tol(1e-5, 1e-12)
        kz, theta = to_byrnes_kz_th(out, nk, precision.real(WL))
        np.testing.assert_allclose(kz, ref["kz_list"], rtol=precision.tol(1e-5, 1e-12))
        np.testing.assert_allclose(np.cos(theta), np.cos(ref["th_list"]), atol=precision.tol(1e-5, 1e-12))


@pytest.mark.parametrize("pol", ["s", "p"])
def test_consistency_of_the_two_sweeps(precision, pol):
    nk, d = random_stack(np.random.default_rng(3), 6)
    out = _run(precision, nk, d, 0.7, pol)
    tol = precision.tol(1e-5, 1e-13)
    assert out.layers.gamma.shape == (7,)
    assert out.layers.gamma[0] == out.r
    # b_j = Gamma_{j+1} * v_j * exp(i k0 q d)
    e = np.exp(2j * np.pi / WL * np.asarray(out.layers.q)[1:-1] * d)
    np.testing.assert_allclose(out.layers.b, out.layers.gamma[1:] * out.layers.v * e, atol=tol)


@pytest.mark.parametrize("pol", ["s", "p"])
def test_back_amplitudes_equal_the_flipped_stack(precision, pol):
    nk, d = random_stack(np.random.default_rng(4), 5)
    out = _run(precision, nk, d, 0.6, pol)
    flip = _run(precision, *(np.asarray(x) for x in reverse_stack(nk, d)), 0.6, pol)
    tol = precision.tol(2e-5, 1e-12)
    np.testing.assert_allclose(out.layers.v_back[::-1], flip.layers.v, atol=tol)
    np.testing.assert_allclose(out.layers.b_back[::-1], flip.layers.b, atol=tol)
    assert abs(out.R_back - out.R) > 1e-4  # absorbing stacks reflect differently from the two sides


def test_thick_absorber_is_finite(f32):
    out = _run(f32, [1.0, 2.0 + 0.5j, 1.5], [200e-6], 0.3, "p")
    assert all(np.isfinite(x).all() for x in jax.tree_util.tree_leaves(out))
    assert abs(out.t) < 1e-30


def test_no_layers_and_padding(precision):
    empty = _run(precision, [1.0, 1.5], [], 0.3, "s")
    assert empty.layers.v.shape == (0,) and empty.layers.gamma.shape == (1,)
    nk, d = random_stack(np.random.default_rng(5), 3)
    a = _run(precision, nk, d, 0.4, "p")
    b = _run(precision, [*nk, nk[-1], nk[-1]], [*d, 0, 0], 0.4, "p")
    assert a.t == b.t
    np.testing.assert_array_equal(a.layers.v, b.layers.v[:3])
    np.testing.assert_array_equal(a.layers.b, b.layers.b[:3])


def test_grid_shapes_and_unrequested_fields(precision):
    nk, d = random_stack(np.random.default_rng(6), 3)
    args = np.tile(nk, (4, 1)), d, np.full(4, WL), np.zeros((2, 4))
    out = coherent(*args, polarization="both", outputs=frozenset({"amplitudes"}))
    assert out.s.r is None and out.s.R.shape == (2, 4)
    assert out.p.layers.v.shape == (2, 4, 3) and out.p.layers.q.shape == (2, 4, 5) and out.p.layers.gamma is None


def test_gradient_of_amplitudes(x64):
    nk, d = random_stack(np.random.default_rng(7), 4)
    f = lambda d: jnp.sum(jnp.abs(coherent_point(nk, d, WL, 0.5, outputs=ALL).layers.b) ** 2)
    g, h = jax.grad(f)(jnp.asarray(d)), 1e-13
    for j in range(4):
        fd = (f(jnp.asarray(d).at[j].add(h)) - f(jnp.asarray(d).at[j].add(-h))) / (2 * h)
        assert g[j] == pytest.approx(fd, rel=1e-5)
