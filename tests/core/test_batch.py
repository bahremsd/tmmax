"""Grid, paired and chunked evaluation (CORE-09)."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from core._stacks import WL, random_stack
from tmmax.core import STATIC_ARGNAMES, coherent, estimate_memory, evaluate, suggest_chunk_size
from tmmax.core.batch import grid_indices

solve = jax.jit(coherent, static_argnames=STATIC_ARGNAMES)
OUT = frozenset({"rt", "amplitudes"})


def _args(p, n_wl=9, n_angles=4, layers=4):
    nk, d = random_stack(np.random.default_rng(0), layers)
    wl = np.linspace(0.8, 1.2, n_wl) * WL
    xi = nk[0].real * np.sin(np.linspace(0, 1.2, n_angles))[:, None] * np.ones((1, n_wl))
    return np.tile(nk, (n_wl, 1)).astype(p.complex), d.astype(p.real), wl.astype(p.real), xi.astype(p.real)


def test_grid_indices_angle_is_slow():
    wl_idx, ang_idx = grid_indices(3, 4)
    np.testing.assert_array_equal(ang_idx.reshape(3, 4)[:, 0], [0, 1, 2])
    np.testing.assert_array_equal(wl_idx.reshape(3, 4)[0], [0, 1, 2, 3])


@pytest.mark.parametrize("chunk", [1, 7, 35, 36, 100])
def test_chunked_equals_unchunked(precision, chunk):
    args = _args(precision)
    a = solve(*args, polarization="p", outputs=OUT)
    b = solve(*args, polarization="p", outputs=OUT, chunk_size=chunk)
    # One or two last bits may move with the vector width; the shapes and None fields may not.
    assert jax.tree_util.tree_structure(a) == jax.tree_util.tree_structure(b)
    for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
        assert x.shape == y.shape
        np.testing.assert_allclose(x, y, atol=16 * np.finfo(precision.real).eps)


def test_paired_equals_grid(precision):
    nk, d, wl, xi = _args(precision, n_wl=4)
    grid = solve(nk, d, wl, xi)
    for chunk in (None, 3):
        pair = solve(nk, d, wl, np.diagonal(xi), paired=True, chunk_size=chunk)
        assert pair.R.shape == (4,)
        np.testing.assert_allclose(pair.R, np.diagonal(grid.R), atol=8 * np.finfo(precision.real).eps)


def test_chunked_gradient_and_memory(precision):
    nk, d, wl, xi = _args(precision, n_wl=64, n_angles=16, layers=12)

    def loss(d, chunk):
        return coherent(nk, d, wl, xi, chunk_size=chunk).R.sum()

    full, chunked = (jax.jit(jax.grad(partial(loss, chunk=c))) for c in (None, 64))
    np.testing.assert_allclose(full(d), chunked(d), rtol=precision.tol(2e-3, 1e-10))
    size = [f.lower(jnp.asarray(d)).compile().memory_analysis().temp_size_in_bytes for f in (full, chunked)]
    assert size[1] < size[0] / 2


def test_vmap_over_stacks(precision):
    nk, d, wl, xi = _args(precision)
    ds = np.stack([d, 1.1 * d])
    f = lambda d: coherent(nk, d, wl, xi, chunk_size=8).R
    np.testing.assert_allclose(jax.vmap(f)(ds), np.stack([f(x) for x in ds]), atol=precision.tol(1e-5, 1e-13))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("layers", [5, 20, 100])
@pytest.mark.parametrize("grad", [False, True])
def test_memory_model(x64, dtype, layers, grad):
    nk, d = random_stack(np.random.default_rng(0), layers)
    n_wl, n_angles = 128, 16
    args = [
        np.tile(nk, (n_wl, 1)).astype(np.result_type(dtype, np.complex64)),
        d.astype(dtype),
        np.full(n_wl, WL, dtype),
        np.zeros((n_angles, n_wl), dtype),
    ]
    f = lambda d: coherent(args[0], d, *args[2:]).R
    f = jax.grad(lambda d: jnp.sum(coherent(args[0], d, *args[2:]).R)) if grad else f
    measured = jax.jit(f).lower(jnp.asarray(args[1])).compile().memory_analysis().temp_size_in_bytes
    model = estimate_memory(n_angles, n_wl, layers, dtype, grad=grad)
    assert 0.5 < model / measured < 2.0, "refit constants with benchmarks/fit_memory_model.py"


def test_validation():
    for bad in (0, -1, 2.5, True):
        with pytest.raises(ValueError, match="chunk_size"):
            evaluate(lambda a, i, j: i, None, jnp.arange(3), jnp.arange(3), chunk_size=bad)
    assert suggest_chunk_size(1, 1000) == 1
    assert suggest_chunk_size(1e9, 10) > suggest_chunk_size(1e9, 100)
