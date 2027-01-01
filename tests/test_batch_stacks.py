"""Batches of stacks (PERF-05)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from oracle.smatrix_np import rt_oracle

import tmmax
from tmmax import batch
from tmmax.materials import nk

WL, TH = np.linspace(400e-9, 800e-9, 7), np.deg2rad([0.0, 40.0, 80.0])


def stack(n):
    mats = [2.3, 1.46, 0.2 + 3j]
    return tmmax.make_stack([1.0, *[mats[i % 3] for i in range(n)], 1.52], np.linspace(20e-9, 90e-9, n))


@pytest.mark.parametrize("pol", ["s", "p"])
def test_padding_is_bit_exact(precision, pol):
    s = stack(5)
    a, b = tmmax.spectrum(s, WL, TH, polarization=pol), tmmax.spectrum(batch.pad_stack(s, 16), WL, TH, polarization=pol)
    np.testing.assert_array_equal(a.R, b.R)
    np.testing.assert_array_equal(a.T, b.T)
    with pytest.raises(ValueError, match="pad"):
        batch.pad_stack(s, 3)


@pytest.mark.parametrize("chunk", [None, 1, 3, 7])
def test_rows_equal_single_calls(precision, chunk):
    stacks = [stack(n) for n in (3, 5, 8, 1, 2, 4, 6)]
    both = batch.batch_stacks(stacks)
    assert len(both.materials) == 5 and both.thickness.shape == (7, 8)
    out = batch.spectrum_batch(both, WL, TH, polarization="both", chunk_size=chunk)
    for i, s in enumerate(stacks):
        ref = tmmax.spectrum(s, WL, TH, polarization="both")
        np.testing.assert_allclose(out.p.R[i], ref.p.R, atol=precision.tol(1e-5, 1e-12))
        np.testing.assert_allclose(out.s.t[i], ref.s.t, atol=precision.tol(1e-5, 1e-12))


def test_batch_errors_and_axes():
    with pytest.raises(ValueError, match="pattern"):
        batch.batch_stacks([stack(2), tmmax.make_stack([1.0, 1.5, 1.0], [1e-3], incoherent=[True])])
    with pytest.raises(ValueError, match="batch axis"):
        batch.spectrum_batch(stack(2), WL)
    s = stack(3)
    axes = batch.default_in_axes(s.with_thickness(jnp.ones((4, 3))))
    assert axes.thickness == 0 and axes.layout is None
    mapped = batch.spectrum_batch(s.with_thickness(jnp.stack([s.thickness, 2 * s.thickness])), WL, in_axes=axes)
    assert mapped.R.shape == (2, 1, 7)
    assert batch.suggest_chunk_size(20, 1, 200) > batch.suggest_chunk_size(20, 5, 200) >= 1


def test_gradient_remat_and_compile_count(x64):
    s = stack(4)
    d = jnp.stack([s.thickness, 1.1 * s.thickness])
    f = lambda x, **kw: batch.spectrum_batch(s.with_thickness(x * 1e-9), WL, chunk_size=1, **kw).R.sum()  # noqa: E731
    g = jax.grad(f)(d * 1e9)
    np.testing.assert_allclose(jax.grad(lambda x: f(x, remat=True))(d * 1e9), g, rtol=1e-12)
    h = 1e-3
    e = jnp.zeros((2, 4)).at[1, 2].set(h)
    assert float(g[1, 2]) == pytest.approx(float(f(d * 1e9 + e) - f(d * 1e9 - e)) / (2 * h), rel=1e-6)
    batch._spectrum_batch.clear_cache()
    b = batch.batch_stacks([stack(3), stack(4)])
    batch.spectrum_batch(b, WL)
    batch.spectrum_batch(b.with_thickness(2 * b.thickness), WL)
    batch.spectrum_batch(tmmax.Stack(b.materials, b.layout[::-1], b.thickness), WL)
    assert batch._spectrum_batch._cache_size() == 1


def test_random_stacks(x64):
    mats = tuple(tmmax.Constant(n, k) for n, k in ((1.0, 0.0), (2.3, 0.0), (1.46, 0.0), (0.2, 3.0), (1.52, 0.0)))
    make = lambda seed, **kw: batch.random_stacks(  # noqa: E731
        jax.random.key(seed), n_stacks=50, n_layers=6, materials=mats, thickness_range=(1e-8, 1e-7), **kw
    )
    a, b, c = make(0), make(0), make(1)
    np.testing.assert_array_equal(a.thickness, b.thickness)
    assert (np.asarray(a.thickness) != np.asarray(c.thickness)).any()
    assert float(a.thickness.min()) >= 1e-8 and float(a.thickness.max()) <= 1e-7
    assert set(np.unique(a.layout[:, 1:-1])) == {1, 2, 3}
    distinct = np.asarray(make(2, allow_repeats=False).layout[:, 1:-1])
    assert (np.diff(distinct, axis=1) != 0).all() and set(np.unique(distinct)) == {1, 2, 3}
    logs = np.log(np.asarray(make(3, distribution="log").thickness))
    assert abs(logs.mean() - np.log(1e-8 * 1e-7) / 2) < 0.1
    short = batch.random_stacks(jax.random.key(4), n_stacks=50, n_layers=(1, 6), materials=mats, thickness_range=(1e-8, 1e-7))
    counts = (np.asarray(short.thickness) > 0).sum(1)
    assert counts.min() >= 1 and len(set(counts)) > 3
    out = batch.spectrum_batch(short, WL, TH, polarization="p")
    for i in range(3):
        n = [complex(nk(mats[j], 500e-9)) for j in np.asarray(short.layout[i])]
        R, T = rt_oracle(np.tile(n, (WL.size, 1)).T, np.asarray(short.thickness[i]), WL, TH, "p")[:2]
        np.testing.assert_allclose(out.R[i], R, atol=1e-11)
    with pytest.raises(ValueError, match="layer materials"):
        batch.random_stacks(jax.random.key(0), n_stacks=1, n_layers=1, materials=mats[:2], thickness_range=(1e-8, 1e-7))


def test_incoherent_batch(x64):
    s = tmmax.make_stack([1.0, 2.0, 1.5, 1.0], [1e-7, 1e-3], incoherent=[False, True])
    out = batch.spectrum_batch(s.with_thickness(jnp.asarray([[1e-7, 1e-3], [2e-7, 1e-3]])), WL)
    np.testing.assert_allclose(out.R[0], tmmax.spectrum(s, WL).R, atol=1e-14)
