"""The pure spectrum() and tabulate() functions (API-04, API-05)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tmm as byrnes
from oracle.smatrix_np import rt_oracle

import tmmax
from tmmax import PolPair, make_stack, spectrum, tabulate
from tmmax.materials import nk

LAYERS = ["Air", "TiO2", "SiO2", "TiO2", "SiO2"]
D = [60e-9, 90e-9, 120e-9]
WL = np.linspace(450e-9, 750e-9, 25)
TH = np.array([0.0, 0.5, 1.2])


@pytest.mark.parametrize("pol", ["s", "p"])
def test_equals_legacy_tmm(f32, pol):
    from tmmax.tmm import tmm

    R, T = tmm(LAYERS, jnp.array(D), jnp.asarray(WL), jnp.asarray(TH), polarization=pol)
    out = spectrum(make_stack(LAYERS, D), WL, TH, polarization=pol)
    assert out.R.shape == (3, 25)
    np.testing.assert_allclose(out.R, R, atol=1e-5)
    np.testing.assert_allclose(out.T, T, atol=1e-5)


def test_equals_the_oracle_and_shapes(x64):
    s = make_stack(LAYERS, D)
    index = np.stack([nk(s.materials[i], WL) for i in s.layout])
    pair = spectrum(s, WL, TH, polarization="both")
    assert isinstance(pair, PolPair)
    for pol, out in zip("sp", pair):
        R, T = rt_oracle(index, D, WL, TH, pol)
        np.testing.assert_allclose(out.R, R, atol=1e-12)
        np.testing.assert_allclose(out.T, T, atol=1e-12)
        np.testing.assert_allclose(out.R + out.T + out.A, 1, atol=1e-15)
    u = spectrum(s, WL, TH, polarization="u")
    np.testing.assert_allclose(u.R, (pair.s.R + pair.p.R) / 2, atol=1e-15)
    assert u.r is None and spectrum(s, WL).R.shape == (1, 25)


def test_quarter_wave_antireflection(precision):
    out = spectrum(make_stack([1.0, np.sqrt(1.5), 1.5], [550e-9 / 4 / np.sqrt(1.5)]), [550e-9])
    assert abs(out.R[0, 0]) < precision.tol(1e-12, 1e-28) and abs(out.T[0, 0] - 1) < 1e-6


def test_xi_equals_angles_and_conflicts_raise(precision):
    s = make_stack([1.5, 2.0, 1.0], [1e-7])
    a = spectrum(s, WL, TH[:2], polarization="p")
    b = spectrum(s, WL, xi=1.5 * np.sin(TH[:2]), polarization="p")
    np.testing.assert_allclose(a.R, b.R, atol=precision.tol(1e-5, 1e-12))
    with pytest.raises(ValueError, match="not both"):
        spectrum(s, WL, TH, xi=TH)


def test_paired_layout(precision):
    s = make_stack(LAYERS, D)
    pair = spectrum(s, WL[:3], TH, paired=True)
    grid = spectrum(s, WL[:3], TH)
    np.testing.assert_allclose(pair.R, np.diagonal(grid.R), atol=precision.tol(1e-6, 1e-14))
    with pytest.raises(ValueError, match="one angle per wavelength"):
        spectrum(s, WL, TH, paired=True)


def test_transforms_and_cache(x64):
    s = make_stack(["Air", 1.8, "TiO2", 1.5], D[:2])
    f = lambda d: spectrum(s.with_thickness(d), WL, TH, polarization="p").R.sum()  # noqa: E731
    d = jnp.asarray(D[:2])
    g = jax.grad(f)(d)
    for i in range(2):
        h = 1e-4 * d[i]
        fd = (f(d.at[i].add(h)) - f(d.at[i].add(-h))) / (2 * h)
        assert g[i] == pytest.approx(fd, rel=1e-5)
    many = jax.vmap(f)(jnp.stack([d, 1.1 * d]))
    np.testing.assert_allclose(many, [f(d), f(1.1 * d)], rtol=1e-12)

    spectrum.clear_cache()
    for n in (1.8, 1.9):
        spectrum(make_stack(["Air", n, "TiO2", 1.5], D[:2]), WL, TH)
    spectrum(tmmax.Stack(s.materials, s.layout[jnp.array([0, 2, 1, 3])], s.thickness), WL, TH)
    assert spectrum._cache_size() == 1


def test_grad_of_a_material_parameter(x64):
    def f(n):
        s = make_stack(["Air", 1.0, "TiO2", 1.5], D[:2])
        film = tmmax.Constant(n, 0.01)
        return spectrum(s.with_materials([s.materials[0], film, *s.materials[2:]]), WL).T.mean()

    assert jax.grad(f)(1.8) == pytest.approx((f(1.8 + 1e-6) - f(1.8 - 1e-6)) / 2e-6, rel=1e-6)


def test_chunking(precision):
    s = make_stack(LAYERS, D)
    a, b = spectrum(s, WL, TH), spectrum(s, WL, TH, chunk_size=7)
    np.testing.assert_allclose(a.R, b.R, atol=16 * np.finfo(precision.real).eps)


def test_tabulate(precision):
    s = make_stack(["Air", "Ta2O5", 1.6, "SiO2"], D[:2])
    t = tabulate(s, WL)
    a, b = spectrum(s, WL, TH), spectrum(t, WL, TH)
    np.testing.assert_allclose(a.R, b.R, atol=16 * np.finfo(precision.real).eps)
    spectrum.clear_cache()
    spectrum(t, WL, TH)
    spectrum(tabulate(make_stack(["Air", "SiO2", 1.8, "TiO2"], D[:2]), WL), WL, TH)
    assert spectrum._cache_size() == 1
    with pytest.raises(ValueError, match="grid of 25 points"):
        spectrum(t, WL[:5])
    si = tabulate(make_stack(["Air", "Si", "SiO2"], D[:1]), [0.5e-6, 3e-6]).materials
    assert si[1].in_range.tolist() == [False, True] and si[2].in_range.tolist() == [True, False]


def test_issue_45_constant_index_without_files(x64):
    out = spectrum(make_stack(["Air", 1.80, "SiO2"], [100e-9]), [550e-9])
    n0, ns = (complex(nk(tmmax.io.load_builtin(m), jnp.asarray(550e-9))) for m in ("Air", "SiO2"))
    ref = byrnes.coh_tmm("s", [n0, 1.80, ns], [np.inf, 100e-9, np.inf], 0, 550e-9)
    assert abs(out.T[0, 0] - ref["T"]) < 1e-12
