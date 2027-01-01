"""Layer absorption for coherent and partly coherent stacks (FLD-01, FLD-02, FLD-06)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tmm
from core._stacks import WL, byrnes, random_stack

import tmmax
from tmmax.fields import layer_absorption, superstrate_absorption

DEVICE = [1.0, 1.9 + 0.01j, 2.2, 2.6 + 0.4j, 1.7, 0.15 + 3.5j, 1.0]
D = [110e-9, 30e-9, 400e-9, 60e-9, 100e-9]


def _stack(nk, d, flags=None):
    return tmmax.make_stack([complex(n) for n in nk], d, incoherent=flags)


@pytest.mark.parametrize("pol", ["s", "p"])
def test_coherent_vs_byrnes(precision, pol):
    rng = np.random.default_rng(0)
    cases = [(np.array(DEVICE), np.array(D))] + [random_stack(rng, n, exit_real=False) for n in (1, 4, 9)]
    for nk, d in cases:
        for th in (0.0, 0.9):
            out = layer_absorption(_stack(nk, d), [WL], [th], polarization=pol)
            ref = byrnes(nk, d, nk[0].real * np.sin(th), WL, pol)
            np.testing.assert_allclose(out.A[0, 0], tmm.absorp_in_each_layer(ref)[1:-1], atol=precision.tol(1e-5, 1e-12))
            assert abs(out.power_entering[0, 0] - ref["power_entering"]) < precision.tol(1e-5, 1e-12)
            assert abs(float(out.R[0, 0] + out.T[0, 0] + out.A[0, 0].sum()) - 1) < precision.tol(5e-6, 1e-12)


def test_limits(precision):
    lossless = layer_absorption(_stack([1, 2.1, 1.46, 1.5], [1e-7, 2e-7]), [WL], [0.5], polarization="p")
    np.testing.assert_array_equal(lossless.A, 0)
    slab = layer_absorption(_stack([1, 2 + 0.5j, 1.5], [200e-6]), [WL])
    assert float(slab.A[0, 0, 0]) == pytest.approx(float(1 - slab.R[0, 0]), abs=1e-6)
    gain = layer_absorption(_stack([1, 1.5 - 0.01j, 1], [1e-6]), [WL])
    assert gain.A[0, 0, 0] < 0
    zero = layer_absorption(_stack([1, 2 + 0.5j, 2 + 0.1j, 1.5], [0.0, 1e-7]), [WL])
    assert zero.A[0, 0, 0] == 0


def test_weak_absorption_keeps_relative_precision_in_float32(f32):
    out = layer_absorption(_stack([1, 1.5 + 1e-9j, 1.0], [1e-6]), [WL]).A[0, 0, 0]
    jax.config.update("jax_enable_x64", True)
    ref = layer_absorption(_stack([1, 1.5 + 1e-9j, 1.0], [1e-6]), [WL]).A[0, 0, 0]
    assert float(out) == pytest.approx(float(ref), rel=1e-4) and out > 0


def test_powers_equal_spectrum_and_unpolarized(precision):
    s = tmmax.make_stack(["Air", "ITO", "TiO2", "Si3N4"], [1e-7, 5e-8])
    wl, th = np.linspace(4e-7, 8e-7, 5), [0.0, 0.8]
    out = layer_absorption(s, wl, th, polarization="both")
    ref = tmmax.spectrum(s, wl, th, polarization="p")
    np.testing.assert_allclose(out.p.R, ref.R, atol=1e-6)
    u = layer_absorption(s, wl, th, polarization="u")
    np.testing.assert_allclose(u.A, (out.s.A + out.p.A) / 2, atol=1e-6)
    assert u.A.shape == (2, 5, 2)
    pair = layer_absorption(s, wl[:2], th, paired=True)
    np.testing.assert_allclose(pair.A[1], out.s.A[1, 1], atol=1e-6)


def _byrnes_inc(nk, d, flags, th, pol):
    c = ["i", *("i" if f else "c" for f in flags), "i"]
    return tmm.inc_tmm(pol, list(nk), [np.inf, *d, np.inf], c, th, WL)


def test_incoherent_patterns_vs_byrnes(precision):
    rng = np.random.default_rng(4)
    checked = 0
    for i in range(24 if precision.x64 else 8):
        n = 2 + i % 6
        nk, d = random_stack(rng, n)
        flags = rng.integers(0, 2, n).astype(bool)
        flags[i % n] = True
        d = np.where(flags, 1e-5, d)
        nk[1:-1] = np.where(flags, nk[1:-1].real + 2e-3j, nk[1:-1])
        th, pol = rng.uniform(0, 1.2), "sp"[i % 2]
        try:
            ref = _byrnes_inc(nk, d, flags, th, pol)
        except AssertionError:
            continue
        out = layer_absorption(_stack(nk, d, flags), [WL], [th], polarization=pol)
        ref_A = tmm.inc_absorp_in_each_layer(ref)
        np.testing.assert_allclose(out.A[0, 0], ref_A[1:-1], atol=precision.tol(2e-5, 1e-12))
        assert float(out.R[0, 0] + out.T[0, 0] + out.A[0, 0].sum()) == pytest.approx(1, abs=precision.tol(1e-5, 1e-12))
        assert float(out.power_entering[0, 0]) == pytest.approx(1 - float(out.R[0, 0]), abs=precision.tol(1e-5, 1e-12))
        checked += 1
    assert checked >= 6


def test_phase_average_of_a_coherent_glass(x64):
    nk = np.array([1, 2.0 + 0.05j, 1.5 + 1e-5j, 2.4 + 0.2j, 1.0])
    d = np.array([80e-9, 50e-6, 200e-9])
    inc = layer_absorption(_stack(nk, d, [0, 1, 0]), [WL], [0.3]).A[0, 0]
    q = np.sqrt(1.5**2 - np.sin(0.3) ** 2)
    shifts = (np.arange(400) / 400 - 0.5) * WL / (2 * q)  # centred: the mean thickness stays 50 um
    base = _stack(nk, d)
    A = jax.vmap(lambda x: layer_absorption(base.with_thickness(jnp.asarray(d).at[1].add(x)), [WL], [0.3]).A[0, 0])(shifts)
    np.testing.assert_allclose(inc[jnp.array([0, 2])], A.mean(0)[jnp.array([0, 2])], atol=2e-6)


def test_superstrate_wrapper_and_orders(x64):
    s = _stack([1, 1.4, 1.5 + 1e-6j, 1.9 + 0.01j, 2.6 + 0.4j, 0.2 + 3j], [1e-7, 1e-3, 1e-7, 3e-7], [0, 1, 0, 0])
    full = layer_absorption(s, [WL], [0.2], polarization="u")
    same = superstrate_absorption(s, [WL], [0.2], polarization="u")
    np.testing.assert_allclose(same.A, full.A, atol=1e-14)
    first = superstrate_absorption(s, [WL], [0.2], polarization="u", n_orders=1)
    assert (first.A <= full.A + 1e-15).all()
    np.testing.assert_allclose(superstrate_absorption(s, [WL], [0.2], polarization="u", n_orders=60).A, full.A, atol=1e-14)
    with pytest.raises(ValueError, match="exactly one"):
        superstrate_absorption(_stack([1, 1.5, 1], [1e-7]), [WL])


def test_gradient_and_no_recompile(x64):
    s = _stack([1, 1.9 + 0.01j, 1.5 + 1e-6j, 2.6 + 0.4j, 0.2 + 3j], [1e-7, 1e-3, 3e-7], [0, 1, 0])
    f = lambda d: layer_absorption(s.with_thickness(d), [WL], [0.4], polarization="p").A[0, 0, 2]  # noqa: E731
    d, g = s.thickness, jax.grad(f)(s.thickness)
    for i, h in ((0, 1e-13), (1, 1e-7), (2, 1e-13)):
        assert g[i] == pytest.approx((f(d.at[i].add(h)) - f(d.at[i].add(-h))) / (2 * h), rel=1e-4)
    layer_absorption.clear_cache()
    layer_absorption(s, [WL])
    layer_absorption(s.with_thickness(1.1 * d), [2 * WL])
    assert layer_absorption._cache_size() == 1
