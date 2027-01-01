"""Intensity engine for partly coherent stacks against Byrnes inc_tmm (INC-02, INC-03)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tmm

import tmmax
from core._stacks import WL, random_stack
from tmmax.core import absorptance, incoherent_point
from tmmax.core.incoherent import IntensityElement, geom_sum, pass_element, star_intensity
from tmmax.incoherent import coherency_structure

FULL = frozenset({"back", "intensities"})
point = jax.jit(incoherent_point, static_argnames=("incoherent", "polarization", "outputs", "n_orders"))


def _random(rng, i):
    n = 1 + i % 6
    nk, d = random_stack(rng, n, exit_real=False)
    flags = tuple(bool(x) for x in rng.integers(0, 2, n))
    flags = flags if any(flags) else (True, *flags[1:])
    d = np.where(flags, rng.uniform(1e-6, 30e-6, n), d)
    nk = np.where([False, *flags, False], nk.real + 1j * rng.choice([0, 1e-3, 1e-2], n + 2), nk)
    return nk, d, flags


def _byrnes(nk, d, flags, th, pol):
    c = ["i", *("i" if f else "c" for f in flags), "i"]
    return tmm.inc_tmm(pol, list(nk), [np.inf, *d, np.inf], c, th, WL)


def _run(p, nk, d, flags, th, pol, outputs=FULL, **kw):
    xi = nk[0].real * np.sin(th)
    return point(nk.astype(p.complex), d.astype(p.real), p.real(WL), p.real(xi), incoherent=flags, polarization=pol, outputs=outputs, **kw)


def test_random_patterns_vs_byrnes(precision):
    rng = np.random.default_rng(0)
    tol = precision.tol(2e-5, 1e-12)
    refused = 0
    count = 60 if precision.x64 else 20
    for i in range(count):
        nk, d, flags = _random(rng, i)
        th, pol = np.deg2rad(rng.uniform(0, 80)), "sp"[i % 2]
        try:
            ref = _byrnes(nk, d, flags, th, pol)
        except AssertionError:  # Byrnes rejects some sub-stacks whose incidence medium absorbs
            refused += 1
            continue
        out = _run(precision, nk, d, flags, th, pol)
        assert abs(out.R - ref["R"]) < tol and abs(out.T - ref["T"]) < tol
        info = out.info
        VW = np.array(ref["VW_list"][1:-1], float).reshape(-1, 2)
        np.testing.assert_allclose(np.stack([info.V, info.W], -1), VW, atol=tol)
        A = tmm.inc_absorp_in_each_layer(ref)
        inc = [j for j, f in enumerate(flags) if f]
        np.testing.assert_allclose(info.A, [A[k] for k in _byrnes_incoherent_positions(flags)], atol=tol)
        assert len(inc) == info.A.shape[0]
    assert refused < count / 4


def _byrnes_incoherent_positions(flags):
    """inc_absorp_in_each_layer lists [incidence, layers..., exit] in stack order."""
    return [j + 1 for j, f in enumerate(flags) if f]


def test_flipped_stack_swaps_the_two_sides(precision):
    rng = np.random.default_rng(3)
    nk, d, flags = _random(rng, 5)
    nk[-1] = nk[-1].real
    a = _run(precision, nk, d, flags, 0.0, "s")
    b = _run(precision, nk[::-1].copy(), d[::-1].copy(), flags[::-1], 0.0, "s")
    np.testing.assert_allclose([a.R, a.T, a.R_back, a.T_back], [b.R_back, b.T_back, b.R, b.T], atol=1e-5)


def test_bare_slab_formulas(precision):
    Rs = ((1.5 - 1) / (1.5 + 1)) ** 2
    out = _run(precision, np.array([1, 1.5, 1], complex), np.array([1e-3]), (True,), 0.0, "s")
    assert out.R == pytest.approx(2 * Rs / (1 + Rs), rel=1e-5) and out.R + out.T == pytest.approx(1, abs=1e-6)
    k, d = 1e-5, 2e-3
    P = np.exp(-4 * np.pi * k * d / WL)
    Rs = abs((0.5 + 1j * k) / (2.5 + 1j * k)) ** 2
    out = _run(precision, np.array([1, 1.5 + 1j * k, 1]), np.array([d]), (True,), 0.0, "p")
    assert out.T == pytest.approx((1 - Rs) ** 2 * P / (1 - Rs**2 * P**2), rel=1e-4)
    assert absorptance(out) == pytest.approx(out.info.A[0], abs=precision.tol(2e-6, 1e-13))


def test_opaque_wafer_and_double_mirror_are_finite(precision):
    out = _run(precision, np.array([1, 5.5 + 1.6j, 1]), np.array([200e-6]), (True,), 0.3, "p")
    assert out.T == 0 and np.isfinite(out.R)

    def lossless_trap(d):  # total reflection on both sides of a lossless slab: nothing enters
        res = incoherent_point(jnp.array([1.0, 2.0, 1.0]), d, WL, 1.5, incoherent=(True,), outputs=FULL)
        return res.R + res.T + res.info.V.sum()

    value, grad = jax.value_and_grad(lossless_trap)(jnp.array([1e-3], precision.real))
    assert np.isfinite(value) and np.isfinite(grad).all()


def test_back_face_total_reflection_vs_byrnes(x64):
    nk, d = np.array([1.7, 1.5, 1.0], complex), np.array([1e-3])
    th = np.arcsin(1.3 / 1.7)
    for pol in "sp":
        out, ref = _run(x64, nk, d, (True,), th, pol), _byrnes(nk, d, (True,), th, pol)
        assert abs(out.R - ref["R"]) < 1e-12 and abs(out.T) < 1e-12


def test_rays_need_a_propagating_wave(x64):
    """A weakly absorbing layer keeps R + T <= 1. In a layer beyond total reflection the sum of powers has no such bound, here and in Byrnes' code."""
    d, flags, th = np.array([60e-9]), (True,), 1.0
    for n1, bounded in ((3.3 + 1e-3j, True), (1.58 + 5.76e-4j, False)):
        nk = np.array([3.41, n1, 3.15], complex)
        for pol in "sp":
            out, ref = _run(x64, nk, d, flags, th, pol), _byrnes(nk, d, flags, th, pol)
            assert abs(out.R - ref["R"]) < 1e-12 and abs(out.T - ref["T"]) < 1e-12
            assert (out.R + out.T <= 1) == bounded


def test_reflection_orders(x64):
    nk = np.array([1, 2.1 + 0.05j, 1.5 + 1e-6j, 1.9, 1.0])
    d, flags = np.array([80e-9, 1e-3, 60e-9]), (False, True, False)
    exact = _run(x64, nk, d, flags, 0.4, "s").R
    errors = [abs(_run(x64, nk, d, flags, 0.4, "s", n_orders=m).R - exact) for m in (1, 2, 3)]
    ratios = np.array(errors[1:]) / errors[:-1]
    assert ratios[0] == pytest.approx(ratios[1], rel=1e-3) and ratios[0] < 0.2
    assert _run(x64, nk, d, flags, 0.4, "s", n_orders=40).R == pytest.approx(exact, abs=1e-15)
    with pytest.raises(ValueError, match="exactly one"):
        _run(x64, nk, d, (True, True, False), 0.4, "s", n_orders=2)
    x = jnp.asarray(0.3)
    assert geom_sum(x, 3) == pytest.approx(1 + 0.3 + 0.09) and geom_sum(x, None) == pytest.approx(1 / 0.7)


def test_star_is_associative_with_identity(x64):
    rng = np.random.default_rng(1)
    a, b, c = (IntensityElement(*map(jnp.asarray, rng.uniform(0, 0.5, 4))) for _ in range(3))
    left = star_intensity(star_intensity(a, b), c)
    right = star_intensity(a, star_intensity(b, c))
    np.testing.assert_allclose(left, right, rtol=1e-14)
    one = pass_element(jnp.asarray(1.0))
    np.testing.assert_array_equal(star_intensity(one, a), a)


def test_spectrum_and_thick_substrate_agree(precision):
    s = tmmax.make_stack([1, 2.1, 1.5 + 1e-6j, 1.9, 1.0], [80e-9, 1e-3, 60e-9], incoherent=[0, 1, 0])
    wl, th = np.linspace(5e-7, 6e-7, 4), [0.0, 0.7]
    a = tmmax.spectrum(s, wl, th, polarization="both")
    b, info = tmmax.thick_substrate(s, wl, th, polarization="p", return_factors=True)
    np.testing.assert_allclose(a.p.R, b.R, atol=1e-7)
    assert info.V.shape == (2, 4, 1) and a.s.r is None
    u = tmmax.spectrum(s, wl, th, polarization="u")
    np.testing.assert_allclose(u.T, (a.s.T + a.p.T) / 2, atol=1e-6)
    with pytest.raises(ValueError, match="exactly one"):
        tmmax.thick_substrate(tmmax.make_stack([1, 1.5, 1], [1e-3]), wl)
    many = tmmax.spectrum(s, wl, th, polarization="p", chunk_size=3)
    np.testing.assert_allclose(many.R, b.R, atol=1e-6)


def test_gradient_and_thickness_independence(x64):
    s = tmmax.make_stack([1, 2.1, 1.5, 1.9 + 0.1j, 1.0], [80e-9, 1e-3, 60e-9], incoherent=[0, 1, 0])
    f = lambda d: tmmax.spectrum(s.with_thickness(d), [5e-7], [0.3]).R.sum()  # noqa: E731
    d = s.thickness
    assert f(d) == pytest.approx(f(d.at[1].add(5e-7 / 8)), abs=1e-14)  # lossless glass has no phase
    g = jax.grad(f)(d)
    for i in (0, 2):
        assert g[i] == pytest.approx((f(d.at[i].add(1e-13)) - f(d.at[i].add(-1e-13))) / 2e-13, rel=1e-5)


def test_one_compile_per_plan():
    s = tmmax.make_stack([1, 1.5, 2, 1.5, 1], [1e-3, 1e-7, 1e-3], incoherent=[1, 0, 1])
    tmmax.spectrum.clear_cache()
    tmmax.spectrum(s, [5e-7])
    tmmax.spectrum(s.with_thickness(s.thickness * 1.1), [6e-7])
    assert tmmax.spectrum._cache_size() == 1


def test_plan_matches_the_legacy_index_builder():
    from tmmax.tmm import find_coh_and_incoh_indices

    for n in range(1, 7):
        for code in range(2**n):
            flags = [(code >> i) & 1 for i in range(n)]
            plan = coherency_structure(flags)
            groups, incoherent, order = find_coh_and_incoh_indices(jnp.array(flags))
            assert np.asarray(groups).tolist() == [list(g) for g in plan.groups_fwd]
            assert np.asarray(incoherent).tolist() == list(plan.incoh_idx_fwd)
            assert np.asarray(order).tolist() == list(plan.order_fwd)
