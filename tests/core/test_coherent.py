"""The coherent kernel against Byrnes, the NumPy oracle, analytic limits and invariants (CORE-05)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from oracle.smatrix_np import rt_oracle

from core._stacks import WL, byrnes, byrnes_back, qw_mirror, random_stack
from core.test_interfaces import sheet
from tmmax.core import STATIC_ARGNAMES, coherent, coherent_point, reverse_stack
from tmmax.core.smatrix import star

RTB = frozenset({"rt", "back"})
solve = jax.jit(coherent, static_argnames=STATIC_ARGNAMES)
point = jax.jit(coherent_point, static_argnames=("polarization", "outputs", "interface_fn", "remat"))


def _pt(p, nk, d, xi, pol="s", wl=WL, **kw):
    return point(np.asarray(nk, p.complex), np.asarray(d, p.real), p.real(wl), p.real(xi), polarization=pol, **kw)


@pytest.mark.parametrize("pol", ["s", "p"])
def test_single_interface(precision, pol):
    for deg in (0, 30, 56.3, 89):
        xi = np.sin(np.deg2rad(deg))
        out = _pt(precision, [1.0, 1.5], [], xi, pol)
        ref = byrnes([1.0, 1.5], [], xi, WL, pol)
        tol = precision.tol(1e-5, 1e-12)
        assert abs(out.r - ref["r"]) < tol and abs(out.t - ref["t"]) < tol
        assert out.r.dtype == precision.complex and out.R.dtype == precision.real


@pytest.mark.parametrize("pol", ["s", "p"])
def test_random_stacks_vs_byrnes(precision, pol):
    rng = np.random.default_rng(11)
    tol = precision.tol(2e-5, 1e-12)
    for i in range(25):
        nk, d = random_stack(rng, 1 + i % 10, exit_real=i % 2 == 0)
        xi = nk[0].real * np.sin(np.deg2rad(rng.uniform(0, 80)))
        out = _pt(precision, nk, d, xi, pol, outputs=RTB)
        fwd, bwd = byrnes(nk, d, xi, WL, pol), byrnes_back(nk, d, xi, WL, pol)
        for ours, ref in ((out.r, fwd["r"]), (out.t, fwd["t"]), (out.R, fwd["R"]), (out.T, fwd["T"])):
            assert abs(ours - ref) < tol
        for ours, ref in ((out.r_back, bwd["r"]), (out.t_back, bwd["t"])):
            assert abs(ours - ref) < tol


def _legacy_error(nk, d, wl, th, pol, R, T):
    """Largest error of the 1.x kernel on the same float32 numbers (tier T3 baseline)."""
    from tmmax.tmm import vectorized_coh_tmm

    unique, layout = np.unique(nk, return_inverse=True)
    table = np.stack([[[1e-7, 1e-5], [n.real] * 2, [n.imag] * 2] for n in unique]).astype(np.float32)
    old = vectorized_coh_tmm(*map(jnp.asarray, (table, layout, d, wl, th)), jnp.array([pol == "p"]))
    return np.abs(old[0] - R).max(), np.abs(old[1] - T).max()


@pytest.mark.parametrize("pairs", [5, 50, 500])
def test_mirrors_vs_oracle(precision, pairs):
    nk, d = qw_mirror(pairs)
    wl = np.linspace(0.8, 1.3, 41) * WL
    th = np.array([0.0, 0.5])
    grid = np.tile(nk, (41, 1))
    xi = np.sin(th)[:, None] * np.ones((1, 41))
    for pol in "sp":
        out = solve(grid.astype(precision.complex), d.astype(precision.real), wl.astype(precision.real), xi.astype(precision.real), polarization=pol)
        # Judge the kernel, not the rounding of its inputs: the oracle gets the values float32 stored.
        seen = [
            np.asarray(x, t).astype(np.result_type(t, float))
            for x, t in ((grid.T, precision.complex), (d, precision.real), (wl, precision.real), (xi[:, 0], precision.real))
        ]
        R, T = rt_oracle(seen[0], seen[1], seen[2], np.arcsin(seen[3]), pol)
        if pairs == 500 and not precision.x64:
            # Tier T3 (03-DECISIONS D1): at band edges both kernels lose ~5e-4 over 1000 float32 layers.
            old = _legacy_error(*(x.astype(np.float32) if x.dtype == float else x.astype(np.complex64) for x in (nk, d, wl, th)), pol, R, T)
            tol_R, tol_T = (1.5 * e + 1e-7 for e in old)
        else:
            tol_R = tol_T = precision.tol({5: 1e-5, 50: 1e-4, 500: 0}[pairs], 1e-11)
        np.testing.assert_allclose(out.R, R, atol=tol_R)
        np.testing.assert_allclose(out.T, T, atol=tol_T)


@pytest.mark.parametrize("pol", ["s", "p"])
def test_opaque_and_evanescent_layers_stay_finite(precision, pol):
    nk, d = np.array([1.0, 4.2 + 0.05j, 1.45]), np.array([50e-6])
    out = _pt(precision, nk, d, 0.3, pol, outputs=RTB)
    ref = byrnes(nk, d, 0.3, WL, pol)
    assert abs(out.r - ref["r"]) < precision.tol(1e-5, 1e-12)
    assert np.isfinite(out.t) and out.T < 1e-20
    huge = _pt(precision, [1.5, 1.0, 1.5], [300e-9], 30.0, pol)
    assert np.isfinite(huge.r) and np.isfinite(huge.t) and huge.T == 0


@pytest.mark.parametrize("pol", ["s", "p"])
def test_frustrated_tir_and_spr_vs_byrnes(x64, pol):
    xi = 1.5 * np.sin(np.pi / 3)
    for gap in (0.1e-6, 0.5e-6, 2e-6):
        out, ref = _pt(x64, [1.5, 1.0, 1.5], [gap], xi, pol), byrnes([1.5, 1.0, 1.5], [gap], xi, WL, pol)
        assert abs(out.r - ref["r"]) < 1e-12 and abs(out.t - ref["t"]) < 1e-12
    metal = [1.51, 0.18 + 3.4j, 1.0]
    for deg in np.linspace(40, 50, 11):
        xi = 1.51 * np.sin(np.deg2rad(deg))
        out, ref = _pt(x64, metal, [50e-9], xi, pol, wl=633e-9), byrnes(metal, [50e-9], xi, 633e-9, pol)
        assert abs(out.r - ref["r"]) < 1e-12 and abs(out.t - ref["t"]) < 1e-12


def test_total_internal_reflection_is_exact(precision):
    for pol in "sp":
        out = _pt(precision, [1.5, 1.0], [], 1.5 * np.sin(np.pi / 3), pol)
        assert out.T == 0 and abs(out.R - 1) < precision.tol(1e-6, 1e-14)


def test_invariants(precision):
    rng = np.random.default_rng(5)
    tol = precision.tol(2e-5, 1e-12)
    for i in range(10):
        nk, d = random_stack(rng, 6, lossy=False)
        xi = nk[0].real * rng.uniform(0, 0.9)
        for pol in "sp":
            out = _pt(precision, nk, d, xi, pol, outputs=RTB)
            np.testing.assert_allclose(out.R, abs(out.r) ** 2, rtol=1e-5)
            assert abs(out.R + out.T - 1) < tol and abs(out.R_back + out.T_back - 1) < tol
            assert abs(abs(out.r) - abs(out.r_back)) < tol
    nk, d = random_stack(rng, 5)
    s, p = (_pt(precision, nk, d, 0.0, pol) for pol in "sp")
    assert abs(s.r + p.r) < tol and abs(s.t - p.t) < tol


def test_reciprocity_and_reversal(precision):
    rng = np.random.default_rng(6)
    tol = precision.tol(2e-5, 1e-12)
    for _ in range(10):
        nk, d = random_stack(rng, 7)
        xi = nk[0].real * rng.uniform(0, 0.9)
        q = np.sqrt(nk[[0, -1]] ** 2 - xi**2)
        for pol in "sp":
            out = _pt(precision, nk, d, xi, pol, outputs=RTB)
            assert abs(q[1] * out.t - q[0] * out.t_back) < tol * 5
            assert abs(out.T - out.T_back) < tol
            flipped = _pt(precision, *(np.asarray(x) for x in reverse_stack(nk, d)), xi, pol)
            assert abs(flipped.r - out.r_back) < tol


def test_zero_thickness_padding_with_the_exit_medium_is_bit_exact(precision):
    nk, d = random_stack(np.random.default_rng(1), 4)
    padded = np.concatenate([nk, [nk[-1]] * 3]), np.concatenate([d, np.zeros(3)])
    a, b = _pt(precision, nk, d, 0.4, "p"), _pt(precision, *padded, 0.4, "p")
    assert a.r == b.r and a.t == b.t


def test_star_identity_is_bit_exact(precision):
    block = tuple(np.asarray([0.3 + 0.1j, 0.5j, -0.2, 0.7], precision.complex))
    one = tuple(np.asarray([0, 1, 0, 1], precision.complex))
    assert star(one, block) == block and star(block, one) == block


def test_general_interfaces_match_a_matrix_product(x64):
    """A conducting sheet at every interface against 2x2 transfer matrices built in NumPy."""
    nk, d = random_stack(np.random.default_rng(2), 3)
    xi, sigma, k0 = 0.5, np.array([0.02, 0.1, 0.0, 0.05]), 2 * np.pi / WL
    q = np.sqrt(nk**2 - xi**2)
    M = np.eye(2, dtype=complex)
    for j in range(4):
        c = [complex(x) for x in sheet(None, None, q[j], q[j + 1], k0, {"sigma": sigma[j]}, polarization="s")]
        r, t, rp, tp = c
        M = M @ np.array([[1, -rp], [r, t * tp - r * rp]]) / t
        if j < 3:
            phase = k0 * d[j] * q[j + 1]
            M = M @ np.diag([np.exp(-1j * phase), np.exp(1j * phase)])
    out = _pt(x64, nk, d, xi, "s", interface_fn=sheet, interface_params={"sigma": sigma})
    assert abs(out.r - M[1, 0] / M[0, 0]) < 1e-12 and abs(out.t - 1 / M[0, 0]) < 1e-12


def test_gradients_vs_finite_differences(x64):
    nk, d = random_stack(np.random.default_rng(8), 4)
    n, k = jnp.asarray(nk.real), jnp.asarray(nk.imag)

    def loss(d, n, k, pol):
        out = coherent_point(n + 1j * k, d, WL, 0.6, polarization=pol)
        return out.R + 0.5 * out.T

    for pol in "sp":
        g = jax.grad(loss, argnums=(0, 1, 2))(jnp.asarray(d), n, k, pol)
        for arg, h in ((0, 1e-13), (1, 1e-6), (2, 1e-6)):
            base = [jnp.asarray(d), n, k]
            for j in range(1, base[arg].shape[0] - 1):
                up, dn = list(base), list(base)
                up[arg], dn[arg] = base[arg].at[j].add(h), base[arg].at[j].add(-h)
                fd = (loss(*up, pol) - loss(*dn, pol)) / (2 * h)
                assert g[arg][j] == pytest.approx(fd, rel=2e-5, abs=1e-9 / (1 if arg else 1e-9))


def test_gradient_is_finite_at_zero_reflection(precision):
    nk = np.asarray([1.0, 1.0, 1.0], precision.complex)
    g = jax.grad(lambda d: coherent_point(nk, d, precision.real(WL), precision.real(0.2)).R)(jnp.asarray([1e-7], precision.real))
    assert np.isfinite(g).all()


def test_holomorphic_derivative_in_xi(x64):
    nk, d = random_stack(np.random.default_rng(9), 3)

    def r(xi):
        return coherent_point(nk, d, WL, xi, polarization="p").r

    xi, h = 0.7 + 0.05j, 1e-6
    g = jax.grad(r, holomorphic=True)(xi)
    for step in (h, 1j * h):
        assert abs(g - (r(xi + step) - r(xi - step)) / (2 * step)) < 1e-7 * abs(g)


def test_no_retrace_and_errors(precision):
    traces = []

    def f(nk):
        traces.append(1)
        return coherent_point(nk, jnp.asarray([1e-7]), WL, 0.1).R

    f = jax.jit(f)
    f(jnp.ones(3, precision.complex))
    f(jnp.ones(3, precision.complex) * 1.3)
    assert len(traces) == 1
    with pytest.raises(ValueError):
        coherent_point(np.ones(3), np.ones(1), 1.0, 0.0, polarization="x")
    with pytest.raises(ValueError):
        coherent_point(np.ones(3), np.ones(1), 1.0, 0.0, polarization="u", outputs=frozenset({"amplitudes"}))


def test_remat_gives_the_same_gradient(precision):
    nk, d = random_stack(np.random.default_rng(4), 6)
    nk, d = nk.astype(precision.complex), jnp.asarray(d, precision.real)
    f = lambda d, remat: coherent_point(nk, d, precision.real(WL), precision.real(0.3), remat=remat).R
    np.testing.assert_allclose(jax.grad(f)(d, True), jax.grad(f)(d, False), rtol=precision.tol(1e-3, 1e-10))


def test_float32_agrees_with_the_legacy_kernel(f32):
    from tmmax.tmm import tmm as legacy

    wl, th = jnp.linspace(500e-9, 700e-9, 30), jnp.linspace(0, 1.2, 5)
    R, T = legacy(["Air", "TiO2", "SiO2", "TiO2", "SiO2"], jnp.array([60e-9, 90e-9, 60e-9]), wl, th, polarization="p")
    from tmmax.data import interpolate_nk

    nk = jnp.stack([interpolate_nk(m)(wl) for m in ("Air", "TiO2", "SiO2", "TiO2", "SiO2")], axis=1)
    out = solve(nk, jnp.array([60e-9, 90e-9, 60e-9]), wl, jnp.real(nk[:, 0]) * jnp.sin(th)[:, None], polarization="p")
    np.testing.assert_allclose(out.R, R, atol=2e-5)
    np.testing.assert_allclose(out.T, T, atol=2e-5)
