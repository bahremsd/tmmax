"""Field profiles against Byrnes, Maxwell and energy conservation (FLD-04)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tmm
from core._stacks import WL, byrnes, random_stack

import tmmax
from tmmax.fields import field_profile, layer_absorption, resample_profile, suggest_points_per_layer

ALL = ("intensity", "poynting_z", "poynting_x", "absorption", "E")


def _stack(nk, d, flags=None):
    return tmmax.make_stack([complex(n) for n in nk], d, incoherent=flags)


@pytest.mark.parametrize("pol", ["s", "p"])
def test_vs_byrnes_position_resolved(precision, pol):
    nk, d = random_stack(np.random.default_rng(2), 4)
    th, m = 0.7, 9
    out = field_profile(_stack(nk, d), [WL], [th], polarization=pol, points_per_layer=m, outputs=ALL)
    ref = byrnes(nk, d, nk[0].real * np.sin(th), WL, pol)
    k = 0
    for j in range(4):
        for z in np.linspace(0, d[j], m):
            point = tmm.position_resolved(j + 1, z, ref)
            E = np.array([point["Ex"], point["Ey"], point["Ez"]])
            np.testing.assert_allclose(out.E[0, 0, :, k], E, atol=precision.tol(1e-5, 1e-12))
            assert abs(out.intensity[0, 0, k] - np.sum(abs(E) ** 2)) < precision.tol(2e-5, 1e-12)
            assert abs(out.poynting_z[0, 0, k] - point["poyn"]) < precision.tol(1e-5, 1e-12)
            assert out.absorption[0, 0, k] == pytest.approx(point["absor"], rel=precision.tol(1e-4, 1e-10))
            k += 1
    assert out.layer_index.tolist() == sum(([j] * m for j in range(1, 5)), [])


@pytest.mark.parametrize("pol", ["s", "p"])
def test_continuity_and_energy(x64, pol):
    nk, d = random_stack(np.random.default_rng(3), 5)
    s, m = _stack(nk, d), 201
    out = field_profile(s, [WL], [0.6], polarization=pol, points_per_layer=m, outputs=ALL, ambient=(2e-7, 2e-7, 5))
    i, Sz, E = np.asarray(out.layer_index), out.poynting_z[0, 0], np.asarray(out.E[0, 0])
    n = nk[i]
    last = np.flatnonzero(np.diff(i))
    np.testing.assert_allclose(Sz[last], Sz[last + 1], atol=1e-12)
    np.testing.assert_allclose(E[:2, last], E[:2, last + 1], atol=1e-12)
    np.testing.assert_allclose((n**2 * E[2])[last], (n**2 * E[2])[last + 1], atol=1e-11)
    total = tmmax.spectrum(s, [WL], [0.6], polarization=pol)
    assert float(Sz[0]) == pytest.approx(float(1 - total.R[0, 0]), abs=1e-12)
    assert float(Sz[-1]) == pytest.approx(float(total.T[0, 0]), abs=1e-12)
    inside = i == 2
    slope = -np.gradient(np.asarray(Sz[inside]), np.asarray(out.z[inside]), edge_order=2)
    np.testing.assert_allclose(slope, out.absorption[0, 0][inside], rtol=1e-3)


def test_poynting_x_from_maxwell(x64):
    """S_x ~ Re(E_z H_y*) (p) or Re(E_y H_z*) (s) with H from curl E by finite differences."""
    nk, d = random_stack(np.random.default_rng(5), 3)
    n0, th, k0 = nk[0].real, 0.6, 2 * np.pi / WL
    xi, P0 = n0 * np.sin(th), n0 * np.cos(th)
    for pol in "sp":
        out = field_profile(_stack(nk, d), [WL], [th], polarization=pol, points_per_layer=801, outputs=ALL)
        inside = np.asarray(out.layer_index) == 2
        Ex, Ey, Ez = np.asarray(out.E[0, 0])[:, inside]
        z = np.asarray(out.z)[inside]
        if pol == "s":
            Sx = np.real(Ey * np.conj(xi * Ey)) / P0  # H_z = xi E_y
        else:
            Hy = (np.gradient(Ex, z, edge_order=2) - 1j * k0 * xi * Ez) / (1j * k0)
            Sx = -np.real(Ez * np.conj(Hy)) / P0
        np.testing.assert_allclose(out.poynting_x[0, 0][inside][2:-2], Sx[2:-2], rtol=1e-4)


def test_exit_absorber_and_resampling(x64):
    s = _stack([1, 2.0, 2.5, 3 + 0.2j], [1e-7, 5e-8])
    T = float(tmmax.spectrum(s, [WL]).T[0, 0])
    alpha = 4 * np.pi * 0.2 / WL
    z = np.linspace(-1e-7, 4e-7, 41)
    out = resample_profile(s, [WL], z)
    deep = z >= 1.5e-7
    np.testing.assert_allclose(out.absorption[0, 0][deep], T * alpha * np.exp(-alpha * (z[deep] - 1.5e-7)), rtol=1e-10)
    per_layer = field_profile(s, [WL], points_per_layer=7)
    again = resample_profile(s, [WL], per_layer.z + jnp.where(jnp.arange(14) % 7 == 6, -1e-22, 0))
    np.testing.assert_allclose(again.intensity[0, 0, :6], per_layer.intensity[0, 0, :6], atol=1e-10)
    assert resample_profile(s, [WL], [-1e-9, 0.0, 1e-7, 1.5e-7]).layer_index.tolist() == [0, 1, 2, 3]


def test_polarization_shapes_and_errors(precision):
    s = _stack([1, 2, 1.5], [1e-7])
    pair = field_profile(s, [WL, 1.1 * WL], [0.0, 0.5, 1.0], polarization="both", points_per_layer=4)
    u = field_profile(s, [WL, 1.1 * WL], [0.0, 0.5, 1.0], polarization="u", points_per_layer=4)
    np.testing.assert_allclose(u.intensity, (pair.s.intensity + pair.p.intensity) / 2, atol=1e-6)
    assert u.intensity.shape == (3, 2, 4) and u.E is None and u.poynting_x is None
    assert u.layer_index.dtype == jnp.int32
    with pytest.raises(ValueError, match="averaged"):
        field_profile(s, [WL], polarization="u", outputs=("E",))
    with pytest.raises(ValueError, match="unknown outputs"):
        field_profile(s, [WL], outputs=("H",))
    with pytest.raises(ValueError, match="one number per layer"):
        field_profile(s, [WL], points_per_layer=(3, 4))
    assert suggest_points_per_layer([1e-7, 1e-6], 2.0, 4e-7) == (11, 101)


def test_incoherent_profile_integrates_to_the_layer_absorption(x64):
    s = _stack([1, 2.0 + 0.05j, 1.5 + 1e-4j, 2.4 + 0.2j, 1.8 + 0.1j, 1.0], [8e-8, 2e-5, 2e-7, 1e-7], [0, 1, 0, 0])
    for pol in "sp":
        out = field_profile(s, [WL], [0.5], polarization=pol, points_per_layer=24, sampling="gauss")
        A = layer_absorption(s, [WL], [0.5], polarization=pol).A[0, 0]
        w = np.polynomial.legendre.leggauss(24)[1] / 2
        a = np.asarray(out.absorption[0, 0]).reshape(4, 24)
        integral = (a * w).sum(1) * np.asarray(s.thickness)
        np.testing.assert_allclose(integral[[0, 2, 3]], A[jnp.array([0, 2, 3])], rtol=1e-6)
        # The profile of an incoherent absorber leaves out the interference right at its two interfaces.
        assert integral[1] == pytest.approx(float(A[1]), rel=2e-4)
        assert (a >= 0).all()


def test_gradient_and_cache(precision):
    s = _stack([1, 2 + 0.1j, 1.5], [1e-7])
    g = jax.grad(lambda d: field_profile(s.with_thickness(d), [WL], [0.2], polarization="p").intensity.sum())(s.thickness)
    assert np.isfinite(g).all()
    field_profile.clear_cache()
    field_profile(s, [WL])
    field_profile(s.with_thickness(2 * s.thickness), [1.2 * WL])
    assert field_profile._cache_size() == 1
