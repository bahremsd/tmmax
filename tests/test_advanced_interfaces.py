"""Sheets, roughness, graded layers, interlayers, gain and diagnostics (ADV-01 to ADV-05, CORE-11)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tmm

import tmmax
from tmmax import core, interlayers, profiles, roughness, sheets
from tmmax.diagnostics import describe, diagnostics, flagged
from tmmax.experimental import active
from tmmax.materials import Constant, nk

WL = np.linspace(400e-9, 800e-9, 9)
PI_ALPHA = np.pi / 137.035999


# ---- sheets ----------------------------------------------------------------------------------------------------------


def with_sheet(stack, at, sigma_t, wl=WL, th=None, pol="s"):
    p = sheets.sheet_params(stack.n_layers, at, sigma_t / sheets.Z0)
    return tmmax.spectrum(stack, wl, th, polarization=pol, interface_fn=core.sheet_coefficients, interface_params=p)


def test_free_sheet(precision):
    air = tmmax.make_stack([1.0, 1.0], [])
    out = with_sheet(air, 0, PI_ALPHA)
    np.testing.assert_allclose(out.T, 1 / (1 + PI_ALPHA / 2) ** 2, rtol=precision.tol(1e-6, 1e-12))
    np.testing.assert_allclose(out.A, PI_ALPHA / (1 + PI_ALPHA / 2) ** 2, atol=precision.tol(1e-6, 1e-12))
    np.testing.assert_allclose(with_sheet(air, 0, 0.3j).A, 0, atol=precision.tol(1e-6, 1e-12))
    for pol in "sp":
        s = tmmax.make_stack([1.0, 1.46, 3.9], [3e-7])
        np.testing.assert_allclose(with_sheet(s, 0, 0.0, pol=pol).r, tmmax.spectrum(s, WL, polarization=pol).r, atol=precision.tol(1e-6, 1e-14))
    p = with_sheet(air, 0, PI_ALPHA, th=[0.0], pol="p").r + with_sheet(air, 0, PI_ALPHA, th=[0.0], pol="s").r
    np.testing.assert_allclose(p, 0, atol=precision.tol(1e-7, 1e-15))


def test_sheet_against_a_very_thin_layer(x64):
    d, wl, s_t = 1e-13, 550e-9, 0.2 + 0.1j
    eps = 1 + 1j * s_t * wl / (2 * np.pi * d)
    n = np.sqrt(eps)
    for th in (0.0, 0.7):
        ref = tmm.coh_tmm("s", [1, n, 1.46, 3.9], [np.inf, d, 3e-7, np.inf], th, wl)
        out = with_sheet(tmmax.make_stack([1.0, 1.46, 3.9], [3e-7]), 0, s_t, wl=[wl], th=[th])
        assert float(out.R[0, 0]) == pytest.approx(ref["R"], rel=1e-5) and float(out.T[0, 0]) == pytest.approx(ref["T"], rel=1e-5)


def test_graphene_conductivity(precision):
    x, w = sheets.graphene._nodes(400)
    f = lambda E, mu, T, tau=1e-13: complex(
        sheets.graphene_conductivity(E, mu_c_eV=mu, tau_s=tau, temperature_K=T, nodes=jnp.asarray(x), weights=jnp.asarray(w))
    )  # noqa: E731
    assert f(3.0, 0.1, 300.0).real == pytest.approx(1, abs=5e-3)
    assert f(0.5, 0.4, 30.0).real < 0.05 < 0.95 < f(1.1, 0.4, 30.0).real  # interband light needs E > 2 mu
    drude = 4 / np.pi * 0.4 * 1j / (0.05 + 1j * 6.582119569e-16 / 1e-13)
    assert f(0.05, 0.4, 10.0) == pytest.approx(drude, rel=0.08)
    grid = np.linspace(0.01, 4, 60)
    assert min(f(E, 0.3, 300.0).real for E in grid) >= 0
    assert sheets.SIGMA_0 == pytest.approx(6.0853e-5, rel=1e-4) and sheets.SIGMA_0 * sheets.Z0 == pytest.approx(PI_ALPHA, rel=1e-6)


def test_graphene_stack(x64):
    s = tmmax.make_stack([1.0, 1.46, 4.1 + 0.03j], [90e-9])
    params = sheets.graphene_params(1, 0, mu_c_eV=0.0, tau_s=1e-13)
    spec = lambda p, d=90e-9, wl=550e-9: tmmax.spectrum(  # noqa: E731
        s.with_thickness(jnp.asarray([d])), [wl], interface_fn=sheets.graphene_coefficients, interface_params=p
    ).R[0, 0]
    bare = lambda d: tmmax.spectrum(s.with_thickness(jnp.asarray([d])), [550e-9]).R[0, 0]  # noqa: E731
    contrast = lambda d: float((bare(d) - spec(params, d)) / bare(d))  # noqa: E731
    d = np.linspace(20e-9, 160e-9, 71)
    c = np.array([contrast(x) for x in d])
    assert 75e-9 < d[np.argmax(c)] < 105e-9 and 0.05 < c.max() < 0.15  # P. Blake et al., Appl. Phys. Lett. 91, 063124 (2007): about 90 nm
    f = lambda mu: spec(params._replace(mu_c_eV=jnp.full(2, mu)), wl=1.6e-6)  # noqa: E731
    h = 1e-5
    assert float(jax.grad(f)(0.3)) == pytest.approx(float(f(0.3 + h) - f(0.3 - h)) / (2 * h), rel=1e-6)
    with pytest.raises(ValueError, match="interfaces"):
        sheets.graphene_params(1, 5, mu_c_eV=0.1)


# ---- roughness -------------------------------------------------------------------------------------------------------


def rough(stack, sigma, wl=WL, th=None, pol="s", **kw):
    p = core.RoughParams(jnp.asarray(sigma, float), **kw)
    return tmmax.spectrum(stack, wl, th, polarization=pol, interface_fn=core.rough_coefficients, interface_params=p)


@pytest.mark.parametrize("model", ["nevot_croce", "debye_waller"])
def test_roughness_factors(precision, model):
    glass, sigma, th, wl = tmmax.make_stack([1.0, 1.52], []), 5e-9, 0.6, 600e-9
    k0, q1, q2 = 2 * np.pi / wl, np.cos(th), np.sqrt(1.52**2 - np.sin(th) ** 2)
    for pol in "sp":
        plain, out = tmmax.spectrum(glass, [wl], [th], polarization=pol), rough(glass, [sigma], [wl], [th], pol, model=model)
        f = np.exp(-2 * k0**2 * sigma**2 * q1 * (q2 if model == "nevot_croce" else q1))
        assert complex(out.r[0, 0] / plain.r[0, 0]) == pytest.approx(f, rel=precision.tol(1e-5, 1e-12))
        np.testing.assert_allclose(rough(glass, [0.0], [wl], [th], pol, model=model).r, plain.r, rtol=1e-6)
        quiet = rough(glass, [sigma], [wl], [th], pol, model=model, t_factor=False)
        assert complex(quiet.t[0, 0] / plain.t[0, 0]) == pytest.approx(1, rel=1e-6)
    if model == "debye_waller":
        loss = float(plain.R[0, 0] - out.R[0, 0])
        assert loss == pytest.approx(float(roughness.tis_estimate(plain.R[0, 0], sigma, wl, th)), rel=precision.tol(2e-3, 1e-9))


def test_roughness_checks_and_gradient(x64):
    assert roughness.check_roughness(1e-9, 500e-9) == []
    assert any("k sigma" in m for m in roughness.check_roughness(60e-9, 500e-9))
    assert any("interface 1" in m for m in roughness.check_roughness([0.0, 5e-9, 0.0], 500e-9, [10e-9, 200e-9]))
    s = tmmax.make_stack([1.0, 2.0, 1.52], [2e-7])
    f = lambda x: rough(s, x * jnp.ones(2) * 1e-9, th=[0.4], pol="p").R.sum()  # noqa: E731
    assert float(jax.grad(f)(3.0)) == pytest.approx(float(f(3.0 + 1e-5) - f(3.0 - 1e-5)) / 2e-5, rel=1e-6)
    with pytest.raises(ValueError, match="model"):
        rough(s, [0.0, 0.0], model="gauss")


def test_roughness_agrees_with_a_graded_interface(x64):
    """For a small sigma the Nevot-Croce factor equals slicing an error-function profile."""
    glass, wl = tmmax.make_stack([1.0, 1.52], []), [600e-9]
    error = []
    for sigma in (4e-9, 2e-9):
        mats, d = interlayers.graded_interface(*glass.materials, sigma=sigma, n_sublayers=60, model="linear_eps")
        exact = tmmax.spectrum(interlayers.insert_layers(glass, 0, mats, d), wl).R[0, 0]
        plain = tmmax.spectrum(glass, wl).R[0, 0]
        error.append(abs(float((rough(glass, [sigma], wl).R[0, 0] - exact) / (plain - exact))))
    assert error[1] < 0.12


# ---- graded layers ---------------------------------------------------------------------------------------------------


def linear_layer(k, n_end=2.3, pol="p"):
    n, d = profiles.discretize_index(profiles.linear_profile, 500e-9, k, 1.45, n_end)
    return tmmax.spectrum(profiles.graded_stack(n, d, exit=1.52), [600e-9], [np.pi / 4], polarization=pol).R[0, 0]


def test_slicing_converges(x64):
    exact = float(linear_layer(4096))
    k = np.array([10, 20, 40, 80])
    err = np.array([abs(float(linear_layer(int(i))) - exact) for i in k])
    assert -2.4 < np.polyfit(np.log(k), np.log(err), 1)[0] < -1.6
    value, guess = profiles.discretization_error(linear_layer, 20)
    assert abs(float(value) - exact) < err[2] / 10 and err[2] / 3 < float(guess) < 3 * err[2]
    n = profiles.sublayers_for_tolerance(linear_layer, 1e-6)
    assert abs(float(linear_layer(n)) - exact) < 2e-6
    with pytest.raises(ValueError, match="above"):
        profiles.sublayers_for_tolerance(linear_layer, 1e-16, max_sublayers=16)
    f = lambda x: linear_layer(20, x)  # noqa: E731
    assert float(jax.grad(f)(2.3)) == pytest.approx(float(f(2.3 + 1e-6) - f(2.3 - 1e-6)) / 2e-6, rel=1e-6)


def test_profiles(precision):
    z, d = profiles.slice_midpoints(1.0, 4)
    np.testing.assert_allclose(z, [0.125, 0.375, 0.625, 0.875])
    assert float(d.sum()) == 1
    np.testing.assert_allclose(profiles.exponential_profile(jnp.asarray([0.0, 1.0]), 1.5, 2.0), [1.5, 2.0], rtol=1e-6)
    np.testing.assert_allclose(profiles.erf_profile(jnp.asarray([-9.0, 0.5, 9.0]), 1.0, 2.0), [1, 1.5, 2], rtol=1e-6)
    sine = profiles.discretize_index(profiles.sinusoidal_profile, 40 * 170e-9, 1280, 1.8, 0.1, 40)
    wl = np.linspace(560e-9, 660e-9, 201)
    s = profiles.graded_stack(*sine, incident=1.8, exit=1.8)
    R = np.asarray(tmmax.spectrum(s, wl).R[0])
    band = wl[R > 0.5 * R.max()]
    assert (band.min() + band.max()) / 2 == pytest.approx(2 * 1.8 * 170e-9, rel=5e-3)


def test_columns_and_mixture_layers(x64):
    mats = profiles.mixture_layers(Constant(1.45), Constant(2.3), jnp.linspace(0, 1, 6), model="linear_eps")
    s = profiles.graded_stack(mats, jnp.full(6, 5e-8), exit=1.52)
    columns = jnp.stack([nk(m, jnp.asarray(WL)) for m in mats], 1)
    t = profiles.stack_from_nk(columns, jnp.full(6, 5e-8), WL, exit=1.52)
    np.testing.assert_allclose(tmmax.spectrum(s, WL).R, tmmax.spectrum(t, WL).R, atol=1e-13)


def test_interlayers(x64):
    s = tmmax.make_stack([1.0, 2.0, 1.52], [1e-7])
    zero = interlayers.with_roughness(s, 0.0)
    np.testing.assert_allclose(tmmax.spectrum(zero, WL).R, tmmax.spectrum(s, WL).R, atol=1e-14)
    r = interlayers.with_roughness(s, 5e-9, void_fraction=0.4)
    assert r.n_layers == 2 and float(interlayers.void_fraction(r.materials[-1])) == pytest.approx(0.4)
    thick = tmmax.make_stack([1.0, 2.0, 1.52, 1.0], [1e-7, 1e-3], incoherent=[False, True])
    assert interlayers.insert_layers(thick, 1, (Constant(1.7),), 1e-9).incoherent == (False, False, True)
    np.testing.assert_allclose(nk(interlayers.intermix_layer(Constant(1.5), Constant(2.0), fraction=1.0), 5e-7), 2.0)
    with pytest.raises(ValueError, match="position"):
        interlayers.insert_layers(s, 3, (Constant(1.7),), 1e-9)


# ---- gain ------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("k", [-0.01, -0.05])
def test_gain_slab_against_byrnes(precision, k):
    d, wl = 2e-6, 633e-9
    g = float(active.gain_from_k(k, wl))
    s = tmmax.make_stack([1.0, active.with_gain(Constant(1.5), g), 1.0], [d])
    for th in (0.0, 0.5, 1.2):
        for pol in "sp":
            ref = tmm.coh_tmm(pol, [1, 1.5 + 1j * k, 1], [np.inf, d, np.inf], th, wl)
            out = tmmax.spectrum(s, [wl], [th], polarization=pol)
            assert float(out.R[0, 0]) == pytest.approx(ref["R"], rel=precision.tol(2e-5, 1e-11), abs=precision.tol(2e-6, 1e-11))
            assert float(out.T[0, 0]) == pytest.approx(ref["T"], rel=precision.tol(2e-5, 1e-11))
            assert float(out.A[0, 0]) < 0
    assert float(active.k_from_gain(g, wl)) == pytest.approx(k, rel=1e-6)


def test_gain_placement(x64):
    gain = active.with_gain(Constant(1.5), 1e5)
    active.check_gain_placement(tmmax.make_stack([1.0, gain, 1.0], [1e-6]), WL)
    with pytest.raises(ValueError, match="incidence"):
        active.check_gain_placement(tmmax.make_stack([gain, 1.0], []), WL)
    behind = tmmax.make_stack([1.0, gain], [])
    active.check_gain_placement(behind, WL)
    assert np.asarray(diagnostics(behind, WL).gain_halfspace).all() and np.asarray(flagged(diagnostics(behind, WL))).all()


def test_incoherent_gain_threshold(x64):
    R1 = ((3.5 - 1) / (3.5 + 1)) ** 2
    for factor, lases in ((0.4, False), (1.5, True)):
        P = np.sqrt(factor) / R1
        g = np.log(P) / 1e-4
        s = tmmax.make_stack([1.0, active.with_gain(Constant(3.5), g), 1.0], [1e-4], incoherent=[True])
        out = tmmax.spectrum(s, [1e-6])
        if not lases:
            ref = tmm.inc_tmm("s", [1, 3.5 + 1j * float(active.k_from_gain(g, 1e-6)), 1], [np.inf, 1e-4, np.inf], ["i"] * 3, 0, 1e-6)
            assert float(out.R[0, 0]) == pytest.approx(ref["R"], rel=1e-9) and float(out.T[0, 0]) == pytest.approx(ref["T"], rel=1e-9)
            assert float(out.T[0, 0]) > 1
        d = diagnostics(s, [1e-6])
        assert float(d.incoherent_loop_gain[0, 0]) == pytest.approx(factor, rel=1e-6)
        assert bool(flagged(d)[0, 0]) is lases and any("laser" in m for m in describe(d)) is lases


# ---- diagnostics -----------------------------------------------------------------------------------------------------


def test_diagnostics(precision):
    tir = diagnostics(tmmax.make_stack([1.5, 1.0], []), [500e-9], [np.deg2rad(60)])
    assert tir.evanescent[0, 0].tolist() == [False, True] and not np.asarray(tir.ambiguous_branch).any() and not bool(flagged(tir)[0, 0])
    beyond = diagnostics(tmmax.make_stack([1.0, 1.5], []), [500e-9], xi=[1.2])
    assert bool(beyond.evanescent_incidence[0, 0]) and bool(flagged(beyond)[0, 0]) and "undefined" in describe(beyond)[0]
    silicon = tmmax.make_stack(["Air", "Si", "Air"], [1e-7])
    d = diagnostics(silicon, [500e-9])
    assert d.out_of_range[0, 0].tolist() == [False, True, False] and "medium 1" in describe(d, wavelengths=[500e-9])[0]
    metal = diagnostics(tmmax.make_stack([1.0, 1.5, 0.2 + 5j, 1.5], [1e-7, 50e-6]), [500e-9])
    opaque = metal.opaque_layer[0, 0].tolist()
    assert opaque == [False, True] and any("opaque" in m for m in describe(metal))
    mirror = tmmax.make_stack([1.0, *[2.3, 1.45] * 10, 1.52], [6e-8, 9e-8] * 10)
    assert float(diagnostics(mirror, WL, [0.0, 1.0], polarization="p").energy_residual.max()) < precision.tol(2e-5, 1e-12)
    assert describe(diagnostics(mirror, WL)) == []
    with pytest.raises(ValueError, match="polarization"):
        diagnostics(mirror, WL, polarization="u")


def test_kernel_info(x64):
    grid = jnp.asarray([1.0, 2.0, 1.5], complex)
    res = core.coherent_point(grid, jnp.asarray([1e-7]), 5e-7, 0.0, return_info=True)
    assert isinstance(res.info, core.Diagnostics) and res.info.evanescent.shape == (3,)
    assert core.coherent_point(grid, jnp.asarray([1e-7]), 5e-7, 0.0).info is None
