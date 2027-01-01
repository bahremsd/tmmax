"""Ellipsometry against Byrnes, pyElli, analytic limits and brute-force averages (ELL-01 to 03, 05 to 07)."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tmm

import tmmax
from tmmax import ellipsometry as el

PYELLI = json.loads((Path(__file__).parent / "data" / "pyelli_refs.json").read_text())
WL = 633e-9
SI = 3.882 + 0.019j


def _stack(nk, d, flags=None):
    return tmmax.make_stack([complex(n) for n in nk], d, incoherent=flags)


@pytest.mark.parametrize("name", list(PYELLI["cases"]))
def test_against_pyelli(precision, name):
    ref = PYELLI["cases"][name]
    nk = np.array(ref["nk_re"]) + 1j * np.array(ref["nk_im"])
    angles = np.deg2rad(PYELLI["angle_deg"])
    out = el.evaluate(_stack(nk, ref["d"]), PYELLI["wavelength_m"], angles)
    tol = precision.tol(3e-4, 1e-9)
    np.testing.assert_allclose(jnp.rad2deg(out.psi), ref["psi"], atol=tol * 60)
    diff = el.circular_diff(out.delta, np.deg2rad(ref["delta"]))
    np.testing.assert_allclose(diff[1:], 0, atol=tol)
    np.testing.assert_allclose(out.rho[1:], np.array(ref["rho_re"])[1:] + 1j * np.array(ref["rho_im"])[1:], atol=tol * 5)
    pair = tmmax.spectrum(_stack(nk, ref["d"]), PYELLI["wavelength_m"], angles, polarization="both")
    M = np.array(ref["mueller"])
    ours = el.mueller(pair)  # pyElli normalises to M[0, 0] = 1
    np.testing.assert_allclose(ours[..., :2, :2], M[..., :2, :2], atol=tol)
    np.testing.assert_allclose(np.abs(ours[..., 2:, 2:]), np.abs(M[..., 2:, 2:]), atol=tol)


def test_against_byrnes_ellips(precision):
    for d in (1e-9, 50e-9, 300e-9):
        for th in (0.6, 1.2):
            ref = tmm.ellips([1, 1.457, SI], [np.inf, d, np.inf], th, WL)
            out = el.evaluate(_stack([1, 1.457, SI], [d]), [WL], [th])
            assert float(out.psi[0, 0]) == pytest.approx(ref["psi"], abs=precision.tol(1e-4, 1e-10))
            assert abs(float(el.circular_diff(el.delta_to_byrnes(out.delta[0, 0]), ref["Delta"]))) < precision.tol(3e-4, 1e-10)
            assert abs(float(el.circular_diff(el.delta_from_byrnes(ref["Delta"]), out.delta[0, 0]))) < precision.tol(3e-4, 1e-10)


def test_bare_glass_and_transmission(x64):
    glass = _stack([1.0, 1.5], [])
    brewster = np.arctan(1.5)
    out = el.evaluate(glass, [WL], [0.0, brewster - 0.1, brewster, brewster + 0.1], delta_range="-pi_pi")
    assert float(out.psi[0, 0]) == pytest.approx(np.pi / 4)
    assert abs(float(out.delta[1, 0])) == pytest.approx(np.pi) and float(out.delta[3, 0]) == pytest.approx(0, abs=1e-12)
    assert float(out.psi[2, 0]) < 1e-12
    th = 0.8
    t = el.evaluate(glass, [WL], [th], mode="transmission")
    ci, ct = np.cos(th), np.sqrt(1 - (np.sin(th) / 1.5) ** 2)
    assert complex(t.rho[0, 0]) == pytest.approx((ci + 1.5 * ct) / (ct + 1.5 * ci))
    np.testing.assert_allclose(out.N**2 + out.C**2 + out.S**2, 1, rtol=1e-12)


def test_total_internal_reflection_ellipsometry(x64):
    nk, d = [1.515, 0.18 + 3.4j, 1.33], [45e-9]
    for deg in np.linspace(70, 85, 6):
        ref = tmm.ellips(nk, [np.inf, *d, np.inf], np.deg2rad(deg), WL)
        out = el.evaluate(_stack(nk, d), [WL], [np.deg2rad(deg)])
        assert float(out.psi[0, 0]) == pytest.approx(ref["psi"], abs=1e-9)
        assert abs(float(el.circular_diff(el.delta_to_byrnes(out.delta[0, 0]), ref["Delta"]))) < 1e-9


def test_conversions(precision):
    psi, delta = jnp.linspace(0.1, 1.4, 7), jnp.linspace(-3.0, 3.0, 7)
    back = el.psi_delta_from_rho(el.rho_from_psi_delta(psi, delta))
    np.testing.assert_allclose(back.psi, psi, rtol=precision.tol(1e-5, 1e-12))
    np.testing.assert_allclose(back.delta, delta, atol=precision.tol(1e-5, 1e-12))
    x = el.NCS(jnp.cos(2 * psi), jnp.sin(2 * psi) * jnp.cos(delta), jnp.sin(2 * psi) * jnp.sin(delta))
    again = el.psi_delta_from_ncs(x, delta_range="-pi_pi")
    np.testing.assert_allclose(again.delta, delta, atol=precision.tol(1e-5, 1e-12))
    np.testing.assert_allclose(again.psi, psi, atol=precision.tol(1e-5, 1e-12))
    wrapped = el.wrap_delta(jnp.asarray([-1e-9, 0.0, 7.0], precision.real))
    assert (wrapped < 2 * np.pi).all() and (wrapped >= 0).all()
    assert float(el.to_degrees(jnp.pi)) == pytest.approx(180)


def test_gradients_and_layouts(x64):
    s = _stack([1, 1.457, SI], [100e-9])
    brewster = float(np.arctan(3.882))
    g = jax.grad(lambda d: el.evaluate(s.with_thickness(d), [WL], [brewster]).C[0, 0])(s.thickness)
    assert np.isfinite(g).all()
    wl, th = np.array([5e-7, 6e-7, 7e-7]), np.array([1.0, 1.1, 1.2])
    pair, grid = el.evaluate(s, wl, th, paired=True), el.evaluate(s, wl, th)
    np.testing.assert_allclose(pair.psi, np.diagonal(grid.psi), rtol=1e-12)
    el.evaluate.clear_cache()
    el.evaluate(s, wl, th)
    el.evaluate(s.with_thickness(2 * s.thickness), wl, th)
    assert el.evaluate._cache_size() == 1
    with pytest.raises(ValueError, match="evaluate_incoherent"):
        el.evaluate(_stack([1, 1.5, 1], [1e-3], [1]), wl)
    named = el.from_names(["Air", "SiO2", "TiO2"], [1e-7], wl, th)
    assert named.psi.shape == (3, 3)


def test_pseudo_dielectric(x64):
    assert complex(el.substrate_rho(4.0, np.pi / 4)) == pytest.approx(-0.45142, abs=1e-5)
    rng = np.random.default_rng(0)
    for n_a in (1.0, 1.33):
        for _ in range(10):
            n = rng.uniform(1.5, 5) + 1j * rng.uniform(0, 4)
            th = rng.uniform(0.3, 1.3)
            ratio = el.evaluate(_stack([n_a, n], []), [WL], [th]).rho[0, 0]
            assert complex(el.pseudo_dielectric(ratio, th, n_ambient=n_a)) == pytest.approx(n * n, rel=1e-9)
            assert complex(el.pseudo_nk(ratio, th, n_ambient=n_a)) == pytest.approx(n, rel=1e-9)
            flipped = el.pseudo_dielectric(jnp.conj(ratio), th, n_ambient=n_a)
            assert np.sign(flipped.imag) == -np.sign((n * n).imag)


def test_mueller_properties(precision):
    s = _stack([1, 2.1 + 0.02j, 1.46, SI], [80e-9, 50e-9])
    pair = tmmax.spectrum(s, [WL], [0.4, 1.1], polarization="both")
    M, x = el.mueller(pair), el.ncs(pair)
    tol = precision.tol(2e-6, 1e-12)
    np.testing.assert_allclose(M, el.mueller_from_ncs(x), atol=tol)
    np.testing.assert_allclose(el.depolarization_index(M), 1, atol=tol)
    np.testing.assert_allclose(el.degree_of_polarization(x), 1, atol=tol)
    np.testing.assert_allclose((M**2).sum((-1, -2)), 4, atol=4 * tol)
    other = el.mueller(pair, s34_sign=1)
    changed = np.argwhere(np.abs(np.asarray(other - M))[1, 0] > 1e-4).tolist()
    assert changed == [[2, 3], [3, 2]]
    raw = el.mueller(pair, normalized=False)
    np.testing.assert_allclose(raw[..., 0, 0], (abs(pair.s.r) ** 2 + abs(pair.p.r) ** 2) / 2, atol=tol)
    mixed = 0.3 * raw[0, 0] + 0.7 * raw[1, 0]
    P = el.degree_of_polarization(el.NCS(-mixed[0, 1] / mixed[0, 0], mixed[2, 2] / mixed[0, 0], mixed[3, 2] / mixed[0, 0]))
    di = float(el.depolarization_index(mixed))
    assert di < 1 and di**2 == pytest.approx(float((1 + 2 * P**2) / 3), rel=1e-5)


def _phase_average(nk, d, thick, th, wl, m=720):
    """Brute force: coherent intensities averaged over one fringe of every thick layer."""
    base = _stack(nk, d)
    xi = nk[0] * np.sin(th)
    grids = np.meshgrid(*[(np.arange(m) + 0.5) / m - 0.5] * len(thick), indexing="ij")
    shifts = np.zeros((grids[0].size, len(d)))
    for j, g in zip(thick, grids):
        q = np.sqrt(complex(nk[j + 1]) ** 2 - xi**2).real
        shifts[:, j] = g.ravel() * wl / (2 * q)
    f = lambda dz: el.intensities(tmmax.spectrum(base.with_thickness(base.thickness + dz), [wl], [th], polarization="both"))  # noqa: E731
    return jax.tree_util.tree_map(lambda x: x.mean(0), jax.vmap(f)(jnp.asarray(shifts)))


def test_backside_light_vs_phase_average(x64):
    nk, d, th = [1.0, 2.0 + 0.01j, 1.5, 1.0], [100e-9, 200e-6], np.deg2rad(70)
    out = el.evaluate_incoherent(_stack(nk, d, [0, 1]), [WL], [th])
    ref = el.ncs_from_intensities(_phase_average(nk, d, [1], th, WL))
    for a, b in zip(out.ncs, ref):
        assert float(a[0, 0]) == pytest.approx(float(b[0, 0]), abs=1e-10)
    assert float(out.ncs.N[0, 0]) == pytest.approx(0.872, abs=1e-3) and float(out.P[0, 0]) == pytest.approx(0.908, abs=1e-3)
    front = el.evaluate_incoherent(_stack(nk, d, [0, 1]), [WL], [th], backside_fraction=0.0)
    assert float(front.ncs.N[0, 0]) == pytest.approx(0.987, abs=1e-3) and float(front.P[0, 0]) == pytest.approx(1, abs=1e-12)
    half = lambda f: el.evaluate_incoherent(_stack(nk, d, [0, 1]), [WL], [th], backside_fraction=f).ncs.N[0, 0]  # noqa: E731
    assert np.isfinite(jax.grad(half)(0.0)) and float(half(0.5)) < 0.987


def _ray_sum(nk, d, wl, th):
    """Two thick layers (1 and 3) by following the light down and up; group amplitudes from Byrnes ``coh_tmm``."""
    xi = nk[0] * np.sin(th)
    angle = lambda n: np.arcsin(complex(xi / n))  # noqa: E731
    groups = [([nk[0], nk[1], nk[2]], [d[0]]), ([nk[2], nk[3], nk[4]], [d[2]]), ([nk[4], nk[5]], [])]
    elements = []
    for media, films in groups:
        front, back = (
            {pol: tmm.coh_tmm(pol, m, [np.inf, *f, np.inf], angle(m[0]), wl) for pol in "sp"} for m, f in ((media, films), (media[::-1], films[::-1]))
        )
        chan = lambda data, key: np.array([data[a][key] * np.conj(data[b][key]) for a, b in ("pp", "ss", "ps")])  # noqa: E731
        elements.append((chan(front, "r"), chan(front, "t"), chan(back, "r"), chan(back, "t")))
    top, mid, bottom = elements
    seen, down1 = top[0].copy(), top[1]
    up2 = np.zeros(3, complex)
    for _ in range(400):  # one pass through both thick layers per turn
        up1 = down1 * mid[0] + up2 * mid[3]
        down2 = down1 * mid[1] + up2 * mid[2]
        seen = seen + up1 * top[3]
        down1, up2 = up1 * top[2], down2 * bottom[0]
    return seen


def test_two_thick_layers_and_powers(x64):
    nk, d = [1.0, 1.9, 1.5, 1.7 + 0.1j, 1.6, 1.0], [70e-9, 100e-6, 50e-9, 80e-6]
    s = _stack(nk, d, [0, 1, 0, 1])
    out = el.incoherent_intensities(s, [WL], [0.9])
    np.testing.assert_allclose([x[0, 0] for x in out], _ray_sum(nk, d, WL, 0.9), atol=1e-12)
    powers = tmmax.spectrum(s, [WL], [0.9], polarization="both")
    np.testing.assert_allclose(out.R_pp, powers.p.R, atol=1e-13)
    T = el.incoherent_intensities(s, [WL], [0.9], mode="transmission")
    np.testing.assert_allclose(T.R_ss, powers.s.T, atol=1e-13)
    coherent = _stack(nk[:4], d[:2])
    np.testing.assert_allclose(
        el.incoherent_intensities(coherent, [WL], [0.9]).X_ps,
        el.intensities(tmmax.spectrum(coherent, [WL], [0.9], polarization="both")).X_ps,
        atol=1e-14,
    )


def test_measurement_effects(x64):
    s = _stack([1, 1.457, SI], [300e-9])
    f = el.with_angle_spread(el.with_bandwidth(el.with_thickness_nonuniformity(el.stack_intensities)))
    ideal, P = el.measured_ncs(f(s, [WL], [1.2]))
    np.testing.assert_allclose(P, 1, atol=1e-12)
    x, P = el.measured_ncs(f(s, [WL], [1.2], thickness_sigma=0.05, bandwidth_fwhm=5e-9, aoi_spread=np.deg2rad(1)))
    assert 0.3 < float(P[0, 0]) < 0.99
    rng = np.random.default_rng(0)
    thickness = el.with_thickness_nonuniformity(el.stack_intensities, n_nodes=15)
    sampled = jax.vmap(lambda z: el.stack_intensities(s.with_thickness(s.thickness * (1 + 0.05 * z)), [WL], [1.2]))(
        jnp.asarray(rng.normal(size=20000))
    )
    mean = jax.tree_util.tree_map(lambda a: a.mean(0), sampled)
    ours = thickness(s, [WL], [1.2], thickness_sigma=0.05)
    np.testing.assert_allclose(el.ncs_from_intensities(ours).C, el.ncs_from_intensities(mean).C, atol=1e-2)
    glass = _stack([1, 1.8, 1.5, 1], [1e-7, 1e-3], [0, 1])
    grad = jax.grad(lambda w: el.with_thickness_nonuniformity(el.stack_intensities)(glass, [WL], [1.0], thickness_sigma=w).R_pp.sum())(0.02)
    assert np.isfinite(grad) and ideal.N.shape == (1, 1)


def test_instrument_reports(precision):
    deg = np.deg2rad
    x = lambda psi, delta: el.NCS(jnp.cos(2 * psi), jnp.sin(2 * psi) * jnp.cos(delta), jnp.sin(2 * psi) * jnp.sin(delta))  # noqa: E731
    delta = jnp.linspace(0.01, 6.27, 60)
    seen = el.reported_psi_delta(x(0.6, delta), instrument="rae")
    assert (seen.delta >= 0).all() and (seen.delta <= np.pi + 1e-6).all()
    np.testing.assert_allclose(seen.delta, el.fold_delta_0_pi(delta), atol=precision.tol(1e-3, 1e-9))
    assert float(el.fold_delta_0_pi(deg(306.87))) == pytest.approx(deg(53.13), abs=1e-4)
    partial = el.NCS(jnp.asarray(0.0), jnp.asarray(0.3), jnp.asarray(0.4))
    assert float(jnp.rad2deg(el.reported_psi_delta(partial, instrument="rae").delta)) == pytest.approx(72.54, abs=1e-2)
    assert float(jnp.rad2deg(el.reported_psi_delta(partial).delta)) == pytest.approx(53.13, abs=1e-2)
    N, C = el.ncs_from_rae(*el.rae_fourier(partial, deg(30)), deg(30))
    np.testing.assert_allclose([N, C], [0, 0.3], atol=1e-6)
    with pytest.raises(NotImplementedError):
        el.reported_psi_delta(partial, instrument="pme")
