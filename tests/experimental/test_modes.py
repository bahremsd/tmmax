"""Guided modes, photonic crystals and surface states (MODE-03 to MODE-06), lasing threshold (ADV-07)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tmmax
from tmmax import plasmonics as spr
from tmmax.experimental import active, modes
from tmmax.materials import Sellmeier, constant, nk
from tmmax.roots import bisect_scan

WL = 1.55e-6


def guide(d=600e-9, core=2.0):
    return tmmax.make_stack([1.0, core, 1.45], [d])


# ---- photonic crystals -----------------------------------------------------------------------------------------------


def crystal(nh=2.3, nl=1.45, wl0=550e-9):
    return tmmax.make_stack([1.0, nh, nl, 1.0], [wl0 / 4 / nh, wl0 / 4 / nl])


def test_quarter_wave_gaps(x64):
    c, wl0 = crystal(), 550e-9
    for order in (1, 3):
        short, long = (float(v) for v in modes.quarter_wave_stopband(2.3, 1.45, wl0, order=order))
        edge = lambda wl, _: jnp.abs(modes.half_trace(c, wl, 0.0)[0, 0].real) - 1
        for wl in (short, long):
            assert float(bisect_scan(edge, wl * 0.995, wl * 1.005, None)) == pytest.approx(wl, rel=1e-9)
    assert wl0 * (1 / short - 1 / long) == pytest.approx(0.29113, abs=1e-5)
    assert not bool(modes.in_gap(c, wl0 / 2 * 1.001, 0.0)[0, 0])
    with pytest.raises(ValueError, match="odd"):
        modes.quarter_wave_stopband(2.3, 1.45, wl0, order=2)


def test_bloch_against_a_long_mirror(x64):
    c, wl = crystal(), np.linspace(420e-9, 760e-9, 341)
    many = tmmax.make_stack([1.0, *[2.3, 1.45] * 60, 1.0], list(c.thickness) * 60)
    gap = np.asarray(modes.in_gap(c, wl, 0.0))[0]
    R = np.asarray(tmmax.spectrum(many, wl).R[0])
    inside = gap & np.roll(gap, 3) & np.roll(gap, -3)
    assert R[inside].min() > 0.9999
    decay = float(modes.bloch_phase(c, 550e-9, 0.0)[0, 0].imag)
    T = [float(tmmax.spectrum(tmmax.make_stack([1.0, *[2.3, 1.45] * n, 1.0], list(c.thickness) * n), [550e-9]).T[0, 0]) for n in (10, 11)]
    assert np.log(T[0] / T[1]) == pytest.approx(2 * decay, rel=1e-3)
    h = modes.half_trace(c, wl, [0.0, 0.7])
    np.testing.assert_allclose(h.imag, 0, atol=1e-13)
    np.testing.assert_allclose(modes.half_trace(c, wl, 0.0, polarization="p"), modes.half_trace(c, wl, 0.0), atol=1e-12)


def test_omnidirectional_mirror():
    wl = np.linspace(400e-9, 800e-9, 81)
    assert not modes.omnidirectional_band(crystal(1.8, 1.45), wl, 1.0).any()
    good = modes.omnidirectional_band(crystal(3.6, 1.45, 600e-9), wl, 1.0)
    assert good.any() and not good.all()


def test_bloch_admittance(x64):
    same = tmmax.make_stack([1.0, 1.7, 1.7, 1.0], [80e-9, 50e-9])
    q = np.sqrt(1.7**2 - 0.6**2)
    assert complex(modes.bloch_admittance(same, 600e-9, 0.6)[0, 0]) == pytest.approx(q, abs=1e-9)
    assert complex(modes.bloch_admittance(same, 600e-9, 0.6, polarization="p")[0, 0]) == pytest.approx(1.7**2 / q, abs=1e-9)
    # light on the half-infinite crystal: r = (1 - Y) / (1 + Y) equals a very long mirror
    Y = complex(modes.bloch_admittance(crystal(), 550e-9, 0.0)[0, 0])
    many = tmmax.make_stack([1.0, *[2.3, 1.45] * 40, 1.0], list(crystal().thickness) * 40)
    assert (1 - Y) / (1 + Y) == pytest.approx(complex(tmmax.spectrum(many, [550e-9]).r[0, 0]), abs=1e-9)


# ---- guided modes ----------------------------------------------------------------------------------------------------


def test_slab_reference_values():
    assert modes.slab_modes(1.45, 2.0, 1.0, 600e-9, WL)[0] == pytest.approx(1.82231989, abs=2e-8)
    assert modes.slab_modes(1.45, 2.0, 1.0, 600e-9, WL, polarization="p")[0] == pytest.approx(1.72755129, abs=2e-8)
    assert modes.slab_modes(1.45, 1.3, 1.0, 600e-9, WL).size == 0


@pytest.mark.parametrize("pol", ["s", "p"])
@pytest.mark.parametrize("d", [600e-9, 2.4e-6])
def test_bound_modes(x64, pol, d):
    exact = modes.slab_modes(1.45, 2.0, 1.0, d, WL, polarization=pol)
    found = modes.find_modes(guide(d), WL, xi_min=1.4501, xi_max=1.9999, polarization=pol)
    n = np.asarray(found.neff)[np.asarray(found.valid)]
    assert n.size == exact.size
    np.testing.assert_allclose(n.real, exact, atol=1e-10)
    np.testing.assert_allclose(n.imag, 0, atol=1e-12)
    assert int(modes.count_modes(guide(d), WL, box=(1.4501, 1.9999, -0.01, 0.01), polarization=pol)) == exact.size


def test_multilayer_mode_is_a_pole_of_r(x64):
    s = tmmax.make_stack([1.0, 2.0, 1.6, 2.2, 1.45], [250e-9, 100e-9, 300e-9])
    m = modes.find_modes(s, WL, xi_min=1.451, xi_max=2.199)
    assert bool(m.valid[0])
    x = float(m.neff[0].real)
    near = tmmax.spectrum(s, [WL], xi=[x + 1e-7]).r[0, 0]
    assert abs(near) > 1e4


def test_plasmon_modes(x64):
    gold, wl = 0.18344 + 3.4332j, 633e-9
    single = tmmax.make_stack([1.333, gold], [])
    x = modes.refine_mode(1.45 + 0.02j, single, wl, polarization="p")
    assert complex(x) == pytest.approx(complex(spr.spp_index(gold, 1.333)), abs=1e-12)
    length = float(modes.propagation_length(x, wl))
    assert length == pytest.approx(wl / (4 * np.pi * complex(x).imag))
    film = lambda d: tmmax.make_stack([1.5, 0.05 + 4.2j, 1.5], [d])
    pair = modes.find_modes(film(20e-9), wl, xi_min=1.5005, xi_max=2.5, polarization="p")
    n = np.asarray(pair.neff)[np.asarray(pair.valid)]
    assert n.size == 2 and n[1].imag < n[0].imag / 20  # long-range and short-range plasmon
    alone = complex(modes.refine_mode(n[1], film(300e-9), wl, polarization="p"))
    assert alone == pytest.approx(complex(spr.spp_index(0.05 + 4.2j, 1.5)), abs=1e-6)


def test_leaky_mode(x64):
    """A guide on a silicon substrate leaks: the pole matches the width of the resonance seen through the substrate."""
    s = tmmax.make_stack([1.0, 2.0, 1.45, 3.48], [600e-9, 800e-9])
    bound = modes.find_modes(tmmax.make_stack([1.0, 2.0, 1.45], [600e-9]), WL, xi_min=1.46, xi_max=1.99).neff[0]
    x = complex(modes.refine_mode(bound + 1e-6j, s, WL, sheet=(1, -1)))
    assert x.real == pytest.approx(float(bound.real), abs=1e-3) and 0 < x.imag < 1e-2
    # from the substrate side the phase of r turns by 2 pi around Re(x) with the slope 2 / Im(x)
    back = tmmax.make_stack([3.48, 1.45, 2.0, 1.0], [800e-9, 600e-9])
    xi = x.real + x.imag * np.array([-1e-3, 1e-3])
    r = np.asarray(tmmax.spectrum(back, [WL], xi=xi).r[:, 0])
    assert abs(np.angle(r[1] / r[0])) / (xi[1] - xi[0]) == pytest.approx(2 / x.imag, rel=2e-2)


def test_gradient_and_group_index(x64):
    f = lambda d: modes.refine_mode(1.82, guide().with_thickness(d[None]), WL).real
    d = jnp.asarray(600e-9)
    h = 1e-12
    exact = lambda t: modes.slab_modes(1.45, 2.0, 1.0, t, WL)[0]
    assert float(jax.grad(f)(d)) == pytest.approx((exact(600e-9 + 100 * h) - exact(600e-9 - 100 * h)) / (200 * h), rel=1e-5)
    glass = Sellmeier(b=[2.8], c_um2=[0.02])
    s = tmmax.make_stack([1.0, glass, 1.45], [600e-9])
    n = lambda wl: float(nk(glass, jnp.asarray(wl)).real)
    e = lambda wl: modes.slab_modes(1.45, n(wl), 1.0, 600e-9, wl)[0]
    fd = e(WL) - WL * (e(WL * 1.0001) - e(WL * 0.9999)) / (2e-4 * WL)
    assert float(modes.group_index(s, WL, e(WL)).real) == pytest.approx(fd, rel=1e-6)


@pytest.mark.parametrize("pol", ["s", "p"])
def test_profile_and_confinement(x64, pol):
    d = 1.6e-6
    s = guide(d)
    for order, n in enumerate(modes.slab_modes(1.45, 2.0, 1.0, d, WL, polarization=pol)):
        z = np.linspace(-3e-6, 5e-6, 4001)
        p = modes.mode_profile(s, WL, n, z, polarization=pol)
        inside = (z > 0) & (z < d)
        field = np.asarray(p.E if pol == "s" else p.H)
        field = (field / field[np.abs(field).argmax()]).real
        assert np.sum(np.diff(np.sign(field[inside])) != 0) == order
        assert np.abs(np.diff(field)).max() < 0.02  # continuous
        for measure, y in (("intensity", p.intensity), ("power", p.power)):
            parts = np.asarray(modes.layer_integrals(s, WL, n, polarization=pol, measure=measure))
            share = np.trapezoid(np.where(inside, y, 0), z) / np.trapezoid(y, z)
            assert parts[1] / parts.sum() == pytest.approx(share, abs=5e-3) and (parts > 0).all()
        assert float(modes.confinement_factor(s, WL, n, layer=0, polarization=pol)) < 1
    if pol == "s":  # cosine inside, exponentials outside
        n = modes.slab_modes(1.45, 2.0, 1.0, d, WL)[0]
        z = np.linspace(0, d, 101)
        k0, kappa, gamma = 2 * np.pi / WL, np.sqrt(4 - n * n), np.sqrt(n * n - 1)
        E = np.cos(k0 * kappa * z - np.arctan(gamma / kappa))
        got = np.asarray(modes.mode_profile(s, WL, n, z).E)
        np.testing.assert_allclose(np.abs(got) / np.abs(got).max(), np.abs(E) / np.abs(E).max(), atol=1e-9)


def test_dispersion_map_and_branches(x64):
    wl = np.linspace(1.0e-6, 3.2e-6, 111)
    s = guide(900e-9)
    start = modes.slab_modes(1.45, 2.0, 1.0, 900e-9, wl[0])
    n, alive = modes.follow_modes(s, wl, start)
    assert n.shape == (len(start), 111)
    for i in range(len(start)):
        for j in range(0, 111, 10):
            exact = modes.slab_modes(1.45, 2.0, 1.0, 900e-9, wl[j])
            if i < len(exact):
                assert bool(alive[i, j]) and complex(n[i, j]).real == pytest.approx(exact[i], abs=1e-8)
            else:
                assert not bool(alive[i, j])
    xi = np.linspace(1.46, 1.99, 400)
    m = np.asarray(modes.dispersion_map(s, wl[:1], xi, polarization="s"))[:, 0]
    dark = xi[1:-1][(m[1:-1] < m[:-2]) & (m[1:-1] < m[2:])]
    assert all(np.abs(dark - e).min() < 2e-3 for e in start)
    assert modes.dispersion_map(s, wl[:3], xi, quantity="im_r").shape == (400, 3)
    with pytest.raises(ValueError, match="quantity"):
        modes.dispersion_map(s, wl, xi, quantity="x")


# ---- surface states --------------------------------------------------------------------------------------------------


def test_tamm_plasmon(x64):
    wl0, metal = 700e-9, 0.14 + 4.5j
    h, low = wl0 / 4 / 2.3, wl0 / 4 / 1.45
    s = tmmax.make_stack([1.0, *[2.3, 1.45] * 7, 1.8, metal, 1.5], [*[h, low] * 7, 80e-9, 45e-9])
    wl = np.linspace(640e-9, 820e-9, 1801)
    R = np.asarray(tmmax.spectrum(s, wl).R[0])
    phase = np.asarray(jax.vmap(lambda w: modes.tamm_phase(s, w, layer=14))(jnp.asarray(wl)))
    i = np.flatnonzero((phase[:-1] * phase[1:] < 0) & (np.abs(phase[:-1]) < 1))
    root = bisect_scan(lambda w, _: modes.tamm_phase(s, w, layer=14), wl[i[0]], wl[i[0] + 1], None)
    inside = (wl > 660e-9) & (wl < 800e-9)
    dip = wl[inside][R[inside].argmin()]
    assert R[inside].min() < 0.9 and float(root) == pytest.approx(dip, abs=0.5e-9)
    assert abs(complex(modes.tamm_condition(s, root, layer=14))) < 0.2


def test_bloch_surface_wave(x64):
    wl = 633e-9
    s = tmmax.make_stack([1.0, 1.45, *[2.1, 1.45] * 6, 1.52], [500e-9, *[110e-9, 180e-9] * 6])
    scan = modes.bsw_scan(s, wl, 0, np.array([450e-9, 500e-9, 550e-9]), xi_min=1.0, xi_max=1.52, sheet=(1, -1))
    assert scan.neff.shape == (3, 4)
    first = np.asarray(scan.neff[:, 0])
    assert np.isfinite(first).all() and (first.imag > -1e-9).all()


def test_attenuated_total_reflection():
    assert float(modes.atr_absorbance(1.0)) == 0 and float(modes.atr_absorbance(0.1)) == pytest.approx(1)
    d = float(modes.atr_penetration_depth(1e-5, 4.0, 1.4, np.pi / 4))
    assert d == pytest.approx(1e-5 / (2 * np.pi * np.sqrt(16 * 0.5 - 1.96)), rel=1e-5)
    assert np.isnan(modes.atr_penetration_depth(1e-5, 4.0, 1.4, 0.1))


# ---- lasing ----------------------------------------------------------------------------------------------------------


def test_threshold_of_a_slab(x64):
    s = tmmax.make_stack([1.0, 3.5, 1.0], [1e-6])
    out = active.lasing_threshold(s, [1.0], wavelength_guess=1e-6)
    assert bool(out.converged) and float(out.wavelength) == pytest.approx(999.246e-9, abs=2e-12)
    kappa = float(out.gain * out.wavelength / (4 * np.pi))
    assert kappa == pytest.approx(0.093402, abs=1e-6)
    n = 3.5 - 1j * kappa  # exact round-trip condition
    r = (n - 1) / (n + 1)
    assert r**2 * np.exp(4j * np.pi * n * 1e-6 / float(out.wavelength)) == pytest.approx(1, abs=1e-9)
    f = lambda d: active.lasing_threshold(s.with_thickness(d[None]), [1.0], wavelength_guess=1e-6).gain * 1e-6
    h = 1e-12
    assert float(jax.grad(f)(jnp.asarray(1e-6))) == pytest.approx(float(f(jnp.asarray(1e-6 + h)) - f(jnp.asarray(1e-6 - h))) / (2 * h), rel=1e-5)
    lossy = tmmax.make_stack([1.0, 3.5, 3.5 + 0.01j, 1.0], [0.5e-6, 0.5e-6])
    assert float(active.lasing_threshold(lossy, [1.0, 0.0], wavelength_guess=1e-6).gain) > float(out.gain)


def test_vertical_cavity_laser(x64):
    wl0, hi, lo = 980e-9, constant(3.52), constant(2.95)
    q = lambda m: wl0 / 4 / float(m.n)
    pairs = lambda n: ([hi, lo] * n, [q(hi), q(lo)] * n)
    top, bottom = pairs(20), ([lo, hi] * 24, [q(lo), q(hi)] * 24)
    s = tmmax.make_stack(
        [1.0, *top[0], hi, constant(3.6), hi, *bottom[0], hi],
        [*top[1], (wl0 / 3.52 - 24e-9) / 2, 24e-9 * 3.52 / 3.6, (wl0 / 3.52 - 24e-9) / 2, *bottom[1]],
    )
    wl = np.linspace(975e-9, 985e-9, 20001)
    start = active.cold_cavity_resonances(s, wl, n_max=2)
    weights = np.zeros(s.n_layers)
    weights[41] = 1
    out = active.lasing_threshold(s, weights, wavelength_guess=start[0])
    assert bool(out.converged) and abs(float(out.wavelength) - wl0) < 1e-9
    assert 5e3 < float(out.gain) < 1e5  # some hundred 1/cm
