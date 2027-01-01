"""Characteristic matrix, equivalent layers (DES-12), rugates and Fourier synthesis (DES-13)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import brentq

import tmmax
from tmmax import design, profiles
from tmmax.core.characteristic import admittance, characteristic_matrix, characteristic_rt
from tmmax.core.kz import normal_q
from tmmax.materials import mixture, nk

WL0, NH, NL = 550e-9, 2.3, 1.45


class _Stacks:
    """Built on demand, in the precision of the running test."""

    @property
    def period(self):
        return tmmax.make_stack([1.0, NL, NH, NL, 1.0], [WL0 / 8 / NL, WL0 / 4 / NH, WL0 / 8 / NL])


S = _Stacks()


@pytest.mark.parametrize("pol", ["s", "p"])
def test_matrix_against_the_solver(x64, pol):
    n = np.array([1.0, 2.1 + 0.05j, 1.45, 3.0 + 0.3j, 1.52])
    d = np.array([80e-9, 120e-9, 30e-9])
    wl, xi = 600e-9, 0.6
    M = characteristic_matrix(n[1:-1], d, 2 * np.pi / wl, xi, polarization=pol)
    assert complex(jnp.linalg.det(M)) == pytest.approx(1, abs=1e-12)
    q = normal_q(jnp.asarray(n), xi)
    Y = admittance(jnp.asarray(n), q, pol)
    r, t = characteristic_rt(M, Y[0], Y[-1])
    out = tmmax.spectrum(tmmax.make_stack(list(n), d), [wl], xi=[xi], polarization=pol)
    assert float(jnp.abs(r) ** 2) == pytest.approx(float(out.R[0, 0]), abs=1e-12)
    assert float(jnp.abs(t) ** 2 * Y[-1].real / Y[0].real) == pytest.approx(float(out.T[0, 0]), abs=1e-12)


def test_equivalent_layer(x64):
    e = design.equivalent_layer(S.period, [WL0])
    gamma, index = complex(e.phase[0, 0]), complex(e.index[0, 0])
    assert gamma.real == pytest.approx(np.pi) and gamma.imag == pytest.approx(np.log(NH / NL), rel=1e-9)
    assert abs(index.real) < 1e-6 * abs(index.imag) and bool(e.stopband[0, 0]) and float(e.asymmetry[0, 0]) < 1e-12
    single = design.equivalent_layer(tmmax.make_stack([1.0, 1.7, 1.0], [70e-9]), [600e-9], [0.5])
    q = np.sqrt(1.7**2 - np.sin(0.5) ** 2)
    assert complex(single.index[0, 0]) == pytest.approx(q) and complex(single.phase[0, 0]) == pytest.approx(2 * np.pi / 600e-9 * q * 70e-9)
    wl = np.arange(400e-9, 800e-9, 0.2e-9)
    stop = wl[np.asarray(design.equivalent_layer(S.period, wl).stopband[0])]
    np.testing.assert_allclose([stop.min(), stop.max()], design.qw_edges(WL0, NH, NL), atol=1e-3 * WL0)
    short, long = design.qw_edges(WL0, NH, NL, order=3)  # three times narrower in frequency
    first = design.qw_edges(WL0, NH, NL)
    assert 3 * (1 / short - 1 / long) == pytest.approx(1 / first[0] - 1 / first[1])
    with pytest.raises(ValueError, match="odd"):
        design.qw_edges(WL0, NH, NL, order=2)
    assert float(design.qw_stopband_halfwidth(NH, NL)) == pytest.approx(0.146, abs=1e-3)
    # ten periods in the pass band equal one layer with the equivalent index and ten times the phase
    wl1 = 760e-9
    e1 = design.equivalent_layer(S.period, [wl1])
    n_eq, phase = float(e1.index[0, 0].real), 10 * float(e1.phase[0, 0].real)
    many = tmmax.make_stack([1.0, *[NL, NH, NL] * 10, 1.52], list(S.period.thickness) * 10)
    one = tmmax.make_stack([1.0, n_eq, 1.52], [phase * wl1 / (2 * np.pi * n_eq)])
    assert float(tmmax.spectrum(many, [wl1]).R[0, 0]) == pytest.approx(float(tmmax.spectrum(one, [wl1]).R[0, 0]), abs=1e-10)


def test_herpin_triplet(x64):
    n, phase = 1.8, 1.0
    h = design.herpin_triplet(n, phase, WL0, outer=NL, inner=NH)
    assert bool(h.converged)
    wl = np.array([0.97, 1.0, 1.03]) * WL0
    three = tmmax.spectrum(tmmax.make_stack([1.0, NL, NH, NL, 1.52], [h.d_outer, h.d_inner, h.d_outer]), wl).R[0]
    one = tmmax.spectrum(tmmax.make_stack([1.0, n, 1.52], [phase * WL0 / (2 * np.pi * n)]), wl).R[0]
    assert float(three[1]) == pytest.approx(float(one[1]), abs=1e-9)
    np.testing.assert_allclose(three, one, atol=1e-2)
    assert not bool(design.herpin_triplet(3.0, phase, WL0, outer=NL, inner=NH).converged)


# ---- rugates ---------------------------------------------------------------------------------------------------------


def rugate(n_amp, n_periods, per_period=16, window="none", n_avg=1.8, **kw):
    ramps = 2 * WL0 * ("n_incident" in kw) + 2 * WL0 * ("n_substrate" in kw)
    length = n_periods * WL0 / 2 + ramps
    f = lambda x: design.rugate_profile(x, n_avg=n_avg, n_amp=n_amp, wavelength0=WL0, n_periods=n_periods, window=window, **kw)
    return design.discretize_profile(f, length, int(per_period * length / (WL0 / 2)))


def test_profile_functions(precision):
    t = jnp.linspace(0, 1, 101)
    assert (jnp.diff(design.quintic_step(t)) >= 0).all() and float(design.quintic_step(0.5)) == 0.5
    np.testing.assert_allclose(design.quintic_step(t) + design.quintic_step(1 - t), 1, atol=precision.tol(1e-6, 1e-14))
    for kind in ("hann", "quintic"):
        w = design.apodization(kind, t, 1.0)
        assert [float(w[0]), float(w[-1])] == pytest.approx([0, 0], abs=1e-12) and float(w.max()) == pytest.approx(1)
        np.testing.assert_allclose(w, w[::-1], atol=precision.tol(1e-6, 1e-13))
    with pytest.raises(ValueError, match="apodization"):
        design.apodization("box", t, 1.0)
    n, d = rugate(0.1, 20, window="quintic", n_incident=1.0, n_substrate=1.52)
    assert float((n * d).sum()) == pytest.approx(20 * WL0 / 2 + 4 * WL0, rel=1e-6)
    assert float(n[0]) == pytest.approx(1.0, abs=1e-3) and float(n[-1]) == pytest.approx(1.52, abs=1e-3) and float(n.max()) < 1.9 + 1e-6


def test_peak_width_and_convergence(x64):
    n, d = rugate(0.02 * 1.8, 60)
    R = float(tmmax.spectrum(profiles.graded_stack(n, d, incident=1.8, exit=1.8), [WL0]).R[0, 0])
    assert R == pytest.approx(np.tanh(np.pi * 60 * 0.02 / 2) ** 2, rel=0.02)
    widths, amps = [], np.array([0.05, 0.1, 0.15, 0.2])
    for a in amps:
        n, d = rugate(a, 120)
        s = profiles.graded_stack(n, d, incident=1.8, exit=1.8)
        f = lambda wl: float(tmmax.spectrum(s, [wl]).R[0, 0]) - 0.9
        half = WL0 * a / 1.8 / 2
        widths.append(brentq(f, WL0, WL0 + 1.25 * half) - brentq(f, WL0 - 1.25 * half, WL0))
    assert np.polyfit(amps, widths, 1)[0] == pytest.approx(WL0 / 1.8, rel=0.1)

    def off_peak(k):
        n, d = rugate(0.2, 20, k)
        return float(tmmax.spectrum(profiles.graded_stack(n, d, incident=1.8, exit=1.8), [WL0 * 1.05]).R[0, 0])

    k = np.array([8, 16, 32])
    error = np.abs([off_peak(int(i)) - off_peak(256) for i in k])
    assert -2.4 < np.polyfit(np.log(k), np.log(error), 1)[0] < -1.6


def test_apodised_and_matched_rugate_is_clean(x64):
    wl = np.concatenate([np.linspace(430e-9, 500e-9, 60), np.linspace(610e-9, 760e-9, 60)])
    plain = tmmax.spectrum(profiles.graded_stack(*rugate(0.12, 40), exit=1.52), wl).R.max()
    clean = tmmax.spectrum(profiles.graded_stack(*rugate(0.12, 40, window="quintic", n_incident=1.0, n_substrate=1.52), exit=1.52), wl).R.max()
    assert float(clean) < float(plain) / 5


def test_gradient_and_composition(x64):
    def R(p):
        f = lambda x: design.rugate_profile(x, n_avg=1.8, n_amp=p[0], wavelength0=WL0, n_periods=20, phase=p[1])
        n, d = design.discretize_profile(f, 10 * WL0, 200)
        return tmmax.spectrum(profiles.graded_stack(n, d, exit=1.52), [WL0]).R[0, 0]

    p, h = jnp.array([0.1, 0.3]), 1e-6
    g = jax.grad(R)(p)
    for i in range(2):
        assert float(g[i]) == pytest.approx(float(R(p.at[i].add(h)) - R(p.at[i].add(-h))) / (2 * h), rel=1e-6)
    mix = lambda f: mixture([1.46, 2.35], [1 - f, f])
    f = design.index_to_fraction(jnp.array([1.6, 1.9, 2.2]), mix, WL0, n_grid=2000)
    back = [float(nk(mix(x), jnp.asarray(WL0)).real) for x in f]
    np.testing.assert_allclose(back, [1.6, 1.9, 2.2], atol=1e-6)


def test_fourier_synthesis(x64):
    sigma = np.linspace(1 / 1.2e-6, 1 / 0.45e-6, 241)
    # weak limit: the transform of a weak rugate finds the rugate again
    n, d = rugate(0.03, 30, n_avg=1.52)  # reflects 53 %, so the first-order relation alone would not do
    wanted = tmmax.spectrum(profiles.graded_stack(n, d, incident=1.52, exit=1.52), 1 / sigma[::-1]).T[0][::-1]
    out = design.fourier_synthesis(
        wanted, sigma, length=1.5 * 30 * WL0, n_incident=1.52, n_substrate=1.52, n_start=1.52, bounds=(1.4, 1.65), n_iter=30
    )
    assert float(out.history[-1]) < 0.05 * float(out.history[0])
    assert out.n.shape == out.thickness.shape and float((2 * out.n * out.thickness).sum()) == pytest.approx(1.5 * 30 * WL0)
    notch = np.where(np.abs(1 / sigma - WL0) < 12e-9, 0.2, 1.0)
    out = design.fourier_synthesis(
        notch, sigma, length=60e-6, n_substrate=1.52, n_iter=20, weights=np.where(np.abs(1 / sigma - WL0) < 40e-9, 1.0, 0.2)
    )
    T = tmmax.spectrum(profiles.graded_stack(out.n, out.thickness, exit=1.52), [WL0]).T[0, 0]
    assert float(T) < 0.45
    with pytest.raises(ValueError, match="ascend"):
        design.fourier_synthesis(notch[::-1], sigma[::-1], length=1e-5)
    with pytest.raises(ValueError, match="q_function"):
        design.fourier_synthesis(notch, sigma, length=1e-5, q_function="Q9")
