"""Self-check of ``formulas.py`` against the independent Byrnes ``tmm`` package.

Every expected number here comes from live ``tmm`` 0.2.0 in float64
(``coh_tmm`` / ``inc_tmm`` / ``interface_r`` / ``interface_t``). The comparison is
float64 and must agree to ``1e-12``; if a formula and Byrnes disagree, the
formula is wrong.
"""

from __future__ import annotations

import numpy as np
import pytest

tmm = pytest.importorskip("tmm")

from reference import formulas

TOL = 1e-12
INF = np.inf


def _byrnes_coh(pol, n_list, d_list, theta_0, wavelength):
    return tmm.coh_tmm(pol, list(n_list), list(d_list), theta_0, wavelength)


def _byrnes_inc(pol, n_list, d_list, c_list, theta_0, wavelength):
    return tmm.inc_tmm(pol, list(n_list), list(d_list), list(c_list), theta_0, wavelength)


def _angles(n_from, theta_from, n_to):
    return np.arccos(formulas.cos_theta(n_from, theta_from, n_to))


def test_cos_theta_matches_snell():
    n_list = np.array([1.0 + 0j, 1.5 + 0j, 2.4 + 0.01j])
    theta_0 = 0.4
    byrnes = tmm.list_snell(n_list, theta_0)
    for index in range(1, len(n_list)):
        got = _angles(n_list[0], theta_0, n_list[index])
        assert np.allclose(got, byrnes[index], rtol=0.0, atol=TOL)


def test_cos_theta_total_internal_reflection_branch():
    n_from = 1.5 + 0j
    n_to = 1.0 + 0j
    angle = np.arcsin(1.0 / 1.5) + 0.1
    cos = formulas.cos_theta(n_from, angle, n_to)
    normal = n_to * cos
    assert normal.imag >= 0.0
    byrnes = tmm.list_snell(np.array([n_from, n_to]), angle)[1]
    assert np.allclose(np.arccos(cos), byrnes, rtol=0.0, atol=TOL)


@pytest.mark.parametrize("pol", ["s", "p"])
@pytest.mark.parametrize("angle", [0.0, 0.3, 1.0])
def test_fresnel_rt_matches_byrnes(pol, angle):
    n_i, n_f = 1.0 + 0j, 1.5 + 0.02j
    theta_f = _angles(n_i, angle, n_f)
    coef = formulas.fresnel_rt(n_i, n_f, angle, theta_f)
    if pol == "s":
        r, t = coef.r_s, coef.t_s
    else:
        r, t = coef.r_p, coef.t_p
    assert np.allclose(r, tmm.interface_r(pol, n_i, n_f, angle, theta_f), rtol=0.0, atol=TOL)
    assert np.allclose(t, tmm.interface_t(pol, n_i, n_f, angle, theta_f), rtol=0.0, atol=TOL)


@pytest.mark.parametrize("pol", ["s", "p"])
def test_fresnel_rt_total_internal_reflection(pol):
    n_i, n_f = 1.5 + 0j, 1.0 + 0j
    angle = np.arcsin(1.0 / 1.5) + 0.2
    theta_f = _angles(n_i, angle, n_f)
    coef = formulas.fresnel_rt(n_i, n_f, angle, theta_f)
    if pol == "s":
        r, t = coef.r_s, coef.t_s
    else:
        r, t = coef.r_p, coef.t_p
    assert np.allclose(np.abs(r), 1.0, rtol=0.0, atol=TOL)
    assert np.allclose(r, tmm.interface_r(pol, n_i, n_f, angle, theta_f), rtol=0.0, atol=TOL)
    assert np.allclose(t, tmm.interface_t(pol, n_i, n_f, angle, theta_f), rtol=0.0, atol=TOL)


@pytest.mark.parametrize("pol", ["s", "p"])
@pytest.mark.parametrize("angle", [0.0, 0.5, 1.0])
def test_airy_film_matches_byrnes(pol, angle):
    n_0, n_1, n_s = 1.0, 1.7 + 0.02j, 1.5
    d, wavelength = 100e-9, 550e-9
    R, T = formulas.airy_film_RT(n_0, n_1, n_s, d, wavelength, angle, pol)
    reference = _byrnes_coh(pol, [n_0, n_1, n_s], [INF, d, INF], angle, wavelength)
    assert np.allclose(R, reference["R"], rtol=0.0, atol=TOL)
    assert np.allclose(T, reference["T"], rtol=0.0, atol=TOL)


@pytest.mark.parametrize("num_pairs", [5, 10, 20])
def test_qw_mirror_matches_byrnes(num_pairs):
    n_0, n_H, n_L, n_s = 1.0, 2.3, 1.45, 1.52
    wavelength = 550e-9
    d_H, d_L = wavelength / (4 * n_H), wavelength / (4 * n_L)
    n_list, d_list = [n_0], [INF]
    for _ in range(num_pairs):
        n_list += [n_H, n_L]
        d_list += [d_H, d_L]
    n_list += [n_H, n_s]
    d_list += [d_H, INF]
    R, T = formulas.qw_mirror_RT(n_0, n_H, n_L, n_s, num_pairs)
    reference = _byrnes_coh("s", n_list, d_list, 0.0, wavelength)
    assert np.allclose(R, reference["R"], rtol=0.0, atol=TOL)
    assert np.allclose(T, reference["T"], rtol=0.0, atol=TOL)


@pytest.mark.parametrize("wavelength", [500e-9, 525e-9, 550e-9, 575e-9, 600e-9])
def test_fabry_perot_matches_byrnes(wavelength):
    n_0, n_1, d = 1.0, 1.5, 1e-6
    T = formulas.fabry_perot_T(n_0, n_1, d, wavelength)
    reference = _byrnes_coh("s", [n_0, n_1, n_0], [INF, d, INF], 0.0, wavelength)
    assert np.allclose(T, reference["T"], rtol=0.0, atol=TOL)


@pytest.mark.parametrize("pol", ["s", "p"])
@pytest.mark.parametrize("n_1", [1.5 + 0j, 1.5 + 0.001j])
def test_incoherent_slab_matches_byrnes(pol, n_1):
    n_0, d, wavelength = 1.0, 1e-5, 550e-9
    R, T = formulas.incoherent_slab_RT(n_0, n_1, d, wavelength, pol)
    reference = _byrnes_inc(pol, [n_0, n_1, n_0], [INF, d, INF], ["i", "i", "i"], 0.0, wavelength)
    assert np.allclose(R, reference["R"], rtol=0.0, atol=TOL)
    assert np.allclose(T, reference["T"], rtol=0.0, atol=TOL)


def test_phase_averaged_T_matches_byrnes_incoherent():
    n_0, n_1, d, wavelength = 1.0, 1.5, 1e-6, 550e-9
    averaged = formulas.phase_averaged_T(n_0, n_1, n_0, d, wavelength, "s")
    reference = _byrnes_inc("s", [n_0, n_1, n_0], [INF, d, INF], ["i", "i", "i"], 0.0, wavelength)
    assert np.allclose(averaged, reference["T"], rtol=0.0, atol=1e-12)
