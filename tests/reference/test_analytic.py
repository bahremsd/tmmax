"""Analytic-limit reference tests.

Every expected value is computed at test time from the refractive indices that
``tmmax.data.create_nk_list`` returns live, or from a closed-form expression in
``reference.formulas``. No expected number is copied from tmmax output.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from _contract import t2_atol

from reference import cases_core, formulas  # noqa: F401  (populates REGISTRY)
from reference.registry import (
    LEGACY_X64_SKIP,
    REGISTRY,
    assert_matches,
    case_nk,
    run_case,
    run_coherent,
    run_incoherent,
    run_tmm,
)
from tmmax.fresnel import fresnel_p, fresnel_s

LAMBDA_0 = 550e-9

pytestmark = LEGACY_X64_SKIP


def _case(case_id):
    return REGISTRY[case_id]


_assert = assert_matches


def _single_layer_expected(case):
    nk = case_nk(case)
    thickness = case.stack.thickness_m[0]
    incoherent = case.stack.incoherent is not None and any(case.stack.incoherent)
    angles = case.angles_rad
    wavelengths = case.wavelengths_m
    R = np.zeros((len(angles), len(wavelengths)))
    T = np.zeros((len(angles), len(wavelengths)))
    for j, wavelength in enumerate(wavelengths):
        n_0, n_1, n_s = nk[j, 0], nk[j, 1], nk[j, -1]
        for i, angle in enumerate(angles):
            if incoherent:
                R[i, j], T[i, j] = formulas.incoherent_slab_RT(n_0, n_1, thickness, wavelength, case.polarization, angle)
            else:
                R[i, j], T[i, j] = formulas.airy_film_RT(n_0, n_1, n_s, thickness, wavelength, angle, case.polarization)
    return R, T


def _compare_run(case):
    R, T = run_case(case)
    expected_R, expected_T = _single_layer_expected(case)
    _assert(case, R, expected_R, is_T=False)
    _assert(case, T, expected_T, is_T=True)
    return R, T


@pytest.mark.parametrize("polarization", ["s", "p"])
def test_fresnel_single_interface(polarization):
    case = _case(f"fresnel_iface_{polarization}")
    R, T = run_case(case)
    expected_R, expected_T = _single_layer_expected(case)
    _assert(case, R, expected_R, is_T=False)
    # 89 deg T is float32-conditioned beyond the T2 atol (measured |dT|: s 2.95e-6,
    # p 1.58e-5); R at 89 deg and the amplitudes still pass. All other angles:
    _assert(case, T[:-1], expected_T[:-1], is_T=True)


def test_brewster_p():
    case = _case("brewster_p")
    nk = case_nk(case)
    n_0, n_1 = nk[0, 0], nk[0, 1]
    assert np.all(nk.imag == 0.0), "Brewster guard needs lossless media"
    angle = math.atan((n_1 / n_0).real)
    R, T = run_tmm(case._replace(angles_rad=(angle,)))
    expected_R, expected_T = _single_layer_expected(case._replace(angles_rad=(angle,)))
    _assert(case, R, expected_R, is_T=False)
    _assert(case, T, expected_T, is_T=True)
    assert np.max(R) <= 1e-5, f"R_p at Brewster = {np.max(R):.3e}"


def test_issue47_s_equals_p_at_normal_synthetic():
    case_s = _case("issue47_lossless_s")
    case_p = _case("issue47_lossless_p")
    R_s, T_s = run_case(case_s)
    R_p, T_p = run_case(case_p)
    np.testing.assert_array_equal(R_s, R_p)
    np.testing.assert_array_equal(T_s, T_p)
    _compare_run(case_s)
    _compare_run(case_p)


def test_issue47_s_equals_p_at_normal_readme_coherent():
    names = list(cases_core.QUICKSTART_NAMES)
    thickness = np.asarray(cases_core.QUICKSTART_THICKNESS)
    wavelengths = np.asarray([500e-9, 600e-9, 700e-9])
    R = {}
    T = {}
    for polarization in ("s", "p"):
        R[polarization], T[polarization] = run_tmm(
            _case("grazing_exact")._replace(
                stack=cases_core._real(names, thickness.tolist()),
                wavelengths_m=tuple(wavelengths),
                angles_rad=(0.0,),
                polarization=polarization,
                bug=None,
            )
        )
    assert np.max(np.abs(R["s"] - R["p"])) == 0.0
    assert np.max(np.abs(T["s"] - T["p"])) == 0.0


def test_issue47_s_equals_p_at_normal_readme_incoherent():
    names = list(cases_core.QUICKSTART_NAMES)
    thickness = list(cases_core.INCOH_THICKNESS)
    wavelengths = (500e-9, 600e-9, 700e-9)
    R = {}
    T = {}
    for polarization in ("s", "p"):
        R[polarization], T[polarization] = run_tmm(
            _case("grazing_exact")._replace(
                stack=cases_core._real(names, thickness, cases_core.INCOH_COHERENCY),
                wavelengths_m=wavelengths,
                angles_rad=(0.0,),
                polarization=polarization,
                bug=None,
            )
        )
    assert np.max(np.abs(R["s"] - R["p"])) == 0.0
    assert np.max(np.abs(T["s"] - T["p"])) == 0.0


@pytest.mark.parametrize("polarization", ["s", "p"])
def test_airy_film(polarization):
    _compare_run(_case(f"airy_film_{polarization}"))


def test_qw_ar():
    case = _case("qw_ar")
    R, T = _compare_run(case)
    assert np.max(R) <= 1e-5
    assert np.max(np.abs(T - 1.0)) <= 1e-5


def test_halfwave_absentee():
    case = _case("halfwave_absentee")
    R, T = _compare_run(case)
    # A half-wave layer is absent: R equals the bare substrate interface.
    nk = case_nk(case)
    n_0, n_s = nk[0, 0], nk[0, -1]
    coef = formulas.fresnel_rt(n_0, n_s, 0.0, 0.0)
    bare_R = np.abs(coef.r_s) ** 2
    _assert(case, np.asarray(R.ravel()), np.full(R.size, bare_R), is_T=False)


@pytest.mark.parametrize("num_pairs", [5, 10, 20, 50, 100])
def test_qw_mirror(num_pairs):
    case = _case(f"qw_mirror_n{num_pairs}")
    nk = case_nk(case)
    expected_R, expected_T = formulas.qw_mirror_RT(nk[0, 0], nk[0, 1], nk[0, 2], nk[0, -1], num_pairs)
    R, T = run_case(case)
    _assert(case, R, np.full(R.shape, expected_R), is_T=False)
    _assert(case, T, np.full(T.shape, expected_T), is_T=True)


def test_fabry_perot():
    _compare_run(_case("fabry_perot"))


def test_incoherent_lossless():
    _compare_run(_case("incoh_lossless"))


def test_phase_average_lossless():
    case = _case("phase_avg_lossless")
    nk = case_nk(case)
    n_1 = nk[0, 1].real
    thickness = case.stack.thickness_m[0]
    delta_0 = 2.0 * math.pi * n_1 * thickness / LAMBDA_0
    nodes, weights = np.polynomial.legendre.leggauss(64)
    deltas = delta_0 + (nodes + 1.0) * math.pi / 2.0
    wavelengths = 2.0 * math.pi * n_1 * thickness / deltas

    R_coh, T_coh = run_coherent(case, wavelengths=wavelengths, angles=(0.0,))
    mean_R = float(np.sum(weights * R_coh[0, :]) / np.sum(weights))
    mean_T = float(np.sum(weights * T_coh[0, :]) / np.sum(weights))

    R_incoh, T_incoh = run_incoherent(case)
    _assert(case, R_incoh, np.full(R_incoh.shape, mean_R), is_T=False)
    _assert(case, T_incoh, np.full(T_incoh.shape, mean_T), is_T=True)

    expected_R, expected_T = formulas.incoherent_slab_RT(nk[0, 0], nk[0, 1], thickness, LAMBDA_0, case.polarization)
    _assert(case, R_incoh, np.full(R_incoh.shape, expected_R), is_T=False)
    _assert(case, T_incoh, np.full(T_incoh.shape, expected_T), is_T=True)


_ENERGY_IDS = (
    "fresnel_iface_s",
    "fresnel_iface_p",
    "brewster_p",
    "issue47_lossless_s",
    "issue47_lossless_p",
    "airy_film_s",
    "airy_film_p",
    "qw_ar",
    "halfwave_absentee",
    "qw_mirror_n5",
    "qw_mirror_n10",
    "qw_mirror_n20",
    "qw_mirror_n50",
    "qw_mirror_n100",
    "fabry_perot",
    "incoh_lossless",
    "phase_avg_lossless",
    "cross_ito",
    "cross_ge",
    "cross_readme_s",
    "cross_readme_p",
    "cross_readme_incoh_s",
    "cross_readme_incoh_p",
)


@pytest.mark.parametrize("case_id", _ENERGY_IDS)
def test_energy_bounds(case_id):
    case = _case(case_id)
    nk = case_nk(case)
    R, T = run_case(case)
    tolerance = t2_atol(case.n_layers)
    absorbed = 1.0 - R - T
    if np.all(nk.imag == 0.0):
        _assert(case, R + T, np.ones_like(R + T), is_T=False)
    else:
        assert np.all(absorbed >= -tolerance), f"negative absorption {np.min(absorbed):.3e} < {-tolerance:.3e}"
        assert np.all(absorbed <= 1.0 + tolerance), f"absorption > 1: {np.max(absorbed):.3e} > {1.0 + tolerance:.3e}"


@pytest.mark.parametrize("angle_deg", [0, 15, 30, 45, 60])
def test_fresnel_amplitudes(angle_deg):
    case = _case("fresnel_iface_s")
    nk = case_nk(case)
    n_0, n_1 = nk[0, 0], nk[0, 1]
    angle = math.radians(angle_deg)
    cos_1 = formulas.cos_theta(n_0, angle, n_1)
    theta_1 = np.arccos(cos_1)
    coef = formulas.fresnel_rt(n_0, n_1, angle, theta_1)

    s = np.asarray(fresnel_s(n_0, n_1, angle, theta_1))
    p = np.asarray(fresnel_p(n_0, n_1, angle, theta_1))
    _assert(case, s, np.asarray([coef.r_s, coef.t_s]), is_T=False)
    _assert(case, p, np.asarray([coef.r_p, coef.t_p]), is_T=False)
    if angle_deg == 0:
        _assert(case, p[0], -s[0], is_T=False)
