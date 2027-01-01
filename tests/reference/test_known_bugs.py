"""One strict-xfail reference test per known bug id.

Each test asserts the *correct* physics (finiteness first, then a closed form or
the frozen Byrnes reference) and is a strict xfail pinned to the exception class
seen today. The matching FIX issue flips it by setting ``fixed_in`` in
``tests/known_bugs.py``.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from _contract import x64_enabled
from known_bugs import known_bug, x64_crash_condition

from reference import cases_core, formulas  # noqa: F401  (populates REGISTRY)
from reference.registry import (
    LEGACY_X64_SKIP,
    REGISTRY,
    assert_matches,
    assert_same_nk,
    case_data,
    case_nk,
    load_reference,
    run_case,
)
from tmmax.tmm import vectorized_coh_tmm


def _finite(*arrays):
    for array in arrays:
        array = np.asarray(array)
        assert np.all(np.isfinite(array)), f"output is not finite: {array!r}"


_assert = assert_matches


@pytest.mark.parametrize("polarization", ["s", "p"])
@known_bug("tir_exit", condition=not x64_enabled())
@LEGACY_X64_SKIP
def test_known_bug_tir_exit(polarization):
    case = REGISTRY[f"tir_{polarization}"]
    R, T = run_case(case)
    _finite(R, T)
    _assert(case, R, np.ones_like(R), is_T=False)
    assert np.all(T >= 0.0), f"TIR transmittance is negative: min(T) = {T.min():.3e}"
    _assert(case, T, np.zeros_like(T), is_T=True)


@known_bug("grazing_90")
@LEGACY_X64_SKIP
def test_known_bug_grazing_90():
    exact = REGISTRY["grazing_exact"]
    R, T = run_case(exact)
    _finite(R, T)
    _assert(exact, R, np.ones_like(R), is_T=False)
    assert np.all(T >= 0.0), f"grazing transmittance is negative: min(T) = {T.min():.3e}"


@known_bug("grazing_near_precision")
@LEGACY_X64_SKIP
def test_known_bug_grazing_near_precision():
    near = REGISTRY["grazing_near"]
    stored, _ = load_reference("grazing_near")
    assert_same_nk(near, stored["nk"])
    R_near, T_near = run_case(near)
    _finite(R_near, T_near)
    _assert(near, R_near, stored["R"], is_T=False)
    _assert(near, T_near, stored["T"], is_T=True)


@known_bug("incoh_absorbing")
@LEGACY_X64_SKIP
def test_known_bug_incoh_absorbing():
    for case_id in ("incoh_absorbing", "incoh_absorbing_real"):
        case = REGISTRY[case_id]
        nk = case_nk(case)
        R, T = run_case(case)
        _finite(R, T)
        expected_R, expected_T = formulas.incoherent_slab_RT(
            nk[0, 0],
            nk[0, 1],
            case.stack.thickness_m[0],
            case.wavelengths_m[0],
            case.polarization,
        )
        _assert(case, R, np.full(R.shape, expected_R), is_T=False)
        _assert(case, T, np.full(T.shape, expected_T), is_T=True)


@known_bug("thick_absorber_nan")
@LEGACY_X64_SKIP
def test_known_bug_thick_absorber_nan():
    case = REGISTRY["opaque_ge"]
    R, T = run_case(case)
    _finite(R, T)
    nk = case_nk(case)
    coef = formulas.fresnel_rt(nk[0, 0], nk[0, 1], 0.0, 0.0)
    expected_R = np.abs(coef.r_s) ** 2
    _assert(case, R, np.full(R.shape, expected_R), is_T=False)
    _assert(case, T, np.zeros_like(T), is_T=True)


@known_bug("deep_stack_nan", condition=not x64_enabled())
@LEGACY_X64_SKIP
def test_known_bug_deep_stack_nan():
    for num_pairs in (200, 250):
        case = REGISTRY[f"qw_mirror_n{num_pairs}"]
        nk = case_nk(case)
        R, T = run_case(case)
        _finite(R, T)
        expected_R, expected_T = formulas.qw_mirror_RT(nk[0, 0], nk[0, 1], nk[0, 2], nk[0, -1], num_pairs)
        _assert(case, R, np.full(R.shape, expected_R), is_T=False)
        _assert(case, T, np.full(T.shape, expected_T), is_T=True)


@pytest.mark.skipif(not x64_enabled(), reason="the x64 crash only exists under x64")
@known_bug("x64_crash", condition=x64_crash_condition())
def test_known_bug_x64_crash():
    case = REGISTRY["cross_x64_crash"]
    stored, _ = load_reference("cross_x64_crash")
    assert_same_nk(case, stored["nk"])
    R, T = run_case(case)
    _finite(R, T)
    _assert(case, R, stored["R"], is_T=False)
    _assert(case, T, stored["T"], is_T=True)


@known_bug("scalar_pol_nan")
@LEGACY_X64_SKIP
def test_known_bug_scalar_pol_nan():
    case = REGISTRY["scalar_pol"]
    data, distribution = case_data(case)
    thickness = jnp.asarray(case.stack.thickness_m)
    wavelengths = jnp.asarray(case.wavelengths_m)
    angles = jnp.asarray(case.angles_rad)
    R_vec, T_vec = vectorized_coh_tmm(data, distribution, thickness, wavelengths, angles, jnp.array([False]))
    R_scalar, T_scalar = vectorized_coh_tmm(data, distribution, thickness, wavelengths, angles, jnp.array(False))
    _finite(R_vec, T_vec, R_scalar, T_scalar)
    np.testing.assert_array_equal(np.asarray(R_scalar), np.asarray(R_vec))
    np.testing.assert_array_equal(np.asarray(T_scalar), np.asarray(T_vec))
