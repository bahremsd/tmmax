"""FIX-03: incoherent pass-factor tests (Byrnes layouts, Beer-Lambert, opacity, index, grad).

Every expected value comes from a frozen Byrnes ``tmm`` 0.2.0 ``inc_tmm`` reference
(``tests/reference/data``), a closed form in ``reference.formulas``, or a central
finite difference of the same function. Nothing is copied from tmmax output.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _contract import x64_enabled

import tmmax.tmm as tmm_module
from reference import cases_core, formulas  # noqa: F401  (populates REGISTRY)
from reference.registry import (
    REGISTRY,
    assert_matches,
    assert_same_nk,
    case_data,
    case_nk,
    load_reference,
    run_case,
)
from tmmax.tmm import find_coh_and_incoh_indices, tmm_incoh_single_wl_angle_point

FLOAT32_TOL = 3.3e-7
X64_TOL = 1e-12
PHASE_AVG_FLOAT32 = 2.5e-7
PHASE_AVG_X64 = 1e-7

_LAYOUT_IDS = tuple(sorted(case_id for case_id in REGISTRY if case_id.startswith("incoh_layout")))
_OPAQUE_IDS = ("opaque_wafer_s", "opaque_wafer_p", "opaque_double_s")


def _tolerance():
    return X64_TOL if x64_enabled() else FLOAT32_TOL


def _kernel(case):
    """Return ``(T_of_thickness, thickness)`` for the direct incoherent kernel."""
    data, distribution = case_data(case)
    coherency = jnp.asarray([1 if flag else 0 for flag in case.stack.incoherent])
    groups_f, incoherent_f, index_f = find_coh_and_incoh_indices(coherency)
    groups_b, _, index_b = find_coh_and_incoh_indices(jnp.flip(coherency))
    polarization = jnp.asarray([case.polarization == "p"])
    thickness = jnp.asarray(case.stack.thickness_m)
    wavelength = jnp.asarray(case.wavelengths_m[0])
    angle = jnp.asarray(case.angles_rad[0])

    def transmittance(layer_thickness):
        _, T = tmm_incoh_single_wl_angle_point(
            data,
            distribution,
            layer_thickness,
            groups_f,
            incoherent_f,
            index_f,
            groups_b,
            index_b,
            wavelength,
            angle,
            polarization,
        )
        return jnp.sum(T)

    return transmittance, thickness


@pytest.mark.parametrize("case_id", _LAYOUT_IDS)
def test_byrnes_layouts(case_id):
    case = REGISTRY[case_id]
    stored, provenance = load_reference(case_id)
    assert provenance["code"] == "tmm 0.2.0"
    assert provenance["dtype"] == "float64"
    assert_same_nk(case, stored["nk"])

    R, T = run_case(case)
    assert np.all(np.isfinite(R)) and np.all(np.isfinite(T))
    tolerance = _tolerance()
    np.testing.assert_allclose(R, stored["R"].astype(R.dtype), rtol=0.0, atol=tolerance)
    np.testing.assert_allclose(T, stored["T"].astype(T.dtype), rtol=0.0, atol=tolerance)
    assert_matches(case, R, stored["R"], is_T=False)
    assert_matches(case, T, stored["T"], is_T=True)


def test_beer_lambert():
    case = REGISTRY["incoh_beer_lambert"]
    nk = case_nk(case)
    thickness = case.stack.thickness_m[0]
    R, T = run_case(case)
    tolerance = _tolerance()
    for j, wavelength in enumerate(case.wavelengths_m):
        for i, angle in enumerate(case.angles_rad):
            expected_R, expected_T = formulas.incoherent_slab_RT(nk[j, 0], nk[j, 1], thickness, wavelength, case.polarization, angle)
            np.testing.assert_allclose(R[i, j], expected_R, rtol=0.0, atol=tolerance)
            np.testing.assert_allclose(T[i, j], expected_T, rtol=0.0, atol=tolerance)


def test_phase_average_absorbing():
    case = REGISTRY["incoh_phase_avg_abs"]
    nk = case_nk(case)
    thickness = case.stack.thickness_m[0]
    _, T = run_case(case)
    tolerance = PHASE_AVG_X64 if x64_enabled() else PHASE_AVG_FLOAT32
    for j, wavelength in enumerate(case.wavelengths_m):
        for i, angle in enumerate(case.angles_rad):
            pass_factor = formulas.incoherent_slab_RT(nk[j, 0], nk[j, 1], thickness, wavelength, case.polarization, angle)[1]
            assert 0.1 <= pass_factor <= 0.9, f"P = {pass_factor:.3e} is not absorbing"
            expected_T = formulas.phase_averaged_T(
                nk[j, 0],
                nk[j, 1],
                nk[j, -1],
                thickness,
                wavelength,
                case.polarization,
                angle,
            )
            np.testing.assert_allclose(T[i, j], expected_T, rtol=0.0, atol=tolerance)


@pytest.mark.parametrize("case_id", _OPAQUE_IDS)
def test_opaque_is_finite_and_black(case_id):
    case = REGISTRY[case_id]
    R, T = run_case(case)
    assert np.all(np.isfinite(R)), f"{case_id}: R is not finite"
    assert np.all(np.isfinite(T)), f"{case_id}: T is not finite"
    assert not np.any(np.isnan(T)), f"{case_id}: T is NaN"
    assert np.all(T <= 1e-30), f"{case_id}: T = {np.max(T):.3e} > 1e-30"

    if case_id.startswith("opaque_wafer"):
        nk = case_nk(case)
        tolerance = _tolerance()
        for j, _ in enumerate(case.wavelengths_m):
            for i, angle in enumerate(case.angles_rad):
                cos_1 = formulas.cos_theta(nk[j, 0], angle, nk[j, 1])
                theta_1 = np.arccos(cos_1)
                coef = formulas.fresnel_rt(nk[j, 0], nk[j, 1], angle, theta_1)
                r = coef.r_s if case.polarization == "s" else coef.r_p
                expected_R = np.abs(r) ** 2
                np.testing.assert_allclose(R[i, j], expected_R, rtol=0.0, atol=tolerance)


@pytest.mark.parametrize("case_id", _LAYOUT_IDS)
def test_pass_factor_indices_in_range(case_id, monkeypatch):
    """Spy on the real call site: every index handed to compute_inc_layer_pass is in [0, N)."""
    case = REGISTRY[case_id]
    data, distribution = case_data(case)
    coherency = jnp.asarray([1 if flag else 0 for flag in case.stack.incoherent])
    groups_f, incoherent_f, index_f = find_coh_and_incoh_indices(coherency)
    groups_b, _, index_b = find_coh_and_incoh_indices(jnp.flip(coherency))
    thickness = jnp.asarray(case.stack.thickness_m)
    wavelength = jnp.asarray(case.wavelengths_m[0])
    angle = jnp.asarray(case.angles_rad[0])
    polarization = jnp.asarray([case.polarization == "p"])
    n_layers = len(case.stack.thickness_m)

    real = tmm_module.compute_inc_layer_pass
    seen = []

    def spy(incoherent_layer_indices, layer_phases):
        seen.append(np.asarray(incoherent_layer_indices))
        return real(incoherent_layer_indices, layer_phases)

    monkeypatch.setattr(tmm_module, "compute_inc_layer_pass", spy)
    with jax.disable_jit():
        tmm_incoh_single_wl_angle_point(
            data,
            distribution,
            thickness,
            groups_f,
            incoherent_f,
            index_f,
            groups_b,
            index_b,
            wavelength,
            angle,
            polarization,
        )

    assert seen, "compute_inc_layer_pass was never called"
    for indices in seen:
        assert np.all(indices >= 0), f"{case_id}: negative index {indices}"
        assert np.all(indices < n_layers), f"{case_id}: index {indices} is outside [0, {n_layers})"


def test_gradient_matches_finite_difference():
    case = REGISTRY["incoh_layout1_s"]
    transmittance, thickness = _kernel(case)
    analytic = np.asarray(jax.grad(transmittance)(thickness), dtype=np.float64)
    assert np.all(np.isfinite(analytic))

    numeric = np.zeros_like(analytic)
    base = np.asarray(thickness, dtype=np.float64)
    for index in range(base.size):
        delta = 1e-3 * base[index]
        forward = thickness.at[index].add(delta)
        backward = thickness.at[index].add(-delta)
        numeric[index] = (float(transmittance(forward)) - float(transmittance(backward))) / (2.0 * delta)
    scale = np.maximum(np.abs(analytic), np.abs(numeric))
    relative = np.abs(analytic - numeric) / scale
    tolerance = 1e-6 if x64_enabled() else 1e-2
    assert np.all(relative <= tolerance), f"gradient FD check failed: {relative} > {tolerance}"


@pytest.mark.parametrize("case_id", ("opaque_wafer_s", "opaque_double_s"))
def test_opaque_gradient_is_zero_not_nan(case_id):
    case = REGISTRY[case_id]
    transmittance, thickness = _kernel(case)
    gradient = np.asarray(jax.grad(transmittance)(thickness))
    assert np.all(np.isfinite(gradient)), f"{case_id}: gradient is not finite"
    assert np.all(gradient == 0.0), f"{case_id}: gradient = {gradient}"
