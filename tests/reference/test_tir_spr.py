"""FIX-02: TIR, SPR, gain, 90-degree and T1 regression tests.

Every comparison against an independent reference goes through
``reference.registry.assert_matches`` / ``assert_same_nk``. The only values taken
from tmmax are the T1 "unchanged" ones in ``fix02_before_{f32,x64}.npz``, which
were recorded from a worktree of master (8d330fc).
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _contract import (
    X64_REF,
    assert_grad_fd,
    assert_tier,
    change_regime,
    load_case,
    load_manifest,
    x64_enabled,
)
from golden.cases import CASES
from golden.runners import run_case as run_golden_case
from known_bugs import known_bug

from reference import cases_core, formulas  # noqa: F401  (populates REGISTRY)
from reference.fix02_stacks import build_stacks, regime_mask, run_stack
from reference.registry import (
    REGISTRY,
    assert_same_nk,
    case_data,
    case_nk,
    load_reference,
    run_case,
    run_coherent,
)
from tmmax.tmm import (
    tmm_coh_single_wl_angle_point,
    tmm_coh_single_wl_angle_point_jit,
)

DATA_DIR = Path(__file__).resolve().parent / "data"
TIR_GRID_IDS = tuple(f"tir_grid_{label}_{pol}" for label in ("tio2", "multilayer", "caf2") for pol in ("s", "p"))
GAIN_MID = 1.4755
GAIN_EXIT = 1.5 - 0.01j
GAIN_THICKNESS = 100e-9
GAIN_WAVELENGTH = 550e-9


def _before_arrays():
    suffix = "x64" if x64_enabled() else "f32"
    with np.load(DATA_DIR / f"fix02_before_{suffix}.npz", allow_pickle=False) as handle:
        return {key: handle[key] for key in handle.files}


@pytest.mark.parametrize("case_id", TIR_GRID_IDS)
def test_tir_grid_matches_byrnes(case_id):
    case = REGISTRY[case_id]
    stored, _ = load_reference(case_id)
    assert_same_nk(case, stored["nk"])
    R, T = run_case(case)
    atol = X64_REF if x64_enabled() else 2e-6
    angles = np.asarray(case.angles_rad)
    steady = angles <= math.radians(85.0)
    np.testing.assert_allclose(np.asarray(R)[steady], np.asarray(stored["R"])[steady], rtol=0.0, atol=atol)
    np.testing.assert_allclose(np.asarray(T)[steady], np.asarray(stored["T"])[steady], rtol=0.0, atol=atol)


def _tir89_params():
    params = []
    for case_id in TIR_GRID_IDS:
        marks = []
        if not x64_enabled() and case_id == "tir_grid_caf2_s":
            marks.append(known_bug("grazing_near_precision"))
        params.append(pytest.param(case_id, id=case_id, marks=marks))
    return params


@pytest.mark.parametrize("case_id", _tir89_params())
def test_tir_grid_89deg(case_id):
    case = REGISTRY[case_id]
    stored, _ = load_reference(case_id)
    assert_same_nk(case, stored["nk"])
    R, T = run_case(case)
    atol = X64_REF if x64_enabled() else 2e-6
    angles = np.asarray(case.angles_rad)
    row = np.array([int(np.argmax(angles))])
    np.testing.assert_allclose(np.asarray(R)[row], np.asarray(stored["R"])[row], rtol=0.0, atol=atol)
    np.testing.assert_allclose(np.asarray(T)[row], np.asarray(stored["T"])[row], rtol=0.0, atol=atol)


@pytest.mark.parametrize("case_id", TIR_GRID_IDS)
def test_tir_grid_avoids_critical_angle(case_id):
    case = REGISTRY[case_id]
    nk = case_nk(case)
    angles = np.asarray(case.angles_rad)
    for row in nk:
        n0, n_exit = complex(row[0]), complex(row[-1])
        if n0.imag != 0.0 or abs(n0.real) <= abs(n_exit.real):
            continue
        theta_c = math.asin(n_exit.real / n0.real)
        assert not np.any(angles == theta_c), (case_id, theta_c)


@pytest.mark.parametrize("polarization", ["s", "p"])
def test_exact_tir_reflection(polarization):
    case = REGISTRY[f"tir_{polarization}"]
    R, T = run_case(case)
    np.testing.assert_allclose(R, 1.0, rtol=0.0, atol=1e-6)
    T = np.asarray(T)
    assert np.all(T == 0.0), f"TIR transmittance is not exactly zero: {T!r}"
    assert_tier(T, np.zeros_like(T), tier="T2", n_layers=case.n_layers, is_T=True)


def test_grazing_90_exact():
    grazing = float(np.float32(np.pi / 2.0))
    grid = np.linspace(0.0, grazing, 181)
    for polarization in ("s", "p"):
        case = REGISTRY[f"grazing_f32_{polarization}"]
        R, T = run_coherent(case, angles=(grazing,))
        assert np.all(np.asarray(T) == 0.0), np.asarray(T)
        R_grid, T_grid = run_coherent(case, angles=tuple(grid))
        assert np.all(np.asarray(T_grid) >= 0.0)
        assert np.all(np.asarray(R_grid) <= 1.0 + 1e-6)


def _grazing_reflectance_marks(polarization):
    # In float32 only p misses the Byrnes R (|dR| 1.17e-6 at 700 nm); s stays
    # within 1e-6. In x64 both pass unmarked.
    decorator = known_bug(
        "grazing_near_precision",
        condition=(polarization == "p" and not x64_enabled()),
    )
    return [decorator] if hasattr(decorator, "mark") else []


@pytest.mark.parametrize(
    "polarization",
    [pytest.param(pol, marks=_grazing_reflectance_marks(pol)) for pol in ("s", "p")],
)
def test_grazing_90_reflectance_matches_byrnes(polarization):
    # Byrnes is evaluated at the physically equivalent forward angle
    # pi - float64(float32(pi/2)). In float32 pi - float32(pi/2) rounds back to
    # float32(pi/2), so the incoming flip does nothing and cos(theta0) stays
    # -4.37e-8; R then rounds slightly above both 1 and the Byrnes value.
    grazing = float(np.float32(np.pi / 2.0))
    case = REGISTRY[f"grazing_f32_{polarization}"]
    stored, _ = load_reference(f"grazing_f32_{polarization}")
    assert_same_nk(case, stored["nk"])
    R, _ = run_coherent(case, angles=(grazing,))
    np.testing.assert_allclose(np.asarray(R), np.asarray(stored["R"]), rtol=0.0, atol=1e-6)


def test_gain_table_master_bitwise_and_independent():
    stacks = build_stacks()
    gain = stacks[0]
    assert gain["label"] == "gain_table"
    before = _before_arrays()
    for polarization in ("s", "p"):
        R, T = run_stack(gain, polarization)
        np.testing.assert_array_equal(R, before[f"gain_table_{polarization}_R"])
        np.testing.assert_array_equal(T, before[f"gain_table_{polarization}_T"])

    n0, n1 = 1.0, GAIN_MID + 0j
    ns, d, wl = GAIN_EXIT, GAIN_THICKNESS, GAIN_WAVELENGTH
    r01 = (n0 - n1) / (n0 + n1)
    r12 = (n1 - ns) / (n1 + ns)
    t01 = 2.0 * n0 / (n0 + n1)
    t12 = 2.0 * n1 / (n1 + ns)
    phase = np.exp(2j * 2.0 * np.pi * n1 * d / wl)
    r = (r01 + r12 * phase) / (1.0 + r01 * r12 * phase)
    t = (t01 * t12 * phase) / (1.0 + r01 * r12 * phase)
    R_airy = abs(r) ** 2
    T_airy = abs(t) ** 2 * (ns.real / n0)

    case = REGISTRY["gain_exit"]
    R_gain, T_gain = run_case(case)
    R_normal = float(np.asarray(R_gain).ravel()[0])
    T_normal = float(np.asarray(T_gain).ravel()[0])
    assert abs(R_normal - R_airy) < 1e-6
    assert abs(T_normal - T_airy) < 1e-6
    np.testing.assert_allclose(R_normal, 0.0337, rtol=0.0, atol=1e-4)
    np.testing.assert_allclose(T_normal, 0.966, rtol=0.0, atol=1e-3)

    # Passive-only branch (the gate must matter): it gives the wrong, huge R.
    R_passive, _ = formulas.airy_film_RT(n0, n1, ns, d, wl, 0.0, "s")
    assert abs(R_normal - float(R_passive)) > 1.0


def test_random_stacks_t1_regression():
    before = _before_arrays()
    for stack in build_stacks():
        label = stack["label"]
        mask = regime_mask(stack)
        outside = ~mask
        for polarization in ("s", "p"):
            R, T = run_stack(stack, polarization)
            R_before = before[f"{label}_{polarization}_R"]
            T_before = before[f"{label}_{polarization}_T"]
            if label == "gain_table" or stack["exit_kind"] == "gain":
                np.testing.assert_array_equal(R, R_before)
                np.testing.assert_array_equal(T, T_before)
                continue
            np.testing.assert_array_equal(R[outside], R_before[outside])
            np.testing.assert_array_equal(T[outside], T_before[outside])


def test_both_t_kernels_identical_and_gradients():
    case = REGISTRY["tir_s"]
    data, distribution = case_data(case)
    thickness = jnp.asarray(case.stack.thickness_m)
    wavelength = jnp.asarray(case.wavelengths_m[0])
    polarization = jnp.array([False])

    for angle in (math.radians(60), float(np.float32(np.pi / 2.0))):
        angle = jnp.asarray(angle)
        R_plain, T_plain = tmm_coh_single_wl_angle_point(data, distribution, thickness, wavelength, angle, polarization)
        R_jit, T_jit = tmm_coh_single_wl_angle_point_jit(data, distribution, thickness, wavelength, angle, polarization)
        np.testing.assert_array_equal(np.asarray(R_plain), np.asarray(R_jit))
        np.testing.assert_array_equal(np.asarray(T_plain), np.asarray(T_jit))

        # Thickness gradient must be finite at TIR and at float32(pi/2).
        grad_thickness = jax.grad(lambda d: jnp.sum(tmm_coh_single_wl_angle_point(data, distribution, d, wavelength, angle, polarization)[0]))(
            thickness
        )
        assert np.all(np.isfinite(np.asarray(grad_thickness)))

        # Angle gradient: finite at the TIR angle. At float32(pi/2) it is
        # intentionally not asserted; the measured value is recorded in
        # docs/source/known_issues.rst (the arcsin(sin) derivative is -inf).
        if math.cos(float(angle)) > 0.0:
            grad_angle = jax.grad(lambda a: jnp.sum(tmm_coh_single_wl_angle_point(data, distribution, thickness, wavelength, a, polarization)[0]))(
                angle
            )
            assert np.isfinite(float(grad_angle))


def test_spr_angle_gradient_below_critical():
    # SPR stack where R varies and the exit wave is still propagating, so the
    # legacy angle gradient is differentiable. Above theta_c (~61.5 deg) the
    # complex arcsin VJP gives a wrong sign (a JAX limitation documented in
    # docs/source/known_issues.rst); that point is only checked for finiteness.
    case = REGISTRY["spr_au_water"]
    data, distribution = case_data(case)
    thickness = jnp.asarray(case.stack.thickness_m)
    wavelength = jnp.asarray(case.wavelengths_m[0])
    polarization = jnp.array([True])

    def film_R(a):
        return jnp.sum(tmm_coh_single_wl_angle_point(data, distribution, thickness, wavelength, jnp.reshape(a, ()), polarization)[0])

    assert_grad_fd(film_R, jnp.asarray([math.radians(60)]))


_angle_grad_branch_cut = known_bug("angle_grad_branch_cut")


@_angle_grad_branch_cut
def test_spr_angle_gradient_above_critical():
    # 75 deg is above theta_c (~61.5 deg). For the lossless water exit the JAX
    # complex arcsin VJP has the wrong sign on its branch cut, so autodiff
    # disagrees with the central finite difference (see known_issues.rst).
    case = REGISTRY["spr_au_water"]
    data, distribution = case_data(case)
    thickness = jnp.asarray(case.stack.thickness_m)
    wavelength = jnp.asarray(case.wavelengths_m[0])
    polarization = jnp.array([True])

    def film_R(a):
        return jnp.sum(tmm_coh_single_wl_angle_point(data, distribution, thickness, wavelength, jnp.reshape(a, ()), polarization)[0])

    assert_grad_fd(film_R, jnp.asarray([math.radians(75)]))


def test_incoherent_tir_matches_byrnes():
    case = REGISTRY["incoh_tir"]
    stored, _ = load_reference("incoh_tir")
    assert_same_nk(case, stored["nk"])
    R, T = run_case(case)
    R = np.asarray(R)
    T = np.asarray(T)
    expected_R = np.asarray(stored["R"], dtype=R.dtype)
    expected_T = np.asarray(stored["T"], dtype=T.dtype)
    nk = case_nk(case)
    angles = np.asarray(case.angles_rad, dtype=np.float32)
    exact_zero = np.zeros(expected_T.shape, dtype=bool)
    for j in range(nk.shape[0]):
        exact_zero[:, j] = change_regime(nk[j, 0], nk[j, -1], angles)
    assert_tier(R, expected_R, tier="T2", n_layers=case.n_layers, is_T=False)
    assert_tier(
        T,
        expected_T,
        tier="T2",
        n_layers=case.n_layers,
        is_T=True,
        exact_zero=exact_zero,
    )


def _golden_regime_mask(case):
    """(n_angles, n_wl) regime mask from the case inputs, nk via tmmax."""
    from tmmax.data import create_data, create_nk_list, material_distribution_to_set

    params = case.params
    material_list = params["material_list"]
    wavelengths = params["wavelengths"]
    angles = np.asarray(params["angles"], dtype=np.float32)
    material_set, distribution = material_distribution_to_set(list(material_list))
    data = create_data(material_set)
    mask = np.zeros((angles.size, len(wavelengths)), dtype=bool)
    for j, wavelength in enumerate(wavelengths):
        nk = np.asarray(create_nk_list(distribution, data, jnp.asarray(wavelength)))
        mask[:, j] = change_regime(nk[0], nk[-1], angles, require_lossless_exit=False)
    return mask


@pytest.mark.skipif(x64_enabled(), reason="golden files were recorded with x64 off")
def test_golden_set_t1_regime():
    # The only cases whose wavelengths leave a material's table: the warning must
    # name the material (SiO2 ends at 1.511 um, Air starts at 0.2 um). Every other
    # case runs untouched, with no warning capture or filter.
    out_of_range = {"G10_clamp": "SiO2", "G9_materials": "Air"}
    allowed = {"G7_grazing", "G8_tir_s", "G8_tir_p"}
    manifest = load_manifest()
    changed = set()
    for case in CASES:
        meta = manifest["cases"].get(case.id)
        if meta is None:
            continue
        # T1 covers non-known-bug cases (D1); other known bugs are compared to
        # their own references by their FIX markers. Add the three FIX-02 cases.
        if meta["status"] != "ok" and case.id not in allowed:
            continue
        try:
            stored = load_case(case.id)
        except FileNotFoundError:
            continue
        if "R" not in stored or "T" not in stored:
            continue
        expected_material = out_of_range.get(case.id)
        if expected_material is None:
            outputs = run_golden_case(case)
        else:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                outputs = run_golden_case(case)
            texts = [str(item.message) for item in caught if item.category is UserWarning]
            assert any("Wavelength outside the data range" in text and f"'{expected_material}'" in text for text in texts), (
                f"{case.id}: no out-of-range warning for {expected_material}: {texts}"
            )
        mask = None
        for key in ("R", "T"):
            before = np.asarray(stored[key])
            after = np.asarray(outputs[key])
            if after.shape != before.shape:
                changed.add(case.id)
                continue
            differs = ~((after == before) | (np.isnan(after) & np.isnan(before)))
            if not np.any(differs):
                continue
            changed.add(case.id)
            if case.id not in allowed:
                raise AssertionError(f"{case.id} changed outside the FIX-02 regime ({key})")
            if mask is None:
                mask = _golden_regime_mask(case)
            if not np.all(mask[differs]):
                raise AssertionError(f"{case.id}: a changed {key} element is outside the regime mask")
    assert changed <= allowed, changed
