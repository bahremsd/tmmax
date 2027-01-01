"""PERF-02: static polarization twin, bit-identity, routing and the 0-d fix.

Expected values come only from independent sources: the frozen master outputs
recorded by TEST-01 (``tests/golden/data/G11_*``), Byrnes ``tmm`` 0.2.0 / the
NumPy oracle references, and the untouched legacy per-point kernel
``tmm_coh_single_wl_angle_point`` (the master arithmetic). No value is copied
from the new code.
"""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _contract import assert_tier, change_regime, x64_enabled
from golden.cases import CASES_BY_ID
from known_bugs import known_bug

from tmmax.data import create_data, create_nk_list, material_distribution_to_set
from tmmax.tmm import (
    _coh_point,
    _vectorized_coh_tmm_static,
    tmm,
    tmm_coh_single_wl_angle_point,
    vectorized_coh_tmm,
)

G11_IDS = (
    "G11_vec_tir_n6_s",
    "G11_vec_tir_n6_p",
    "G11_vec_tir_n200_s",
    "G11_vec_tir_n200_p",
)

_GOLDEN_DIR = Path(__file__).resolve().parent / "golden" / "data"


def _stack(case_id):
    case = CASES_BY_ID[case_id]
    params = case.params
    material_set, distribution = material_distribution_to_set(list(params["material_list"]))
    data = create_data(material_set)
    thickness = jnp.asarray(params["thickness"])
    wavelengths = jnp.asarray(params["wavelengths"])
    angles = jnp.asarray(params["angles"])
    return case, params, data, distribution, thickness, wavelengths, angles


def _golden(case_id):
    return np.load(_GOLDEN_DIR / f"{case_id}.npz")


def _regime_mask(params):
    material_set, distribution = material_distribution_to_set(list(params["material_list"]))
    data = create_data(material_set)
    angles = np.asarray(params["angles"], dtype=np.float32)
    wavelengths = params["wavelengths"]
    mask = np.zeros((angles.size, len(wavelengths)), dtype=bool)
    for column, wavelength in enumerate(wavelengths):
        nk = np.asarray(create_nk_list(distribution, data, jnp.asarray(wavelength)))
        mask[:, column] = change_regime(nk[0], nk[-1], angles)
    return mask


def _old_vmap(data, distribution, thickness, wavelengths, angles, flag):
    """The untouched legacy per-point kernel, same nesting as master."""
    nested = jax.jit(
        jax.vmap(
            jax.vmap(
                tmm_coh_single_wl_angle_point,
                (None, None, None, 0, None, None),
            ),
            (None, None, None, None, 0, None),
        )
    )
    return nested(data, distribution, thickness, wavelengths, angles, flag)


def _g11_golden_params():
    return [pytest.param(case_id, id=case_id) for case_id in G11_IDS]


def _g11_tier_params():
    params = []
    for case_id in G11_IDS:
        marks = []
        if case_id == "G11_vec_tir_n6_s" and not x64_enabled():
            marks.append(known_bug("tir_f32_precision"))
        params.append(pytest.param(case_id, id=case_id, marks=marks))
    return params


def _g11_outputs(case_id):
    _, params, data, distribution, thickness, wavelengths, angles = _stack(case_id)
    outputs = {}
    outputs["tmm"] = tmm(
        list(params["material_list"]),
        thickness,
        wavelengths,
        angles,
        polarization=params["polarization"],
    )
    flag = jnp.asarray([params["polarization"] == "p"])
    outputs["traced"] = vectorized_coh_tmm(data, distribution, thickness, wavelengths, angles, flag)
    outputs["static"] = _vectorized_coh_tmm_static(data, distribution, thickness, wavelengths, angles, pol=params["polarization"])
    return params, outputs


@pytest.mark.golden
@pytest.mark.skipif(x64_enabled(), reason="G11 golden files were recorded with x64 off")
@pytest.mark.parametrize("case_id", _g11_golden_params())
def test_golden_t1_outside_regime(case_id):
    """Bit-identical to master outside the TIR regime, for every G11 case."""
    _, params, *_ = _stack(case_id)
    stored = _golden(case_id)
    regime = _regime_mask(params)
    _, outputs = _g11_outputs(case_id)

    for name, (R, T) in outputs.items():
        for key, actual in (("R", np.asarray(R)), ("T", np.asarray(T))):
            outside = ~regime
            np.testing.assert_array_equal(
                actual[outside],
                stored[key][outside],
                err_msg=f"{case_id}/{name}/{key} changed outside the TIR regime",
            )


@pytest.mark.golden
@pytest.mark.skipif(x64_enabled(), reason="G11 golden files were recorded with x64 off")
@pytest.mark.parametrize("case_id", _g11_tier_params())
def test_golden_tier_inside_regime(case_id):
    """The T2 tier against Byrnes over the whole case (n6_s f32 known bug)."""
    case, params, *_ = _stack(case_id)
    stored = _golden(case_id)
    regime = _regime_mask(params)
    _, outputs = _g11_outputs(case_id)

    for name, (R, T) in outputs.items():
        for key, actual in (("R", np.asarray(R)), ("T", np.asarray(T))):
            expected = np.asarray(stored[f"ref_{key}"], dtype=actual.dtype)
            assert_tier(
                actual,
                expected,
                tier="T2",
                n_layers=case.n_layers,
                is_T=(key == "T"),
                exact_zero=regime if key == "T" else None,
            )


@pytest.mark.reference
@pytest.mark.parametrize("n_layers,polarization", [(6, "s"), (6, "p"), (200, "s"), (200, "p")])
def test_no_mask_t1_against_master_kernel(n_layers, polarization):
    """Full 0..89 deg grid: tmm() and the traced flag equal the master kernel."""
    case_id = f"G11_vec_tir_n{n_layers}_{polarization}"
    _, params, data, distribution, thickness, wavelengths, angles = _stack(case_id)

    R_tmm, T_tmm = tmm(
        list(params["material_list"]),
        thickness,
        wavelengths,
        angles,
        polarization=polarization,
    )
    for flag_value in (False, True):
        flag = jnp.asarray([flag_value])
        old_R, old_T = _old_vmap(data, distribution, thickness, wavelengths, angles, flag)
        R_vec, T_vec = vectorized_coh_tmm(data, distribution, thickness, wavelengths, angles, flag)
        np.testing.assert_array_equal(np.asarray(R_vec), np.asarray(old_R))
        np.testing.assert_array_equal(np.asarray(T_vec), np.asarray(old_T))
        if flag_value == (polarization == "p"):
            np.testing.assert_array_equal(np.asarray(R_tmm), np.asarray(old_R))
            np.testing.assert_array_equal(np.asarray(T_tmm), np.asarray(old_T))


@pytest.mark.parametrize("polarization", ["s", "p"])
def test_traced_flag_matches_static(polarization):
    _, _, data, distribution, thickness, wavelengths, angles = _stack(f"G11_vec_tir_n6_{polarization}")
    expected = polarization == "p"
    static_R, static_T = _vectorized_coh_tmm_static(data, distribution, thickness, wavelengths, angles, pol=polarization)

    good_flags = [
        jnp.asarray([expected]),
        jnp.asarray(expected),
        jnp.asarray([int(expected)]),
    ]
    for flag in good_flags:
        R, T = vectorized_coh_tmm(data, distribution, thickness, wavelengths, angles, flag)
        np.testing.assert_array_equal(np.asarray(R), np.asarray(static_R))
        np.testing.assert_array_equal(np.asarray(T), np.asarray(static_T))

    with pytest.raises(TypeError):
        vectorized_coh_tmm(
            data,
            distribution,
            thickness,
            wavelengths,
            angles,
            jnp.asarray([False, True]),
        )


def test_scalar_flag_matches_vector_and_reference():
    """The 0-d flag equals [False] and the stored Byrnes/oracle references."""
    _, _, data, distribution, thickness, wavelengths, angles = _stack("G11_vec_tir_n6_s")

    R_scalar, T_scalar = vectorized_coh_tmm(data, distribution, thickness, wavelengths, angles, jnp.array(False))
    R_vec, T_vec = vectorized_coh_tmm(data, distribution, thickness, wavelengths, angles, jnp.array([False]))
    np.testing.assert_array_equal(np.asarray(R_scalar), np.asarray(R_vec))
    np.testing.assert_array_equal(np.asarray(T_scalar), np.asarray(T_vec))

    stored = np.load(_GOLDEN_DIR / "G8_scalar_pol.npz")
    R8_raw, T8_raw = vectorized_coh_tmm(*_g8_inputs(), jnp.array(False))
    R8 = np.asarray(R8_raw)
    T8 = np.asarray(T8_raw)
    np.testing.assert_allclose(R8, stored["ref_R"], rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(T8, stored["ref_T"], rtol=0.0, atol=1e-5)

    oracle = np.load(Path(__file__).resolve().parent / "reference" / "refs_v1.npz")
    np.testing.assert_allclose(R8, oracle["oracle_scalar_pol_s/R"], rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(T8, oracle["oracle_scalar_pol_s/T"], rtol=0.0, atol=1e-5)


def _g8_inputs():
    material_set, distribution = material_distribution_to_set(["Air", "TiO2", "SiO2"])
    data = create_data(material_set)
    return (
        data,
        distribution,
        jnp.asarray([100e-9]),
        jnp.asarray([550e-9]),
        jnp.asarray([0.0]),
    )


@pytest.mark.parametrize("polarization", ["s", "p"])
def test_grad_thickness_equal(polarization):
    """Thickness gradient is bit-identical to the master per-point route."""
    case_id = f"G11_vec_tir_n6_{polarization}"
    _, params, data, distribution, thickness, wavelengths, angles = _stack(case_id)
    flag = jnp.asarray([polarization == "p"])

    def old_mean_r(t):
        R, _ = _old_vmap(data, distribution, t, wavelengths, angles, flag)
        return jnp.mean(R)

    def vec_mean_r(t):
        R, _ = vectorized_coh_tmm(data, distribution, t, wavelengths, angles, flag)
        return jnp.mean(R)

    def tmm_mean_r(t):
        R, _ = tmm(
            list(params["material_list"]),
            t,
            wavelengths,
            angles,
            polarization=polarization,
        )
        return jnp.mean(R)

    old_grad = jax.grad(old_mean_r)(thickness)
    vec_grad = jax.grad(vec_mean_r)(thickness)
    tmm_grad = jax.grad(tmm_mean_r)(thickness)
    np.testing.assert_array_equal(np.asarray(vec_grad), np.asarray(old_grad))
    np.testing.assert_array_equal(np.asarray(tmm_grad), np.asarray(old_grad))


def _primitives(jaxpr):
    names = []
    for equation in jaxpr.eqns:
        names.append(str(equation.primitive))
        for value in equation.params.values():
            if hasattr(value, "eqns"):
                names.extend(_primitives(value))
            elif hasattr(value, "jaxpr"):
                names.extend(_primitives(value.jaxpr))
            elif isinstance(value, (list, tuple)):
                for item in value:
                    if hasattr(item, "eqns"):
                        names.extend(_primitives(item))
                    elif hasattr(item, "jaxpr"):
                        names.extend(_primitives(item.jaxpr))
    return names


def test_one_branch_only():
    _, _, data, distribution, thickness, wavelengths, angles = _stack("G11_vec_tir_n6_s")
    flag = jnp.asarray([False])
    static = jax.make_jaxpr(_coh_point, static_argnums=(5,))(data, distribution, thickness, wavelengths[0], angles[0], "s")
    old = jax.make_jaxpr(tmm_coh_single_wl_angle_point)(data, distribution, thickness, wavelengths[0], angles[0], flag[0])
    static_names = _primitives(static.jaxpr)
    old_names = _primitives(old.jaxpr)
    assert len(static_names) < len(old_names)
    assert sum("asin" in name for name in static_names) < sum("asin" in name for name in old_names)


def test_one_cond():
    _, _, data, distribution, thickness, wavelengths, angles = _stack("G11_vec_tir_n6_s")
    jaxpr = jax.make_jaxpr(vectorized_coh_tmm)(data, distribution, thickness, wavelengths, angles, jnp.asarray([False]))
    assert _primitives(jaxpr.jaxpr).count("cond") == 1


def test_no_retrace():
    _, _, data, distribution, thickness, wavelengths, angles = _stack("G11_vec_tir_n6_p")
    _vectorized_coh_tmm_static(data, distribution, thickness, wavelengths, angles, pol="p")
    first = _vectorized_coh_tmm_static._cache_size()
    _vectorized_coh_tmm_static(data, distribution, thickness, wavelengths, angles, pol="p")
    assert _vectorized_coh_tmm_static._cache_size() == first
