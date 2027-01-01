"""Golden-master comparisons against the frozen master outputs."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from _contract import (
    MANIFEST_PATH,
    assert_golden,
    assert_tier,
    change_regime,
    load_case,
    load_manifest,
    same_platform,
    x64_enabled,
)
from known_bugs import known_bug

from golden.cases import CASES_BY_ID
from golden.runners import run_case

pytestmark = pytest.mark.skipif(
    x64_enabled(),
    reason="golden files were recorded with x64 off; x64 golden files come with FIX-01",
)

MANIFEST = load_manifest() if MANIFEST_PATH.exists() else {"cases": {}, "provenance": {}}
_RECORDED = tuple(MANIFEST["cases"])
_ON_SAME_PLATFORM = same_platform(MANIFEST)

# The only golden cases whose wavelengths leave a material's table. The warning
# names the material; expected values come from the tables (SiO2 ends at 1.511 um,
# Air starts at 0.2 um), not from a run of the new code.
_OUT_OF_RANGE_WARNINGS = {"G10_clamp": "SiO2", "G9_materials": "Air"}


def assert_out_of_range_warning(caught, material, where):
    """The recorded warnings include the out-of-range warning for ``material``."""
    texts = [str(item.message) for item in caught if item.category is UserWarning]
    assert any("Wavelength outside the data range" in text and f"'{material}'" in text for text in texts), (
        f"{where}: no out-of-range warning for {material}: {texts}"
    )


def _case(case_id):
    return CASES_BY_ID[case_id]


def _ok_params():
    params = []
    for case_id in _RECORDED:
        meta = MANIFEST["cases"][case_id]
        if meta["status"] not in ("ok", "fixed_in"):
            continue
        marks = [pytest.mark.golden]
        if _ON_SAME_PLATFORM:
            marks.append(pytest.mark.golden_exact)
        params.append(pytest.param(case_id, id=case_id, marks=marks))
    return params


def _known_bug_params():
    params = []
    for case_id in _RECORDED:
        meta = MANIFEST["cases"][case_id]
        if meta["status"] != "known_bug":
            continue
        marks = [pytest.mark.golden, pytest.mark.known_bug]
        bug_id = meta["bug_id"]
        condition = x64_enabled() if bug_id == "x64_crash" else True
        decorator = known_bug(bug_id, condition=condition)
        if hasattr(decorator, "mark"):
            marks.append(decorator)
        if case_id == "G11_vec_tir_n6_s" and not x64_enabled():
            marks.append(known_bug("tir_f32_precision"))
        params.append(pytest.param(case_id, id=case_id, marks=marks))
    return params


@pytest.mark.parametrize("case_id", _ok_params())
def test_golden_ok(case_id):
    # Two cases reach outside a material's table and must say so. Every other
    # case runs untouched, with no warning capture or filter.
    expected = _OUT_OF_RANGE_WARNINGS.get(case_id)
    if expected is None:
        outputs = run_case(_case(case_id))
    else:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            outputs = run_case(_case(case_id))
        assert_out_of_range_warning(caught, expected, where=case_id)
    assert_golden(case_id, outputs, manifest=MANIFEST)


def _regime_mask(case, shape):
    """FIX-02 change-regime mask from the case inputs (nk via tmmax)."""
    import jax.numpy as jnp

    from tmmax.data import create_data, create_nk_list, material_distribution_to_set

    params = case.params
    material_set, distribution = material_distribution_to_set(list(params["material_list"]))
    data = create_data(material_set)
    angles = np.asarray(params["angles"], dtype=np.float32)
    wavelengths = params["wavelengths"]
    mask = np.zeros((angles.size, len(wavelengths)), dtype=bool)
    for j, wavelength in enumerate(wavelengths):
        nk = np.asarray(create_nk_list(distribution, data, jnp.asarray(wavelength)))
        mask[:, j] = change_regime(nk[0], nk[-1], angles)
    if mask.shape != shape:
        mask = np.broadcast_to(mask, shape)
    return mask


@pytest.mark.parametrize("case_id", _known_bug_params())
def test_golden_known_bug(case_id):
    case = _case(case_id)
    outputs = run_case(case)
    reference = load_case(case_id)
    regime_cases = {"tir_exit", "grazing_90"}
    for key in ("R", "T"):
        expected = np.asarray(reference[f"ref_{key}"], dtype=outputs[key].dtype)
        exact_zero = None
        if key == "T" and case.bug_id in regime_cases:
            exact_zero = _regime_mask(case, expected.shape)
            if not np.any(exact_zero):
                exact_zero = None
        assert_tier(
            outputs[key],
            expected,
            tier="T2",
            n_layers=case.n_layers,
            is_T=(key == "T"),
            exact_zero=exact_zero,
        )


@pytest.mark.golden
@pytest.mark.smoke
def test_issue_44_identical_layers():
    """A split film and the merged film agree at T2 (issue #44)."""
    merged = run_case(_case("G6_issue44_merged"))
    unmerged = run_case(_case("G6_issue44_unmerged"))
    for key in ("R", "T"):
        assert_tier(unmerged[key], merged[key], tier="T2", n_layers=4, is_T=(key == "T"))
