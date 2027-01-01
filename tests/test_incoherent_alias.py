"""Tests for the keyword-only ``incoherent=`` alias (API-01).

The alias is compared against the ``coherency_list`` call made in the same test,
so no stored numbers are involved.  Grids are deliberately tiny: the first
incoherent call compiles for several seconds.
"""

import inspect

import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from tmmax.analysis import thickness_sensitivity
from tmmax.tmm import tmm

WAVELENGTHS = jnp.array([550e-9, 650e-9])
ANGLES = jnp.array([0.0, 0.3])


def _tmm(material_list, thickness_list, *, coherency_list=None, incoherent=None, polarization="s"):
    return tmm(
        material_list,
        thickness_list,
        WAVELENGTHS,
        ANGLES,
        coherency_list=coherency_list,
        polarization=polarization,
        incoherent=incoherent,
    )


def _assert_twins(material_list, thickness_list, coherency_list, incoherent):
    for polarization in ("s", "p"):
        expected = _tmm(
            material_list,
            thickness_list,
            coherency_list=coherency_list,
            polarization=polarization,
        )
        actual = _tmm(
            material_list,
            thickness_list,
            incoherent=incoherent,
            polarization=polarization,
        )
        assert_array_equal(actual[0], expected[0])
        assert_array_equal(actual[1], expected[1])


@pytest.mark.parametrize(
    "variant",
    [
        pytest.param(lambda c: c.astype(bool).tolist(), id="python-bool-list"),
        pytest.param(lambda c: tuple(bool(x) for x in np.asarray(c).tolist()), id="tuple"),
        pytest.param(lambda c: np.asarray(c).astype(bool), id="numpy-bool-array"),
        pytest.param(lambda c: np.asarray(c).astype(np.int64), id="numpy-int-array"),
        pytest.param(lambda c: jnp.asarray(c, dtype=bool), id="jax-bool-array"),
    ],
)
def test_alias_matches_coherency_list(
    sample_material_list,
    sample_thickness_list_incoherent,
    sample_coherency_list,
    variant,
):
    _assert_twins(
        sample_material_list,
        sample_thickness_list_incoherent,
        sample_coherency_list,
        variant(sample_coherency_list),
    )


def test_all_false_mask_matches_no_mask(sample_material_list, sample_thickness_list_incoherent):
    for polarization in ("s", "p"):
        expected = _tmm(
            sample_material_list,
            sample_thickness_list_incoherent,
            polarization=polarization,
        )
        actual = _tmm(
            sample_material_list,
            sample_thickness_list_incoherent,
            incoherent=[False] * len(sample_thickness_list_incoherent),
            polarization=polarization,
        )
        assert_array_equal(actual[0], expected[0])
        assert_array_equal(actual[1], expected[1])


def test_incoherent_result_differs_from_all_coherent(
    sample_material_list,
    sample_thickness_list_incoherent,
    sample_coherency_list,
):
    incoherent_r, _ = _tmm(
        sample_material_list,
        sample_thickness_list_incoherent,
        incoherent=sample_coherency_list,
    )
    coherent_r, _ = _tmm(sample_material_list, sample_thickness_list_incoherent)
    assert not np.array_equal(np.asarray(incoherent_r), np.asarray(coherent_r))


def test_asymmetric_single_flag_matches_its_twin(sample_material_list, sample_thickness_list_incoherent):
    flag = [False] * len(sample_thickness_list_incoherent)
    flag[1] = True
    coherency = jnp.array([int(x) for x in flag])
    _assert_twins(sample_material_list, sample_thickness_list_incoherent, coherency, flag)

    alias_r, _ = _tmm(sample_material_list, sample_thickness_list_incoherent, incoherent=flag)
    reversed_r, _ = _tmm(
        sample_material_list,
        sample_thickness_list_incoherent,
        coherency_list=jnp.flip(coherency),
    )
    assert not np.array_equal(np.asarray(alias_r), np.asarray(reversed_r))


def test_both_arguments_raise_type_error(sample_material_list, sample_thickness_list_incoherent, sample_coherency_list):
    with pytest.raises(TypeError, match="not both"):
        _tmm(
            sample_material_list,
            sample_thickness_list_incoherent,
            coherency_list=sample_coherency_list,
            incoherent=sample_coherency_list,
        )
    with pytest.raises(TypeError, match="not both"):
        thickness_sensitivity(
            sample_material_list,
            sample_thickness_list_incoherent,
            jnp.full_like(sample_thickness_list_incoherent, 10e-9),
            WAVELENGTHS,
            ANGLES,
            coherency_list=sample_coherency_list,
            incoherent=sample_coherency_list,
        )


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        pytest.param(True, "one flag per layer", id="scalar"),
        pytest.param([True, False], "one flag per layer", id="wrong-length"),
        pytest.param(
            [[True, False, True, False, True, False]],
            "one flag per layer",
            id="two-dimensional",
        ),
        pytest.param([0.5, 0, 1, 0, 1, 0], "True/False or 0/1", id="fraction"),
        pytest.param([2, 0, 1, 0, 1, 0], "True/False or 0/1", id="integer-two"),
        pytest.param(
            ["yes", "no", "yes", "no", "yes", "no"],
            "True/False or 0/1",
            id="strings",
        ),
    ],
)
def test_bad_masks_raise_value_error(sample_material_list, sample_thickness_list_incoherent, bad, message):
    with pytest.raises(ValueError, match=message):
        _tmm(
            sample_material_list,
            sample_thickness_list_incoherent,
            incoherent=bad,
        )


def test_old_list_coherency_list_still_raises(sample_material_list, sample_thickness_list_incoherent):
    with pytest.raises(TypeError, match="coherency_list must be a jnp.ndarray"):
        _tmm(
            sample_material_list,
            sample_thickness_list_incoherent,
            coherency_list=[1, 0, 1, 0, 1, 0],
        )


def test_thickness_sensitivity_alias_matches_coherency_list(
    sample_material_list,
    sample_thickness_list_incoherent,
    sample_coherency_list,
):
    deviations = jnp.full_like(sample_thickness_list_incoherent, 2.0)
    common = dict(
        material_list=sample_material_list,
        thickness_list=sample_thickness_list_incoherent,
        thickness_deviation_list=deviations,
        wavelength_arr=WAVELENGTHS,
        angle_of_incidences=ANGLES,
        sensitivity_analysis_sample_num=2,
        seed=1903,
    )
    expected = thickness_sensitivity(coherency_list=sample_coherency_list, **common)
    actual = thickness_sensitivity(incoherent=sample_coherency_list, **common)
    assert np.any(np.asarray(expected[0]) != 0)
    assert_array_equal(actual[0], expected[0])
    assert_array_equal(actual[1], expected[1])


@pytest.mark.parametrize("function", [tmm, thickness_sensitivity])
def test_incoherent_is_keyword_only_with_none_default(function):
    parameter = inspect.signature(function).parameters["incoherent"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is None
