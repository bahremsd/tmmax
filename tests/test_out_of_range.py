"""Out-of-range wavelength policy tests (MAT-03).

Expected values come from the material ``.npy`` tables (read here with NumPy,
independently of the code under test), from the guide's pinned numbers, from the
TEST-01 golden files (read-only), and from analytic boundary rules.  No expected
value is copied from a run of the new code.
"""

from __future__ import annotations

import math
import pathlib
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tmmax
from tmmax.data import (
    create_data,
    create_nk_list,
    interpolate_nk,
    material_distribution_to_set,
)
from tmmax.materials.range_check import check_range, common_wavelength_range
from tmmax.tmm import tmm


def _table_range(name):
    """First and last wavelength (metres) read straight from the ``.npy`` table.

    The database stores micrometres; the conversion uses the table's own dtype,
    which is how the legacy data path turns the stored values into metres.
    """
    path = pathlib.Path(tmmax.nk_data_dir) / "numpy" / f"{name}.npy"
    table = np.load(path)
    return (
        float(table[0, 0] * table.dtype.type(1e-6)),
        float(table[0, -1] * table.dtype.type(1e-6)),
    )


def _table_range_um(name):
    """First and last wavelength (micrometres) read straight from the table."""
    path = pathlib.Path(tmmax.nk_data_dir) / "numpy" / f"{name}.npy"
    table = np.load(path)
    return float(table[0, 0]), float(table[0, -1])


def _csv_table_range_um(name):
    """First and last wavelength (um) read straight from the source CSV.

    ``common_wavelength_range`` reads the CSV through the database loader; this
    NumPy read of the same file is independent of the code under test.  The
    ``.npy`` copy is a float32 rounding of the CSV, so it agrees to ~1e-8 only.
    """
    path = pathlib.Path(tmmax.nk_data_dir) / "csv" / f"{name}.csv"
    table = np.loadtxt(path, delimiter=",", skiprows=1)
    return float(np.min(table[:, 0])), float(np.max(table[:, 0]))


# ---------------------------------------------------------------------------
# step 1: the NumPy helper
# ---------------------------------------------------------------------------


def test_check_range_mask_is_inclusive_and_or_over_materials():
    ranges = [(2e-6, 20e-6), (0.4e-6, 15e-6)]
    wavelengths = np.array([1.999e-6, 2e-6, 10e-6, 15e-6, 15.001e-6, 20e-6, 20.001e-6])
    outside = check_range(["Si", "Ge"], ranges, wavelengths, policy="clamp")
    assert outside.dtype == bool
    assert outside.tolist() == [True, False, False, False, True, True, True]


def test_check_range_rejects_an_unknown_policy():
    with pytest.raises(ValueError, match="out_of_range"):
        check_range(["Si"], [(2e-6, 20e-6)], [3e-6], policy="warn")


def test_check_range_policy_is_required_and_keyword_only():
    """Guide 5.2: ``*, policy``; there is no default to fall back on."""
    with pytest.raises(TypeError):
        check_range(["Si"], [(2e-6, 20e-6)], [3e-6])
    with pytest.raises(TypeError):
        check_range(["Si"], [(2e-6, 20e-6)], [3e-6], "clamp")


# ---------------------------------------------------------------------------
# step 2: the tmm() argument
# ---------------------------------------------------------------------------

STACK = (["Air", "SiO2", "Air"], jnp.array([100e-9]))
ANGLES = jnp.array([0.0])


def test_tmm_rejects_an_unknown_out_of_range_value():
    material_list, thickness = STACK
    with pytest.raises(ValueError, match="out_of_range"):
        tmm(material_list, thickness, jnp.array([550e-9]), ANGLES, out_of_range="warn")


def test_out_of_range_is_keyword_only():
    """Passing the policy positionally is a TypeError, not a silent shift."""
    material_list, thickness = STACK
    with pytest.raises(TypeError):
        tmm(material_list, thickness, jnp.array([550e-9]), ANGLES, None, "s", None)


# ---------------------------------------------------------------------------
# step 3: the default policy warns once at the user's line
# ---------------------------------------------------------------------------

SI_STACK = (["Air", "Si", "Air"], jnp.array([100e-9]))


def _call_si(wavelength):
    material_list, thickness = SI_STACK
    return tmm(material_list, thickness, jnp.array([wavelength]), ANGLES)


def _call_si_at_500nm():
    return _call_si(500e-9)


def test_default_warns_once_for_three_calls_from_one_line():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        for wavelength in (500e-9, 600e-9, 700e-9):
            _call_si(wavelength)
    assert len(caught) == 1
    message = str(caught[0].message)
    assert "'Si'" in message
    assert "2-20" in message


def test_warning_points_at_the_test_file():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        _call_si_at_500nm()
    assert len(caught) == 1
    assert pathlib.Path(caught[0].filename).resolve() == pathlib.Path(__file__).resolve()


def test_in_range_call_is_silent_under_the_error_filter():
    material_list, thickness = STACK
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tmm(material_list, thickness, jnp.array([550e-9]), ANGLES)


# ---------------------------------------------------------------------------
# step 4: the strict error policy
# ---------------------------------------------------------------------------


def test_error_names_the_material_range_and_offending_wavelengths():
    material_list, thickness = SI_STACK
    with pytest.raises(ValueError) as raised:
        tmm(material_list, thickness, jnp.array([500e-9, 1e-6]), ANGLES, out_of_range="error")
    message = str(raised.value)
    assert "'Si'" in message
    assert "2-20" in message
    assert "5e-07 m" in message and "0.5 um" in message
    assert "1e-06 m" in message and "1 um" in message


def test_error_raises_before_the_solver_runs(monkeypatch):
    import tmmax.tmm as tmm_module

    def boom(*args, **kwargs):
        raise AssertionError("the TMM kernel ran before the range check")

    monkeypatch.setattr(tmm_module, "_vectorized_coh_tmm_static", boom)
    material_list, thickness = SI_STACK
    with pytest.raises(ValueError, match="outside the data range"):
        tmm(material_list, thickness, jnp.array([500e-9]), ANGLES, out_of_range="error")


# ---------------------------------------------------------------------------
# step 5: nan masking, inclusive boundaries and traced input
# ---------------------------------------------------------------------------


def test_boundaries_of_a_table_are_inside():
    low, high = _table_range("TiO2")
    material_list, thickness = ["Air", "TiO2", "Air"], jnp.array([100e-9])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        first = tmm(material_list, thickness, jnp.array([low]), ANGLES, out_of_range="error")
        last = tmm(material_list, thickness, jnp.array([high]), ANGLES, out_of_range="error")
    assert first[0].shape == (1, 1)
    assert last[0].shape == (1, 1)


def test_nan_only_masks_the_outside_wavelength_columns():
    material_list, thickness = STACK
    wavelengths = jnp.array([0.5e-6, 0.1e-6, 2e-6])
    outside = np.array([False, True, True])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        default = tmm(material_list, thickness, wavelengths, ANGLES)
    masked = tmm(material_list, thickness, wavelengths, ANGLES, out_of_range="nan")

    assert type(masked) is tuple and len(masked) == 2
    for reference, result in zip(default, masked):
        assert result.shape == reference.shape
        assert result.dtype == reference.dtype
        assert np.all(np.isnan(np.asarray(result)[:, outside]))
        assert np.array_equal(np.asarray(result)[:, ~outside], np.asarray(reference)[:, ~outside])


def test_default_with_a_traced_wavelength_keeps_master_behaviour_without_warning():
    """tmm is not jittable (documented limit), but the new policy adds nothing.

    Master fails in the pre-existing thickness check before any solver work.  The
    default policy must not add a warning (the ``error`` filter would raise) or a
    new error; the failure must stay the documented JAX tracer error.
    """
    material_list, thickness = STACK
    jitted = jax.jit(lambda wavelengths: tmm(material_list, thickness, wavelengths, ANGLES))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(jax.errors.JAXTypeError):
            jitted(jnp.array([550e-9]))


@pytest.mark.parametrize("policy", ["error", "nan"])
def test_strict_policies_reject_a_traced_wavelength(policy):
    material_list, thickness = STACK
    jitted = jax.jit(lambda wavelengths: tmm(material_list, thickness, wavelengths, ANGLES, out_of_range=policy))
    with pytest.raises(ValueError, match="concrete wavelengths"):
        jitted(jnp.array([550e-9]))


# ---------------------------------------------------------------------------
# the incoherent branch goes through the same mask
# ---------------------------------------------------------------------------

INCOHERENT_STACK = (["Air", "SiO2", "Air"], jnp.array([1e-3]))
INCOHERENT_LIST = jnp.array([1])


def _incoherent_outside_mask(wavelengths):
    """True where a wavelength leaves a table, from the tables' own end values."""
    low = high = None
    for name in INCOHERENT_STACK[0]:
        table_low, table_high = _table_range(name)
        low = table_low if low is None else max(low, table_low)
        high = table_high if high is None else min(high, table_high)
    return [(wavelength < low) or (wavelength > high) for wavelength in wavelengths]


def test_nan_masks_only_the_outside_column_of_an_incoherent_stack():
    material_list, thickness = INCOHERENT_STACK
    wavelengths = [0.55e-6, 2e-6]  # 2 um is outside SiO2 (ends at 1.511 um)
    expected_outside = _incoherent_outside_mask(wavelengths)
    assert expected_outside == [False, True]
    columns = jnp.array(wavelengths)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        default = tmm(material_list, thickness, columns, ANGLES, coherency_list=INCOHERENT_LIST)
    masked = tmm(material_list, thickness, columns, ANGLES, coherency_list=INCOHERENT_LIST, out_of_range="nan")

    assert type(masked) is tuple and len(masked) == 2
    outside = np.array(expected_outside)
    for reference, result in zip(default, masked):
        assert result.shape == reference.shape
        assert result.dtype == reference.dtype
        assert np.all(np.isnan(np.asarray(result)[:, outside]))
        assert np.array_equal(np.asarray(result)[:, ~outside], np.asarray(reference)[:, ~outside])


def test_error_raises_before_the_incoherent_kernel_runs(monkeypatch):
    import tmmax.tmm as tmm_module

    def boom(*args, **kwargs):
        raise AssertionError("the incoherent TMM kernel ran before the range check")

    monkeypatch.setattr(tmm_module, "vectorized_incoh_tmm", boom)
    material_list, thickness = INCOHERENT_STACK
    with pytest.raises(ValueError, match="outside the data range"):
        tmm(material_list, thickness, jnp.array([2e-6]), ANGLES, coherency_list=INCOHERENT_LIST, out_of_range="error")


# ---------------------------------------------------------------------------
# bit-identity: default and clamp never change a number
# ---------------------------------------------------------------------------


def test_default_and_clamp_are_bit_identical():
    cases = [
        (STACK[0], STACK[1], jnp.array([0.5e-6, 0.55e-6, 0.7e-6])),
        (SI_STACK[0], SI_STACK[1], jnp.array([0.5e-6, 3e-6, 25e-6])),
        (STACK[0], STACK[1], jnp.array([2e-6])),
    ]
    for material_list, thickness, wavelengths in cases:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            default = tmm(material_list, thickness, wavelengths, ANGLES)
        clamped = tmm(material_list, thickness, wavelengths, ANGLES, out_of_range="clamp")
        for expected, actual in zip(default, clamped):
            assert np.array_equal(np.asarray(expected), np.asarray(actual))


def test_golden_clamping_case_matches_for_default_and_clamp():
    """G10_clamp is the frozen TEST-01 out-of-range case (read-only).

    The golden files were recorded with x64 off (as the golden suite states), so
    this bit-identical comparison runs in float32 only.
    """
    if jax.config.jax_enable_x64:
        pytest.skip("golden files are float32 (same rule as tests/golden/test_golden.py)")
    from golden.cases import CASES_BY_ID

    params = CASES_BY_ID["G10_clamp"].params
    reference = np.load(pathlib.Path(__file__).resolve().parents[1] / "tests" / "golden" / "data" / "G10_clamp.npz")
    arguments = (
        params["material_list"],
        jnp.asarray(params["thickness"]),
        jnp.asarray(params["wavelengths"]),
        jnp.asarray(params["angles"]),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        default = tmm(*arguments)
    clamped = tmm(*arguments, out_of_range="clamp")
    for name, result in (("default", default), ("clamp", clamped)):
        for key, value in zip(("R", "T"), result):
            assert np.array_equal(np.asarray(value), reference[key]), name + key


# ---------------------------------------------------------------------------
# step 6: interpolate_nk keeps linear extrapolation by default
# ---------------------------------------------------------------------------


def test_interpolate_nk_linear_extrapolation_is_pinned():
    """The guide pins k(500 nm) = -6.24e-8 (a gain) for the default, to 3 digits."""
    value = interpolate_nk("Si")(500e-9)
    assert f"{float(np.imag(value)):.3g}" == "-6.24e-08"


def test_interpolate_nk_clamp_equals_create_nk_list_exactly():
    material_set, distribution = material_distribution_to_set(["Si"])
    data = create_data(material_set)
    clamped = interpolate_nk("Si", out_of_range="clamp")
    for wavelength in (500e-9, 25e-6):
        expected = np.asarray(create_nk_list(distribution, data, jnp.asarray(wavelength)))[0]
        actual = np.asarray(clamped(wavelength))
        # Values are identical; the dtype follows each function's own inputs
        # (interpolate_nk reads the float32 table, create_nk_list the JAX dtype).
        assert actual == expected
        assert np.iscomplexobj(actual)


def test_interpolate_nk_nan_only_changes_outside_points():
    linear = interpolate_nk("Si")
    masked = interpolate_nk("Si", out_of_range="nan")
    assert np.isnan(float(np.real(masked(500e-9))))
    assert np.isnan(float(np.real(masked(25e-6))))
    inside = np.asarray(masked(3e-6))
    assert np.array_equal(inside, np.asarray(linear(3e-6)))


def test_interpolate_nk_rejects_an_unknown_policy():
    with pytest.raises(ValueError, match="out_of_range"):
        interpolate_nk("Si", out_of_range="warn")


# ---------------------------------------------------------------------------
# step 7: common_wavelength_range and the corrected docstring unit
# ---------------------------------------------------------------------------


def _independent_intersection_um(names):
    lows, highs = zip(*(_csv_table_range_um(name) for name in names))
    return max(lows), min(highs)


@pytest.mark.parametrize("unit,factor", [("um", 1.0), ("m", 1e-6), ("nm", 1e3)])
def test_common_wavelength_range_is_the_table_intersection(unit, factor):
    names = ["SiO2", "TiO2"]
    expected_low, expected_high = _independent_intersection_um(names)
    low, high = common_wavelength_range(names, unit=unit)
    # The CSV endpoint in the active compute precision (float32 rounding is
    # ~1e-7 relative), so the last digits follow the JAX config, not the data.
    assert math.isclose(low / factor, expected_low, rel_tol=1e-6)
    assert math.isclose(high / factor, expected_high, rel_tol=1e-6)


@pytest.mark.parametrize("unit,factor", [("um", 1.0), ("m", 1e-6), ("nm", 1e3)])
def test_common_wavelength_range_agrees_with_the_band(unit, factor):
    """Both read the same CSV through the same loader: identical numbers."""
    from tmmax.data import common_wavelength_band

    names = ["SiO2", "TiO2"]
    band_low, band_high = common_wavelength_band(names)
    low, high = common_wavelength_range(names, unit=unit)
    assert low == float(band_low) * factor
    assert high == float(band_high) * factor


@pytest.mark.parametrize("unit", ["um", "m", "nm"])
def test_common_wavelength_range_is_none_for_a_disjoint_pair(unit):
    assert common_wavelength_range(["Si", "SiO2"], unit=unit) is None


def test_common_wavelength_range_rejects_an_unknown_unit():
    with pytest.raises(ValueError, match="unit"):
        common_wavelength_range(["SiO2"], unit="cm")


def test_common_wavelength_range_unknown_material_matches_the_band():
    """The same loader means the same failure as ``common_wavelength_band``."""
    from tmmax.data import common_wavelength_band

    with pytest.raises(Exception) as band_raised:
        common_wavelength_band(["NotAMaterial"])
    with pytest.raises(Exception) as range_raised:
        common_wavelength_range(["NotAMaterial"])

    assert type(range_raised.value) is type(band_raised.value)
    assert str(range_raised.value) == str(band_raised.value)


def test_range_check_module_imports_without_jax():
    """A fresh interpreter that imports only this module never loads JAX (D2)."""
    import subprocess
    import sys

    root = pathlib.Path(__file__).resolve().parents[1]
    code = "import sys; import tmmax.materials.range_check; raise SystemExit(0 if 'jax' not in sys.modules else 3)"
    finished = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert finished.returncode == 0, finished.stderr
