"""NumPy and list inputs to legacy ``tmm()`` (API-02).

The equality tests build the expected JAX call separately with ``jnp.asarray`` of
the same NumPy array and compare both outputs with ``np.array_equal``: no
tolerance, so the converted path must be bit-identical to the array the user
would have wrapped by hand.
"""

import warnings

import jax.numpy as jnp
import numpy as np
import pytest

from tmmax.tmm import _as_jax_array, tmm

MATERIAL_LIST = ["Air", "Y2O3", "TiO2", "Y2O3", "TiO2", "Y2O3", "TiO2", "SiO2"]
THICKNESS_ARR = np.array([630e-9, 200e-9, 630e-9, 200e-9, 630e-9, 200e-9])
WAVELENGTH_ARR = np.array([500e-9, 550e-9, 600e-9])
ANGLE_ARR = np.array([0.0, 0.3, 0.6])
COHERENCY_LIST = jnp.array([1, 0, 1, 0, 1, 0])

THICKNESS_JAX = jnp.asarray(THICKNESS_ARR)
WAVELENGTH_JAX = jnp.asarray(WAVELENGTH_ARR)
ANGLE_JAX = jnp.asarray(ANGLE_ARR)


def _assert_same(actual, expected):
    assert len(actual) == len(expected) == 2
    for a, e in zip(actual, expected):
        assert np.array_equal(np.asarray(a), np.asarray(e))


@pytest.mark.parametrize("polarization", ["s", "p"])
@pytest.mark.parametrize("incoherent", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_numpy_inputs_equal_jax(polarization, incoherent, dtype):
    thickness = THICKNESS_ARR.astype(dtype)
    wavelength = WAVELENGTH_ARR.astype(dtype)
    angle = ANGLE_ARR.astype(dtype)
    kwargs = {"coherency_list": COHERENCY_LIST} if incoherent else {}

    expected = tmm(
        MATERIAL_LIST,
        jnp.asarray(thickness),
        jnp.asarray(wavelength),
        jnp.asarray(angle),
        polarization=polarization,
        **kwargs,
    )
    actual = tmm(
        MATERIAL_LIST,
        thickness,
        wavelength,
        angle,
        polarization=polarization,
        **kwargs,
    )
    _assert_same(actual, expected)


@pytest.mark.parametrize("polarization", ["s", "p"])
def test_list_inputs_equal_jax(polarization):
    thickness = [float(x) for x in THICKNESS_ARR]
    wavelength = [float(x) for x in WAVELENGTH_ARR]
    angle = [float(x) for x in ANGLE_ARR]

    expected = tmm(
        MATERIAL_LIST,
        jnp.asarray(np.array(thickness)),
        jnp.asarray(np.array(wavelength)),
        jnp.asarray(np.array(angle)),
        polarization=polarization,
    )
    actual = tmm(
        MATERIAL_LIST,
        thickness,
        wavelength,
        angle,
        polarization=polarization,
    )
    _assert_same(actual, expected)


def test_numpy_inputs_emit_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tmm(MATERIAL_LIST, THICKNESS_ARR, WAVELENGTH_ARR, ANGLE_ARR)


def test_as_jax_array_identity():
    x = jnp.array([1.0, 2.0, 3.0])
    assert _as_jax_array(x) is x


@pytest.mark.parametrize(
    "bad",
    [
        5e-7,
        "abc",
        None,
        (100e-9, 200e-9),
        np.float64(5e-7),
        np.array(5e-7),
        [100e-9, [200e-9]],
    ],
)
def test_thickness_still_raises(bad):
    with pytest.raises(TypeError, match="thickness_list must be a jax array"):
        tmm(MATERIAL_LIST, bad, WAVELENGTH_JAX, ANGLE_JAX)


@pytest.mark.parametrize(
    "bad",
    [
        5e-7,
        "abc",
        None,
        (500e-9, 600e-9),
        np.float64(5e-7),
        np.array(5e-7),
        [500e-9, [600e-9]],
    ],
)
def test_wavelength_still_raises(bad):
    with pytest.raises(TypeError, match="wavelength_arr must be a jax array"):
        tmm(MATERIAL_LIST, THICKNESS_JAX, bad, ANGLE_JAX)


@pytest.mark.parametrize(
    "bad",
    [
        0.3,
        "abc",
        None,
        (0.0, 0.3),
        np.float64(0.3),
        np.array(0.3),
        [0.0, [0.3]],
    ],
)
def test_angle_still_raises(bad):
    with pytest.raises(TypeError, match="angle_of_incidences must be a jax array"):
        tmm(MATERIAL_LIST, THICKNESS_JAX, WAVELENGTH_JAX, bad)


def test_material_error_comes_before_numpy_thickness():
    with pytest.raises(TypeError, match="material_list must be a list of material names"):
        tmm("SiO2", THICKNESS_ARR, WAVELENGTH_ARR, ANGLE_ARR)


def test_degrees_by_mistake_still_rejected():
    with pytest.raises(ValueError, match="angles of incidence must be between 0 degree and 90 degree"):
        tmm(MATERIAL_LIST, THICKNESS_ARR, WAVELENGTH_ARR, np.linspace(0, 80, 5))
