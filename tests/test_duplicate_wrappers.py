"""Bit-identical and jaxpr guards for the INFRA-04 thin wrappers."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tmmax.angle import (
    is_forward_if_bigger_than_eps_p_pol,
    is_forward_if_bigger_than_eps_s_pol,
)
from tmmax.data import create_data
from tmmax.tmm import tmm_coh_single_wl_angle_point, tmm_coh_single_wl_angle_point_jit

MATERIALS = ["Air", "SiO2", "TiO2"]
DISTRIBUTION = jnp.array([0, 1, 2])
THICKNESS = jnp.array([100e-9])
WAVELENGTH = jnp.asarray(550e-9)
ANGLE = jnp.asarray(0.3)


def _args(polarization):
    return (
        create_data(MATERIALS),
        DISTRIBUTION,
        THICKNESS,
        WAVELENGTH,
        ANGLE,
        jnp.array([polarization]),
    )


@pytest.mark.parametrize("polarization", [False, True], ids=["s", "p"])
def test_jit_wrapper_is_bit_identical_to_jitted_point(polarization):
    args = _args(polarization)
    expected = jax.jit(tmm_coh_single_wl_angle_point)(*args)
    actual = tmm_coh_single_wl_angle_point_jit(*args)
    np.testing.assert_array_equal(np.asarray(actual[0]), np.asarray(expected[0]))
    np.testing.assert_array_equal(np.asarray(actual[1]), np.asarray(expected[1]))


@pytest.mark.parametrize(
    "n, theta",
    [
        (jnp.array([1.5 + 0.2j, -0.4 + 0.0j, 1.5 + 0.0j, 0.0 - 0.5j]), jnp.array([0.3, 0.0, 1.2, 0.5])),
        (jnp.array([1.5, 1.0, 2.0]), jnp.array([0.1, 0.7, 1.3])),
    ],
    ids=["mixed-complex-and-real", "purely-real"],
)
def test_p_pol_epsilon_helper_is_bit_identical_to_s_pol(n, theta):
    actual = is_forward_if_bigger_than_eps_p_pol(n, theta)
    expected = is_forward_if_bigger_than_eps_s_pol(n, theta)
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


def _normalized_jaxpr(fn, args):
    text = str(jax.make_jaxpr(fn)(*args))
    # The only expected difference between the wrapper and a jitted copy of the
    # body is the debug name of the function / top-level let binding.
    return text.replace("tmm_coh_single_wl_angle_point_jit", "fn").replace("tmm_coh_single_wl_angle_point", "fn")


@pytest.mark.parametrize("polarization", [False, True], ids=["s", "p"])
def test_jit_wrapper_has_the_same_jaxpr_as_jitted_point(polarization):
    args = _args(polarization)
    assert _normalized_jaxpr(tmm_coh_single_wl_angle_point_jit, args) == _normalized_jaxpr(jax.jit(tmm_coh_single_wl_angle_point), args)
