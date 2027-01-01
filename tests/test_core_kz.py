"""Rule-table tests for the gain-aware ``core.kz.is_forward`` branch rule."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tmmax.angle import (
    EPSILON,
    is_propagating_wave_p_pol,
    is_propagating_wave_s_pol,
)
from tmmax.core.kz import is_forward

TOL = 1000.0 * EPSILON


def _forward(w, eps):
    return bool(np.asarray(is_forward(jnp.asarray(w), jnp.asarray(eps), tol=TOL)))


@pytest.mark.parametrize(
    "w, eps, expected",
    [
        (1.0 + 0.0j, 1.0 + 0.0j, True),
        (-1.0 + 0.0j, 1.0 + 0.0j, False),
        (1.0j, -1.0 + 0.0j, True),
        (-1.0j, -1.0 + 0.0j, False),
        (0.0 + 0.5j, 1.5 + 0.001j, True),
        (0.0 - 0.5j, 1.5 + 0.001j, False),
        (0.0 - 0.5j, 1.5 - 0.01j, False),
        (0.0 + 0.5j, 1.5 - 0.01j, False),
        (-0.4 + 0.0j, 1.5 - 0.01j, False),
        (0.4 + 0.0j, 1.5 - 0.01j, True),
    ],
    ids=[
        "real-positive",
        "real-negative",
        "evanescent-plus",
        "evanescent-minus",
        "lossy-plus",
        "lossy-minus",
        "gain-evanescent-minus",
        "gain-evanescent-plus",
        "gain-real-negative",
        "gain-real-positive",
    ],
)
def test_rule_table(w, eps, expected):
    assert _forward(w, eps) is expected


def test_tol_boundary_uses_real_sign():
    below = 0.5 * TOL + 1e-30j
    assert _forward(below, 1.0 + 0.0j) is True
    assert _forward(-below, 1.0 + 0.0j) is False
    above = 10.0 * TOL + 0.0j
    assert _forward(above, 1.0 + 0.0j) is True


@pytest.mark.parametrize("polarization", ["s", "p"])
def test_agrees_with_legacy_predicate_on_passive_media(polarization):
    legacy = is_propagating_wave_s_pol if polarization == "s" else is_propagating_wave_p_pol
    n = jnp.asarray([1.0 + 0.0j, 1.5 + 0.0j, 2.3 + 0.0j, 1.5 + 0.02j, 0.2 + 3.0j])
    theta = jnp.asarray([0.3, 0.9, 1.3, 0.2, 0.7])
    w = n * jnp.cos(theta)
    eps = n**2
    for index in range(n.shape[0]):
        expected = bool(np.asarray(jnp.squeeze(legacy(n[index], theta[index]))))
        got = bool(np.asarray(is_forward(w[index], eps[index], tol=TOL)))
        assert got is expected, index


def test_dtype_follows_inputs():
    assert is_forward(jnp.asarray(1.0), jnp.asarray(1.0), tol=TOL).dtype == jnp.bool_
    out = is_forward(
        jnp.asarray([1.0 + 0.0j], dtype=jnp.complex64),
        jnp.asarray([1.0 + 0.0j], dtype=jnp.complex64),
        tol=TOL,
    )
    assert out.dtype == jnp.bool_


def test_jit_and_vmap_match_eager():
    w = jnp.asarray([1.0 + 0.0j, -1.0j, 0.7 + 0.0j, 0.0 - 0.5j])
    eps = jnp.asarray([1.5 + 0.0j, 1.5 + 0.0j, 1.5 + 0.0j, 1.5 + 0.0j])
    eager = is_forward(w, eps, tol=TOL)
    jitted = jax.jit(lambda a, b: is_forward(a, b, tol=TOL))(w, eps)
    vmapped = jax.vmap(lambda a, b: is_forward(a, b, tol=TOL))(w, eps)
    np.testing.assert_array_equal(np.asarray(eager), np.asarray(jitted))
    np.testing.assert_array_equal(np.asarray(eager), np.asarray(vmapped))


@pytest.mark.parametrize("polarization", ["s", "p"])
def test_agrees_with_legacy_predicate_on_complex_points(polarization):
    """Evanescent and lossy exit media, both arcsin roots, passive only."""
    legacy = is_propagating_wave_s_pol if polarization == "s" else is_propagating_wave_p_pol
    n0 = 1.5
    theta0 = math.radians(60.0)
    for n in (1.0 + 0.0j, 1.5 + 0.02j, 0.2 + 3.0j):
        sine = n0 * np.sin(theta0) / n
        theta = np.arcsin(sine)
        for root in (theta, np.pi - theta):
            w = n * np.cos(root)
            eps = n**2
            expected = bool(np.asarray(jnp.squeeze(legacy(jnp.asarray(n), jnp.asarray(root)))))
            got = bool(np.asarray(is_forward(jnp.asarray(w), jnp.asarray(eps), tol=TOL)))
            assert got is expected, (n, root)


@pytest.mark.parametrize("factor", [0.1, 1.0, 10.0])
def test_tol_boundary_matches_legacy(factor):
    """|Im w| at 0.1x, 1x and 10x the legacy threshold; passive medium."""
    w = 1.0 + 1j * factor * TOL
    n = 1.0 + 0.0j
    theta = np.arccos(w / n)
    for legacy in (is_propagating_wave_s_pol, is_propagating_wave_p_pol):
        expected = bool(np.asarray(jnp.squeeze(legacy(jnp.asarray(n), jnp.asarray(theta)))))
        got = bool(
            np.asarray(
                is_forward(
                    jnp.asarray(n * np.cos(theta)),
                    jnp.asarray(n**2),
                    tol=TOL,
                )
            )
        )
        assert got is expected, (factor, legacy.__name__)
