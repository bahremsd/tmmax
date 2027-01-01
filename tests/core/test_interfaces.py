"""q-form Fresnel coefficients and the pluggable interface contract (CORE-04)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tmm import interface_r, interface_t, list_snell

from tmmax.core import InterfaceCoeffs, fresnel_coefficients, stack_interfaces
from tmmax.core.kz import normal_q


def sheet(n_i, n_j, q_i, q_j, k0, params, *, polarization):
    """A constant s-polarized conducting sheet: r_ji != -r_ij, so Stokes does not hold."""
    s = params["sigma"]
    inv = 1 / (q_i + q_j + s)
    return InterfaceCoeffs((q_i - q_j - s) * inv, 2 * q_i * inv, (q_j - q_i - s) * inv, 2 * q_j * inv)


def _pairs(count, seed=0):
    rng = np.random.default_rng(seed)
    nk = rng.uniform(1, 4, (count, 2)) + 1j * rng.uniform(0, 3, (count, 2))
    nk[:, 0] = nk[:, 0].real
    return nk, rng.uniform(0, 1.4, count)


@pytest.mark.parametrize("pol", ["s", "p"])
def test_against_byrnes(x64, pol):
    nk, th = _pairs(300)
    for (n1, n2), th0 in zip(nk, th):
        t1, t2 = list_snell(np.array([n1, n2]), th0)
        q = jnp.asarray([n1 * np.cos(t1), n2 * np.cos(t2)])
        c = fresnel_coefficients(n1, n2, q[0], q[1], 1.0, polarization=pol)
        assert abs(complex(c.r_ij) - interface_r(pol, n1, n2, t1, t2)) < 1e-13
        assert abs(complex(c.t_ij) - interface_t(pol, n1, n2, t1, t2)) < 1e-13


@pytest.mark.parametrize("pol", ["s", "p"])
def test_stokes_and_reciprocity(precision, pol):
    nk, th = _pairs(200, seed=1)
    nk = jnp.asarray(nk, precision.complex)
    q = normal_q(nk, jnp.asarray(nk[:, 0].real * np.sin(th), precision.real))
    c = stack_interfaces(nk, q, 1.0, polarization=pol)
    assert c.r_ij.shape == (200, 1) and c.r_ij.dtype == precision.complex
    np.testing.assert_array_equal(c.r_ji, -c.r_ij)
    np.testing.assert_allclose(c.t_ij * c.t_ji, 1 - c.r_ij**2, atol=precision.tol(5e-6, 1e-14))
    np.testing.assert_allclose(c.t_ij * q[:, 1:], c.t_ji * q[:, :-1], rtol=precision.tol(2e-6, 1e-14))


def test_normal_incidence_signs(precision):
    nk = jnp.asarray([1.0, 2.0 + 0.5j], precision.complex)
    s, p = (stack_interfaces(nk, nk, 1.0, polarization=x) for x in "sp")
    np.testing.assert_allclose(p.r_ij, -s.r_ij, rtol=1e-6)
    np.testing.assert_allclose(p.t_ij, s.t_ij, rtol=1e-6)


def test_tir_and_epsilon_near_zero(x64):
    nk = jnp.asarray([1.5, 1.0], complex)
    c = stack_interfaces(nk, normal_q(nk, 1.2), 1.0, polarization="p")
    assert abs(abs(complex(c.r_ij[0])) - 1) < 1e-12

    def r2(n):
        nk = jnp.stack([jnp.asarray(1.0), n])
        return jnp.sum(jnp.abs(stack_interfaces(nk, normal_q(nk, 0.5), 1.0, polarization="p").r_ij) ** 2)

    value, grad = jax.value_and_grad(r2)(1e-4)
    assert np.isfinite(value) and np.isfinite(grad)


def test_custom_interface_is_static_and_its_params_are_traced(precision):
    traces = []

    def f(nk, params, interface_fn):
        traces.append(1)
        return stack_interfaces(nk, nk, 1.0, polarization="s", interface_fn=interface_fn, interface_params=params)

    f = jax.jit(f, static_argnames="interface_fn")
    nk = jnp.asarray([1.0, 1.5, 1.0], precision.complex)
    a = f(nk, {"sigma": 0.02}, interface_fn=sheet)
    f(nk, {"sigma": 0.03}, interface_fn=sheet)
    assert len(traces) == 1
    assert abs(a.r_ji[0] + a.r_ij[0]) > 1e-3
