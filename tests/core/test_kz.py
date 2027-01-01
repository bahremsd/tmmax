"""Branch rule and in-plane wavevector helpers (CORE-03)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tmm

from tmmax.core.kz import angle_from_xi, branch_flags, normal_q, q0_from_angle, xi_from_angle


def _q(nk, xi, **kw):
    return np.asarray(normal_q(jnp.asarray(nk), jnp.asarray(xi), **kw))


def test_dtype_follows_input(precision):
    n, th = precision.real(1.5), precision.real(0.3)
    assert xi_from_angle(n, th).dtype == precision.real
    assert xi_from_angle(precision.complex(1.5), th).dtype == precision.complex
    assert _q(np.ones(3, precision.real), precision.real(0.1)).dtype == precision.complex
    assert float(angle_from_xi(n, xi_from_angle(n, th))) == pytest.approx(0.3, rel=1e-6)


def test_branch_table(precision):
    c = precision.complex
    q = _q(np.array([1.5, 1.0, 1.0], c), precision.real(1.2))
    assert q[0].real > 0 and q[0].imag == 0
    assert np.all(q[1:].real == 0) and q[-1].imag == pytest.approx(np.sqrt(0.44), rel=1e-6)
    metal = _q(np.array([1.0, 0.05 + 4j, 0.05 + 4j], c), precision.real(0.5))
    assert np.all(metal[1:].imag > 0)
    noisy = _q(np.sqrt(np.array([2.25, 2.25 - 1e-18j, 2.25 - 1e-18j], np.complex128)).astype(c), precision.real(0.5))
    assert np.all(noisy.real > 0)
    gain_exit = _q(np.array([1.0, 1.5, 1.5 - 0.01j], c), precision.real(0.5))
    assert gain_exit[-1].real > 0
    gain_layer = _q(np.array([1.0, 1.5 - 0.01j, 1.5], c), precision.real(0.5))
    assert gain_layer[1].imag > 0
    flags = branch_flags(jnp.asarray(gain_exit), jnp.asarray(np.array([1.0, 1.5, 1.5 - 0.01j], c)) ** 2)
    assert flags.tolist() == [False, False, True]


def test_negative_zero_imaginary_part_still_decays(precision):
    eps_noise = np.sqrt(complex(1.0, -0.0))
    q = _q(np.array([1.5, 1.0, eps_noise], precision.complex), precision.real(1.2))
    assert q[-1].imag > 0


def test_against_byrnes_list_snell(x64):
    rng = np.random.default_rng(3)
    for _ in range(300):
        nk = rng.uniform(1, 4, 5) + 1j * rng.uniform(0, 3, 5)
        nk[0] = nk[0].real
        th0 = rng.uniform(0, 1.5)
        ref = nk * np.cos(tmm.list_snell(nk, th0))
        q = _q(nk, nk[0].real * np.sin(th0))
        np.testing.assert_allclose(q[[0, -1]], ref[[0, -1]], rtol=1e-12)
        np.testing.assert_allclose(np.minimum(abs(q - ref), abs(q + ref))[1:-1], 0, atol=1e-12)


def test_grazing_precision_with_q0(f32):
    th, n0 = np.deg2rad(89.9), 1.5
    nk = np.array([n0, n0 * np.sqrt(1 + 1e-6), n0])
    ref = np.sqrt((n0 * np.cos(th)) ** 2 + (nk**2 - n0**2))
    q = _q(nk.astype(np.float32), np.float32(n0 * np.sin(th)), q0=q0_from_angle(np.float32(n0), np.float32(th)))
    # 1e-6 relative steps of n are ~8 ulp of float32, so compare the exactly representable media.
    np.testing.assert_allclose(q[[0, 2]].real, ref[[0, 2]], rtol=2e-5)


def test_guard_at_the_critical_angle(precision):
    nk = jnp.asarray([1.5, 1.2, 1.0], precision.real)

    def exit_q(xi):
        return jnp.sum(jnp.abs(normal_q(nk, xi)[-1:]))

    xi = jnp.asarray(1.0, precision.real)
    assert float(exit_q(xi)) >= 0.99 * np.sqrt(np.finfo(precision.real).eps)
    assert np.isfinite(jax.grad(exit_q)(xi))


def test_batch_shapes_and_no_retrace(precision):
    traces = []

    @jax.jit
    def f(nk, xi):
        traces.append(1)
        return jax.vmap(jax.vmap(normal_q), in_axes=(None, 0))(nk, xi)

    nk = jnp.ones((7, 4), precision.complex)
    assert f(nk, jnp.zeros((3, 7), precision.real)).shape == (3, 7, 4)
    f(2 * nk, jnp.ones((3, 7), precision.real))
    assert len(traces) == 1
