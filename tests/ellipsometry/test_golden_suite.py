"""ELL-03: closed forms (bare interface, Airy film) and properties, independent of any other code."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import tmmax
from tmmax import ellipsometry as el

CASES = [([1.0, 3.882 + 0.019j], None), ([1.0, 1.457, 3.882 + 0.019j], 100e-9), ([1.33, 2.0 + 0.1j, 0.18 + 3.4j], 60e-9)]


def _airy(nk, d, wl, th):
    """r_s and r_p of one film from Fresnel and Airy with r_p = -r_s at normal incidence."""
    xi = nk[0] * np.sin(th)
    q = [np.sqrt(complex(n) ** 2 - xi**2) for n in nk]
    q = [v if v.imag >= 0 else -v for v in q]
    s = lambda i, j: (q[i] - q[j]) / (q[i] + q[j])  # noqa: E731
    p = lambda i, j: (nk[j] ** 2 * q[i] - nk[i] ** 2 * q[j]) / (nk[j] ** 2 * q[i] + nk[i] ** 2 * q[j])  # noqa: E731
    if d is None:
        return s(0, 1), p(0, 1)
    e = np.exp(4j * np.pi * d * q[1] / wl)
    return tuple((f(0, 1) + f(1, 2) * e) / (1 + f(0, 1) * f(1, 2) * e) for f in (s, p))


@pytest.mark.parametrize(("nk", "d"), CASES)
def test_closed_form(precision, nk, d):
    wl, th = 633e-9, np.array([0.3, 0.8, 1.2, 1.35])
    out = el.evaluate(tmmax.make_stack(list(nk), [] if d is None else [d]), [wl], th)
    r = np.array([_airy(nk, d, wl, a) for a in th])
    ratio = r[:, 1] / r[:, 0]
    np.testing.assert_allclose(out.psi[:, 0], np.arctan(np.abs(ratio)), atol=precision.tol(1e-4, 1e-10))
    np.testing.assert_allclose(el.circular_diff(out.delta[:, 0], -np.angle(ratio)), 0, atol=precision.tol(3e-4, 1e-10))


@settings(max_examples=40, deadline=None)
@given(n=st.floats(1.1, 4.0), k=st.floats(0, 3), d=st.floats(1e-9, 1e-6), th=st.floats(0, 1.5), spread=st.floats(0, 0.2))
def test_ranges(n, k, d, th, spread):
    stack = tmmax.make_stack([1.0, complex(n, k), 3.8 + 0.02j], [d])
    out = el.evaluate(stack, [600e-9], [th])
    assert 0 <= float(out.psi[0, 0]) <= np.pi / 2 + 1e-6 and 0 <= float(out.delta[0, 0]) < 2 * np.pi
    average = el.with_thickness_nonuniformity(el.stack_intensities)(stack, [600e-9], [th], thickness_sigma=spread)
    assert float(el.measured_ncs(average)[1][0, 0]) <= 1 + 1e-5


def test_gradients_against_differences(x64):
    stack = tmmax.make_stack([1.0, 1.457, 3.882 + 0.019j], [100e-9])
    f = lambda d: jnp.stack(el.evaluate(stack.with_thickness(d[None] * 1e-9), [633e-9], [1.2])[2:5])  # noqa: E731
    h = 1e-3
    np.testing.assert_allclose(jax.jacfwd(f)(jnp.asarray(100.0)), (f(jnp.asarray(100 + h)) - f(jnp.asarray(100 - h))) / (2 * h), atol=1e-9)
