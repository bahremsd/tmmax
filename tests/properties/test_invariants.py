"""Property-based physics invariance tests for the legacy coherent kernel.

Invariants that must hold for every physical stack (TEST-06):

* P1  a lossless stack conserves power: ``R + T = 1``.
* P2  splitting a layer into two equal-material layers, or adding a layer of the
      incidence/exit medium, changes nothing (GitHub #44, layer splitting).
* P3  ``R_s = R_p`` and ``T_s = T_p`` at normal incidence (GitHub #47,
      ``s = p`` at normal incidence).
* P4  reciprocity: ``T(stack, theta) = T(reversed stack, theta')``.
* P5  finite, non-negative powers with ``R + T <= 1``.
* P6  a batched call equals a loop of single points.

Tolerances come from the output dtype: the ``float32`` numbers below (chosen per
invariant, each with a reason) in the float32 job, and ``1e-10`` in the x64 job
where the same drawn values produce ``float64`` outputs.  Expected behaviour is
never copied from the kernel; each test is an independent physical statement.

Shapes are fixed (``n_mat = 4``, ``n_wl = 3``, ``n_ang = 3``) and ``N`` is only
parametrized, so Hypothesis never triggers a recompile.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from properties.strategies import (
    D_MAX,
    D_MIN,
    F_MAX,
    F_MIN,
    N_ANG,
    N_MAT,
    N_WL,
    WORK_DTYPE,
    angles,
    exit_angle,
    insert_medium,
    make_polarization,
    reverse_stack,
    rt,
    split_layer,
    stacks,
    wavelengths,
)

pytestmark = pytest.mark.property

N_LIST = [1, 2, 5]

# float32 tolerances per invariant (output-dtype rule, guide step 8).  Each
# comment gives the final nightly float32 maximum and the x64 maximum.
P1_F32 = 1e-5  # lossless energy: two rounded powers summed, a few ulp of T
P2_SPLIT_F32 = 1e-5  # float32 phase rounding: max 2.44e-6 f32 / 3.61e-15 x64 (T2 cap)
P2_INSERT_F32 = 2e-6  # insertion adds only a propagation phase: max 1.01e-6 f32 / 1.67e-15 x64
P3_F32 = 1e-6  # s = p at normal incidence: max 0.0 f32 / 0.0 x64, one ulp of R allowed
P4_F32 = 1e-5  # float32 phase rounding: max 2.59e-6 f32 / 5.33e-15 x64 (T2 cap)
P5_F32 = 1e-5  # R+T bound: k=0 is a valid absorbing-strategy draw, so it uses P1's
# rounding scale; measured nightly float32 max 1.19e-6, x64 max 2.00e-15
P6_F32 = 1e-6  # batched vs loop of the same ops: max 0.0 f32 / 0.0 x64 (bit-identical)
F64 = 1e-10  # every invariant in the x64 job (output dtype float64)


def _tol(output, f32_value):
    """Tolerance from the output dtype: float32 per-invariant, float64 = 1e-10."""
    return F64 if np.dtype(np.asarray(output).dtype) == np.float64 else f32_value


def _maxdiff(a, b):
    return float(np.max(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))))


def _py(value):
    """Return a Python ``float`` of a numpy scalar (exact-sum arithmetic)."""
    return float(np.asarray(value).item())


@pytest.mark.parametrize("N", N_LIST)
@given(data=st.data())
def test_p1_lossless_energy(N, data):
    stack = data.draw(stacks(N, lossless=True))
    wl = data.draw(wavelengths())
    th = data.draw(angles())
    R, T = rt(stack, wl, th, make_polarization(False))
    assert _maxdiff(1.0, np.asarray(R) + np.asarray(T)) <= _tol(R, P1_F32)


@pytest.mark.parametrize("N", N_LIST)
@given(data=st.data())
def test_p2_layer_split(N, data):
    # GitHub #44: splitting a layer in two equal-material layers changes nothing.
    stack = data.draw(stacks(N, lossless=False))
    wl = data.draw(wavelengths())
    th = data.draw(angles())
    fraction = data.draw(st.floats(F_MIN, F_MAX, width=32))
    # Split any finite layer; this is a drawn value, not a shape.
    layer = data.draw(st.integers(0, N - 1))

    base, split, d1, d2, d_unsplit = split_layer(stack, layer, fraction)

    # The unsplit thickness is the EXACT sum of d1 and d2 in the working dtype.
    exact = Fraction(_py(d1)) + Fraction(_py(d2))
    if WORK_DTYPE == np.float64:
        assert Fraction(_py(d_unsplit)) == exact
    else:
        ulp = float(np.spacing(np.float32(d_unsplit)))
        assert abs(float(exact) - _py(d_unsplit)) <= 0.5 * ulp
    assert np.all(np.asarray(split.d) > 0)

    for is_p in (False, True):
        pol = make_polarization(is_p)
        Rb, Tb = rt(base, wl, th, pol)
        Rs, Ts = rt(split, wl, th, pol)
        tol = _tol(Rb, P2_SPLIT_F32)
        assert _maxdiff(Rb, Rs) <= tol
        assert _maxdiff(Tb, Ts) <= tol


@pytest.mark.parametrize("N", N_LIST)
@given(data=st.data())
def test_p2_medium_insertion(N, data):
    # GitHub #44: a layer of the incidence/exit medium only adds a propagation phase.
    stack = data.draw(stacks(N, lossless=False))
    wl = data.draw(wavelengths())
    th = data.draw(angles())
    d_added = data.draw(st.floats(D_MIN, D_MAX, width=32))

    for is_p in (False, True):
        pol = make_polarization(is_p)
        R0, T0 = rt(stack, wl, th, pol)
        tol = _tol(R0, P2_INSERT_F32)

        for at_ambient in (True, False):
            extended = insert_medium(stack, d_added, at_ambient=at_ambient)
            R1, T1 = rt(extended, wl, th, pol)
            assert _maxdiff(R0, R1) <= tol
            assert _maxdiff(T0, T1) <= tol


@pytest.mark.parametrize("N", N_LIST)
@given(data=st.data())
def test_p3_normal_incidence_powers(N, data):
    # GitHub #47: no plane of incidence at theta = 0, so the powers match.
    stack = data.draw(stacks(N, lossless=False))
    wl = data.draw(wavelengths())
    theta = np.zeros(N_ANG, dtype=np.float32)
    Rs, Ts = rt(stack, wl, theta, make_polarization(False))
    Rp, Tp = rt(stack, wl, theta, make_polarization(True))
    assert _maxdiff(Rs, Rp) <= _tol(Rs, P3_F32)
    assert _maxdiff(Ts, Tp) <= _tol(Ts, P3_F32)


@pytest.mark.parametrize("N", N_LIST)
@given(data=st.data())
def test_p4_reciprocity(N, data):
    # Absorbing interior layers are allowed; ambient (air) and exit are lossless.
    stack = data.draw(stacks(N, lossless=False))
    wl = data.draw(wavelengths())
    th = data.draw(angles())

    reversed_stack = reverse_stack(stack)
    n_exit = stack.n[stack.idx[-1]]  # forward exit medium becomes reversed incidence medium
    th_out = exit_angle(th, n_exit)

    for is_p in (False, True):
        pol = make_polarization(is_p)
        _, T_forward = rt(stack, wl, th, pol)
        _, T_reversed = rt(reversed_stack, wl, th_out, pol)
        assert _maxdiff(T_forward, T_reversed) <= _tol(T_forward, P4_F32)


@pytest.mark.parametrize("N", N_LIST)
@given(data=st.data())
def test_p5_bounds_finite(N, data):
    stack = data.draw(stacks(N, lossless=False))
    wl = data.draw(wavelengths())
    th = data.draw(angles())
    for is_p in (False, True):
        R, T = rt(stack, wl, th, make_polarization(is_p))
        R = np.asarray(R)
        T = np.asarray(T)
        assert np.all(np.isfinite(R)) and np.all(np.isfinite(T))
        assert np.all(R >= 0.0) and np.all(T >= 0.0)
        assert np.all(R + T <= 1.0 + _tol(R, P5_F32))


@pytest.mark.parametrize("N", N_LIST)
@given(data=st.data())
def test_p6_batched_equals_loop(N, data):
    stack = data.draw(stacks(N, lossless=False))
    wl = data.draw(wavelengths())
    th = data.draw(angles())

    pol = make_polarization(False)
    R_batch, T_batch = rt(stack, wl, th, pol)
    R_batch = np.asarray(R_batch)
    T_batch = np.asarray(T_batch)

    R_loop = np.empty_like(R_batch)
    T_loop = np.empty_like(T_batch)
    for i in range(N_ANG):
        for j in range(N_WL):
            R_one, T_one = rt(
                stack,
                np.asarray([wl[j]], dtype=np.float32),
                np.asarray([th[i]], dtype=np.float32),
                pol,
            )
            R_loop[i, j] = np.asarray(R_one)[0, 0]
            T_loop[i, j] = np.asarray(T_one)[0, 0]

    tol = _tol(R_batch, P6_F32)
    assert _maxdiff(R_batch, R_loop) <= tol
    assert _maxdiff(T_batch, T_loop) <= tol


@settings(max_examples=20)
@given(data=st.data())
def test_strategy_bounds_and_shapes(data):
    # Meta-test: the strategies stay inside the SOFT-04 ranges with fixed shapes.
    for N in N_LIST:
        stack = data.draw(stacks(N, lossless=False))
        wl = data.draw(wavelengths())
        th = data.draw(angles())

        assert stack.n.shape == (N_MAT,)
        assert stack.k.shape == (N_MAT,)
        assert np.all(stack.n >= 1.0) and np.all(stack.n <= 4.0)
        assert stack.n[0] == np.float32(1.0)
        assert stack.k[0] == 0.0 and stack.k[1] == 0.0
        assert np.all(stack.k >= 0.0) and np.all(stack.k <= 0.5)
        assert stack.idx.shape == (N + 2,)
        assert stack.idx[0] == 0 and stack.idx[-1] == 1
        assert np.all((stack.idx[1:-1] >= 2) & (stack.idx[1:-1] <= 3))
        assert stack.d.shape == (N,)
        assert np.all(stack.d >= np.float32(5e-9))
        assert np.all(stack.d <= np.float32(8e-7))
        assert wl.shape == (N_WL,)
        assert np.all((wl >= np.float32(4e-7)) & (wl <= np.float32(7e-7)))
        assert th.shape == (N_ANG,)
        assert np.all((th >= 0.0) & (th <= np.float32(1.2)))
