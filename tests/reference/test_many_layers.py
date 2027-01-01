"""Deep-mirror accuracy against the float64 oracle, both precisions (TEST-09).

These are the CI subset of the accuracy benchmark (guide section 7).  Two mirrors
are built with the shared ``tests/reference`` harness (``reference.registry``,
the same modules the other reference tests import; the dev-only generator is not
used) and compared with ``tests/oracle/smatrix_np.rt_oracle`` at a pure absolute
bound:

* float32: ``max |R - R_ref|`` and ``max |T - T_ref| <= 3e-4`` (D1 T2, <= 1000 layers)
* x64: ``<= 1e-12`` (D1 x64 against the float64 reference)

Both are ``slow``: the default addopts exclude them, so run with
``-o addopts="" -m slow``.
"""

from __future__ import annotations

import numpy as np
import pytest

from reference.registry import (
    RefCase,
    StackSpec,
    case_nk,
    run_case,
)

QW_TIO2 = 57.2e-9
QW_SIO2 = 94.2e-9
WAVELENGTHS_M = (550e-9,)
ANGLES_RAD = (0.0, 0.7853981633974483)
FLOAT32_ATOL = 3e-4
X64_ATOL = 1e-12


def _mirror_case(n_layers):
    names = ["Air"]
    thickness = []
    for index in range(n_layers):
        names.append("TiO2" if index % 2 == 0 else "SiO2")
        thickness.append(QW_TIO2 if index % 2 == 0 else QW_SIO2)
    names.append("Air")
    return RefCase(
        id=f"many_layers_{n_layers}",
        kind="cross_code",
        stack=StackSpec(tuple(names), tuple(thickness)),
        wavelengths_m=WAVELENGTHS_M,
        angles_rad=ANGLES_RAD,
        polarization="s",
        n_layers=n_layers,
    )


def _oracle(case):
    from oracle.smatrix_np import rt_oracle

    nk = case_nk(case).T
    return rt_oracle(
        nk,
        np.asarray(case.stack.thickness_m, dtype=np.float64),
        np.asarray(case.wavelengths_m, dtype=np.float64),
        np.asarray(case.angles_rad, dtype=np.float64),
        case.polarization,
    )


def _assert_abs(actual, expected, atol, label):
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape, f"{label}: shape changed"
    assert np.all(np.isfinite(actual)), f"{label}: output is not finite"
    worst = float(np.max(np.abs(actual - expected)))
    assert worst <= atol, f"{label}: max |diff| {worst:.3e} > {atol:.1e}"


def _compare(n_layers):
    import jax

    case = _mirror_case(n_layers)
    R, T = run_case(case)
    R_ref, T_ref = _oracle(case)
    if jax.config.jax_enable_x64:
        atol = X64_ATOL
        expected_dtype = np.float64
    else:
        atol = FLOAT32_ATOL
        expected_dtype = np.float32
    assert R.dtype == expected_dtype, f"{n_layers}-layer R dtype {R.dtype} != {expected_dtype}"
    assert T.dtype == expected_dtype, f"{n_layers}-layer T dtype {T.dtype} != {expected_dtype}"
    _assert_abs(R, R_ref, atol, f"{n_layers}-layer R")
    _assert_abs(T, T_ref, atol, f"{n_layers}-layer T")


@pytest.mark.slow
def test_200_layer_mirror_matches_oracle():
    _compare(200)


@pytest.mark.slow
def test_400_layer_mirror_has_no_nan():
    _compare(400)
