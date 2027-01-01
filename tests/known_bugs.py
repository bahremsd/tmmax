"""Known-wrong regimes shared by the golden and reference test suites.

Each bug maps to the issue that fixes it (FIX-01..FIX-04, PERF-02). A bug with
``fixed_in`` set is treated as fixed: the decorator becomes a no-op and the
case is compared to its independent reference like a normal test.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import pytest


class Bug(NamedTuple):
    fix: str
    reason: str
    where: str
    fixed_in: str | None = None
    raises: type | None = None


KNOWN_BUGS = {
    "tir_exit": Bug(
        fix="FIX-02",
        reason="total-internal-reflection branch is never taken",
        where="angle.py:375-376, angle.py:434-435",
        fixed_in="2.0.0",
    ),
    "grazing_90": Bug(
        fix="FIX-02",
        reason="transmittance is negative at grazing incidence (pi/2)",
        where="angle.py:375-376, angle.py:434-435",
        fixed_in="2.0.0",
    ),
    "grazing_near_precision": Bug(
        fix="TEST-09",
        reason="legacy arcsin precision near grazing (89.94 deg), outside FIX-02 section 7",
        where="angle.py:363, angle.py:424",
    ),
    "thick_layer_f32_phase": Bug(
        fix="TEST-09",
        reason="float32 phase error of a thick transparent layer exceeds T2",
        where="cascaded_matmul.py:104, cascaded_matmul.py:107",
    ),
    "angle_grad_branch_cut": Bug(
        fix="CORE-03",
        reason="JAX complex arcsin derivative on its branch cut above theta_c has the wrong sign in the legacy arcsin path",
        where="angle.py compute_layer_angles_s_pol/_p_pol",
    ),
    "incoh_absorbing": Bug(
        fix="FIX-03",
        reason="incoherent pass factor uses the wrong (off-by-one) layer",
        where="tmm.py:287",
        fixed_in="2.0.0",
    ),
    "thick_absorber_nan": Bug(
        fix="FIX-04",
        reason="exp(+-i*phi) overflows for thick absorbers (Ge 50 um) and returns NaN",
        where="cascaded_matmul.py:104, cascaded_matmul.py:107",
        fixed_in="2.0.0",
    ),
    "deep_stack_nan": Bug(
        fix="FIX-04",
        reason="(HL)^200 stack overflows float32 and returns NaN",
        where="cascaded_matmul.py:104, cascaded_matmul.py:107",
        fixed_in="2.0.0",
    ),
    "x64_crash": Bug(
        fix="FIX-01",
        reason="#48: hard-coded complex64/float32 makes the jit carry dtype-mismatch under x64",
        where="cascaded_matmul.py:155, cascaded_matmul.py:244, data.py:395",
        fixed_in="2.0.0",
        raises=TypeError,
    ),
    "scalar_pol_nan": Bug(
        fix="PERF-02",
        reason="a shape-() polarization matches no jnp.select branch and yields NaN",
        where="angle.py:482",
        fixed_in="2.0.0",
    ),
    "tir_f32_precision": Bug(
        fix="PERF-02",
        reason=(
            "found by PERF-02; no fixing issue assigned; "
            "G11_vec_tir_n6_s float32 R vs Byrnes in TIR: (78,2) 1.22e-5, "
            "(79,2) 1.01e-5, (81,2) 1.41e-5; worst 1.41e-5 > 1e-5"
        ),
        where="tests/golden/cases.py G11_vec_tir_n6_s",
    ),
}


def known_bug(bug_id: str, *, condition: bool = True):
    """Return a strict-xfail marker for ``bug_id`` unless it is already fixed.

    ``condition`` limits the xfail to the runs where the bug exists today
    (``x64_crash`` only fails when x64 is enabled). Once ``fixed_in`` is set the
    decorator is a no-op, so the case runs against its reference like any test.
    """
    if bug_id not in KNOWN_BUGS:
        raise KeyError(f"unknown bug id {bug_id!r}")
    bug = KNOWN_BUGS[bug_id]
    if bug.fixed_in is not None or not condition:

        def _noop(test):
            return test

        return _noop
    raises = bug.raises if bug.raises is not None else AssertionError
    return pytest.mark.xfail(
        strict=True,
        reason=f"{bug.fix}: {bug.reason} ({bug.where})",
        raises=raises,
    )


def x64_crash_condition() -> bool:
    """The x64 crash only reproduces when x64 is enabled."""
    return bool(jax.config.jax_enable_x64)
