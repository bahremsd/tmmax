"""Ports of Byrnes ``tests.py`` (R/T parts) and ``examples.py`` (COMPAT-01).

Expected values are frozen Byrnes ``tmm`` 0.2.0 float64 outputs from
``tests/compat/data/compat_refs.json``.  Cases that need complex incidence or
phase-2 outputs are not ported here; they are in ``test_byrnes_phase2.py``.
"""

from __future__ import annotations

import pytest

import tmmax.compat.tmm as ct
from compat import _refs as refs

pytestmark = pytest.mark.reference


@pytest.mark.parametrize("case_id", ["basic_s", "basic_p"])
def test_basic_test_matches_byrnes(case_id):
    # Source: Byrnes tests.basic_test, R/T parts, float64.
    spec = refs.group("coherent_ported")[case_id]
    refs.assert_rt(refs.call(ct, spec), spec)


@pytest.mark.parametrize(
    "case_id",
    [
        "incoherent_case1_s",
        "incoherent_case1_p",
        "incoherent_lossless_s",
        "layout_01_s",
        "layout_10_s",
        *[f"incoherent_case5_{lam}_{pol}" for pol in ("s", "p") for lam in ("40", "45", "50")],
    ],
)
def test_incoherent_test_matches_byrnes(case_id):
    # Source: Byrnes tests.incoherent_test real-n0 cases, float64. The last
    # block (L337-357) has n0 = 1+0.0j (real) and is ported for R/T.
    spec = refs.group("incoherent_ported")[case_id]
    refs.assert_rt(refs.call(ct, spec), spec)


@pytest.mark.parametrize("case_id", ["rt_s", "rt_p"])
def test_RT_test_matches_byrnes(case_id):
    # Source: Byrnes tests.RT_test via a single-interface coh_tmm (2-element
    # stack) and Byrnes interface_R/interface_T, float64.
    spec = refs.group("coherent_ported")[case_id]
    tol = refs.tolerance()
    result = refs.call(ct, spec)
    refs.assert_rt(result, spec, tol=tol)
    assert abs(spec["R"] - spec["interface_R"]) <= tol
    assert abs(spec["T"] - spec["interface_T"]) <= tol


@pytest.mark.parametrize("case_id", ["coh_overflow_s"])
def test_coh_overflow_matches_byrnes(case_id):
    # Source: Byrnes tests.coh_overflow_test, float64.
    spec = refs.group("coherent_ported")[case_id]
    refs.assert_rt(refs.call(ct, spec), spec)


@pytest.mark.parametrize("case_id", ["inc_overflow_s"])
def test_inc_overflow_matches_byrnes(case_id):
    # Source: Byrnes tests.inc_overflow_test, float64 (FIX-04 merged).
    spec = refs.group("incoherent_ported")[case_id]
    refs.assert_rt(refs.call(ct, spec), spec)


@pytest.mark.parametrize("case_id", refs.ids("examples"))
def test_examples_samples_match_byrnes(case_id):
    # Source: Byrnes examples.sample1-6 stacks, replayed through coh_tmm or
    # unpolarized_RT in float64 (R/T only).
    spec = refs.group("examples")[case_id]
    refs.assert_rt(refs.call(ct, spec), spec)
