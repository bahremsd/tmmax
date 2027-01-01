"""Cross-code tests: tmmax against frozen Byrnes ``tmm`` 0.2.0 references.

Before comparing R and T, each test checks that the live ``nk`` equals the nk
stored with the reference, so a mismatch in the material data cannot be hidden
by a solver comparison. In the float32 run the stored nk is reproduced to
float32 rounding; after FIX-01 the data are regenerated under ``JAX_ENABLE_X64=1``
and the check tightens to ``1e-15``.
"""

from __future__ import annotations

import numpy as np
import pytest

from reference import cases_core  # noqa: F401  (populates REGISTRY)
from reference.registry import (
    LEGACY_X64_SKIP,
    REGISTRY,
    assert_matches,
    assert_same_nk,
    load_reference,
    run_case,
)

tmm = pytest.importorskip("tmm")

pytestmark = LEGACY_X64_SKIP

#: Every stored cross-code file (bug cases are compared in test_known_bugs.py).
_ALL_CROSS_IDS = tuple(case_id for case_id, case in REGISTRY.items() if case.kind == "cross_code")
_CROSS_IDS = tuple(case_id for case_id in _ALL_CROSS_IDS if REGISTRY[case_id].bug is None)


@pytest.mark.parametrize("case_id", _CROSS_IDS)
def test_matches_byrnes(case_id):
    case = REGISTRY[case_id]
    stored, provenance = load_reference(case_id)
    assert provenance["case_id"] == case_id
    assert provenance["code"] == "tmm 0.2.0"
    assert provenance["dtype"] == "float64"

    assert_same_nk(case, stored["nk"])
    R, T = run_case(case)
    assert_matches(case, R, stored["R"], is_T=False)
    assert_matches(case, T, stored["T"], is_T=True)


@pytest.mark.slow
@pytest.mark.parametrize("case_id", _ALL_CROSS_IDS)
def test_stored_reference_matches_live_byrnes(case_id):
    case = REGISTRY[case_id]
    stored, _ = load_reference(case_id)
    thickness = [np.inf, *case.stack.thickness_m, np.inf]
    flags = case.stack.incoherent
    coherency = None if flags is None else ["i"] + ["i" if flag else "c" for flag in flags] + ["i"]
    nk = np.asarray(stored["nk"], dtype=np.complex128)
    for j, wavelength in enumerate(case.wavelengths_m):
        n_list = list(nk[j])
        for i, angle in enumerate(case.angles_rad):
            if coherency is None:
                result = tmm.coh_tmm(case.polarization, n_list, thickness, angle, wavelength)
            else:
                result = tmm.inc_tmm(case.polarization, n_list, thickness, coherency, angle, wavelength)
            np.testing.assert_allclose(stored["R"][i, j], result["R"], rtol=0.0, atol=1e-14)
            np.testing.assert_allclose(stored["T"][i, j], result["T"], rtol=0.0, atol=1e-14)
