"""Tests on the frozen TEST-05 reference data.

- the float64 oracle reproduces every frozen case (1e-12 relative, 1e-30 absolute);
- high-condition points (near grazing / 89.9 deg) match to 1e-9 relative;
- ``refs_v1.npz`` stays under 3 MB, its hashes and provenance are intact;
- ``tmmax`` float32 (D1 T2) and x64 (1e-12 relative) match the references;
- open known-bug cases get their strict xfail from ``known_bugs.py`` (TEST-04).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from _contract import x64_enabled
from known_bugs import KNOWN_BUGS, known_bug
from oracle.smatrix_np import rt_oracle

import tmmax
from reference.cases_oracle import CASES_BY_ID, description, family
from reference.refs import (
    ATOL,
    NPZ_PATH,
    RTOL,
    assert_close,
    load_provenance,
    load_refs,
    sha256_file,
)
from reference.registry import (
    LEGACY_X64_SKIP,
    assert_matches,
    assert_same_nk,
    run_case,
)

ROOT = Path(__file__).resolve().parents[2]

KNOWN_BUG_IDS = (
    "oracle_grazing_near_s",
    "oracle_grazing_near_p",
    "oracle_scalar_pol_s",
)
GE50_IR_IDS = ("oracle_ge50_ir_s", "oracle_ge50_ir_p")
_SPECIAL_IDS = set(KNOWN_BUG_IDS) | set(GE50_IR_IDS)
_GENERAL_IDS = tuple(sorted(cid for cid in load_refs() if cid not in _SPECIAL_IDS))
_HIGH_CONDITION_IDS = tuple(sorted(cid for cid, ref in load_refs().items() if ref.tag_mask("high_condition").any()))
HIGH_CONDITION_RTOL = 1e-9


def _slow_params():
    params = []
    for case_id in _GENERAL_IDS:
        n_layers = CASES_BY_ID[case_id].n_layers
        marks = [pytest.mark.slow] if n_layers > 20 else []
        params.append(pytest.param(case_id, id=case_id, marks=marks))
    return params


def _oracle(ref):
    return rt_oracle(ref.nk, ref.d, ref.wl, ref.theta, ref.pol, ref.incoherent)


@pytest.mark.parametrize("case_id", _GENERAL_IDS)
def test_oracle_matches_frozen_refs(case_id):
    ref = load_refs()[case_id]
    mask = ref.accepted_mask() & ~ref.tag_mask("high_condition")
    R, T = _oracle(ref)
    assert_close(R, ref.R, mask=mask)
    assert_close(T, ref.T, mask=mask)


@pytest.mark.parametrize("case_id", _HIGH_CONDITION_IDS)
def test_oracle_matches_high_condition_points(case_id):
    ref = load_refs()[case_id]
    mask = ref.tag_mask("high_condition")
    R, T = _oracle(ref)
    assert_close(R, ref.R, rtol=HIGH_CONDITION_RTOL, mask=mask)
    assert_close(T, ref.T, rtol=HIGH_CONDITION_RTOL, mask=mask)


@pytest.mark.parametrize("case_id", _GENERAL_IDS)
def test_excluded_points_are_nan(case_id):
    ref = load_refs()[case_id]
    excluded = ref.meta["excluded_points"]
    accepted = ref.accepted_mask()
    assert int(np.count_nonzero(~accepted)) == len(excluded)
    for entry in excluded:
        i, j = entry["point"]
        assert np.isnan(ref.R[i, j]) and np.isnan(ref.T[i, j])


def test_high_condition_points_tagged_and_accepted():
    refs = load_refs()
    for pol in ("s", "p"):
        ref = refs[f"oracle_grazing_near_{pol}"]
        assert ref.tag_mask("high_condition").sum() > 0
        assert not np.any(ref.tag_mask("high_condition") & ~ref.accepted_mask())
    if "oracle_angle_s" in refs:
        ref = refs["oracle_angle_s"]
        assert ref.tag_mask("high_condition").sum() > 0
        assert not np.any(ref.tag_mask("high_condition") & ~ref.accepted_mask())


def test_npz_size_under_3mb():
    provenance = load_provenance()
    limit = provenance["npz_limit_bytes"]
    assert limit == 3_000_000
    size = NPZ_PATH.stat().st_size
    assert size == provenance["npz_size_bytes"]
    assert size < limit


def test_npz_sha256_matches_provenance():
    provenance = load_provenance()
    assert sha256_file(NPZ_PATH) == provenance["npz_sha256"]


def test_source_hashes():
    provenance = load_provenance()
    nk_dir = Path(tmmax.__file__).resolve().parent / "nk_data" / "numpy"
    assert provenance["source_hashes"], "no source hashes recorded"
    for name, digest in provenance["source_hashes"].items():
        assert sha256_file(nk_dir / f"{name}.npy") == digest, name


def test_provenance_schema():
    provenance = load_provenance()
    for key in (
        "schema_version",
        "created",
        "git_head",
        "dirty",
        "nk_mode",
        "versions",
        "tolerance",
        "source_hashes",
        "npz_sha256",
        "cases",
    ):
        assert key in provenance, key
    assert provenance["nk_mode"] == "x64"
    assert provenance["dirty"] is False
    assert provenance["tolerance"]["rtol"] == RTOL
    assert provenance["tolerance"]["atol"] == ATOL
    for name in ("tmm", "PyMoosh", "mpmath", "jax"):
        assert provenance["versions"][name], name
    for meta in provenance["cases"].values():
        assert "nk_f32_max_abs_diff_from_x64" in meta
        assert meta["nk_mode"] == "x64"


def test_descriptions_match_families():
    cases = load_provenance()["cases"]
    for case_id, meta in cases.items():
        assert meta["description"] == description(case_id), case_id
        assert meta["description"] != "TEST-05 oracle reference case", case_id
        assert family(case_id) is not None, case_id


def test_cases_import_without_generator():
    """Importing the test modules must not pull in the generator, PyMoosh or mpmath."""
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(ROOT)!r}); "
        f"sys.path.insert(0, {str(ROOT / 'tests')!r}); "
        "import reference.test_vs_refs, oracle.test_oracle; "
        "bad = [m for m in ('reference.generate', 'PyMoosh', 'mpmath') "
        "if m in sys.modules]; "
        "assert not bad, bad; "
        "print('ok')"
    )
    import subprocess

    result = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


def _tmm_agree(actual, expected, *, rtol=RTOL, atol=ATOL):
    actual = float(actual)
    expected = float(expected)
    if abs(expected) > atol:
        return abs(actual - expected) <= rtol * abs(expected)
    return abs(actual - expected) <= atol


@pytest.mark.slow
@pytest.mark.parametrize("case_id", _GENERAL_IDS)
def test_frozen_refs_match_live_tmm(case_id):
    tmm = pytest.importorskip("tmm")
    ref = load_refs()[case_id]
    d_list = [np.inf, *ref.d, np.inf]
    coherency = None if ref.incoherent is None else ["i"] + ["i" if flag else "c" for flag in ref.incoherent] + ["i"]
    high = ref.tag_mask("high_condition")
    for j, wl in enumerate(ref.wl):
        n_list = [complex(x) for x in ref.nk[:, j]]
        for i, theta in enumerate(ref.theta):
            if not np.isfinite(ref.R[i, j]) or high[i, j]:
                continue
            if coherency is None:
                out = tmm.coh_tmm(ref.pol, n_list, d_list, float(theta), float(wl))
            else:
                out = tmm.inc_tmm(ref.pol, n_list, d_list, coherency, float(theta), float(wl))
            assert _tmm_agree(out["R"], ref.R[i, j]), (case_id, i, j, "R")
            if ref.tags.get(f"{i}_{j}") == "analytic":
                assert abs(out["T"]) <= 1e-14, (case_id, i, j, "analytic T")
            else:
                assert _tmm_agree(out["T"], ref.T[i, j]), (case_id, i, j, "T")


CLAMPED_T_FLOOR = 1e-28


def _assert_vs_ref(case, ref, R, T, mask):
    """Compare tmmax with the frozen reference over ``mask``, per point class.

    - float32: normal and clamped points use ``assert_matches`` (D1 T2).
      High-condition points stay out of the float32 comparison.
    - x64: normal points at 1e-12 relative; high-condition points at the same
      1e-9 relative bar tmm/PyMoosh/oracle meet; at clamped points R at 1e-12
      and T only bounded by FIX-04's ``_clamp_opacity`` floor (<= 1e-28).
    """
    R = np.asarray(R)
    T = np.asarray(T)
    high = ref.tag_mask("high_condition") & mask
    clamped = ref.tag_mask("clamped") & mask
    general = mask & ~high & ~clamped
    if x64_enabled():
        if np.any(general):
            assert_close(R[general], ref.R[general])
            assert_close(T[general], ref.T[general])
        if np.any(high):
            assert_close(R[high], ref.R[high], rtol=HIGH_CONDITION_RTOL)
            assert_close(T[high], ref.T[high], rtol=HIGH_CONDITION_RTOL)
        if np.any(clamped):
            assert_close(R[clamped], ref.R[clamped])
            # T at a clamped point is the FIX-04 _clamp_opacity floor (~exp(-70));
            # only bound it, never compare it relatively.
            tc = T[clamped]
            assert np.all(np.isfinite(tc)), "clamped T is not finite"
            assert np.all(tc >= 0.0), "clamped T is negative"
            assert np.all(tc <= CLAMPED_T_FLOOR), "clamped T above the clamp floor"
    else:
        compare = general | clamped
        if np.any(compare):
            assert_matches(case, R[compare], ref.R[compare], is_T=False)
            assert_matches(case, T[compare], ref.T[compare], is_T=True)


@pytest.mark.parametrize("case_id", _slow_params())
def test_tmmax_vs_refs(case_id):
    case = CASES_BY_ID[case_id]
    ref = load_refs()[case_id]
    mask = ref.accepted_mask()
    assert_same_nk(case, ref.nk.T)
    R, T = run_case(case)
    _assert_vs_ref(case, ref, R, T, mask)


@pytest.mark.parametrize("polarization", ["s", "p"])
@pytest.mark.xfail(
    condition=not x64_enabled(),
    strict=True,
    reason=KNOWN_BUGS["thick_layer_f32_phase"].reason,
)
def test_tmmax_ge50_transparent(polarization):
    # float32 thick transparent layer: phase error exceeds T2 (known bug). In
    # x64 it must run and pass at 1e-12 relative.
    case_id = f"oracle_ge50_ir_{polarization}"
    case = CASES_BY_ID[case_id]
    ref = load_refs()[case_id]
    mask = ref.accepted_mask()
    assert_same_nk(case, ref.nk.T)
    R, T = run_case(case)
    _assert_vs_ref(case, ref, R, T, mask)


@pytest.mark.parametrize("polarization", ["s", "p"])
@known_bug("grazing_near_precision")
@LEGACY_X64_SKIP
def test_tmmax_known_bug_grazing(polarization):
    case_id = f"oracle_grazing_near_{polarization}"
    case = CASES_BY_ID[case_id]
    ref = load_refs()[case_id]
    mask = ref.accepted_mask()
    assert_same_nk(case, ref.nk.T)
    R, T = run_case(case)
    R = np.asarray(R)
    T = np.asarray(T)
    if x64_enabled():
        # The known-bug test stays on the tight 1e-12 bar in x64 so it keeps
        # failing (strict xfail) until TEST-09 fixes the precision.
        assert_close(R[mask], ref.R[mask], rtol=RTOL)
        assert_close(T[mask], ref.T[mask], rtol=RTOL)
    else:
        # The float32 legacy arcsin precision is the known bug under test.
        assert_matches(case, R[mask], ref.R[mask], is_T=False)
        assert_matches(case, T[mask], ref.T[mask], is_T=True)


@known_bug("scalar_pol_nan")
@LEGACY_X64_SKIP
def test_tmmax_known_bug_scalar_pol():
    import jax.numpy as jnp

    from reference.registry import case_data
    from tmmax.tmm import vectorized_coh_tmm

    case_id = "oracle_scalar_pol_s"
    case = CASES_BY_ID[case_id]
    ref = load_refs()[case_id]
    assert_same_nk(case, ref.nk.T)
    data, distribution = case_data(case)
    R, T = vectorized_coh_tmm(
        data,
        distribution,
        jnp.asarray(case.stack.thickness_m),
        jnp.asarray(case.wavelengths_m),
        jnp.asarray(case.angles_rad),
        jnp.array(False),
    )
    R = np.asarray(R)
    T = np.asarray(T)
    assert np.all(np.isfinite(R)) and np.all(np.isfinite(T))
    _assert_vs_ref(case, ref, R, T, np.ones(ref.R.shape, dtype=bool))
