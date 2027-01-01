"""Tests of the tolerance-tier helpers in ``tests/_contract.py``."""

from pathlib import Path

import numpy as np
import pytest
from _contract import (
    MANIFEST_PATH,
    assert_golden,
    assert_grad_fd,
    assert_t3,
    assert_tier,
    content_hash,
    load_case,
    load_manifest,
    same_platform,
    t2_atol,
)


def _array(value, dtype=np.float32):
    return np.array(value, dtype=dtype)


def test_t2_atol_bands():
    assert t2_atol(0) == 1e-5
    assert t2_atol(10) == 1e-5
    assert t2_atol(11) == 1e-4
    assert t2_atol(100) == 1e-4
    assert t2_atol(101) == 3e-4
    assert t2_atol(1000) == 3e-4
    with pytest.raises(ValueError):
        t2_atol(1001)


@pytest.mark.parametrize("n_layers", [10, 100, 1000])
def test_boundary_just_inside_passes(n_layers):
    atol = t2_atol(n_layers)
    expected = _array([0.5])
    assert_tier(expected + 0.9 * atol, expected, tier="T2", n_layers=n_layers)


@pytest.mark.parametrize("n_layers", [10, 100, 1000])
def test_boundary_just_outside_fails(n_layers):
    atol = t2_atol(n_layers)
    expected = _array([0.5])
    with pytest.raises(AssertionError):
        assert_tier(expected + 1.1 * atol, expected, tier="T2", n_layers=n_layers)


def test_integers_differing_by_one_always_fail():
    expected = np.array([0, 1, 2], dtype=np.int32)
    with pytest.raises(AssertionError):
        assert_tier(expected + np.array([1, 0, 0], dtype=np.int32), expected, tier="T1", n_layers=1)
    with pytest.raises(AssertionError):
        assert_tier(expected + np.array([1, 0, 0], dtype=np.int32), expected, tier="T2", n_layers=1)


def test_bool_difference_fails():
    expected = np.array([True, False])
    with pytest.raises(AssertionError):
        assert_tier(np.array([True, True]), expected, tier="T1", n_layers=1)


def test_nan_vs_nan_passes_t1():
    expected = _array([1.0, np.nan, 0.2])
    actual = expected.copy()
    assert_tier(actual, expected, tier="T1", n_layers=1)


def test_nan_moved_fails_t1():
    expected = _array([1.0, np.nan, 0.2])
    actual = _array([1.0, 0.2, np.nan])
    with pytest.raises(AssertionError):
        assert_tier(actual, expected, tier="T1", n_layers=1)


def test_dtype_change_fails():
    expected = _array([0.5], dtype=np.float32)
    actual = _array([0.5], dtype=np.float64)
    with pytest.raises(AssertionError):
        assert_tier(actual, expected, tier="T1", n_layers=1)


def test_t2_relative_tier_for_small_t():
    expected = _array([1e-10], dtype=np.float32)
    inside = expected * np.float32(1.0 + 0.9e-3)
    assert_tier(inside, expected, tier="T2", n_layers=10, is_T=True)
    outside = expected * np.float32(1.0 + 1.1e-3)
    with pytest.raises(AssertionError):
        assert_tier(outside, expected, tier="T2", n_layers=10, is_T=True)


def test_t3_accepts_and_rejects():
    assert_t3(1.4 * 1e-3, 1e-3)
    with pytest.raises(AssertionError):
        assert_t3(1.6 * 1e-3, 1e-3)


def test_content_hash_is_order_independent_and_seed_independent():
    first = {"b": np.array([2.0], dtype=np.float32), "a": np.array([1.0], dtype=np.float32)}
    second = {"a": np.array([1.0], dtype=np.float32), "b": np.array([2.0], dtype=np.float32)}
    assert content_hash(first) == content_hash(second)


def test_content_hash_detects_a_changed_value():
    base = {"a": np.array([1.0], dtype=np.float32)}
    changed = {"a": np.array([1.0001], dtype=np.float32)}
    assert content_hash(base) != content_hash(changed)


def test_content_hash_distinguishes_dtype():
    base = {"a": np.array([1.0], dtype=np.float32)}
    other = {"a": np.array([1.0], dtype=np.float64)}
    assert content_hash(base) != content_hash(other)


def test_same_platform_on_recorded_manifest():
    if not MANIFEST_PATH.exists():
        pytest.skip("TEST-01 golden data is not recorded yet")
    manifest = load_manifest()
    assert isinstance(same_platform(manifest), bool)


def _quadratic(x):
    return (x * x).sum()


def test_grad_fd_helper_accepts_a_correct_gradient():
    x = np.array([1.0, 2.0], dtype=np.float32)
    assert_grad_fd(_quadratic, x)


def test_golden_teeth_perturbation_at_1_1_atol_fails():
    """A 1.1x-tolerance change of a real case must fail ``assert_golden``."""
    if not MANIFEST_PATH.exists():
        pytest.skip("TEST-01 golden data is not recorded yet")
    manifest = load_manifest()
    case_id = next(cid for cid, meta in manifest["cases"].items() if meta.get("status") == "ok")
    meta = manifest["cases"][case_id]
    frozen = load_case(case_id)
    key = "R" if "R" in frozen else next(iter(frozen))
    outputs = dict(frozen)
    perturbed = np.array(frozen[key], dtype=frozen[key].dtype)
    if not np.issubdtype(perturbed.dtype, np.floating):
        pytest.skip("first ok case has no floating output to perturb")
    perturbed.reshape(-1)[0] += np.float32(1.1 * t2_atol(int(meta.get("n_layers", 1))))
    outputs[key] = perturbed

    if not same_platform(manifest):
        pytest.skip("T1 teeth check needs the recording platform")
    with pytest.raises(AssertionError):
        assert_golden(case_id, outputs, manifest=manifest)


def test_known_bugs_table_is_complete():
    from known_bugs import KNOWN_BUGS

    expected = {
        "tir_exit",
        "grazing_90",
        "grazing_near_precision",
        "angle_grad_branch_cut",
        "incoh_absorbing",
        "thick_absorber_nan",
        "deep_stack_nan",
        "x64_crash",
        "scalar_pol_nan",
        "thick_layer_f32_phase",
        "tir_f32_precision",
    }
    assert set(KNOWN_BUGS) == expected
    for bug_id, bug in KNOWN_BUGS.items():
        assert bug.fix, bug_id
        assert bug.reason, bug_id
        assert bug.where, bug_id
        assert bug.fix.split("-")[0] in {"FIX", "PERF", "TEST", "CORE"}, bug_id


def test_known_bug_decorator_is_strict_xfail_and_respects_condition():
    from known_bugs import KNOWN_BUGS, known_bug

    decorator = known_bug("angle_grad_branch_cut")
    assert decorator.mark.name == "xfail"
    assert decorator.mark.kwargs["strict"] is True

    assert known_bug("angle_grad_branch_cut", condition=False)(lambda: None).__name__ == "<lambda>"
    assert KNOWN_BUGS["x64_crash"].raises is TypeError


def test_content_hash_of_a_stored_case_is_stable_across_hash_seeds():
    if not MANIFEST_PATH.exists():
        pytest.skip("TEST-01 golden data is not recorded yet")
    import os
    import subprocess
    import sys

    code = "from _contract import content_hash, load_case;print(content_hash(load_case('L_material_distribution_to_set')))"
    tests_dir = Path(__file__).resolve().parent
    hashes = []
    for seed in ("0", "4242"):
        environment = dict(os.environ)
        environment["PYTHONHASHSEED"] = seed
        environment["PYTHONPATH"] = str(tests_dir) + os.pathsep + environment.get("PYTHONPATH", "")
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env=environment,
            check=True,
        )
        hashes.append(result.stdout.strip())
    assert hashes[0] == hashes[1]


def test_known_bug_only_xfails_the_named_exception(tmp_path):
    import os
    import subprocess
    import sys
    import textwrap

    tests_dir = Path(__file__).resolve().parent
    probe = textwrap.dedent(
        """
        from known_bugs import known_bug

        @known_bug("angle_grad_branch_cut")
        def test_wrong_exception_type():
            raise KeyError("boom")

        @known_bug("angle_grad_branch_cut")
        def test_assertion_failure():
            assert False
        """
    )
    path = tmp_path / "test_probe.py"
    path.write_text(probe, encoding="utf-8")
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(tests_dir) + os.pathsep + environment.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", str(path), "-q", "-o", "addopts=", "-p", "no:cacheprovider"],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        env=environment,
    )
    output = result.stdout + result.stderr
    assert "1 failed" in output, output
    assert "1 xfailed" in output, output
