"""Tests for the material-data validator and the provenance records (MAT-01).

The data is located through the installed package (``importlib.resources`` and
``tmmax.__file__``), so the wheel job runs the same tests from outside the
repository.  Every write goes to ``tmp_path`` (TEST-03); the packaged
``tmmax/nk_data`` folder is never modified.
"""

from __future__ import annotations

import collections
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from importlib import resources
from pathlib import Path

import numpy as np
import pytest

import tmmax
from tmmax.materials.validate import (
    K_NOISE_FLOOR,
    DataIssue,
    check_library_dir,
    load_provenance,
    validate_table,
)

NK_DATA = resources.files("tmmax").joinpath("nk_data")
PACKAGE_NK_DATA = Path(tmmax.__file__).resolve().parent / "nk_data"
NAMES = sorted(entry.name[: -len(".npy")] for entry in NK_DATA.joinpath("numpy").iterdir() if entry.name.endswith(".npy"))
SNAPSHOT = Path(__file__).resolve().parent / "data" / "expected_material_issues.json"
REPO_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_KEYS = {
    "source",
    "doi",
    "url",
    "licence",
    "method",
    "table_range_um",
    "n_points",
    "dtype",
    "temperature_K",
    "sha256_npy",
    "flags",
    "extended_from_um",
    "accepted_jumps",
    "notes",
}


# ---------------------------------------------------------------------------
# The module stays importable without JAX (guide section 11)
# ---------------------------------------------------------------------------


def test_validate_module_imports_without_jax():
    code = "import sys, tmmax.materials.validate\nprint('jax' in sys.modules, 'pandas' in sys.modules, 'matplotlib' in sys.modules)\n"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO_ROOT)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False False False"


# ---------------------------------------------------------------------------
# Synthetic bad tables: each case names exactly the check it must produce
# ---------------------------------------------------------------------------


def _checks(issues):
    return {issue.check for issue in issues}


def test_synthetic_issue_unsorted():
    issues = validate_table([1.0, 1.2, 1.1], [1.5, 1.6, 1.7], [0.0, 0.0, 0.0], name="x")
    assert "wl_not_increasing" in _checks(issues)
    assert {i.severity for i in issues if i.check == "wl_not_increasing"} == {"error"}


def test_synthetic_issue_duplicate():
    issues = validate_table([1.0, 1.1, 1.1], [1.5, 1.6, 1.7], [0.0, 0.0, 0.0], name="x")
    assert "wl_not_increasing" in _checks(issues)


def test_synthetic_issue_nan():
    issues = validate_table([1.0, 1.1], [1.5, np.nan], [0.0, 0.0], name="x")
    assert "non_finite" in _checks(issues)


def test_synthetic_issue_n_zero():
    issues = validate_table([1.0, 1.1], [0.0, 1.6], [0.0, 0.0], name="x")
    assert "n_not_positive" in _checks(issues)


def test_synthetic_issue_k_negative():
    issues = validate_table([1.0, 1.1], [1.5, 1.6], [-1e-3, 0.0], name="x")
    negative = [i for i in issues if i.check == "k_negative"]
    assert [i.severity for i in negative] == ["error"]


def test_synthetic_issue_k_noise_info():
    issues = validate_table([1.0, 1.1], [1.5, 1.6], [-1e-15, 0.0], name="x")
    negative = [i for i in issues if i.check == "k_negative"]
    assert [i.severity for i in negative] == ["info"]


def test_synthetic_issue_allow_gain_has_no_error():
    issues = validate_table([1.0, 1.1], [1.5, 1.6], [-1e-3, 0.0], name="x", allow_gain=True)
    assert not any(i.check == "k_negative" and i.severity == "error" for i in issues)


def test_synthetic_issue_jump_30pct():
    issues = validate_table([1.0, 1.1], [1.5, 1.95], [0.0, 0.0], name="x")
    jumps = [i for i in issues if i.check == "jump"]
    assert len(jumps) == 1
    assert jumps[0].severity == "warning"
    assert "rule dn/n" in jumps[0].detail
    assert "1" in jumps[0].detail and "1.1" in jumps[0].detail


def test_synthetic_issue_jump_dlog():
    # k 1e-3 -> 1e-5 is two decades, so the dlog rule fires.
    issues = validate_table([1.0, 1.1], [1.5, 1.5], [1e-3, 1e-5], name="x")
    jumps = [i for i in issues if i.check == "jump"]
    assert len(jumps) == 1
    assert "rule dlog10k" in jumps[0].detail


def test_synthetic_issue_jump_dlog_below_noise_floor():
    # k 1e-15 -> 1e-20 is five decades, but both are below K_NOISE_FLOOR.
    issues = validate_table([1.0, 1.1], [1.5, 1.5], [1e-15, 1e-20], name="x")
    assert not any(i.check == "jump" for i in issues)
    assert K_NOISE_FLOOR == 1e-12


def test_synthetic_issue_jump_k_zero_on_one_side():
    # A pair with k == 0 on one side is skipped by the dlog rule.
    issues = validate_table([1.0, 1.1], [1.5, 1.5], [0.0, 1e-3], name="x")
    assert not any(i.check == "jump" for i in issues)


def test_synthetic_issue_wavelengths_metres():
    # 5e-7 um is a wavelength in metres.
    issues = validate_table([5e-7, 6e-7], [1.5, 1.6], [0.0, 0.0], name="x")
    assert "wl_range_suspicious" in _checks(issues)


def test_synthetic_issue_wavelengths_nm():
    # Above 1e4 um in nm terms (20000 nm) the rule fires; see the next test.
    issues = validate_table([20000.0, 21000.0], [1.5, 1.6], [0.0, 0.0], name="x")
    assert "wl_range_suspicious" in _checks(issues)


def test_nm_below_10000_not_detected():
    # Documented limit: a table in nm below 10000 nm is not detected.
    issues = validate_table([550.0, 560.0], [1.5, 1.6], [0.0, 0.0], name="x")
    assert "wl_range_suspicious" not in _checks(issues)


def test_synthetic_issue_range_mismatch():
    meta = {"table_range_um": [1.0, 1.2]}
    issues = validate_table([1.0, 1.1], [1.5, 1.6], [0.0, 0.0], name="x", meta=meta)
    assert "range_mismatch" in _checks(issues)


def test_synthetic_issue_matching_range_is_exact():
    meta = {"table_range_um": [1.0, 1.1]}
    issues = validate_table([1.0, 1.1], [1.5, 1.6], [0.0, 0.0], name="x", meta=meta)
    assert "range_mismatch" not in _checks(issues)


def test_accepted_jump_is_suppressed():
    meta = {"accepted_jumps": [{"from_um": 0.9, "to_um": 1.2, "reason": "band"}]}
    issues = validate_table([1.0, 1.1], [1.5, 1.95], [0.0, 0.0], name="x", meta=meta)
    jumps = [i for i in issues if i.check == "jump"]
    assert len(jumps) == 1
    assert jumps[0].severity == "info"
    assert "accepted: band" in jumps[0].detail


def test_partly_accepted_jump_stays_warning():
    meta = {"accepted_jumps": [{"from_um": 0.95, "to_um": 1.05, "reason": "band"}]}
    issues = validate_table([1.0, 1.1], [1.5, 1.95], [0.0, 0.0], name="x", meta=meta)
    jumps = [i for i in issues if i.check == "jump"]
    assert [i.severity for i in jumps] == ["warning"]


# ---------------------------------------------------------------------------
# The 35 bundled files
# ---------------------------------------------------------------------------


def _load(name):
    table = np.load(NK_DATA.joinpath("numpy", f"{name}.npy"))
    return table[0], table[1], table[2]


@pytest.mark.parametrize("name", NAMES, ids=NAMES)
def test_file_has_no_error(name):
    wavelength, n, k = _load(name)
    record = load_provenance()[name]
    issues = validate_table(wavelength, n, k, name=name, meta=record)
    assert not [i for i in issues if i.severity == "error"], issues


@pytest.mark.parametrize("name", NAMES, ids=NAMES)
def test_csv_numpy_allclose(name):
    table = np.load(NK_DATA.joinpath("numpy", f"{name}.npy"))
    rows = list(csv.reader(NK_DATA.joinpath("csv", f"{name}.csv").read_text(encoding="utf-8").splitlines()))
    values = np.asarray([[float(cell) for cell in row] for row in rows[1:]], dtype=float)
    assert np.allclose(values, table.T, rtol=1e-6, atol=0)


def test_provenance_has_one_record_per_material():
    records = load_provenance()
    assert sorted(records) == NAMES
    for name, record in records.items():
        assert set(record) == REQUIRED_KEYS, name


def test_every_provenance_record_has_file():
    for name in load_provenance():
        assert NK_DATA.joinpath("numpy", f"{name}.npy").is_file(), name
        assert NK_DATA.joinpath("csv", f"{name}.csv").is_file(), name


@pytest.mark.parametrize("name", NAMES, ids=NAMES)
def test_provenance_sha256_matches_npy(name):
    digest = hashlib.sha256(NK_DATA.joinpath("numpy", f"{name}.npy").read_bytes()).hexdigest()
    assert digest == load_provenance()[name]["sha256_npy"]


def test_provenance_recorded_fields_match_files():
    for name, record in load_provenance().items():
        table = np.load(NK_DATA.joinpath("numpy", f"{name}.npy"))
        assert record["table_range_um"] == [float(table[0, 0]), float(table[0, -1])]
        assert record["n_points"] == int(table.shape[1])
        assert record["dtype"] == table.dtype.name


def test_provenance_flags_and_licences():
    records = load_provenance()
    assert "k_negative_noise" in records["CdS"]["flags"]
    for name in ("Te", "Ge", "Si3N4"):
        assert "extended_beyond_source" in records[name]["flags"], name
        assert records[name]["extended_from_um"] is None, name
    for name in ("Si", "Air", "Kischkat_SiO2"):
        assert records[name]["flags"], name
    assert {record["licence"] for record in records.values()} == {"unknown"}


# ---------------------------------------------------------------------------
# The snapshot: a hand-written multiset of known issues
# ---------------------------------------------------------------------------


def _snapshot():
    return json.loads(SNAPSHOT.read_text(encoding="utf-8"))["issues"]


def _multiset(entries):
    if entries and not isinstance(entries[0], dict):
        return collections.Counter((entry.material, entry.check, entry.severity) for entry in entries)
    return collections.Counter((entry["material"], entry["check"], entry["severity"]) for entry in entries)


def test_expected_issue_snapshot():
    expected = _snapshot()
    actual = check_library_dir(NK_DATA)
    assert _multiset(actual) == _multiset(expected), (
        f"missing={_multiset(expected) - _multiset(actual)} unexpected={_multiset(actual) - _multiset(expected)}"
    )
    assert len(actual) == len(expected) == 8
    for entry in expected:
        if "from_um" not in entry:
            continue
        matches = [
            issue for issue in actual if (issue.material, issue.check, issue.severity) == (entry["material"], entry["check"], entry["severity"])
        ]
        assert len(matches) == 1, entry
        interval = f"{entry['from_um']:.6g} -> {entry['to_um']:.6g} um"
        assert interval in matches[0].detail, (interval, matches[0].detail)


# ---------------------------------------------------------------------------
# Raw files, not the PERF-01 table cache
# ---------------------------------------------------------------------------


def test_check_library_dir_uses_raw_files_not_table_cache(monkeypatch):
    import tmmax._tables

    def boom(*args, **kwargs):
        raise AssertionError("check_library_dir read the PERF-01 table cache")

    monkeypatch.setattr(tmmax._tables, "_load_table", boom)
    issues = check_library_dir(NK_DATA)
    assert not [i for i in issues if i.severity == "error"]


# ---------------------------------------------------------------------------
# Error paths on a private copy (guide section 6 step 3)
# ---------------------------------------------------------------------------


@pytest.fixture
def library_copy(tmp_path):
    destination = tmp_path / "nk_data"
    shutil.copytree(PACKAGE_NK_DATA, destination)
    return destination


def _errors(issues):
    return [issue for issue in issues if issue.severity == "error"]


def test_changed_npy_byte_gives_sha_error(library_copy):
    path = library_copy / "numpy" / "SiO2.npy"
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 0xFF
    path.write_bytes(bytes(raw))
    checks = {issue.check for issue in _errors(check_library_dir(library_copy))}
    assert "sha256_mismatch" in checks


def test_npy_without_record_gives_error(library_copy):
    shutil.copyfile(library_copy / "numpy" / "Si.npy", library_copy / "numpy" / "Extra.npy")
    shutil.copyfile(library_copy / "csv" / "Si.csv", library_copy / "csv" / "Extra.csv")
    checks = {issue.check for issue in _errors(check_library_dir(library_copy))}
    assert "provenance_missing" in checks


def test_record_without_file_gives_error(library_copy):
    provenance_path = library_copy / "provenance.json"
    records = json.loads(provenance_path.read_text(encoding="utf-8"))
    records["Ghost"] = dict(records["Si"])
    provenance_path.write_text(json.dumps(records), encoding="utf-8")
    checks = {issue.check for issue in _errors(check_library_dir(library_copy))}
    assert "orphan_record" in checks


def test_changed_csv_value_gives_mismatch_error(library_copy):
    path = library_copy / "csv" / "SiO2.csv"
    rows = list(csv.reader(path.read_text(encoding="utf-8").splitlines()))
    value = float(rows[1][1])
    rows[1][1] = repr(value * (1.0 + 1e-5))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows(rows)
    checks = {issue.check for issue in _errors(check_library_dir(library_copy))}
    assert "csv_mismatch" in checks


def test_load_provenance_from_directory_and_file(tmp_path):
    bundled = NK_DATA.joinpath("provenance.json").read_text(encoding="utf-8")
    folder = tmp_path / "nk_data"
    folder.mkdir()
    (folder / "provenance.json").write_text(bundled, encoding="utf-8")
    direct = tmp_path / "records.json"
    direct.write_text(bundled, encoding="utf-8")

    expected = load_provenance()
    assert load_provenance(folder) == expected
    assert load_provenance(str(folder)) == expected
    assert load_provenance(direct) == expected
    assert load_provenance(str(direct)) == expected


def test_missing_provenance_gives_errors_not_raise(library_copy):
    (library_copy / "provenance.json").unlink()
    issues = check_library_dir(library_copy)
    missing = [issue for issue in issues if issue.check == "provenance_missing"]
    assert {issue.material for issue in missing} == set(NAMES)
    assert {issue.severity for issue in missing} == {"error"}

    result = _cli(library_copy)
    assert result.returncode == 1
    assert "Traceback" not in result.stderr
    assert "provenance_missing" in result.stdout


def test_unreadable_csv_gives_error_and_continues(library_copy):
    path = library_copy / "csv" / "SiO2.csv"
    rows = list(csv.reader(path.read_text(encoding="utf-8").splitlines()))
    rows[1][1] = "not-a-number"
    with open(path, "w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows(rows)

    issues = check_library_dir(library_copy)
    unreadable = [issue for issue in issues if issue.check == "csv_unreadable"]
    assert [issue.material for issue in unreadable] == ["SiO2"]
    assert unreadable[0].severity == "error"
    checked = {issue.material for issue in issues}
    assert "Te" in checked, "checking stopped at the unreadable csv"

    result = _cli(library_copy)
    assert result.returncode == 1
    assert "Traceback" not in result.stderr
    assert "csv_unreadable" in result.stdout


def _cli(folder):
    return subprocess.run(
        [sys.executable, "-m", "tmmax.materials.validate", str(folder)],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )


def test_cli_exit_codes_and_no_writes(library_copy, tmp_path):
    before = sorted(p.name for p in library_copy.rglob("*"))

    bundled = _cli(NK_DATA)
    assert bundled.returncode == 0, bundled.stderr

    path = library_copy / "numpy" / "SiO2.npy"
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 0xFF
    path.write_bytes(bytes(raw))
    broken = _cli(library_copy)
    assert broken.returncode != 0
    assert "sha256_mismatch" in broken.stdout

    after = sorted(p.name for p in library_copy.rglob("*"))
    assert after == before
    assert not (tmp_path / "provenance.json").exists()


def test_cli_usage_error():
    result = subprocess.run(
        [sys.executable, "-m", "tmmax.materials.validate"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert result.returncode == 2


def test_data_issue_is_a_named_tuple():
    issue = DataIssue("m", "check", "info", "detail")
    assert issue.material == "m" and issue._fields == ("material", "check", "severity", "detail")
