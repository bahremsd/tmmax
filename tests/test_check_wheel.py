"""Tests for ``tools/ci/check_wheel.py`` on fake wheels.

Every wheel is built in ``tmp_path``.  The three invalid cases must be rejected
before any venv is created, so ``_install_and_test`` is patched to raise if it is
ever reached.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS / "ci"))

import check_wheel as cw  # noqa: E402
import check_wheel_contents as cwc  # noqa: E402


def _names(drop=None):
    stems = cwc._expected_stems()
    if drop is not None:
        stems = stems - {drop}
    names = [f"tmmax/nk_data/numpy/{stem}.npy" for stem in sorted(stems)]
    names += [f"tmmax/nk_data/csv/{stem}.csv" for stem in sorted(stems)]
    return names


def _wheel(dist, names, filename="tmmax-0.0.0-py3-none-any.whl"):
    dist.mkdir(parents=True, exist_ok=True)
    wheel = dist / filename
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("tmmax-0.0.0.dist-info/METADATA", "Name: tmmax\n")
        for name in names:
            archive.writestr(name, b"data")
    return wheel


@pytest.fixture
def no_venv(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("a venv was created for an invalid wheel")

    monkeypatch.setattr(cw, "_install_and_test", boom)


def test_not_exactly_one_wheel_fails_before_venv(tmp_path, no_venv, capsys):
    dist = tmp_path / "dist"
    _wheel(dist, _names())
    _wheel(dist, _names(), filename="tmmax-0.0.1-py3-none-any.whl")

    assert cw.main([str(dist), "--tests", str(tmp_path / "tests")]) == 1
    assert "found 2" in capsys.readouterr().err


def test_dummy_entry_fails_before_venv(tmp_path, no_venv, capsys):
    dist = tmp_path / "dist"
    _wheel(dist, _names() + ["tmmax/nk_data/numpy/dummy_material.npy"])

    assert cw.main([str(dist), "--tests", str(tmp_path / "tests")]) == 1
    assert "dummy entry" in capsys.readouterr().err


def test_missing_material_fails_before_venv(tmp_path, no_venv, capsys):
    dist = tmp_path / "dist"
    missing = sorted(cwc._expected_stems())[0]
    _wheel(dist, _names(drop=missing))

    assert cw.main([str(dist), "--tests", str(tmp_path / "tests")]) == 1
    assert "missing expected materials" in capsys.readouterr().err


def test_clean_wheel_reaches_the_install_step(tmp_path, monkeypatch):
    dist = tmp_path / "dist"
    _wheel(dist, _names())
    calls = []

    def fake_install(wheel, tests, offline):
        calls.append((wheel, tests, offline))
        return 0

    monkeypatch.setattr(cw, "_install_and_test", fake_install)

    assert cw.main([str(dist), "--tests", str(tmp_path / "tests")]) == 0
    assert len(calls) == 1


class _FakeResult:
    def __init__(self, returncode, stdout, stderr):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _patch_run(monkeypatch, result):
    def fake_run(*args, **kwargs):
        return result

    monkeypatch.setattr(cw.subprocess, "run", fake_run)


def test_isolated_import_reads_the_path_from_stdout_only(tmp_path, monkeypatch):
    venv_dir = tmp_path / "venv"
    installed = venv_dir / "Lib" / "site-packages" / "tmmax" / "__init__.py"
    warning = "UserWarning: something harmless"
    _patch_run(monkeypatch, _FakeResult(0, f"{installed}\n", warning + "\n"))

    ok, path = cw._isolated_import(venv_dir, tmp_path, {})

    assert ok is True
    assert path == str(installed.resolve())


def test_isolated_import_rejects_a_path_outside_the_venv(tmp_path, monkeypatch):
    venv_dir = tmp_path / "venv"
    outside = tmp_path / "somewhere-else" / "tmmax" / "__init__.py"
    _patch_run(monkeypatch, _FakeResult(0, f"{outside}\n", ""))

    ok, message = cw._isolated_import(venv_dir, tmp_path, {})

    assert ok is False
    assert "outside the venv" in message
