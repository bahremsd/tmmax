"""Tests for ``tmmax.show_versions()`` (INFRA-03)."""

from __future__ import annotations

import inspect
import subprocess
import sys
from pathlib import Path

import jax
import pytest

import tmmax

REPO_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_KEYS = {
    "tmmax",
    "tmmax_dist",
    "tmmax_path",
    "tmmax_install",
    "python",
    "platform",
    "machine",
    "jax",
    "jaxlib",
    "numpy",
    "scipy",
    "pandas",
    "matplotlib",
    "jax_enable_x64",
    "default_float",
    "backend",
    "devices",
}
OPTIONAL_KEYS = {"JAX_PLATFORMS", "JAX_ENABLE_X64", "XLA_FLAGS"}


def _run(code):
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_as_dict_returns_strings_and_prints_nothing(capsys):
    info = tmmax.show_versions(as_dict=True)

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
    assert isinstance(info, dict)
    assert REQUIRED_KEYS <= set(info)
    assert set(info) <= REQUIRED_KEYS | OPTIONAL_KEYS
    assert all(isinstance(value, str) for value in info.values())


def test_printing_mode_has_one_line_per_key(capsys):
    info = tmmax.show_versions(as_dict=True)
    result = tmmax.show_versions()

    captured = capsys.readouterr()
    assert result is None
    lines = captured.out.splitlines()
    assert len(lines) == len(info)
    keys = []
    for line in lines:
        key, _, value = line.partition(" : ")
        key = key.strip()
        keys.append(key)
        assert value == info[key]
    assert keys == list(info)


def test_attribute_access_does_not_import_jax():
    code = (
        "import sys\n"
        "import tmmax\n"
        "_ = tmmax.show_versions\n"
        "assert 'jax' not in sys.modules, sorted(sys.modules)\n"
        "tmmax.show_versions(as_dict=True)\n"
        "assert 'jax' in sys.modules\n"
        "print('OK')\n"
    )
    result = _run(code)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("OK")


def test_works_when_jax_import_fails():
    code = (
        "import sys\n"
        "class Blocker:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'jax' or name.startswith('jax.'):\n"
        "            raise ImportError('blocked for test')\n"
        "        return None\n"
        "sys.meta_path.insert(0, Blocker())\n"
        "import tmmax\n"
        "info = tmmax.show_versions(as_dict=True)\n"
        "assert 'jax_error' in info, info\n"
        "assert all(isinstance(value, str) for value in info.values())\n"
        "assert tmmax.show_versions() is None\n"
        "print('OK')\n"
    )
    result = _run(code)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("OK")


def test_unknown_attribute_raises_attribute_error():
    assert hasattr(tmmax, "nope") is False
    with pytest.raises(AttributeError):
        tmmax.nope


def test_show_versions_is_in_dir():
    assert "show_versions" in dir(tmmax)


def test_jax_devices_failure_is_reported(monkeypatch):
    def boom():
        raise RuntimeError("no devices")

    monkeypatch.setattr(jax, "devices", boom)
    info = tmmax.show_versions(as_dict=True)

    assert "jax_error" in info
    assert "no devices" in info["jax_error"]
    assert all(isinstance(value, str) for value in info.values())


def test_show_versions_signature_is_keyword_only_as_dict():
    signature = inspect.signature(tmmax.show_versions)
    parameters = list(signature.parameters.values())

    assert len(parameters) == 1
    parameter = parameters[0]
    assert parameter.name == "as_dict"
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is False


def _install_kind_with_editable(monkeypatch, commit):
    from tmmax import _versions

    class FakeDistribution:
        def read_text(self, name):
            assert name == "direct_url.json"
            return '{"url": "file:///repo", "dir_info": {"editable": true}}'

    monkeypatch.setattr(_versions.importlib.metadata, "distribution", lambda name: FakeDistribution())
    monkeypatch.setattr(_versions, "_git_commit", lambda path: commit)
    monkeypatch.setattr(_versions.os.path, "isdir", lambda path: True)
    return _versions._install_kind("/repo/tmmax")


def test_editable_install_reports_the_commit(monkeypatch):
    commit = "0123456789abcdef0123456789abcdef01234567"

    assert _install_kind_with_editable(monkeypatch, commit) == f"editable {commit}"


def test_editable_install_without_git_returns_plain_editable(monkeypatch):
    assert _install_kind_with_editable(monkeypatch, None) == "editable"
