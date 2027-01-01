"""Checks that the README and Sphinx sources make true claims about the code."""

import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"

if not DOCS.is_dir():
    pytest.skip("docs/ is not present (for example in a wheel-only job)", allow_module_level=True)

BANNED = ["ColorPy", "Swiss Army", "Python 3.9", "photonic crystals", "Field Distribution"]


def _text_files():
    yield ROOT / "README.md"
    for path in sorted((DOCS / "source").glob("**/*.rst")):
        yield path


def test_no_banned_claims():
    offenders = []
    for path in _text_files():
        if path.name == "feature_status.rst":
            continue
        text = path.read_text(encoding="utf-8")
        for phrase in BANNED:
            if phrase in text:
                offenders.append(f"{path.relative_to(ROOT)}: {phrase}")
    assert not offenders, "banned claims found:\n" + "\n".join(offenders)


def test_material_count():
    """All data sets, and the materials of version 1.0 among them."""
    from tmmax.io import builtin_names

    # The test suite writes dummy_material.npy here; TEST-03 removes that side effect.
    old = [path for path in (ROOT / "tmmax" / "nk_data" / "numpy").glob("*.npy") if path.stem != "dummy_material"]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    texts = [readme, *((ROOT / f).read_text(encoding="utf-8") for f in ("database_info/README.md", "docs/source/index.rst"))]
    for text in texts:
        assert [int(n) for n in re.findall(r"(?:database of|ships|database with) (\d+) data sets", text)] == [len(builtin_names())]
    for text in texts[:2]:
        assert int(re.search(r"(\d+) materials of version 1\.0", text).group(1)) == len(old)


def test_python_version_text():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    requires_match = re.search(r"requires-python\s*=\s*[\"']([^\"']+)[\"']", pyproject)
    assert requires_match is not None, "pyproject.toml has no requires-python"
    requires_version = tuple(int(part) for part in re.search(r"(\d+\.\d+)", requires_match.group(1)).group(1).split("."))

    text = (ROOT / "README.md").read_text(encoding="utf-8")
    text += "\n" + (DOCS / "source" / "faq.rst").read_text(encoding="utf-8")
    versions = [tuple(int(part) for part in version.split(".")) for version in re.findall(r"Python[^.\n]{0,30}?(\d+\.\d+)", text)]
    assert versions, "no Python version found in README.md or faq.rst"
    assert min(versions) == requires_version


def test_documented_imports():
    import importlib.util

    pattern = re.compile(r"from\s+(tmmax(?:\.\w+)*)\s+import\s+([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)")
    checked = 0
    for path in _text_files():
        text = path.read_text(encoding="utf-8")
        for match in pattern.finditer(text):
            module = importlib.import_module(match.group(1))
            for name in (item.strip() for item in match.group(2).split(",")):
                found = hasattr(module, name) or importlib.util.find_spec(f"{match.group(1)}.{name}") is not None
                assert found, f"{path.relative_to(ROOT)}: {match.group(1)} has no {name}"
                checked += 1
    assert checked > 0, "no documented tmmax imports found"
