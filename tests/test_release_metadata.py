"""Tests for the release guard in ``tools/check_release.py`` (INFRA-02).

Every fixture is a temporary directory with fake ``tmmax/__init__.py``,
``CHANGELOG.md`` and ``CITATION.cff`` files. The expected problem strings are
literal values written here, not values copied from the function.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from check_release import changelog_section, check, is_prerelease, main, read_version


def _write_tree(root, version, changelog=None, citation_version="__same__"):
    """Write a fake release tree under ``root`` and return it."""
    (root / "tmmax").mkdir(parents=True, exist_ok=True)
    (root / "tmmax" / "__init__.py").write_text(
        f'"""Fake package."""\n\n__version__ = "{version}"\n',
        encoding="utf-8",
    )
    if changelog is None:
        changelog = f"# Changelog\n\n## [{version}]\n\n### Fixed\n\n- a fix\n"
    (root / "CHANGELOG.md").write_text(changelog, encoding="utf-8")
    if citation_version == "__same__":
        citation_version = version
    citation = 'cff-version: 1.2.0\ntitle: "Fake package"\ntype: software\nauthors:\n  - family-names: Example\n    given-names: Author\n'
    if citation_version is not None:
        citation += f'version: "{citation_version}"\n'
    (root / "CITATION.cff").write_text(citation, encoding="utf-8")
    return root


def test_matching_metadata_passes(tmp_path):
    root = _write_tree(tmp_path, "1.2.0")

    assert check("v1.2.0", root) == []


def test_tag_that_does_not_match_the_version_fails(tmp_path):
    root = _write_tree(tmp_path, "1.2.1")

    assert check("v1.2.0", root) == ["tag 'v1.2.0' does not match __version__ '1.2.1' (expected 'v1.2.1')"]


def test_missing_changelog_section_fails(tmp_path):
    changelog = "# Changelog\n\n## [Unreleased]\n\n- work in progress\n"
    root = _write_tree(tmp_path, "1.2.0", changelog=changelog)

    assert check("v1.2.0", root) == ["CHANGELOG.md has no '## [1.2.0]' section"]


def test_dev_version_fails(tmp_path):
    root = _write_tree(tmp_path, "1.2.0.dev0")
    expected = ["__version__ '1.2.0.dev0' is a development version; the guard refuses .dev releases"]

    assert check(None, root) == expected
    # A tag that matches the dev version does not rescue it.
    assert check("v1.2.0.dev0", root) == expected


def test_citation_version_mismatch_fails(tmp_path):
    root = _write_tree(tmp_path, "1.2.0", citation_version="1.2.1")

    assert check("v1.2.0", root) == ["CITATION.cff version '1.2.1' does not match __version__ '1.2.0'"]


def test_pep440_rc_tag_spelling_passes(tmp_path):
    root = _write_tree(tmp_path, "1.2.0rc1")

    assert check("v1.2.0rc1", root) == []


def test_dashed_rc_tag_spelling_is_rejected(tmp_path):
    root = _write_tree(tmp_path, "1.2.0rc1")

    assert check("v1.2.0-rc1", root) == ["tag 'v1.2.0-rc1' does not match __version__ '1.2.0rc1' (expected 'v1.2.0rc1')"]


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("1.2.0rc1", True),
        ("1.2.0a1", True),
        ("1.2.0b2", True),
        ("1.2.0", False),
        ("1.2.0.dev0", False),
    ],
)
def test_prerelease_detection_uses_the_pep440_segment(version, expected):
    assert is_prerelease(version) is expected


def test_changelog_section_returns_only_the_named_section(tmp_path):
    changelog = "# Changelog\n\n## [1.2.0] - 2026-01-01\n\n### Fixed\n\n- first fix\n- second fix\n\n## [1.1.5] - 2025-11-01\n\n- older entry\n"
    root = _write_tree(tmp_path, "1.2.0", changelog=changelog)

    assert changelog_section("1.2.0", root) == "### Fixed\n\n- first fix\n- second fix"


def test_no_tag_still_checks_changelog_and_citation(tmp_path):
    changelog = "# Changelog\n\n## [Unreleased]\n"
    root = _write_tree(tmp_path, "1.2.0", changelog=changelog, citation_version="1.2.1")

    assert check(None, root) == [
        "CHANGELOG.md has no '## [1.2.0]' section",
        "CITATION.cff version '1.2.1' does not match __version__ '1.2.0'",
    ]


def test_cli_no_tag_keeps_changelog_and_citation_checks(tmp_path, capsys):
    changelog = "# Changelog\n\n## [Unreleased]\n"
    _write_tree(tmp_path, "1.2.0", changelog=changelog, citation_version="1.2.1")

    assert main(["--no-tag", "--root", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "error: CHANGELOG.md has no '## [1.2.0]' section" in err
    assert ("error: CITATION.cff version '1.2.1' does not match __version__ '1.2.0'") in err


def test_citation_version_matches_package_version():
    import tmmax

    version = read_version(Path(tmmax.__file__))
    if ".dev" in version:
        pytest.skip(f"__version__ is {version}; CITATION.cff is updated at release time")

    citation_path = Path(__file__).resolve().parents[1] / "CITATION.cff"
    text = citation_path.read_text(encoding="utf-8")
    match = re.search(r"^version:\s*(.+)$", text, re.MULTILINE)
    assert match is not None, "CITATION.cff has no version field"
    assert match.group(1).strip().strip('"').strip("'") == version
