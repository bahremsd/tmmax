"""Tests that every golden case with a fixed_in release is named in CHANGELOG.md."""

import json
import re
from pathlib import Path

import pytest

import tmmax

MANIFEST_PATH = Path(__file__).resolve().parents[1] / "tests" / "golden" / "manifest.json"
MANIFEST_CASES_FIELD = "cases"
CASE_ID_FIELD = "id"
FIXED_IN_FIELD = "fixed_in"
CHANGELOG_PATH = Path(__file__).resolve().parents[1] / "CHANGELOG.md"


def _release_version(version):
    match = re.match(r"^\d+\.\d+\.\d+", version)
    if match is None:
        raise ValueError(f"cannot read a X.Y.Z release from version {version!r}")
    return match.group(0)


def _split_sections(text):
    sections = {}
    current = None
    for line in text.splitlines():
        heading = re.match(r"^## \[([^\]]+)\]", line)
        if heading:
            current = heading.group(1)
            sections[current] = []
        elif current is not None:
            sections[current].append(line)
    return {name: "\n".join(lines) for name, lines in sections.items()}


def _iter_cases(manifest):
    cases = manifest.get(MANIFEST_CASES_FIELD, {})
    if isinstance(cases, dict):
        for case_id, meta in cases.items():
            yield case_id, meta
    else:
        for meta in cases:
            yield meta.get(CASE_ID_FIELD), meta


def changelog_problems(cases, changelog_text, release_version):
    """Return one problem string per fixed_in case that is missing from the CHANGELOG."""
    problems = []
    sections = _split_sections(changelog_text)
    for case_id, meta in cases:
        fixed_in = meta.get(FIXED_IN_FIELD)
        if not fixed_in:
            continue
        candidates = ["Unreleased"] if fixed_in == release_version else []
        candidates.append(fixed_in)
        present = [sections[name] for name in candidates if name in sections]
        if not present:
            problems.append(f"{case_id}: no '## [{fixed_in}]' section in CHANGELOG.md")
            continue
        if not any(case_id in line and "->" in line for section_text in present for line in section_text.splitlines()):
            problems.append(f"{case_id}: not on a '->' line in the CHANGELOG section for {fixed_in}")
    return problems


def _load_manifest(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_fixed_in_golden_cases_are_named_in_changelog():
    if not MANIFEST_PATH.exists():
        pytest.skip("TEST-01 is not merged: tests/golden/manifest.json does not exist")
    manifest = _load_manifest(MANIFEST_PATH)
    cases = list(_iter_cases(manifest))
    if not any(meta.get(FIXED_IN_FIELD) for _, meta in cases):
        pytest.skip("TEST-01: no golden case has fixed_in yet")
    problems = changelog_problems(
        cases,
        CHANGELOG_PATH.read_text(encoding="utf-8"),
        _release_version(tmmax.__version__),
    )
    assert problems == []


def _write_synthetic(tmp_path, changelog_text, cases):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({MANIFEST_CASES_FIELD: cases}), encoding="utf-8")
    changelog_path = tmp_path / "CHANGELOG.md"
    changelog_path.write_text(changelog_text, encoding="utf-8")
    return (
        list(_iter_cases(_load_manifest(manifest_path))),
        changelog_path.read_text(encoding="utf-8"),
    )


def test_checker_accepts_a_fixed_in_case_on_an_arrow_line(tmp_path):
    release = _release_version(tmmax.__version__)
    cases, changelog_text = _write_synthetic(
        tmp_path,
        "# Changelog\n\n## [Unreleased]\n\n### Changed results\n\n"
        "- G_ok: before 0.959 -> after 0.993 (reference 0.993, source: oracle)\n\n"
        "## [1.0.0]\n\n### Changed results\n\n"
        "- G_old: before 0.1 -> after 0.2 (reference 0.2, source: oracle)\n",
        {
            "G_ok": {FIXED_IN_FIELD: release},
            "G_old": {FIXED_IN_FIELD: "1.0.0"},
        },
    )
    assert changelog_problems(cases, changelog_text, release) == []


def test_checker_rejects_a_fixed_in_case_that_is_missing(tmp_path):
    release = _release_version(tmmax.__version__)
    cases, changelog_text = _write_synthetic(
        tmp_path,
        "# Changelog\n\n## [Unreleased]\n\n### Changed results\n\n- G_ok: before 0.959 -> after 0.993 (reference 0.993, source: oracle)\n",
        {
            "G_ok": {FIXED_IN_FIELD: release},
            "G_missing": {FIXED_IN_FIELD: release},
        },
    )
    problems = changelog_problems(cases, changelog_text, release)
    assert len(problems) == 1
    assert "G_missing" in problems[0]


def test_checker_rejects_a_fixed_in_case_without_an_arrow(tmp_path):
    release = _release_version(tmmax.__version__)
    cases, changelog_text = _write_synthetic(
        tmp_path,
        "# Changelog\n\n## [Unreleased]\n\n### Changed results\n\n- G_no_arrow: before 0.959, after 0.993\n",
        {"G_no_arrow": {FIXED_IN_FIELD: release}},
    )
    problems = changelog_problems(cases, changelog_text, release)
    assert len(problems) == 1
    assert "G_no_arrow" in problems[0]


def test_checker_accepts_a_case_in_its_release_section_below_an_empty_unreleased(tmp_path):
    release = "1.2.0"
    cases, changelog_text = _write_synthetic(
        tmp_path,
        "# Changelog\n\n## [Unreleased]\n\n### Changed results\n\n"
        "## [1.2.0]\n\n### Changed results\n\n"
        "- G_released: before 0.959 -> after 0.993 (reference 0.993, source: oracle)\n",
        {"G_released": {FIXED_IN_FIELD: release}},
    )
    assert changelog_problems(cases, changelog_text, release) == []
