"""Release guard: tag, ``__version__``, CHANGELOG and CITATION must agree.

The module is standard library only. It reads ``tmmax/__init__.py`` and
``CITATION.cff`` as text and never imports jax or tmmax, so the guard is fast and
cannot fail because of a JAX install. ``check()`` and ``changelog_section()`` are
pure functions of the file contents (they read files but use no git, network or
global state), which is what the unit tests feed with temporary directories.

Usage::

    python tools/check_release.py --tag v1.2.0rc1   # tag push (guard job)
    python tools/check_release.py --no-tag          # workflow_dispatch dry run
    python tools/check_release.py --notes           # GitHub release body
    python tools/check_release.py --prerelease      # "true" or "false"

``--tag`` requires the tag to be exactly ``"v" + __version__`` (``v1.2.0rc1``
passes, ``v1.2.0-rc1`` is rejected). Any ``.dev`` version is rejected. ``--no-tag``
skips only the tag comparison; the CHANGELOG and CITATION checks still run.

Exit codes: 0 when every check passes, 1 on a problem, 2 on a usage error.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

#: ``__version__ = "X"`` at the start of a line in ``tmmax/__init__.py``.
_VERSION_RE = re.compile(r'^__version__\s*=\s*["\']([^"\']+)["\']', re.MULTILINE)

#: Top-level ``version: X`` in CITATION.cff. It must not match ``cff-version``.
_CITATION_VERSION_RE = re.compile(r"^version:\s*(.+?)\s*$", re.MULTILINE)

#: A Keep-a-Changelog release heading such as ``## [1.2.0rc1] - 2026-01-01``.
_CHANGELOG_HEADING_RE = re.compile(r"^##\s+\[([^\]]+)\][^\n]*$", re.MULTILINE)

#: A PEP 440 pre-release segment: a, b or rc followed by a number, after the
#: release numbers. This is deliberately narrower than "the tag contains a
#: letter": ``1.2.0.post1`` and ``1.2.0.dev0`` are not pre-releases for us.
_PRERELEASE_RE = re.compile(r"^\d+(?:\.\d+)*(?:a|b|rc)\d+$")


def read_version(init_py: Path) -> str:
    """Return the ``__version__`` string from ``init_py`` (read as text)."""
    text = Path(init_py).read_text(encoding="utf-8")
    match = _VERSION_RE.search(text)
    if match is None:
        raise ValueError(f"{init_py} has no __version__ assignment")
    return match.group(1)


def is_prerelease(version: str) -> bool:
    """Return True for a PEP 440 pre-release version such as ``1.2.0rc1``."""
    return _PRERELEASE_RE.fullmatch(version) is not None


def _citation_version(root: Path) -> str | None:
    """Return the top-level ``version`` of CITATION.cff, or None when absent."""
    text = (root / "CITATION.cff").read_text(encoding="utf-8")
    match = _CITATION_VERSION_RE.search(text)
    if match is None:
        return None
    value = match.group(1).split("#", 1)[0].strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1]
    return value


def _changelog_heading(text: str, version: str) -> re.Match[str] | None:
    for match in _CHANGELOG_HEADING_RE.finditer(text):
        if match.group(1).strip() == version:
            return match
    return None


def check(tag: str | None, root: Path) -> list[str]:
    """Return the release problems under ``root``; an empty list means OK.

    ``tag=None`` skips only the ``tag == "v" + version`` comparison (the
    ``--no-tag`` dry-run mode). A ``.dev`` version, a missing CHANGELOG section
    and a CITATION.cff mismatch are always reported.
    """
    root = Path(root)
    problems: list[str] = []

    init_py = root / "tmmax" / "__init__.py"
    try:
        version = read_version(init_py)
    except (OSError, ValueError) as exc:
        return [f"cannot read the version: {exc}"]

    if ".dev" in version:
        problems.append(f"__version__ {version!r} is a development version; the guard refuses .dev releases")

    if tag is not None and tag != "v" + version:
        problems.append(f"tag {tag!r} does not match __version__ {version!r} (expected {'v' + version!r})")

    changelog = root / "CHANGELOG.md"
    try:
        changelog_text = changelog.read_text(encoding="utf-8")
    except OSError as exc:
        problems.append(f"cannot read CHANGELOG.md: {exc}")
    else:
        if _changelog_heading(changelog_text, version) is None:
            problems.append(f"CHANGELOG.md has no '## [{version}]' section")

    try:
        cited_version = _citation_version(root)
    except OSError as exc:
        problems.append(f"cannot read CITATION.cff: {exc}")
    else:
        if cited_version is None:
            problems.append(f"CITATION.cff has no version field (expected {version!r})")
        elif cited_version != version:
            problems.append(f"CITATION.cff version {cited_version!r} does not match __version__ {version!r}")

    return problems


def changelog_section(version: str, root: Path) -> str:
    """Return the body of the ``## [version]`` CHANGELOG section (or "")."""
    text = (Path(root) / "CHANGELOG.md").read_text(encoding="utf-8")
    matches = list(_CHANGELOG_HEADING_RE.finditer(text))
    for index, match in enumerate(matches):
        if match.group(1).strip() != version:
            continue
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        return text[match.end() : end].strip()
    return ""


def _fail(problems: list[str]) -> int:
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    tag_group = parser.add_mutually_exclusive_group()
    tag_group.add_argument(
        "--tag",
        metavar="TAG",
        help='tag to compare with "v" + __version__ (a tag push)',
    )
    tag_group.add_argument(
        "--no-tag",
        action="store_true",
        help="skip only the tag check; the CHANGELOG and CITATION checks still run",
    )
    parser.add_argument(
        "--notes",
        action="store_true",
        help="print the CHANGELOG section for __version__ (GitHub release notes)",
    )
    parser.add_argument(
        "--prerelease",
        action="store_true",
        help="print true when __version__ has a PEP 440 pre-release segment",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT,
        help="repository root to check (default: the checkout that contains this script)",
    )
    args = parser.parse_args(argv)

    root = Path(args.root)

    if args.prerelease:
        try:
            version = read_version(root / "tmmax" / "__init__.py")
        except (OSError, ValueError) as exc:
            return _fail([f"cannot read the version: {exc}"])
        print("true" if is_prerelease(version) else "false")
        return 0

    if args.notes:
        try:
            version = read_version(root / "tmmax" / "__init__.py")
        except (OSError, ValueError) as exc:
            return _fail([f"cannot read the version: {exc}"])
        section = changelog_section(version, root)
        if not section:
            return _fail([f"CHANGELOG.md has no '## [{version}]' section"])
        print(section)
        return 0

    problems = check(args.tag, root)
    if problems:
        return _fail(problems)
    print("ok: release metadata agrees")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
