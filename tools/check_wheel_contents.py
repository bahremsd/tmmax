"""Check that a built tmmax wheel ships exactly the expected material data.

flit_core packs *every* file inside ``tmmax/`` (tracked or not), so a stray
``dummy_material`` or a test file left in the package folder would ship.  This
tool opens the wheel as a zip and compares its contents against the tracked
material list plus the one allowed non-material data file,
``tmmax/nk_data/provenance.json``.  It is the real proof that no stray file
ships; ``git status`` cannot catch an ignored file, and the wheel check can.

Usage (one or more paths or glob patterns; the glob is expanded here because
Windows shells do not do it)::

    python tools/check_wheel_contents.py dist/*.whl
    python tools/check_wheel_contents.py dist/tmmax-1.2.0-py3-none-any.whl

Exit codes: 0 when the wheel is clean, 1 on any problem **or** when no wheel
matches the given patterns, 2 on a usage error (no arguments).
"""

from __future__ import annotations

import glob
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPECTED_PATH = HERE / "expected_materials.txt"

#: Tracked files under ``tmmax/nk_data/`` that are neither a material ``.npy``
#: nor a ``.csv``. ``provenance.json`` is the MAT-01 machine-readable provenance
#: file (the only non-material data file in 1.x). Add a path here only if a new
#: non-material data file is tracked.
ALLOWED_NK_DATA: frozenset[str] = frozenset({"tmmax/nk_data/provenance.json"})


def _expected_stems() -> set[str]:
    return {line.strip() for line in EXPECTED_PATH.read_text(encoding="utf-8").splitlines() if line.strip()}


def _wheel_names(wheel: Path) -> list[str]:
    with zipfile.ZipFile(wheel) as archive:
        return archive.namelist()


def check_wheel(wheel: Path, expected: set[str] | None = None) -> list[str]:
    """Return the list of problems for one wheel (empty means clean)."""
    if expected is None:
        expected = _expected_stems()

    names = _wheel_names(wheel)
    problems: list[str] = []

    for name in names:
        text = name.replace("\\", "/")
        if "tests" in text.split("/"):
            problems.append(f"{wheel.name}: ships a test file entry {name!r}")
        if "__pycache__" in text:
            problems.append(f"{wheel.name}: ships a __pycache__ entry {name!r}")
        stem = Path(text).stem
        if stem.startswith("dummy"):
            problems.append(f"{wheel.name}: ships a dummy entry {name!r}")

    numpy_prefix = "tmmax/nk_data/numpy/"
    csv_prefix = "tmmax/nk_data/csv/"
    nk_prefix = "tmmax/nk_data/"
    allowed_nk = {f"{numpy_prefix}{stem}.npy" for stem in expected}
    allowed_nk |= {f"{csv_prefix}{stem}.csv" for stem in expected}
    allowed_nk |= ALLOWED_NK_DATA
    for name in names:
        text = name.replace("\\", "/")
        if not text.startswith(nk_prefix) or text.endswith("/"):
            continue
        if text not in allowed_nk:
            problems.append(f"{wheel.name}: ships a stray file under tmmax/nk_data: {name!r}")

    numpy_stems = {Path(n).stem for n in names if n.replace("\\", "/").startswith(numpy_prefix) and n.endswith(".npy")}
    csv_stems = {Path(n).stem for n in names if n.replace("\\", "/").startswith(csv_prefix) and n.endswith(".csv")}

    missing = sorted(expected - numpy_stems)
    if missing:
        problems.append(f"{wheel.name}: missing expected materials: {missing}")

    extra = sorted(numpy_stems - expected)
    if extra:
        non_dummy = [stem for stem in extra if not stem.startswith("dummy")]
        if non_dummy:
            problems.append(f"{wheel.name}: unexpected extra materials: {non_dummy}")

    if csv_stems != numpy_stems:
        problems.append(
            f"{wheel.name}: csv/numpy stems differ: only_csv={sorted(csv_stems - numpy_stems)} only_numpy={sorted(numpy_stems - csv_stems)}"
        )

    return problems


def _expand(patterns: list[str]) -> list[Path]:
    found: list[Path] = []
    for pattern in patterns:
        matches = glob.glob(pattern)
        if matches:
            found.extend(Path(match) for match in matches)
        elif Path(pattern).is_file():
            found.append(Path(pattern))
    return found


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print("usage: check_wheel_contents.py <wheel-or-glob> [more ...]", file=sys.stderr)
        return 2

    wheels = _expand(argv)
    if not wheels:
        print(f"error: no wheel matched {argv!r}", file=sys.stderr)
        return 1

    expected = _expected_stems()
    problems: list[str] = []
    for wheel in wheels:
        problems.extend(check_wheel(wheel, expected))

    if problems:
        for problem in problems:
            print(problem, file=sys.stderr)
        return 1

    print(f"ok: {len(wheels)} wheel(s) match the expected material set")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
