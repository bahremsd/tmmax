"""Numbers and names behind the migration pages."""

import importlib
import pathlib
import re

import numpy as np
import pytest

import tmmax
from tmmax import fields

ROOT = pathlib.Path(__file__).resolve().parents[1]

# PyMoosh 4.0.1: coefficient(Structure([1, (2.3+0.1j)^2, 1.45^2, 1.52^2], [0, 1, 2, 3], [0, 60, 90, 0]), 550, 0.5, pol) and absorption
PYMOOSH = {
    "s": (
        -0.6097044929888991 - 0.012989417335229266j,
        -0.5587687445593377 + 0.11895452605637893j,
        0.3719082937335592,
        0.5364324283549408,
        0.09165928,
    ),
    "p": (0.5115883517201961 + 0.015372973861356736j, -0.9237147026283626 + 0.19364215155157855j, 0.2619589699411291, 0.6336770588913266, 0.10436397),
}


@pytest.mark.parametrize("pol", ["s", "p"])
def test_pymoosh_numbers(x64, pol):
    r, t, R, T, A = PYMOOSH[pol]
    stack = tmmax.make_stack([1.0, 2.3 + 0.1j, 1.45, 1.52], [60e-9, 90e-9])
    s = tmmax.spectrum(stack, [550e-9], [0.5], polarization=pol)
    assert complex(s.r[0, 0]) == pytest.approx(r, abs=1e-12)
    assert complex(s.t[0, 0]) * (1.52 if pol == "p" else 1) == pytest.approx(t, abs=1e-12)  # PyMoosh: ratio of magnetic fields for p
    assert float(s.R[0, 0]) == pytest.approx(R, abs=1e-12) and float(s.T[0, 0]) == pytest.approx(T, abs=1e-12)
    assert float(fields.layer_absorption(stack, [550e-9], [0.5], polarization=pol).A[0, 0, 0]) == pytest.approx(A, abs=1e-8)
    assert np.isfinite(s.A).all()


def test_named_functions_exist():
    pages = ROOT / "docs/source/migration"
    if not pages.is_dir():
        pytest.skip("docs/ is not present")
    names = {n for p in pages.glob("*.rst") for n in re.findall(r"``(tmmax(?:\.\w+)+)", p.read_text(encoding="utf-8"))}
    assert len(names) >= 8
    for name in names:
        parts = name.split(".")
        for cut in range(len(parts), 0, -1):
            try:
                obj = importlib.import_module(".".join(parts[:cut]))
                break
            except ModuleNotFoundError:
                continue
        for part in parts[cut:]:
            obj = getattr(obj, part)
